"""Run GPU bursts on Blender's main thread while the render thread stays free.

`bl_use_gpu_context` hands the render thread a GPU context by FREEZING the
interface: Blender cannot draw a window while another thread holds the
context, so a 33-second frame was 33 seconds of "Not Responding" -- the
field named it twice. The viewport preview's architecture is the answer,
applied to F12: the heavy work (export, rasterising, sorting, compositing,
every CPU fallback) runs on the worker with NO context, and the moments
that genuinely need the driver -- compile, upload, draw, read back -- are
marshalled here, to the main thread, which always has one. Each crossing
is a burst of milliseconds; the interface breathes between bursts.

Mechanics: the worker queues a callable and blocks on an event; a
`bpy.app.timers` timer -- registering one from a worker thread is
Blender's own documented cross-thread pattern -- drains the queue on the
main thread and sets the event. Every exit stays honest:

- already on the main thread (the self-test's operator, a background
  render), or no bpy at all (the headless test suite): the callable
  simply runs where it was called;
- OFF the main thread inside a real Blender: the callable NEVER runs
  in place, whatever the enable count says -- driver work on a
  context-less worker thread is a process crash on either backend
  (a field lesson; old OpenGL merely raised, which hid it for years).
  It queues, or `MarshalTimeout` sends the caller to the CPU path;
- the timer never fires (a main thread that is not pumping events):
  `MarshalTimeout` after a bounded wait, which the call sites turn into
  their usual (None, why) CPU fallback with the reason printed;
- the callable raises: the exception crosses back to the worker intact.

The timer outlives individual bursts and unregisters itself once
marshalling is disabled and the queue is dry, so a finished render leaves
nothing running.
"""

import queue
import threading

_JOBS = queue.Queue()
#: 'enabled' is a COUNT, not a flag: the viewport preview and an F12 render
#: each enable marshalling for their own duration, and they overlap -- a
#: boolean here meant the first one to finish switched marshalling off under
#: the other, whose every remaining burst then ran on its own context-less
#: thread and fell back to the CPU with a misleading reason. enable() and
#: disable() nest; the pump retires only when the count reaches zero.
#:
#: BURSTS RUN ONLY HERE, IN TIMER SLICES -- NEVER inside a draw callback.
#: 1.25.89-.91 moved viewport bursts into view_draw ("a legitimate
#: drawing context") on the theory that timer-slice GPU work interleaved
#: with the draw loop caused the field's console flood. The theory was
#: WRONG twice over: the flood was cross-thread bpy calls (fixed in .90,
#: field-confirmed), and executing GPU work mid-draw made the ENTIRE
#: SCENE flash rapidly whenever bursts streamed -- during camera motion
#: AND refines -- because every redraw that ran bursts mutated live
#: driver state under the compositor. Two patches (a time budget, a
#: viewport-rect fence) reduced nothing; the field called it a seizure
#: risk. The pump timer slices between redraws, never during one, and
#: that boundary is the safety property. Do not move bursts into a draw
#: callback again.
_STATE = {'enabled': 0, 'timer': False}
_STATE_LOCK = threading.Lock()

#: per-thread cancel hooks: thread ident -> callable answering "stop now?"
#: (Blender's test_break for the F12 / preview job thread). A pickup wait
#: looks at its own thread's hook every SLICE and gives up at once when it
#: answers true, instead of sitting out the whole TIMEOUT
_CANCEL = {}
#: how long a pickup wait sleeps between looks at the cancel hook
SLICE = 0.05

#: one render on the GPU at a time. The plan, shader and upload caches are
#: shared module state written from whichever thread is rendering, and two
#: renders interleaving driver bursts would thrash them -- so the F12
#: render, the self-test and a GPU viewport frame each hold this for their
#: driver work. F12 and the self-test acquire BLOCKING (a viewport frame is
#: short and disposable); the viewport TRY-acquires and renders that one
#: frame on the CPU, with the reason printed, when the driver is busy.
#: REENTRANT because the self-test measures the viewport path while
#: holding the lock itself, on the same thread; across threads it excludes
#: exactly like a plain lock.
PIPELINE = threading.RLock()

#: how long a worker waits for the main thread to PICK a burst UP before
#: falling back to the CPU. This bounds "is the main loop alive?" and
#: nothing else -- a burst that has STARTED may run as long as it needs.
#: The first field frame of the layer port taught the difference: an
#: 8-second cap on start-to-FINISH timed out a burst that was busy
#: succeeding, discarded its work, and paid the CPU path on top.
TIMEOUT = 8.0

#: how often the drain timer fires while marshalling is on.
TICK = 0.008

#: after running a burst, the pump lingers this long for the next one --
#: a worker streaming device calls (upload, draw, read, upload, ...)
#: lands each next call inside the window, so a whole call sequence
#: crosses in ONE timer slice instead of paying a tick per call.
LINGER = 0.002


class MarshalTimeout(RuntimeError):
    """The main thread did not pick the burst up in time."""


#: the words every such timeout carries. A stage that turns the exception
#: into a reason string (gpu/shade: "uploading the G-buffer failed: ...")
#: keeps them, and whoever reads that reason can still tell a busy main
#: thread from a verdict on the frame (R255, the second review)
TIMEOUT_WORDS = 'the main thread did not pick the GPU burst up'


class Cancelled(BaseException):
    """The waiting thread's cancel hook went up during a pickup wait.

    A BaseException on purpose: every GPU stage catches Exception and
    takes the CPU road, which is right for a driver failure and wrong
    for a cancel -- the render was asked to STOP (Esc, Ctrl+Z killing
    the job, the next F12), and the CPU road would keep it alive. This
    passes those handlers and reaches the engine's own cancel catch.
    """


def set_cancel(fn):
    """Register `fn` as the CURRENT thread's cancel hook; returns the
    previous one (None when there was none) for the caller to restore."""
    tid = threading.get_ident()
    prev = _CANCEL.get(tid)
    if fn is None:
        _CANCEL.pop(tid, None)
    else:
        _CANCEL[tid] = fn
    return prev


def _cancelled():
    fn = _CANCEL.get(threading.get_ident())
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:                                           # noqa: BLE001
        return False


#: crossing accounting since the last reset: how many bursts crossed,
#: how long they RAN on the main thread, and how long the worker spent
#: WAITING wall-clock -- wait minus exec is pure marshal latency, the
#: number that decides whether the crossings themselves need work
ACCT = {'crossings': 0, 'exec_ms': 0.0, 'wall_ms': 0.0}


def acct_reset():
    ACCT.update(crossings=0, exec_ms=0.0, wall_ms=0.0)


def acct():
    return dict(ACCT)


class _Job:
    __slots__ = ('fn', 'box', 'started', 'done', 'abandoned')

    def __init__(self, fn):
        self.fn = fn
        self.box = {}
        self.started = threading.Event()
        self.done = threading.Event()
        self.abandoned = False

    def run(self):
        if self.abandoned:
            # the worker gave up waiting and fell back to the CPU --
            # running the work now would block the interface for a
            # result nobody will read
            self.done.set()
            return
        import time as _time
        self.started.set()
        t0 = _time.perf_counter()
        try:
            self.box['r'] = self.fn()
        except BaseException as exc:                            # noqa: BLE001
            self.box['e'] = exc
        finally:
            ACCT['exec_ms'] += (_time.perf_counter() - t0) * 1000.0
            self.done.set()


def _pump():
    """Main-thread timer body: run queued bursts, linger, breathe."""
    did = False
    while True:
        try:
            job = _JOBS.get_nowait()
        except queue.Empty:
            if not did or not _STATE['enabled']:
                break
            try:
                job = _JOBS.get(timeout=LINGER)
            except queue.Empty:
                break
        did = True
        job.run()
    # retire under the lock _ensure_timer registers under: a worker that
    # put() a burst between an unlocked "queue empty" look and the flag
    # clear saw the flag still True, registered nothing, and waited out
    # the whole pickup timeout for a pump that had just left
    with _STATE_LOCK:
        if not _STATE['enabled'] and _JOBS.empty():
            _STATE['timer'] = False
            return None                 # unregister: the render is over
    return TICK


def _ensure_timer():
    with _STATE_LOCK:
        if _STATE['timer']:
            # R253 (field): the flag alone was trusted, and a file load
            # drops every non-persistent timer without clearing it --
            # after that every burst waited the full TIMEOUT and fell
            # back to the CPU for the rest of the session. The pump is
            # registered persistent now, and Blender is asked whether it
            # is really there when it can say
            try:
                import bpy
                is_reg = getattr(bpy.app.timers, 'is_registered', None)
                if is_reg is None or is_reg(_pump):
                    return
                _STATE['timer'] = False
            except Exception:                                   # noqa: BLE001
                return
        try:
            import bpy
            try:
                bpy.app.timers.register(_pump, first_interval=0.0,
                                        persistent=True)
            except TypeError:
                bpy.app.timers.register(_pump, first_interval=0.0)
            _STATE['timer'] = True
        except Exception:                                       # noqa: BLE001
            _STATE['timer'] = False


def enable():
    """Marshalling on for the duration of a render. Nests: every enable()
    needs its disable(), and marshalling stays on until the LAST one."""
    with _STATE_LOCK:
        _STATE['enabled'] += 1
    _ensure_timer()


def disable():
    """One render's marshalling over; the timer retires itself on its next
    tick once nobody is left."""
    with _STATE_LOCK:
        _STATE['enabled'] = max(_STATE['enabled'] - 1, 0)


def enabled():
    return _STATE['enabled'] > 0


def on_main():
    return threading.current_thread() is threading.main_thread()


def run_on_main(fn, timeout=None, what='GPU work'):
    """fn() on the main thread; in place ONLY on main or without bpy.

    Returns fn's result; re-raises fn's exception on the calling thread.
    The timeout bounds only the PICKUP -- how long the main loop may take
    to start the burst. A burst that has started runs to completion,
    however long it takes: the timeout answers "is the main loop alive?",
    never "is this frame cheap?". Raises MarshalTimeout only when the
    main thread never picked the job up -- callers treat that exactly
    like any other GPU failure: a reason, and the CPU path. An abandoned
    job is skipped if the timer fires later, so no interface ever blocks
    on work whose result was already given up on.
    """
    if on_main():
        return fn()
    try:
        import bpy                                              # noqa: F401
    except Exception:                                           # noqa: BLE001
        return fn()                     # headless: no main loop, no driver
    # OFF the main thread inside a real Blender: the ONLY legal place
    # for driver work is the main thread, no matter what the enable
    # count says. The old fallbacks ran fn() in place here when
    # marshalling was off or the timer was missing -- GPU calls on a
    # context-less worker thread. Old OpenGL politely raised and made
    # that LOOK like a clean CPU fallback (the comment above even says
    # so); on 5.x it is a process crash on EITHER backend, landing
    # mid-render exactly when a heavy frame streams seconds of device
    # calls -- the field's backend-independent crash. Queue, or fail
    # into the CPU path; never run driver work where we stand.
    import time as _time
    job = _Job(fn)
    t0 = _time.perf_counter()
    _JOBS.put(job)
    _ensure_timer()
    if not _STATE['timer']:
        job.abandoned = True
        raise MarshalTimeout(
            f'{what}: no main-thread pump could be registered; this '
            'work is skipped and the CPU path takes over')
    # the pickup wait, in slices: the thread's cancel hook ends it at
    # once. Blender's undo and the next render kill a running job by
    # joining its thread ON the main thread, so the pump cannot fire
    # while the join waits -- without this look the join sat out the
    # whole TIMEOUT per outstanding burst (an 8 s freeze per stage)
    budget = TIMEOUT if timeout is None else float(timeout)
    deadline = t0 + budget
    picked = False
    while True:
        if _cancelled():
            job.abandoned = True
            if job.started.is_set():
                break               # the burst is running: let it finish
            raise Cancelled(f'{what}: the render was cancelled while '
                            'waiting for the main thread')
        left = deadline - _time.perf_counter()
        if left <= 0.0:
            break
        if job.started.wait(min(SLICE, left)):
            picked = True
            break
    if not picked and not job.started.is_set():
        job.abandoned = True
        if not job.started.is_set():
            raise MarshalTimeout(
                f'{what}: {TIMEOUT_WORDS} '
                'in time (is it blocked?); this frame shades on the CPU '
                'instead')
        # the pickup raced the deadline: the burst is running -- take it
    while not job.done.wait(1.0):
        pass
    ACCT['crossings'] += 1
    ACCT['wall_ms'] += (_time.perf_counter() - t0) * 1000.0
    if 'e' in job.box:
        raise job.box['e']
    return job.box.get('r')
