"""The headless suite (bpy-free). `python -m halcyon.tests.run_all`."""


def utf8_console():
    """Make the suite's own output survive a Windows console.

    R250: the first run of the suite on the user's machine (Windows 11,
    Blender 5.2's Python) aborted a renderer test in the middle of a
    passing check -- `print` raised UnicodeEncodeError on the '▸' in a
    warning's text, because a redirected stdout there is cp1252, not UTF-8
    (the Linux container that ran R1-R249 never saw it). A check that
    crashes while printing 'ok' is a false failure and hides every check
    after it; the console is reconfigured once, replacing what it cannot
    encode, and the engine's own output is never touched.
    """
    import sys
    for stream in (sys.stdout, sys.stderr):
        try:
            enc = str(getattr(stream, 'encoding', '') or '')
            if enc.lower().replace('-', '') != 'utf8' and                     hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:                                       # noqa: BLE001
            pass


def stall_watchdog(minutes=10.0):
    """Say where a silent run is standing. Returns the call that disarms it.

    CI's `suite (windows-latest, 3.11)` stopped mid-run for months: the
    process hung until GitHub's six-hour limit cancelled the job, or was
    simply gone with exit code 1, and the log named neither a test nor a
    line. The job now runs `python -X faulthandler -u`, so the last line
    printed is the last thing that ran and a hard crash prints its stack;
    this is the third case, a process that is alive and says nothing.

    faulthandler's watchdog is a C thread that needs no interpreter lock,
    so it still answers while the main thread is parked inside NumPy, a
    BLAS call or a lock that never opens. Armed here, it prints EVERY
    thread's Python stack to stderr once the run has been silent for
    `minutes`, and again every `minutes` for as long as the silence lasts
    (repeat=True): a stack that reads the same twice is a stall, one that
    moved is a slow test. It only ever prints -- what ends a hung job is
    the workflow's timeout-minutes.

    The heartbeat is the run's own output. print() is wrapped for the
    length of the run, and each call -- a check's line, a test's name, the
    engine's own [Halcyon] notes -- pushes the deadline back, at most once
    a second (a re-arm restarts the watchdog thread, about 0.2 ms). The
    longest silence a healthy run has shown on the CI runners is about a
    minute, so a healthy run prints no dump at all and a dump in a log
    means what it says.

    The same heartbeat keeps the crash stacks on. test_blender_layer_imports
    registers and unregisters the add-on, and the add-on's unregister()
    switches faulthandler OFF (inside Blender it owns a fault log of its
    own): a few minutes in, `-X faulthandler` was undone for every test
    after it. When the run started with faulthandler on, the heartbeat
    puts it back on stderr whenever it finds it off.

    All of it lives in the test package; nothing in the engine is touched.
    """
    import builtins
    import faulthandler
    import sys
    import time

    err = sys.__stderr__
    try:
        err.fileno()
    except Exception:                                           # noqa: BLE001
        return lambda: None     # no real stderr to write to (a GUI host)
    period = max(float(minutes) * 60.0, 1.0)
    crash_stacks = faulthandler.is_enabled()
    plain_print = builtins.print
    last = [float('-inf')]

    def beat():
        if crash_stacks and not faulthandler.is_enabled():
            faulthandler.enable(file=err, all_threads=True)
        now = time.monotonic()
        if now - last[0] >= 1.0:
            last[0] = now
            faulthandler.dump_traceback_later(period, repeat=True, file=err)

    def heartbeat_print(*args, **kwargs):
        try:
            beat()
        except Exception:                                       # noqa: BLE001
            pass                # the watchdog never costs the run a line
        return plain_print(*args, **kwargs)

    def disarm():
        if builtins.print is heartbeat_print:
            builtins.print = plain_print
        try:
            faulthandler.cancel_dump_traceback_later()
        except Exception:                                       # noqa: BLE001
            pass

    try:
        beat()
    except Exception:                                           # noqa: BLE001
        return lambda: None     # no watchdog thread to be had here
    builtins.print = heartbeat_print
    return disarm
