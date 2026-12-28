"""TEMPORARY -- removed before this pull request is done.

A short reproduction of the stop in `suite (windows-latest, 3.11)`, so one
attempt costs minutes instead of the suite's 25 to 90:

    python -X faulthandler -u -m halcyon.tests.diag_win311 <case> [n]

    prefix     test_render's tests in the suite's own order, from the first
               to test_image_palette_road (the block every stopped run
               ended in), each with its time, threads, handles and memory
    highpoly   test_high_poly_shadow_maps_build_in_parallel_and_exact n
               times in a fresh process
    leak       the same after test_every_setting_does_what_it_says, which
               starts a two-process worker pool and never shuts it down
    serial     as `leak`, with the depth jobs run one after another
    lock       as `leak`, with the bake's one BLAS call (the clip-space
               matmul) entered by one thread at a time
    noblas     as `leak`, with that matmul written without BLAS
    blas1      as `leak`, with OPENBLAS_NUM_THREADS=1 set before NumPy loads

Every case dumps every thread's stack when one test runs past its
deadline and then ends the process, and reports a C-level exit() with the
stacks that were live. DIAG_TRACE=1 also traces the depth bake's steps per
thread (stderr, unbuffered) -- off by default, because a trace serialises
the threads it watches.
"""

import faulthandler
import os
import sys
import threading
import time

T0 = time.time()
ERR = sys.__stderr__


def say(*a):
    ERR.write('[diag %7.2f %s] ' % (time.time() - T0,
                                    threading.current_thread().name)
              + ' '.join(str(x) for x in a) + '\n')
    ERR.flush()


def arm(seconds=90):
    faulthandler.dump_traceback_later(seconds, exit=True, file=ERR)


# ------------------------------------------------------------ Windows facts

def _win():
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE

    class PMC(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD),
                    ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t)]

    class MSX(ctypes.Structure):
        _fields_ = [('dwLength', wintypes.DWORD),
                    ('dwMemoryLoad', wintypes.DWORD),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]

    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                           ctypes.POINTER(PMC),
                                           wintypes.DWORD]
    k32.GetProcessHandleCount.argtypes = [wintypes.HANDLE,
                                          ctypes.POINTER(wintypes.DWORD)]

    def facts():
        h = k32.GetCurrentProcess()
        n = wintypes.DWORD(0)
        k32.GetProcessHandleCount(h, ctypes.byref(n))
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
        ms = MSX()
        ms.dwLength = ctypes.sizeof(MSX)
        k32.GlobalMemoryStatusEx(ctypes.byref(ms))
        mb = 1024 * 1024
        return ('handles=%d ws=%dMB commit=%dMB peakcommit=%dMB '
                'sys_commit_free=%dMB of %dMB phys_free=%dMB'
                % (n.value, pmc.WorkingSetSize // mb,
                   pmc.PagefileUsage // mb, pmc.PeakPagefileUsage // mb,
                   ms.ullAvailPageFile // mb, ms.ullTotalPageFile // mb,
                   ms.ullAvailPhys // mb))
    return facts


def _facts_fn():
    if os.name != 'nt':
        return lambda: 'threads=%d' % threading.active_count()
    try:
        f = _win()
        f()
        return f
    except Exception as exc:                                    # noqa: BLE001
        say('windows facts unavailable:', repr(exc))
        return lambda: ''


_KEEP = []


def hook_c_exit():
    """Report a C-level exit() (a library ending the process) with the
    Python stacks that were live. The diag ends through os._exit, which
    runs no exit table, so the hook only ever fires for someone else's."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        crt = ctypes.CDLL('ucrtbase')
        proto = ctypes.CFUNCTYPE(None)

        def on_exit():
            try:
                os.write(2, b'\n[diag] C exit() IS RUNNING ITS EXIT TABLE: '
                            b'a library ended the process. Stacks:\n')
                faulthandler.dump_traceback(file=ERR, all_threads=True)
                os.write(2, b'[diag] end of the exit() report\n')
            except Exception:                                   # noqa: BLE001
                pass

        cb = proto(on_exit)
        _KEEP.append(cb)
        rc = crt._crt_atexit(cb)
        say('C exit() hook registered, rc', rc)
    except Exception as exc:                                    # noqa: BLE001
        say('C exit() hook unavailable:', repr(exc))


def blas_facts():
    import numpy as np
    say('python', sys.version.replace('\n', ' '))
    say('numpy', np.__version__, 'cpus', os.cpu_count())
    for k in sorted(os.environ):
        if any(s in k.upper() for s in ('BLAS', 'OMP', 'MKL', 'THREADS',
                                        'NUMBER_OF_PROCESSORS')):
            say('env', k, '=', os.environ[k])
    try:
        cfg = np.__config__.CONFIG['Build Dependencies']['blas']
        say('blas', cfg.get('openblas configuration'))
    except Exception as exc:                                    # noqa: BLE001
        say('blas config unavailable:', repr(exc))
    try:
        import ctypes
        import glob
        libs = glob.glob(os.path.join(os.path.dirname(np.__file__), os.pardir,
                                      'numpy.libs', '*openblas*'))
        if libs:
            dll = ctypes.CDLL(os.path.abspath(libs[0]))
            for name in ('scipy_openblas_get_num_threads64_',
                         'scipy_openblas_get_num_procs64_',
                         'scipy_openblas_get_parallel64_'):
                try:
                    say(name, getattr(dll, name)())
                except Exception as exc:                        # noqa: BLE001
                    say(name, 'unavailable', repr(exc))
            try:
                f = dll.scipy_openblas_get_corename64_
                f.restype = ctypes.c_char_p
                say('corename', f())
            except Exception as exc:                            # noqa: BLE001
                say('corename unavailable', repr(exc))
    except Exception as exc:                                    # noqa: BLE001
        say('openblas calls unavailable:', repr(exc))


# -------------------------------------------------- the depth bake, traced

def trace_depth_bake():
    """Every step of a depth bake says when it starts and ends, per
    thread, so the last lines before a stop name the call each thread
    was inside."""
    from ..core import lights as L
    from ..core import raster as RA

    def wrap(mod, name):
        fn = getattr(mod, name)

        def traced(*a, **k):
            say('>', name)
            try:
                return fn(*a, **k)
            finally:
                say('<', name)
        traced.__name__ = name
        setattr(mod, name, traced)

    for name in ('clip_positions', 'frustum_keep', 'build_screen_tris'):
        wrap(RA, name)
    wrap(L, '_render_depth')
    wrap(L, '_run_depth_jobs')

    frag = RA.depth_fragments

    def traced_fragments(*a, **k):
        say('> depth_fragments')
        n = 0
        for item in frag(*a, **k):
            n += 1
            say('  depth_fragments batch', n, 'px', int(item[0].shape[0]))
            yield item
        say('< depth_fragments', n, 'batches')
    RA.depth_fragments = traced_fragments


def serial_depth_jobs():
    """The depth jobs one after another: the bake without its threads."""
    import concurrent.futures as fut

    class _Serial:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, fn, it):
            return [fn(x) for x in it]

    fut.ThreadPoolExecutor = _Serial
    say('ThreadPoolExecutor replaced: depth jobs run serially')


def lock_clip_positions():
    """One thread at a time inside the clip-space matmul."""
    from ..core import raster as RA
    inner = RA.clip_positions
    gate = threading.Lock()

    def clip_positions(verts, mvp):
        with gate:
            return inner(verts, mvp)
    RA.clip_positions = clip_positions
    say('clip_positions: one thread at a time')


def blasfree_clip_positions():
    """The clip-space product without BLAS (einsum's own loops)."""
    import numpy as np
    from ..core import raster as RA

    def clip_positions(verts, mvp):
        n = verts.shape[0]
        ph = np.empty((n, 4), dtype=np.float32)
        ph[:, :3] = verts
        ph[:, 3] = 1.0
        return np.einsum('nk,jk->nj', ph, np.asarray(mvp, dtype=np.float32))
    RA.clip_positions = clip_positions
    say('clip_positions: einsum, no BLAS')


def main(argv):
    case = argv[0] if argv else 'prefix'
    n = int(argv[1]) if len(argv) > 1 else 30
    if case == 'blas1':
        assert 'numpy' not in sys.modules
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
    arm()
    hook_c_exit()
    blas_facts()
    facts = _facts_fn()
    from . import test_render as T
    from . import utf8_console
    utf8_console()
    say('case', case, 'n', n, facts())
    if os.environ.get('DIAG_TRACE') == '1':
        say('tracing the depth bake per thread')
        trace_depth_bake()

    def run(fn, deadline=90):
        arm(deadline)
        t0 = time.time()
        print(fn.__name__, flush=True)
        try:
            fn()
        except Exception:                                       # noqa: BLE001
            import traceback
            traceback.print_exc()
            T.FAILS.append(fn.__name__)
        others = [t.name for t in threading.enumerate()
                  if t is not threading.main_thread()]
        say('done', fn.__name__, '%.2fs' % (time.time() - t0),
            'threads', others, facts())

    if case == 'prefix':
        order = [v for k, v in sorted(vars(T).items())
                 if k.startswith('test_')]
        for fn in order:
            run(fn, 240)
            if fn.__name__ == 'test_image_palette_road':
                break
    else:
        if case != 'highpoly':
            run(T.test_every_setting_does_what_it_says, 240)
        if case == 'serial':
            serial_depth_jobs()
        elif case == 'lock':
            lock_clip_positions()
        elif case == 'noblas':
            blasfree_clip_positions()
        for i in range(n):
            say('iteration', i + 1, 'of', n)
            run(T.test_high_poly_shadow_maps_build_in_parallel_and_exact)
    say('finished', case, 'FAILS', T.FAILS)
    faulthandler.cancel_dump_traceback_later()
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main(sys.argv[1:])
