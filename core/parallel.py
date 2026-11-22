"""A pool of real worker processes, for splitting a frame across cores.

Threads help where NumPy releases the GIL, which is most of the array work, but
not where the time goes into Python itself — node evaluation, the per-material
dispatch, the shading context. Separate processes have no shared interpreter
lock at all.

This is only possible because core/ and shaders/ import nothing from bpy: a
worker is a plain Python interpreter with NumPy, and Blender ships one. The pool
is deliberately conservative — if anything at all goes wrong finding an
interpreter, starting a worker or talking to one, it reports why and the caller
renders in-process instead. A slow render is a far better failure than none.
"""

import os
import pickle
import struct
import subprocess
import queue
import threading

import numpy as np
import sys

# The child is told where to import from with PYTHONPATH rather than by
# editing sys.path, which an extension may not do.
# Written to a file rather than passed with -c. On Windows a -c string reaches
# the child through the shell's quoting rules, and when that goes wrong the
# child exits cleanly having done nothing -- which is indistinguishable from a
# closed pipe, and cost three releases to tell apart. A file has no quoting.
BOOTSTRAP_SOURCE = """import os
import sys
import traceback

# The worker has failed four times with 'exited cleanly having said nothing',
# which is the least informative failure there is. So it keeps a log: every
# step is recorded before it is attempted, and the parent reads the file when a
# worker will not answer. Guessing has been more expensive than logging.
LOG = os.environ.get('HALCYON_WORKER_LOG')


def note(msg):
    if not LOG:
        return
    try:
        with open(LOG, 'a', encoding='utf-8') as fh:
            fh.write(str(msg) + chr(10))
    except Exception:
        pass


note('bootstrap start ' + sys.executable)
note('version ' + sys.version.replace(chr(10), ' '))
note('stdin  ' + repr(sys.stdin))
note('stdout ' + repr(sys.stdout))
try:
    note('stdin fileno ' + repr(sys.stdin.fileno()))
except Exception as exc:
    note('stdin fileno FAILED ' + repr(exc))
try:
    import numpy
    note('numpy ' + numpy.__version__)
except Exception:
    note('numpy import FAILED')
    note(traceback.format_exc())
    raise
root = os.environ.get('HALCYON_WORKER_ROOT')
if root:
    sys.path.insert(0, root)
pkg = os.environ.get('HALCYON_WORKER_PKG')
alias = os.environ.get('HALCYON_WORKER_ALIAS')
note('root  ' + repr(root))
note('pkg   ' + repr(pkg))
note('alias ' + repr(alias))
if alias and alias != pkg:
    # Make the package answer to the name it had inside Blender, so pickles
    # made there resolve here. A finder rather than a fixed list, because we
    # cannot know in advance which submodules a pickle will reach for.
    import importlib
    import types
    from importlib.machinery import ModuleSpec

    class _AliasLoader(object):
        def __init__(self, module):
            self.module = module

        def create_module(self, spec):
            return self.module

        def exec_module(self, module):
            pass

    class _AliasFinder(object):
        def __init__(self, alias_name, real_name):
            self.alias = alias_name
            self.real = real_name

        def find_spec(self, fullname, path=None, target=None):
            # pickle imports the top of the dotted path first, so the parents
            # of the alias have to exist as well: 'bl_ext' and
            # 'bl_ext.user_default' before 'bl_ext.user_default.halcyon'.
            if self.alias.startswith(fullname + '.'):
                stub = types.ModuleType(fullname)
                stub.__path__ = []
                return ModuleSpec(fullname, _AliasLoader(stub),
                                  is_package=True)
            if fullname != self.alias and not fullname.startswith(self.alias + '.'):
                return None
            suffix = fullname[len(self.alias):]
            try:
                module = importlib.import_module(self.real + suffix)
            except ImportError:
                return None
            return ModuleSpec(fullname, _AliasLoader(module),
                              is_package=hasattr(module, '__path__'))

    sys.meta_path.insert(0, _AliasFinder(alias, pkg))
    note('alias finder installed: ' + alias + ' -> ' + pkg)

try:
    mod = __import__(pkg + '.core.worker', fromlist=['main'])
except Exception:
    note('import FAILED')
    note(traceback.format_exc())
    raise
note('entering main')
try:
    mod.main()
    note('main returned normally')
except Exception:
    note('main RAISED')
    note(traceback.format_exc())
    raise
"""


def _bootstrap_path():
    import hashlib
    import tempfile
    tag = hashlib.md5(BOOTSTRAP_SOURCE.encode('utf-8')).hexdigest()[:10]
    path = os.path.join(tempfile.gettempdir(), 'halcyon_worker_%s.py' % tag)
    if not os.path.exists(path):
        tmp = path + '.%d' % os.getpid()
        with open(tmp, 'w', encoding='utf-8') as fh:
            fh.write(BOOTSTRAP_SOURCE)
        try:
            os.replace(tmp, path)
        except OSError:
            pass
    return path


def find_interpreter():
    """A Python executable with NumPy. Blender bundles one next to sys.prefix."""
    cands = []
    ver = f'python{sys.version_info.major}.{sys.version_info.minor}'
    for sub in (('bin', 'python.exe'), ('bin', f'{ver}.exe'), ('python.exe',),
                ('bin', ver), ('bin', 'python3'), ('bin', 'python')):
        cands.append(os.path.join(sys.prefix, *sub))
    base = os.path.basename(sys.executable).lower()
    if base.startswith('python'):
        cands.append(sys.executable)
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def package_location():
    """(parent directory, package name) for importing this add-on in a worker."""
    here = os.path.dirname(os.path.abspath(__file__))        # .../<pkg>/core
    pkg_dir = os.path.dirname(here)                           # .../<pkg>
    return os.path.dirname(pkg_dir), os.path.basename(pkg_dir)


def import_name():
    """What this package is called *inside Blender*.

    Installed as an extension it is `bl_ext.user_default.halcyon_render`, and
    every dataclass pickled from it carries that module path. A worker that
    imports the same code as plain `halcyon_render` cannot resolve those names,
    and unpickling the scene fails with `No module named 'bl_ext'` -- which for
    five releases looked like the worker exiting for no reason.
    """
    return __name__.rsplit('.core.parallel', 1)[0]


#: how long recv() sleeps between looks at the cancel flag
SLICE = 0.25
#: a worker that cannot answer a ping in this long never started
HANDSHAKE_DEADLINE = 60.0
#: a band that takes longer than this is not what the pool is for: the
#: frame falls back to in-process rendering and says so. A cancel (Esc,
#: undo, the next render) ends the wait within a SLICE, long before
BAND_DEADLINE = 3600.0


#: the most bytes of baked shadow maps a scene upload carries (the
#: message length is 32 bits, and past this the transfer costs more
#: than the workers' own bakes)
POOL_MAP_BYTES = 1024 * 1024 * 1024


class WorkerCancelled(Exception):
    """The caller's cancel flag went up while a worker was busy."""


# ---------------------------------------------- the maps, shared not copied
#
# R254: the parent bakes the frame's shadow maps once and the workers
# adopt them -- but they travelled inside the scene's pickle, so two
# 2048 cubes were 154 MB written down four pipes and unpickled four
# times (1.1 s of a cold frame, more than a traced pool frame), and each
# worker then built its own reach pyramids for the sized lamps.
#
# Now the depth planes, and the pyramids the parent builds once, are
# copied into ONE shared-memory segment (multiprocessing.shared_memory)
# and the scene's pickle carries a reference in place of each array
# (pickle's persistent ids); a worker maps the segment and its maps are
# read-only views into it. Nothing else about the hand-over changes: the
# lamps still carry their maps and keys, a worker still parks them
# (lights.adopt_shadow_maps).
#
# LIFETIME. The parent creates the segment, holds it while the workers
# receive the scene, and closes and unlinks it in a `finally` as soon as
# every worker has answered -- cancel and failure included. A worker
# that answered holds its own mapping, which keeps the memory alive on
# every platform: POSIX keeps an unlinked segment until its last mapping
# goes, Windows keeps a named mapping until its last handle goes (there
# `unlink` does nothing and the parent's handle is what keeps the name
# alive UNTIL the workers have opened it -- hence the order). A worker
# drops its mapping when the next scene arrives, or when it exits. The
# segment starts with a token the pickle repeats: a worker that mapped
# anything else (on Windows, opening a name that has just gone creates
# a fresh zeroed block) refuses it.
#
# FALLBACK. Shared memory needs Python 3.13 (`track=False`: neither side
# may hand the segment to multiprocessing's resource tracker, a helper
# process the workers are not children of) and an OS that grants it. Any
# failure -- creating, attaching, a worker's refusal -- is named once on
# the console and the scene goes down the pipes exactly as before, for
# that frame and for the rest of the session.

#: False sends the maps through the pipes as before (a switch for tests
#: and for trouble)
SHARE_MAPS = True

#: why shared maps are off for the session (None: they are on)
_SHARE_OFF = None

#: what the hand-over did since the counters were last zeroed: bytes of
#: maps and pyramids placed in shared segments, bytes of scene pickle
#: sent down the pipes (per worker), uploads by road. For the tests and
#: the probes, never read by the engine
SHARE_WORK = {'shared_bytes': 0, 'pipe_bytes': 0, 'shared': 0, 'piped': 0}

_SHARE_MAGIC = b'HALCYONMAPS1'
_SHARE_HEAD = 64
_SHARE_ALIGN = 64


def _share_off(why):
    """Shared maps failed: say why, once, and stay on the pipes."""
    global _SHARE_OFF
    if _SHARE_OFF is None:
        _SHARE_OFF = str(why)
        print('[Halcyon] worker pool: the shadow maps could not be shared '
              f'with the workers ({why}); they are sent through the pipes '
              'for the rest of this session, as before')


def _shm_room(size):
    """Raise OSError when the tmpfs behind POSIX shared memory on Linux
    (/dev/shm) has no room for `size` bytes and as much again. Where
    there is no such directory (Windows, macOS) the OS itself answers
    when the segment is created."""
    try:
        vfs = os.statvfs('/dev/shm')
    except (AttributeError, OSError):
        return
    free = int(vfs.f_bavail) * int(vfs.f_frsize)
    if free < 2 * int(size):
        raise OSError(28, f'/dev/shm has {free // (1024 * 1024)} MB free '
                          f'for a segment of {size // (1024 * 1024)} MB')


class SharedMaps:
    """The scene's shadow-map planes (and reach pyramids) in one shared
    segment: `ids` maps id(array) to the reference its pickle carries.
    The parent's own arrays are not touched -- the segment holds a copy
    and the lamps keep the maps the cache serves."""

    def __init__(self, scene):
        from multiprocessing import shared_memory
        from . import lights as LI
        self.seg = None
        self.ids = {}
        self.nbytes = 0
        blanks = list(LI._BLANK_PLANES.values())
        arrays = []
        seen = set()

        def add(a):
            if not isinstance(a, np.ndarray) or id(a) in seen:
                return
            seen.add(id(a))
            if any(a is b for b in blanks):
                # the one read-only plane all blank maps of a size
                # share: a worker has its own
                self.ids[id(a)] = ('halcyon_blank', int(a.shape[0]),
                                   float(a.flat[0]))
            elif a.dtype == np.float32 and a.flags.c_contiguous and a.size:
                arrays.append(a)

        for light in (getattr(scene, 'lights', None) or ()):
            sm = getattr(light, 'shadow_map', None)
            if sm is None:
                continue
            for face in (getattr(sm, 'faces', None) or [sm]):
                add(getattr(face, 'depth', None))
            for block in (getattr(sm, 'pyr', None) or ()):
                add(block)
        if not arrays:
            return
        offs = []
        size = _SHARE_HEAD
        for a in arrays:
            offs.append(size)
            size += -(-a.nbytes // _SHARE_ALIGN) * _SHARE_ALIGN
        self.token = os.urandom(16)
        _shm_room(size)
        self.seg = shared_memory.SharedMemory(create=True, size=size,
                                              track=False)
        try:
            # On Linux the segment is a file on a tmpfs (/dev/shm), and
            # a tmpfs hands out its pages on first WRITE: in a container
            # whose /dev/shm is 64 MB the copy below would die on a bus
            # error half way through a 154 MB set. Asking for every page
            # now fails cleanly instead (ENOSPC), and the maps go down
            # the pipes
            fd = getattr(self.seg, '_fd', -1)
            if hasattr(os, 'posix_fallocate') and isinstance(fd, int) \
                    and fd >= 0:
                os.posix_fallocate(fd, 0, size)
            buf = self.seg.buf
            buf[:len(_SHARE_MAGIC)] = _SHARE_MAGIC
            buf[16:32] = self.token
            for a, off in zip(arrays, offs):
                # (the temporary view is gone before the next statement:
                # the segment can only close with no view left on it)
                np.ndarray(a.shape, a.dtype, buffer=buf, offset=off)[...] = a
                self.ids[id(a)] = ('halcyon_shm', self.seg.name, self.token,
                                   int(off), tuple(a.shape), a.dtype.str)
            del buf
        except BaseException:
            self.release()
            raise
        # the arrays stay referenced while their ids stand for them
        self._keep = arrays
        self.nbytes = int(sum(a.nbytes for a in arrays))

    def dumps(self, obj):
        """`obj` pickled with each shared array as its reference."""
        import io
        ids = self.ids

        class _Pickler(pickle.Pickler):
            def persistent_id(self, o):                         # noqa: N802
                if type(o) is np.ndarray:
                    return ids.get(id(o))
                return None
        out = io.BytesIO()
        _Pickler(out, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
        return out.getvalue()

    def release(self):
        """Close and unlink the parent's side. Idempotent; never raises
        (a worker that mapped the segment keeps its memory)."""
        seg, self.seg = self.seg, None
        if seg is None:
            return
        try:
            seg.close()
        except Exception:                                       # noqa: BLE001
            pass
        try:
            seg.unlink()
        except Exception:                                       # noqa: BLE001
            pass


def share_maps(scene):
    """A `SharedMaps` for the scene's baked maps, or None: nothing to
    share, sharing switched off, or it failed (named once: `_share_off`)."""
    if not SHARE_MAPS or _SHARE_OFF is not None:
        return None
    if sys.version_info < (3, 13):
        _share_off('shared memory without a resource tracker needs Python '
                   f'3.13, this is {sys.version_info[0]}.'
                   f'{sys.version_info[1]}')
        return None
    try:
        shared = SharedMaps(scene)
    except Exception as exc:                                    # noqa: BLE001
        _share_off(f'{type(exc).__name__}: {exc}')
        return None
    if shared.seg is None:
        return None
    return shared


class Worker:
    def __init__(self, exe, parent, pkg):
        env = dict(os.environ)
        env.pop('PYTHONHOME', None)
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        existing = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = (parent + os.pathsep + existing) if existing else parent
        env['HALCYON_WORKER_ROOT'] = parent
        env['HALCYON_WORKER_PKG'] = pkg
        env['HALCYON_WORKER_ALIAS'] = import_name()
        import tempfile
        self.log = os.path.join(tempfile.gettempdir(),
                                'halcyon_worker_%d_%d.log'
                                % (os.getpid(), id(self) & 0xffff))
        try:
            if os.path.exists(self.log):
                os.remove(self.log)
        except OSError:
            pass
        env['HALCYON_WORKER_LOG'] = self.log
        self.bootstrap = _bootstrap_path()
        # R253 (field): the child's stderr goes to its LOG FILE, never a
        # pipe. It used to be stderr=PIPE, read only after a failure --
        # and the renderer prints inside every band (worker.py routes
        # print() to stderr so the protocol stream stays clean), so a
        # persistent worker filled that pipe after enough frames (64 KiB
        # on Linux, a few KiB on Windows), blocked inside its own print,
        # never answered, and the parent's recv() below waited forever.
        # An F12 job that never ends greys every redo panel and refuses
        # undo / redo for the session, and Ctrl+Z then joins that thread
        # and hangs the application
        try:
            self._errfh = open(self.log, 'ab')
            err = self._errfh
        except OSError:
            self._errfh = None
            err = subprocess.DEVNULL
        self.proc = subprocess.Popen(
            [exe, self.bootstrap], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=err, env=env,
            cwd=parent)
        self.lock = threading.Lock()
        self.alive = True
        # replies arrive through a reader thread and a queue, so recv()
        # waits in slices and answers a cancel (Esc, undo's job kill, the
        # next F12) or a deadline instead of a read that nothing can end
        self._inbox = queue.Queue()
        self._reader = threading.Thread(
            target=self._read_loop, name='halcyon-worker-reader',
            daemon=True)
        self._reader.start()

    def _read_loop(self):
        out = self.proc.stdout
        try:
            while True:
                head = out.read(4)
                if not head or len(head) < 4:
                    self._inbox.put(('eof', 'worker closed the connection'))
                    return
                (size,) = struct.unpack('>I', head)
                buf = bytearray()
                while len(buf) < size:
                    chunk = out.read(size - len(buf))
                    if not chunk:
                        self._inbox.put(('eof', 'worker closed mid-message'))
                        return
                    buf.extend(chunk)
                self._inbox.put(('msg', bytes(buf)))
        except Exception as exc:                                # noqa: BLE001
            self._inbox.put(('eof', f'{type(exc).__name__}: {exc}'))

    def send(self, msg):
        self.send_packed(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))

    def send_packed(self, payload):
        """Send an already pickled message (one pickle of a scene serves
        every worker)."""
        self.proc.stdin.write(struct.pack('>I', len(payload)))
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def recv(self, cancel=None, deadline=None):
        """The next reply. Waits in slices: `cancel()` true ends it with
        WorkerCancelled, a `deadline` (seconds) with IOError, a worker
        that exited with IOError -- never a read that nothing can end."""
        import time as _time
        t_end = None if deadline is None else \
            _time.monotonic() + float(deadline)
        while True:
            try:
                kind, payload = self._inbox.get(timeout=SLICE)
            except queue.Empty:
                if cancel is not None and cancel():
                    raise WorkerCancelled(
                        'the render was cancelled while a worker was busy')
                if t_end is not None and _time.monotonic() > t_end:
                    raise IOError(
                        f'worker did not answer within {deadline:.0f} s')
                if self.proc.poll() is not None and self._inbox.empty():
                    raise IOError(
                        f'worker exited with code {self.proc.returncode}')
                continue
            if kind == 'eof':
                raise IOError(str(payload))
            return pickle.loads(payload)

    def call(self, msg, cancel=None, deadline=None):
        with self.lock:
            try:
                self.send(msg)
                return self.recv(cancel=cancel, deadline=deadline)
            except WorkerCancelled:
                raise
            except Exception as exc:
                # a worker that dies on startup says why in its log, and
                # that is the only thing that makes the failure diagnosable
                raise IOError(str(exc) + self.stderr_tail()) from exc

    def stderr_tail(self, limit=400):
        """What the child said (its stderr lands in its log file)."""
        try:
            if self.proc.poll() is None:
                # alive but not answering: kill it so the log is complete
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
                except Exception:
                    return ' | worker is alive but did not answer'
                return (' | worker was stopped for not answering'
                        + self.log_tail(limit))
            tail = f' | worker exited with code {self.proc.returncode}'
            return tail + self.log_tail(limit)
        except Exception:
            return ''

    def log_tail(self, limit=600):
        """What the child recorded about its own startup."""
        try:
            with open(self.log, encoding='utf-8') as fh:
                text = fh.read().strip()
            if not text:
                return ' | worker log is empty (it never started)'
            return ' | worker log: ' + text.replace(chr(10), ' / ')[-limit:]
        except FileNotFoundError:
            return ' | no worker log was written (the bootstrap never ran)'
        except Exception:
            return ''

    def close(self):
        self.alive = False
        try:
            self.send(('quit',))
        except Exception:                                       # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=2)
        except Exception:                                       # noqa: BLE001
            try:
                self.proc.kill()
            except Exception:                                   # noqa: BLE001
                pass
        try:
            if getattr(self, '_errfh', None) is not None:
                self._errfh.close()
        except Exception:                                       # noqa: BLE001
            pass


class Pool:
    """Persistent workers. Keeping them alive across frames matters: starting an
    interpreter and importing NumPy costs a good fraction of a second, which
    would swamp the saving on a single frame."""

    def __init__(self, count):
        self.workers = []
        self.error = None
        self._scene_key = None
        exe = find_interpreter()
        if exe is None:
            self.error = ("no Python interpreter found to run workers "
                          f"(looked under {sys.prefix})")
            return
        parent, pkg = package_location()
        self.interpreter = exe
        self.bootstrap = (parent, pkg)
        for _ in range(count):
            try:
                w = Worker(exe, parent, pkg)
                reply = w.call(('ping',), deadline=HANDSHAKE_DEADLINE)
                if reply[0] != 'ok':
                    raise IOError(f'worker refused handshake: {reply!r}')
                self.workers.append(w)
            except Exception as exc:                            # noqa: BLE001
                self.error = (f'{type(exc).__name__}: {exc}'
                              f' | interpreter {exe}'
                              f' | importing {pkg} from {parent}'
                              f' | bootstrap {_bootstrap_path()}')
                self.close()
                return

    def ok(self):
        return bool(self.workers) and self.error is None

    def upload(self, scene, settings, key, cancel=None):
        if key is not None and key == self._scene_key:
            return True
        # R254: the baked maps go in one shared segment and the pickle
        # carries references (see the section note above). The parent
        # holds the segment until every worker has answered, then lets
        # go of it whatever happened; a failure is named and the scene
        # is sent once more with the maps inside, as it always was
        shared = share_maps(scene)
        if shared is not None:
            try:
                payload = shared.dumps(('scene', scene, settings))
                self.error = None
                if self._send_scene(payload, cancel):
                    SHARE_WORK['shared'] += 1
                    SHARE_WORK['shared_bytes'] += shared.nbytes
                    SHARE_WORK['pipe_bytes'] += len(payload)
                    self._scene_key = key
                    return True
                why = self.error or 'a worker refused the shared maps'
            except WorkerCancelled:
                raise
            except Exception as exc:                            # noqa: BLE001
                why = f'{type(exc).__name__}: {exc}'
            finally:
                shared.release()
            self._scene_key = None
            self.error = None
            _share_off(why)
            if not all(w.proc.poll() is None for w in self.workers):
                self.error = f'scene upload failed: {why}'
                return False
        # R254: ONE pickle for every worker (the scene now carries the
        # baked shadow maps -- render_parallel -- and was pickled once
        # per worker), every worker sent to before any is waited for, so
        # one unpacks while the next receives
        payload = pickle.dumps(('scene', scene, settings),
                               protocol=pickle.HIGHEST_PROTOCOL)
        if not self._send_scene(payload, cancel):
            return False
        SHARE_WORK['piped'] += 1
        SHARE_WORK['pipe_bytes'] += len(payload)
        self._scene_key = key
        return True

    def _send_scene(self, payload, cancel=None):
        """Send one pickled scene to every worker and collect the
        answers: True when all took it (else `self.error` says why)."""
        issued = []
        for w in self.workers:
            try:
                w.send_packed(payload)
                issued.append(w)
            except Exception as exc:                            # noqa: BLE001
                self.error = ('scene upload failed: '
                              f'{type(exc).__name__}: {exc}'
                              + w.stderr_tail())
                break
        ok = len(issued) == len(self.workers)
        for w in issued:
            try:
                reply = w.recv(cancel=cancel, deadline=BAND_DEADLINE)
            except WorkerCancelled:
                raise
            except Exception as exc:                            # noqa: BLE001
                self.error = ('scene upload failed: '
                              f'{type(exc).__name__}: {exc}'
                              + w.stderr_tail())
                ok = False
                continue
            if reply[0] != 'ok':
                self.error = f'scene upload failed: {reply!r}'
                ok = False
        return ok

    def render_bands(self, bands, cancel=None):
        """Farm out (y0, y1) ranges and return the arrays in the same order.

        `cancel` is looked at between reply slices; when it goes up the
        pool closes (its workers are mid-band and out of step with the
        protocol) and WorkerCancelled propagates to the caller.
        """
        # No threads: requests for a round go out to every worker first, then
        # the replies are collected. The workers still run at the same time --
        # that is the entire point -- but this process only ever does one thing
        # at once, which is what an extension is allowed to do.
        out = [None] * len(bands)
        errors = []
        n_workers = len(self.workers)
        for start in range(0, len(bands), n_workers):
            batch = list(enumerate(bands))[start:start + n_workers]
            issued = []
            for (i, (y0, y1)), worker in zip(batch, self.workers):
                try:
                    worker.send(('band', y0, y1))
                    issued.append((i, worker))
                except Exception as exc:                        # noqa: BLE001
                    errors.append(f'{type(exc).__name__}: {exc}')
            for i, worker in issued:
                try:
                    reply = worker.recv(cancel=cancel, deadline=BAND_DEADLINE)
                except WorkerCancelled:
                    self.close()
                    raise
                except Exception as exc:                        # noqa: BLE001
                    errors.append(f'{type(exc).__name__}: {exc}'
                                  + worker.stderr_tail())
                    continue
                if reply[0] == 'band_raw':
                    # raw bytes plus shape: pickling the array costs the parent
                    # interpreter-lock time it cannot overlap with the other
                    # workers still rendering
                    shape, blob = reply[1], reply[2]
                    out[i] = np.frombuffer(blob, dtype=np.float32).reshape(shape)
                elif reply[0] == 'band':
                    out[i] = reply[1]
                else:
                    errors.append(str(reply)[:200])
                    continue
            if errors:
                break
        if errors or any(a is None for a in out):
            self.error = errors[0] if errors else 'a band came back empty'
            return None
        return out

    def close(self):
        for w in self.workers:
            w.close()
        self.workers = []


def _stderr_tail(proc, limit=300):
    if proc is None:
        return ''
    try:
        proc.stdout.close()
        data = proc.stderr.read() or b''
        return data.decode('utf-8', 'replace').strip()[-limit:]
    except Exception:                                           # noqa: BLE001
        return ''


_POOL = None
_POOL_SIZE = 0


def get_pool(count):
    global _POOL, _POOL_SIZE
    if _POOL is not None and _POOL_SIZE == count and _POOL.ok():
        return _POOL
    shutdown()
    _POOL = Pool(count)
    _POOL_SIZE = count
    return _POOL


def shutdown():
    global _POOL, _POOL_SIZE
    if _POOL is not None:
        _POOL.close()
    _POOL = None
    _POOL_SIZE = 0


def render_parallel(scene, settings, workers, scene_key=None, progress=None,
                    cancel=None):
    """Render a frame across worker processes.

    Always returns (image, error). A None image means "render this in-process
    instead" and is a normal outcome, not a failure: a single-core machine, a
    locked-down Python, or a scene that will not pickle should all still render.

    `cancel`, when given, is a callable looked at while the workers are busy
    (Blender's test_break): once it answers true the pool is shut down and
    WorkerCancelled propagates -- the ONE outcome that is not an in-process
    retry, because the caller asked for no frame at all.

    """
    import numpy as np

    H = max(int(settings.resolution_y), 1)
    W = max(int(settings.resolution_x), 1)
    count = max(1, min(int(workers), 64))
    if count < 2:
        return None, 'only one worker requested'
    # R253: a render region bands only the rect's rows (the workers'
    # render() applies the rect's columns itself and zeroes the rest);
    # the size gates then judge the rect's pixel count, not the frame's
    from .render import region_pixels
    rect = region_pixels(settings, W, H)
    ry0, ry1 = (0, H) if rect is None else (rect[1], rect[3])
    H_eff = ry1 - ry0
    W_eff = W if rect is None else (rect[2] - rect[0])
    if H_eff < 4 * count:
        return None, 'frame too short to split usefully'
    if W_eff * H_eff < 64 * 1024:
        # below this the pickling and pipe traffic cost more than the split saves
        return None, 'frame too small to be worth splitting'

    pool = get_pool(count)
    if not pool.ok():
        return None, pool.error

    # One band per worker, not three. Every band repeats the fixed cost of a
    # render call -- projecting the vertices, preparing the light lookups --
    # and with a scissor keeping the rasterisation proportional there is little
    # left to load-balance. Three bands each made the pool slower than not
    # using it at all.
    n_bands = min(count, H_eff)
    edges = [ry0 + round(i * H_eff / n_bands) for i in range(n_bands + 1)]
    bands = [(edges[i], edges[i + 1]) for i in range(n_bands)
             if edges[i + 1] > edges[i]]

    # R254: the shadow maps are baked ONCE, here, and travel with the
    # scene. Every worker used to bake the whole set for its own band --
    # four bakes on the same cores, a cold 2048 frame at twice its
    # in-process time -- because a map is not a band's: it is the
    # frame's. A set too large for one message stays behind and the
    # workers bake their own, as before
    if scene_key is None or scene_key != pool._scene_key:
        try:
            from .render import prebake_shadows
            baked = prebake_shadows(scene, settings, limit=POOL_MAP_BYTES)
            if baked and SHARE_MAPS and _SHARE_OFF is None \
                    and sys.version_info >= (3, 13):
                # the reach pyramids of the lamps whose lookup reads one
                # are built here once and shared with the maps (every
                # worker built its own, for every such lamp). Only where
                # the maps are shared: down the pipes they would be a
                # quarter more bytes to copy four times
                from . import lights as _lights
                _lights.build_map_pyramids(scene, settings)
        except Exception:                                       # noqa: BLE001
            pass
    try:
        if not pool.upload(scene, settings, scene_key, cancel=cancel):
            return None, pool.error
        if progress:
            progress(0.15, f'Rendering across {len(pool.workers)} processes')
        parts = pool.render_bands(bands, cancel=cancel)
    except WorkerCancelled:
        shutdown()
        raise
    except Exception as exc:                                    # noqa: BLE001
        return None, f'{type(exc).__name__}: {exc}'
    if parts is None:
        return None, pool.error
    joined = np.concatenate(parts, axis=0)
    # R254: the workers send back pixels only, and the in-process road
    # sets the light shafts' screen anchors inside render() -- so a
    # pooled F12 handed the post chain no sources and dropped every
    # lamp's shafts. The anchors are a pure function of the lamps and
    # the camera (no buffer is read), so the parent derives them, with
    # the Y-shear flag render() sets before it builds the same matrix
    try:
        from .render import camera_matrices, shaft_sources, yshear_active
        if scene.camera is not None:
            scene.camera._yshear = yshear_active(scene.camera, settings)
        scene.last_shafts = shaft_sources(
            scene, settings, camera_matrices(scene.camera, W, H)[2])
    except Exception:                                           # noqa: BLE001
        scene.last_shafts = None
    if rect is None:
        return joined, None
    # R253: the rect's rows land in a zero full-frame canvas at y0 -- the
    # in-process region frame's own shape and zeros, so the pool's pixels
    # stay the in-process pixels
    canvas = np.zeros((H, W) + tuple(joined.shape[2:]), np.float32)
    canvas[ry0:ry0 + joined.shape[0]] = joined
    return canvas, None
