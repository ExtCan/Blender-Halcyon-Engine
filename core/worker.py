"""Worker process for parallel rendering.

Runs in a plain Python interpreter with NumPy — no Blender. That is only
possible because everything under core/ and shaders/ is free of bpy imports,
which is the whole reason that boundary exists.

Protocol on stdin/stdout: a 4-byte big-endian length followed by a pickle.

    ('scene', scene, settings)  -> ('ok',)        stores the scene
    ('band', y0, y1)            -> ('band', arr)  renders those output rows
    ('quit',)                   -> exits

The scene is sent once and reused for every band and every frame that follows,
so the cost of shipping it is paid once rather than per tile.
"""

import os
import pickle
import struct
import sys

_STATE = {'scene': None, 'settings': None}

#: R254: the shared segments the scene in hand reads its shadow maps
#: from (name -> SharedMemory), and the ones a former scene left that
#: could not be closed yet (something still held a view)
_SEGMENTS = {}
_ZOMBIES = []
#: the segments the message being read mapped
_FRESH = set()

_SHARE_MAGIC = b'HALCYONMAPS1'


def _log(msg):
    """Append to the bootstrap's log, if one was asked for."""
    path = os.environ.get('HALCYON_WORKER_LOG')
    if not path:
        return
    try:
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(str(msg) + '\n')
    except Exception:                                           # noqa: BLE001
        pass


def _read(stream):
    head = stream.read(4)
    if not head or len(head) < 4:
        _log('read header got %d bytes: %r' % (len(head or b''), head))
        return None
    (size,) = struct.unpack('>I', head)
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    try:
        return _loads(bytes(buf))
    except Exception as exc:                                    # noqa: BLE001
        # the message arrived whole and the stream is in step: what
        # failed is its content (a shared segment that would not map).
        # That is an answer for the parent, not the end of this worker
        import traceback
        _log('unpickling a message RAISED %r' % (exc,))
        _log(traceback.format_exc())
        return ('unreadable', f'{type(exc).__name__}: {exc}')


def _attach(name, token):
    """The parent's shared segment `name`, mapped once per scene. It
    must start with the magic and the token the pickle carries: a block
    that does not is not the parent's (on Windows, opening a name that
    has just gone creates a fresh zeroed one)."""
    seg = _SEGMENTS.get(name)
    if seg is None:
        from multiprocessing import shared_memory
        seg = shared_memory.SharedMemory(name=name, track=False)
        head = bytes(seg.buf[:32])
        if head[:len(_SHARE_MAGIC)] != _SHARE_MAGIC \
                or head[16:32] != bytes(token):
            seg.close()
            raise IOError('the shared shadow-map segment %r is not the '
                          'one the scene names' % (name,))
        _SEGMENTS[name] = seg
    _FRESH.add(name)
    return seg


class _Unpickler(pickle.Unpickler):
    """R254: a scene's pickle may carry REFERENCES in place of its
    shadow-map planes (core/parallel.SharedMaps): a plane in the
    parent's shared segment comes back as a read-only view into it, a
    blank plane as this process's own."""

    def persistent_load(self, pid):                             # noqa: N802
        import numpy as np
        kind = pid[0]
        if kind == 'halcyon_shm':
            _k, name, token, off, shape, dtype = pid
            seg = _attach(name, token)
            a = np.ndarray(tuple(shape), np.dtype(dtype), buffer=seg.buf,
                           offset=int(off))
            a.flags.writeable = False
            return a
        if kind == 'halcyon_blank':
            from . import lights as _lights
            return _lights._blank_plane(int(pid[1]), float(pid[2]))
        raise pickle.UnpicklingError('unknown reference %r' % (kind,))


def _loads(data):
    import io
    _FRESH.clear()
    return _Unpickler(io.BytesIO(data)).load()


def _release_segments():
    """Let go of the shared maps of the scene that was just replaced:
    every segment the message in hand did not map. The maps parked in
    this process's cache go first (they are views into it; the new
    scene's are adopted after), then the mappings. A mapping something
    still holds a view of stays for the next try: nothing reads it
    again, and it ends with the process at the latest."""
    stale = [n for n in _SEGMENTS if n not in _FRESH]
    if not stale and not _ZOMBIES:
        return
    try:
        from . import lights as _lights
        _lights.clear_shadow_cache()
    except Exception as exc:                                    # noqa: BLE001
        _log('clearing the shadow cache RAISED %r' % (exc,))
    import gc
    gc.collect()
    pending = [_SEGMENTS.pop(n) for n in stale] + _ZOMBIES[:]
    del _ZOMBIES[:]
    for seg in pending:
        try:
            seg.close()
        except BufferError:
            _ZOMBIES.append(seg)
        except Exception as exc:                                # noqa: BLE001
            _log('closing a shared segment RAISED %r' % (exc,))
    _log('shared segments: %d mapped, %d waiting to close'
         % (len(_SEGMENTS), len(_ZOMBIES)))


class _RawOut:
    """Write straight to a file descriptor.

    No buffering, no wrapper whose lifetime can end the stream. Every previous
    attempt at this protocol went through a BufferedWriter borrowed from
    sys.stdout, and each time the failure looked like a clean end of stream.
    A descriptor has none of that behaviour.
    """

    __slots__ = ('fd',)

    def __init__(self, fd):
        self.fd = fd

    def write(self, data):
        view = memoryview(data)
        while view:
            written = os.write(self.fd, view)
            view = view[written:]

    def flush(self):
        pass


def _write(stream, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack('>I', len(payload)))
    stream.write(payload)
    stream.flush()


def main():
    import os

    stdin = sys.stdin.buffer
    # Duplicate the descriptor rather than borrowing sys.stdout's buffer.
    # Reassigning sys.stdout drops the last reference to the original wrapper,
    # and when it is collected it closes the pipe underneath -- the parent then
    # sees EOF and the worker exits cleanly having said nothing at all.
    # keep the original wrapper alive as well as duplicating its descriptor:
    # collecting it closes the pipe underneath, which is the bug this replaced
    sys.__halcyon_stdout__ = sys.stdout
    try:
        fd = os.dup(sys.stdout.fileno())
        if hasattr(os, 'set_inheritable'):
            os.set_inheritable(fd, False)
        stdout = _RawOut(fd)
        _log('protocol stream is raw fd %d' % fd)
    except Exception as exc:                                    # noqa: BLE001
        _log('os.dup failed (%r), falling back to sys.stdout.buffer' % (exc,))
        stdout = sys.stdout.buffer
    # anything printed by the renderer must not land in the protocol stream
    sys.stdout = sys.stderr
    _log('loop start, stdin=%r' % (stdin,))
    while True:
        try:
            msg = _read(stdin)
        except Exception as exc:                                # noqa: BLE001
            # a read error used to break silently, which is indistinguishable
            # from a clean end of stream -- and that ambiguity cost four rounds
            import traceback
            _log('read RAISED %r' % (exc,))
            _log(traceback.format_exc())
            break
        if msg is None:
            _log('end of stream, leaving')
            break
        _log('got message %r' % (msg[0],))
        kind = msg[0]
        try:
            if kind == 'quit':
                break
            if kind == 'scene':
                _STATE['scene'] = msg[1]
                _STATE['settings'] = msg[2]
                # the scene this one replaces may have read its maps
                # from a shared segment: unmap it
                _release_segments()
                # R254: the parent baked the shadow maps once and the
                # lamps carry them; parked under their keys here, this
                # process's own build finds each one instead of
                # rasterising the whole set again for its band
                try:
                    from . import lights as _lights
                    _lights.adopt_shadow_maps(msg[1])
                except Exception as exc:                        # noqa: BLE001
                    _log('adopting the shadow maps RAISED %r' % (exc,))
                _write(stdout, ('ok',))
            elif kind == 'band':
                from . import render as core_render
                arr = core_render.render(_STATE['scene'], _STATE['settings'],
                                         band=(msg[1], msg[2]))
                # the array travels as raw bytes with its shape alongside.
                # Pickling it costs the parent interpreter-lock time that
                # cannot overlap with the other workers still running.
                import numpy as _np
                arr = _np.ascontiguousarray(arr, dtype=_np.float32)
                _write(stdout, ('band_raw', arr.shape, arr.tobytes()))
            elif kind == 'ping':
                _write(stdout, ('ok',))
                _log('ping answered')
            elif kind == 'unreadable':
                _write(stdout, ('error', 'the message could not be read: '
                                + str(msg[1])))
            else:
                _write(stdout, ('error', f'unknown message {kind!r}'))
        except Exception as exc:                                # noqa: BLE001
            import traceback
            _log('handling %r RAISED %r' % (kind, exc))
            _log(traceback.format_exc())
            traceback.print_exc(file=sys.stderr)
            try:
                _write(stdout, ('error', f'{type(exc).__name__}: {exc}'))
            except Exception:                                   # noqa: BLE001
                break


if __name__ == '__main__':
    main()
