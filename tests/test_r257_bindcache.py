"""R257: Blender's GL texture-unit cache, refreshed at the bind door.

The round's driver sweeps (Blender 5.3.1, OpenGL, Mesa llvmpipe) saw a
preset's whole frame rasterise to nothing now and then -- zero covered
pixels, so the frame never shaded and the real-time road refused it with
no reason -- or to part of itself; different presets in different sweeps,
never in a short one (gpu/device.py, 'the texture-unit cache, refreshed').
Blender's GLStateManager::texture_bind skips a bind whose texture name
(and sampler state; every Halcyon texture keeps the default one) equals
the one its cache holds for that unit; ~GLTexture clears the cache
only on a thread with a GL context, and the textures a render's worker
drops die on the worker, which has none; a context activation deletes the
orphans, the driver recycles their names, and a texture drawing a recycled
name is then bound to the unit that cached it as a redundant bind -- the
unit keeps the old texture, or none.

The fake device binds by name and cannot see any of it, so this file
models the driver from Blender's own source -- gl_state.cc (texture_bind,
texture_unbind, texture_bind_temp, texture_bind_apply's multi-bind),
gl_texture.cc (~GLTexture), gl_context.cc (texture_free, orphans_clear) --
and Mesa's names (the lowest free one: util_idalloc, read in Mesa
25.2's source), and runs the REAL device door through it:

    (A) the model gives the pattern the round's probe showed: textures
        dropped on a worker thread and deleted by another context's
        activation leave a unit past 0 reading an earlier round's
        texture (unit 0 is re-dirtied by every creation); deleted by the
        bound context, it reads nothing; dropped on the main thread, every
        unit reads its own. (The model makes units 1 and 2 stale
        together, where the driver's probe, which also made an output
        texture each round, showed unit 2.)
    (B) through the device's door (set_uniform -> bind_sampler) every unit
        reads its own texture in all four cases (dropped on a worker or
        on the main thread, deleted by another context or the bound one),
        round after round -- and when the hold is made only after a
        round's textures died on a worker, so that it draws a freed name
        a unit's cache still holds and its own bind there is skipped
    (C) the door itself: the hold is bound first and the texture last; it
        is made once, on first use, and kept; with no `gpu` module, or one
        that cannot make it, the bind is the plain one and nothing is
        cached; the hold is never bound ahead of itself; reset() sends it
        to the graveyard
    (D) every sampler bind in the add-on goes through the door: no
        uniform_sampler call outside device.bind_sampler; engine.py's
        blit, run against stand-ins, binds the hold, then the frame's
        texture, and only then draws

    python -m halcyon.tests.test_r257_bindcache
"""
import contextlib
import os
import re
import sys
import threading
import traceback
import types

from . import utf8_console
from ..gpu import device

FAILS = []
_ABSENT = object()
SAMPLERS = ('s0', 's1', 's2')


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------ the model


class _Driver:
    """The driver's texture names and the thread's current context, as
    far as this file needs them: a new name is the lowest free one
    (util_idalloc, as Mesa 25.2's source reads);
    a name stays taken until glDeleteTextures; a deleted texture is unbound
    from the DELETING context's units only, and a unit of another context
    that still holds it keeps it alive."""

    def __init__(self):
        self.live = {}            # name -> _Texture (the GL object)
        self.orphans = []         # GLSharedOrphanLists::textures
        self.local = threading.local()
        self.made = []            # every texture, in creation order

    def gen(self):
        n = 1
        while n in self.live:
            n += 1
        return n

    def current(self):
        return getattr(self.local, 'ctx', None)

    def delete(self, name, ctx):
        obj = self.live.pop(name, None)
        if obj is None:
            return
        for unit, held in list(ctx.units.items()):
            if held is obj:
                ctx.units[unit] = None


class _Context:
    """One GLContext: its GLStateManager's cache (textures_[], the dirty
    bits) and the units the driver actually has bound."""

    def __init__(self, drv):
        self.drv = drv
        self.cache = {}           # unit -> name
        self.dirty = 0
        self.units = {}           # unit -> _Texture

    def make_current(self):
        """GLContext::activate on this thread: orphans_clear() first."""
        self.drv.local.ctx = self
        for name in self.drv.orphans:
            self.drv.delete(name, self)
        del self.drv.orphans[:]

    def texture_bind(self, tex, unit):
        # "Eliminate redundant binds." Blender compares the sampler state
        # too; every texture here, as every Halcyon texture, keeps the
        # default one, so the name decides
        if self.cache.get(unit, 0) == tex.name:
            return
        self.cache[unit] = tex.name
        tex.is_bound = True
        self.dirty |= 1 << unit

    def texture_bind_temp(self, tex):
        self.units[0] = tex                 # glBindTexture on unit 0
        self.dirty |= 1

    def texture_unbind(self, tex):
        if not tex.is_bound:
            return
        for unit, name in list(self.cache.items()):
            if name == tex.name:
                self.cache[unit] = 0
                self.dirty |= 1 << unit
        tex.is_bound = False

    def apply(self):
        """texture_bind_apply with multi-bind: glBindTextures over the
        dirty RANGE, each unit to the name the cache holds; a name no
        texture has is an error for that unit alone, which keeps its
        binding."""
        if not self.dirty:
            return
        units = [u for u in range(64) if self.dirty >> u & 1]
        self.dirty = 0
        for u in range(units[0], units[-1] + 1):
            name = self.cache.get(u, 0)
            if name == 0:
                self.units[u] = None
            elif name in self.drv.live:
                self.units[u] = self.drv.live[name]


class _Texture:
    """A GPUTexture: a fresh name, bound to unit 0 while it is made
    (GLTexture::init_internal's texture_bind_temp)."""

    def __init__(self, drv, value):
        self.drv = drv
        self.name = drv.gen()
        self.value = value
        self.is_bound = False
        drv.live[self.name] = self
        drv.made.append(self)
        drv.current().texture_bind_temp(self)

    def drop(self):
        """The last reference dropped -- ~GLTexture on THIS thread."""
        ctx = self.drv.current()
        if ctx is not None and self.is_bound:
            ctx.texture_unbind(self)
        if ctx is not None:
            self.drv.delete(self.name, ctx)        # glDeleteTextures
        else:
            self.drv.orphans.append(self.name)     # texture_free, deferred


class _Shader:
    """A CreateInfo program: each sampler has its own unit, and
    uniform_sampler binds the texture there (GPU_texture_bind)."""

    def __init__(self, drv, samplers=SAMPLERS):
        self.drv = drv
        self.slots = {n: i for i, n in enumerate(samplers)}

    def bind(self):
        pass

    def uniform_sampler(self, name, tex):
        self.drv.current().texture_bind(tex, self.slots[name])

    def read(self):
        """A dispatch: the state applied, then what each sampler reads
        (None: no texture on the unit)."""
        ctx = self.drv.current()
        ctx.apply()
        return [None if ctx.units.get(u) is None else ctx.units[u].value
                for u in (self.slots[n] for n in SAMPLERS)]


def _gpu_module(drv, can_make=True):
    """The `gpu` module the device's hold is made with."""
    gpu = types.ModuleType('gpu')

    def texture(size, format='RGBA32F', data=None):         # noqa: A002
        if not can_make:
            raise RuntimeError('no GPU context')
        return _Texture(drv, 'hold')
    gpu.types = types.SimpleNamespace(
        Buffer=lambda kind, n, data=None: ('staging', kind, n),
        GPUTexture=texture)
    return gpu


@contextlib.contextmanager
def _session(module):
    """`module` as sys.modules['gpu'] (or none at all when it is None),
    the device's hold and graveyard put back on the way out."""
    saved_mod = sys.modules.get('gpu', _ABSENT)
    saved_hold = device._STATE.pop('unbind_tex', _ABSENT)
    saved_grave = list(device._GRAVEYARD)
    if module is None:
        sys.modules.pop('gpu', None)
    else:
        sys.modules['gpu'] = module
    try:
        yield
    finally:
        if saved_mod is _ABSENT:
            sys.modules.pop('gpu', None)
        else:
            sys.modules['gpu'] = saved_mod
        device._STATE.pop('unbind_tex', None)
        if saved_hold is not _ABSENT:
            device._STATE['unbind_tex'] = saved_hold
        device._GRAVEYARD[:] = saved_grave


def _plain(shader, name, tex):
    shader.uniform_sampler(name, tex)          # the door before this round


def _door(shader, name, tex):
    device.set_uniform(shader, 'sampler', name, tex)


def _rounds(bind, drop_on, delete_in, n=5, late_hold=None):
    """`n` rounds of three samplers. A round makes three textures, binds
    them through `bind`, reads, then drops them on `drop_on` ('main' or
    'worker'); the orphans are deleted by the activation of `delete_in`
    ('other': another context, the probe's second window; 'same': the
    context the binds live in). [(wanted, read)] per round.

    With `late_hold` (a dict), round 0 binds the plain way and the
    device's hold is made only after round 0's textures are deleted,
    before round 1's are made, so it draws the lowest freed name; the
    dict gets that name and the cache it met."""
    drv = _Driver()
    main = _Context(drv)
    other = _Context(drv)
    main.make_current()
    sh = _Shader(drv)
    out = []
    with _session(_gpu_module(drv)):
        for r in range(n):
            if late_hold is not None and r == 1:
                late_hold['cache'] = dict(main.cache)
                late_hold['name'] = device._unbind_texture().name
            base = 10 ** r
            texs = [_Texture(drv, float((i + 1) * base)) for i in range(3)]
            sh.bind()
            plain = late_hold is not None and r == 0
            for name, t in zip(SAMPLERS, texs):
                (_plain if plain else bind)(sh, name, t)
            out.append(([t.value for t in texs], sh.read()))
            if drop_on == 'main':
                for t in texs:
                    t.drop()
            else:
                th = threading.Thread(
                    target=lambda ts=texs: [t.drop() for t in ts])
                th.start()
                th.join()
            if delete_in == 'other':
                other.make_current()
            main.make_current()
    return out


def _wrong(rounds):
    return [(i, w, g) for i, (w, g) in enumerate(rounds) if w != g]


# ------------------------------------------------------------ the tests


def test_a_the_model_gives_the_probes_pattern():
    """The probe (round notes, gpu/device.py): three samplers, textures
    dropped on a worker thread, a second window's activations deleting
    them -- a unit past 0 read an earlier round's texture; dropped on the
    main thread, none did."""
    rs = _rounds(_plain, 'worker', 'other')
    bad = _wrong(rs)
    check('worker drops, deleted in another context: rounds read wrong',
          len(bad) >= 2, str(bad[:3]))
    # the driver's probe read unit 2's round-1 texture in rounds 2 AND 3:
    # a unit the cache calls bound stays on what it last really bound
    prev = all(any(g[u] == rs[j][0][u] for j in range(i))
               for i, w, g in bad for u in (1, 2) if g[u] != w[u])
    check('... and every wrong unit read an EARLIER round\'s texture',
          bad and prev, str(bad[:2]))
    check('... never on unit 0 (every creation re-dirties it)',
          all(g[0] == w[0] for _i, w, g in bad), str(bad[:2]))
    rs2 = _rounds(_plain, 'worker', 'same')
    bad2 = _wrong(rs2)
    check('worker drops, deleted in the bound context: the stale units '
          'read nothing', bad2 and all(
              g[u] is None for _i, w, g in bad2 for u in (1, 2)
              if g[u] != w[u]), str(bad2[:2]))
    check('main-thread drops: every unit reads its own texture',
          not _wrong(_rounds(_plain, 'main', 'other'))
          and not _wrong(_rounds(_plain, 'main', 'same')))


def test_b_the_door_reads_the_right_texture_every_round():
    for drop_on, delete_in in (('worker', 'other'), ('worker', 'same'),
                               ('main', 'other'), ('main', 'same')):
        rs = _rounds(_door, drop_on, delete_in, n=8)
        check(f'through set_uniform, {drop_on} drops deleted in the '
              f'{delete_in} context: 8 of 8 rounds read their own textures',
              not _wrong(rs), str(_wrong(rs)[:2]))
    # the hold made late: it draws a freed name that unit 0's cache entry
    # still holds, so its own bind there is skipped -- and the door still
    # works, because while the hold lives no other texture can carry its
    # name, so the real bind is still a change
    late = {}
    rs = _rounds(_door, 'worker', 'other', n=8, late_hold=late)
    check("a hold made after worker drops draws a freed name a unit's "
          'cache still holds', late.get('name') is not None
          and late['name'] in late['cache'].values(), str(late))
    check('... and through set_uniform 8 of 8 rounds still read their own '
          'textures', not _wrong(rs), str(_wrong(rs)[:2]))
    late_plain = {}
    rs = _rounds(_plain, 'worker', 'other', n=8, late_hold=late_plain)
    check('... where the same names bound the plain way read wrong',
          late_plain.get('name') == late.get('name')
          and len(_wrong(rs)) >= 2, str(_wrong(rs)[:2]))


class _Rec:
    """A shader that records its sampler binds."""

    def __init__(self):
        self.calls = []

    def bind(self):
        pass

    def uniform_sampler(self, name, tex):
        self.calls.append((name, tex))


def test_c_the_door_binds_the_hold_first():
    drv = _Driver()
    _Context(drv).make_current()
    tex = object()
    with _session(_gpu_module(drv)):
        sh = _Rec()
        took = device.set_uniform(sh, 'sampler', 's1', tex)
        hold = device._STATE.get('unbind_tex')
        check('set_uniform answers True for a sampler', took is True)
        check('the hold is bound first, the texture last',
              hold is not None and sh.calls == [('s1', hold), ('s1', tex)],
              str(sh.calls))
        device.set_uniform(sh, 'sampler', 's2', tex)
        n_holds = sum(1 for t in drv.made if t.value == 'hold')
        check('the hold is made once and kept',
              n_holds == 1 and device._STATE.get('unbind_tex') is hold
              and sh.calls[2:] == [('s2', hold), ('s2', tex)],
              f'{n_holds} made')
        check('the staging buffer outlives the transfer (in the graveyard)',
              any(obj == ('staging', 'FLOAT', 4)
                  for _e, _d, obj in device._GRAVEYARD))
        sh2 = _Rec()
        device.bind_sampler(sh2, 's0', hold)
        check('the hold is never bound ahead of itself',
              sh2.calls == [('s0', hold)], str(sh2.calls))
    with _session(None):
        sh = _Rec()
        device.set_uniform(sh, 'sampler', 's0', tex)
        check('no gpu module: the plain bind, nothing cached',
              sh.calls == [('s0', tex)]
              and 'unbind_tex' not in device._STATE, str(sh.calls))
    drv2 = _Driver()
    _Context(drv2).make_current()
    with _session(_gpu_module(drv2, can_make=False)):
        sh = _Rec()
        device.set_uniform(sh, 'sampler', 's0', tex)
        check('a module that cannot make it: the plain bind, nothing '
              'cached', sh.calls == [('s0', tex)]
              and 'unbind_tex' not in device._STATE, str(sh.calls))
        sys.modules['gpu'] = _gpu_module(drv2)
        sh = _Rec()
        device.set_uniform(sh, 'sampler', 's0', tex)
        check('... and the next module that can, makes it',
              len(sh.calls) == 2 and device._STATE.get('unbind_tex')
              is sh.calls[0][1], str(sh.calls))


def test_c_reset_buries_the_hold():
    saved = {k: (v.copy() if isinstance(v, (dict, list, set)) else v)
             for k, v in device._STATE.items()}
    saved_screen = list(device._SCREEN_GRAVE)
    saved_stripped = dict(device._STRIPPED)
    drv = _Driver()
    _Context(drv).make_current()
    try:
        with _session(_gpu_module(drv)):
            device.bind_sampler(_Rec(), 's0', object())
            hold = device._STATE.get('unbind_tex')
            device.reset()
            check('reset() takes the hold out of the device',
                  hold is not None and 'unbind_tex' not in device._STATE)
            check('... into the graveyard (released on the main thread)',
                  any(obj is hold for _e, _d, obj in device._GRAVEYARD))
    finally:
        device._STATE.clear()
        device._STATE.update(saved)
        device._SCREEN_GRAVE[:] = saved_screen
        device._STRIPPED.clear()
        device._STRIPPED.update(saved_stripped)


def _addon_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(device.__file__)))


def test_d_every_sampler_bind_goes_through_the_door():
    root = _addon_root()
    stray = []
    n_files = 0
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in ('tests', '__pycache__')
                       and not d.startswith('.')]
        for fn in files:
            if not fn.endswith('.py'):
                continue
            path = os.path.join(dirpath, fn)
            with open(path, encoding='utf-8') as fh:
                text = fh.read()
            n_files += 1
            if os.path.normpath(path) == os.path.normpath(device.__file__):
                a = text.index('def bind_sampler(')
                b = text.index('\ndef ', a + 1)
                text = text[:a] + text[b:]
            for m in re.finditer(r'\.uniform_sampler\(', text):
                line = text.count('\n', 0, m.start()) + 1
                stray.append(f'{os.path.relpath(path, root)}:{line}')
    check(f'no uniform_sampler call outside device.bind_sampler '
          f'({n_files} files)', n_files > 50 and not stray, str(stray))
    # engine.py's blit, run: the IMAGE shader's 'image' gets the hold,
    # then the parked frame's texture, and only then does the batch draw
    from . import fakebpy
    keys = ('bpy', 'bpy.props', 'bpy.types', 'bpy.utils', 'gpu',
            'gpu_extras', 'gpu_extras.presets', 'gpu_extras.batch')
    saved = {k: sys.modules.get(k, _ABSENT) for k in keys}
    try:
        fakebpy.install()
        from .. import engine
        events = []

        class _Image:
            def uniform_sampler(self, name, tex):
                events.append(('bind', name, tex))

        class _Batch:
            def draw(self, shader):
                events.append(('draw', shader))

        image = _Image()
        gpu = types.ModuleType('gpu')
        gpu.shader = types.SimpleNamespace(from_builtin=lambda name: image)
        gpu.state = types.SimpleNamespace(
            blend_set=lambda mode: events.append(('blend', mode)))
        batch = types.ModuleType('gpu_extras.batch')
        batch.batch_for_shader = lambda shader, kind, attrs: _Batch()
        extras = types.ModuleType('gpu_extras')
        extras.batch = batch
        sys.modules.update({'gpu_extras': extras,
                            'gpu_extras.batch': batch})
        saved_batches = dict(engine._BLIT['batches'])
        engine._BLIT['batches'].clear()
        hold, frame = object(), object()
        try:
            with _session(gpu):
                device._STATE['unbind_tex'] = hold
                engine._draw_texture(frame, 64, 48)
        finally:
            engine._BLIT['batches'].clear()
            engine._BLIT['batches'].update(saved_batches)
        check("engine.py's blit, run: the hold, then the frame's texture, "
              'then the draw; blending reset after',
              events == [('blend', 'ALPHA_PREMULT'),
                         ('bind', 'image', hold), ('bind', 'image', frame),
                         ('draw', image), ('blend', 'NONE')], str(events))
    finally:
        for k, v in saved.items():
            if v is _ABSENT:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def main():
    utf8_console()
    print("R257: Blender's GL texture-unit cache, refreshed at the bind "
          'door')
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    for name, fn in tests:
        print(f'\n{name}')
        try:
            fn()
        except Exception:                                       # noqa: BLE001
            check(f'{name} ran', False, traceback.format_exc())
    print()
    if FAILS:
        print(f'{len(FAILS)} FAILED:')
        for f in FAILS:
            print(f'  - {f}')
        return 1
    print(f'all {len(tests)} R257 bind-cache tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
