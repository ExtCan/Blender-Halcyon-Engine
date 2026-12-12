"""R257: uniform location 0 -- the driver's sampler binds, guarded.

The round's driver sweep (Blender 5.3.1, OpenGL, Mesa llvmpipe) found
GPUShader.uniform_sampler writing the texture unit it binds into uniform
LOCATION 0 of the linked program (gpu/device.py, 'uniform location 0,
guarded'). Location 0 is the first active uniform, so a pass whose binds
were not followed by a set of that uniform drew with the LAST bound
texture in its first sampler's place. The ink's passes set samplers and
nothing else, and COMIC_PRINT came back 97% black. The fix is a guard:
an int push constant, device.LOC0_GUARD, declared first in every
CreateInfo pass that samples and read first thing in main(), so that it
is location 0 and takes the stray writes.

The fake device binds by name and never saw any of it, so this file
models the driver instead: a `gpu` module whose linker numbers the
active uniforms -- in declaration order, as Mesa does (measured), or by
name, as another driver may -- and whose uniform_sampler writes the
unit into location 0, as Blender's does. The REAL device code builds
every pass through it and draws it through the real doors (full screen,
compute, mesh), and each draw records what every sampler and push
constant would hold.

    (A) the model answers the driver's probes as the driver did: binds
        in declaration order, in reverse, an int set after them, an int
        set before them, a sampler compiled away, a float in location 0
    (B) the guard's text: its read is the first statement of main(), at
        brace depth one, past a main() quoted in a comment; no main(),
        no guard
    (C) every door declares it first, and only where the pass samples:
        the static stages, the ink's passes, the sky, the present pass,
        the passes a render compiles (captured over feature-matrix
        rows), the compute kernels and the real-time mesh passes
    (D) every pass draws right under the model, in each numbering: each
        sampler reads its own texture, each push constant its own value
    (E) the same passes with the guard taken out (the tree before this
        round), in Mesa's numbering: the ink's passes read the wrong
        texture -- the driver's failure, reproduced, so (D) is a test
        that can fail
    (F) the fragment passes, guarded, still compile in Halcyon's own
        GLSL front-end (the read sits inside main(), its name declared)

    python -m halcyon.tests.test_r257_loc0
"""
import contextlib
import io
import re
import sys
import traceback
import types

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import featurematrix as FM
from ..core import render as R
from ..gpu import craster as CR
from ..gpu import device
from ..gpu import ink as INK
from ..gpu import realtime as RTM
from ..gpu import rtrace as RT
from ..gpu import shade as GSH
from ..gpu import sky as SKY
from ..gpu import stages as STG
from ..shaders.compiler import try_compile

FAILS = []
#: the numberings modelled: Mesa's (measured), and two a driver may use
ORDERS = ('declared', 'by name', 'by name, any case')
#: the guard's sentinel (device._LOC0_READ): no unit ever equals it
SENTINEL = 1048576
#: feature-matrix rows whose renders feed (C) and (D) the passes the
#: shading road compiles: materials, textures, lamps, a sky, a world, the
#: radiosity field, the ink, the resolve
ROWS = ('baseline PHONG + map shadows', 'model TOON',
        'spot gobo (projected texture)', 'world light (HDRI sun, no lamps)',
        'rich world (Bryce) reflection', 'sky CYLINDER (Doom)',
        'radiosity (one bounce)', 'node Wireframe (cel ink)',
        'texture Summed Area (3DS/Max)', 'supersample 4x',
        'transparent film', 'texel format NCC YIQ422 (3dfx)')
W, H = 48, 36


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------ the model


def _blank_comments(text):
    """`text` with its comments blanked, offsets kept."""
    return re.sub(r'//[^\n]*|/\*.*?\*/',
                  lambda m: re.sub(r'[^\n]', ' ', m.group(0)),
                  str(text or ''), flags=re.S)


class _Iface:
    def __init__(self, name):
        self.name, self.members = name, []

    def smooth(self, kind, name):
        self.members.append(('smooth', kind, name))

    def flat(self, kind, name):
        self.members.append(('flat', kind, name))

    def no_perspective(self, kind, name):
        self.members.append(('no_perspective', kind, name))


class _Info:
    """GPUShaderCreateInfo, as far as the device's builders call it."""

    def __init__(self):
        self.samplers, self.constants, self.images = [], [], []
        self.vsrc = self.fsrc = self.csrc = None

    def vertex_in(self, slot, kind, name):
        pass

    def vertex_out(self, iface):
        pass

    def fragment_out(self, slot, kind, name, blend='NONE'):
        pass

    def sampler(self, slot, kind, name):
        self.samplers.append((int(slot), str(name)))

    def push_constant(self, kind, name, size=0):
        self.constants.append((str(kind), str(name)))

    def image(self, slot, fmt, kind, name, qualifiers=None):
        self.images.append((int(slot), str(name)))

    def local_group_size(self, *size):
        pass

    def depth_write(self, value):
        pass

    def vertex_source(self, src):
        self.vsrc = str(src)

    def fragment_source(self, src):
        self.fsrc = str(src)

    def compute_source(self, src):
        self.csrc = str(src)


class _Program:
    """A program as the model links it, under one numbering.

    Active: the push constants and samplers its sources read (a linker
    drops the rest), declared as Blender's OpenGL backend declares them
    -- the push constants in the order they were added, then the
    samplers by slot -- and numbered by `order`. Each sampler holds its
    own unit after the link. uniform_sampler binds the texture to the
    sampler's unit and then writes that unit into location 0: a sampler
    there points at the new unit, an INT push constant there takes the
    unit as its value, a FLOAT or VECn one refuses an int write and
    keeps its own (GL_INVALID_OPERATION). Push constants persist until
    set again."""

    def __init__(self, info, order):
        self.info = info
        text = _blank_comments('\n'.join(
            s for s in (info.vsrc, info.fsrc, info.csrc) if s))
        decl = [('pc', kind, name) for kind, name in info.constants] \
            + [('sampler', slot, name)
               for slot, name in sorted(info.samplers)]
        active = [u for u in decl
                  if re.search(r'\b' + re.escape(u[2]) + r'\b', text)]
        if order == 'by name':
            active.sort(key=lambda u: u[2])
        elif order == 'by name, any case':
            active.sort(key=lambda u: u[2].lower())
        self.active = active
        self.at0 = active[0] if active else None
        self.slot = {name: slot for slot, name in info.samplers}
        self.reads = dict(self.slot)
        self.units = {}
        self.given = {}
        self.values = {}
        self.door = {}

    def bind(self):
        pass

    def uniform_sampler(self, name, tex):
        unit = self.slot[name]
        self.units[unit] = tex
        self.given[name] = tex
        at0 = self.at0
        if at0 is None:
            return
        if at0[0] == 'sampler':
            self.reads[at0[2]] = unit
        elif at0[1] == 'INT':
            self.values[at0[2]] = unit

    def _set(self, method, name, value):
        if not any(u[0] == 'pc' and u[2] == name for u in self.active):
            raise ValueError(f'GPUShader.{method}: uniform {name:.32s} '
                             'not found')
        self.values[name] = value
        self.door[name] = value

    def uniform_float(self, name, value):
        self._set('uniform_float', name, value)

    def uniform_int(self, name, value):
        self._set('uniform_int', name, value)

    def uniform_bool(self, name, value):
        self._set('uniform_bool', name, value)

    def image(self, name, tex):
        pass                # an image bind: not measured, not modelled

    def read(self):
        """Every active uniform this draw reads wrong:
        [(name, what it holds, what the door gave it)]."""
        wrong = []
        for kind, _k, name in self.active:
            if kind == 'sampler':
                got = self.units.get(self.reads[name])
                want = self.given.get(name)
                if got is not want:
                    wrong.append((name, getattr(got, 'name', got),
                                  getattr(want, 'name', want)))
            elif name == device.LOC0_GUARD:
                if self.values.get(name, 0) == SENTINEL:
                    wrong.append((name, SENTINEL, 'never the sentinel'))
            elif self.values.get(name, 0) != self.door.get(name, 0):
                wrong.append((name, self.values.get(name, 0),
                              self.door.get(name, 0)))
        return wrong


class _Tex:
    def __init__(self, name):
        self.name = name


class _Buf:
    def __init__(self, n):
        self.n, self.dimensions = n, n

    def __array__(self, dtype=None, copy=None):
        import numpy as np
        return np.zeros(int(self.dimensions), dtype or np.float32)


class _ImageTex:
    def __init__(self, size, format='RGBA32F'):      # noqa: A002
        self.size, self.format = size, format

    def read(self):
        ch = {'R32F': 1, 'RG32F': 2}.get(self.format, 4)
        return _Buf(int(self.size[0]) * int(self.size[1]) * ch)


class _Batch:
    def __init__(self, log):
        self.log = log

    def draw(self, shader):
        self.log.append((shader, shader.read()))


class _Framebuffer:
    def clear(self, color=None, depth=None):
        pass


class _Offscreen:
    def bind(self):
        return contextlib.nullcontext()


def _modules(order, log):
    gpu = types.ModuleType('gpu')
    gpu.types = types.SimpleNamespace(
        GPUShaderCreateInfo=_Info, GPUStageInterfaceInfo=_Iface,
        GPUTexture=_ImageTex, Buffer=object)
    gpu.shader = types.SimpleNamespace(
        create_from_info=lambda info: _Program(info, order))
    gpu.state = types.SimpleNamespace(
        scissor_test_set=lambda on: None,
        scissor_set=lambda x, y, w, h: None,
        blend_set=lambda mode: None, depth_test_set=lambda mode: None,
        depth_mask_set=lambda on: None, depth_mask_get=lambda: False,
        face_culling_set=lambda mode: None,
        front_facing_set=lambda on: None,
        active_framebuffer_get=lambda: _Framebuffer())
    gpu.compute = types.SimpleNamespace(
        dispatch=lambda sh, x, y, z: log.append((sh, sh.read())))
    batch = types.ModuleType('gpu_extras.batch')
    batch.batch_for_shader = lambda shader, kind, attrs: _Batch(log)
    extras = types.ModuleType('gpu_extras')
    extras.batch = batch
    return {'gpu': gpu, 'gpu_extras': extras, 'gpu_extras.batch': batch}


@contextlib.contextmanager
def _model(order, guard=True):
    """The device against the model, numbering `order`; `guard=False`
    builds as the tree before this round did (no guard). Everything the
    real functions touch in the device module is put back on exit."""
    log = []
    mods = _modules(order, log)
    absent = object()
    saved_mods = {k: sys.modules.get(k, absent) for k in mods}
    saved_state = dict(device._STATE)
    saved_nested = {k: dict(v) for k, v in device._STATE.items()
                    if isinstance(v, dict)}
    saved_stripped = dict(device._STRIPPED)
    saved_grave = list(device._GRAVEYARD)
    saved_mesh = dict(device.LAST_MESH)
    saved_guard = device.guard_location0
    try:
        sys.modules.update(mods)
        device._STATE.update(checked=True, available=True,
                             reason='the location-0 model')
        device._STATE['shaders'] = {}
        device._STATE['batches'] = {}
        device._STATE['failed'] = {}
        device._STATE['flush_epoch'] = 1000
        device._STRIPPED.clear()
        if not guard:
            device.guard_location0 = lambda source: None
        yield log
    finally:
        device.guard_location0 = saved_guard
        for k, v in saved_mods.items():
            if v is absent:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        device._STATE.clear()
        device._STATE.update(saved_state)
        for k, v in saved_nested.items():
            device._STATE[k].clear()
            device._STATE[k].update(v)
        device._STRIPPED.clear()
        device._STRIPPED.update(saved_stripped)
        device._GRAVEYARD[:] = saved_grave
        device.LAST_MESH.clear()
        device.LAST_MESH.update(saved_mesh)


# ------------------------------------------------------------ the passes


def _captured():
    """(name, fragment, spec) of every dynamic pass the renders of ROWS
    compile on the fake device, once each."""
    got = {}
    orig = fakedevice.Device.compile_dynamic

    def spy(self, name, fragment, spec):
        got.setdefault((name, hash(fragment)), (
            name, fragment, {k: list(v) for k, v in spec.items()}))
        return orig(self, name, fragment, spec)

    missing = [k for k in ROWS if k not in {r[0] for r in FM.ROWS}]
    check('every row named is a feature-matrix row', not missing,
          str(missing))
    fakedevice.Device.compile_dynamic = spy
    try:
        for key in ROWS:
            if key in missing:
                continue
            sc, st = FM.build(key, W, H)
            st.render_device = 'GPU'
            R._GBUF_CACHE.clear()
            GSH._PLAN_CACHE.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                with fakedevice.installed():
                    R.render(sc, st)
    finally:
        fakedevice.Device.compile_dynamic = orig
    return list(got.values())


_CAPTURED = []


def _passes():
    """Every pass the device builds, as (door, name, build) where
    build() compiles it through the device against the model in force
    and returns (shader, error, draw) -- draw() runs the real door with
    a distinct texture per sampler and a distinct value per push
    constant -- plus `full`, the fragment WITH its declarations for (F)
    (None where the front-end has no say)."""
    if not _CAPTURED:
        _CAPTURED.extend(_captured())
    out = []

    def values(spec):
        uni, n = {}, 0
        for nm in spec.get('floats', ()):
            uni[nm] = 0.5 + n
            n += 1
        for nm in spec.get('ints', ()):
            uni[nm] = 100 + n
            n += 1
        for kind, k in (('vec2', 2), ('vec3', 3), ('vec4', 4)):
            for nm in spec.get(kind, ()):
                uni[nm] = tuple(0.25 + n + i for i in range(k))
                n += 1
        return uni

    def fullscreen(name, fragment, spec, static):
        def build():
            if static:
                sh, err = device._build(name, fragment)
            else:
                sh, err = device._compile_dynamic_miss(
                    ('loc0', name, hash(fragment)), name, fragment, spec)

            def draw():
                device._draw_in_bound(
                    sh, values(spec),
                    {s: _Tex(s) for s in spec.get('samplers', ())},
                    'NONE', False, None)
            return sh, err, draw
        return build

    for name in STG.STAGES:
        spec = STG.INTERFACE.get(name)
        if spec is None:
            continue
        out.append(('stage', name, fullscreen(name, STG.STAGES[name], spec,
                                              True), STG.STAGES[name], spec))
    for name, src in INK.SOURCES.items():
        out.append(('ink', name, fullscreen(name, src, INK.interface(src),
                                            False), src, INK.interface(src)))
    out.append(('sky', 'HAL_SKY', fullscreen('HAL_SKY', SKY.SOURCE,
                                             SKY.interface(SKY.SOURCE),
                                             False),
                SKY.SOURCE, SKY.interface(SKY.SOURCE)))
    out.append(('present', 'HAL_RT_PRESENT',
                fullscreen('HAL_RT_PRESENT', RTM.PRESENT, RTM._PRESENT_SPEC,
                           False), RTM.PRESENT, RTM._PRESENT_SPEC))
    for name, frag, spec in _CAPTURED:
        out.append(('render', name, fullscreen(name, frag, spec, False),
                    frag, spec))

    def compute(name, src, samplers, floats, images, fmt):
        def build():
            sh, err = device._compile_compute_miss(
                ('loc0', name, hash(src), fmt), name, src, samplers, floats,
                images, fmt)

            def draw():
                device._dispatch_compute_impl(
                    sh, 8, 8, {f: 0.5 + i for i, f in enumerate(floats)},
                    {s: _Tex(s) for s in samplers}, images, fmt)
            return sh, err, draw
        return build

    kern = [('HAL_RT_INTERSECT', RT.INTERSECT_COMPUTE),
            ('HAL_RT_OCCLUDE', RT.OCCLUDE_COMPUTE)]
    for name, src in kern:
        sp = ('hal_bvh', 'hal_btris', 'hal_rays')
        fl = ('hal_bvh_side', 'hal_btris_side', 'hal_rays_side',
              'hal_ray_count', 'hal_out_w')
        out.append(('compute', name, compute(name, src, sp, fl,
                                             ('hal_out_hits',), 'RGBA32F'),
                    None, {'samplers': sp}))
    for lin in (False, True):
        for clear in (False, True):
            for cvg in (False, True):
                name = CR.compute_variant_name(lin, clear, cvg)
                sp = ('hal_rc', 'hal_rbins', 'hal_rtiles') + \
                    (('hal_rclear',) if clear else ())
                im = ('hal_out_ids', 'hal_out_aux') + \
                    (('hal_out_lin',) if lin else ()) + \
                    (('hal_out_cvg',) if cvg else ())
                out.append(('compute', name, compute(
                    name, CR.compute_source(lin, clear, cvg), sp,
                    CR.RASTER_FLOATS, im, 'RGBA32F'), None,
                    {'samplers': sp}))
    out.append(('compute', 'HAL_RASTER_DEPTH', compute(
        'HAL_RASTER_DEPTH', CR.depth_compute_source(), CR.DEPTH_SAMPLERS,
        CR.RASTER_FLOATS, CR.DEPTH_IMAGES, 'R32F'), None,
        {'samplers': CR.DEPTH_SAMPLERS}))

    def mesh(name, vert, frag, spec):
        def build():
            sh, err = device._compile_mesh_miss(
                ('loc0', name, hash(vert), hash(frag)), name, vert, frag,
                spec)

            def draw():
                log_batch = _Batch(sys.modules['gpu']._loc0_log)
                device._draw_mesh_impl(
                    sh, log_batch, values(spec),
                    {s: _Tex(s) for s in spec.get('samplers', ())},
                    types.SimpleNamespace(offscreen=_Offscreen()),
                    {'cull': 'BACK', 'front_cw': False})
            return sh, err, draw
        return build

    for name, (lin, painters, drops) in RTM.MESH_PROGRAMS.items():
        pname, vert, frag, spec = RTM.mesh_program(lin, painters, drops)
        out.append(('mesh', pname, mesh(pname, vert, frag, spec), None,
                    spec))
    return out


def _run(entry, order, guard=True):
    """Build and draw one pass against the model: (shader or None, the
    error, the reads that went wrong)."""
    door, name, build, _full, _spec = entry
    with _model(order, guard) as log:
        sys.modules['gpu']._loc0_log = log
        sh, err, draw = build()
        if sh is None:
            return None, err, None
        draw()
        reads = [w for prog, w in log if prog is sh]
        return sh, None, (reads[-1] if reads else None)


# ------------------------------------------------------------ the tests


def test_a_the_model_answers_the_probes_as_the_driver_did():
    """The six probes of the round's sweep, each a program of three or
    six samplers fed a texture apiece; the measured answer beside it."""
    def prog(samplers, used, constants=(), order='declared'):
        info = _Info()
        for i, s in enumerate(samplers):
            info.sampler(i, 'FLOAT_2D', s)
        for kind, nm in constants:
            info.push_constant(kind, nm)
        info.fragment_source('void main() { Color = '
                             + ' + '.join(f'texture({s}, vUV)'
                                          for s in used)
                             + ''.join(f' + float({nm})'
                                       for _k, nm in constants) + '; }')
        return _Program(info, order)

    six = [f'hal_s{i}' for i in range(6)]
    p = prog(six, six)
    for s in six:
        p.uniform_sampler(s, _Tex(s))
    check('binds in declaration order: the first sampler reads the LAST '
          'bound texture, the rest their own (measured)',
          p.read() == [('hal_s0', 'hal_s5', 'hal_s0')], str(p.read()))
    p = prog(six, six)
    for s in reversed(six):
        p.uniform_sampler(s, _Tex(s))
    check('binds in reverse: every sampler its own (measured)',
          p.read() == [], str(p.read()))
    p = prog(six, six[1:5] + six[5:])
    for s in six:
        p.uniform_sampler(s, _Tex(s))
    check('the first sampler compiled away: the first KEPT one reads the '
          'last texture (measured)',
          p.read() == [('hal_s1', 'hal_s5', 'hal_s1')], str(p.read()))
    three = six[:3]
    p = prog(three, three, [('INT', 'hal_k')])
    p.uniform_int('hal_k', 7)
    for s in three:
        p.uniform_sampler(s, _Tex(s))
    check('an int in location 0 set BEFORE the binds reads the last unit '
          '(measured: 2), the samplers their own',
          p.read() == [('hal_k', 2, 7)], str(p.read()))
    p = prog(three, three, [('INT', 'hal_k')])
    for s in three:
        p.uniform_sampler(s, _Tex(s))
    p.uniform_int('hal_k', 7)
    check('the same int set AFTER the binds: every uniform its own '
          '(measured)', p.read() == [], str(p.read()))
    p = prog(three, three, [('FLOAT', 'hal_f')])
    p.uniform_float('hal_f', 0.5)
    for s in three:
        p.uniform_sampler(s, _Tex(s))
    check('a float in location 0 refuses the int writes: every uniform its '
          'own (measured)', p.read() == [], str(p.read()))
    p = prog(three, three, [('INT', device.LOC0_GUARD), ('INT', 'hal_k')])
    p.uniform_int('hal_k', 7)
    for s in three:
        p.uniform_sampler(s, _Tex(s))
    check('the guard first: an int set before the binds keeps its value '
          'and every sampler reads its own (measured: k read 7)',
          p.read() == [], str(p.read()))
    for order in ORDERS[1:]:
        p = prog(['hal_albedo', 'hal_zeta'], ['hal_albedo', 'hal_zeta'],
                 [('FLOAT', 'hal_mix')], order)
        for s in ('hal_albedo', 'hal_zeta'):
            p.uniform_sampler(s, _Tex(s))
        p.uniform_float('hal_mix', 0.5)
        check(f'numbered {order}, a sampler can be location 0 even behind '
              'a float, and reads the last texture (the case the guard\'s '
              'name is for)',
              p.read() == [('hal_albedo', 'hal_zeta', 'hal_albedo')],
              str(p.read()))


def test_b_the_guards_read_lands_inside_main():
    read = device._LOC0_READ.strip()
    cases = {
        'plain': 'void main()\n{\n    Color = vec4(1.0);\n}\n',
        'void arg, one line': 'void main(void){ Color = vec4(1.0); }',
        'spaced': 'void  main ( )\n  {\n    Color = vec4(1.0);\n}\n',
        'a helper first': ('float main_helper(float x) { return x; }\n'
                           'void main() { Color = vec4(main_helper(1.0)); }'),
        'a main() in comments': (
            '// void main() { Color = vec4(0.0); }\n'
            '/* void main(void)\n{\n} */\n'
            'float f() { return 1.0; }\n'
            'void main() { Color = vec4(f()); }'),
    }
    for label, src in cases.items():
        out = device.guard_location0(src)
        ok = out is not None and out.count(read) == 1
        if ok:
            at = out.index(read)
            blank = _blank_comments(out[:at])
            depth = blank.count('{') - blank.count('}')
            head = list(re.finditer(r'\bvoid\s+main\s*\(', blank))
            tail = blank[head[-1].end():] if head else ''
            ok = depth == 1 and head and re.fullmatch(
                r'\s*(?:void\s*)?\)\s*\{\s*', tail) is not None
        check(f'{label}: the read is main()\'s first statement', ok,
              repr(out))
    check('no main(): None (the door builds without the guard)',
          device.guard_location0('float f() { return 1.0; }') is None)
    check('the guard is first by name in either case: "A0" sorts ahead of '
          'every letter and the underscore',
          device.LOC0_GUARD.startswith('A0')
          and re.fullmatch(r'[A-Za-z_]\w*', device.LOC0_GUARD)
          and '__' not in device.LOC0_GUARD
          and not device.LOC0_GUARD.startswith('gl_'))


def test_c_every_door_declares_the_guard_first_where_it_samples():
    passes = _passes()
    doors = sorted({p[0] for p in passes})
    check('the passes cover every door: the static stages, the ink, the '
          'sky, the present pass, a render\'s own, compute, mesh',
          doors == sorted(['stage', 'ink', 'sky', 'present', 'render',
                           'compute', 'mesh']), str(doors))
    check('the renders compiled passes of their own (captured)',
          sum(1 for p in passes if p[0] == 'render') >= len(ROWS),
          str(sum(1 for p in passes if p[0] == 'render')))
    missing = sorted(set(STG.STAGES) - set(STG.INTERFACE))
    check('every static stage has a CreateInfo spec (none goes the legacy '
          'constructor, which the guard does not reach)', not missing,
          str(missing))
    by_door = {}
    for entry in passes:
        door, name, _b, _f, spec = entry
        sh, err, _reads = _run(entry, 'declared')
        if sh is None:
            check(f'{door} {name}: builds against the model', False, err)
            continue
        info = sh.info
        samples = bool(spec.get('samplers'))
        first = info.constants[:1] == [('INT', device.LOC0_GUARD)]
        once = [nm for _k, nm in info.constants].count(device.LOC0_GUARD)
        srcs = [s for s in (info.vsrc, info.fsrc, info.csrc) if s]
        # read where main() draws: the fragment (or the kernel); a mesh
        # pass reads it in its vertex stage too (its push constants are
        # the vertex stage's as well). A full-screen pass's vertex stage
        # is the device's VERTEX_CORE, which reads no uniform at all
        owners = [info.fsrc or info.csrc] + \
            ([info.vsrc] if door == 'mesh' else [])
        read_in = all(device._LOC0_READ.strip() in (s or '')
                      for s in owners)
        ok = (first and once == 1 and read_in) if samples \
            else (once == 0 and not any(device.LOC0_GUARD in s
                                        for s in srcs))
        by_door.setdefault(door, [0, 0, []])
        by_door[door][0 if samples else 1] += 1
        if not ok:
            by_door[door][2].append(name)
    for door in sorted(by_door):
        guarded, plain, bad = by_door[door]
        check(f'{door}: the {guarded} pass(es) that sample declare the guard '
              f'first and read it in main(); the {plain} that do not, '
              'none', not bad, str(bad))


def test_d_every_pass_draws_right_in_each_numbering():
    passes = _passes()
    for order in ORDERS:
        bad, drawn = [], 0
        for entry in passes:
            sh, err, reads = _run(entry, order)
            if sh is None:
                bad.append((entry[1], err))
                continue
            if reads is None:
                bad.append((entry[1], 'no draw reached the model'))
                continue
            drawn += 1
            if reads:
                bad.append((entry[1], reads))
        check(f'numbered {order}: all {drawn} passes draw with every '
              'sampler on its own texture and every push constant on its '
              'own value', not bad and drawn == len(passes),
              str(bad[:6]))


def test_e_without_the_guard_the_model_fails_as_the_driver_did():
    passes = _passes()
    wrong = {}
    for entry in passes:
        sh, err, reads = _run(entry, 'declared', guard=False)
        if sh is None:
            check(f'{entry[1]}: builds without the guard', False, err)
            continue
        if reads:
            wrong[entry[1]] = reads
    def samplers_only(spec):
        return len(spec['samplers']) > 1 and not any(
            spec.get(k) for k in ('floats', 'ints', 'vec2', 'vec3'))

    ink = [nm for nm, src in INK.SOURCES.items()
           if samplers_only(INK.interface(src))]
    check('in Mesa\'s numbering, every ink pass that sets samplers and '
          'nothing else reads a wrong texture -- the driver\'s failure, '
          'the seeds, the mask, the relaxation, the end field',
          len(ink) >= 4 and all(nm in wrong for nm in ink),
          f'ink {ink}; wrong {sorted(wrong)}')
    check('and only such passes: one with a push constant set after its '
          'binds draws right (the INT ones take the stray write and are '
          'set again; a FLOAT one refuses it)',
          all(samplers_only(spec) for _d, nm, _b, _f, spec in passes
              if nm in wrong), str(sorted(wrong)))
    first = {nm: w[0] for nm, w in wrong.items()}
    check('and it is the FIRST kept sampler reading the LAST bound '
          'texture, every time',
          all(w[0] != w[1] for w in first.values()), str(first))
    print(f'  ..   passes the driver drew wrong before the guard: '
          f'{len(wrong)} of {len(passes)} ({", ".join(sorted(wrong))})')
    by_name = []
    for entry in passes:
        sh, err, reads = _run(entry, 'by name', guard=False)
        if sh is not None and reads:
            by_name.append(entry[1])
    print(f'  ..   numbered by name, it would have been {len(by_name)}')
    check('numbered by name, at least as many (the guard\'s name is what '
          'keeps (D) whole there)', len(by_name) >= len(wrong),
          f'{len(by_name)} vs {len(wrong)}')


def test_f_the_guarded_fragments_compile_in_the_front_end():
    passes = _passes()
    bad, n = [], 0
    for door, name, _b, full, spec in passes:
        if full is None or not spec.get('samplers'):
            continue
        src = device.guard_location0(full)
        if src is None:
            bad.append((name, 'no main()'))
            continue
        src = f'uniform int {device.LOC0_GUARD};\n' + src
        prog, err = try_compile(src.replace('in vec2 vUV;',
                                            'uniform vec2 vUV;'), 'GLSL')
        n += 1
        if prog is None:
            bad.append((name, str(err)[:160]))
    check(f'all {n} guarded fragment passes compile in Halcyon\'s own GLSL '
          'front-end', not bad and n > 0, str(bad[:4]))


def main():
    utf8_console()
    fakebpy.install()
    print('R257: uniform location 0 -- the driver\'s sampler binds, '
          'guarded')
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
    print(f'all {len(tests)} R257 location-0 tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
