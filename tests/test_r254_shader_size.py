"""R254 shader-size: what a sized lamp's mapped shadow costs a driver to
COMPILE.

The field report: 'Shadow map is slower than ray traced shadows' (a GPU
render device, the rendered viewport). On that device a Point or Area lamp
with a size under Shadow Maps made every material pass take tens of seconds
and gigabytes to compile: gpu/softmap.py wrote the blocker search and the
filter tap by tap, named a cube map's six faces in an `if` ladder inside the
texel lookup, and called the search twice and the filter four times -- and a
GLSL compiler inlines every call. One sized Point lamp at Samples 4 put
5,822 texel fetches in a pass, eight at Samples 16 put 175,030 (419 KB).

Each test states one law as a number the tree before this package fails:

    a  the text is bounded: fetch sites after inlining and bytes, per
       sized lamp, per further like lamp, per pass, at any Samples
    b  one call site each: the search, the filter, a search tap, a
       filter tap; two copies of the cube-face lookup per lamp, not
       282; and on the texel road no loop starts at a constant, so no
       compiler can write the taps out again
    c  the loops ARE the unrolled text: the simulator's frame of the pass
       is bitwise the frame of the same pass with every loop of the
       lookup written out trip by trip
    d  lamps of one structure share one lookup; lamps of another do not;
       a value never decides it
    e  sharing moves no bit, and the literal road (which shares nothing)
       draws the same frame
    f  a size-0 lamp's shadow text is the text it was, to the byte
    g  two roads, one picture: the twin shades the CPU frame; the
       pre-flight and (where installed) a strict front-end take the text

Proven outside the suite, on the tree this package forked from
(docs-dev/r254/shader-size.md): the twin's frames are bitwise that tree's on
fifteen lamp rigs and on every frame the map-soft, map-gpu and soft-search
modules simulate, on both value roads; and on a real driver (Mesa llvmpipe)
the cold first draw of a sized Point lamp went from 68 s to under 0.6 s.

    python -m halcyon.tests.test_r254_shader_size
"""
import hashlib
import re
import sys
import traceback

import numpy as np

from . import utf8_console
from .scenebuild import _mesh_concat, cube, look_at_matrix, plane, sphere
from ..core import lights as LI
from ..core import raster as CRg
from ..core import render as R
from ..core import softmap as SM
from ..core.scene import Camera, Light, Material, ObjectInfo, Scene, World
from ..core.settings import RenderSettings
from ..gpu import device as DEV
from ..gpu import material as GM
from ..gpu import shade as GSH
from ..gpu import softmap as GSM

FAILS = []
W, H = 64, 48


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ---------------------------------------------------------------- helpers


def _settings(samples=4, **kw):
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
    st.aa_samples = 1
    st.shadows = True
    st.shadow_default = 'MAP'
    st.shadow_map_size = 128
    st.shadow_samples = int(samples)
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def _scene(lights, st):
    """A floor, a box and a ball under the lamps: three materials, so
    three material passes."""
    parts = [plane(z=0.0, size=12.0, mat=0, obj=0),
             cube(centre=(0.9, 0.2, 0.6), size=1.2, mat=1, obj=1),
             sphere(centre=(-1.4, -0.3, 0.7), radius=0.7, segs=12, rings=8,
                    mat=2, obj=2)]
    mats = [Material(name=n, index=i, model='LAMBERT', diffuse=c,
                     specular_level=0.0)
            for i, (n, c) in enumerate((('Floor', (0.8, 0.8, 0.8)),
                                        ('Box', (0.8, 0.3, 0.2)),
                                        ('Ball', (0.2, 0.4, 0.8))))]
    objs = [ObjectInfo(name=m.name, index=i, location=(0, 0, 0),
                       matrix_world=np.eye(4, dtype=np.float32))
            for i, m in enumerate(mats)]
    cam = Camera(matrix_world=look_at_matrix((5.5, -6.0, 4.5),
                                             (0.0, 0.0, 0.6)),
                 lens=35.0, sensor=36.0, clip_start=0.1, clip_end=200.0)
    sc = Scene(mesh=_mesh_concat(parts), materials=mats, objects=objs,
               lights=list(lights), camera=cam,
               world=World(color=(0.0, 0.0, 0.0), ambient=(0.0, 0.0, 0.0)),
               settings=st)
    sc.images = {}
    return sc


def _lamps(kind, n, size, size2=None, turn=0.0, **kw):
    """`n` lamps of one kind on a ring above the scene, all aimed at it."""
    out = []
    for i in range(n):
        a = 0.7 + turn + 2.0 * np.pi * i / max(n, 1)
        pos = (float(3.2 * np.cos(a)), float(3.2 * np.sin(a)), 4.0 + 0.35 * i)
        mw = look_at_matrix(pos, (0.0, 0.0, 0.5))
        l = Light(type=kind, name=f'{kind}{i}', position=pos,
                  direction=tuple(float(v) for v in -mw[:3, 2]),
                  energy=2.5 if kind == 'SUN' else 300.0, shadow='MAP')
        if kind == 'AREA':
            l.area_size = (size, size if size2 is None else size2)
            l.area_x = tuple(float(v) for v in mw[:3, 0])
            l.area_y = tuple(float(v) for v in mw[:3, 1])
        else:
            l.radius = size
        if kind == 'SPOT':
            l.spot_size = 1.1
        for k, v in kw.items():
            setattr(l, k, v)
        out.append(l)
    return out


def _plan(lights, st, sim=False):
    """(passes, atlases, job, gbuf, cpu frame, simulated frame)."""
    sc = _scene(lights, st)
    LI.clear_shadow_cache()
    R._GBUF_CACHE.clear()
    cpu = np.asarray(R.render(sc, st))
    view, _p, vp, eye = R.camera_matrices(sc.camera, W, H)
    g = CRg.GBuffer(W, H)
    CRg.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g)
    job = R.ShadeJob(sc, st, {}, None, view, eye, W, H)
    GSH._PLAN_CACHE.clear()
    passes, why, atlases = GSH.plan_frame(job, g)
    if passes is None:
        raise AssertionError(f'the plan was refused: {why}')
    img = None
    if sim:
        img = np.asarray(GSH.simulate(job, g, passes, atlases)[0])
    return passes, atlases, job, g, cpu, img


def _srcs(passes):
    return [x for ps in passes for x in ps
            if isinstance(x, str) and 'void main' in x]


_FN = re.compile(r'^(?:float|vec2|vec3|vec4|ivec2|int|bool|void)\s+(\w+)'
                 r'\s*\(([^;{)]*)\)\s*\{', re.M)
#: a counted loop of the lookup: its counter, its first trip (a number
#: on the literal road; on the texel road `zk`, the zero no compiler can
#: know -- gpu/softmap `z0`) and the trip it stops before
_FOR = re.compile(r'for \(int (\w+) = (\d+|zk|1 \+ zk); \1 < (\d+); '
                  r'\1\+\+\) \{')
_FIRST = {'zk': 0, '1 + zk': 1}


def _close(src, start):
    """The index just past the brace that closes the block opened right
    before `start`."""
    depth, j = 1, start
    while depth:
        depth += (src[j] == '{') - (src[j] == '}')
        j += 1
    return j


def _functions(src):
    """{name: (body start, body end)} of every function defined in src."""
    return {m.group(1): (m.end(), _close(src, m.end()) - 1)
            for m in _FN.finditer(src)}


def _inlined(src, token, root='main'):
    """How many copies of `token` the pass holds once every call is
    inlined, as every GLSL compiler does: a token inside a counted loop
    is ONE copy however many trips the loop makes."""
    spans = _functions(src)
    memo = {}

    def cost(name):
        if name not in memo:
            a, b = spans[name]
            body = src[a:b]
            memo[name] = body.count(token) + sum(
                cost(m.group(1)) for m in re.finditer(r'\b(\w+)\s*\(', body)
                if m.group(1) in spans and m.group(1) != name)
        return memo[name]

    return cost(root)


def _sites(passes):
    """(texel fetch sites after inlining, bytes) of the plan's largest
    material pass."""
    src = max(_srcs(passes), key=len)
    return _inlined(src, 'texelFetch('), len(src)


def _calls(src, name):
    """Call sites of the functions `name<index>` in the text (their
    definitions aside)."""
    pat = re.compile(r'\b' + name + r'\d*\(')
    defs = sum(1 for n in _functions(src) if re.fullmatch(name + r'\d*', n))
    return len(pat.findall(src)) - defs


def _defs(src, name):
    return sorted(n for n in _functions(src)
                  if re.fullmatch(name + r'\d*', n))


def _unroll_body(body):
    """Every counted `for (int k = a; k < b; k++) { ... }` of a function
    body written out trip by trip, the counter replaced by its number."""
    while True:
        m = _FOR.search(body)
        if m is None:
            return body
        end = _close(body, m.end())
        inner = body[m.end():end - 1]
        var = re.compile(r'\b' + m.group(1) + r'\b')
        first = _FIRST.get(m.group(2))
        first = int(m.group(2)) if first is None else first
        trips = ''.join('{' + var.sub(str(v), inner) + '}\n'
                        for v in range(first, int(m.group(3))))
        body = body[:m.start()] + trips + body[end:]


def _unroll(src):
    """The pass with the loops of the sized lookup's functions (hal_sm_*
    and the literal road's hal_shadow_vis*) written out."""
    out, at = [], 0
    for name, (a, b) in sorted(_functions(src).items(), key=lambda x: x[1]):
        if name.startswith('hal_sm_') or name.startswith('hal_shadow_vis'):
            out += [src[at:a], _unroll_body(src[a:b])]
            at = b
    return ''.join(out) + src[at:]


def _with_sources(passes, fn):
    return [tuple(fn(x) if isinstance(x, str) and 'void main' in x else x
                  for x in ps) for ps in passes]


def _literal_road():
    """A context that plans on the literal value road."""
    class _Lit:
        def __enter__(self):
            self.keep = GSH.SHADOW_TEXELS
            GSH.SHADOW_TEXELS = False

        def __exit__(self, *exc):
            GSH.SHADOW_TEXELS = self.keep
    return _Lit()


# ------------------------------------------------- a. the text is bounded


def test_a_the_text_is_bounded():
    """Fetch sites after inlining and bytes: what a driver compiles."""
    def rig(kind, n, size, samples):
        return _sites(_plan(_lamps(kind, n, size), _settings(samples))[0])

    p0, b0 = rig('POINT', 1, 0.0, 4)          # the constant lookup
    p1, b1 = rig('POINT', 1, 0.1, 4)
    p2, b2 = rig('POINT', 2, 0.1, 4)
    p16, b16 = rig('POINT', 1, 0.1, 16)
    p8, b8 = rig('POINT', 8, 0.25, 16)
    a1, ab1 = rig('AREA', 1, 0.25, 4)
    # (the tree before: 5,822 sites for the one sized lamp, 161 at size 0)
    check('one sized POINT lamp (Samples 4) adds no more than 64 fetch '
          'sites to the pass of the same lamp at size 0',
          p1 <= p0 + 64, f'{p0} -> {p1} sites')
    check('...and no more than 10,000 bytes', b1 <= b0 + 10000,
          f'{b0} -> {b1} bytes')
    # R258: the byte bar was 12,000 above the size-0 pass (11,154
    # measured, and 155 sites). An Area lamp's form factor is the
    # double-float32 kit now: 6.8 KB of text with the shared contour,
    # written once a pass however many Area lamps it lights, where a
    # rectangle's float32 contour was 2.5 KB. The pass is 15,475 bytes
    # above the size-0 pass and 158 sites: the site bar stands, the byte
    # bar is 16,500
    check('an AREA lamp the same (and the 4.3 KB its form factor\'s text '
          'grew by: no more than 16,500 bytes)',
          a1 <= p0 + 80 and ab1 <= b0 + 16500,
          f'{a1} sites, {ab1} bytes ({ab1 - b0} above the size-0 pass)')
    # (the tree before: 5,704 sites and 24,568 bytes for the second lamp)
    check('a second lamp of the same structure adds no more than 48 fetch '
          'sites and 1,500 bytes',
          p2 - p1 <= 48 and b2 - b1 <= 1500,
          f'+{p2 - p1} sites, +{b2 - b1} bytes')
    # (the tree before: 21,982 sites at Samples 16 against 5,822 at 4)
    check('Samples 16 holds the fetch sites of Samples 4: a tap is a trip '
          'of a loop, not a block of text', p16 == p1, f'{p1} / {p16}')
    check('...and adds only its tap tables to the text (under 4,000 bytes)',
          0 < b16 - b1 <= 4000, f'+{b16 - b1} bytes')
    # (the tree before: 175,030 sites, 419,107 bytes -- a pass no driver
    # here finished compiling)
    check('eight sized POINT lamps at Samples 16: under 512 fetch sites '
          'and under 24,000 bytes above the one lamp at size 0',
          p8 <= 512 and b8 <= b0 + 24000, f'{p8} sites, {b8} bytes')
    for kind, size in (('SPOT', 0.1), ('SUN', 0.03)):
        s0, sb0 = rig(kind, 1, 0.0, 4)
        s1, sb1 = rig(kind, 1, size, 4)
        s8, sb8 = rig(kind, 8, size, 16)
        check(f'a sized {kind} (a single map): no more than 32 sites and '
              '10,000 bytes above its size-0 pass; eight at Samples 16 no '
              'more than 256 and 24,000',
              s1 <= s0 + 32 and sb1 <= sb0 + 10000
              and s8 <= s0 + 256 and sb8 <= sb0 + 24000,
              f'{s0} -> {s1} -> {s8} sites, {sb0} -> {sb1} -> {sb8} bytes')
    # every pass of the frame, not only the largest
    passes = _plan(_lamps('POINT', 3, 0.2) + _lamps('SPOT', 2, 0.3, turn=1.0),
                   _settings(8))[0]
    worst = max(_inlined(s, 'texelFetch(') for s in _srcs(passes))
    check('every material pass of a five-lamp frame stays under 400 '
          'fetch sites', len(_srcs(passes)) == 3 and worst <= 400,
          f'{len(_srcs(passes))} passes, worst {worst}')


# ---------------------------------------------- b. one call site each


def test_b_one_call_site_each():
    """What a compiler inlines is what the text names once."""
    for label, lights, samples, cube in (
            ('POINT', _lamps('POINT', 1, 0.3), 4, True),
            ('AREA', _lamps('AREA', 1, 1.5, 0.1), 4, True),
            ('SPOT', _lamps('SPOT', 1, 0.3), 16, False),
            ('SUN', _lamps('SUN', 1, 0.05), 9, False)):
        for road in ('texel', 'literal'):
            st = _settings(samples)
            if road == 'literal':
                with _literal_road():
                    passes = _plan(lights, st)[0]
            else:
                passes = _plan(lights, st)[0]
            src = max(_srcs(passes), key=len)
            calls = {n: _calls(src, 'hal_sm_' + n)
                     for n in ('find', 'flt', 'blk', 'tap', 'near', 'cell',
                               'occ')}
            want = {'find': 1, 'flt': 1, 'blk': 1, 'tap': 1, 'near': 2,
                    'cell': 2, 'occ': 2 if cube else 0}
            check(f'{label}, {road} road: the search, the filter, a search '
                  'tap and a filter tap have one call site each',
                  calls == want, str(calls))
            F, B = SM.tap_counts(samples)
            k0 = 'zk' if road == 'texel' else '0'
            check(f'{label}, {road} road: the taps are counted loops over '
                  f'constant tables ({B + 1} and {F} trips)',
                  f'for (int k = {k0}; k < {B + 1}; k++)' in src
                  and f'for (int k = {k0}; k < {F}; k++)' in src
                  and re.search(r'const vec[24] hal_sm_ts\d*\[%d\]' % (B + 1),
                                src) is not None
                  and re.search(r'const vec[24] hal_sm_tf\d*\[%d\]' % F,
                                src) is not None)
            check(f'{label}, {road} road: no ladder names a cube face',
                  'if (g == ' not in src and 'if (face == ' not in src)
            # a loop whose first trip the compiler cannot know stays a
            # loop: on the texel road every loop of the lookup starts at
            # a zero read from the lamp's texels
            firsts = [m.group(2) for n, (a, b) in _functions(src).items()
                      if n.startswith(('hal_sm_', 'hal_shadow_vis'))
                      for m in _FOR.finditer(src[a:b])]
            check(f'{label}, {road} road: the lookup has seven loops, and '
                  + ('none starts at a constant' if road == 'texel'
                     else 'they start at the constant (no texel to read)'),
                  len(firsts) == 7
                  and all((f in _FIRST) == (road == 'texel') for f in firsts)
                  and ('int zk = (hal_m3.x < 0.0) ? 1 : 0;' in src)
                  == (road == 'texel'), str(firsts))
            if cube:
                # (the tree before: 282 copies per lamp at Samples 4)
                check(f'{label}, {road} road: the pass holds two copies of '
                      'the cube-face lookup',
                      _inlined(src, 'int g = 0;') == 2,
                      str(_inlined(src, 'int g = 0;')))
    passes = _plan(_lamps('POINT', 8, 0.25), _settings(16))[0]
    src = max(_srcs(passes), key=len)
    check('eight sized POINT lamps: sixteen copies of the cube-face lookup '
          'after inlining (8,720 before)',
          _inlined(src, 'int g = 0;') == 16,
          str(_inlined(src, 'int g = 0;')))


# ------------------------------------- c. the loops are the unrolled text


def test_c_the_loops_are_the_unrolled_text():
    """The same statements per tap in the same order: the frame of the
    pass is bitwise the frame of the pass with every loop of the lookup
    written out trip by trip."""
    rigs = [('POINT 0.3 + SUN 0.05',
             _lamps('POINT', 1, 0.3) + _lamps('SUN', 1, 0.05, turn=2.0), {}),
            ('AREA strip 1.5 x 0.1 + SPOT 0.3',
             _lamps('AREA', 1, 1.5, 0.1) + _lamps('SPOT', 1, 0.3, turn=2.0),
             {}),
            ('POINT size 0 under Softness 3',
             _lamps('POINT', 1, 0.0), {'shadow_softness': 3.0})]
    for label, lights, skw in rigs:
        frames = {}
        for road in ('texel', 'literal'):
            st = _settings(4, **skw)
            if road == 'literal':
                with _literal_road():
                    passes, atlases, job, g, _cpu, img = _plan(lights, st,
                                                               sim=True)
                    flat = _with_sources(passes, _unroll)
                    out = np.asarray(GSH.simulate(job, g, flat, atlases)[0])
            else:
                passes, atlases, job, g, _cpu, img = _plan(lights, st,
                                                           sim=True)
                flat = _with_sources(passes, _unroll)
                out = np.asarray(GSH.simulate(job, g, flat, atlases)[0])
            frames[road] = img
            a = max(_srcs(passes), key=len)
            b = max(_srcs(flat), key=len)
            loops = sum(len(_FOR.findall(a[s:e]))
                        for n, (s, e) in _functions(a).items()
                        if n.startswith(('hal_sm_', 'hal_shadow_vis')))
            left = sum(len(_FOR.findall(b[s:e]))
                       for n, (s, e) in _functions(b).items()
                       if n.startswith(('hal_sm_', 'hal_shadow_vis')))
            n_a, n_b = (_inlined(x, 'texelFetch(') for x in (a, b))
            check(f'{label}, {road} road: written out, the lookup has no '
                  'loop left and many times the fetch sites',
                  loops >= 6 and left == 0 and n_b > 4 * n_a,
                  f'{loops} loops; {n_a} -> {n_b} sites, '
                  f'{len(a)} -> {len(b)} bytes')
            check(f'{label}, {road} road: the frame of the loops is the '
                  'frame of the unrolled text, bitwise',
                  np.array_equal(img, out),
                  f'max {float(np.abs(img - out).max()):.3g}')
        check(f'{label}: the texel road draws the literal road\'s frame, '
              'bitwise', np.array_equal(frames['texel'], frames['literal']))


# ------------------------------------- d. like lamps share one lookup


def _metas(lights, st):
    """Each lamp's shadow meta as the plan sees it."""
    sc = _scene(lights, st)
    LI.clear_shadow_cache()
    LI.build_shadow_maps(sc, st)
    return [GSH._shadow_meta(l, st, None, want_atlas=False)[0]
            for l in sc.lights]


def test_d_like_lamps_share_one_lookup():
    """On the texel road the lookup takes the lamp's tail offset and its
    rows of the pack as arguments: one text per STRUCTURE."""
    st = _settings(16)
    lights = _lamps('POINT', 8, 0.25)
    passes = _plan(lights, st)[0]
    src = max(_srcs(passes), key=len)
    wraps = re.findall(r'float hal_shadow_vis(\d+)\(vec3 P, vec3 N, vec3 L\)'
                       r'\n\{\n    return hal_sm_vis(\d+)\(P, N, L, (\d+), '
                       r'([\d.]+)\);\n\}', src)
    check('eight like POINT lamps: one lookup, eight three-line functions '
          'that call it', _defs(src, 'hal_sm_vis') == ['hal_sm_vis0']
          and [int(w[0]) for w in wraps] == list(range(8))
          and all(w[1] == '0' for w in wraps),
          f'{_defs(src, "hal_sm_vis")}, {len(wraps)} callers')
    metas = _metas(lights, st)
    tail = GM.light_tail_layout(lights, metas)
    # the offsets a caller passes are the layout's: the tail block of ITS
    # lamp and the first row of ITS band of the pack
    band = 128 * 2 + 2 * int(SM.pyr_layout(128)['h'])
    check("each caller passes its own lamp's tail offset and its own rows "
          'of the depth pack',
          len(wraps) == 8
          and [int(w[2]) for w in wraps] == [tail['map'][i]
                                             for i in range(8)]
          and [float(w[3]) for w in wraps] == [float(i * band)
                                               for i in range(8)],
          str([(w[2], w[3]) for w in wraps[:3]]))
    check('...and no function of the pass is defined twice',
          DEV.duplicate_definitions(src) == [])

    def lookups(lights, **skw):
        passes = _plan(lights, _settings(4, **skw))[0]
        return _defs(max(_srcs(passes), key=len), 'hal_sm_vis')

    check('a SUN, a SPOT, an AREA and a POINT lamp: four lookups',
          len(lookups(_lamps('SUN', 1, 0.03) + _lamps('SPOT', 1, 0.2, turn=1)
                      + _lamps('AREA', 1, 0.5, turn=2)
                      + _lamps('POINT', 1, 0.15, turn=3))) == 4)
    check('two POINT lamps whose own Samples differ in tap count (4 and '
          '16) do not share',
          len(lookups(_lamps('POINT', 1, 0.2)
                      + _lamps('POINT', 1, 0.2, turn=2.0,
                               shadow_samples=16))) == 2)
    check('...and at 16 and 64, where the tap counts are the same, they do',
          len(lookups(_lamps('POINT', 1, 0.2, shadow_samples=16)
                      + _lamps('POINT', 1, 0.2, turn=2.0,
                               shadow_samples=64))) == 1)
    check('two POINT lamps on maps of different sizes do not share',
          len(lookups(_lamps('POINT', 1, 0.2)
                      + _lamps('POINT', 1, 0.2, turn=2.0,
                               shadow_map_size=256))) == 2)
    check('a POINT lamp of size 0 beside a sized one keeps the constant '
          'lookup, and under Softness 3 shares the sized one\'s',
          len(lookups(_lamps('POINT', 1, 0.2)
                      + _lamps('POINT', 1, 0.0, turn=2.0))) == 1
          and len(lookups(_lamps('POINT', 1, 0.2)
                          + _lamps('POINT', 1, 0.0, turn=2.0),
                          shadow_softness=3.0)) == 1)

    # a VALUE never decides it: the text of two like lamps with every
    # dial apart is the text of two lamps with the dials alike
    def text(second):
        a = _lamps('POINT', 1, 0.2) + _lamps('POINT', 1, 0.2, turn=2.0)
        for k, v in second.items():
            setattr(a[1], k, v)
        return _srcs(_plan(a, _settings(4))[0])

    check('radius, position, Softness, Bias and Density of the second lamp '
          'leave every pass text as it was',
          text({}) == text({'radius': 0.7, 'position': (1.0, -2.5, 6.0),
                            'shadow_softness': 2.5, 'shadow_bias': 0.07,
                            'shadow_density': 0.5}))
    # what decides it is in the plan signature: two lamps with the same
    # shadow structure there share, whatever their values
    # (eight lamps: the default Light Limit)
    rig = (_lamps('POINT', 2, 0.2) + _lamps('AREA', 1, 0.5, turn=1.0)
           + _lamps('AREA', 1, 1.0, turn=2.0, area_shape='DISK')
           + _lamps('SPOT', 1, 0.3, turn=3.0) + _lamps('SUN', 1, 0.05)
           + _lamps('POINT', 1, 0.0, turn=4.0)
           + _lamps('SPOT', 1, 0.2, turn=5.0, shadow_samples=12))
    st = _settings(4)
    metas = _metas(rig, st)
    tail = GM.light_tail_layout(rig, metas)
    shared = GSM.shared_sets(metas, tail)
    owner = {i: shared.get(i, i) for i, m in enumerate(metas)
             if m is not None and m.get('soft')}
    struct = {i: GSH._shadow_struct(metas[i]) for i in owner}
    same = all((owner[i] == owner[j]) == (struct[i] == struct[j])
               for i in owner for j in owner)
    check('lamps share a lookup exactly when the plan signature holds the '
          'same shadow structure for them',
          same and len(owner) == 7 and len(set(owner.values())) == 5,
          f'{len(set(owner.values()))} lookups for {len(owner)} sized lamps')
    check('the literal road shares nothing (its values are in the text)',
          GSM.shared_sets(metas, None) == {})


# ------------------------------------------ e. sharing moves no bit


def test_e_sharing_moves_no_bit():
    lights = _lamps('POINT', 3, 0.2) + _lamps('SPOT', 2, 0.3, turn=1.0)
    st = _settings(4)
    passes, _atl, _job, g, cpu, img = _plan(lights, st, sim=True)
    src = max(_srcs(passes), key=len)
    keep = GSM.shared_sets
    GSM.shared_sets = lambda shadows, tail: {}
    try:
        own_p, _a, _j, _g2, _c, own = _plan(lights, st, sim=True)
    finally:
        GSM.shared_sets = keep
    own_src = max(_srcs(own_p), key=len)
    check('three POINT and two SPOT lamps: two lookups shared, five when '
          'each lamp writes its own',
          len(_defs(src, 'hal_sm_vis')) == 2
          and len(_defs(own_src, 'hal_sm_vis')) == 5,
          f'{len(src)} / {len(own_src)} bytes')
    check('the frame is the same frame, bitwise',
          np.array_equal(img, own),
          f'max {float(np.abs(img - own).max()):.3g}')
    with _literal_road():
        lit_p, _a, _j, _g3, _c, lit = _plan(lights, st, sim=True)
    lit_src = max(_srcs(lit_p), key=len)
    check('the literal road writes each lamp its own lookup with its '
          'values in the text',
          _defs(lit_src, 'hal_sm_vis') == []
          and len(_defs(lit_src, 'hal_sm_find')) == 5
          and 'hal_ltex(' not in ''.join(
              lit_src[a:b] for n, (a, b) in _functions(lit_src).items()
              if n.startswith(('hal_sm_', 'hal_shadow_vis'))))
    check('...and draws the same frame, bitwise', np.array_equal(img, lit),
          f'max {float(np.abs(img - lit).max()):.3g}')
    cov = g.tri >= 0
    d = np.abs(img[cov] - cpu[cov][:, :3]).max()
    check('and it is the CPU picture', float(d) < 6e-3, f'max {d:.2e}')


# --------------------------------- f. a size-0 lamp keeps its text


#: sha256 of `gpu/material._shadow_function` for the two synthetic size-0
#: metas below, on the texel road and on the literal road, as the tree
#: this package forked from wrote them. (A later change that MEANS to
#: rewrite the constant lookup's text re-pins these: the failing check
#: prints the digest of the text it found.)
SIZE0_TEXT = {
    ('cube', 'texel'):
        '126d6ca2d51829a26913ddf637a425e423e3b3dcb3fae875effc302d7a562e91',
    ('cube', 'literal'):
        '51ba7d0b13de98a9274dc8248411c1464be95893f8da9ff9c527e7480176b2d3',
    ('single', 'texel'):
        'e969c2a27d4741380b4bb224d9f96bda98fff076949d5801f5d1131a034e7d96',
    ('single', 'literal'):
        '3b9eddbfdf7140a488d33d7ba5562ab598171c8b23e35880816234a7af4059d4',
}


def _size0_meta(faces):
    return {'faces': [{'vp': (np.arange(16, dtype=np.float64).reshape(4, 4)
                              * 0.37 - 2.1 + 0.25 * fi).astype(np.float32)}
                      for fi in range(faces)],
            'size': 256, 'near': 0.05, 'far': 40.0, 'persp': True,
            'extent': 1.0, 'origin': (1.0, -2.0, 3.5),
            'grid': (3, 2) if faces > 1 else (1, 1), 'bias': 0.02,
            'softness': 1.0, 'density': 0.8, 'midpoint': False,
            'samples': 4, 'voff': 512}


def test_f_a_size_zero_lamp_keeps_its_text():
    """The constant lookup is not this package's: its text is the bytes
    it was, and it names nothing of the sized lookup."""
    for shape, faces in (('cube', 6), ('single', 1)):
        meta = _size0_meta(faces)
        for road in ('texel', 'literal'):
            consts = {'shadow_samples': 4}
            if road == 'texel':
                consts['light_tail'] = {'area': {}, 'map': {0: 23},
                                        'width': 23 + 59}
            text = GM._shadow_function(0, meta, consts)
            digest = hashlib.sha256(text.encode()).hexdigest()
            check(f'a size-0 lamp on a {shape} map, {road} road: the '
                  'shadow function is the text it was, to the byte',
                  digest == SIZE0_TEXT[(shape, road)]
                  and 'hal_sm_' not in text and 'for (' not in text,
                  digest)
    passes = _plan(_lamps('POINT', 2, 0.0) + _lamps('SPOT', 1, 0.0, turn=1.0),
                   _settings(4))[0]
    check('a frame of size-0 lamps alone holds nothing of the sized lookup',
          all('hal_sm_' not in s for s in _srcs(passes)))
    check('...nor does a sized lamp at Samples 1 (the hard single tap)',
          all('hal_sm_' not in s for s in _srcs(
              _plan(_lamps('POINT', 2, 0.3), _settings(1))[0])))


# ----------------------------------------- g. two roads, one picture


def test_g_two_roads_one_picture():
    rigs = [('2 POINT 0.25 + 2 SPOT 0.3 + SUN 0.05 + AREA 0.5, Samples 4',
             _lamps('POINT', 2, 0.25) + _lamps('SPOT', 2, 0.3, turn=1.0)
             + _lamps('SUN', 1, 0.05, turn=2.0)
             + _lamps('AREA', 1, 0.5, turn=3.0), 4),
            ('8 POINT 0.25, Samples 16', _lamps('POINT', 8, 0.25), 16),
            ('2 AREA strips 1.5 x 0.1 + AREA 0.4, Samples 9',
             _lamps('AREA', 2, 1.5, 0.1) + _lamps('AREA', 1, 0.4, turn=1.0),
             9)]
    try:
        from . import glsl_strict as GS
        have = GS._glslang() is not None
    except Exception:                                           # noqa: BLE001
        have = False
    if not have:
        note('HALCYON_GLSLANG is not set: the strict GLSL compile of the '
             'shared lookups did not run here')
    for label, lights, samples in rigs:
        st = _settings(samples)
        passes, _atl, _job, g, cpu, img = _plan(lights, st, sim=True)
        cov = g.tri >= 0
        d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
        check(f'{label}: the simulator shades the CPU picture',
              d < 6e-3, f'max {d:.2e} over {int(cov.sum())} px')
        srcs = _srcs(passes)
        with _literal_road():
            lit = _srcs(_plan(lights, st)[0])
        said = [DEV.preflight('HAL_MAT', s) for s in srcs + lit]
        check(f'{label}: the pre-flight hands every pass of both value '
              'roads to the driver', all(x is None for x in said),
              str([x for x in said if x][:1]))
        if have:
            bad = [msg[:160] for ok, msg in (GS.compile_source(s)
                                             for s in srcs + lit) if not ok]
            check(f'{label}: a strict GLSL 4.30 front-end accepts every '
                  'pass of both value roads', not bad, '; '.join(bad[:2]))


def main():
    utf8_console()
    FAILS.clear()
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        print(t.__name__)
        try:
            t()
        except Exception:                                       # noqa: BLE001
            traceback.print_exc()
            FAILS.append(f'{t.__name__} raised')
    print()
    if FAILS:
        print(f'{len(FAILS)} failure(s): ' + ', '.join(FAILS))
        return 1
    print('all R254 shader-size checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
