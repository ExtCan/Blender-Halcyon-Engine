"""R261: the corner light of a vertex- or face-rate pass is the CPU road's.

A material at Shading Rate Vertex or Face -- or under a light model that
shades at the corners, which is most of the console machines -- is lit on
the CPU on BOTH devices: the corners over a white surface, interpolated,
times the albedo of every pixel. The driver's pass does the last two
steps and reads the first from a texture (`hal_vlight`). So the two
devices cannot disagree about a term of the lighting; they could only
disagree about the corners' numbers, and 1.94.0's testing measured that
they did in three cases (docs-dev/r256/principled.md, section 8):

    Radiosity                    0.027 to 0.13 from the CPU's frame
    Ambient Occlusion            0.009 to 0.085
    Normal Source: Face          0.15 to 0.59, at Shading Rate Vertex and
                                 under the corner-rate models

One cause. The CPU road lights the corners of the triangles a frame
SHOWS, every material at the rate in one run (`_shade_interpolated`);
the driver's road lit every triangle of each material, a material at a
time (`vertex_light_corners`). A corner's light is not always the
corner's own: with no pixel to hash, the radiosity gather and the
ambient occlusion draw from the job's sequential random stream there,
and a shared vertex is lit through one triangle of the run that holds
it (the last written) -- under Normal Source: Face, with that triangle's
normal. Another run, other numbers.

The driver's road now makes the CPU road's own call
(core/render.frame_corner_light). Every test below fails on the tree
before this round. The lines marked (held) are what agreed already and
must go on agreeing -- as did Normal Source: Face at Shading Rate Face,
where every face is its own owner:

    (K) the three cases          each at Shading Rate Vertex and Face and
                                 under the four corner-rate models the
                                 finding named: shaded on the driver,
                                 the CPU's frame. The pixel rate, which
                                 agreed, still does (held)
    (S) the same cause           what it reached beyond the three: a
                                 master's Faceted, flat faces that share
                                 their vertices, two materials on one
                                 vertex, a soft traced shadow beside the
                                 occlusion, Force Model
    (M) the mechanism            the driver's road makes the CPU road's
                                 call (the triangles, the order, the
                                 stream, the chunks); a refine pass and
                                 a render region light their own
                                 triangles; a frame the driver refuses
                                 AFTER the corners were lit is the CPU's
                                 bit for bit; a pass at another rate than
                                 the CPU's refuses by name; the rate
                                 table the driver's road reads is the
                                 one `_shade_all` dispatches by
    (R) real time                a motion frame lights every triangle
                                 (its view is the hardware's), so a
                                 corner light that follows the view is
                                 declined by name; a plain vertex-rate
                                 scene arms as it did (held), on the
                                 whole-material light a recorded refine
                                 leaves for the probe

    python -m halcyon.tests.test_r261_corner_light
"""
import contextlib
import io
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_principled as P55
from .scenebuild import demo_scene
from ..core import render as R
from ..core.scene import Material
from ..core.settings import RenderSettings

FAILS = []
W, H = 64, 48
#: the driver's pass (the simulator's float32) against the CPU's frame:
#: test_r256_principled's bar
TOL = 1e-4
#: the corner-rate models 1.94.0's finding names, by Force Model
MODELS = ('SEGA_MODEL3', 'S22_MODULATE', 'SATURN_ADD', 'RENDERWARE_PC')
#: what the real-time road says of a corner light that follows the view
VIEW_BOUND = 'depends on which triangles are in view'

_tree = P55._tree
_master = P55._master


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ----------------------------------------------------------------- helpers


def _ball(**props):
    """A Halcyon Shader (Phong) for the Ball; `props` are node props."""
    node = _master('ma')
    node['props'].update(props)
    return _tree(node)


def _scene(st, graphs, shape=None):
    sc = demo_scene(st, with_texture=True)
    for mi, g in (graphs or {}).items():
        sc.materials[mi] = Material(name=f'P{mi}',
                                    index=sc.materials[mi].index, graph=g)
    if shape is not None:
        shape(sc, st)
    return sc


def _render(device_name, graphs=None, shape=None, **kw):
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
    st.threads = 1
    for k, v in kw.items():
        if not hasattr(st, k):
            raise AttributeError(f'no setting called {k}')
        setattr(st, k, v)
    st.render_device = device_name
    sc = _scene(st, {1: _ball()} if graphs is None else graphs, shape)
    R.clear_caches()
    img = np.asarray(R.render(sc, st), np.float32)
    return img, dict(R.LAST_GPU_VERDICT)


def _pair(graphs=None, shape=None, driver=None, **kw):
    """(the CPU device's frame, the driver road's frame, its verdict).
    `driver(module)` may bend the stand-in driver before the frame."""
    with contextlib.redirect_stdout(io.StringIO()):
        cpu, _v = _render('CPU', graphs, shape, **kw)
        with fakedevice.installed():
            if driver is not None:
                from ..gpu import device
                driver(device)
            gpu, verdict = _render('GPU', graphs, shape, **kw)
    return cpu, gpu, verdict


def _agrees(label, graphs=None, shape=None, **kw):
    cpu, gpu, v = _pair(graphs, shape, **kw)
    d = np.abs(gpu - cpu).max(axis=2)
    return check(f'{label}: shades on the driver, the CPU\'s frame',
                 v.get('engaged') is True and float(d.max()) <= TOL,
                 f'engaged {v.get("engaged")}, {float(d.max()):.2e} apart'
                 f' on {int((d > TOL).sum())} px'
                 + (f' ({str(v.get("why"))[:110]})' if v.get('why') else ''))


def _refuses(label, token, graphs=None, shape=None, driver=None, **kw):
    cpu, gpu, v = _pair(graphs, shape, driver, **kw)
    why = str(v.get('why') or '')
    check(f'{label}: refused by name', v.get('engaged') is False
          and token in why, why[:190])
    check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu),
          f'{float(np.abs(cpu - gpu).max()):.2e} apart')


def _rates(label, **kw):
    """One look at Shading Rate Vertex and Face and under the four
    corner-rate models."""
    for rate in ('VERTEX', 'FACE'):
        _agrees(f'{label}, Shading Rate {rate.title()}', shading_rate=rate,
                **kw)
    for model in MODELS:
        _agrees(f'{label}, {model}', force_model=model, **kw)


# ------------------------------------------------------- (K) the three cases


def test_k1_radiosity_at_the_corner_rates():
    _agrees('Radiosity at the pixel rate (held)', radiosity=True)
    _rates('Radiosity', radiosity=True)


def test_k2_ambient_occlusion_at_the_corner_rates():
    _agrees('Ambient occlusion at the pixel rate (held)',
            ambient_occlusion=True)
    _rates('Ambient occlusion', ambient_occlusion=True)


def test_k3_normal_source_face_at_the_corner_rates():
    _agrees('Normal Source: Face at the pixel rate (held)',
            normal_source='FACE')
    _rates('Normal Source: Face', normal_source='FACE')


def test_k4_the_three_together():
    _rates('Radiosity, occlusion and Normal Source: Face',
           radiosity=True, ambient_occlusion=True, normal_source='FACE')


# -------------------------------------------------------- (S) the same cause


def _flat_ball(sc, st):
    """The Ball's faces flat: its vertices are shared, so each is lit
    with the face normal of ONE of the triangles around it."""
    sc.mesh.smooth = np.zeros(sc.mesh.tris.shape[0], bool)


def _two_on_the_ball(sc, st):
    """Every other triangle of the Ball wears a second material with
    another light model: the two share their vertices."""
    other = _master('mb')
    other['props']['model'] = 'LAMBERT'
    sc.materials.append(Material(name='Ball2', index=len(sc.materials),
                                 graph=_tree(other)))
    idx = np.nonzero(sc.mesh.mat_index == 1)[0]
    sc.mesh.mat_index = sc.mesh.mat_index.copy()
    sc.mesh.mat_index[idx[::2]] = len(sc.materials) - 1


def _soft_traced(sc, st):
    for lamp in sc.lights:
        lamp.shadow = 'RAY'
        lamp.radius = 0.6
        lamp.shadow_samples = 4


def test_s1_a_faceted_master_at_shading_rate_vertex():
    # Max's Faceted: the face normal, from the node instead of the scene
    _agrees('a Faceted Halcyon Shader, Shading Rate Vertex',
            {1: _ball(faceted=True)}, shading_rate='VERTEX')
    _agrees('a Faceted Halcyon Shader, Force Model Gouraud',
            {1: _ball(faceted=True)}, force_model='GOURAUD')


def test_s2_flat_faces_that_share_their_vertices():
    _agrees('flat faces on shared vertices, Shading Rate Vertex',
            shape=_flat_ball, shading_rate='VERTEX')
    _agrees('flat faces on shared vertices, PS1_MODULATE',
            shape=_flat_ball, force_model='PS1_MODULATE')


def test_s3_two_materials_on_one_vertex():
    # the CPU lights a vertex once, with the material of the triangle
    # that owns it, for both materials' pixels
    _agrees('two light models sharing vertices, Shading Rate Vertex',
            shape=_two_on_the_ball, shading_rate='VERTEX')


def test_s4_a_soft_traced_shadow_beside_the_occlusion():
    # the shadow's own draws are one number a sample (the same on any
    # run); beside the occlusion they move with it
    _agrees('soft traced shadows and occlusion, Shading Rate Vertex',
            shape=_soft_traced, shading_rate='VERTEX',
            ambient_occlusion=True, shadow_default='RAY')
    _agrees('soft traced shadows and occlusion, Shading Rate Face',
            shape=_soft_traced, shading_rate='FACE',
            ambient_occlusion=True, shadow_default='RAY')


def test_s5_force_model_gouraud_and_flat():
    for model in ('GOURAUD', 'FLAT', 'N64_COMBINE'):
        _agrees(f'Ambient occlusion, Force Model {model}',
                force_model=model, ambient_occlusion=True)
        _agrees(f'Radiosity, Force Model {model}', force_model=model,
                radiosity=True)


# --------------------------------------------------------- (M) the mechanism


def _corner_runs(device_name, **kw):
    """Every corner-light run a frame makes: (rate, the triangles, the
    job's random stream as the run found it)."""
    runs = []
    real = R.shade_vertex_rate

    def spy(job, tri_subset, rate, st=None):
        if getattr(job, 'rate_mode', None) == 'LIGHT':
            state = job.rng.bit_generator.state
            runs.append((str(rate), np.array(tri_subset, np.int64),
                         (state['state']['state'], state['state']['inc'])))
        return real(job, tri_subset, rate, st)

    R.shade_vertex_rate = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if device_name == 'GPU':
                with fakedevice.installed():
                    _img, v = _render('GPU', **kw)
            else:
                _img, v = _render('CPU', **kw)
    finally:
        R.shade_vertex_rate = real
    return runs, v


def _same_runs(a, b):
    return len(a) == len(b) and all(
        x[0] == y[0] and np.array_equal(x[1], y[1]) and x[2] == y[2]
        for x, y in zip(a, b))


def test_m1_the_driver_road_makes_the_cpu_roads_call():
    for label, kw in (
            ('Shading Rate Vertex', dict(shading_rate='VERTEX')),
            ('Shading Rate Face', dict(shading_rate='FACE')),
            ('SEGA_MODEL3', dict(force_model='SEGA_MODEL3'))):
        cpu, _v = _corner_runs('CPU', ambient_occlusion=True, **kw)
        gpu, v = _corner_runs('GPU', ambient_occlusion=True, **kw)
        check(f'{label}: the frame shades on the driver',
              v.get('engaged') is True, str(v.get('why'))[:150])
        check(f'{label}: the CPU road lights the corners in ONE run a rate',
              len(cpu) == 1, f'{len(cpu)} runs')
        check(f'{label}: the driver\'s road makes that run and no other -- '
              'the same triangles, on the same random stream',
              _same_runs(cpu, gpu),
              f'{len(gpu)} runs of {[int(r[1].size) for r in gpu]} '
              f'triangles against {[int(r[1].size) for r in cpu]}')


def _mixed_rates(sc, st):
    """The Ball at the Vertex rate and the Box at the Face rate, by the
    materials' own models, beside a pixel-rate Floor."""
    sc.materials[1].use_override = True
    sc.materials[1].model = 'GOURAUD'
    sc.materials[2].use_override = True
    sc.materials[2].model = 'FLAT'


def _fresh_stream(seed=0):
    state = np.random.default_rng(seed).bit_generator.state
    return (state['state']['state'], state['state']['inc'])


def _mixed_and_soft(sc, st):
    _mixed_rates(sc, st)
    _soft_traced(sc, st)


def test_m2_vertex_then_face_as_the_cpu_orders_them():
    plain = {}                     # the demo scene's own three materials
    # the Floor shades per pixel FIRST on the CPU road, with everything
    # that samples: occlusion, the gather, soft traced shadows. Every one
    # of its fragments carries its pixel, so none of it reads the job's
    # sequential stream -- the corner runs find it untouched, which is
    # what lets the driver's road (no pixel-rate CPU pass at all) start
    # where the CPU road does
    kw = dict(graphs=plain, shape=_mixed_and_soft, ambient_occlusion=True,
              radiosity=True, shadow_default='RAY')
    cpu, _v = _corner_runs('CPU', **kw)
    gpu, v = _corner_runs('GPU', **kw)
    check('a frame of three rates shades on the driver',
          v.get('engaged') is True, str(v.get('why'))[:150])
    check('the CPU road lights the Vertex rate, then the Face rate',
          [r[0] for r in cpu] == ['VERTEX', 'FACE'], str([r[0] for r in cpu]))
    check('... the first from the stream as the job made it: the '
          'pixel-rate pass before it drew nothing from it',
          len(cpu) == 2 and cpu[0][2] == _fresh_stream())
    check('... the second from the stream the first left',
          len(cpu) == 2 and cpu[0][2] != cpu[1][2])
    check('the driver\'s road makes the same two runs', _same_runs(cpu, gpu),
          str([(r[0], int(r[1].size)) for r in gpu]))
    _agrees('three rates in one frame, everything that samples', **kw)
    _agrees('three rates in one frame, with occlusion', plain,
            shape=_mixed_rates, ambient_occlusion=True)
    _agrees('three rates in one frame, with radiosity', plain,
            shape=_mixed_rates, radiosity=True)


def test_m3_a_refine_pass_lights_its_own_triangles():
    # an adaptive anti-aliasing pass shades the flagged pixels only: on
    # the CPU its corner light is theirs, and the driver's road is handed
    # the same fragment set
    _agrees('adaptive anti-aliasing, occlusion at Shading Rate Vertex',
            aa_mode='ADAPTIVE', aa_samples=3, shading_rate='VERTEX',
            ambient_occlusion=True)
    _agrees('adaptive anti-aliasing, radiosity at Shading Rate Face',
            aa_mode='ADAPTIVE', aa_samples=3, shading_rate='FACE',
            radiosity=True)


def test_m4_a_render_region_lights_its_own_triangles():
    box = dict(use_border=True, border_min_x=0.2, border_min_y=0.15,
               border_max_x=0.7, border_max_y=0.8)
    _agrees('a render region, occlusion at Shading Rate Vertex',
            shading_rate='VERTEX', ambient_occlusion=True, **box)
    _agrees('a render region, Normal Source: Face under SATURN_ADD',
            force_model='SATURN_ADD', normal_source='FACE', **box)


def _refusing_driver(device):
    """A driver that rejects every material pass: the frame refuses at
    the compile, AFTER the corners were lit."""
    device.compile_dynamic = lambda name, fragment, spec: (
        None, 'the test said no')


def test_m5_a_frame_refused_after_the_corner_light_is_the_cpus():
    for label, kw in (
            ('occlusion at Shading Rate Vertex',
             dict(shading_rate='VERTEX', ambient_occlusion=True)),
            ('radiosity at Shading Rate Face',
             dict(shading_rate='FACE', radiosity=True)),
            ('occlusion under S22_MODULATE',
             dict(force_model='S22_MODULATE', ambient_occlusion=True))):
        _refuses(f'a driver that rejects the pass, {label}',
                 'the driver rejected', driver=_refusing_driver, **kw)


def test_m8_corner_runs_cut_into_chunks():
    # past MIN_CHUNK corners and with more than one thread, a corner run
    # is cut into chunks and each chunk draws from a generator of its own
    # (seed + 7919 * chunk): which corner gets which numbers is then the
    # chunking's, and the chunking is the run's. The same run, the same
    # chunks
    keep = R.MIN_CHUNK
    R.MIN_CHUNK = 16
    try:
        whole, _g, _v = _pair(shading_rate='VERTEX', ambient_occlusion=True)
        cut, gpu, v = _pair(shading_rate='VERTEX', ambient_occlusion=True,
                            threads=4)
        d = float(np.abs(cut - gpu).max())
        check('the chunked corner run is another picture on the CPU (the '
              'chunks draw their own numbers)',
              float(np.abs(cut - whole).max()) > 1e-3,
              f'{float(np.abs(cut - whole).max()):.2e} apart')
        check('occlusion at Shading Rate Vertex, the corners in chunks: '
              'shades on the driver, the CPU\'s frame',
              v.get('engaged') is True and d <= TOL,
              f'engaged {v.get("engaged")}, {d:.2e} apart')
        _agrees('radiosity at Shading Rate Face, the corners in chunks',
                shading_rate='FACE', radiosity=True, threads=4)
    finally:
        R.MIN_CHUNK = keep


def _override_gouraud(sc, st):
    """The material's own model override over a node that names another:
    the CPU takes the override's RATE (Gouraud: the corners) and the
    node's formula."""
    sc.materials[1].use_override = True
    sc.materials[1].model = 'GOURAUD'


def test_m6_a_pass_at_another_rate_than_the_cpus_refuses():
    _refuses('a Gouraud override over a Phong node',
             'rate on the CPU', shape=_override_gouraud)
    _agrees('the override alone, no node to disagree with (held)', {},
            shape=_mixed_rates)


def test_m7_the_whole_material_light_is_untouched():
    # `vertex_light_corners` keeps lighting every triangle of a material
    # (a motion frame's light, and the record's); the frame's light is
    # the same numbers wherever a corner's light is the corner's own
    from ..core import raster
    from ..gpu import shade as GS
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
    st.threads = 1
    st.shading_rate = 'VERTEX'
    sc = _scene(st, {1: _ball()})
    R.clear_caches()
    with contextlib.redirect_stdout(io.StringIO()):
        view, _p, vp, eye = R.camera_matrices(sc.camera, W, H)
        g = raster.GBuffer(W, H)
        raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g,
                         depth_bits=st.depth_precision)
        R._build_shadows(sc, st, sc.mesh)
        job = R.ShadeJob(sc, st, R.prepare_textures(sc, st), None, view,
                         eye, W, H)
        GS._PLAN_CACHE.clear()
        passes, why, _atl = GS.plan_frame(job, g)
    if not check('the plan has corner-rate passes', passes is not None
                 and all(b.get('vlight') for _m, _n, _s, b in passes),
                 str(why)):
        return
    imgs, seen = GS._frame_vlight(job, g, passes)
    shown = np.unique(g.tri[g.mask()])
    check('the frame lights the triangles it shows, and only those',
          np.array_equal(np.nonzero(seen)[0], shown),
          f'{int(seen.sum())} lit of {int(sc.mesh.tris.shape[0])}, '
          f'{shown.size} shown')
    worst = 0.0
    for mi, _n, _s, b in passes:
        whole = GS._vlight_image(job, b['vlight'])
        worst = max(worst, GS._vlight_gap(sc.mesh, b['vlight'],
                                          imgs[int(mi)], whole, seen))
        own = GS._own_rows(sc.mesh, b['vlight'])
        rows = imgs[int(mi)].reshape(-1, 4)[:own.size]
        check(f"material {mi}'s image holds its own rows alone",
              not np.any(rows[~own]) and np.any(rows[own]))
    check('with no occlusion and smooth or split faces, that is the light '
          'of the whole material at those corners', worst <= 1e-6,
          f'{worst:.2e} apart')


def test_m9_one_rate_table_for_both_roads():
    # `_shade_all` is 1.94.0's to the letter and builds its rate table
    # inline; the driver's road cannot run it and reads the same table
    # from `render.material_rates`. Two copies of three statements, held to
    # one answer here: every light model, named by a Halcyon Shader, by the
    # material's own override and by Force Model, at the three scene rates
    # -- the rate `_shade_all` DISPATCHES each material at (its two
    # shading calls are stood in for and only say who was sent where)
    import copy
    from ..core import shading as SH
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
    st.threads = 1
    sc = _scene(st, {})
    R.clear_caches()
    with contextlib.redirect_stdout(io.StringIO()):
        view, _p, _vp, eye = R.camera_matrices(sc.camera, W, H)
        job = R.ShadeJob(sc, st, R.prepare_textures(sc, st), None, view,
                         eye, W, H)
    mesh = sc.mesh
    n_mat = len(sc.materials)
    tri = np.array([int(np.nonzero(mesh.mat_index == m)[0][0])
                    for m in range(n_mat)], np.int32)
    bary = np.full((n_mat, 3), 1.0 / 3.0, np.float32)
    px = np.zeros(n_mat, np.int64)
    front = np.ones(n_mat, bool)
    took = {}

    def chunked(job, tri_idx, bary, px, py, front, blin, st, progress=None):
        for t in tri_idx:
            took[int(mesh.mat_index[t])] = 'PIXEL'
        return np.zeros((tri_idx.size, 4), np.float32)

    def interpolated(job, tri_idx, bary, rate, st=None, px=None, py=None,
                     front=None, blin=None):
        for t in tri_idx:
            took[int(mesh.mat_index[t])] = str(rate)
        return np.zeros((tri_idx.size, 4), np.float32)

    plain = list(sc.materials)
    models = [item[0] for item in SH.MODEL_ITEMS]
    wrong = []
    rates_met = set()
    cases = 0
    keep = R._shade_chunked, R._shade_interpolated
    R._shade_chunked, R._shade_interpolated = chunked, interpolated
    try:
        for model in models:
            for dial in ('PIXEL', 'VERTEX', 'FACE'):
                for how in ('node', 'override', 'force'):
                    sc.materials[:] = plain
                    st.shading_rate = dial
                    st.force_model = model if how == 'force' else 'NONE'
                    if how == 'node':
                        sc.materials[1] = Material(
                            name='P1', index=plain[1].index,
                            graph=_ball(model=model))
                    elif how == 'override':
                        mat = copy.copy(plain[2])
                        mat.use_override = True
                        mat.model = model
                        sc.materials[2] = mat
                    took.clear()
                    R._shade_all(job, tri, bary, px, px, front, None, st)
                    table = R.material_rates(sc, st)
                    per = [str(r) for r in R._frag_rates(
                        sc, st, np.arange(n_mat))]
                    cases += 1
                    rates_met.update(took.values())
                    if any(took.get(m) != table.get(m) or took.get(m) != per[m]
                           for m in range(n_mat)):
                        wrong.append((model, dial, how, dict(took),
                                      dict(table)))
    finally:
        R._shade_chunked, R._shade_interpolated = keep
        sc.materials[:] = plain
    check(f'the rate `_shade_all` dispatches a material at is the one '
          f'`material_rates` gives, for every light model ({len(models)}) '
          f'named by a node, by the override and by Force Model at the '
          f'three scene rates ({cases} tables)', not wrong,
          str(wrong[:2])[:300])
    check('... and the tables are not all one rate', rates_met ==
          {'PIXEL', 'VERTEX', 'FACE'}, str(sorted(rates_met)))
    # a triangle whose material index is past the list: clipped onto it
    st.shading_rate, st.force_model = 'VERTEX', 'NONE'
    flat = copy.copy(plain[2])
    flat.use_override, flat.model = True, 'FLAT'
    sc.materials[:] = plain[:2] + [flat]
    try:
        keep_idx = mesh.mat_index
        mesh.mat_index = mesh.mat_index.copy()
        mesh.mat_index[tri[0]] = n_mat + 4
        took.clear()
        R._shade_chunked, R._shade_interpolated = chunked, interpolated
        R._shade_all(job, tri, bary, px, px, front, None, st)
        past = str(R._frag_rates(sc, st, np.array([n_mat + 4]))[0])
        check('a material index past the list takes the last material\'s '
              'rate on both', took.get(n_mat + 4) == past == 'FACE',
              f'{took} {past}')
    finally:
        R._shade_chunked, R._shade_interpolated = keep
        mesh.mat_index = keep_idx
        sc.materials[:] = plain


# -------------------------------------------------------------- (R) real time


def _viewport(shape=None, **kw):
    from . import test_r255_realtime as T
    st = T._settings(**kw)
    sc = T._scene(st)
    if shape is not None:
        shape(sc, st)
    return T, st, sc


def test_r1_a_plain_vertex_rate_scene_still_arms():
    from ..gpu import device
    from ..gpu import realtime as RTM
    for rate in ('VERTEX', 'FACE'):
        T, st, sc = _viewport(shading_rate=rate)
        keep = RTM.SLOW_FRAME_MS
        RTM.SLOW_FRAME_MS = 1e12          # the "hardware" here is NumPy
        try:
            with fakedevice.installed(), \
                    contextlib.redirect_stdout(io.StringIO()):
                ref, rec, facts = T._frame(sc, st, T.CAM_A, record=True)
                notes = [p for _t, k, p in rec.notes.values()
                         if k == 'vlight']
                plain, _r, _f = T._frame(sc, st, T.CAM_A)
                out = device.Target(T.W, T.H)
                kit, why = RTM.arm(rec, facts[0], facts[1], out)
                ok, info = (kit.draw(T._cam_copy(sc, T.CAM_B), out)
                            if kit is not None else (False, why))
                got = device.read_target(out) if ok else None
                ref_b, _r, _f = T._frame(sc, st, T.CAM_B)
                if kit is not None:
                    kit.release()
        finally:
            RTM.SLOW_FRAME_MS = keep
        check(f'Shading Rate {rate.title()}: a recorded refine leaves the '
              'light of the whole material on its record, and how far the '
              'frame\'s own stands from it',
              len(notes) >= 1 and all(
                  len(p) > 4 and isinstance(p[3], np.ndarray)
                  and p[4] is not None and p[4] <= RTM.VLIGHT_VIEW_TOL
                  for p in notes),
              str([None if len(p) <= 4 else p[4] for p in notes]))
        check(f'Shading Rate {rate.title()}: recording a frame does not '
              'move a bit of it (held)', np.array_equal(ref, plain))
        check(f'Shading Rate {rate.title()}: the refine arms the real-time '
              'road (held)', kit is not None, str(why)[:200])
        share = RTM._differ_share(got, ref_b) if ok else 1.0
        check(f'Shading Rate {rate.title()}: its moving frame is the '
              'standard road\'s at that camera (held)',
              ok and share <= RTM.TRIAL_SHARE,
              f'{share * 100.0:.2f}% of pixels differ' if ok
              else str(info)[:200])


def _declined(label, shape=None, **kw):
    from ..gpu import realtime as RTM
    T, st, sc = _viewport(shape, **kw)
    st_cpu = st.copy()
    st_cpu.render_device = 'CPU'
    with contextlib.redirect_stdout(io.StringIO()):
        cpu, _r, _f = T._frame(sc, st_cpu, T.CAM_A)
        with fakedevice.installed():
            ref, rec, facts = T._frame(sc, st, T.CAM_A, record=True)
            engaged = R.LAST_GPU_VERDICT.get('engaged') is True
            plain, _r, _f = T._frame(sc, st, T.CAM_A)
            kit, why = RTM.build(rec, facts[0], facts[1])
            said = RTM.status(st)
            if kit is not None:
                kit.release()
    d = float(np.abs(np.asarray(ref, np.float32)
                     - np.asarray(cpu, np.float32)).max())
    check(f'{label}: the refine shades on the driver, the CPU\'s frame',
          engaged and d <= TOL, f'engaged {engaged}, {d:.2e} apart')
    check(f'{label}: ... the same frame recorded or not',
          np.array_equal(ref, plain))
    check(f'{label}: the real-time road declines the frame by name',
          kit is None and VIEW_BOUND in str(why), str(why)[:230])
    check(f'{label}: ... and the panel says it', VIEW_BOUND in said,
          said[:200])


def test_r2_a_corner_light_that_follows_the_view_is_declined_by_name():
    _declined('occlusion at Shading Rate Vertex', shading_rate='VERTEX',
              ambient_occlusion=True)
    _declined('radiosity at Shading Rate Face', shading_rate='FACE',
              radiosity=True)
    _declined('Normal Source: Face on shared vertices, Shading Rate Vertex',
              shape=_flat_ball, shading_rate='VERTEX',
              normal_source='FACE')


def test_r3_an_armed_kit_asks_again_at_every_refine():
    # the kit of a scene whose corner light is the corners' own; the next
    # refine of "the same scene state" is one whose light follows the
    # view (a camera that hides a triangle shows it): the kit goes
    from ..gpu import device
    from ..gpu import realtime as RTM
    T, st, sc = _viewport(shading_rate='VERTEX')
    T2, st2, sc2 = _viewport(shading_rate='VERTEX', ambient_occlusion=True)
    with fakedevice.installed(), contextlib.redirect_stdout(io.StringIO()):
        kit, why, out, _ref = T._armed(sc, st)
        if kit is None:
            check('the plain scene arms', False, str(why)[:200])
            return
        _ref2, rec2, facts2 = T2._frame(sc2, st2, T.CAM_B, record=True)
        kit2, why2 = RTM.arm(rec2, facts2[0], facts2[1], out, prior=kit)
        last = dict(RTM.LAST)
    check('the plain scene arms', True)
    check('a later refine whose corner light follows the view withdraws '
          'the armed kit, by name', kit2 is None and VIEW_BOUND in str(why2),
          str(why2)[:230])
    check('... released, and on the panel', kit.dead is not None
          and last.get('status') == 'refused'
          and VIEW_BOUND in str(last.get('why')),
          f'{kit.dead} {last.get("status")}')


def test_r4_a_record_past_its_byte_bound_is_no_verdict():
    # no whole-material light on the record, so no distance either: the
    # probe lights both cameras itself and the trial has the frame
    from ..gpu import realtime as RTM
    from ..gpu import shade as GS
    T, st, sc = _viewport(shading_rate='VERTEX', ambient_occlusion=True)
    keep = GS.VLIGHT_KEEP_BYTES
    calls = []
    real = GS._vlight_image

    def spy(job, spec):
        calls.append(int(spec['mat']))
        return real(job, spec)

    with fakedevice.installed(), contextlib.redirect_stdout(io.StringIO()):
        try:
            GS.VLIGHT_KEEP_BYTES = 0
            GS._vlight_image = spy
            _ref, rec, _facts = T._frame(sc, st, T.CAM_A, record=True)
        finally:
            GS.VLIGHT_KEEP_BYTES = keep
            GS._vlight_image = real
    notes = [p for _t, k, p in rec.notes.values() if k == 'vlight']
    check('past the byte bound a recorded frame lights nothing for the '
          'record', calls == [] and len(notes) >= 1
          and all(p[3] is None and p[4] is None for p in notes),
          f'{len(calls)} runs')
    check('... and the real-time road has no verdict from it',
          RTM._view_bound_vlight(rec) is None)


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R261: the corner light of a vertex- or face-rate pass')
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
    print(f'all {len(tests)} R261 corner-light tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
