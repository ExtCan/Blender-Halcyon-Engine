"""R254: the Area lamp's form factor on the GPU road, at any size and distance.

    (A) the measuring instrument: tests/fakedevice.driver_trig() runs the
        simulator with the asin / acos a GLSL driver computes
    (B) the emitted contour against the CPU's over shape x size x distance,
        lit, at grazing angles and with the lamp across the horizon
    (C) distant lamps and strips: what is left is rounding, linear in
        distance / shortest side
    (D) whole frames through the plan (the texel road): small and distant
        lamps at the deferred bar, ordinary lamps where they were
    (E) no step where the arc changes from the series to acos
    (F) degenerate receivers: on a corner, on an edge, in the lamp's plane
    (G) neutrality: nothing of this in a frame without an Area lamp

gpu/material._area_function used to take each arc of the Stokes contour
as 2 * asin(|a - b| / 2) of two normalised float32 corner vectors. Far
from a small face the contour's terms cancel to (side / distance)^2, so
the float32 error grew as (distance / side)^2 -- and a driver's asin is
pi/2 minus a polynomial, good to an absolute 4e-4, so on real OpenGL the
arcs of a Size 0 lamp were noise where the simulator (NumPy's asin) still
passed. Every proof here runs twice: with the exact functions and with
the driver's.

R258: the contour is no longer a float32 walk. gpu/material carries each
of its numbers as a double-float32 pair and calls no asin, acos or atan
of a driver's (tests/test_r258_area_double.py), so what this module
measured as rounding is gone: every bar below that held a share of the
lamp's peak now holds a float32 step of it, the two precisions read the
same figure, and section E walks the knots of the kit's own arctangent
where it walked the series / acos switch. Each changed pin says what it
was.

    python -m halcyon.tests.test_r254_area_contour
"""
import contextlib
import re
import sys
import traceback

import numpy as np

from . import utf8_console
from .test_render import base_settings
from .scenebuild import _mesh_concat, cube, look_at_matrix, plane, sphere
from . import fakedevice
from .test_r251_lighting_lamps import _run_glsl
from ..core import lights as LI
from ..core import raster as CRg
from ..core import render as R
from ..core.scene import Camera, Light, Material, ObjectInfo, Scene, World
from ..gpu import material as GM
from ..gpu import shade as GSH
from ..shaders import builtins as BI

FAILS = []
f32 = np.float32
W, H = 96, 72
#: one float32 step of a value, as a share of it (R258: what an Area
#: lamp's form factor may differ from the CPU's by, at the lamp's peak)
STEP = 2.0 ** -23

#: where every lamp of the rig is aimed, and the direction it sits in
AIM = np.array((0.3, -0.2, 0.0))
LDIR = np.array((0.35, -0.45, 0.82))
LDIR = LDIR / np.linalg.norm(LDIR)

#: the two precisions every twin proof runs under
PRECISIONS = (('exact asin / acos', contextlib.nullcontext),
              ('a driver\'s asin / acos', fakedevice.driver_trig))

#: the acceptance grid: shape (with the second side as a share of the
#: first), Size, distance
GRID_SHAPES = (('DISK', 1.0), ('SQUARE', 1.0), ('RECTANGLE', 0.4),
               ('ELLIPSE', 0.4))
GRID_SIZES = (0.0, 0.02, 0.1, 0.25, 1.0)
GRID_DISTS = (1.0, 6.0, 20.0, 40.0)


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# --------------------------------------------------------------------- rig


def _lamp(shape, sx, sy=None, dist=6.0, gamma=1.0, roll=0.4, aim=AIM,
          direction=LDIR, energy=1.0):
    """One Area lamp `dist` units from `aim`, facing it, rolled about its
    own axis so no edge is parallel to a world axis. Its Distance dial
    (decay_end) is the distance, so the lit peak is the same at every
    distance (the form factor scales as Distance^2 / d^2)."""
    pos = np.asarray(aim, np.float64) + np.asarray(direction) * dist
    mw = look_at_matrix(tuple(pos), tuple(aim))
    x, y = mw[:3, 0].astype(np.float64), mw[:3, 1].astype(np.float64)
    c, s = np.cos(roll), np.sin(roll)
    lt = Light(type='AREA', name='A', position=tuple(float(v) for v in pos),
               direction=tuple(float(v) for v in -mw[:3, 2]),
               energy=energy, shadow='NONE')
    lt.area_shape = shape
    lt.area_size = (float(sx), float(sx if sy is None else sy))
    lt.area_x = tuple(c * x + s * y)
    lt.area_y = tuple(-s * x + c * y)
    lt.frame_x, lt.frame_y = lt.area_x, lt.area_y
    lt.area_gamma = gamma
    lt.decay_end = float(dist)
    return lt


def _text(light, tx=False):
    """The emitter's text for one lamp: the pass's kit (R258: the
    double-float32 arithmetic every Area lamp's function calls, emitted
    once), then the lamp's own function."""
    consts = {'light_texels': tx}
    return GM.area_kit(consts) + GM._area_function(0, light, consts)


def _contour(light, P, N, fn=None):
    """(front, back) of the emitted hal_area_inp at the receivers, float64:
    the emitter's own text through the GLSL front end, under whatever
    asin / acos the simulator holds right now."""
    if fn is None:
        fn = _text(light)
    src = ('uniform vec3 uP;\nuniform vec3 uN;\nout vec4 Color;\n' + fn
           + 'void main() { vec2 r = hal_area_inp0(uP, uN); '
           'Color = vec4(r.x, r.y, 0.0, 1.0); }\n')
    out, err = _run_glsl(src, P.shape[0], uP=P.astype(f32), uN=N.astype(f32))
    if out is None:
        raise RuntimeError(err)
    return out[:, 0].astype(np.float64), out[:, 1].astype(np.float64)


def _cpu_contour(light, P, N):
    cf, cb = LI.area_inp(light, P.astype(f32), N.astype(f32), want_back=True)
    return cf.astype(np.float64), cb.astype(np.float64)


def _lit(half=3.0):
    """A floor patch facing up and a wall beside it."""
    xs = np.linspace(-half, half, 40)
    ys = np.linspace(-half, half, 30)
    X, Y = np.meshgrid(xs, ys)
    P1 = np.stack((X.ravel() + AIM[0], Y.ravel() + AIM[1],
                   np.zeros(X.size)), 1)
    N1 = np.tile((0.0, 0.0, 1.0), (P1.shape[0], 1))
    zs = np.linspace(0.0, 2.5, 16)
    Y, Z = np.meshgrid(ys, zs)
    P2 = np.stack((np.full(Y.size, AIM[0] - 1.0), Y.ravel() + AIM[1],
                   Z.ravel()), 1)
    N2 = np.tile((1.0, 0.0, 0.0), (P2.shape[0], 1))
    return np.concatenate((P1, P2)), np.concatenate((N1, N2))


def _grazing(light, seed=5):
    """The floor patch's points under normals 80 .. 89.9 degrees off the
    direction to the lamp."""
    rng = np.random.default_rng(seed)
    P = _lit()[0][:1200]
    w = np.asarray(light.position, np.float64)[None, :] - P
    w /= np.linalg.norm(w, axis=1)[:, None]
    t = np.cross(w, rng.normal(size=w.shape))
    t /= np.linalg.norm(t, axis=1)[:, None]
    ang = np.radians(rng.uniform(80.0, 89.9, size=P.shape[0]))
    return P, w * np.cos(ang)[:, None] + t * np.sin(ang)[:, None]


def _horizon(light, seed=7):
    """The floor patch's points under a normal whose horizon plane cuts
    THROUGH the lamp's face (part of the lamp is below the horizon): the
    normal is perpendicular to the direction to a random point of it."""
    rng = np.random.default_rng(seed)
    P = _lit()[0][:1200]
    sx, sy = LI.area_lit_sides(light)
    ax = np.asarray(light.area_x, np.float64) * (sx * 0.5)
    ay = np.asarray(light.area_y, np.float64) * (sy * 0.5)
    uv = rng.uniform(-0.6, 0.6, size=(P.shape[0], 2))
    c = np.asarray(light.position, np.float64)[None, :] \
        + ax[None, :] * uv[:, :1] + ay[None, :] * uv[:, 1:]
    w = c - P
    w /= np.linalg.norm(w, axis=1)[:, None]
    t = np.cross(w, rng.normal(size=w.shape))
    t /= np.linalg.norm(t, axis=1)[:, None]
    return P, t


def _err(light, P, N, peak=None):
    """(max |GLSL - CPU| over both sides as a share of `peak`, the CPU's
    peak at these receivers, every value finite)."""
    cf, cb = _cpu_contour(light, P, N)
    f, b = _contour(light, P, N)
    pk = max(float(cf.max()), float(cb.max()), 1e-30)
    scale = pk if peak is None else peak
    e = max(float(np.abs(f - cf).max()), float(np.abs(b - cb).max())) / scale
    return e, pk, bool(np.isfinite(f).all() and np.isfinite(b).all())


def _settings(**kw):
    st = base_settings(W, H, shadows=False, transparency='NONE')
    st.aa_mode = 'NONE'
    st.global_ambient = (0.0, 0.0, 0.0)
    for k, v in kw.items():
        if not hasattr(st, k):
            raise AttributeError(k)
        setattr(st, k, v)
    return st


def _scene(lights, st):
    """A floor, a box and a glossy ball around the lamps' aim point, seen
    from the side: lit, grazing and back-facing surfaces in one frame."""
    mats = [Material(name='Floor', index=0, model='LAMBERT',
                     diffuse=(0.75, 0.75, 0.75), specular_level=0.0),
            Material(name='Box', index=1, model='LAMBERT',
                     diffuse=(0.7, 0.6, 0.3), specular_level=0.0),
            Material(name='Ball', index=2, model='PHONG',
                     diffuse=(0.3, 0.6, 0.7))]
    mesh = _mesh_concat([plane(z=0.0, size=12.0, mat=0, obj=0),
                         cube(centre=(-1.2, 1.0, 0.6), size=1.2, mat=1,
                              obj=1),
                         sphere(centre=(1.2, -1.2, 0.7), radius=0.7, mat=2,
                                obj=2)])
    objs = [ObjectInfo(name=n, index=i, location=(0, 0, 0),
                       matrix_world=np.eye(4, dtype=f32))
            for i, n in enumerate(('Floor', 'Box', 'Ball'))]
    cam = Camera(matrix_world=look_at_matrix((8.0, -3.0, 5.0),
                                             (0.0, 0.0, 0.5)),
                 lens=32.0, sensor=36.0, clip_start=0.1, clip_end=200.0)
    sc = Scene(mesh=mesh, materials=mats, objects=objs, lights=list(lights),
               camera=cam, world=World(color=(0.0, 0.0, 0.0),
                                       ambient=(0.0, 0.0, 0.0)),
               settings=st)
    sc.images = {}
    return sc


def _plan(sc, st):
    """(job, gbuffer, passes, atlas, why) of the deferred frame."""
    LI.clear_shadow_cache()
    view, _p, vp, eye = R.camera_matrices(sc.camera, W, H)
    g = CRg.GBuffer(W, H)
    CRg.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g,
                  depth_bits=st.depth_precision)
    job = R.ShadeJob(sc, st, R.prepare_textures(sc, st), None, view, eye,
                     W, H)
    GSH._PLAN_CACHE.clear()
    passes, why, atl = GSH.plan_frame(job, g)
    return job, g, passes, atl, why


def _frames(make_lights):
    """(cpu frame, {precision label: simulated frame or None}, covered
    mask, why): one scene on the CPU and through plan_frame + simulate
    under both precisions (one plan: the swap reaches a compiled
    program)."""
    st = _settings()
    LI.clear_shadow_cache()
    cpu = np.asarray(R.render(_scene(make_lights(), st), st))
    st2 = _settings()
    job, g, passes, atl, why = _plan(_scene(make_lights(), st2), st2)
    sims = {}
    for label, trig in PRECISIONS:
        if passes is None:
            sims[label] = None
            continue
        with trig():
            out, hit = GSH.simulate(job, g, passes, atl)
        sims[label] = None if out is None else np.asarray(out)[..., :3]
        why = why if out is not None else hit
    return cpu, sims, g.tri >= 0, why


# ------------------------------------------- A. the measuring instrument


def test_a_driver_precision_instrument():
    """fakedevice.driver_trig() gives the simulator the asin / acos of a
    GLSL driver: an absolute error where NumPy's are exact, which near
    zero is no relative precision at all."""
    x = np.linspace(-1.0, 1.0, 40001).astype(f32)
    ea = np.abs(fakedevice.driver_asin(x).astype(np.float64)
                - np.arcsin(x.astype(np.float64)))
    ec = np.abs(fakedevice.driver_acos(x).astype(np.float64)
                - np.arccos(x.astype(np.float64)))
    check('the driver asin is good to an absolute 4e-4 over the domain '
          '(3.90e-4 measured on llvmpipe)',
          3.5e-4 < float(ea.max()) < 4.0e-4, f'max {float(ea.max()):.3e}')
    check('the driver acos is good to an absolute 1.6e-4 (1.56e-4 measured)',
          1.4e-4 < float(ec.max()) < 1.6e-4, f'max {float(ec.max()):.3e}')
    tiny = np.exp(np.linspace(np.log(3e-5), np.log(3e-4), 2001)).astype(f32)
    rel = np.abs(fakedevice.driver_asin(tiny).astype(np.float64)
                 - np.arcsin(tiny.astype(np.float64))) / tiny
    check('...which for an argument of 3e-5 .. 3e-4 is a relative error '
          'past 1e-3: the arc of a small face seen from far away',
          1e-3 < float(rel.max()) < 1e-2, f'max relative '
          f'{float(rel.max()):.2e}')
    check('both stay float32 and inside the functions\' ranges at the ends',
          fakedevice.driver_asin(x).dtype == f32
          and fakedevice.driver_acos(x).dtype == f32
          and abs(float(fakedevice.driver_asin(f32(1.0))) - np.pi / 2) < 1e-6
          and abs(float(fakedevice.driver_acos(f32(-1.0))) - np.pi) < 1e-6
          and float(fakedevice.driver_asin(f32(0.0))) == 0.0
          and bool(np.isfinite(fakedevice.driver_asin(
              np.array([-3.0, 3.0], f32))).all()))

    # a program compiled BEFORE the block runs the driver's functions
    # inside it and the exact ones again after it
    from ..shaders.compiler import try_compile
    prog, err = try_compile(
        'uniform float uX;\nout vec4 Color;\n'
        'void main() { Color = vec4(asin(uX), acos(uX), 0.0, 1.0); }\n',
        'GLSL')
    check('the probe shader compiles', prog is not None, str(err))
    if prog is None:
        return
    xs = np.linspace(-1.0, 1.0, 257).astype(f32)

    def run():
        outs, _d = prog.run({'uX': xs}, {}, xs.size)
        return np.asarray(outs['Color'], f32).reshape(xs.size, 4)
    exact = run()
    saved = BI.asin, BI.acos
    with fakedevice.driver_trig():
        inside = run()
        swapped = BI.asin is fakedevice.driver_asin \
            and BI.acos is fakedevice.driver_acos
    after = run()
    check('inside the block a compiled program computes the driver\'s '
          'asin and acos, bitwise',
          swapped and bool(np.array_equal(inside[:, 0],
                                          fakedevice.driver_asin(xs)))
          and bool(np.array_equal(inside[:, 1], fakedevice.driver_acos(xs))))
    check('...and the exact ones again after it',
          (BI.asin, BI.acos) == saved and bool(np.array_equal(after, exact))
          and not bool(np.array_equal(inside, exact)))
    try:
        with fakedevice.driver_trig():
            raise RuntimeError('boom')
    except RuntimeError:
        pass
    check('a block that raises still puts the exact functions back',
          (BI.asin, BI.acos) == saved)


# ---------------------------------- B. the contour over the acceptance grid


def test_b_contour_grid():
    """DISK / SQUARE / RECTANGLE / ELLIPSE at Size 0 .. 1 from 1 .. 40
    units, lit, grazing and across the horizon: the emitted contour is
    the CPU's within a float32 step of the lamp's lit peak under either
    precision (R254's float32 edge form: 0.045%; the contour before it:
    28% exact, 147% with the driver's asin)."""
    P, N = _lit()
    for label, trig in PRECISIONS:
        worst, where, finite, over_bar = 0.0, '', True, 0
        with trig():
            for shape, aspect in GRID_SHAPES:
                for size in GRID_SIZES:
                    for dist in GRID_DISTS:
                        lt = _lamp(shape, size, size * aspect, dist)
                        e1, pk, ok1 = _err(lt, P, N)
                        e2, _pk, ok2 = _err(lt, *_grazing(lt), peak=pk)
                        e3, _pk, ok3 = _err(lt, *_horizon(lt), peak=pk)
                        e = max(e1, e2, e3)
                        finite = finite and ok1 and ok2 and ok3
                        over_bar += int(e >= STEP)
                        if e > worst:
                            sx, sy = LI.area_lit_sides(lt)
                            worst = e
                            where = f'{shape} {sx:g} x {sy:g} at {dist:g}'
        # R258: the two bars were 6e-3 (the deferred bar) and 0.1% of
        # the peak, and the worst row measured 0.045%: float32 rounding
        # of the edge terms. The contour sums pairs now
        check(f'the grid under {label}: every row finite and within a '
              'float32 step of the lit peak', finite and over_bar == 0,
              f'{over_bar} of 80 rows over')
        check(f'the grid under {label}: the worst row is under 1.2e-7 of '
              'the peak', worst < STEP, f'{worst:.1e} ({where})')


# ------------------------------------------- C. distant lamps and strips


def test_c_distant_lamps_and_strips():
    """A Size 0 lamp a hundred units away and a strip two hundred units
    away draw the CPU's picture: within a float32 step of the peak, and
    with no law in distance / shortest side left (R254's float32 edge
    form left 2e-7 of the peak per unit of that ratio)."""
    P, N = _lit()
    rows = (('SQUARE', 0.0, 0.0, 100.0), ('DISK', 0.0, 0.0, 100.0),
            ('RECTANGLE', 1.0, 0.0, 60.0), ('ELLIPSE', 1.0, 0.0, 60.0),
            ('RECTANGLE', 4.0, 0.0, 200.0), ('ELLIPSE', 4.0, 0.0, 200.0),
            ('ELLIPSE', 2.0, 0.05, 100.0))
    for label, trig in PRECISIONS:
        worst, where, law = 0.0, '', 0.0
        with trig():
            for shape, sx, sy, dist in rows:
                lt = _lamp(shape, sx, sy, dist)
                e, _pk, ok = _err(lt, P, N)
                short = min(LI.area_lit_sides(lt))
                law = max(law, e / (dist / short))
                if e > worst or not ok:
                    worst = e if ok else float('inf')
                    where = f'{shape} {sx:g} x {max(sy, 0.02):g} at {dist:g}'
        # R258: the bars were 0.3% of the peak and 4e-7 of it per unit
        # of distance / shortest side (measured 2.1e-7: the float32 walk's
        # law). A pair has no such law short of a ratio of a hundred
        # thousand: the worst row is a float32 step or nothing
        check(f'distant lamps and strips under {label}: within a float32 '
              'step of the peak (R254: 0.15%; the contour before it 71% '
              '.. 218% exact for Size 0 at 100 units, 15% .. 24% with the '
              'driver\'s asin for the strips at 200)', worst < STEP,
              f'{worst:.1e} ({where})')
        check(f'...and nothing grows with distance / shortest side '
              f'({label}): under 1e-10 of the peak per unit of that ratio '
              '(R254: 2e-7)', law < 1e-10, f'{law:.2e}')
    # Gamma shapes the energy after the contour: the same proof holds
    for gamma in (0.5, 2.0):
        lt = _lamp('DISK', 0.1, 0.1, 20.0, gamma=gamma)
        with fakedevice.driver_trig():
            e, _pk, ok = _err(lt, P, N)
        # R258: the bar was 1e-3. What is left under Gamma is the pow
        # (the float32 pow of the CPU's float32 energy)
        check(f'Gamma {gamma}: a small distant disc under the driver\'s '
              'asin / acos, within four float32 steps of the peak',
              ok and e < 4 * STEP, f'{e:.1e}')


# ----------------------------------------------- D. frames through the plan


def test_d_frames_through_the_plan():
    """Whole frames (the texel road: the face rides hal_lights) against
    the CPU frame under both precisions. Small and distant lamps were 3
    to 197 codes off on a real driver; ordinary lamps stay where they
    were."""
    rows = (('SQUARE of Size 0 at 6 units', 'SQUARE', 0.0, None, 6.0),
            ('DISK of Size 0 at 6 units', 'DISK', 0.0, None, 6.0),
            ('SQUARE of Size 0 at 20 units', 'SQUARE', 0.0, None, 20.0),
            ('DISK of Size 0 at 20 units', 'DISK', 0.0, None, 20.0),
            ('SQUARE of Size 0 at 40 units', 'SQUARE', 0.0, None, 40.0),
            ('DISK of Size 0 at 40 units', 'DISK', 0.0, None, 40.0),
            ('DISK 0.1 at 40 units', 'DISK', 0.1, None, 40.0),
            ('DISK 0.25 at 40 units', 'DISK', 0.25, None, 40.0),
            ('RECTANGLE 1 x 0 at 60 units', 'RECTANGLE', 1.0, 0.0, 60.0),
            ('ELLIPSE 1 x 0 at 60 units', 'ELLIPSE', 1.0, 0.0, 60.0),
            ('SQUARE 1 at 6 units', 'SQUARE', 1.0, None, 6.0),
            ('DISK 1.5 at 6 units', 'DISK', 1.5, None, 6.0),
            ('RECTANGLE 1 x 0.4 at 3 units', 'RECTANGLE', 1.0, 0.4, 3.0))
    for name, shape, sx, sy, dist in rows:
        # expose the frame: the lamp's energy brings the CPU frame's top
        # to 0.8, so a difference reads in codes of a picture a user
        # would keep (the frame is linear in the energy)
        st = _settings()
        LI.clear_shadow_cache()
        dim = np.asarray(R.render(_scene([_lamp(shape, sx, sy, dist)], st),
                                  st))
        gain = 0.8 / max(float(dim[..., :3].max()), 1e-9)
        cpu, sims, cov, why = _frames(
            lambda: [_lamp(shape, sx, sy, dist, energy=gain)])
        top = float(cpu[cov][:, :3].max())
        for label, _trig in PRECISIONS:
            sim = sims[label]
            if sim is None:
                check(f'{name}: the frame plans and simulates ({label})',
                      False, str(why))
                continue
            d = np.abs(sim[cov] - cpu[cov][:, :3]).max(axis=1)
            # R258: the bar was 2e-3 (half a code). 1e-5 is a
            # four-hundredth of a code; the frames measure 5e-7 to
            # 1.6e-6, which is the ball's highlight under a view vector
            # one float32 step from the CPU's (docs-dev/r258: the CPU
            # normalises it twice, the pass once), not the lamp's term
            check(f'{name}: the GLSL frame is the CPU frame under {label} '
                  '(1e-5 of a frame whose top is 0.8)',
                  0.3 < top <= 1.0 and float(d.max()) < 1e-5,
                  f'max {float(d.max()):.2e} = {255 * float(d.max()):.4f} '
                  f'codes, frame top {top:.3f}')


# ------------------------------------------- E. no step at a knot


def _sweep(light, offset, d0, d1, n):
    """Receivers walking away from the lamp's face along its facing
    direction, `offset` units along its x axis from the centre, facing
    the lamp's plane, from d0 to d1 units in front of it."""
    pos = np.asarray(light.position, np.float64)
    fwd = np.asarray(light.direction, np.float64)
    fwd = fwd / np.linalg.norm(fwd)
    ax = np.asarray(light.area_x, np.float64)
    d = np.linspace(d0, d1, n)
    P = pos[None, :] + ax[None, :] * offset + fwd[None, :] * d[:, None]
    return d, P, np.tile(-fwd, (n, 1))


def _knots(light, P):
    """(receivers, edges) int: which piece of the kit's arctangent each
    edge's arc is taken from -- the table entry k of atan(k / 16) nearest
    the smaller-over-larger ratio of its sine and cosine, offset by 100
    where the two are swapped (an arc past 45 degrees) and by 1000 where
    the cosine is negative (past 90). Float64, from the CPU's corners."""
    c = LI.area_corners(light)
    out = []
    for a in range(c.shape[0]):
        ua = P - c[a][None, :]
        ub = P - c[(a + 1) % c.shape[0]][None, :]
        sn = np.linalg.norm(np.cross(ua, ub), axis=1)
        cs = (ua * ub).sum(axis=1)
        neg, acs = cs < 0, np.abs(cs)
        swap = sn > acs
        t = np.minimum(sn, acs) / np.maximum(np.maximum(sn, acs), 1e-300)
        k = np.floor(t * GM.AREA_DD_ATAN + 0.5).astype(np.int64)
        out.append(k + 100 * swap + 1000 * neg)
    return np.stack(out, 1)


def _steps(err, switches, w=8):
    """The largest step of `err` at any of the sample indices in
    `switches`: the mean of the w samples from it on against the w
    before it."""
    return max(float(abs(err[k:k + w].mean() - err[k - w:k].mean()))
               for k in switches)


def test_e_no_step_at_the_switch():
    """R258. The arc was the asin series under a sine of 0.4 and acos past
    it, and this test walked a receiver (and grew the lamp) across that
    one switch to show GLSL / CPU - 1 had no step there (1e-6 of the
    value exact, 4e-5 under a driver's acos). The arc is now the kit's
    arctangent, a table of atan(k / 16) and a series of what is left: it
    changes piece at every knot of the table and where sine and cosine
    swap, and no driver function is in it. The same walks cross those,
    and the value is the CPU's float32 the whole way, so there is nothing
    for a step to be made of."""
    check('the arctangent\'s table has sixteen intervals '
          '(GM.AREA_DD_ATAN)', GM.AREA_DD_ATAN == 16)
    sweeps = (('a SQUARE of Size 1, the receiver walking away along its '
               'axis', 'SQUARE', 0.0, 0.6, 4.0),
              ('a DISK of Size 1, the receiver walking away beside its rim',
               'DISK', 0.45, 0.02, 1.2))
    for name, shape, offset, d0, d1 in sweeps:
        lt = _lamp(shape, 1.0, None, 6.0, roll=0.0)
        d, P, N = _sweep(lt, offset, d0, d1, 3201)
        br = _knots(lt, P)
        sw = [k for k in range(16, d.size - 16)
              if bool((br[k] != br[k - 1]).any())]
        check(f'{name}: the sweep crosses knots of the table and both '
              'swaps', len(sw) >= 8 and bool((br >= 100).any())
              and bool((br % 1000 < 100).any()),
              f'{int((br[1:] != br[:-1]).sum())} edge crossings, the first '
              'at ' + ', '.join(f'{d[k]:.3f}' for k in sw[:6]) + ' units')
        if not sw:
            continue
        cf, _cb = _cpu_contour(lt, P, N)
        for label, trig in PRECISIONS:
            with trig():
                f, _b = _contour(lt, P, N)
            err = (f - cf) / cf
            # R258: the bars were 1e-6 of the value (exact) and 4e-5
            # (a driver's acos, whose own error stepped there)
            check(f'{name}: no step at any crossing under {label}, and '
                  'the value within a float32 step of the CPU\'s along the '
                  'whole sweep',
                  _steps(err, sw) < STEP
                  and float(np.abs(err).max()) < STEP,
                  f'largest step {_steps(err, sw):.2e} of the value; '
                  f'largest error anywhere on the sweep '
                  f'{float(np.abs(err).max()):.2e}')

    # the same crossings reached by growing the lamp under a still receiver
    sizes = np.linspace(0.8, 1.25, 46)
    errs = {label: [] for label, _t in PRECISIONS}
    side = []
    for size in sizes:
        lt = _lamp('SQUARE', float(size), None, 6.0, roll=0.0)
        _d, P, N = _sweep(lt, 0.0, 2.34, 2.35, 4)
        side.append(tuple(_knots(lt, P)[0]))
        cf, _cb = _cpu_contour(lt, P, N)
        fn = _text(lt)
        for label, trig in PRECISIONS:
            with trig():
                f, _b = _contour(lt, P, N, fn=fn)
            errs[label].append(float(np.abs((f - cf) / cf).max()))
    sw = [k for k in range(1, sizes.size) if side[k] != side[k - 1]]
    check('a SQUARE growing from 0.8 to 1.25 under a receiver 2.34 units '
          'in front of it changes knot', len(sw) >= 1,
          ', '.join(f'{sizes[k]:.2f}' for k in sw))
    for label, trig in PRECISIONS:
        worst = max(errs[label])
        check(f'...and every size is within a float32 step of the CPU\'s '
              f'under {label} (the bars were 1e-6 and 4e-5 of the value)',
              worst < STEP, f'{worst:.2e} of the value')


# ------------------------------------------- F. degenerate receivers


def test_f_degenerate_receivers():
    """A receiver on a corner, on an edge, at the face's centre, in the
    lamp's plane or behind it gives a finite number under both
    precisions, and the CPU's where the CPU's is defined."""
    for shape in ('SQUARE', 'DISK'):
        lt = _lamp(shape, 1.0, None, 6.0)
        c = LI.area_corners(lt)
        pos = np.asarray(lt.position, np.float64)
        fwd = np.asarray(lt.direction, np.float64)
        ax = np.asarray(lt.area_x, np.float64)
        pts = [c[0], c[1], 0.5 * (c[0] + c[1]), pos, pos + ax * 3.0,
               pos - fwd * 2.0, pos + fwd * 1e-4, pos + fwd * 1e4,
               c[0] + (c[1] - c[0]) * 3.0]
        names = ('a corner', 'the next corner', 'the middle of an edge',
                 'the centre of the face', 'in the plane beside the face',
                 'behind the lamp', 'a hair in front of the face',
                 'ten thousand units away', 'on an edge\'s line past it')
        rng = np.random.default_rng(3)
        Ns = rng.normal(size=(6, 3))
        Ns /= np.linalg.norm(Ns, axis=1)[:, None]
        P = np.repeat(np.asarray(pts), Ns.shape[0], axis=0)
        N = np.tile(Ns, (len(pts), 1))
        for label, trig in PRECISIONS:
            with trig():
                f, b = _contour(lt, P, N)
            check(f'{shape}: every degenerate receiver is finite under '
                  f'{label}', bool(np.isfinite(f).all()
                                   and np.isfinite(b).all()),
                  ', '.join(n for n, i in zip(names, range(len(pts)))
                            if not np.isfinite(
                                f[i * 6:i * 6 + 6]).all()))
        # behind the lamp nothing arrives, on either side of the surface
        i = names.index('behind the lamp') * 6
        check(f'{shape}: behind the lamp the energy is exactly 0',
              float(np.abs(f[i:i + 6]).max()) == 0.0
              and float(np.abs(b[i:i + 6]).max()) == 0.0)
        # well-defined neighbours: in front of the face, off its edges
        j = names.index('a hair in front of the face') * 6
        cf, cb = _cpu_contour(lt, P[j:j + 6], N[j:j + 6])
        pk = max(float(cf.max()), float(cb.max()), 1e-30)
        off = max(float(np.abs(f[j:j + 6] - cf).max()),
                  float(np.abs(b[j:j + 6] - cb).max())) / pk
        # R258: the bar was 2e-3 under the driver's acos (every edge
        # near 90 degrees ran its acos branch). No acos is asked now
        check(f'{shape}: a hair in front of the face the GLSL is the CPU '
              'to a float32 step of the peak (every edge near 90 degrees: '
              'where a driver\'s acos was used)', off < STEP,
              f'{off:.2e} of the peak')


# ------------------------------------------------------- G. neutrality


def test_g_neutrality():
    """The emitted Area text holds no asin, acos or atan and no unit
    corner vector; a frame without an Area lamp holds nothing of it at
    all; the hal_lights row is the row it was."""
    for shape in ('SQUARE', 'DISK'):
        lt = _lamp(shape, 0.5, None, 6.0)
        for tx in (False, True):
            txt = _text(lt, tx)
            n_edges = 4 if shape == 'SQUARE' else LI.AREA_DISC_SIDES
            code = re.sub(r'//[^\n]*', '', txt)
            # R258: the pin was "one guarded acos and one series
            # polynomial per edge". The arc is the kit's own arctangent,
            # written once, and an edge is a trip of the lamp's loop
            check(f'{shape} (texels {tx}): no asin, no acos, no atan, no '
                  'normalize; one edge term in a loop over the corners',
                  not re.search(r'(?<![\w_])(asin|acos|atan|normalize)\(',
                                code)
                  and txt.count('hal_area_term(qx, qy, qz, ') == 1
                  and f'for (int c = 0; c < {n_edges}; c++)' in txt
                  and txt.count('vec2 hal_dd_atan2(') == 1)
    lt = _lamp('SQUARE', 0.0, None, 6.0)
    txt = GM._area_function(0, lt, {'light_texels': False})
    oh = re.search(r'const vec3 hal_area_oh0\[4\] = vec3\[4\]\((.*)\);',
                   txt)
    got = np.array([[float(x) for x in c.split(',')] for c in re.findall(
        r'vec3\(([^)]*)\)', oh.group(1))], f32) if oh else np.zeros((4, 3))
    sx, sy = LI.area_lit_sides(lt)
    hx = np.asarray(lt.area_x, np.float64) * (sx * 0.5)
    hy = np.asarray(lt.area_y, np.float64) * (sy * 0.5)
    # R258: the pin read the four sums of two half-axis literals out of
    # the text (-hax - hay, ...). The corners are a table now, the CPU's
    # own offsets (area_corners - position), high word and low word
    check('the rectangle\'s corners are the CPU\'s, as it winds them '
          '(-x-y, -x+y, +x+y, +x-y)',
          oh is not None and bool(np.allclose(
              got, np.stack((-hx - hy, -hx + hy, hx + hy, hx - hy)),
              rtol=0, atol=1e-9))
          and bool(np.array_equal(got, GM.area_dd_values(lt)['offs'][0])))

    # a frame without an Area lamp: none of the contour's names
    def other():
        return [Light(type='POINT', name='P', position=(2.0, -2.0, 4.0),
                      energy=300.0, shadow='NONE'),
                Light(type='SUN', name='S', position=(0.0, 0.0, 5.0),
                      direction=(0.3, 0.2, -0.9), energy=1.0, shadow='NONE')]
    st = _settings()
    _job, _g, passes, _atl, why = _plan(_scene(other(), st), st)
    check('a frame of a point lamp and a sun plans', passes is not None,
          str(why))
    if passes is not None:
        text = '\n'.join(str(p[2]) for p in passes)
        check('...and its shaders hold nothing of the Area contour',
              len(text) > 1000 and 'hal_area_' not in text
              and 'hal_dd_' not in text)
    st = _settings()
    _job, _g, passes, _atl, why = _plan(
        _scene([_lamp('DISK', 0.5, None, 6.0)], st), st)
    if check('a frame of an Area lamp plans', passes is not None, str(why)):
        text = '\n'.join(str(p[2]) for p in passes)
        area = text[text.index('vec2 hal_dd_two('):
                    text.index('hal_area_inp0') + 400]
        check('...and holds the contour, with no asin and no acos in it',
              'hal_area_inp0' in text and 'hal_dd_atan2' in area
              and 'asin(' not in area and 'acos(' not in area)
    check('the hal_lights row keeps its sixteen texels (no channel was '
          'taken)', GM.LIGHT_TEXEL_STRIDE == 16)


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
    print('all R254 area-contour checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
