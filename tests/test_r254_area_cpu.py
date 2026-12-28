"""R254: the Area lamp's form factor on the CPU road, at any size and distance.

    (A) the measuring instrument: the same sum in extended precision
        (decimal, 50 digits, on every machine; np.longdouble beside it
        where that is wider than a double)
    (B) the contour against it: four shapes out to a distance of 100 000
        shortest sides, lit, at grazing angles and across the horizon
    (C) what is left is rounding, linear in distance / shortest side; the
        form it replaces followed the cube
    (D) ordinary lamps: the values and the frames are the ones the C's
        own arithmetic gives, to a float32 step
    (E) the GLSL twin against this contour, past the old horizon
    (F) degenerate receivers: on a corner, on an edge, in the lamp's plane
    (G) what did not move: the tail, both sides, Gamma, the compiled C

core/lights.area_inp took each arc of the Stokes contour as BI's
area_lamp_energy does: acos(dot(a, b)) of two normalised float64 corner
vectors, times the normalised cross(a, b). The acos of a near-1 dot sheds
1.1e-16 / arc^2 of the arc and the contour's terms, each of order side /
distance, cancel to (side / distance)^2: 3e-16 (square) to 4e-15 (disc) x
(distance / shortest side)^3 of the lamp's peak, which is 1% at a ratio of
13 000 to 34 000 -- and the float32 GLSL twin, rebuilt from exact edge
vectors, was then the more exact road. lights.area_stokes is the same sum
from the same edge vectors, in float64; `_c_stokes` below keeps the C's
arithmetic as the thing it is measured against.

    python -m halcyon.tests.test_r254_area_cpu
"""
import contextlib
import math
import sys
import traceback
from decimal import Decimal, localcontext

import numpy as np

from . import utf8_console
from .test_render import base_settings
from .scenebuild import demo_scene
from . import test_r254_area_contour as AC
from ..core import lights as LI
from ..core import render as R
from ..core.scene import Light

FAILS = []
f32 = np.float32
LD = np.longdouble
#: np.longdouble is the 80-bit (or wider) type here, not a double renamed
#: (it is a double on Windows and on Apple silicon)
WIDE = float(np.finfo(LD).eps) < 1e-18
#: the decimal reference's working precision, in digits
DIGITS = 50
#: every STEP-th receiver of the lit patch goes through the decimal sum
STEP = 7

#: the four shapes as distinct lamps at the smallest face (a Size 0
#: RECTANGLE is the Size 0 SQUARE: the clamp), shortest side 0.02
SMALL = (('SQUARE', 0.0, 0.0), ('DISK', 0.0, 0.0),
         ('RECTANGLE', 0.05, 0.0), ('ELLIPSE', 0.05, 0.0))
#: distance / shortest side of the sweep (units: x 0.02)
RATIOS = (300, 2000, 5000, 15000, 30000, 50000, 100000)
#: ordinary lamps: (label, shape, sx, sy, distance, Gamma)
ORDINARY = (('SQUARE 1 at 6 units', 'SQUARE', 1.0, None, 6.0, 1.0),
            ('DISK 1.5 at 6 units', 'DISK', 1.5, None, 6.0, 1.0),
            ('RECTANGLE 1 x 0.4 at 3 units', 'RECTANGLE', 1.0, 0.4, 3.0, 1.0),
            ('ELLIPSE 2 x 0.7 at 5 units', 'ELLIPSE', 2.0, 0.7, 5.0, 1.0),
            ('SQUARE 4 at 2.5 units', 'SQUARE', 4.0, None, 2.5, 1.0),
            ('DISK 6 at 2 units', 'DISK', 6.0, None, 2.0, 1.0),
            ('SQUARE 1 at 6 units, Gamma 2', 'SQUARE', 1.0, None, 6.0, 2.0),
            ('SQUARE 1 at 6 units, Gamma 0.5', 'SQUARE', 1.0, None, 6.0, 0.5),
            ('SQUARE 0.5 at 10 units', 'SQUARE', 0.5, None, 10.0, 1.0))


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ------------------------------------------------- the C's own arithmetic


def _c_stokes(light, P, N):
    """area_lamp_energy as the C computes it, and as core/lights computed
    it until this package: unit vectors to the corners, acos of their
    dot, the normalised cross. Kept verbatim -- it is what "the same sum"
    means, and what the new arithmetic must equal wherever this one is
    good."""
    corners = LI.area_corners(light)
    P64 = P.astype(np.float64)
    vec = []
    for c in corners:
        v = P64 - c[None, :]                              # VECSUB(v, co, area)
        v /= np.maximum(np.sqrt((v * v).sum(axis=1)), 1e-300)[:, None]
        vec.append(v)
    vn = -N.astype(np.float64)
    fac = np.zeros(P.shape[0], np.float64)
    nc = len(vec)
    for i in range(nc):
        a, b = vec[i], vec[(i + 1) % nc]
        cr = np.cross(a, b)
        cr /= np.maximum(np.sqrt((cr * cr).sum(axis=1)), 1e-300)[:, None]
        # saacos_d: acos clamped into its domain
        ang = np.arccos(np.clip((a * b).sum(axis=1), -1.0, 1.0))
        fac += ang * (vn * cr).sum(axis=1)
    return fac


@contextlib.contextmanager
def _c_arithmetic():
    """core/lights with the C's arithmetic back under area_inp (the tail
    -- dist^2 / A, the front test, both sides, Gamma -- is the one text
    for both, so only the contour differs)."""
    saved = LI.area_stokes
    LI.area_stokes = _c_stokes
    try:
        yield
    finally:
        LI.area_stokes = saved


# ------------------------------------------------- the same sum, wider


def _datan(x, tiny):
    """atan of a non-negative Decimal in the current context: the angle
    is halved until its tangent is under 0.05, then the series."""
    k = 0
    while x > Decimal('0.05'):
        x = x / (1 + (1 + x * x).sqrt())
        k += 1
    x2, term, s, n = x * x, x, x, 1
    while True:
        term = -term * x2
        n += 2
        t = term / n
        if abs(t) <= abs(s) * tiny:
            break
        s += t
    return s * (2 ** k)


def _dpi(tiny):
    """pi by Machin's formula, in the current context."""
    return 16 * _datan(Decimal(1) / 5, tiny) \
        - 4 * _datan(Decimal(1) / 239, tiny)


def _exact(light, P, N):
    """The Stokes sum of the polygon lights.area_corners describes, one
    Decimal a receiver, at DIGITS digits: every input is taken exactly
    (a float is a finite decimal), and the edge form leaves nothing to
    cancel but the sum itself, which costs five of the fifty digits at a
    ratio of 100 000."""
    with localcontext() as ctx:
        ctx.prec = DIGITS
        tiny = Decimal(10) ** -(DIGITS + 2)
        pi = _dpi(tiny)
        c = [tuple(Decimal(float(v)) for v in k)
             for k in LI.area_corners(light)]
        nc = len(c)
        e = [tuple(c[(i + 1) % nc][k] - c[i][k] for k in range(3))
             for i in range(nc)]
        out = []
        for p, nrm in zip(np.asarray(P, np.float64),
                          np.asarray(N, np.float64)):
            p = tuple(Decimal(float(v)) for v in p)
            vn = tuple(-Decimal(float(v)) for v in nrm)
            u = [tuple(p[k] - ci[k] for k in range(3)) for ci in c]
            fac = Decimal(0)
            for i in range(nc):
                a, b, ee = u[i], u[(i + 1) % nc], e[i]
                cr = (ee[1] * a[2] - ee[2] * a[1],
                      ee[2] * a[0] - ee[0] * a[2],
                      ee[0] * a[1] - ee[1] * a[0])
                n2 = cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]
                if n2 == 0:
                    continue                  # no edge plane: no term
                cl = n2.sqrt()
                dt = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
                if dt > 0:
                    arc = _datan(cl / dt, tiny)
                elif dt < 0:
                    arc = pi - _datan(cl / -dt, tiny)
                else:
                    arc = pi / 2
                fac += arc * (vn[0] * cr[0] + vn[1] * cr[1]
                              + vn[2] * cr[2]) / cl
            out.append(fac)
        return out


def _exact_ld(light, P, N):
    """The same sum in np.longdouble (meaningful where WIDE): the whole
    patch at once."""
    c = LI.area_corners(light).astype(LD)
    Pl = np.asarray(P, np.float64).astype(LD)
    vn = -np.asarray(N, np.float64).astype(LD)
    nc = c.shape[0]
    u = [Pl - c[i][None, :] for i in range(nc)]
    fac = np.zeros(Pl.shape[0], LD)
    for i in range(nc):
        j = (i + 1) % nc
        e = c[j] - c[i]                       # exact: 64 bits hold it
        a = u[i]
        cr = np.stack((e[1] * a[:, 2] - e[2] * a[:, 1],
                       e[2] * a[:, 0] - e[0] * a[:, 2],
                       e[0] * a[:, 1] - e[1] * a[:, 0]), 1)
        cl = np.sqrt((cr * cr).sum(axis=1))
        arc = np.arctan2(cl, (a * u[j]).sum(axis=1))
        fac += arc * ((vn * cr).sum(axis=1)
                      / np.maximum(cl, np.finfo(LD).tiny))
    return fac


def _dev(fac, exact):
    """|fac - exact| a receiver, float64; the difference is taken in the
    reference's own precision."""
    if isinstance(exact, np.ndarray):
        return np.abs(np.asarray(fac, np.float64).astype(LD)
                      - exact).astype(np.float64)
    with localcontext() as ctx:
        ctx.prec = DIGITS
        return np.array([float(abs(Decimal(float(f)) - t))
                         for f, t in zip(fac, exact)], np.float64)


def _peak(exact):
    if isinstance(exact, np.ndarray):
        return float(np.abs(exact).max())
    return max(abs(float(t)) for t in exact)


# --------------------------------------------------------------------- rig


def _patch():
    """The area-contour module's lit patch (a floor and a wall), as the
    float32 receivers both roads are handed."""
    P, N = AC._lit()
    return P.astype(f32), N.astype(f32)


def _short(light):
    return min(LI.area_lit_sides(light))


def _measure(light, P, N, peak=None, fn=None):
    """(share of the peak the contour is off the decimal sum by at its
    worst receiver, the same for the C's arithmetic, the peak): every
    STEP-th receiver."""
    Ps, Ns = P[::STEP], N[::STEP]
    ex = _exact(light, Ps, Ns)
    pk = _peak(ex) if peak is None else peak
    new = (LI.area_stokes if fn is None else fn)(light, Ps, Ns)
    old = _c_stokes(light, Ps, Ns)
    return (float(_dev(new, ex).max()) / pk, float(_dev(old, ex).max()) / pk,
            pk)


def _steps(a, b):
    """How many representable float32 values apart, element by element."""
    ia = np.asarray(a, f32).view(np.int32).astype(np.int64)
    ib = np.asarray(b, f32).view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, np.int64(-2 ** 31) - ia, ia)
    ib = np.where(ib < 0, np.int64(-2 ** 31) - ib, ib)
    return np.abs(ia - ib)


def _frame(lights, settings=None, scene=None):
    st = AC._settings() if settings is None else settings
    LI.clear_shadow_cache()
    sc = AC._scene(lights, st) if scene is None else scene
    return np.asarray(R.render(sc, st))


# ------------------------------------------- A. the measuring instrument


def test_a_the_instrument():
    """The reference is the same sum -- the same polygon, the same
    receivers, the same terms -- carried at fifty digits; where
    np.longdouble is wider than a double it gives the same numbers for a
    whole patch at once."""
    with localcontext() as ctx:
        ctx.prec = DIGITS
        tiny = Decimal(10) ** -(DIGITS + 2)
        pi = _dpi(tiny)
        check('the decimal atan: pi by Machin\'s formula to 48 digits',
              abs(pi - Decimal('3.14159265358979323846264338327950288419716'
                               '939937510')) < Decimal(10) ** -48)
        check('...4 atan(1) is that pi (the halving path)',
              abs(4 * _datan(Decimal(1), tiny) - pi) < Decimal(10) ** -47)
        xs = (1e-9, 3.7e-5, 0.01, 0.049, 0.051, 0.4, 1.0, 2.5, 1e3, 1e9)
        worst = max(abs(float(_datan(Decimal(x), tiny)) - math.atan(x))
                    / math.atan(x) for x in xs)
        check('...and it is math.atan from 1e-9 to 1e9, to a double\'s '
              'rounding', worst < 4e-16, f'max relative {worst:.1e}')
    P, N = _patch()
    # an easy lamp: every arithmetic agrees
    lt = AC._lamp('SQUARE', 1.0, None, 6.0)
    new, old, pk = _measure(lt, P, N)
    check('a SQUARE of Size 1 at 6 units: the decimal sum, lights.'
          'area_stokes and the C\'s arithmetic are one number to 1e-12',
          new < 1e-12 and old < 1e-12 and pk > 0.01,
          f'{new:.1e} / {old:.1e} of the peak {pk:.4f}')
    check('lights.area_stokes hands back the float64 sum, one a receiver',
          LI.area_stokes(lt, P, N).dtype == np.float64
          and LI.area_stokes(lt, P, N).shape == (P.shape[0],)
          and LI.area_inp(lt, P, N).dtype == f32)
    if not WIDE:
        note('np.longdouble is a double on this machine: the whole-patch '
             'checks below are skipped; every bar is still held against '
             'the decimal sum')
        return
    worst = 0.0
    for shape, sx, sy in SMALL:
        lt = AC._lamp(shape, sx, sy, 2000.0)
        Ps, Ns = P[::STEP], N[::STEP]
        ex = _exact(lt, Ps, Ns)
        worst = max(worst, float(_dev(_exact_ld(lt, Ps, Ns).astype(
            np.float64), ex).max() / _peak(ex)))
        # (the longdouble sum, rounded to a double, against the decimal)
    check('np.longdouble is wider than a double here, and the same sum in '
          'it is the decimal one at a ratio of 100 000 (to a double\'s '
          'rounding of the value)', worst < 1e-12, f'{worst:.1e} of the peak')


# ------------------------------------- B. the contour out to 100 000 sides


def test_b_contour_to_100000():
    """DISK / SQUARE / RECTANGLE / ELLIPSE with a shortest side of 0.02
    from 6 to 2000 units (a ratio of 300 to 100 000), ordinary lamps a
    hundred thousand sides away and strips: lights.area_stokes is the
    extended-precision sum within 1e-9 of the lamp's lit peak. The C's
    arithmetic is 28% to 370% off at the far end."""
    P, N = _patch()
    worst, where, old_far = 0.0, '', []
    for shape, sx, sy in SMALL:
        for ratio in RATIOS:
            lt = AC._lamp(shape, sx, sy, ratio * 0.02)
            new, old, _pk = _measure(lt, P, N)
            if new > worst:
                worst, where = new, f'{shape} at a ratio of {ratio}'
            if ratio == RATIOS[-1]:
                old_far.append(old)
    check('the four shapes at a shortest side of 0.02, 6 to 2000 units '
          'away: within 1e-9 of the lit peak at every distance',
          worst < 1e-9, f'worst {worst:.1e} ({where})')
    check('...where the C\'s arithmetic is 2% (the 0.05 x 0.02 rectangle) '
          'to several whole peaks (the disc) off at 2000 units',
          all(v > 0.02 for v in old_far) and max(old_far) > 1.0,
          ', '.join(f'{s[0]} {100 * v:.0f}%'
                    for s, v in zip(SMALL, old_far)))

    # the same ratio reached the other way: an ordinary lamp far away,
    # and a strip whose short side sets the ratio
    rows = (('SQUARE 1 at 100 000 units', 'SQUARE', 1.0, 1.0, 1e5),
            ('DISK 1 at 100 000 units', 'DISK', 1.0, 1.0, 1e5),
            ('RECTANGLE 1 x 0.4 at 40 000 units', 'RECTANGLE', 1.0, 0.4, 4e4),
            ('ELLIPSE 1 x 0.4 at 40 000 units', 'ELLIPSE', 1.0, 0.4, 4e4),
            ('RECTANGLE 4 x 0.02 at 2000 units', 'RECTANGLE', 4.0, 0.0, 2e3),
            ('ELLIPSE 4 x 0.02 at 2000 units', 'ELLIPSE', 4.0, 0.0, 2e3))
    worst, where = 0.0, ''
    for name, shape, sx, sy, dist in rows:
        lt = AC._lamp(shape, sx, sy, dist)
        new, _old, _pk = _measure(lt, P, N)
        if new > worst:
            worst, where = new, name
    check('ordinary lamps and strips at a ratio of 100 000: within 1e-9 '
          'of the lit peak', worst < 1e-9, f'worst {worst:.1e} ({where})')

    # grazing normals and a horizon through the face, at the far end
    worst, where = 0.0, ''
    for shape, sx, sy in SMALL:
        lt = AC._lamp(shape, sx, sy, 2000.0)
        _n, _o, pk = _measure(lt, P, N)
        for sname, (Pg, Ng) in (('grazing', AC._grazing(lt)),
                                ('horizon', AC._horizon(lt))):
            new, _old, _pk = _measure(lt, Pg.astype(f32), Ng.astype(f32),
                                      peak=pk)
            if new > worst:
                worst, where = new, f'{shape}, {sname}'
    check('...at grazing angles and with the receiver\'s horizon through '
          'the face (the signed sum, as BI leaves it): within 1e-9',
          worst < 1e-9, f'worst {worst:.1e} ({where})')

    # what area_inp hands the shader: the truth's value, rounded
    worst = 0
    for shape, sx, sy in SMALL:
        lt = AC._lamp(shape, sx, sy, 2000.0)
        Ps, Ns = P[::STEP], N[::STEP]
        ex = np.array([float(t) for t in _exact(lt, Ps, Ns)])
        dist = float(lt.decay_end)
        want = (np.maximum(ex, 0.0) * (dist * dist / LI.area_emit_area(lt))
                ).astype(f32)
        worst = max(worst, int(_steps(LI.area_inp(lt, Ps, Ns), want).max()))
    check('area_inp at a ratio of 100 000 is the extended-precision energy '
          'to one float32 step', worst <= 1, f'{worst} step(s)')

    if WIDE:
        worst, where = 0.0, ''
        for shape, sx, sy in SMALL:
            for ratio in RATIOS:
                lt = AC._lamp(shape, sx, sy, ratio * 0.02)
                ex = _exact_ld(lt, P, N)
                e = float(_dev(LI.area_stokes(lt, P, N), ex).max()) \
                    / _peak(ex)
                if e > worst:
                    worst, where = e, f'{shape} at a ratio of {ratio}'
        check('the whole patch (1680 receivers) under np.longdouble: '
              'within 1e-9 at every distance', worst < 1e-9,
              f'worst {worst:.1e} ({where})')


# ----------------------------------------------------- C. the two laws


def test_c_the_law():
    """What is left is the rounding of each term, good to a few ulps of
    itself: linear in distance / shortest side. The C's arithmetic lost
    the cube of that ratio."""
    P, N = _patch()
    law, where, cube = 0.0, '', {}
    for shape, sx, sy in SMALL:
        for ratio in RATIOS:
            lt = AC._lamp(shape, sx, sy, ratio * 0.02)
            new, old, _pk = _measure(lt, P, N)
            if new / ratio > law:
                law, where = new / ratio, f'{shape} at a ratio of {ratio}'
            if 2000 <= ratio <= 30000:
                cube.setdefault(shape, []).append(old / float(ratio) ** 3)
    check('the contour is within 2e-15 of the peak per unit of distance / '
          'shortest side, from a ratio of 300 to 100 000 (measured 3e-16 '
          'to 5e-16)', law < 2e-15, f'worst {law:.1e} ({where})')
    check('the C\'s arithmetic followed the cube of that ratio: between '
          '2000 and 30 000 its error / ratio^3 stays within a factor of 4 '
          'for each shape', all(max(v) < 4.0 * min(v) for v in cube.values()),
          ', '.join(f'{k} {min(v):.1e} .. {max(v):.1e}'
                    for k, v in cube.items()))
    check('...about 3e-16 x ratio^3 of the peak for a square and 4e-15 for '
          'a disc', 5e-17 < min(cube['SQUARE']) and max(cube['SQUARE']) < 1e-15
          and 1e-15 < min(cube['DISK']) and max(cube['DISK']) < 1.2e-14)
    # the two horizons in the units a user has: a Size 0 disc
    for dist, bar_old in ((260.0, 5e-3), (600.0, 5e-2)):
        lt = AC._lamp('DISK', 0.0, None, dist)
        new, old, _pk = _measure(lt, P, N)
        check(f'a Size 0 disc {dist:g} units away: the C\'s arithmetic is '
              f'over {100 * bar_old:g}% of the peak off, this contour under '
              '1e-10', old > bar_old and new < 1e-10,
              f'{100 * old:.2f}% against {new:.1e}')
    # the face without its clamp: the float64 contour no longer needs it
    saved = LI.AREA_MIN_SIDE
    try:
        LI.AREA_MIN_SIDE = 1e-6
        lt = AC._lamp('DISK', 0.0, None, 6.0)
        new, old, _pk = _measure(lt, P, N)
    finally:
        LI.AREA_MIN_SIDE = saved
    check('with the 0.02 clamp lifted a face of 1e-6 at 6 units (a ratio '
          'of six million) is still drawn to 1e-7 of its peak -- the clamp '
          'is the float32 twin\'s now, and the two roads share it',
          new < 1e-7 and old > 1.0 and LI.AREA_MIN_SIDE == 0.02,
          f'{new:.1e}, where the C\'s arithmetic is {old:.0f} peaks off')


# ------------------------------------------- D. ordinary lamps are today's


def test_d_ordinary_lamps_are_todays():
    """An ordinary lamp's energies and frames are the ones the C's
    arithmetic gives: almost every float32 value bitwise, the rest one
    step. A small distant lamp moves by what the C's arithmetic was off
    by."""
    P, N = _patch()
    n = moved = 0
    worst, where = 0.0, ''
    for name, shape, sx, sy, dist, gamma in ORDINARY:
        lt = AC._lamp(shape, sx, sy, dist, gamma=gamma)
        sets = ((P, N),) + tuple(
            (a.astype(f32), b.astype(f32))
            for a, b in (AC._grazing(lt), AC._horizon(lt)))
        pk = float(LI.area_inp(lt, P, N).max())
        for Ps, Ns in sets:
            new = LI.area_inp(lt, Ps, Ns, want_back=True)
            with _c_arithmetic():
                old = LI.area_inp(lt, Ps, Ns, want_back=True)
            for a, b in zip(new, old):
                n += a.size
                moved += int((a != b).sum())
                d = float(np.abs(a.astype(np.float64)
                                 - b.astype(np.float64)).max()) / pk
                if d > worst:
                    worst, where = d, name
    check('nine ordinary lamps (side / distance 1/20 and nearer; lit, '
          'grazing, horizon; both sides): no energy moves by more than one '
          'float32 step of the peak', worst <= 1.2e-7,
          f'worst {worst:.1e} of the peak ({where})')
    check('...and fewer than one value in a thousand moves at all',
          moved * 1000 < n, f'{moved} of {n}')

    # whole frames: the rig, and the demo scene under traced soft shadows
    def demo(shape):
        st = base_settings(96, 72)
        st.transparency = 'NONE'
        st.shadows = True
        st.shadow_default = 'RAY'
        st.ray_shadows = True
        st.shadow_samples = 4
        sc = demo_scene(st, with_texture=False)
        sc.lights = [Light(type='AREA', name='Panel',
                           position=(1.5, 2.5, 4.0),
                           direction=(-0.3, -0.5, -0.8), energy=60.0,
                           area_size=(2.0, 1.0), area_x=(1, 0, 0),
                           area_y=(0, 1, 0), decay_end=10.0,
                           area_shape=shape, shadow='RAY')]
        return sc, st

    def pair(make):
        new = make()
        with _c_arithmetic():
            old = make()
        return new, old

    frames = [(name, lambda s=shape, a=sx, b=sy, d=dist, g=gamma: _frame(
        [AC._lamp(s, a, b, d, gamma=g)]))
        for name, shape, sx, sy, dist, gamma in ORDINARY[:4] + ORDINARY[6:7]]
    for shape in ('RECTANGLE', 'ELLIPSE'):
        def make(shape=shape):
            sc, st = demo(shape)
            return _frame(None, st, sc)
        frames.append((f'the demo scene under a {shape} 2 x 1 panel, traced '
                       'soft shadows', make))
    n = moved = worst = 0
    for name, make in frames:
        new, old = pair(make)
        n += new.size
        moved += int((new != old).sum())
        worst = max(worst, int(_steps(new, old).max()))
    check(f'{len(frames)} whole CPU frames of ordinary lamps: no channel '
          'of any pixel is more than one float32 step from the C\'s '
          'arithmetic', worst <= 1 and n > 100000, f'{worst} step(s)')
    check('...and fewer than one value in a thousand moves at all',
          moved * 1000 < n, f'{moved} of {n}')

    # small and distant: the frame moves by what the C's arithmetic lost
    def codes(a, b, top):
        return 255.0 * 0.8 * float(np.abs(
            a.astype(np.float64) - b.astype(np.float64)).max()) / top
    new, old = pair(lambda: _frame([AC._lamp('DISK', 0.0, None, 40.0)]))
    top = float(new[..., :3].max())
    check('a Size 0 disc at 40 units: the frame moves by under a hundredth '
          'of a code (at a frame top of 0.8)', codes(new, old, top) < 0.01,
          f'{codes(new, old, top):.4f} codes')
    # the far field does not depend on the size: a 1-unit disc 600 units
    # away is good in either arithmetic (a ratio of 600), and the Size 0
    # disc beside it must draw the same frame
    ref = _frame([AC._lamp('DISK', 1.0, None, 600.0)])
    new, old = pair(lambda: _frame([AC._lamp('DISK', 0.0, None, 600.0)]))
    top = float(ref[..., :3].max())
    check('a Size 0 disc 600 units away draws the 1-unit disc\'s frame '
          '(the far field does not depend on the size): under 0.01 codes '
          'apart', codes(new, ref, top) < 0.01,
          f'{codes(new, ref, top):.4f} codes')
    check('...where the C\'s arithmetic drew it more than 5 codes off',
          codes(old, ref, top) > 5.0, f'{codes(old, ref, top):.1f} codes')


# ------------------------------------------------- E. the twin, far away


def test_e_the_twin_past_the_old_horizon():
    """The GLSL contour against this one where the CPU used to be the
    less exact road. R254's twin kept its own float32 law (about 2e-7 x
    distance / shortest side) all the way out; R258's sums pairs of
    float32 and is this contour's float32 to a step of the peak at every
    ratio, under the exact asin / acos and a driver's (it calls
    neither)."""
    P, N = AC._lit()
    rows = (('SQUARE', 0.0, 0.0, 300.0), ('DISK', 0.0, 0.0, 300.0),
            ('SQUARE', 0.0, 0.0, 600.0), ('DISK', 0.0, 0.0, 600.0),
            ('SQUARE', 0.0, 0.0, 1000.0), ('DISK', 0.0, 0.0, 1000.0),
            ('RECTANGLE', 4.0, 0.0, 2000.0), ('ELLIPSE', 4.0, 0.0, 2000.0),
            ('SQUARE', 1.0, 1.0, 30000.0), ('DISK', 1.0, 1.0, 30000.0))
    for label, trig in AC.PRECISIONS:
        law, where, finite, far = 0.0, '', True, 0.0
        with trig():
            for shape, sx, sy, dist in rows:
                lt = AC._lamp(shape, sx, sy, dist)
                e, _pk, ok = AC._err(lt, P, N)
                ratio = dist / _short(lt)
                finite = finite and ok
                far = max(far, e)
                if e / ratio > law:
                    law = e / ratio
                    where = f'{shape} at a ratio of {ratio:.0f}'
        # R258: the bar was 4e-7 of the peak per unit of distance /
        # shortest side (the float32 walk's law; 2.3e-7 measured, 2.2%
        # of the peak at the far end). The pairs leave a float32 step
        check(f'the twin against the CPU from a ratio of 15 000 to 100 000 '
              f'under {label}: finite, and within a float32 step of the '
              'peak at every ratio (R254\'s float32 twin: up to 2.2%)',
              finite and far < 2.0 ** -23,
              f'largest {far:.1e} of the peak; per unit of ratio '
              f'{law:.1e} ({where})')
    # the same comparison against the C's arithmetic: the two roads were
    # apart by the CPU's error
    lt = AC._lamp('DISK', 0.0, 0.0, 600.0)
    e_new, _pk, _ok = AC._err(lt, P, N)
    with _c_arithmetic():
        e_old, _pk, _ok = AC._err(lt, P, N)
    # R258: the first bar was 1.2% of the peak, the float32 twin's own
    # rounding at this ratio (0.63% measured)
    check('a Size 0 disc 600 units away: the two roads are within a '
          'float32 step of the peak, where the C\'s arithmetic held them '
          'over 5% apart', e_new < 2.0 ** -23 and e_old > 5e-2,
          f'{e_new:.1e} against {100 * e_old:.1f}%')
    # ...and nearer than that nothing was to be gained: the grid's far
    # column is where it was
    worst = 0.0
    for shape, aspect in AC.GRID_SHAPES:
        for size in (0.0, 0.1, 1.0):
            lt = AC._lamp(shape, size, size * aspect, 40.0)
            e_new, _pk, _ok = AC._err(lt, P, N)
            with _c_arithmetic():
                e_old, _pk, _ok = AC._err(lt, P, N)
            worst = max(worst, abs(e_new - e_old))
    # (R258: the twin is this contour's float32 now, so what the figure
    # holds is the C's own error at 40 units; the bar stands)
    check('at 40 units (the area-contour grid\'s far column) the twin\'s '
          'figures move by under 0.006% of the peak', worst < 6e-5,
          f'{100 * worst:.4f}%')


# ------------------------------------------- F. degenerate receivers


def test_f_degenerate_receivers():
    """A receiver on a corner, on an edge, at the face's centre, in the
    lamp's plane or behind it: finite, the exact zeros stay exact, and
    the value is the C's wherever the C's is defined."""
    for shape in ('SQUARE', 'DISK'):
        lt = AC._lamp(shape, 1.0, None, 6.0)
        c = LI.area_corners(lt)
        pos = np.asarray(lt.position, np.float64)
        fwd = np.asarray(lt.direction, np.float64)
        ax = np.asarray(lt.area_x, np.float64)
        mid = 0.5 * (c[0] + c[1])
        pts = [c[0], c[1], mid, pos, pos + ax * 3.0,
               pos - fwd * 2.0, pos + fwd * 1e-4, pos + fwd * 1e4,
               c[0] + (c[1] - c[0]) * 3.0,
               mid + (pos - mid) * 0.02 + fwd * 1e-3]
        names = ('a corner', 'the next corner', 'the middle of an edge',
                 'the centre of the face', 'in the plane beside the face',
                 'behind the lamp', 'a hair in front of the face',
                 'ten thousand units away', 'on an edge\'s line past it',
                 'just inside an edge (it spans most of a half turn)')
        rng = np.random.default_rng(3)
        Ns = rng.normal(size=(6, 3))
        Ns /= np.linalg.norm(Ns, axis=1)[:, None]
        # float64 receivers: a float32 point would not sit ON the corner
        Pd = np.repeat(np.asarray(pts), Ns.shape[0], axis=0)
        Nd = np.tile(Ns, (len(pts), 1))
        fac = LI.area_stokes(lt, Pd, Nd)
        f, b = LI.area_inp(lt, Pd, Nd, want_back=True)
        check(f'{shape}: every degenerate receiver is finite',
              bool(np.isfinite(fac).all() and np.isfinite(f).all()
                   and np.isfinite(b).all()))
        i = names.index('behind the lamp') * 6
        check(f'{shape}: behind the lamp the energy is exactly 0 on both '
              'sides', float(np.abs(f[i:i + 6]).max()) == 0.0
              and float(np.abs(b[i:i + 6]).max()) == 0.0)
        old = _c_stokes(lt, Pd, Nd)
        ex = np.array([float(t) for t in _exact(lt, Pd, Nd)])
        for nm in ('a corner', 'the next corner'):
            i = names.index(nm) * 6
            check(f'{shape}, on {nm}: the two edges that meet there drop '
                  'out, as they did when the C normalised a zero vector '
                  '(the sum is the C\'s and the decimal one to 1e-13)',
                  float(np.abs(fac[i:i + 6] - old[i:i + 6]).max()) < 1e-13
                  and float(np.abs(fac[i:i + 6] - ex[i:i + 6]).max()) < 1e-13,
                  f'{float(np.abs(fac[i:i + 6] - old[i:i + 6]).max()):.1e}, '
                  f'{float(np.abs(fac[i:i + 6] - ex[i:i + 6]).max()):.1e}')
        for nm in ('a hair in front of the face', 'the centre of the face',
                   'in the plane beside the face',
                   'on an edge\'s line past it',
                   'just inside an edge (it spans most of a half turn)'):
            i = names.index(nm) * 6
            d = float(np.abs(fac[i:i + 6] - ex[i:i + 6]).max())
            check(f'{shape}, {nm}: the sum is the decimal one to 1e-12',
                  d < 1e-12, f'{d:.1e}')
        i = names.index('ten thousand units away') * 6
        d = float(np.abs(fac[i:i + 6] / ex[i:i + 6] - 1.0).max())
        check(f'{shape}, ten thousand units away: the sum is the decimal '
              'one to 1e-10 of itself', d < 1e-10, f'{d:.1e}')
        # the face's own normal, from its corners (the lamp's `direction`
        # is a float32 matrix column: a unit vector to 1e-7 only)
        nrm = np.cross(c[1] - c[0], c[2] - c[1])
        nrm /= np.linalg.norm(nrm)
        i = names.index('the centre of the face') * 6
        want = 2.0 * np.pi * np.abs(Nd[i:i + 6] @ nrm)
        d = float(np.abs(np.abs(fac[i:i + 6]) - want).max())
        check(f'{shape}: at the centre of the face every edge plane is the '
              'face\'s own and the arcs close the circle: |sum| = 2 pi '
              '|N . the face\'s normal|', d < 1e-12, f'{d:.1e}')
        i = names.index('in the plane beside the face') * 6
        check(f'{shape}: in the lamp\'s plane beside the face the arcs '
              'cancel', float(np.abs(fac[i:i + 6]).max()) < 1e-12,
              f'{float(np.abs(fac[i:i + 6]).max()):.1e}')
    # the pin tests/test_render.py holds: an axis-aligned panel seen
    # exactly edge-on lights nothing, bitwise
    edge = Light(type='AREA', position=(0, 0, 4), direction=(1, 0, 0),
                 area_size=(1, 1), area_x=(0, 1, 0), area_y=(0, 0, 1),
                 decay_end=25.0)
    P0 = np.array([[0, 0, 0]], f32)
    N0 = np.array([[0, 0, 1]], f32)
    check('an edge-on panel lights nothing, exactly (every cross product '
          'has a zero where the normal has its one)',
          float(LI.area_stokes(edge, P0, N0)[0]) == 0.0
          and float(LI.area_inp(edge, P0, N0)[0]) == 0.0)


# ------------------------------------------------ G. what did not move


def test_g_what_did_not_move():
    """Everything after the contour is the text it was: dist^2 / A, the
    front test, both sides from one sum, Gamma. The compiled C still
    pins the value."""
    def mk(sz, dist=25.0, k=1.0, pos=(0, 0, 4), shape='SQUARE'):
        return Light(type='AREA', position=pos, direction=(0, 0, -1),
                     area_size=(sz, sz), area_x=(1, 0, 0), area_y=(0, 1, 0),
                     decay_end=dist, area_gamma=k, area_shape=shape)
    P0 = np.array([[0, 0, 0]], f32)
    N0 = np.array([[0, 0, 1]], f32)
    fac = float(LI.area_stokes(mk(1.0), P0, N0)[0])
    # area_lamp_energy compiled verbatim at this geometry returns
    # 0.122452 (tests/test_render.test_area_form_factor's pin, x 625)
    check('the compiled C at its pinned geometry: 0.122452',
          abs(fac - 0.122452) < 5e-7, f'{fac:.9f}')
    check('...and this contour is the C\'s arithmetic there to 1e-15',
          abs(fac - float(_c_stokes(mk(1.0), P0, N0)[0])) < 1e-15,
          f'{abs(fac - float(_c_stokes(mk(1.0), P0, N0)[0])):.1e}')
    inp = float(LI.area_inp(mk(1.0), P0, N0)[0])
    with _c_arithmetic():
        was = float(LI.area_inp(mk(1.0), P0, N0)[0])
    check('area_inp there is the float32 it was (76.5322, the test_render '
          'pin 76.5325 within 1e-2)', inp == was
          and abs(inp - 76.5325) < 1e-2, f'{inp:.4f}')

    P, N = _patch()
    for name, lt in (('SQUARE 1 at 6 units', AC._lamp('SQUARE', 1.0, None,
                                                       6.0)),
                     ('DISK Size 0 at 100 units, Gamma 2',
                      AC._lamp('DISK', 0.0, None, 100.0, gamma=2.0)),
                     ('ELLIPSE 2 x 0.7 at 5 units, Gamma 0.5',
                      AC._lamp('ELLIPSE', 2.0, 0.7, 5.0, gamma=0.5))):
        Ph, Nh = (a.astype(f32) for a in AC._horizon(lt))
        Pa, Na = np.concatenate((P, Ph)), np.concatenate((N, Nh))
        fac = LI.area_stokes(lt, Pa, Na)
        f, b = LI.area_inp(lt, Pa, Na, want_back=True)
        dist = float(lt.decay_end)
        asz = dist * dist / LI.area_emit_area(lt)
        k = float(lt.area_gamma)
        front = ((Pa.astype(np.float64)
                  - np.asarray(lt.position, np.float64)[None, :])
                 @ np.asarray(lt.direction, np.float64)) >= 0.0
        check(f'{name}: area_inp is pow(max(+-sum, 0) x dist^2 / A, Gamma) '
              'of area_stokes, bitwise, front and back',
              bool(np.array_equal(f, np.where(front, np.power(
                  np.maximum(fac, 0.0) * asz, k), 0.0).astype(f32)))
              and bool(np.array_equal(b, np.where(front, np.power(
                  np.maximum(-fac, 0.0) * asz, k), 0.0).astype(f32)))
              and bool(front.all()))
        check(f'{name}: the back energy is the front one through the '
              'flipped normal, bitwise (the sum is linear in the normal)',
              bool(np.array_equal(b, LI.area_inp(lt, Pa, -Na)))
              and bool(np.array_equal(LI.area_stokes(lt, Pa, -Na), -fac)))
        check(f'{name}: one of the two sides is zero at every receiver',
              float(np.minimum(f, b).max()) == 0.0)
    lt = AC._lamp('SQUARE', 1.0, None, 6.0)
    behind = (np.asarray(lt.position)[None, :]
              - np.asarray(lt.direction)[None, :] * 2.0
              + np.zeros((4, 3))).astype(f32)
    check('behind the lamp\'s plane nothing arrives (the front test)',
          float(np.abs(LI.area_inp(lt, behind, np.tile(
              np.asarray(lt.direction, f32), (4, 1)))).max()) == 0.0)
    check('the polygon is lights.area_corners\' and the clamp is 0.02',
          LI.AREA_MIN_SIDE == 0.02 and LI.AREA_DISC_SIDES == 16
          and LI.area_corners(lt).shape == (4, 3)
          and LI.area_corners(AC._lamp('DISK', 1.0, None, 6.0)).shape
          == (16, 3))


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
    print('all R254 area-cpu checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
