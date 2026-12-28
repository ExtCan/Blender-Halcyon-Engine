"""R258: an Area lamp's form factor on the GPU road, in the CPU's arithmetic.

    (A) the cause, held: the float32 twin of R254 is not the CPU's float32,
        its statements are, and no one of them carries the difference
    (B) the kit: double-float32 sums, products, quotients, roots and the
        arctangent, through the GLSL front end, against exact arithmetic
    (C) the contour against core/lights.area_inp, float32 step by step:
        the brief's lamp, the acceptance grid, out to 100 000 shortest sides
    (D) the frames of the brief: an Area lamp's frame is the CPU's frame
    (E) the texels: what rides hal_lights, and what an edit costs
    (F) the text: one kit a pass, no function of the driver's but sqrt,
        nothing at all in a frame without an Area lamp
    (G) degenerate receivers
    (H) what a driver that drops the low words draws; the self test's line
    (I) found on the way: the Translucent light model under an Area lamp

The GPU device drew an Area lamp 1.2e-3 to 5.4e-3 from the CPU device's
frame in the suite's rig, and the suite let it: every other lamp kind is
held to 1e-4. The position and the normal the two roads hand the lamp are
the same bits (R257), so the gap is the lamp's own term, and this module
holds what it is: core/lights.area_stokes sums the contour in float64,
the twin walked the same statements in float32, and a float32 walk is a
few float32 steps off on terms the size of the arc -- which the lamp's
Distance^2 / A and Power then multiply by thousands. No statement is at
fault alone, so no reordering closes it. gpu/material now carries every
number of the contour as two float32 (48 bits) and the float32 it hands
the shaders is the one the CPU casts to.

    python -m halcyon.tests.test_r258_area_double
"""
import re
import sys
import traceback
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np

from . import utf8_console
from . import fakedevice
from . import test_r254_area_contour as AC
from . import test_r254_area_cpu as ACPU
from . import test_r254_map_soft as MS
from .scenebuild import demo_scene
from .test_r251_lighting_lamps import _run_glsl
from .test_render import base_settings
from ..core.bvh import BVH
from ..core import lights as LI
from ..core import raster as CRg
from ..core import render as R
from ..core.scene import Light
from ..gpu import device as DEV
from ..gpu import material as GM
from ..gpu import shade as GSH
from ..shaders.compiler import try_compile

FAILS = []
f32 = np.float32
f64 = np.float64
LIT = {'light_texels': False}

#: the bar every other lamp kind's frame is held to
BAR = 1e-4


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# --------------------------------------------------------------------- rig


def _brief_lamp(**kw):
    """The lamp of the brief: a 2 x 1 rectangle over the demo scene."""
    base = dict(type='AREA', position=(1.5, 2.5, 4.0),
                direction=(-0.3, -0.5, -0.8), energy=900.0,
                area_size=(2.0, 1.0), area_x=(1, 0, 0), area_y=(0, 1, 0),
                shadow='RAY')
    base.update(kw)
    return Light(**base)


def _receivers():
    """The lit patch of the area-contour module (a floor and a wall) and
    the same floor under normals turned every way: 3360 receivers."""
    P, N = AC._lit()
    rng = np.random.default_rng(258)
    v = rng.normal(size=N.shape)
    v /= np.linalg.norm(v, axis=1)[:, None]
    return (np.concatenate((P, P)).astype(f32),
            np.concatenate((N, v)).astype(f32))


def _new_text(light, consts=LIT):
    """The emitter's whole text for one lamp: the kit, then its function."""
    return GM.area_kit(consts) + GM._area_function(0, light, consts)


def _values(text, P, N):
    """(front, back) float32 of `hal_area_inp0` in `text` at the receivers,
    through the repository's GLSL front end."""
    src = ('uniform vec3 uP;\nuniform vec3 uN;\nout vec4 Color;\n' + text
           + 'void main() { vec2 r = hal_area_inp0(uP, uN); '
           'Color = vec4(r.x, r.y, 0.0, 1.0); }\n')
    out, err = _run_glsl(src, P.shape[0], uP=P.astype(f32), uN=N.astype(f32))
    if out is None:
        raise RuntimeError(err)
    return out[:, 0].copy(), out[:, 1].copy()


def _cpu(light, P, N):
    return LI.area_inp(light, P.astype(f32), N.astype(f32), want_back=True)


def _steps(a, b):
    """float32 steps between two float32 arrays (0: the same bits)."""
    ia = np.ascontiguousarray(a, f32).view(np.int32).astype(np.int64)
    ib = np.ascontiguousarray(b, f32).view(np.int32).astype(np.int64)
    return np.abs(ia - ib)


def _lit_steps(gf, gb, cf, cb):
    """float32 steps of the values that are not zero on BOTH roads. Every
    receiver has a dark side (the sum's sign picks one), and a zero that
    is a zero on both roads says nothing about the arithmetic: it is left
    out of the counts, and a zero on one road alone stays in."""
    g = np.concatenate((gf, gb)).astype(f32)
    c = np.concatenate((cf, cb)).astype(f32)
    return _steps(g, c)[(g != 0) | (c != 0)]


def _count(light, P, N, text=None):
    """(lit values, the same bits, one step, further, worst |d| / the
    CPU's peak at these receivers) of the emitted contour against
    area_inp."""
    cf, cb = _cpu(light, P, N)
    gf, gb = _values(_new_text(light) if text is None else text, P, N)
    u = _lit_steps(gf, gb, cf, cb)
    pk = max(float(cf.max()), float(cb.max()), 1e-30)
    e = max(float(np.abs(gf.astype(f64) - cf).max()),
            float(np.abs(gb.astype(f64) - cb).max())) / pk
    return u.size, int((u == 0).sum()), int((u == 1).sum()), \
        int((u > 1).sum()), e


# ------------------------------------ the twin of R254, as what it was


#: gpu/material.AREA_ARC_SERIES and AREA_ARC_POLY of R254
_R254_SERIES = 0.4
_R254_POLY = ('(1.0 + as2 * (0.16666667 + as2 * (0.075 + as2 * '
              '(0.044642857 + as2 * (0.030381944 + as2 * '
              '(0.022372159 + as2 * 0.017352764))))))')


def _r254_twin(i, light):
    """gpu/material._area_function as R254 shipped it, the literal road,
    kept verbatim: the SAME edge form in float32, a series for the arc
    under a sine of 0.4 and acos past it. It is what "the float32 twin"
    means here, and what the checks of (A) measure."""
    _f, _v3 = GM._f, GM._v3
    ax = np.asarray(light.area_x, f64)
    ay = np.asarray(light.area_y, f64)
    sx, sy = LI.area_lit_sides(light)
    hx = (ax * (sx * 0.5)).astype(f32)
    hy = (ay * (sy * 0.5)).astype(f32)
    d = np.asarray(light.direction, f32)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    dist = max(float(getattr(light, 'decay_end', 25.0)), 1e-6)
    asize = _f(dist * dist / LI.area_emit_area(light))
    k = float(getattr(light, 'area_gamma', 1.0) or 1.0)
    L = [f'vec2 hal_area_inp{i}(vec3 P, vec3 N)',
         '{',
         f'    vec3 hp = {_v3(light.position)};']
    if not LI.area_is_disc(light):
        L += [f'    vec3 hax = {_v3(hx)};',
              f'    vec3 hay = {_v3(hy)};',
              '    vec3 ao0 = -hax - hay;',
              '    vec3 ao1 = hay - hax;',
              '    vec3 ao2 = hax + hay;',
              '    vec3 ao3 = hax - hay;']
        nc = 4
    else:
        pos64 = np.asarray(light.position, f64)
        offs = (LI.area_corners(light) - pos64[None, :]).astype(f32)
        nc = offs.shape[0]
        for c in range(nc):
            L.append(f'    vec3 ao{c} = {_v3(offs[c])};')
    L += ['    vec3 avn = -N;',
          '    float fac = 0.0;',
          '    vec3 aq = P - hp;',
          '    vec3 ae; vec3 acr; float acl; float aw; float asn; float acs;',
          '    float as2; float aang;']
    for c in range(nc):
        L += [f'    vec3 au{c} = aq - ao{c};',
              f'    float al{c} = length(au{c});']
    for a in range(nc):
        b = (a + 1) % nc
        L += [f'    ae = ao{b} - ao{a};',
              f'    acr = cross(ae, au{a});',
              '    acl = max(length(acr), 1e-30);',
              f'    aw = max(al{a} * al{b}, 1e-30);',
              '    asn = acl / aw;',
              f'    acs = dot(au{a}, au{b}) / aw;',
              '    as2 = asn * asn;',
              f'    aang = (acs > 0.0 && asn < {_f(_R254_SERIES)}) '
              f'? asn * {_R254_POLY} : acos(clamp(acs, -1.0, 1.0));',
              '    fac += aang * (dot(avn, acr) / acl);']
    L += [f'    float afront = (dot(P - hp, {_v3(d)}) >= 0.0) ? 1.0 : 0.0;',
          f'    float aas = {asize};',
          '    float af = max(fac, 0.0) * aas;',
          '    float ab = max(-fac, 0.0) * aas;']
    if abs(k - 1.0) > 1e-9:
        L += [f'    af = (af > 0.0) ? pow(af, {_f(k)}) : 0.0;',
              f'    ab = (ab > 0.0) ? pow(ab, {_f(k)}) : 0.0;']
    L += ['    return vec2(af, ab) * afront;',
          '}']
    return '\n'.join(L) + '\n'


#: the statements of the R254 rectangle's contour, in the order it ran
_STATEMENTS = ('aq = P - hp', 'au = aq - ao', 'dot(au, au)', 'al = sqrt',
               'acr = cross(ae, au)', 'acl = length(acr)', 'aw = al * al',
               'asn = acl / aw', 'dot(au_a, au_b)', 'acs = dot / aw',
               'aang (series or acos)', 'dot(avn, acr)', 'dot / acl',
               'aang * (dot / acl)', 'fac +=')


def _walk_r254(light, P, N, T, rnd=()):
    """The R254 rectangle's contour sum `fac`, statement for statement, in
    dtype T. With T float32 this is what a float32 machine computes of
    the text (NumPy's float32 is IEEE single, one rounding an operation).
    With T float64, `rnd` names statements whose result is rounded to
    float32 on the way: the same sum with ONE statement at float32."""
    def r(name, v):
        return v.astype(f32).astype(T) if name in rnd else v
    sx, sy = LI.area_lit_sides(light)
    hax = (np.asarray(light.area_x, f64) * (sx * 0.5)).astype(f32).astype(T)
    hay = (np.asarray(light.area_y, f64) * (sy * 0.5)).astype(f32).astype(T)
    hp = np.asarray(light.position, f32).astype(T)
    ao = [-hax - hay, hay - hax, hax + hay, hax - hay]
    Pt, avn = P.astype(T), -N.astype(T)
    aq = r('aq = P - hp', Pt - hp[None, :])
    au = [r('au = aq - ao', aq - o[None, :]) for o in ao]
    al = [r('al = sqrt', np.sqrt(r('dot(au, au)',
                                   (u * u).sum(axis=1, dtype=T))))
          for u in au]
    coef = [T(f32(c)) for c in (0.16666667, 0.075, 0.044642857, 0.030381944,
                                0.022372159, 0.017352764)]
    fac = np.zeros(P.shape[0], T)
    for a in range(4):
        b = (a + 1) % 4
        ae = ao[b] - ao[a]
        acr = r('acr = cross(ae, au)', np.cross(ae[None, :], au[a]).astype(T))
        acl = r('acl = length(acr)', np.maximum(np.sqrt(
            (acr * acr).sum(axis=1, dtype=T)), T(1e-30)))
        aw = r('aw = al * al', np.maximum(al[a] * al[b], T(1e-30)))
        asn = r('asn = acl / aw', acl / aw)
        acs = r('acs = dot / aw', r('dot(au_a, au_b)', (au[a] * au[b]).sum(
            axis=1, dtype=T)) / aw)
        as2 = asn * asn
        if T is f32:
            poly = coef[5]
            for c in coef[4::-1]:
                poly = c + as2 * poly
            ser = asn * (T(1.0) + as2 * poly)
            aco = np.arccos(np.clip(acs, -1, 1))
        else:
            # the series is asin of the sine to float32 rounding
            ser = np.arcsin(np.clip(asn, 0, 1))
            aco = np.arccos(np.clip(acs, -1, 1))
        aang = r('aang (series or acos)', np.where(
            (acs > 0) & (asn < T(f32(_R254_SERIES))), ser, aco).astype(T))
        q = r('dot / acl', r('dot(avn, acr)', (avn * acr).sum(
            axis=1, dtype=T)) / acl)
        fac = r('fac +=', fac + r('aang * (dot / acl)', aang * q))
    return fac


# --------------------------------------------------------- A. the cause


def test_a_the_cause():
    """The twin of R254 and the CPU part in the lamp's own term, at once
    and nowhere in particular: every statement of the contour rounds in
    float32, the rounding is a few float32 steps of terms the size of
    the arc, and the frame multiplies it."""
    P, N = _receivers()
    lt = _brief_lamp()
    cf, cb = _cpu(lt, P, N)
    pk = float(max(cf.max(), cb.max()))
    of, ob = _values(_r254_twin(0, lt), P, N)
    u = _lit_steps(of, ob, cf, cb)
    e_old = max(float(np.abs(of - cf).max()), float(np.abs(ob - cb).max()))
    check("R254's float32 twin is the CPU's float32 on under a quarter of "
          'the lit values, and a hundred steps and more off at some',
          (u == 0).mean() < 0.25 and int(u.max()) > 100,
          f'{int((u == 0).sum())} of {u.size} the same bits, worst '
          f'{int(u.max())} steps, {e_old / pk:.2e} of the peak')

    # (1) not the simulator: a NumPy float32 walk of the text is the
    # simulator's value, bit for bit
    dist = max(float(getattr(lt, 'decay_end', 25.0)), 1e-6)
    aas = dist * dist / LI.area_emit_area(lt)
    w32 = _walk_r254(lt, P, N, f32)
    front = np.where(((P.astype(f32) - np.asarray(lt.position, f32)[None, :])
                      * (np.asarray(lt.direction, f32)
                         / f32(np.linalg.norm(np.asarray(lt.direction, f32)))
                         )[None, :]).sum(axis=1, dtype=f32) >= 0, 1.0, 0.0)
    wf = (np.maximum(w32, f32(0)) * f32(aas) * front).astype(f32)
    wb = (np.maximum(-w32, f32(0)) * f32(aas) * front).astype(f32)
    check('a float32 walk of its statements in NumPy is the simulator\'s '
          'value, bit for bit (the front end adds nothing)',
          bool(np.array_equal(wf, of)) and bool(np.array_equal(wb, ob)),
          f'{int((wf != of).sum() + (wb != ob).sum())} differ')

    # (2) not the form: the same statements in float64 are area_stokes
    s64 = LI.area_stokes(lt, P, N)
    w64 = _walk_r254(lt, P, N, f64)
    check('the same statements in float64 are lights.area_stokes to 1e-14 '
          '(the two roads compute ONE formula)',
          float(np.abs(w64 - s64).max()) < 1e-14,
          f'max {float(np.abs(w64 - s64).max()):.1e}')

    # (3) not one statement: round ONE to float32, the rest in float64
    gap = float(np.abs(w32.astype(f64) - s64).max())
    alone = {}
    for nm in _STATEMENTS:
        alone[nm] = float(np.abs(_walk_r254(lt, P, N, f64, (nm,))
                                 - w64).max())
    top = max(alone, key=alone.get)
    big = [nm for nm in _STATEMENTS if alone[nm] > 0.05 * gap]
    check('no statement carries the gap: the largest one alone is under '
          '70% of it, and ten or more each carry over 5%',
          alone[top] < 0.7 * gap and len(big) >= 10,
          f'the walk is {gap:.2e} from the float64 sum; alone: '
          + ', '.join(f'{nm} {alone[nm]:.1e}' for nm in sorted(
              alone, key=alone.get, reverse=True)[:5]))
    every = float(np.abs(_walk_r254(lt, P, N, f64, _STATEMENTS)
                         - w64).max())
    check('...and all of them rounded together are the gap (within a '
          'factor of two)', 0.5 * gap < every < 2.0 * gap,
          f'{every:.2e} against {gap:.2e}')

    # (4) the size: a few float32 steps of terms of the order of the arc
    arcs = []
    c = LI.area_corners(lt)
    for a in range(4):
        ua = P.astype(f64) - c[a][None, :]
        ub = P.astype(f64) - c[(a + 1) % 4][None, :]
        arcs.append(np.arctan2(np.linalg.norm(np.cross(ua, ub), axis=1),
                               (ua * ub).sum(axis=1)))
    arc = float(np.max(arcs))
    check('the gap is float32 rounding of the terms: under twelve float32 '
          'steps of the largest arc', gap < 12 * arc * 2.0 ** -23,
          f'{gap / (arc * 2.0 ** -23):.1f} steps of an arc of {arc:.2f}')
    # ...which the lamp's own scale carries into the frame
    scale = aas * float(lt.energy) / (4.0 * np.pi) * 0.85 / np.pi
    note(f'the suite\'s rig multiplies the sum by Distance^2 / A = {aas:g} '
         f'and then by Power / 4 pi x albedo / pi: {scale:.0f} in all, so '
         f'{gap:.1e} of the sum is {gap * scale:.1e} of a frame value')

    # (5) the contour of this round: the CPU's float32, every value
    n, same, one, more, e_new = _count(lt, P, N)
    check('the double-float32 contour is the CPU\'s float32 at every one '
          'of these receivers, both sides', same == n,
          f'{same} of {n}, {one} one step off, {more} further')


# ------------------------------------------------------------ B. the kit


def _kit_run(expr, n, **uni):
    """One kit expression over lanes: (hi, lo) float32 arrays."""
    decl = ''.join(f'uniform float {k};\n' for k in uni)
    src = (decl + 'out vec4 Color;\n' + GM.area_kit(LIT)
           + 'void main() { vec2 A = vec2(ah, al); vec2 B = vec2(bh, bl); '
           'vec2 r = ' + expr + '; Color = vec4(r.x, r.y, 0.0, 1.0); }\n')
    out, err = _run_glsl(src, n, **uni)
    if out is None:
        raise RuntimeError(err)
    return out[:, 0].copy(), out[:, 1].copy()


def _frac(hi, lo=None):
    """Exact rationals of float32 words (hi + lo)."""
    if lo is None:
        return [Fraction(float(h)) for h in hi]
    return [Fraction(float(h)) + Fraction(float(l)) for h, l in zip(hi, lo)]


def _pairs(n, seed, lo=-3, hi=3):
    """n random double-float32 values over six decades, both signs."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(-1, 1, n) * 10.0 ** rng.uniform(lo, hi, n)
    h = v.astype(f32)
    return h, (v - h.astype(f64)).astype(f32)


def _datan2(y, x, tiny):
    """atan2 of two Decimals with y >= 0, in the current context."""
    if y == 0 and x == 0:
        return Decimal(0)
    pi = ACPU._dpi(tiny)
    if x > 0:
        return ACPU._datan(y / x, tiny)
    if x < 0:
        return pi - ACPU._datan(y / -x, tiny)
    return pi / 2


def test_b_the_kit():
    """The kit's arithmetic, through the front end. A sum and a product
    of two float32 come back EXACT as a pair; pairs add, multiply, divide
    and take roots to 2^-44 of the result; the arctangent is the angle to
    1e-13 at every angle and to 2^-44 of a small one."""
    n = 1500
    ah, al = _pairs(n, 1)
    bh, bl = _pairs(n, 2)
    U = dict(ah=ah, al=al, bh=bh, bl=bl)
    A, B = _frac(ah, al), _frac(bh, bl)

    hi, lo = _kit_run('hal_dd_two(ah, bh)', n, **U)
    check('hal_dd_two: hi + lo is the sum of two float32, exactly, and hi '
          'is the float32 sum',
          all(g == Fraction(float(a)) + Fraction(float(b))
              for g, a, b in zip(_frac(hi, lo), ah, bh))
          and bool(np.array_equal(hi, (ah + bh).astype(f32))))
    hi, lo = _kit_run('hal_dd_prod(ah, bh)', n, **U)
    check('hal_dd_prod: hi + lo is the product of two float32, exactly',
          all(g == Fraction(float(a)) * Fraction(float(b))
              for g, a, b in zip(_frac(hi, lo), ah, bh))
          and bool(np.array_equal(hi, (ah * bh).astype(f32))))
    # the same over operands thirty binary orders apart (the low word of
    # one is under the last bit of the other)
    wide = (ah * f32(2.0 ** 30)).astype(f32)
    hi, lo = _kit_run('hal_dd_two(ah, bh)', n, ah=wide, al=al, bh=bh, bl=bl)
    check('...and a sum of operands 2^30 apart',
          all(g == Fraction(float(a)) + Fraction(float(b))
              for g, a, b in zip(_frac(hi, lo), wide, bh)))

    def worst(got, want, scale=None):
        return max(float(abs(g - w) / (abs(w) if scale is None else s))
                   for g, w, s in zip(got, want,
                                      scale or [None] * len(want)))
    bar = 2.0 ** -44
    e = worst(_frac(*_kit_run('hal_dd_add(A, B)', n, **U)),
              [a + b for a, b in zip(A, B)],
              [abs(a) + abs(b) for a, b in zip(A, B)])
    check('hal_dd_add: to 2^-44 of the operands', e < bar, f'{e:.1e}')
    e = worst(_frac(*_kit_run('hal_dd_sub(A, B)', n, **U)),
              [a - b for a, b in zip(A, B)],
              [abs(a) + abs(b) for a, b in zip(A, B)])
    check('hal_dd_sub: to 2^-44 of the operands', e < bar, f'{e:.1e}')
    e = worst(_frac(*_kit_run('hal_dd_mul(A, B)', n, **U)),
              [a * b for a, b in zip(A, B)])
    check('hal_dd_mul: to 2^-44 of the product', e < bar, f'{e:.1e}')
    e = worst(_frac(*_kit_run('hal_dd_mulf(A, bh)', n, **U)),
              [a * Fraction(float(b)) for a, b in zip(A, bh)])
    check('hal_dd_mulf: to 2^-44 of the product', e < bar, f'{e:.1e}')
    e = worst(_frac(*_kit_run('hal_dd_div(A, B)', n, **U)),
              [a / b for a, b in zip(A, B)])
    check('hal_dd_div: to 2^-44 of the quotient (the driver\'s division is '
          'the first guess only)', e < bar, f'{e:.1e}')
    ph, pl = np.abs(ah), np.where(ah < 0, -al, al)
    got = _frac(*_kit_run('hal_dd_sqrt(A)', n, ah=ph, al=pl, bh=bh, bl=bl))
    with localcontext() as ctx:
        ctx.prec = 50
        want = [(Decimal(float(h)) + Decimal(float(l))).sqrt()
                for h, l in zip(ph, pl)]
        e = max(float(abs(Decimal(g.numerator) / Decimal(g.denominator) - w)
                      / w) for g, w in zip(got, want))
    check('hal_dd_sqrt: to 2^-44 of the root (the driver\'s sqrt is the '
          'first guess only)', e < bar, f'{e:.1e}')
    z = np.zeros(4, f32)
    hi, lo = _kit_run('hal_dd_sqrt(A)', 4, ah=z, al=z, bh=z, bl=z)
    check('the root of zero is zero (no 0 / 0)',
          bool((hi == 0).all() and (lo == 0).all()))

    # the arctangent: every quadrant, the table's knots, the swaps
    k = GM.AREA_DD_ATAN
    rng = np.random.default_rng(3)
    ys, xs = [], []
    m = 240
    ys.append(np.abs(rng.uniform(0, 1, m))), xs.append(rng.uniform(-1, 1, m))
    for j in range(k + 1):                      # around every knot
        t = (j + rng.uniform(-0.51, 0.51, 12)) / k
        ys.append(np.abs(t)), xs.append(np.ones(12))
        ys.append(np.ones(12)), xs.append(-np.abs(t))
    ys.append(np.abs(rng.uniform(0, 1e-4, m))), xs.append(np.ones(m))
    ys.append(np.ones(m)), xs.append(1 + rng.uniform(-1e-5, 1e-5, m))
    ys.append(np.ones(m)), xs.append(rng.uniform(-1e-5, 1e-5, m))
    ys.append(np.abs(rng.uniform(0, 1e-4, m))), xs.append(-np.ones(m))
    y64, x64 = np.concatenate(ys), np.concatenate(xs)
    yh, yl = y64.astype(f32), None
    yl = (y64 - yh.astype(f64)).astype(f32)
    xh = x64.astype(f32)
    xl = (x64 - xh.astype(f64)).astype(f32)
    hi, lo = _kit_run('hal_dd_atan2(A, B)', y64.size, ah=yh, al=yl, bh=xh,
                      bl=xl)
    worst_abs = worst_rel = 0.0
    with localcontext() as ctx:
        ctx.prec = 50
        tiny = Decimal(10) ** -52
        for i in range(y64.size):
            yv = Decimal(float(yh[i])) + Decimal(float(yl[i]))
            xv = Decimal(float(xh[i])) + Decimal(float(xl[i]))
            want = _datan2(yv, xv, tiny)
            got = Decimal(float(hi[i])) + Decimal(float(lo[i]))
            d = abs(got - want)
            worst_abs = max(worst_abs, float(d))
            if want != 0:
                worst_rel = max(worst_rel, float(d / want))
        pi = ACPU._dpi(tiny)
        tab = re.search(r'const vec2 hal_dd_at\[(\d+)\] = vec2\[\d+\]\((.*)\);',
                        GM.area_kit(LIT))
        pairs = re.findall(r'vec2\(([^,]+), ([^)]+)\)', tab.group(2))
        tab_err = max(
            float(abs(Decimal(float(f32(float(h)))) + Decimal(float(f32(
                float(l)))) - ACPU._datan(Decimal(j) / Decimal(k), tiny)))
            for j, (h, l) in enumerate(pairs))
        pi_ok = abs(Decimal(float(f32(np.pi))) + Decimal(float(
            (np.pi - float(f32(np.pi))))) - pi) < Decimal(10) ** -14
    check(f'hal_dd_atan2: the angle to 1e-13 over {y64.size} points (all '
          'four octants, every knot of the table, both swaps), and to '
          '2^-44 of itself', worst_abs < 1e-13 and worst_rel < bar,
          f'worst {worst_abs:.1e} absolute, {worst_rel:.1e} of the angle')
    check(f'its table is atan(k / {k}) for k = 0 .. {k}, each to 48 bits',
          int(tab.group(1)) == k + 1 and len(pairs) == k + 1
          and tab_err < 2e-14 and pi_ok, f'worst entry {tab_err:.1e}')
    hi, lo = _kit_run('hal_dd_atan2(A, B)', 4, ah=z, al=z, bh=z, bl=z)
    check('the angle of (0, 0) is 0, finite',
          bool((hi == 0).all() and (lo == 0).all()))


# --------------------------------------- C. the contour against the CPU


def _pair_before_the_cast(light, P, N):
    """The contour sum as the kit holds it, (hi, lo), before dist^2 / A:
    the lamp's own function with its closing step taken off."""
    fn = GM._area_function(0, light, LIT)
    cut = re.sub(r'    vec2 r = hal_area_close\(.*?\);\n',
                 '    vec2 r = fac;\n', fn, flags=re.S)
    assert cut != fn
    return _values(GM.area_kit(LIT) + cut, P, N)


def test_c_the_contour_is_the_cpus():
    """The emitted contour against lights.area_inp, in float32 steps: the
    brief's lamps on both value roads, the acceptance grid of R254, and
    lamps out to a distance of 100 000 shortest sides."""
    P, N = _receivers()
    rows = (('the brief\'s 2 x 1 rectangle', {}),
            ('a 2 x 0.1 strip', dict(area_size=(2.0, 0.1))),
            ('a square of 0.5', dict(area_size=(0.5, 0.5))),
            ('a disc of 1.5', dict(area_size=(1.5, 1.5), area_shape='DISK')),
            ('an ellipse 2 x 0.7', dict(area_size=(2.0, 0.7),
                                        area_shape='ELLIPSE')),
            ('Size 0', dict(area_size=(0.0, 0.0))),
            ('a turned 1.3 x 0.7 at a position no float32 holds',
             dict(position=(1.5123456789, 2.4987654321, 4.0333333333),
                  direction=(-0.31, -0.52, -0.79), area_x=(0.8, 0.6, 0.0),
                  area_y=(-0.6, 0.8, 0.0), area_size=(1.3, 0.7))))
    for label, kw in rows:
        lt = _brief_lamp(**kw)
        n, same, one, more, e = _count(lt, P, N)
        check(f'{label}: every value is the CPU\'s float32 (literal road)',
              same == n, f'{same} of {n}, {one} one step off, {more} '
              f'further; R254\'s twin: '
              + '{} the same'.format(_count(lt, P, N, _r254_twin(0, lt))[1]))
        # the texel road: the same words through hal_lights
        tail = GM.light_tail_layout([lt], [None])
        tex = GM.pack_light_texels([lt], None, shadows=[None])
        cons = {'light_tail': tail}
        text = ('vec4 hal_ltex(int t);\n' + GM.area_kit(cons)
                + GM._area_function(0, lt, cons)
                + 'uniform sampler2D hal_lights;\nvec4 hal_ltex(int t)\n{\n'
                '    return texelFetch(hal_lights, ivec2(t, 0), 0);\n}\n')
        src = ('uniform vec3 uP;\nuniform vec3 uN;\nout vec4 Color;\n' + text
               + 'void main() { vec2 r = hal_area_inp0(uP, uN); '
               'Color = vec4(r.x, r.y, 0.0, 1.0); }\n')
        prog, err = try_compile(src, 'GLSL')
        if not check(f'{label}: the texel road compiles', prog is not None,
                     str(err)):
            continue
        outs, _d = prog.run({'uP': P, 'uN': N,
                             'hal_lights': GSH.sim_texture(tex)}, {},
                            P.shape[0])
        got = np.asarray(outs['Color'], f32).reshape(P.shape[0], 4)
        lf, lb = _values(_new_text(lt), P, N)
        check(f'{label}: the texel road is the literal road, bitwise',
              bool(np.array_equal(got[:, 0], lf))
              and bool(np.array_equal(got[:, 1], lb)))

    # the pair before the cast, against the sum at fifty digits
    lt = _brief_lamp(position=(1.5123456789, 2.4987654321, 4.0333333333),
                     area_x=(0.8, 0.6, 0.0), area_y=(-0.6, 0.8, 0.0))
    sub = slice(None, None, 97)
    hi, lo = _pair_before_the_cast(lt, P[sub], N[sub])
    truth = ACPU._exact(lt, P[sub], N[sub])
    terms = max(float(abs(t)) for t in truth)
    with localcontext() as ctx:
        ctx.prec = ACPU.DIGITS
        e_pair = max(float(abs(Decimal(float(h)) + Decimal(float(l)) - t))
                     for h, l, t in zip(hi, lo, truth))
        e_cpu = max(float(abs(Decimal(float(v)) - t))
                    for v, t in zip(LI.area_stokes(lt, P[sub], N[sub]),
                                    truth))
    check('the pair the kit sums is the contour at fifty digits to 1e-13 '
          '(float64 holds it to 1e-15; a float32 walk to 4e-7)',
          e_pair < 1e-13 and e_cpu < 1e-15,
          f'pair {e_pair:.1e}, float64 {e_cpu:.1e}, largest sum {terms:.2f}')

    # the acceptance grid of the area-contour module: 4 shapes x 5 sizes x
    # 4 distances, lit, at grazing angles and across the horizon
    P1, N1 = AC._lit()
    tot = [0, 0, 0, 0]
    worst, where = 0.0, ''
    for shape, aspect in AC.GRID_SHAPES:
        for size in AC.GRID_SIZES:
            for dist in AC.GRID_DISTS:
                lt = AC._lamp(shape, size, size * aspect, dist)
                cf, cb = _cpu(lt, P1, N1)
                pk = max(float(cf.max()), float(cb.max()), 1e-30)
                text = _new_text(lt)
                for kind, (p, nn) in (('lit', (P1, N1)),
                                      ('grazing', AC._grazing(lt)),
                                      ('horizon', AC._horizon(lt))):
                    cf, cb = _cpu(lt, p, nn)
                    gf, gb = _values(text, p, nn)
                    e = max(float(np.abs(gf - cf).max()),
                            float(np.abs(gb - cb).max())) / pk
                    if e > worst:
                        worst = e
                        where = f'{shape} {size:g} at {dist:g}, {kind}'
                    if kind == 'lit':
                        u = _lit_steps(gf, gb, cf, cb)
                        tot[0] += u.size
                        tot[1] += int((u == 0).sum())
                        tot[2] += int((u == 1).sum())
                        tot[3] += int((u > 1).sum())
    check('the grid: no value of any row, lit, grazing or across the '
          'horizon, is a float32 step of the lit peak from the CPU\'s '
          '(R254 held it to 0.1% of the peak)', worst < 2.0 ** -23,
          f'worst {worst:.1e} of the peak ({where})')
    check('the grid, lit: 9,999 values in 10,000 are the CPU\'s bits and '
          'the rest the next float32',
          tot[3] == 0 and tot[2] * 10000 <= tot[0],
          f'{tot[1]} of {tot[0]} the same, {tot[2]} one step, {tot[3]} '
          'further')

    # far lamps: what a pair has left is 48 bits against float64's 53
    far = (('SQUARE', 0.0, 0.0, 100.0), ('DISK', 0.0, 0.0, 100.0),
           ('RECTANGLE', 4.0, 0.0, 200.0), ('ELLIPSE', 4.0, 0.0, 200.0),
           ('SQUARE', 0.0, 0.0, 600.0), ('DISK', 0.0, 0.0, 600.0),
           ('SQUARE', 0.0, 0.0, 2000.0), ('DISK', 0.0, 0.0, 2000.0),
           ('RECTANGLE', 1.0, 0.4, 40000.0), ('ELLIPSE', 1.0, 0.4, 40000.0))
    tot = [0, 0, 0, 0]
    worst, where, law = 0.0, '', 0.0
    for shape, sx, sy, dist in far:
        lt = AC._lamp(shape, sx, sy, dist)
        short = min(LI.area_lit_sides(lt))
        cf, cb = _cpu(lt, P1, N1)
        pk = max(float(cf.max()), float(cb.max()), 1e-30)
        text = _new_text(lt)
        for kind, (p, nn) in (('lit', (P1, N1)),
                              ('grazing', AC._grazing(lt)),
                              ('horizon', AC._horizon(lt))):
            cf, cb = _cpu(lt, p, nn)
            gf, gb = _values(text, p, nn)
            e = max(float(np.abs(gf - cf).max()),
                    float(np.abs(gb - cb).max())) / pk
            if e > worst:
                worst = e
                where = f'{shape} at a ratio of {dist / short:.0f}, {kind}'
            if kind == 'lit':
                u = _lit_steps(gf, gb, cf, cb)
                tot[0] += u.size
                tot[1] += int((u == 0).sum())
                tot[2] += int((u == 1).sum())
                tot[3] += int((u > 1).sum())
    check('lamps from 5,000 to 100,000 shortest sides away: still no value '
          'a float32 step of the lit peak from the CPU\'s (R254\'s float32 '
          'twin: 0.1% to 2.2% of it)', worst < 2.0 ** -23,
          f'worst {worst:.1e} of the peak ({where})')
    check('...lit: 998 values in 1,000 the CPU\'s bits, none past the next '
          'float32 (a pair holds 48 of float64\'s 53 bits)',
          tot[3] == 0 and tot[2] * 500 <= tot[0],
          f'{tot[1]} of {tot[0]} the same, {tot[2]} one step, {tot[3]} '
          'further')

    # Gamma: the one statement left to the driver is its pow
    for gamma in (0.5, 2.0):
        lt = _brief_lamp(area_gamma=gamma)
        n, same, one, more, e = _count(lt, P, N)
        text = _new_text(lt)
        check(f'Gamma {gamma}: the float32 pow of the CPU\'s float32 '
              'energy -- within three float32 steps of the float64 pow, '
              'cast', more + one + same == n and e < 3 * 2.0 ** -23
              and text.count('pow(') == 2,
              f'{same} of {n} the same, {one} one step, {more} further, '
              f'worst {e:.1e} of the peak')
    check('...and a lamp at Gamma 1 emits no pow at all',
          'pow(' not in _new_text(_brief_lamp()))


# ----------------------------------------------- D. the frames of the brief


def _frame(light, shadows=False, ray=False, w=96, h=72, twin=None,
           mats=None, patch=None, **stkw):
    """(cpu frame, simulated frame, covered, passes, why) of the demo scene
    under `light`. `twin`: an emitter to put in gpu/material's place (the
    R254 text) for the simulated frame; `mats(scene)`: an edit of its
    materials; `patch(source)`: an edit of each pass's text before it is
    simulated."""
    def build():
        s = base_settings(w, h)
        s.transparency = 'NONE'
        s.shadows = shadows
        if ray:
            s.shadow_default = 'RAY'
            s.ray_shadows = True
            s.shadow_samples = 4
        for k, v in stkw.items():
            setattr(s, k, v)
        sc = demo_scene(s, with_texture=False)
        sc.lights = light() if callable(light) else [light]
        if mats is not None:
            mats(sc)
        return s, sc
    LI.clear_shadow_cache()
    s, sc = build()
    cpu = np.asarray(R.render(sc, s))
    s, sc = build()
    view, _p, vp, eye = R.camera_matrices(sc.camera, w, h)
    g = CRg.GBuffer(w, h)
    CRg.rasterize(sc.mesh.verts, sc.mesh.tris, vp, w, h, gbuf=g)
    bvh = BVH.cached(sc.mesh.verts, sc.mesh.tris) if ray else None
    job = R.ShadeJob(sc, s, {}, bvh, view, eye, w, h)
    GSH._PLAN_CACHE.clear()
    saved = GM._area_function, GM.area_kit
    try:
        if twin is not None:
            GM._area_function = lambda i, lt, consts: twin(i, lt)
            GM.area_kit = lambda consts: ''
        passes, why, atl = GSH.plan_frame(job, g)
        if passes is None:
            return cpu, None, g.tri >= 0, None, why
        if patch is not None:
            passes = [(m, nm, patch(src), b) for m, nm, src, b in passes]
        img, hit = GSH.simulate(job, g, passes, atl)
    finally:
        GM._area_function, GM.area_kit = saved
        GSH._PLAN_CACHE.clear()
    if img is None:
        return cpu, None, g.tri >= 0, passes, hit
    return cpu, np.asarray(img), g.tri >= 0, passes, None


def _apart(cpu, img, cov):
    d = np.abs(img[cov] - cpu[cov][:, :3]).max(axis=1)
    return float(d.max()), int((d > BAR).sum()), int((d > 0).sum())


def test_d_the_frames_of_the_brief():
    """The frames the brief measured, and their family: an Area lamp's
    frame through the plan is the CPU device's frame at the bar every
    other lamp kind is held to."""
    # before: the twin of R254 under this tree's plan
    cpu, img, cov, _p, why = _frame(_brief_lamp(), twin=_r254_twin)
    if check('the brief\'s frame plans with R254\'s twin put back',
             img is not None, str(why)):
        mx, past, _n = _apart(cpu, img, cov)
        check('with R254\'s float32 twin the brief\'s frame is 1.2e-3 from '
              'the CPU\'s, some thirty pixels past 1e-4 (the measurement '
              'of the brief: 0.0012 and 35)',
              1.0e-3 < mx < 1.5e-3 and 25 <= past <= 45,
              f'max {mx:.6f}, {past} of {int(cov.sum())} pixels past 1e-4')
    rows = (('the brief: a 2 x 1 Area lamp, shadows off',
             lambda: [_brief_lamp()], {}),
            ('...with traced soft shadows',
             lambda: [_brief_lamp()], dict(shadows=True, ray=True)),
            ('a 2 x 0.1 strip', lambda: [_brief_lamp(area_size=(2.0, 0.1))],
             {}),
            ('a square of 0.5', lambda: [_brief_lamp(area_size=(0.5, 0.5))],
             {}),
            ('a disc of 1.5',
             lambda: [_brief_lamp(area_size=(1.5, 1.5), area_shape='DISK')],
             {}),
            ('an ellipse 2 x 0.7, traced',
             lambda: [_brief_lamp(area_size=(2.0, 0.7),
                                  area_shape='ELLIPSE')],
             dict(shadows=True, ray=True)),
            ('a turned lamp at a position no float32 holds',
             lambda: [_brief_lamp(
                 position=(1.5123456789, 2.4987654321, 4.0333333333),
                 direction=(-0.31, -0.52, -0.79), area_x=(0.8, 0.6, 0.0),
                 area_y=(-0.6, 0.8, 0.0), area_size=(1.3, 0.7))], {}),
            ('two Area lamps, a rectangle and a disc',
             lambda: [_brief_lamp(energy=400.0),
                      _brief_lamp(position=(-2.0, -1.5, 3.0),
                                  direction=(0.4, 0.3, -0.85), energy=300.0,
                                  area_size=(1.2, 1.2), area_shape='DISK',
                                  color=(1.0, 0.6, 0.3))], {}),
            ('an Area lamp beside a point lamp and a sun',
             lambda: [_brief_lamp(energy=300.0),
                      Light(type='POINT', position=(-2.0, -2.0, 3.0),
                            energy=200.0, shadow='NONE'),
                      Light(type='SUN', direction=(0.3, -0.4, -0.85),
                            energy=1.5, shadow='NONE')], {}),
            ('Gamma 2 (the driver\'s pow)',
             lambda: [_brief_lamp(area_gamma=2.0, energy=20.0)], {}),
            ('Gamma 0.5', lambda: [_brief_lamp(area_gamma=0.5)], {}))
    for label, mk, kw in rows:
        cpu, img, cov, passes, why = _frame(mk, **kw)
        if not check(f'{label}: the frame plans and simulates',
                     img is not None, str(why)):
            continue
        mx, past, differ = _apart(cpu, img, cov)
        check(f'{label}: the simulated frame is the CPU frame (1e-4)',
              mx < BAR and past == 0,
              f'max {mx:.2e}, {differ} of {int(cov.sum())} covered pixels '
              'differ at all')
    # the mapped road's row the suite printed 0.00225 for
    st = MS._settings()
    sc = MS._wall(MS._lamp('AREA', (2.0, 0.1)), st)
    LI.clear_shadow_cache()
    cpu, sim, cov, passes, _atl, why = MS._gpu(sc, st)
    if check('the map-soft row "AREA size (2.0, 0.1)" plans', sim is not None,
             str(why)):
        d = np.abs(sim[cov] - cpu[cov][:, :3]).max(axis=1)
        check('...and is the CPU frame at 1e-4 (the suite printed 0.00225 '
              'for it under a bar of 6e-3)', float(d.max()) < BAR,
              f'max {float(d.max()):.2e} over {int(cov.sum())} px')


# --------------------------------------------------------- E. the texels


def test_e_the_texels():
    """What an Area lamp puts in hal_lights: the high words are the
    texels it always had, the low words and the corners are its tail
    block, and together they are the CPU's float64 numbers to 48 bits."""
    lt = _brief_lamp(position=(1.5123456789, 2.4987654321, 4.0333333333),
                     direction=(-0.31, -0.52, -0.79), area_x=(0.8, 0.6, 0.0),
                     area_y=(-0.6, 0.8, 0.0), area_size=(1.3, 0.7),
                     decay_end=31.7)
    v = GM.area_dd_values(lt)
    pos = np.asarray(lt.position, f64)
    d = np.asarray(lt.direction, f64)
    d = d / np.linalg.norm(d)
    asz = 31.7 * 31.7 / LI.area_emit_area(lt)
    offs = LI.area_corners(lt) - pos[None, :]

    def pair_err(pair, want):
        got = np.asarray(pair[0], f64) + np.asarray(pair[1], f64)
        return float(np.max(np.abs(got - want))
                     / np.max(np.abs(np.asarray(want, f64))))
    errs = (pair_err(v['pos'], pos), pair_err(v['dir'], d),
            pair_err(v['asz'], asz), pair_err(v['offs'], offs))
    check('area_dd_values: position, direction, dist^2 / A and the corner '
          'offsets are the CPU\'s float64 to 2^-47, high word + low word',
          max(errs) < 2.0 ** -47, ' '.join(f'{e:.1e}' for e in errs))
    alone = [float(np.max(np.abs(np.asarray(p[0], f64) - w))
                   / np.max(np.abs(np.asarray(w, f64))))
             for p, w in ((v['pos'], pos), (v['dir'], d), (v['asz'], asz),
                          (v['offs'], offs))]
    check('...and the low words are not nothing: a float32 alone is off '
          'by more than 1e-9 of the value on each', min(alone) > 1e-9,
          ' '.join(f'{e:.1e}' for e in alone))
    d32 = np.asarray(lt.direction, f32)
    d32 = d32 / max(float(np.linalg.norm(d32)), 1e-9)
    tex = GM.pack_light_texels([lt], None, shadows=[None])
    check('the high words are texels 0 and 1, the float32 they have '
          'carried since R169: the position, the direction, dist^2 / A',
          bool(np.array_equal(tex[0, 0, :3], np.asarray(lt.position, f32)))
          and bool(np.array_equal(tex[0, 1, :3], d32))
          and tex[0, 1, 3] == f32(asz)
          and bool(np.array_equal(v['pos'][0], tex[0, 0, :3]))
          and bool(np.array_equal(v['dir'][0], tex[0, 1, :3]))
          and v['asz'][0] == tex[0, 1, 3])
    tail = GM.light_tail_layout([lt], [None])
    ab = tail['area'][0]
    blk = GM.area_face_texels(lt)
    check('the tail block: the low words of position and dist^2 / A, of '
          'the direction (its fourth channel the loop\'s zero), then four '
          'corners\' high words and their four low words',
          ab == GM.LIGHT_TEXEL_STRIDE and GM.AREA_TAIL_HEAD == 2
          and blk.shape == (2 + 2 * 4, 4)
          and tail['width'] == ab + blk.shape[0]
          and tex.shape == (1, tail['width'], 4)
          and bool(np.array_equal(tex[0, ab:], blk))
          and bool(np.array_equal(blk[0, :3], v['pos'][1]))
          and blk[0, 3] == v['asz'][1]
          and bool(np.array_equal(blk[1, :3], v['dir'][1]))
          and blk[1, 3] == 0.0
          and bool(np.array_equal(blk[2:6, :3], v['offs'][0]))
          and bool(np.array_equal(blk[6:10, :3], v['offs'][1]))
          and bool((blk[2:, 3] == 0.0).all()))
    disc = _brief_lamp(area_shape='DISK', area_size=(1.5, 1.5))
    k = LI.AREA_DISC_SIDES
    check(f'a round shape\'s block holds its {k} corners the same way',
          GM.area_face_texels(disc).shape == (2 + 2 * k, 4)
          and GM.light_tail_layout([disc], [None])['width']
          == GM.LIGHT_TEXEL_STRIDE + 2 + 2 * k
          and bool(np.array_equal(
              GM.area_face_texels(disc)[2:2 + k, :3],
              (LI.area_corners(disc) - np.asarray(disc.position, f64)[None, :]
               ).astype(f32))))
    check('the lamp row keeps its sixteen texels, and a lamp without a '
          'tail keeps the texture it had',
          GM.LIGHT_TEXEL_STRIDE == 16
          and GM.pack_light_texels([lt]).shape == (1, 16, 4)
          and bool(np.array_equal(GM.pack_light_texels([lt])[0],
                                  tex[0, :16])))

    # what an edit costs: every value is a texel, so moving, turning,
    # resizing the lamp or dragging its Distance re-uploads and compiles
    # nothing; the shape and whether Gamma has a pow are structure
    w, h = 64, 48

    def plan(light):
        s = base_settings(w, h)
        s.transparency = 'NONE'
        s.shadows = False
        sc = demo_scene(s, with_texture=False)
        sc.lights = [light]
        view, _p, vp, eye = R.camera_matrices(sc.camera, w, h)
        g = CRg.GBuffer(w, h)
        CRg.rasterize(sc.mesh.verts, sc.mesh.tris, vp, w, h, gbuf=g)
        job = R.ShadeJob(sc, s, {}, None, view, eye, w, h)
        passes, why, atl = GSH.plan_frame(job, g)
        img, _hit = GSH.simulate(job, g, passes, atl)
        cpu = np.asarray(R.render(sc, s))
        cov = g.tri >= 0
        return ('\n'.join(str(p[2]) for p in passes),
                float(np.abs(np.asarray(img)[cov] - cpu[cov][:, :3]).max()))
    GSH._PLAN_CACHE.clear()
    base_text, base_d = plan(_brief_lamp())
    edits = (('moved', dict(position=(1.1123, 2.9456, 3.6789))),
             ('turned', dict(direction=(-0.1, -0.7, -0.7),
                             area_x=(0.6, 0.8, 0.0), area_y=(-0.8, 0.6, 0.0))),
             ('resized', dict(area_size=(0.7, 2.3))),
             ('its Distance dragged', dict(decay_end=14.3)))
    for label, kw in edits:
        hit0, miss0 = GSH.PLAN_STATS['hit'], GSH.PLAN_STATS['miss']
        text, dd_ = plan(_brief_lamp(**kw))
        check(f'the lamp {label}: a plan-cache hit, the same text, and the '
              'frame the CPU\'s',
              GSH.PLAN_STATS['hit'] == hit0 + 1
              and GSH.PLAN_STATS['miss'] == miss0 and text == base_text
              and dd_ < BAR, f'max {dd_:.2e}')
    for label, kw in (('made a disc', dict(area_shape='DISK')),
                      ('given a Gamma', dict(area_gamma=2.0, energy=20.0))):
        miss0 = GSH.PLAN_STATS['miss']
        text, dd_ = plan(_brief_lamp(**kw))
        check(f'the lamp {label}: structure, a new plan, and still the '
              'CPU\'s frame', GSH.PLAN_STATS['miss'] == miss0 + 1
              and text != base_text and dd_ < BAR, f'max {dd_:.2e}')
    GSH._PLAN_CACHE.clear()


# ----------------------------------------------------------- F. the text


def _functions(text):
    """{name: body} of the GLSL functions defined in `text`."""
    out = {}
    for m in re.finditer(r'^(?:float|vec2|vec3|vec4|int|bool|void)\s+(\w+)'
                         r'\s*\([^;{)]*\)\s*\{(.*?)^\}', text, re.M | re.S):
        out[m.group(1)] = m.group(2)
    return out


def test_f_the_text():
    """What a driver is handed: one kit a pass, in which nothing is the
    driver's own function but a square root and a division used as first
    guesses; every word of a pair held `precise`; nothing at all in a
    frame without an Area lamp."""
    kit = GM.area_kit(LIT)
    fns = _functions(kit)
    names = ('hal_dd_two', 'hal_dd_fast', 'hal_dd_prod', 'hal_dd_add',
             'hal_dd_sub', 'hal_dd_mul', 'hal_dd_mulf', 'hal_dd_div',
             'hal_dd_sqrt', 'hal_dd_atan2', 'hal_area_term', 'hal_area_q',
             'hal_area_close')
    check('the kit is thirteen functions and one table',
          tuple(fns) == names and kit.count('const vec2 hal_dd_at[') == 1,
          ', '.join(fns))
    code = re.sub(r'//[^\n]*', '', kit)
    banned = ('asin(', 'acos(', 'atan(', 'normalize(', 'length(', 'pow(',
              'inversesqrt(', 'dot(', 'cross(', 'exp(', 'log(', 'sin(',
              'cos(', 'tan(', 'fma(', 'mix(')
    check('no asin, acos, atan, normalize, length, dot, cross, pow or fma '
          'in it: one sqrt and four divisions -- three first guesses an '
          'exact residual corrects, and the table\'s index',
          not [b for b in banned if re.search(r'(?<![\w_])' + re.escape(b),
                                              code)]
          and len(re.findall(r'(?<![\w_])sqrt\(', code)) == 1
          and code.count(' / ') == 4,
          f'sqrt x {len(re.findall(r"(?<![a-z_])sqrt[(]", code))}, '
          f'" / " x {code.count(" / ")}')
    # every float or vec2 a pair's word passes through is precise
    loose = []
    for name, body in fns.items():
        for m in re.finditer(r'^\s*(precise\s+)?(float|vec2)\s+(\w+)\s*=',
                             body, re.M):
            if not m.group(1):
                loose.append(f'{name}.{m.group(3)}')
    check('every float and vec2 local of the kit is `precise`, but the '
          'table\'s index and the facing flag (a floor and a comparison)',
          loose == ['hal_dd_atan2.kf', 'hal_area_close.afront'],
          ', '.join(loose))
    check('the front end takes the kit (it computes strictly ordered '
          'float32, which is what `precise` asks of a driver)',
          try_compile('out vec4 Color;\n' + kit
                      + 'void main() { Color = vec4(0.0); }\n',
                      'GLSL')[0] is not None)
    lt = _brief_lamp()
    lit_fn = GM._area_function(0, lt, LIT)
    check('the literal road: the lamp\'s own text is two tables of four '
          'corners and one function that calls the kit',
          lit_fn.count('const vec3 hal_area_o') == 2
          and tuple(_functions(lit_fn)) == ('hal_area_inp0',)
          and 'hal_ltex' not in lit_fn and lit_fn.count('hal_area_term(') == 1
          and lit_fn.count('hal_area_close(') == 1)
    v = GM.area_dd_values(lt)
    nums = re.search(r'const vec3 hal_area_oh0\[4\] = vec3\[4\]\((.*)\);',
                     lit_fn).group(1)
    got = np.array([[float(x) for x in c.split(',')]
                    for c in re.findall(r'vec3\(([^)]*)\)', nums)], f32)
    check('its corners are area_corners\' own, in the CPU\'s winding '
          '(-x-y, -x+y, +x+y, +x-y)',
          bool(np.array_equal(got, v['offs'][0]))
          and bool(np.array_equal(
              got, np.array([(-1, -.5, 0), (-1, .5, 0), (1, .5, 0),
                             (1, -.5, 0)], f32))))
    tail = GM.light_tail_layout([lt, lt], [None, None])
    cons = {'light_tail': tail}
    kit_tx = GM.area_kit(cons)
    fn0 = GM._area_function(0, lt, cons)
    fn1 = GM._area_function(1, _brief_lamp(area_shape='DISK'), cons)
    check('the texel road: the kit gains ONE contour, hal_area_tx, whose '
          'loop starts at a texel\'s zero; a lamp is three lines around a '
          'call of it with its texel, its block and its corner count',
          tuple(_functions(kit_tx))[-1] == 'hal_area_tx'
          and len(_functions(kit_tx)) == 14
          and 'for (int c = c0; c < nc; c++)' in kit_tx
          and 'int c0 = int(h1.w);' in kit_tx
          and fn0 == ('vec2 hal_area_inp0(vec3 P, vec3 N)\n{\n'
                      f'    vec2 r = hal_area_tx(P, N, 0, {tail["area"][0]}, '
                      '4);\n    return r;\n}\n')
          and f'hal_area_tx(P, N, 16, {tail["area"][1]}, '
              f'{LI.AREA_DISC_SIDES});' in fn1)

    # a pass under two Area lamps holds the kit once
    cpu, img, cov, passes, why = _frame(
        lambda: [_brief_lamp(energy=400.0),
                 _brief_lamp(position=(-2.0, -1.5, 3.0),
                             direction=(0.4, 0.3, -0.85), energy=300.0,
                             area_shape='DISK', area_size=(1.2, 1.2))])
    if check('a frame under two Area lamps plans', passes is not None,
             str(why)):
        text = str(passes[0][2])
        check('...and each pass holds the kit and the shared contour ONCE, '
              'and two three-line functions',
              all(str(p[2]).count('vec2 hal_dd_two(') == 1
                  and str(p[2]).count('vec2 hal_area_tx(') == 1
                  and str(p[2]).count('vec2 hal_area_inp') == 2
                  and not DEV.duplicate_definitions(str(p[2]))
                  for p in passes),
              f'{len(text)} bytes a pass')
        check('...with no acos and no asin anywhere in the pass\'s Area '
              'text', 'acos(' not in text[text.index('hal_dd_two'):
                                           text.index('hal_area_inp1')]
              and 'asin(' not in text[text.index('hal_dd_two'):
                                      text.index('hal_area_inp1')])
        check('...and passes the device\'s pre-flight (the front end '
              'compiles it; no name is defined twice)',
              DEV.preflight('HAL_TEST', text) is None)
    cpu, img, cov, passes, why = _frame(
        lambda: [Light(type='POINT', position=(2.0, -2.0, 4.0), energy=300.0,
                       shadow='NONE'),
                 Light(type='SUN', direction=(0.3, 0.2, -0.9), energy=1.0,
                       shadow='NONE')])
    if check('a frame of a point lamp and a sun plans', passes is not None,
             str(why)):
        text = '\n'.join(str(p[2]) for p in passes)
        check('...and holds nothing of the kit or the contour',
              len(text) > 1000 and 'hal_dd_' not in text
              and 'hal_area_' not in text and 'precise vec2' not in text)


# --------------------------------------------- G. degenerate receivers


def test_g_degenerate_receivers():
    """On a corner, on an edge, at the face's centre, in the lamp's plane,
    behind it, a hair in front, far away: finite, zero where the CPU's is
    zero, and the CPU's float32 wherever the contour is not singular."""
    for shape in ('SQUARE', 'DISK'):
        lt = AC._lamp(shape, 1.0, None, 6.0)
        c = LI.area_corners(lt)
        pos = np.asarray(lt.position, f64)
        fwd = np.asarray(lt.direction, f64)
        ax = np.asarray(lt.area_x, f64)
        mid = 0.5 * (c[0] + c[1])
        pts = [c[0], c[1], mid, pos, pos + ax * 3.0, pos - fwd * 2.0,
               pos + fwd * 1e-4, pos + fwd * 1e4, c[0] + (c[1] - c[0]) * 3.0,
               mid + (pos - mid) * 0.02 + fwd * 1e-3]
        names = ('a corner', 'the next corner', 'the middle of an edge',
                 'the centre of the face', 'in the plane beside the face',
                 'behind the lamp', 'a hair in front of the face',
                 'ten thousand units away', 'on an edge\'s line past it',
                 'just inside an edge')
        rng = np.random.default_rng(3)
        Ns = rng.normal(size=(6, 3))
        Ns /= np.linalg.norm(Ns, axis=1)[:, None]
        P = np.repeat(np.asarray(pts), 6, axis=0).astype(f32)
        N = np.tile(Ns, (len(pts), 1)).astype(f32)
        gf, gb = _values(_new_text(lt), P, N)
        cf, cb = _cpu(lt, P, N)
        check(f'{shape}: every degenerate receiver is finite',
              bool(np.isfinite(gf).all() and np.isfinite(gb).all()))
        i = names.index('behind the lamp') * 6
        check(f'{shape}: behind the lamp the energy is exactly 0',
              float(np.abs(gf[i:i + 6]).max()) == 0.0
              and float(np.abs(gb[i:i + 6]).max()) == 0.0)
        # where the contour is defined (off the face's own outline, whose
        # float32 neighbourhood is singular on both roads)
        good = [k for k, nm in enumerate(names)
                if nm in ('in the plane beside the face',
                          'a hair in front of the face',
                          'ten thousand units away',
                          'just inside an edge')]
        pk = max(float(cf.max()), float(cb.max()), 1e-30)
        bad = []
        for k in good:
            s = slice(k * 6, k * 6 + 6)
            e = max(float(np.abs(gf[s] - cf[s]).max()),
                    float(np.abs(gb[s] - cb[s]).max())) / pk
            if e >= 2.0 ** -23:
                bad.append(f'{names[k]} {e:.1e}')
        check(f'{shape}: beside the face, a hair in front of it, just '
              'inside an edge and ten thousand units away the value is '
              'the CPU\'s to a float32 step of the peak', not bad,
              ', '.join(bad))


# ------------------------- H. a driver that drops the low words; the self test


def _lossy(kit):
    """The kit as a compiler leaves it that folds (a + b) - a to b: the
    three error-free transformations return a zero low word."""
    out = kit
    for name in ('hal_dd_two', 'hal_dd_fast', 'hal_dd_prod'):
        m = re.search(r'(vec2 ' + name + r'\(float a, float b\)\n\{.*?)'
                      r'(    precise float e = [^;]*;)', out, re.S)
        out = out[:m.start(2)] + '    precise float e = 0.0;' + out[m.end(2):]
    return out


def test_h_what_precise_is_for():
    """The low words are rounding errors a reordered sum loses. A driver
    that ignores `precise` and simplifies them away draws the float32
    class again -- without the driver's acos, which is not in the text."""
    P, N = _receivers()
    lt = _brief_lamp()
    kit = GM.area_kit(LIT)
    lossy = _lossy(kit)
    check('the mutation takes the three low words', lossy != kit
          and lossy.count('precise float e = 0.0;') == 3)
    n, same, one, more, e = _count(lt, P, N,
                                   lossy + GM._area_function(0, lt, LIT))
    tw = _count(lt, P, N, _r254_twin(0, lt))
    check('with the low words dropped the contour is a float32 walk again: '
          'under half the values the CPU\'s bits, the worst a few float32 '
          'steps of the peak', same < n // 2 and 2.0 ** -24 < e < 1e-5,
          f'{same} of {n} the same, worst {e:.1e} of the peak (R254\'s '
          f'twin: {tw[1]} the same, {tw[4]:.1e})')
    with fakedevice.driver_trig():
        nd = _count(lt, P, N)
        twd = _count(lt, P, N, _r254_twin(0, lt))
    check('a driver\'s asin / acos (fakedevice.driver_trig) moves nothing '
          'of this contour, where it put R254\'s twin 1e-4 of the peak '
          'from the CPU', nd[1] == nd[0] and twd[4] > 5e-5,
          f'{nd[1]} of {nd[0]} the same; R254\'s twin under it '
          f'{twd[4]:.1e} of the peak')
    # the driver's own division and square root are first guesses: a
    # driver whose results are as far out as GLSL allows (2.5 ULP, 3e-7)
    # still lands on the CPU's float32
    for label, f in (('2.5 ULP high', '1.0000003'),
                     ('2.5 ULP low', '0.9999997')):
        rough = kit.replace('precise float q1 = a.x / b.x;',
                            f'precise float q1 = (a.x / b.x) * {f};')
        rough = rough.replace('precise float q2 = r.x / b.x;',
                              f'precise float q2 = (r.x / b.x) * {f};')
        rough = rough.replace('r.x / (x + x)', f'(r.x / (x + x)) * {f}')
        rough = rough.replace('precise float x = sqrt(a.x);',
                              f'precise float x = sqrt(a.x) * {f};')
        bad = []
        for nm, kw in (('the brief\'s lamp', {}),
                       ('a disc', dict(area_shape='DISK',
                                       area_size=(1.5, 1.5)))):
            ltr = _brief_lamp(**kw)
            c = _count(ltr, P, N, rough + GM._area_function(0, ltr, LIT))
            if c[1] != c[0]:
                bad.append(f'{nm}: {c[1]} of {c[0]}')
        check(f'a driver whose every division and square root is {label} '
              'draws the CPU\'s float32 all the same (they are corrected '
              'by exact residuals)', rough.count(f'* {f}') == 4 and not bad,
              ', '.join(bad))
    # each low word of the lamp is needed where a float32 cannot hold it
    lt = _brief_lamp(position=(1.5123456789, 2.4987654321, 4.0333333333),
                     direction=(-0.31, -0.52, -0.79), area_x=(0.8, 0.6, 0.0),
                     area_y=(-0.6, 0.8, 0.0), area_size=(1.3, 0.7),
                     decay_end=31.7)
    saved = GM.area_dd_values
    try:
        for word in ('pos', 'asz', 'offs'):
            def clipped(light, _w=word):
                v = dict(saved(light))
                v[_w] = (v[_w][0], np.zeros_like(v[_w][1]))
                return v
            GM.area_dd_values = clipped
            n, same, one, more, e = _count(lt, P, N)
            check(f'without the low word of `{word}` the values are no '
                  'longer the CPU\'s', same < n * 0.9,
                  f'{same} of {n} the same')
    finally:
        GM.area_dd_values = saved
    n, same, one, more, e = _count(lt, P, N)
    check('...and with them they are', same == n, f'{same} of {n}')

    # the self test's section: the contour alone on the device
    from . import fakebpy
    bpy = fakebpy.install()
    for name in ('UIList', 'AddonPreferences', 'Collection'):
        if not hasattr(bpy.types, name):
            setattr(bpy.types, name, type(name, (bpy.types.Panel,), {}))
    import importlib
    mod = importlib.import_module('halcyon.selftest')
    out = []
    mod.area_form_factor(out)
    check('the self test\'s Area section says so when there is no driver',
          any('skipped' in ln for ln in out))
    out = []
    with fakedevice.installed() as dev:
        mod.area_form_factor(out)
    text = '\n'.join(out)
    rows = [ln for ln in out if 'values are the CPU\'s float32' in ln]
    check('...and on a device it draws three lamps\' contours and counts '
          'the values that are the CPU\'s float32',
          len(rows) == 3 and 'REFUSED' not in text
          and 'keeps the contour\'s double-float32 sums' in text
          and dev.calls['draws'] == 3 and dev.calls['compile'] == 3,
          ' | '.join(ln.strip() for ln in rows))
    got = [tuple(int(x) for x in re.search(r'(\d+) of (\d+) values',
                                           ln).groups()) for ln in rows]
    check('...the rectangle and the disc entirely, the Size 0 lamp forty '
          'units away but for a value in a thousand (lit values: a zero '
          'on both roads is not counted)',
          len(got) == 3 and all(a == b and b > 2000 for a, b in got[:2])
          and got[2][1] > 2000 and got[2][1] - got[2][0] <= 3,
          ', '.join(f'{a} of {b}' for a, b in got))
    src = open(mod.__file__, encoding='utf-8').read()
    check('...and the operator runs it after the deferred frame',
          "('area lamp form factor'," in src
          and src.index("('gpu deferred shading',")
          < src.index("('area lamp form factor',")
          < src.index("('gpu compute capability',"))


# ------------------------ I. the Translucent light model under an Area lamp


#: gpu/glsl_shading's TRANSLUCENT branch as it read until this round, and
#: as it reads now
_TRANSLUCENT_WAS = ('        d = hal_diffuse_lambert(ndl)\n'
                    '            + max(-ndl, 0.0) * clamp(s.translucency, '
                    '0.0, 1.0);')
_TRANSLUCENT_IS = ('        d = hal_diffuse_lambert(ndl_d)\n'
                   '            + max(back_d, 0.0) * clamp(s.translucency, '
                   '0.0, 1.0);')


def test_i_the_translucent_model_under_an_area_lamp():
    """Found by sweeping the light models under the brief's lamp. The
    Translucent model's line of the GLSL dispatch read N.L and -N.L where
    core/shading.evaluate reads the cosine and its flipped twin the lamp
    loop hands it: an Area lamp's form factor, front and back. On the
    card such a material was lit as by a point at the lamp's centre,
    without the lamp's dist^2 / A. For every other lamp kind the two are
    the same number, so nothing else moves."""
    from ..gpu import glsl_shading as GS
    check('the dispatch reads the caller\'s cosine and its twin for the '
          'Translucent model', _TRANSLUCENT_IS in GS.DISPATCH
          and _TRANSLUCENT_WAS not in GS.DISPATCH)

    def model(tr):
        def f(sc):
            for m in sc.materials:
                m.model = 'TRANSLUCENT'
                m.translucency = tr
        return f

    def was(src):
        assert _TRANSLUCENT_IS in src
        return src.replace(_TRANSLUCENT_IS, _TRANSLUCENT_WAS)
    lamps = (('a 2 x 1 Area lamp', lambda: [_brief_lamp()]),
             ('a disc', lambda: [_brief_lamp(area_shape='DISK',
                                             area_size=(1.5, 1.5))]))
    for tr in (0.0, 0.5):
        for label, mk in lamps:
            cpu, img, cov, _p, why = _frame(mk, mats=model(tr))
            if not check(f'Translucent, translucency {tr}, {label}: plans',
                         img is not None, str(why)):
                continue
            mx, past, differ = _apart(cpu, img, cov)
            check(f'Translucent, translucency {tr}, {label}: the '
                  'simulated frame is the CPU frame (1e-4)',
                  mx < BAR and past == 0,
                  f'max {mx:.2e}, {differ} of {int(cov.sum())} pixels '
                  'differ at all')
        cpu, img, cov, _p, why = _frame(lamps[0][1], mats=model(tr),
                                        patch=was)
        mx, past, _d = _apart(cpu, img, cov)
        check(f'...and with the line as it was (translucency {tr}) the '
              'frame is tens of units from the CPU\'s on most covered '
              'pixels', mx > 10.0 and past > int(cov.sum()) // 2,
              f'max {mx:.2f}, {past} of {int(cov.sum())} pixels past 1e-4')
    # every other lamp kind: the same number either way
    others = (('a point lamp', lambda: [Light(
                  type='POINT', position=(1.5, 2.5, 4.0), energy=900.0,
                  shadow='NONE')]),
              ('a sun', lambda: [Light(
                  type='SUN', direction=(-0.3, -0.5, -0.8), energy=3.0,
                  shadow='NONE')]),
              ('a spot', lambda: [Light(
                  type='SPOT', position=(1.5, 2.5, 4.0),
                  direction=(-0.3, -0.5, -0.8), energy=900.0, spot_size=1.2,
                  spot_blend=0.3, shadow='NONE')]))
    for label, mk in others:
        cpu, img, cov, _p, why = _frame(mk, mats=model(0.5))
        _c, old, _cv, _p, _w = _frame(mk, mats=model(0.5), patch=was)
        mx, past, _d = _apart(cpu, img, cov)
        check(f'Translucent under {label}: the frame is bitwise the frame '
              'of the line as it was, and the CPU\'s',
              img is not None and old is not None
              and bool(np.array_equal(img, old)) and mx < BAR,
              f'max {mx:.2e} from the CPU\'s')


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
    print('all R258 area-double checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
