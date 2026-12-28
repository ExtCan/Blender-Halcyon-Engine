"""R255: the DS shininess table at a point whose level is no number.

The Nintendo DS light unit's highlight is a table lookup: GBATEK's
ShininessLevel, max(0, -H.N)^2, times 128, truncated, is the index into
the material's 128-entry table (core/shading.ds_spec; the DS Fixed, DS
Toon and DS Highlight shading models). The index was truncated first and
capped at the last entry after:

    idx = np.minimum(si.astype(np.int32), 127)

and a float32 that is no number has no int32. On x86 NumPy hands back
-2,147,483,648 for it, the cap leaves that standing, and the table raised
IndexError: ONE point whose normal was no number -- a Normal socket fed
an overflow, half a sphere of them or a single pixel -- took the whole
frame, at every shading rate, on both devices at the vertex and face
rates (their corner light is the CPU's). Under each of the other 56
shading models the same point is a pixel that is no number, and the frame
is drawn. Found by a reader's random scenes of the corner light, one
scene of 12,000 (docs-dev/r255/realtime.md, 6c); confirmed in Blender
5.1.2 on an F12 before it was changed (docs-dev/r255/material-place.md).

The cap is taken on the float now, before the truncation, and a level
that is no number keeps no number for its highlight:

    (a) for every level the table holds, the entry is the entry it was
        (the old expression, kept here, against the function)
    (b) no number in, no number out, beside points that keep theirs; a
        level past 2^31 reads the last entry
    (c) the frame is drawn under all three DS models at all three rates,
        and what is no number in it is what is no number under Phong
    (d) the GPU device draws the same frame (the strict front-end and
        its simulator)

    python -m halcyon.tests.test_r255_ds_table
"""
import contextlib
import io
import sys
import traceback

import numpy as np

from . import utf8_console
from . import test_r255_realtime as RT
from ..core import mathx as M
from ..core import raster as CR
from ..core import render as R
from ..core import shading as SH
from ..gpu import shade as GSH

FAILS = []
f32 = np.float32
W, H = RT.W, RT.H


def check(name, ok, detail=''):
    print(('  ok   ' if ok else '  FAIL ') + name
          + (f'  {detail}' if detail else ''))
    if not ok:
        FAILS.append(name)


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()), \
            np.errstate(all='ignore'):
        yield


def _old_ds_spec(n, l, v, gloss):
    """core/shading.ds_spec as it stood through 1.92, for one Glossiness:
    truncate, then cap."""
    hs = l + v
    hs = hs * f32(0.5)
    s = M.dot(n, hs)
    s = np.maximum(s, f32(0.0))
    s = s * s
    si = s * f32(128.0)
    idx = np.minimum(si.astype(np.int32), 127)
    val = SH.ds_shininess_table(float(gloss))[idx]
    return (val * f32(0.00390625)).astype(np.float32)


def _row(a):
    return np.array2string(np.asarray(a), precision=5, max_line_width=400)


def _unit(rng, n):
    a = rng.normal(size=(n, 3)).astype(np.float32)
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)


def test_a_the_entry_is_the_entry_it_was():
    rng = np.random.default_rng(255)
    # the two orders of cap and truncation, over every level a table can
    # be asked: each float32 beside each integer 0 .. 130, a fine sweep,
    # and levels up to the last float32 below 2^31
    ints = np.arange(0, 131, dtype=np.float32)
    si = np.concatenate([
        ints, np.nextafter(ints, f32(-1.0)), np.nextafter(ints, f32(1e9)),
        np.linspace(0.0, 130.0, 200001, dtype=np.float32),
        rng.uniform(0.0, 2.0 ** 31 - 200.0, 200000).astype(np.float32),
        f32([0.0, -0.0, 127.99999, 128.0, 2.0 ** 31 - 128.0])])
    si = si[si >= 0.0]
    old = np.minimum(si.astype(np.int32), 127)
    new = np.minimum(si, f32(127.0)).astype(np.int32)
    check('cap then truncate is truncate then cap for every level from 0 '
          'to the last float32 below 2^31',
          np.array_equal(old, new) and int(old.min()) == 0
          and int(old.max()) == 127 and float(si.max()) > 2.1e9,
          f'{si.size} levels, largest {float(si.max()):.0f}')
    k = 200000
    n, l = _unit(rng, k), _unit(rng, k)
    v = np.tile(f32([0.0, 0.0, 1.0]), (k, 1))
    same = all(_old_ds_spec(n, l, v, g).tobytes()
               == SH.ds_spec(n, l, v, g).tobytes()
               for g in (1.0, 8.0, 30.0, 100.0))
    check('the highlight of 200,000 unit normals under random lamps is '
          'the same bits as before, at four Glossiness values', same)
    gl = rng.choice(f32([4.0, 30.0, 64.0]), k)
    per = SH.ds_spec(n, l, v, gl)
    want = np.zeros(k, np.float32)
    for g in (4.0, 30.0, 64.0):
        m = gl == f32(g)
        want[m] = _old_ds_spec(n[m], l[m], v[m], g)
    check('... and with a Glossiness of its own at every point (the '
          'tables are picked per point)', per.tobytes() == want.tobytes())
    hit = SH.ds_spec(f32([[0.0, 0.0, 1.0]]), f32([[0.0, 0.0, 1.0]]),
                     f32([[0.0, 0.0, 1.0]]), 30.0)
    check('a normal on the half vector reads the last entry (level 128, '
          'capped to 127)',
          float(hit[0]) == float(SH.ds_shininess_table(30.0)[127]) / 256.0,
          _row(hit))


def test_b_no_number_in_no_number_out():
    z = f32([0.0, 0.0, 1.0])
    n = f32([[np.nan, 0.0, 1.0],          # no number
             [0.0, 0.0, 1.0],             # the half vector itself
             [0.6, 0.0, 0.8],
             [0.0, 0.0, 4100.0],          # a level past 2^31
             [0.0, 0.0, 3e19],            # a level that overflows
             [np.nan, np.nan, np.nan],
             [0.0, 1.0, 0.0]])            # across the half vector: level 0
    l = np.tile(z, (n.shape[0], 1))
    v = np.tile(z, (n.shape[0], 1))
    try:
        with np.errstate(all='ignore'):
            sp = SH.ds_spec(n, l, v, 30.0)
    except Exception as exc:                                    # noqa: BLE001
        check('the table is asked for a point whose normal is no number '
              'and answers', False, f'{type(exc).__name__}: {exc}')
        return
    t = SH.ds_shininess_table(30.0)
    check('a point whose normal is no number has a highlight that is no '
          'number', bool(np.isnan(sp[0])) and bool(np.isnan(sp[5])), _row(sp))
    check('... and the points beside it keep theirs: the same bits as '
          'each asked alone',
          all(sp[i:i + 1].tobytes()
              == SH.ds_spec(n[i:i + 1], l[i:i + 1], v[i:i + 1],
                            30.0).tobytes() for i in (1, 2, 6))
          and float(sp[6]) == float(t[0]) / 256.0, _row(sp))
    check('a level past 2^31, and one that overflows, read the last '
          'entry (the cap, which an int32 conversion on x86 answered '
          'with -2^31)',
          float(sp[3]) == float(t[127]) / 256.0
          and float(sp[4]) == float(t[127]) / 256.0, _row(sp))
    gl = f32([30.0, 30.0, 8.0, 8.0, 30.0, 8.0, 30.0])
    with np.errstate(all='ignore'):
        per = SH.ds_spec(n, l, v, gl)
    check('the same of a Glossiness per point',
          bool(np.isnan(per[0])) and bool(np.isnan(per[5]))
          and float(per[3]) == float(SH.ds_shininess_table(8.0)[127]) / 256.0
          and float(per[1]) == float(t[127]) / 256.0, _row(per))
    check('the result is float32, one a point',
          sp.dtype == np.float32 and sp.shape == (7,))


def _half_none(model, rate):
    """The demo scene with the Ball in a Halcyon Shader of `model` whose
    Normal is (inf where x > -1.3 else 0, 0, 1): normalised, no number on
    half the Ball and +Z on the other half."""
    st = RT._settings(shading_rate=rate)
    sc = RT._scene(st)
    math = lambda nid, op, link, value: RT._node(           # noqa: E731
        nid, 'ShaderNodeMath',
        (('Value', 'VALUE', 0.0, link), ('Value', 'VALUE', value)),
        ('Value',), operation=op)
    RT._ball_master(
        sc, RT._node(*RT._GEO),
        RT._node('sep', 'ShaderNodeSeparateXYZ',
                 (('Vector', 'VECTOR', [0, 0, 0], ['geo', 0]),),
                 ('X', 'Y', 'Z')),
        math('add', 'ADD', ['sep', 0], 1.3),
        math('mx', 'MAXIMUM', ['add', 0], 0.0),
        math('m1', 'MULTIPLY', ['mx', 0], 1e30),
        math('m2', 'MULTIPLY', ['m1', 0], 1e30),
        RT._node('nn', 'ShaderNodeCombineXYZ',
                 (('X', 'VALUE', 0.0, ['m2', 0]), ('Y', 'VALUE', 0.0),
                  ('Z', 'VALUE', 1.0)), ('Vector',)),
        model=model, Normal=['nn', 0], Specular_Level=0.5)
    return sc, st


def _frame(model, rate):
    sc, st = _half_none(model, rate)
    with _quiet():
        return np.asarray(R.render(sc, st))


def test_c_the_frame_is_drawn():
    with _quiet():
        phong = _frame('PHONG', 'PIXEL')
    none = np.isnan(phong).any(2)
    check('the scene: under Phong half the Ball is no number, and the '
          'frame is drawn', 50 < int(none.sum()) < none.size // 4,
          f'{int(none.sum())} pixels')
    for model in ('DS_FIXED', 'DS_TOON', 'DS_HIGHLIGHT'):
        for rate in ('PIXEL', 'VERTEX', 'FACE'):
            try:
                img = _frame(model, rate)
            except Exception as exc:                            # noqa: BLE001
                check(f'{model} at the {rate} rate: the frame is drawn',
                      False, f'{type(exc).__name__}: {exc}')
                continue
            bad = np.isnan(img).any(2)
            check(f'{model} at the {rate} rate: the frame is drawn, and '
                  'nothing in it is no number but pixels of that half',
                  img.shape == phong.shape and not bool((bad & ~none).any())
                  and not bool(np.isinf(img).any()),
                  f'{int(bad.sum())} pixels')
            if (model, rate) == ('DS_FIXED', 'PIXEL'):
                # (DS Toon and DS Highlight pick a table entry or a side
                # by a comparison, which a level that is no number fails:
                # their pixels there are numbers)
                check('... DS_FIXED, per pixel: exactly the pixels that '
                      'are no number under Phong',
                      np.array_equal(bad, none), f'{int(bad.sum())}')
    # every shading model, the DS's three among them: none loses the frame
    lost = []
    models = sorted({m[0] for m in SH.MODEL_ITEMS} | set(SH.MASTER_MODELS)
                    | set(R.RATE_FOR_MODEL))
    for model in models:
        for rate in ('PIXEL', 'VERTEX', 'FACE'):
            try:
                _frame(model, rate)
            except Exception as exc:                            # noqa: BLE001
                lost.append(f'{model}/{rate}: {type(exc).__name__}')
    check(f'of {len(models)} shading models at three rates, none loses '
          'the frame to a normal that is no number', not lost,
          ', '.join(lost[:6]))


def test_d_the_gpu_device_draws_the_same_frame():
    for rate in ('PIXEL', 'VERTEX'):
        sc, st = _half_none('DS_FIXED', rate)
        try:
            with _quiet():
                cpu = np.asarray(R.render(sc, st))[..., :3]
                view, _p, vp, eye = R.camera_matrices(sc.camera, W, H)
                g = CR.GBuffer(W, H)
                CR.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g)
                job = R.ShadeJob(sc, st, R.prepare_textures(sc, st), None,
                                 view, eye, W, H)
                GSH._PLAN_CACHE.clear()
                passes, why, atl = GSH.plan_frame(job, g)
        except Exception as exc:                                # noqa: BLE001
            check(f'DS Fixed at the {rate} rate: both devices draw', False,
                  f'{type(exc).__name__}: {exc}')
            continue
        check(f'DS Fixed at the {rate} rate plans onto the GPU',
              passes is not None, str(why))
        if passes is None:
            continue
        with _quiet():
            sim = np.asarray(GSH.simulate(job, g, passes, atl)[0])[..., :3]
        cov = g.tri >= 0
        none_c = np.isnan(cpu).any(2) & cov
        none_g = np.isnan(sim).any(2) & cov
        both = cov & ~none_c & ~none_g
        err = float(np.abs(cpu - sim)[both].max())
        check(f'... {rate}: the same pixels are no number on both devices, '
              'and every other covered pixel is the same frame',
              np.array_equal(none_c, none_g) and err < 1e-5,
              f'{int(none_c.sum())} and {int(none_g.sum())} pixels, '
              f'max {err:.2e}')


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
    print('all R255 DS table checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
