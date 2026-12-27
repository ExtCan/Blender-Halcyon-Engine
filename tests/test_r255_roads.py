"""R255: the fill's small-batch loop is its sweep's equal.

`fill_batched` resolves the small triangles of a call by one of two roads:
a vectorised sweep that sorts their fragments, or -- for fewer than
BATCH_MIN_TRIS of them -- a loop over the triangles. Until 1.93.0 the two
drew different pictures: the loop was not handed the Painter's key, it gave
a depth tie against the buffer to the lowest id where the sweep gives it to
the buffer, and it appended an A-buffer's fragments in another order (which
the compositor's stable sort lets decide between equal depths). `rasterize`
sent a call of fewer than BATCH_MIN_TRIS triangles to plain `fill` besides.
So how many triangles a call held chose what it drew: a twenty-fourth
triangle anywhere on screen, a band of a worker, a render region.

    a  the same batches through both roads -- opaque, the Painter's key,
       the A-buffer with and without a depth test, a Z Offset, a
       punch-through test -- under the seven depth formats, three depth
       widths and three cull modes, over a buffer that is empty, holds a
       backdrop, or holds an earlier call's triangles at the very depths
       the batch lands on; with and without the coverage plane, affine
       weights, jittered samples, a triangle map: the same bits in every
       plane and every fragment list
    b  both roads are THE BATCH LAW as `fill_batched` states it, written
       out a second time here, pixel by pixel
    c  a count picks nothing: triangles added elsewhere on screen change
       no pixel under a batch, at `fill_batched` and at `rasterize`
    d  a band is the frame's own rows (a worker, a render region), at the
       raster and through core/render.py
    e  the corpus can tell: each of the old loop's habits, put back, fails
    f  what is another law is asked for by name, and a shape with one road
       has one
    g  frames: Painter's beside big triangles, a decal lying on a floor

    python -m halcyon.tests.test_r255_roads
"""
import contextlib
import itertools
import sys
import traceback

import numpy as np

from . import utf8_console
from .scenebuild import _mesh_concat, cube, demo_scene, plane
from .test_render import base_settings
from ..core import mathx as MX
from ..core import raster as CR
from ..core import render as R

FAILS = []
W, H = 64, 48


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ helpers

#: z_ndc = A + B / w for a camera that clips at 0.1 and 100
_NEAR, _FAR = 0.1, 100.0
WP = CR.WParams(_NEAR, _FAR, (_FAR + _NEAR) / (_FAR - _NEAR),
                -2.0 * _FAR * _NEAR / (_FAR - _NEAR), False)

#: (encoding, depth bits): the seven formats, LINEAR at its three widths
ENCODINGS = [('LINEAR', 16), ('LINEAR', 24), ('LINEAR', 32)] + [
    (enc, bits) for enc in CR.DEPTH_ENCODINGS[1:] for bits in (16, 24)]
CULLS = ('NONE', 'BACK', 'FRONT')
SHAPES = ('opaque', "Painter's", 'A-buffer', 'A-buffer, no depth test',
          "Painter's A-buffer with a Z Offset", 'punch-through')
PREFILLS = ('empty', 'a backdrop', 'an earlier call, higher ids',
            'an earlier call, lower ids')
TOGGLES = ('coverage', 'affine', 'jitter', 'triangle map')

#: the depths and the 1/w a flat polygon lies at, so that fragments TIE:
#: with one another, with the earlier call's and with the backdrop's
ZSET = np.array([-0.5, -0.25, 0.0, 0.25, 0.5], np.float32)
IWSET = np.array([0.5, 0.25, 0.125, 1.0], np.float32)
#: the Painter's keys, one per id (ids reach 2,000 and a little: see _ids)
KEYS = np.array([-0.5, -0.25, 0.0, 0.25, 0.5, np.inf], np.float32)
#: a Z Offset as core/render.py passes one: a Python float a float32 holds
ZOFF = -float(np.float32(3e-4))


@contextlib.contextmanager
def _road(which, large=None):
    """The small triangles by the loop, by the sweep, or (None) by the
    count's own choice; `large` moves the line between big and small."""
    keep = (CR.BATCH_MIN_TRIS, CR.LARGE_TRI_PX)
    try:
        if which == 'loop':
            CR.BATCH_MIN_TRIS = 10 ** 9
        elif which == 'sweep':
            CR.BATCH_MIN_TRIS = 0
        if large is not None:
            CR.LARGE_TRI_PX = int(large)
        yield
    finally:
        CR.BATCH_MIN_TRIS, CR.LARGE_TRI_PX = keep


@contextlib.contextmanager
def _watch():
    """Which road ran: `fill(as_batch=True)` is the loop, a call for a
    bucket's grid is the sweep."""
    seen = {'loop': 0, 'sweep': 0}
    real_fill, real_grid = CR.fill, CR._grid

    def fill(*a, **k):
        if k.get('as_batch'):
            seen['loop'] += 1
        return real_fill(*a, **k)

    def grid(*a, **k):
        seen['sweep'] += 1
        return real_grid(*a, **k)

    CR.fill, CR._grid = fill, grid
    try:
        yield seen
    finally:
        CR.fill, CR._grid = real_fill, real_grid


def _layout(rng, ids, x_lo=-4.0, x_hi=W + 4.0):
    """Where each polygon of a pool lies and whether it is flat: two
    calls handed one layout draw the same polygons over one another,
    as two passes over one mesh do."""
    return (np.stack([rng.uniform(x_lo, x_hi, ids),
                      rng.uniform(-4, H + 4, ids)], 1),
            rng.random(ids) < 0.7, x_lo, x_hi)


def _batch(rng, n, ids, layout=None, exts=None):
    """n emitted triangles made to collide. Their ids come from a pool of
    `ids` polygons, and the pieces of one polygon behave as a clipped or
    subdivided polygon's do: they lie about one place and, for seven
    polygons in ten, in one plane -- a depth of ZSET and a 1/w of IWSET
    that the id picks, so two pieces of a polygon are level in depth AND
    id wherever they overlap, and polygons of different ids (this call's
    or an earlier one's) are level in depth alone. Boxes run from a pixel
    to most of the frame; corners are free, on the integer grid, on the
    pixel centres (edges THROUGH sample points) or on a quarter grid;
    half the triangles carry a clipped polygon's corner weights."""
    exts = (1.5, 4.0, 9.0, 9.0, 22.0, 22.0, 45.0) if exts is None else exts
    home, flat_id, x_lo, x_hi = _layout(rng, ids) if layout is None \
        else layout
    src = rng.integers(0, ids, n)
    c = home[src] + rng.normal(0.0, 3.0, (n, 2))
    ext = rng.choice(exts, (n, 1, 1))
    p = c[:, None, :] + rng.uniform(-1, 1, (n, 3, 2)) * ext
    mode = rng.integers(0, 4, n)[:, None, None]
    p = np.where(mode == 1, np.round(p), p)
    p = np.where(mode == 2, np.round(p) + 0.5, p)
    p = np.where(mode == 3, np.round(p * 4) / 4, p)
    p[:, :, 0] = np.clip(p[:, :, 0], x_lo, x_hi)
    sx = np.ascontiguousarray(p[:, :, 0], np.float32)
    sy = np.ascontiguousarray(p[:, :, 1], np.float32)
    flat = flat_id[src]
    z = np.where(flat[:, None], ZSET[(src * 3 + 1) % ZSET.size][:, None],
                 rng.uniform(-0.9, 0.9, (n, 3))).astype(np.float32)
    iw = np.where(flat[:, None], IWSET[(src * 5 + 2) % IWSET.size][:, None],
                  1.0 / rng.uniform(0.3, 30.0, (n, 3))).astype(np.float32)
    ident = rng.random(n) < 0.5
    bwr = rng.random((n, 3, 3)).astype(np.float32)
    bwr /= bwr.sum(axis=2, keepdims=True)
    bw = np.where(ident[:, None, None], np.eye(3, dtype=np.float32)[None],
                  bwr).astype(np.float32)
    return sx, sy, iw, z, bw, src.astype(np.int32)


def _planes(g, fl=None):
    out = {k: getattr(g, k).copy()
           for k in ('tri', 'bary', 'depth', 'zndc', 'front')}
    for k in ('bary_lin', 'zkey', 'cvg'):
        v = getattr(g, k)
        if v is not None:
            out[k] = v.copy()
    if fl is not None:
        for k, a in zip(('fragment px', 'fragment py', 'fragment tri',
                         'fragment depth', 'fragment bary',
                         'fragment front'), fl.finish()):
            out[k] = a
    return out


def _same(a, b):
    """The same bits (a NaN matches a NaN), the same shape and type."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == 'f':
        return MX.same_floats(a, b)
    return a.tobytes() == b.tobytes()


def _differ(ra, rb, skip=()):
    """The planes two results differ in ([] = the same picture)."""
    if set(ra) != set(rb):
        return sorted(set(ra) ^ set(rb))
    return [k for k in ra if k not in skip and not _same(ra[k], rb[k])]


def _clone(g):
    h = CR.GBuffer(g.width, g.height)
    for k in ('tri', 'bary', 'depth', 'zndc', 'front', 'overdraw'):
        getattr(h, k)[...] = getattr(g, k)
    for k in ('bary_lin', 'zkey', 'cvg'):
        v = getattr(g, k)
        if v is not None:
            setattr(h, k, v.copy())
    return h


def _punch(tri_ids, px, py, _bary, _front):
    """A punch-through test: a pure function of the fragment."""
    return ((np.asarray(tri_ids, np.int64) * 7 + np.asarray(px, np.int64) * 3
             + np.asarray(py, np.int64)) % 5) != 0


def _setup(early, ids, enc, bits, shape, pre, tog, salt=0):
    """The buffer a case starts from and the keywords of its fill.

    The batch's ids are 0.. (through a triangle map when the case has
    one); "an earlier call, higher ids" drew its triangles at 1,000 and
    up, "lower ids" has the BATCH at 2,000 and up through a map, so
    that every tie against the buffer is one the two laws settle
    differently in the first and alike in the second."""
    painters = "Painter's" in shape
    opts = CR.RasterOpts(enc=enc, wparams=WP, cvg='coverage' in tog,
                         jitter=(salt, 3) if 'jitter' in tog else None)
    jit = CR.jitter_planes(opts, W, H)
    flat = np.tile(KEYS, 351)[:2100].copy() if painters else None
    g0 = CR.GBuffer(W, H)
    if 'affine' in tog:
        g0.alloc_linear()
    if 'coverage' in tog:
        g0.alloc_cvg()
    tmap = None
    if pre == 'an earlier call, lower ids':
        tmap = (2000 + np.arange(ids)[::-1]).astype(np.int32)
    elif 'triangle map' in tog:
        tmap = np.arange(ids)[::-1].astype(np.int32)
    if pre == 'a backdrop':
        yy, xx = np.mgrid[0:H, 0:W]
        pick = (xx // 5 + yy // 4) % 4
        zb = np.where(pick == 0, np.float32(0.0), np.float32(0.25)).astype(
            np.float32)
        key, dec = CR.encode_depth(zb, np.full((H, W), 0.5, np.float32),
                                   opts, bits)
        hole = pick == 3
        g0.clear_depth(np.where(hole, np.inf, key).astype(np.float32),
                       np.where(hole, np.inf, dec).astype(np.float32), enc)
    elif pre.startswith('an earlier call'):
        with _road('sweep'):
            CR.fill_batched(
                g0, *early, cull='NONE', depth_bits=bits, opts=opts, jit=jit,
                flat_depth=flat,
                tri_offset=1000 if pre.endswith('higher ids') else 0)
    kw = dict(depth_bits=bits, opts=opts, jit=jit, tri_map=tmap,
              flat_depth=flat)
    if shape in ('A-buffer', "Painter's A-buffer with a Z Offset"):
        kw['depth_write'] = False
    elif shape == 'A-buffer, no depth test':
        kw.update(depth_write=False, depth_test=False)
    if 'Z Offset' in shape:
        kw['z_offset'] = ZOFF
    if shape == 'punch-through':
        kw['frag_test'] = _punch
    return g0, kw, 'A-buffer' in shape


def _run(g0, batch, kw, cull, has_frags, which, large=None):
    g = _clone(g0)
    fl = CR.FragmentList() if has_frags else None
    with _road(which, large), np.errstate(all='ignore'):
        CR.fill_batched(g, *batch, cull=cull, frags=fl, **kw)
    return _planes(g, fl)


def _toggles(rng):
    return frozenset(t for t in TOGGLES if rng.random() < 0.45)


def _corpus(rng, k):
    """k batches, each with the earlier call it may be drawn over (the
    same polygons in the same places: coincident surfaces), its pool of
    ids and where the line between big and small stands for it (lowered
    for half, so that a 64 x 48 frame has big triangles too)."""
    out = []
    for _ in range(k):
        n = int(rng.choice([3, 8, 14, 22, 30]))
        ids = int(rng.choice([3, 6, 12]))
        large = int(rng.choice([16384, 16384, 900, 250]))
        lay = _layout(rng, ids)
        out.append((_batch(rng, n, ids, lay), _batch(rng, 14, ids, lay),
                    ids, large))
    return out


def _cases(rng, encodings=ENCODINGS, culls=CULLS, shapes=SHAPES,
           prefills=PREFILLS, k=23, rounds=1):
    """Every (format, cull, shape, starting buffer), each on the next of
    k batches: k is prime to the walk, so a shape, a format and a buffer
    each meet every batch."""
    corpus = _corpus(rng, k)
    j = 0
    for _ in range(rounds):
        for (enc, bits), cull, shape, pre in itertools.product(
                encodings, culls, shapes, prefills):
            batch, early, ids, large = corpus[j % k]
            j += 1
            yield (j, batch, early, ids, large, enc, bits, cull, shape,
                   pre, _toggles(rng))


# ------------------------------------------- a. both roads, every encoding


def test_a_the_same_batches_through_both_roads():
    """Every plane of the G-buffer and every array of the fragment list,
    bit for bit, whichever road filled the small triangles."""
    rng = np.random.default_rng(255)
    cases = {s: 0 for s in SHAPES}
    wrong = {s: {} for s in SHAPES}
    seen = set()
    took = {'loop': 0, 'sweep': 0, 'loop on sweep': 0, 'sweep on loop': 0}
    for (j, batch, early, ids, large, enc, bits, cull, shape, pre,
         tog) in _cases(rng, rounds=2):
        g0, kw, fr = _setup(early, ids, enc, bits, shape, pre, tog, salt=j)
        with _watch() as w:
            a = _run(g0, batch, kw, cull, fr, 'loop', large)
        took['loop'] += w['loop']
        took['sweep on loop'] += w['sweep']
        with _watch() as w:
            b = _run(g0, batch, kw, cull, fr, 'sweep', large)
        took['sweep'] += w['sweep']
        took['loop on sweep'] += w['loop']
        cases[shape] += 1
        for k in _differ(a, b):
            wrong[shape][k] = wrong[shape].get(k, 0) + 1
        for t in tog:
            seen.update({(shape, t), (enc, t), (pre, t), (cull, t)})
        seen.update({(shape, enc, bits), (shape, pre), (shape, cull),
                     (enc, bits, pre), (enc, bits, cull)})
    for shape in SHAPES:
        check(f'{shape}: the loop and the sweep leave the same bits in '
              f'every plane and fragment list, over {cases[shape]} fills',
              cases[shape] > 0 and not wrong[shape],
              ', '.join(f'{k} on {v}' for k, v in sorted(
                  wrong[shape].items())))
    check('each fill took the road it was asked to take: the loop where '
          'the loop was asked, the sweep where the sweep was',
          took['loop'] > 0 and took['sweep'] > 0
          and took['loop on sweep'] == 0 and took['sweep on loop'] == 0,
          str(took))
    want = set()
    for t in TOGGLES:
        want.update((s, t) for s in SHAPES)
        want.update((e, t) for e, _b in ENCODINGS)
        want.update((p, t) for p in PREFILLS)
        want.update((c, t) for c in CULLS)
    for s in SHAPES:
        want.update((s, e, b) for e, b in ENCODINGS)
        want.update((s, p) for p in PREFILLS)
        want.update((s, c) for c in CULLS)
    for e, b in ENCODINGS:
        want.update((e, b, p) for p in PREFILLS)
        want.update((e, b, c) for c in CULLS)
    check('the fills covered every shape under every depth format, cull '
          'mode and starting buffer, and every one of those with and '
          'without the coverage plane, affine weights, jitter and a '
          'triangle map', want <= seen,
          f'{len(want - seen)} of {len(want)} pairs missing')


def test_a2_a_key_no_float32_holds():
    """The Painter's key is cast to float32 and offset in float32 on
    both roads. `fill`'s own statement adds in float64 and casts the
    sum: the same float for a float32 key and an offset float32 holds
    (every caller's), another float for other pairs -- so this pair is
    the one that shows which statement the loop runs."""
    rng = np.random.default_rng(93)
    keys = rng.uniform(-1.0, 1.0, 2100)                 # float64
    zo = 1e-4                                           # no float32 holds it
    told = np.float32(keys + zo) != (keys.astype(np.float32) + zo)
    told = int(told.sum())
    bad = n = 0
    for trial in range(6):
        batch = _batch(rng, 18, 30)
        for bits in (16, 24, 32):
            for write in (True, False):
                g0 = CR.GBuffer(W, H)
                kw = dict(depth_bits=bits, flat_depth=keys, z_offset=zo,
                          depth_write=write)
                a = _run(g0, batch, kw, 'NONE', not write, 'loop')
                b = _run(g0, batch, kw, 'NONE', not write, 'sweep')
                n += 1
                bad += bool(_differ(a, b))
    check('a float64 key table and an offset no float32 holds: the same '
          f'bits through both roads over {n} fills', bad == 0 and n > 0,
          f'{bad} differ')
    check('(and that pair tells the two statements apart: adding in '
          'float64 lands on another float for some of the keys)',
          told > 0, f'{told} of {keys.size}')


def test_a3_einsum_is_row_for_row():
    """Both roads combine a fragment's weights with one einsum statement
    over however many fragments are in hand: a slice of a bucket, or one
    triangle's. The result of a row must not depend on its neighbours."""
    rng = np.random.default_rng(7)
    P = rng.standard_normal((4099, 3)).astype(np.float32)
    B = rng.random((4099, 3, 3)).astype(np.float32)
    B[::7] = np.eye(3, dtype=np.float32)
    whole = np.einsum('nk,nkc->nc', P, B)
    bad = 0
    for step in (1, 2, 3, 5, 17, 256):
        parts = [np.einsum('nk,nkc->nc', P[i:i + step],
                           np.ascontiguousarray(B[i:i + step]))
                 for i in range(0, min(P.shape[0], 40 * step), step)]
        got = np.concatenate(parts)
        bad += not MX.same_floats(got, whole[:got.shape[0]])
    one = np.repeat(B[3][None, :, :], P.shape[0], axis=0)
    rows = np.einsum('nk,nkc->nc', P, one)
    alone = np.concatenate([np.einsum('nk,nkc->nc', P[i:i + 1], one[:1])
                            for i in range(64)])
    check('einsum over a slice is einsum over the whole, row for row (1, '
          '2, 3, 5, 17 and 256 rows at a time; one triangle\'s weights '
          'repeated)', bad == 0 and MX.same_floats(alone, rows[:64]),
          f'{bad} slicings differ')


# ---------------------------------------------- b. the law, written twice


def _box(sx, sy, e):
    """An emitted triangle's pixel box, as integers."""
    x0 = max(int(np.floor(sx[e].min())), 0)
    x1 = min(int(np.ceil(sx[e].max())), W - 1)
    y0 = max(int(np.floor(sy[e].min())), 0)
    y1 = min(int(np.ceil(sy[e].max())), H - 1)
    return x1 - x0 + 1, y1 - y0 + 1


def _class(span):
    """The power of two a span is rounded up to."""
    return 1 << (max(int(span), 1) - 1).bit_length()


def _alone(g0, batch, e, kw, cull, small, collect):
    """Triangle e's own fragments: a fill of it ALONE, where there is
    nothing to resolve -- its arithmetic and no more. The big ones by
    `fill`'s statements and the small ones by the batch's, as
    fill_batched fills them."""
    one = tuple(a[e:e + 1] for a in batch)
    g1 = CR.GBuffer(W, H)
    if g0.bary_lin is not None:
        g1.alloc_linear()
    if g0.cvg is not None:
        g1.alloc_cvg()
    kw1 = {k: v for k, v in kw.items()
           if k not in ('depth_write', 'depth_test')}
    with np.errstate(all='ignore'):
        if collect:
            fl = CR.FragmentList()
            CR.fill(g1, *one, cull=cull, frags=fl, depth_write=False,
                    depth_test=False, as_batch=small, **kw1)
            return fl.finish()
        CR.fill(g1, *one, cull=cull, as_batch=small, **kw1)
    py, px = np.nonzero(g1.tri != CR.EMPTY)
    out = {'py': py, 'px': px}
    for k in ('tri', 'bary', 'depth', 'zndc', 'front', 'bary_lin', 'zkey',
              'cvg'):
        v = getattr(g1, k)
        if v is not None:
            out[k] = v[py, px]
    return out


def _law(g0, batch, kw, cull, has_frags, large):
    """THE BATCH LAW of fill_batched's docstring, pixel by pixel."""
    sx, sy = batch[0], batch[1]
    n = sx.shape[0]
    boxes = [_box(sx, sy, e) for e in range(n)]
    bigs = [e for e in range(n) if boxes[e][0] * boxes[e][1] > large]
    smalls = sorted((e for e in range(n)
                     if boxes[e][0] * boxes[e][1] <= large),
                    key=lambda e: (_class(boxes[e][0]), _class(boxes[e][1]),
                                   e))
    out = _clone(g0)
    enc_on = str(kw['opts'].enc) != 'LINEAR'
    if enc_on:
        out.alloc_zkey()
    if has_frags:
        # a collection: the candidates, step 1's and then step 2's, each
        # in its order; the buffer is never written
        got = [[] for _ in range(6)]
        for e in bigs + smalls:
            px, py, tri, zz, bary, front = _alone(
                g0, batch, e, kw, cull, e in smalls, True)
            keep = np.ones(px.size, bool)
            if kw.get('depth_test', True):
                keep = zz < CR.abuf_depth_limit(out.depth[py, px])
            for lst, a in zip(got, (px, py, tri, zz, bary, front)):
                lst.append(a[keep])
        fl = CR.FragmentList()
        for i in range(len(got[0])):
            fl.add(got[0][i], got[1][i], got[2][i], got[3][i], got[4][i],
                   got[5][i])
        return _planes(out, fl)

    def put(f, i, y, x):
        out.depth[y, x] = f['depth'][i]
        out.zndc[y, x] = f['zndc'][i]
        out.tri[y, x] = f['tri'][i]
        out.bary[y, x] = f['bary'][i]
        out.front[y, x] = f['front'][i]
        for k in ('bary_lin', 'zkey', 'cvg'):
            if k in f:
                getattr(out, k)[y, x] = f[k][i]

    held_plane = out.zkey if enc_on else out.depth
    # 1. the big triangles, in submission order, by the named tie rule
    for e in bigs:
        f = _alone(g0, batch, e, kw, cull, False, False)
        cmp_f = f['zkey'] if enc_on else f['depth']
        for i in range(f['py'].size):
            y, x = int(f['py'][i]), int(f['px'][i])
            if cmp_f[i] < held_plane[y, x] or (
                    cmp_f[i] == held_plane[y, x]
                    and f['tri'][i] < out.tri[y, x]):
                put(f, i, y, x)
    # 2. the small ones, ONE BATCH against the buffer as step 1 left it
    before = held_plane.copy()
    held = {}
    for e in smalls:
        f = _alone(g0, batch, e, kw, cull, True, False)
        cmp_f = f['zkey'] if enc_on else f['depth']
        for i in range(f['py'].size):
            y, x = int(f['py'][i]), int(f['px'][i])
            if not cmp_f[i] < before[y, x]:
                continue                 # not STRICTLY nearer: no candidate
            mine = (float(cmp_f[i]), int(f['tri'][i]))
            h = held.get((y, x))
            if h is None or mine < h[0]:     # nearest, then lowest id;
                held[(y, x)] = (mine, f, i)  # level in both: the earlier
    for (y, x), (_k, f, i) in held.items():
        put(f, i, y, x)
    return _planes(out)


def test_b_both_roads_are_the_batch_law():
    """The law is stated once in `fill_batched` and worked out here by
    other means: one triangle at a time into an empty buffer for its
    fragments, then a dictionary of who holds each pixel."""
    rng = np.random.default_rng(1993)
    n = 0
    wrong = {'loop': {}, 'sweep': {}}
    tied = [0, 0]
    for (j, batch, early, ids, large, enc, bits, cull, shape, pre,
         tog) in _cases(
            rng, encodings=[('LINEAR', 16), ('LINEAR', 32),
                            ('N64_FLOAT18', 24), ('W_FIXED', 16)],
            culls=('NONE', 'BACK'), k=11):
        g0, kw, fr = _setup(early, ids, enc, bits, shape, pre, tog, salt=j)
        with _road(None, large):
            want = _law(g0, batch, kw, cull, fr, large)
        n += 1
        for which in ('loop', 'sweep'):
            got = _run(g0, batch, kw, cull, fr, which, large)
            for k in _differ(got, want):
                wrong[which][k] = wrong[which].get(k, 0) + 1
        if not fr and pre == 'an earlier call, higher ids':
            # the same batch by `fill`'s law instead: where the two
            # pictures part, a tie against the buffer was settled
            g = _clone(g0)
            with np.errstate(all='ignore'):
                CR.fill(g, *batch, cull=cull, **kw)
            tied[0] += 1
            tied[1] += bool(_differ(_planes(g), want))
    for which in ('loop', 'sweep'):
        check(f'the {which} is the law written out pixel by pixel, in '
              f'every plane and fragment list, over {n} fills',
              n > 0 and not wrong[which],
              ', '.join(f'{k} on {v}' for k, v in sorted(
                  wrong[which].items())))
    check('(the fills had ties to settle: over an earlier call\'s '
          'triangles of higher ids, `fill`\'s own law draws another '
          'picture on most)', tied[1] * 2 > tied[0] > 0,
          f'on {tied[1]} of {tied[0]}')


# -------------------------------------------- c. a count picks nothing


def _left(res, edge):
    """A result's pixels left of a column: the planes cropped, the
    fragment list filtered in its order."""
    out = {}
    keep = None
    if 'fragment px' in res:
        keep = res['fragment px'] < edge
    for k, v in res.items():
        out[k] = v[keep] if k.startswith('fragment') else v[:, :edge]
    return out


def test_c1_triangles_elsewhere_change_no_pixel():
    """A batch of fewer than BATCH_MIN_TRIS small triangles is looped;
    the same batch beside thirty more, in another part of the screen, is
    swept. The pixels under the batch are the same pixels."""
    rng = np.random.default_rng(24)
    edge = W // 2
    bad = {}
    n = 0
    roads = {'alone': [0, 0], 'beside': [0, 0]}
    for trial in range(4):
        ids = (3, 6, 12, 6)[trial]
        lay = _layout(rng, ids, -4.0, edge - 2.0)
        mine = _batch(rng, 11, ids, lay, exts=(1.5, 4.0, 9.0))
        more = _batch(rng, 30, ids, _layout(rng, ids, edge + 2.0, W + 4.0),
                      exts=(1.5, 4.0, 9.0))
        early = _batch(rng, 14, ids, (lay[0], lay[1], -4.0, W + 4.0))
        # interleaved, so that the batch's triangles are not a prefix
        order = rng.permutation(41)
        both = tuple(np.concatenate([a, b])[order]
                     for a, b in zip(mine, more))
        mine = tuple(a[np.sort(np.nonzero(order < 11)[0])] for a in both)
        for (enc, bits), shape, pre in itertools.product(
                [('LINEAR', 16), ('LINEAR', 32), ('GC_13E3', 24),
                 ('VOODOO_W16', 16)], SHAPES, PREFILLS):
            tog = _toggles(rng)
            g0, kw, fr = _setup(early, ids, enc, bits, shape, pre, tog,
                                salt=trial)
            with _watch() as w:
                a = _run(g0, mine, kw, 'NONE', fr, None)
            roads['alone'][0] += w['loop']
            roads['alone'][1] += w['sweep']
            with _watch() as w:
                b = _run(g0, both, kw, 'NONE', fr, None)
            roads['beside'][0] += w['loop']
            roads['beside'][1] += w['sweep']
            n += 1
            for k in _differ(_left(a, edge), _left(b, edge)):
                bad[(shape, k)] = bad.get((shape, k), 0) + 1
    check('eleven small triangles alone and beside thirty more elsewhere '
          f'on screen: the same bits under them, over {n} fills of every '
          'shape', n > 0 and not bad,
          ', '.join(f'{s}: {k} on {v}' for (s, k), v in sorted(
              bad.items())))
    check('(alone they were looped and beside the others swept, at the '
          'shipped count)', roads['alone'][0] > 0 and roads['alone'][1] == 0
          and roads['beside'][0] == 0 and roads['beside'][1] > 0,
          str(roads))


def _decal_mesh(pad):
    """NDC geometry, the identity for a camera: a small decal lying ON a
    floor (two triangles each, the decal's ids the LOWER), and `pad`
    slivers in the right-hand quarter of the screen."""
    def quad(x0, y0, x1, y1, z):
        return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z],
                         [x0, y1, z]], np.float32)

    verts = [quad(-0.55, -0.30, -0.25, 0.20, 0.25),       # the decal
             quad(-0.95, -0.90, 0.40, 0.90, 0.25)]        # the floor
    tris = [np.array([[0, 1, 2], [0, 2, 3]]),
            np.array([[4, 5, 6], [4, 6, 7]])]
    for i in range(pad):
        x = 0.55 + 0.4 * (i % 6) / 6.0
        y = -0.8 + 1.5 * (i // 6) / 10.0
        verts.append(np.array([[x, y, 0.1], [x + 0.03, y, 0.1],
                               [x, y + 0.05, 0.1]], np.float32))
        tris.append(np.array([[8 + 3 * i, 9 + 3 * i, 10 + 3 * i]]))
    return (np.concatenate(verts).astype(np.float32),
            np.concatenate(tris).astype(np.int32))


def test_c2_a_twenty_fourth_triangle_changes_nothing_under_a_decal():
    """Two counts chose, until 1.93.0. `rasterize` sent a call of fewer
    than BATCH_MIN_TRIS triangles to `fill`, and `fill_batched` sent
    fewer than BATCH_MIN_TRIS SMALL ones to `fill` too: there the
    decal's lower ids took every tie from the floor. One triangle more
    and the sweep drew the same four, where the floor kept it. The decal
    and the floor are 4 triangles, 2 of them small: 19 slivers elsewhere
    make a call of 23, 20 a call of 24 with 22 small, 22 a call with 24
    small."""
    w, h = 320, 200
    eye = np.eye(4, dtype=np.float32)
    edge = int(w * 0.72)
    pads = (0, 19, 20, 21, 22, 60)
    res = {}
    roads = {}
    for pad in pads:
        verts, tris = _decal_mesh(pad)
        for bits in (16, 24, 32):
            g = CR.GBuffer(w, h)
            with _watch() as seen:
                CR.rasterize(verts, tris, eye, w, h, gbuf=g, depth_bits=bits)
            res[(pad, bits)] = _left(_planes(g), edge)
            roads[pad] = dict(seen)
    bad = [(pad, bits) for pad in pads[1:] for bits in (16, 24, 32)
           if _differ(res[(pad, bits)], res[(0, bits)])]
    check('a decal on a floor, alone (4 triangles) and in a scene of 23, '
          '24, 25, 26 and 64: the same bits under it at 16, 24 and 32 '
          'bits', not bad, f'differs at {bad}')
    check('(up to 25 triangles the small ones were looped, from 26 '
          'swept: the pictures above crossed both of the old lines)',
          all(roads[p]['loop'] > 0 and roads[p]['sweep'] == 0
              for p in (0, 19, 20, 21))
          and all(roads[p]['loop'] == 0 and roads[p]['sweep'] > 0
                  for p in (22, 60)), str(roads))
    tri = res[(0, 16)]['tri']
    under = (tri == 0) | (tri == 1)
    floor = (tri == 2) | (tri == 3)
    check('and the law says who: the floor was in the buffer first (its '
          'triangles are big) and the decal is not strictly nearer, so '
          'no pixel is the decal\'s', not under.any() and floor.sum() > 9000,
          f'{int(under.sum())} decal px, {int(floor.sum())} floor px')
    verts, tris = _decal_mesh(0)
    g = CR.GBuffer(w, h)
    CR.rasterize(verts, tris, eye, w, h, gbuf=g, depth_bits=16,
                 batched=False)
    seq = _left(_planes(g), edge)['tri']
    n_seq = int(((seq == 0) | (seq == 1)).sum())
    check('(`fill`\'s law, asked for by name, gives those ties to the '
          'decal: the two laws do differ on this scene)', n_seq > 1000,
          f'{n_seq} decal px')
    flips = {}
    with _habit("rasterize's count"), _habit("fill's rule"):
        for pad in pads:
            verts, tris = _decal_mesh(pad)
            g = CR.GBuffer(w, h)
            CR.rasterize(verts, tris, eye, w, h, gbuf=g, depth_bits=16)
            tri = _left(_planes(g), edge)['tri']
            flips[pad] = int(((tri == 0) | (tri == 1)).sum())
    check('(and with both old counts put back the picture hangs on them: '
          'the decal up to 25 triangles, the floor from 26)',
          all(flips[p] == n_seq for p in (0, 19, 20, 21))
          and flips[22] == 0 and flips[60] == 0, str(flips))


# ------------------------------------------------ d. a band is the frame


def _demo(w, h, bits=16):
    """The demo scene's camera over a floor, a decal lying on it and two
    boxes: the mesh, the view-projection and a Painter's key."""
    st = base_settings(w, h)
    st.depth_precision = bits
    sc = demo_scene(st, with_texture=False)
    v, n_, uv, t, _m, _o = plane(z=0.0, size=2.6, mat=2, obj=2)
    v = v.copy()
    v[:, 0] += 0.4
    v[:, 1] -= 1.1
    sc.mesh = _mesh_concat([(v, n_, uv, t, 2, 2),
                            plane(z=0.0, size=11.0, mat=0, obj=0),
                            cube(centre=(0.6, -0.4, 0.75), size=1.5,
                                 mat=2, obj=2),
                            cube(centre=(-1.5, 0.8, 0.4), size=0.8,
                                 mat=1, obj=1)])
    _view, _proj, vp, eye = R.camera_matrices(sc.camera, w, h)
    view = np.linalg.inv(np.asarray(sc.camera.matrix_world, np.float32))
    key = R.polygon_depths(sc.mesh, view, eye, 'CENTROID')
    return sc.mesh, vp, key


def test_d_a_band_is_the_frames_own_rows():
    """A worker rasterises its band with the triangles that reach it,
    and a render region its box: fewer triangles than the frame, and
    until 1.93.0 another road for them where the count fell under a
    line. The rows of a band are the frame's rows."""
    w, h = 320, 240
    mesh, vp, key = _demo(w, h)
    bad = {}
    n = 0
    whole_roads = []
    band_roads = set()
    for name, kw in (
            ('z-buffer', dict(depth_bits=16)),
            ("Painter's", dict(depth_bits=16, flat_depth=key)),
            ('A-buffer', dict(depth_bits=16, depth_write=False)),
            ("Painter's A-buffer", dict(depth_bits=16, flat_depth=key,
                                        depth_write=False,
                                        z_offset=ZOFF))):
        fr = 'A-buffer' in name
        whole = CR.GBuffer(w, h)
        wfl = CR.FragmentList() if fr else None
        with _watch() as seen:
            CR.rasterize(mesh.verts, mesh.tris, vp, w, h, gbuf=whole,
                         frags=wfl, **kw)
        whole_roads.append(dict(seen))
        full = _planes(whole, wfl)
        for rows in (8, 30, 60):
            for y0 in range(0, h, rows):
                y1 = min(y0 + rows, h)
                g = CR.GBuffer(w, h)
                fl = CR.FragmentList() if fr else None
                with _watch() as seen:
                    CR.rasterize(mesh.verts, mesh.tris, vp, w, h, gbuf=g,
                                 frags=fl, scissor=(y0, y1), **kw)
                band_roads.add('loop' if seen['loop'] else
                               'sweep' if seen['sweep'] else 'neither')
                band = _planes(g, fl)
                n += 1
                for k in band:
                    if k.startswith('fragment'):
                        a = band[k][(band['fragment py'] >= y0)
                                    & (band['fragment py'] < y1)]
                        b = full[k][(full['fragment py'] >= y0)
                                    & (full['fragment py'] < y1)]
                    else:
                        a, b = band[k][y0:y1], full[k][y0:y1]
                    if not _same(a, b):
                        bad[(name, k)] = bad.get((name, k), 0) + 1
    check(f'bands of 8, 30 and 60 rows, {n} of them: each band\'s rows '
          'are the whole frame\'s rows, bit for bit, in every plane and '
          'fragment list (z-buffer, Painter\'s, and the A-buffer of '
          'each)', n > 0 and not bad,
          ', '.join(f'{s}: {k} on {v}' for (s, k), v in sorted(
              bad.items())))
    check('(the frame\'s 26 small triangles were swept and its bands, '
          'with fewer, looped: the rows above were filled by both roads)',
          all(r['sweep'] > 0 and r['loop'] == 0 for r in whole_roads)
          and 'loop' in band_roads and 'sweep' not in band_roads,
          f'{whole_roads} {sorted(band_roads)}')


# ---------------------------------------------- e. the corpus can tell


@contextlib.contextmanager
def _habit(which):
    """One of the old roads' habits, put back: three of the loop's, for
    the loop road only, and the count `rasterize` chose `fill` by."""
    real_fill, real_classes = CR.fill, CR._size_classes

    def no_key(*a, **k):
        if k.get('as_batch'):
            k['flat_depth'] = None
        return real_fill(*a, **k)

    def fills_rule(*a, **k):
        k.pop('as_batch', None)
        return real_fill(*a, **k)

    def one_class(span):
        return np.ones(np.asarray(span).shape, np.int64)

    def under_24(gbuf, sx, *a, **k):
        # `rasterize` as it chose until 1.93.0: a call of fewer than
        # BATCH_MIN_TRIS triangles is `fill`'s, whole
        if sx.shape[0] < CR.BATCH_MIN_TRIS:
            k.pop('max_batch_px', None)
            return real_fill(gbuf, sx, *a, **k)
        return real_batched(gbuf, sx, *a, **k)

    real_batched = CR.fill_batched
    try:
        if which == 'no key':
            CR.fill = no_key
        elif which == "fill's rule":
            CR.fill = fills_rule
        elif which == 'submission order':
            CR._size_classes = one_class
        elif which == "rasterize's count":
            CR.fill_batched = under_24
        yield
    finally:
        CR.fill, CR._size_classes = real_fill, real_classes
        CR.fill_batched = real_batched


HABITS = ('no key', "fill's rule", 'submission order')
#: the planes a fragment's weights are written to. "fill's rule" is put
#: back by running `fill` as it stands, which also combines the weights
#: with three products where the batch uses einsum -- the same bits on a
#: build that does not fuse a product into a sum, not promised on one
#: that does. What that habit is asked about is who holds a pixel and at
#: what depth, so its comparison leaves the weights out
WEIGHTS = ('bary', 'bary_lin', 'fragment bary')
WRITTEN = ('opaque', "Painter's", 'punch-through')
COLLECTED = ('A-buffer', 'A-buffer, no depth test',
             "Painter's A-buffer with a Z Offset")


def test_e_each_old_habit_put_back_fails():
    """The comparison of section a is only worth what it can catch. The
    loop of 1.92.0 is put back one habit at a time -- no Painter's key,
    `fill`'s tie rule against the buffer, submission order -- and each
    must leave another picture on the fills it touches, and on those
    alone."""
    rng = np.random.default_rng(255)
    caught = {h: {} for h in HABITS}
    cases = {}
    encs = [('LINEAR', 16), ('GC_14E2', 24), ('W_FIXED', 16)]
    for (j, batch, early, ids, large, enc, bits, cull, shape, pre,
         tog) in _cases(rng, encodings=encs, culls=('NONE',), rounds=3):
        g0, kw, fr = _setup(early, ids, enc, bits, shape, pre, tog, salt=j)
        b = _run(g0, batch, kw, cull, fr, 'sweep', large)
        k = (shape, pre, enc)
        cases[k] = cases.get(k, 0) + 1
        for habit in HABITS:
            with _habit(habit):
                a = _run(g0, batch, kw, cull, fr, 'loop', large)
            skip = WEIGHTS if habit == "fill's rule" else ()
            caught[habit][k] = caught[habit].get(k, 0) + bool(
                _differ(a, b, skip))

    def tally(habit, shapes, prefills=PREFILLS, enc=None):
        keys = [(s, p, e) for s in shapes for p in prefills
                for e, _b in encs if enc is None or e in enc]
        return (sum(caught[habit][k] for k in keys),
                sum(cases[k] for k in keys))

    painted = ("Painter's", "Painter's A-buffer with a Z Offset")
    z_coded = ('LINEAR', 'GC_14E2')
    got, of = tally('no key', painted, enc=z_coded)
    check('a loop that is not handed the Painter\'s key is caught on '
          'nearly every Painter\'s fill, written or collected, whose '
          'depth code reads z', got * 10 >= of * 9 > 0, f'{got} of {of}')
    got, of = tally('no key', [s for s in SHAPES if s not in painted])
    got2, of2 = tally('no key', painted, enc=('W_FIXED',))
    check('(and on no other fill: the key is all that habit changes, '
          'and a code that reads w never reads it)',
          got == 0 and of > 0 and got2 == 0 and of2 > 0,
          f'{got} of {of}, {got2} of {of2}')
    got, of = tally("fill's rule", WRITTEN,
                    ('an earlier call, higher ids',))
    check('a loop that settles a tie against the buffer by `fill`\'s rule '
          'is caught on most written fills over an earlier call\'s '
          'triangles of higher ids', got * 2 > of > 0, f'{got} of {of}')
    got, of = tally("fill's rule", COLLECTED)
    check('(and on no collection: nothing is written there to tie with)',
          got == 0 and of > 0, f'{got} of {of}')
    got, of = tally('submission order', COLLECTED)
    check('a loop that takes its triangles in submission order is caught '
          'on most collections (the fragment list is in another order)',
          got * 2 > of > 0, f'{got} of {of}')
    got, of = tally('submission order', WRITTEN)
    check('and on written fills where two pieces of one polygon are '
          'level in depth and id (another piece\'s weights win the '
          'pixel)', got * 10 > of > 0, f'{got} of {of}')


# ------------------------------------- f. another law, asked for by name


def test_f_other_laws_and_single_roads():
    rng = np.random.default_rng(6)
    batch = _batch(rng, 9, 12)
    # a depth write beside an A-buffer, or without a depth test: one road
    n = bad = looped = 0
    for kw in (dict(depth_test=False), dict(frags=True),
               dict(frags=True, depth_test=False)):
        for bits in (16, 32):
            res = {}
            for which in ('loop', 'sweep'):
                g = CR.GBuffer(W, H)
                k2 = dict(kw)
                fl = CR.FragmentList() if k2.pop('frags', False) else None
                with _road(which), _watch() as seen, \
                        np.errstate(all='ignore'):
                    CR.fill_batched(g, *batch, depth_bits=bits, frags=fl,
                                    **k2)
                looped += seen['loop']
                res[which] = _planes(g, fl)
            n += 1
            bad += bool(_differ(res['loop'], res['sweep']))
    check('a depth write beside an A-buffer, or without a depth test, is '
          'swept whatever the count: one road, one picture',
          looped == 0 and bad == 0 and n == 6, f'{looped} looped')
    raised = 0
    for kw in (dict(depth_test=False), dict(frags=CR.FragmentList())):
        try:
            CR.fill(CR.GBuffer(W, H), *batch, as_batch=True, **kw)
        except ValueError:
            raised += 1
    check('`fill(as_batch=True)` refuses those shapes by name instead of '
          'drawing another picture', raised == 2, f'{raised} of 2')
    check('`loop_is_sweep` is that rule: the z-tested write without an '
          'A-buffer, and any call that writes no depth',
          CR.loop_is_sweep(None, True, True)
          and CR.loop_is_sweep(object(), False, True)
          and CR.loop_is_sweep(object(), False, False)
          and CR.loop_is_sweep(None, False, False)
          and not CR.loop_is_sweep(object(), True, True)
          and not CR.loop_is_sweep(None, True, False))
    # the census of overdraw keeps the sequential fill, by its own name
    verts, tris = _decal_mesh(30)
    eye = np.eye(4, dtype=np.float32)
    g = CR.GBuffer(160, 100)
    with _watch() as seen:
        CR.rasterize(verts, tris, eye, 160, 100, gbuf=g,
                     count_overdraw=True)
    check('the census of overdraw is still counted by the sequential '
          'fill (neither road of fill_batched ran, and it counted)',
          seen['loop'] == 0 and seen['sweep'] == 0
          and int(g.overdraw.sum()) > 0, str(seen))


# ---------------------------------------------------------------- g. frames


def _frame(sc, st, band=None):
    """One CPU frame, or one band of it, from cold caches."""
    R.clear_caches()
    R._GBUF_CACHE.clear()
    del MX._EXTENT_MEMO[:]
    s2 = st.copy()
    s2.render_device = 'CPU'
    return np.array(R.render(sc, s2, band=band))


def _banded(sc, st, n):
    """The frame as n worker processes would return it: n bands, joined."""
    h = int(st.resolution_y)
    edges = [int(v) for v in np.linspace(0, h, n + 1)]
    return np.concatenate([_frame(sc, st, band=(edges[i], edges[i + 1]))
                           for i in range(n)], axis=0)


def test_d2_a_frame_in_bands_is_the_frame():
    """core/render.py hands each worker process a band, and a band's
    raster holds the triangles that reach its rows. A decal lies on a
    floor and a ball stands in one corner: the frame's call holds 580
    triangles and is swept; a band without the ball holds 4, which
    `rasterize` gave to `fill` until 1.93.0 -- and `fill` gave the decal
    the ties the sweep gives the floor."""
    from .scenebuild import sphere
    st = base_settings(160, 120)
    st.aa_samples = 4
    st.shadows = False
    st.threads = 1
    sc = demo_scene(st, with_texture=False)
    v, n_, uv, t, _m, _o = plane(z=0.0, size=4.5, mat=2, obj=2)
    v = v.copy()
    v[:, 0] += 0.3
    v[:, 1] -= 1.2
    sc.mesh = _mesh_concat([(v, n_, uv, t, 2, 2),
                            plane(z=0.0, size=11.0, mat=0, obj=0),
                            sphere(centre=(-4.2, 4.5, 0.5), radius=0.5,
                                   segs=24, rings=12, mat=1, obj=1)])
    with _watch() as seen:
        whole = _frame(sc, st)
    bad = {n: int((_banded(sc, st, n) != whole).any(axis=2).sum())
           for n in (2, 4, 8)}
    check('a decal on a floor, a ball in a corner, 4x supersampled: the '
          'frame in 2, 4 and 8 bands is the whole frame, bit for bit',
          not any(bad.values()) and seen['sweep'] > 0,
          ', '.join(f'{n} bands: {v} px' for n, v in bad.items()))
    with _habit("rasterize's count"):
        old = int((_banded(sc, st, 4) != _frame(sc, st)).any(axis=2).sum())
    check('(with the count `rasterize` chose by put back, the bands are '
          'another picture: the frame 1.92.0 drew with worker processes)',
          old > 500, f'{old} px of {whole.shape[0] * whole.shape[1]}')


def _tiles(n, size):
    """A floor of n x n square tiles."""
    step = size / n
    parts = []
    for i in range(n):
        for j in range(n):
            v, n_, uv, t, _m, _o = plane(z=0.0, size=step, mat=0, obj=0)
            v = v.copy()
            v[:, 0] += -size / 2 + step * (i + 0.5)
            v[:, 1] += -size / 2 + step * (j + 0.5)
            parts.append((v, n_, uv, t, 0, 0))
    return parts


def _scene(st, w, h, decal):
    """Few triangles, large in pixels, as a frame at a high
    supersampling is: more than BATCH_MIN_TRIS in all, fewer than that
    small.

    Painter's: a floor of nine tiles and a box standing half IN it (a
    z-buffer and a polygon key cut the two apart along different lines);
    at 640 x 480 the camera's raster emits 31 triangles, 20 of them
    small -- the call 1.92.0 looped without the key. The decal: two
    triangles lying ON a one-piece floor, their ids the lowest, and a
    box; 16 triangles -- the call 1.92.0 sent to `fill`."""
    sc = demo_scene(st)
    if decal:
        v, n_, uv, t, _m, _o = plane(z=0.0, size=2.6, mat=2, obj=2)
        v = v.copy()
        v[:, 0] += 0.4
        v[:, 1] -= 1.1
        parts = [(v, n_, uv, t, 2, 2),
                 plane(z=0.0, size=11.0, mat=0, obj=0),
                 cube(centre=(-1.5, 0.8, 0.75), size=1.5, mat=1, obj=1)]
    else:
        parts = _tiles(3, 11.0) + [
            cube(centre=(-1.5, 0.8, 0.1), size=1.2, mat=1, obj=1)]
    sc.mesh = _mesh_concat(parts)
    st.resolution_x, st.resolution_y = w, h
    return sc


def test_g_frames_do_not_depend_on_the_road():
    """Whole frames through core/render.py, on the two calls the old
    roads drew another way: the camera's raster is the loop's at the
    shipped count, and the frame is the sweep's frame."""
    for label, kw, decal, (w, h), habit in (
            ("Painter's, a box half in a floor of nine tiles",
             {'depth_sort': 'PAINTERS'}, False, (640, 480), 'no key'),
            ('a decal lying on a floor', {}, True, (320, 240),
             "fill's rule")):
        st = base_settings(w, h)
        for k, v in kw.items():
            setattr(st, k, v)
        st.threads = 1
        st.shadows = False
        sc = _scene(st, w, h, decal)
        frames = {}
        seen = {}
        for which in (None, 'loop', 'sweep'):
            with _road(which), _watch() as watch:
                frames[which] = _frame(sc, st)
            seen[which] = dict(watch)
        same = np.array_equal(frames[None], frames['loop']) \
            and np.array_equal(frames[None], frames['sweep'])
        check(f'{label}: the frame is the same bits by the count\'s own '
              'choice, by the loop and by the sweep', same,
              '' if same else '%d px differ' % int(
                  (frames[None] != frames['sweep']).any(axis=2).sum()))
        check(f'{label}: (the count chose the loop for it, and the sweep '
              'swept when asked)', seen[None]['loop'] > 0
              and seen[None]['sweep'] == 0
              and seen['sweep']['loop'] == 0 and seen['sweep']['sweep'] > 0,
              str(seen))
        with _road(None), _habit(habit):
            old = _frame(sc, st)
        px = int((old != frames[None]).any(axis=2).sum())
        check(f'{label}: (and the old loop\'s habit, put back, draws '
              'another frame)', px > 100, f'{px} px')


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
    print('all R255 road checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
