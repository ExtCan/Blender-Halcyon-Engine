"""R258: the CPU's ray queries split their rays across threads.

A sun's shadow rays (`BVH.occluded`) and the reflection rays
(`BVH.intersect`) were most of a CPU frame on the scenes a user sent in
(a pool with ray-traced shadows and reflections: 13.2 s of a 21 s
profile in the shadow rays, 12.8 s under the reflections). A wave is
big-array NumPy, which releases the interpreter lock, and every ray's
answer is a function of its own candidates only -- any hit at all, or
the order-free (t, triangle id) minimum -- so a query of at least
`SPLIT_FROM` rays now cuts them into one interleaved part per thread.
Measured on the user's three meshes on four cores: 2.5 to 3 times
faster, the same answers bit for bit.

    (A) the same bits, split or not: any-hit and closest-hit, one shared
        direction (the sun's lane) and per-ray directions, a scalar and a
        per-ray tmax, a ray mask, a caster mask, exact ties between
        duplicated triangles (the lowest id wins either way), at two,
        three, four and seven threads
    (A2) (review) no schedule moves an answer: a floor under a coplanar
        decal, its waves cut by a forced WAVE_CHUNK, whole or split two
        and three ways, answers as the uncut query bit for bit (the
        closest-hit prune keeps a box within PRUNE_REL of the best)
    (A3) (review) the parts share the cap: k parts at once hold no more
        pairs than the whole query would
    (A4) (review) a (1, 3) direction for every ray, as occluded has always
        taken, answers at SPLIT_FROM rays and over
    (B) the parts: none below SPLIT_FROM or at one thread; a partition of
        the rays to answer, interleaved; never more parts than the rays
        can fill to half of SPLIT_FROM
    (C) the thread count: one per core but one, at least two, at most 16;
        QUERY_THREADS overrides it
    (D) a worker process pins its queries to one thread before it reads
        a message (Worker Processes already gives every core a process)
    (E) a split query really goes through the pool, once, with its parts
    (F) the shading cuts its chunks big enough for the split to pay (the
        pool scene's 20 threads had cut ~25k-fragment chunks and nothing
        split), the same chunks on every machine (review), the same frame
        bit for bit through the old small chunks and the new big ones;
        fragments with no pixel keep the old chunks

    python -m halcyon.tests.test_r258_bvh_threads
"""
import os
import re
import sys
import traceback

import numpy as np

from . import utf8_console
from ..core import bvh as B

FAILS = []


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


class _Threads:
    """QUERY_THREADS set for a block, put back after."""

    def __init__(self, n):
        self.n = n

    def __enter__(self):
        self.saved = B.QUERY_THREADS
        B.QUERY_THREADS = self.n
        return self

    def __exit__(self, *exc):
        B.QUERY_THREADS = self.saved
        return False


def _scene(seed=3):
    """A bumpy ground grid, a cloud of loose triangles over it, and a
    copy of some of the cloud under higher ids (exact ties)."""
    rng = np.random.default_rng(seed)
    g = 48
    xs, ys = np.meshgrid(np.linspace(-4, 4, g), np.linspace(-4, 4, g))
    zs = 0.15 * np.sin(xs * 2.1) * np.cos(ys * 1.7)
    gv = np.stack([xs, ys, zs], -1).reshape(-1, 3)
    q = np.arange(g * g).reshape(g, g)
    a, b = q[:-1, :-1].ravel(), q[:-1, 1:].ravel()
    c, d = q[1:, :-1].ravel(), q[1:, 1:].ravel()
    gt = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    n_loose = 1500
    centre = rng.uniform([-3.5, -3.5, 0.4], [3.5, 3.5, 2.5], (n_loose, 3))
    lv = (centre[:, None, :]
          + rng.normal(0, 0.18, (n_loose, 3, 3))).reshape(-1, 3)
    lt = len(gv) + np.arange(n_loose * 3).reshape(-1, 3)
    dup = lt[:400]                                   # the same vertices,
    verts = np.concatenate([gv, lv]).astype(np.float32)   # higher ids
    tris = np.concatenate([gt, lt, dup]).astype(np.int32)
    return verts, tris


def _rays(n, seed=5):
    rng = np.random.default_rng(seed)
    org = np.stack([rng.uniform(-3.8, 3.8, n), rng.uniform(-3.8, 3.8, n),
                    rng.uniform(3.0, 4.0, n)], 1).astype(np.float32)
    d = np.stack([rng.normal(0, 0.25, n), rng.normal(0, 0.25, n),
                  -np.ones(n)], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return org, d.astype(np.float32)


def _same(a, b):
    if isinstance(a, tuple):
        return all(np.array_equal(x, y) for x, y in zip(a, b))
    return np.array_equal(a, b)


def test_a_same_bits():
    verts, tris = _scene()
    bvh = B.BVH(verts, tris)
    n = B.SPLIT_FROM + 7001
    org, d = _rays(n)
    # surface points on the ground and the cloud: where shadow rays start
    ids, t, _u, _v = bvh.intersect(org, d, np.float32(1e30))
    check('the closest-hit rays hit something (the scene is in view)',
          int((ids >= 0).sum()) > n // 2, str(int((ids >= 0).sum())))
    first_dup = len(tris) - 400 - 1500       # the copied cloud triangles
    check('exact ties exist: some ray hits a duplicated triangle',
          bool(((ids >= first_dup) & (ids < first_dup + 400)).any()))
    hitp = ids >= 0
    p = np.where(hitp[:, None], org + d * np.where(hitp, t, 0)[:, None],
                 org).astype(np.float32)
    sun = np.array([0.3, -0.2, 0.93], np.float32)
    sun /= np.linalg.norm(sun)
    sorg = (p + sun * 1e-3).astype(np.float32)
    sdir = np.repeat(sun[None], n, 0)
    rng = np.random.default_rng(11)
    tmax_ray = rng.uniform(0.5, 6.0, n).astype(np.float32)
    mask = rng.random(n) < 0.8
    cast = np.random.default_rng(13).random(len(tris)) < 0.7
    # reflection-ish rays: per-ray directions, off the surfaces
    rdir = d.copy()
    rdir[:, 2] = -rdir[:, 2]
    rorg = (p + rdir * 1e-3).astype(np.float32)

    cases = [
        ('any-hit, the sun lane', lambda: bvh.occluded(sorg, sdir,
                                                       np.float32(1e30))),
        ('any-hit, the sun lane, a per-ray tmax',
         lambda: bvh.occluded(sorg, sdir, tmax_ray)),
        ('any-hit, the sun lane, a ray mask and a caster mask',
         lambda: bvh.occluded(sorg, sdir, np.float32(1e30), mask=mask,
                              cast=cast)),
        ('any-hit, per-ray directions', lambda: bvh.occluded(
            rorg, rdir, np.float32(1e30))),
        ('any-hit, per-ray directions, a mask and a per-ray tmax',
         lambda: bvh.occluded(rorg, rdir, tmax_ray, mask=mask)),
        ('closest-hit from the camera (ties included)',
         lambda: bvh.intersect(org, d, np.float32(1e30))),
        ('closest-hit, per-ray directions and tmax',
         lambda: bvh.intersect(rorg, rdir, tmax_ray)),
        ('closest-hit, a ray mask',
         lambda: bvh.intersect(org, d, np.float32(1e30), mask=mask)),
    ]
    with _Threads(1):
        base = [fn() for _name, fn in cases]
    for k in (2, 3, 4, 7):
        with _Threads(k):
            for (name, fn), want in zip(cases, base):
                got = fn()
                check(f'{k} threads: {name}: the same bits', _same(got, want))
    with _Threads(1):
        ids1 = bvh.intersect(org, d, np.float32(1e30))[0]
    dup_lo = len(tris) - 400
    check('a ray on a duplicated triangle answers the lower id, split '
          'or not', not bool((ids1 >= dup_lo).any()))


def _decal_floor(nl=600, seed=7):
    """A floor with a coplanar decal of another tessellation over it and
    clutter above: the review's probe at a test's size -- every downward
    ray meets an exact or a near tie."""
    def grid(nx, lo, hi):
        xs = np.linspace(lo, hi, nx + 1)
        X, Y = np.meshgrid(xs, xs)
        v = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
        q = np.arange((nx + 1) ** 2).reshape(nx + 1, nx + 1)
        a, b = q[:-1, :-1].ravel(), q[:-1, 1:].ravel()
        c, e = q[1:, :-1].ravel(), q[1:, 1:].ravel()
        return v, np.concatenate([np.stack([a, b, e], 1),
                                  np.stack([a, e, c], 1)])

    rng = np.random.default_rng(seed)
    va, ta = grid(30, -8.0, 8.0)
    vb, tb = grid(23, -8.05, 7.95)
    cen = rng.uniform([-7.5, -7.5, 0.4], [7.5, 7.5, 3.0], (nl, 3))
    lv = (cen[:, None, :] + rng.normal(0, 0.2, (nl, 3, 3))).reshape(-1, 3)
    verts = np.concatenate([va, vb, lv]).astype(np.float32)
    tris = np.concatenate([ta, tb + len(va),
                           len(va) + len(vb)
                           + np.arange(nl * 3).reshape(-1, 3)]
                          ).astype(np.int32)
    return verts, tris, len(ta)


def test_a2_no_schedule_moves_an_answer():
    """(review) The cap on a wave (WAVE_CHUNK) cuts the frontier where
    the other rays of the wave put it, and the closest-hit prune read the
    best hit found so far: a box holding a tie or a near-tie could compute
    its entry a hair past that best and be pruned, or not, by the
    schedule. 244 of 262,144 rays answered the other triangle of a floor
    and its decal split three ways than whole. Pinned here at a test's
    size with the cap forced small, which makes every wave cut."""
    verts, tris, n_floor = _decal_floor()
    bvh = B.BVH(verts, tris)
    rng = np.random.default_rng(3)
    n = B.SPLIT_FROM + 3001
    org = np.stack([rng.uniform(-7, 7, n), rng.uniform(-7, 7, n),
                    rng.uniform(3.5, 4.5, n)], 1).astype(np.float32)
    d = np.stack([rng.normal(0, 0.7, n), rng.normal(0, 0.7, n),
                  -np.ones(n)], 1)
    d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
    saved = B.WAVE_CHUNK
    try:
        B.WAVE_CHUNK = 10 ** 9
        with _Threads(1):
            whole = bvh.intersect(org, d, np.float32(1e30))
        floor_hits = int(((whole[0] >= 0) & (whole[0] < n_floor)).sum())
        check('(vacuity) the rays find the floor and the decal',
              floor_hits > 1000
              and int((whole[0] >= n_floor).sum()) > 1000, str(floor_hits))
        for cap in (60000, 5000):
            B.WAVE_CHUNK = cap
            for k in (1, 2, 3):
                with _Threads(k):
                    got = bvh.intersect(org, d, np.float32(1e30))
                check(f'WAVE_CHUNK {cap}, {k} thread(s): the uncut '
                      'answer, bit for bit', _same(got, whole),
                      f'{int((got[0] != whole[0]).sum())} ids apart')
    finally:
        B.WAVE_CHUNK = saved


def test_a3_the_split_shares_the_cap():
    """(review) the parts run at once, each with a cap of its own: the
    split held up to k x WAVE_CHUNK pairs (650 MB three ways against
    495 MB whole). Each part's waves now hold WAVE_CHUNK / k."""
    verts, tris, _nf = _decal_floor()
    bvh = B.BVH(verts, tris)
    rng = np.random.default_rng(5)
    n = 2 * B.SPLIT_FROM
    org = np.stack([rng.uniform(-7, 7, n), rng.uniform(-7, 7, n),
                    rng.uniform(3.5, 4.5, n)], 1).astype(np.float32)
    d = np.stack([rng.normal(0, 0.7, n), rng.normal(0, 0.7, n),
                  -np.ones(n)], 1)
    d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
    widths = []
    real = B.BVH._slab_cols

    def spy(self, *a):
        widths.append(int(a[-1].size))
        return real(self, *a)

    saved = B.WAVE_CHUNK
    B.BVH._slab_cols = spy
    try:
        B.WAVE_CHUNK = 30000
        with _Threads(3):
            parts = B._ray_parts(np.arange(n))
            check('three parts share the cap',
                  parts is not None and len(parts) == 3
                  and B._part_cap(parts) == 10000)
            widths.clear()
            bvh.intersect(org, d, np.float32(1e30))
            w_int = max(widths)
            widths.clear()
            bvh.occluded(org, d, np.float32(1e30))
            w_occ = max(widths)
        check('no part\'s wave holds more than its share (closest-hit, '
              'any-hit)', w_int <= 10000 and w_occ <= 10000,
              f'{w_int} {w_occ}')
        with _Threads(1):
            widths.clear()
            bvh.intersect(org, d, np.float32(1e30))
        check('(vacuity) the whole query fills the cap',
              max(widths) == 30000, str(max(widths)))
    finally:
        B.BVH._slab_cols = real
        B.WAVE_CHUNK = saved


def test_a4_one_direction_for_all():
    """(review) `occluded` has always taken a (1, 3) direction for every
    ray (the uniform lane reads d[0]); the split gathered d[idx] and
    raised at SPLIT_FROM rays. The split takes per-ray tables only."""
    verts, tris, _nf = _decal_floor()
    bvh = B.BVH(verts, tris)
    rng = np.random.default_rng(9)
    n = B.SPLIT_FROM + 500
    org = np.stack([rng.uniform(-7, 7, n), rng.uniform(-7, 7, n),
                    rng.uniform(0.1, 0.3, n)], 1).astype(np.float32)
    one = np.array([[0.0, 0.0, 1.0]], np.float32)
    with _Threads(1):
        want = bvh.occluded(org, np.repeat(one, n, 0), np.float32(10.0))
    with _Threads(3):
        try:
            got = bvh.occluded(org, one, np.float32(10.0))
            ok = np.array_equal(got, want)
            why = f'{int(got.sum())} hits'
        except Exception as exc:                                # noqa: BLE001
            ok, why = False, repr(exc)
    check('a (1, 3) direction at SPLIT_FROM rays and over: answered, the '
          'same as the full table', ok and int(want.sum()) > 0, why)


def test_b_parts():
    with _Threads(4):
        check('below SPLIT_FROM: no parts',
              B._ray_parts(np.arange(B.SPLIT_FROM - 1)) is None)
        act = np.sort(np.random.default_rng(2).choice(
            10 * B.SPLIT_FROM, 3 * B.SPLIT_FROM, replace=False))
        parts = B._ray_parts(act)
        check('at SPLIT_FROM and over: one part per thread',
              parts is not None and len(parts) == 4,
              str(None if parts is None else len(parts)))
        allp = np.concatenate(parts)
        check('the parts are a partition of the rays to answer',
              allp.size == act.size
              and np.array_equal(np.sort(allp), act))
        check('the parts interleave (every k-th ray)',
              all(np.array_equal(p, act[i::4]) for i, p in enumerate(parts)))
        few = B._ray_parts(np.arange(B.SPLIT_FROM))
        check('a query just at SPLIT_FROM fills at most two parts',
              few is not None and len(few) == 2,
              str(None if few is None else len(few)))
    with _Threads(1):
        check('one thread: no parts',
              B._ray_parts(np.arange(4 * B.SPLIT_FROM)) is None)


def test_c_thread_count():
    with _Threads(None):
        try:
            cores = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cores = os.cpu_count() or 1
        want = max(cores - 1, 2) if cores > 1 else 1
        check('by default: one per core but one, at least two',
              B.query_threads() == min(want, 16),
              f'{B.query_threads()} on {cores} cores')
    with _Threads(64):
        check('at most 16', B.query_threads() == 16)
    with _Threads(3):
        check('QUERY_THREADS overrides the default', B.query_threads() == 3)
    with _Threads(0):
        check('0 or less means one', B.query_threads() == 1)


def test_d_worker_pins_one_thread():
    from ..core import worker
    src = open(worker.__file__, encoding='utf-8').read()
    body = src[src.index('def main():'):]
    pin = re.search(r'_bvh\.QUERY_THREADS\s*=\s*1', body)
    loop = body.find('while True:')
    check('a worker process sets QUERY_THREADS to 1',
          pin is not None)
    check('...before it reads its first message',
          pin is not None and 0 <= pin.start() < loop)


def test_e_pool_is_used():
    verts, tris = _scene(seed=8)
    bvh = B.BVH(verts, tris)
    org, d = _rays(B.SPLIT_FROM * 2, seed=9)
    calls = []
    real = B._map_parts

    def spy(fn, parts):
        calls.append(len(parts))
        return real(fn, parts)

    B._map_parts = spy
    try:
        with _Threads(3):
            bvh.occluded(org, d, np.float32(1e30))
            bvh.intersect(org, d, np.float32(1e30))
            small = _rays(1000, seed=10)
            bvh.occluded(small[0], small[1], np.float32(1e30))
            bvh.intersect(small[0], small[1], np.float32(1e30))
    finally:
        B._map_parts = real
    check('each large query goes through the pool once, in three parts; '
          'small ones never', calls == [3, 3], str(calls))


def test_f_shading_chunks_feed_the_split():
    """(F) the shading's chunks are cut big enough for the split.

    The first build split nothing in a real F12 of the field's pool
    scene: it asks for 20 threads, `_shade_chunked` cut n / 80 fragments
    (~25k), and every query stayed under SPLIT_FROM -- 56.9 s with the
    split, 58.3 s without. Below ~16k rays a part the split is SLOWER
    than one thread (the interpreter lock), so the chunk, not the split,
    had to move. A chunk whose fragments carry their pixels draws no
    random stream (soft shadows, AO, blurred reflections and traced hits
    hash the pixel), so its bounds cannot move a pixel: the same frame,
    bit for bit, through the old small chunks and the new big ones.
    Fragments with no pixel (vertex and face corners) keep the old
    chunks -- they do draw the chunk's stream."""
    from ..core import raster
    from ..core import render as R
    from ..core.settings import RenderSettings
    from .scenebuild import demo_scene

    class _Job:
        bvh = None

    jb = _Job()
    check('no tree: no say', R._ray_chunk(jb, 10 ** 6) == 0)
    jb.bvh = object()
    seen = set()
    for k in (1, 3, 7, 16):
        with _Threads(k):
            seen.add((R._ray_chunk(jb, 10 ** 6), R._ray_chunk(jb, 200000),
                      R._ray_chunk(jb, 1000)))
    # (review) a rule that read the core count moved the chunk bounds,
    # and with them the pixels of a material that reads its batch (a
    # Coded Shader's derivatives), between a 4-core and an 8-core machine
    check('the same chunks on every machine (1, 3, 7 and 16 threads)',
          len(seen) == 1, str(sorted(seen)))
    big, q, lo = sorted(seen)[0]
    check('RAY_CHUNK for a big material',
          big == R.RAY_CHUNK == 3 * B.SPLIT_FROM, str(big))
    check('a quarter of a small material, SPLIT_FROM at least',
          q == 50000 and lo == B.SPLIT_FROM, f'{q} {lo}')

    w, h = 120, 90
    st = RenderSettings()
    st.resolution_x, st.resolution_y = w, h
    st.aa_samples = 1
    st.shadows = True
    st.shadow_default = 'RAY'
    st.raytrace = True
    st.ray_depth = 1
    st.shadow_samples = 4
    st.ambient_occlusion = True
    st.ao_samples = 4
    st.ao_distance = 2.0
    st.reflection_blur = 6.0
    st.reflection_blur_samples = 2
    sc = demo_scene(st, with_texture=False)
    sc.lights[1].radius = 0.8
    sc.materials[2].reflect_level = 0.5
    tex = R.prepare_textures(sc, st)
    view, _proj, vp, eye = R.camera_matrices(sc.camera, w, h)
    g = raster.GBuffer(w, h)
    raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, w, h, gbuf=g)
    bvh = B.BVH(sc.mesh.verts, sc.mesh.tris)
    job = R.ShadeJob(sc, st, tex, bvh, view, eye, w, h)
    py, px = np.nonzero(g.tri >= 0)
    tri = g.tri[py, px]
    bary = g.bary[py, px]
    front = g.front[py, px] if getattr(g, 'front', None) is not None \
        else None
    n = int(tri.size)
    sizes = []
    depth = [0]
    real_shade = job.shade

    def spy(tri_i, *a, **k):
        # the chunks only: a traced hit's own shade (the bounce) calls
        # back through here one level down
        if depth[0] == 0:
            sizes.append(int(tri_i.size))
        depth[0] += 1
        try:
            return real_shade(tri_i, *a, **k)
        finally:
            depth[0] -= 1

    job.shade = spy
    saved = (R.MIN_CHUNK, B.SPLIT_FROM, R._ray_chunk)
    st.threads = 20
    try:
        R.MIN_CHUNK = 256              # the old rule's many small chunks
        B.SPLIT_FROM = 1024
        R._ray_chunk = lambda _j, _n: 0
        with _Threads(3):
            old = R._shade_chunked(job, tri, bary, px, py, front, None, st)
            old_sizes, sizes[:] = list(sizes), []
            R._ray_chunk = saved[2]
            new = R._shade_chunked(job, tri, bary, px, py, front, None, st)
            new_sizes, sizes[:] = list(sizes), []
            corner = R._shade_chunked(job, tri, bary, None, None, front,
                                      None, st)
            corner_sizes, sizes[:] = list(sizes), []
    finally:
        R.MIN_CHUNK, B.SPLIT_FROM, R._ray_chunk = saved
        job.shade = real_shade
        st.threads = 0
    want = min(3 * 1024, max(-(-n // 4), 1024))
    check('the old rule cut many small chunks, the new one big ones',
          len(old_sizes) > 8 and max(new_sizes) == want
          and len(new_sizes) == -(-n // want),
          f'{n} fragments: old {len(old_sizes)} x <= {max(old_sizes)}, '
          f'new {new_sizes}')
    check('the same frame, bit for bit, through either chunking',
          np.array_equal(old, new),
          f'max difference {float(np.abs(old - new).max()):.9g}')
    check('fragments with no pixel keep the old chunks',
          corner_sizes == old_sizes, f'{corner_sizes[:4]}...')
    # vacuity: the sampled terms really sample (a hard light, no AO, no
    # blur all move the frame)
    sc.lights[1].radius = 0.0
    st.ambient_occlusion = False
    st.reflection_blur = 0.0
    job2 = R.ShadeJob(sc, st, tex, bvh, view, eye, w, h)
    flat = job2.shade(tri, bary, px, py, front, None)
    d = float(np.abs(flat - new).max())
    check('soft shadows, AO and the blur are load-bearing here', d > 0.02,
          f'they move the frame by {d:.4f}')


def main():
    utf8_console()
    print("R258: the CPU's ray queries split their rays across threads")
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
    print(f'all {len(tests)} R258 ray-query thread tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
