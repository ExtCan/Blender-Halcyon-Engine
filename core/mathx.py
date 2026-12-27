"""Vector math helpers operating on flat (N,3) / (N,) numpy arrays.

Pure numpy. No bpy imports anywhere under halcyon.core -- this keeps the
renderer testable outside Blender and lets the whole pipeline be exercised
by the test harness.
"""

import zlib

import numpy as np

EPS = 1e-8


def content_digest(a):
    """An exact content digest of EVERY element of an array: the CRC-32
    of its bytes, for the cache keys that fingerprint vertex positions.

    Those keys were strided sums, and a sum is blind twice over. A
    translation whose components cancel -- the demo ball moved by
    (0.3, -0.3, 0), a grid-snapped (1, -1, 0) -- leaves the sum where it
    was, and so does ANY move of an object lying wholly between the
    stride's samples (a 24-vertex box in a 40,000-vertex scene: stride
    79, not one of its vertices read). Either way a still camera got the
    previous frame's G-buffer, shadow maps and BVH for a moved object:
    the CPU shaded the old positions, 1.80 against the GPU's fresh
    frame. Per-axis weights or a strided min/max narrow the first hole
    and leave the second; reading every byte closes both.

    One pass at a few GB/s -- ~2 us for the demo scene, ~60 us for
    20,000 vertices, ~0.6 ms for 200,000 -- against the raster, the
    shadow maps or the tree a stale hit skipped. Byte-exact on purpose:
    a move below any rounding still misses. Zero for an empty array.
    """
    return zlib.crc32(np.ascontiguousarray(a)) & 0xffffffff


def held_digest(holder, a):
    """content_digest(a), taken ONCE for the array and remembered on the
    object that holds it (`holder._digest`): a prepared Texture and its
    pixels, an ImageBuffer and its pixels.

    R255 (second review). The driver's texture uploads, the anime ramp
    bake and the two sky maps were keyed on sums (or adlers) of every
    7th, 11th or 13th ROW of an image: rows 0 and 13 of a 16-row ramp, 5
    of a 64-pixel texture's 64. A repaint that lay between the sampled
    rows kept the key, and the device drew the upload made before the
    stroke (341 of 4,800 px against the CPU, which showed it). Reading
    every byte closes that, and a texture is megabytes (about 0.3 ms per
    megabyte), so it is read once and not on every frame: the memo
    answers for the very array it digested (held beside the digest and
    compared with `is`, so an address reused by another array can never
    answer) and is taken again for any other. An edit made IN PLACE to
    that array keeps the memo -- the callers keep their old sampled sums
    in the key beside it, which still catch such an edit exactly as far
    as they always did, no further. A holder that takes no attribute
    pays the pass on every call: slower, never stale."""
    memo = getattr(holder, '_digest', None)
    if memo is not None and memo[0] is a:
        return memo[1]
    d = content_digest(a)
    try:
        holder._digest = (a, d)
    except Exception:                                           # noqa: BLE001
        pass
    return d


#: R255: the last arrays `extent` measured --
#: (weak reference to the array, digest, lo, hi), newest last
_EXTENT_MEMO = []


def extent(verts):
    """(verts.min(axis=0), verts.max(axis=0)), remembered for the array.

    Two stages of every frame asked for the whole mesh's box (the shadow
    frame's `scene_bounds` and softmap.stamp_scene), each a pass over
    every vertex whose reduction runs three floats at a time: 10 ms per
    call at 380,000 vertices, on every frame of an orbit though the mesh
    never changed. The memo answers only for the very array it measured
    (held weakly and compared with `is`, so a freed array's address
    reused by another can never answer) and only while that array still
    holds the bytes it measured (content_digest: an edit in place
    misses, the law of every position-keyed cache). It returns what the
    first call's own statements produced -- the same bits by
    construction -- as copies, so a caller may edit what it receives.
    """
    import weakref
    d = content_digest(verts)
    for ent in list(_EXTENT_MEMO):
        if ent[0]() is verts and ent[1] == d:
            return ent[2].copy(), ent[3].copy()
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    try:
        ref = weakref.ref(verts)
    except TypeError:
        return lo, hi
    _EXTENT_MEMO.append((ref, d, lo, hi))
    while len(_EXTENT_MEMO) > 4:
        _EXTENT_MEMO.pop(0)
    return lo.copy(), hi.copy()


def v3(x, y, z, n=None):
    """Build an (N,3) array from scalars or arrays."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    if n is None:
        n = max(x.size, y.size, z.size)
    out = np.empty((n, 3), dtype=np.float32)
    out[:, 0] = x
    out[:, 1] = y
    out[:, 2] = z
    return out


def broadcast3(a, n):
    """Coerce a scalar / (3,) / (N,3) into (N,3)."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 0:
        return np.repeat(a.reshape(1, 1), 3, axis=1).repeat(n, axis=0)
    if a.ndim == 1:
        if a.shape[0] == 3:
            return np.broadcast_to(a.reshape(1, 3), (n, 3)).copy()
        return np.repeat(a.reshape(-1, 1), 3, axis=1)
    return a


def broadcast1(a, n):
    """Coerce a scalar / (N,) / (N,1) / (N,3) into (N,)."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 0:
        return np.full(n, float(a), dtype=np.float32)
    if a.ndim == 2:
        if a.shape[1] == 1:
            return a[:, 0]
        return a.mean(axis=1)
    if a.shape[0] == 1:
        return np.full(n, float(a[0]), dtype=np.float32)
    return a


#: R255: sum a length-3 last axis as three column additions (see sum3).
#: False = np.sum, the statement this replaces. Set at import by
#: `_sum3_probe`: the shortcut is only taken where this NumPy's own
#: reduction gives the same bits.
SUM3 = True

_SUM3_TYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _sum3_columns(p):
    """((p0 + p1) + p2) + 0 along the last axis: the statement sum3
    stands on, with no switch in front of it (the probe calls it)."""
    s = p[..., 0] + p[..., 1]
    s += p[..., 2]
    s += 0.0
    return s


def sum3(p, keepdims=False):
    """np.sum(p, axis=-1, keepdims=keepdims) of a float (..., 3) array.

    R255. A reduction over a length-3 axis runs NumPy's inner loop once
    per ROW, three elements at a time: about 18 ns a row, so a dot
    product over a 262,144-pixel chunk was 4.8 ms where its multiply is
    0.5. dot / length / normalize are called some 3,000 times a frame:
    at 1920 x 1080 these sums were a fifth of the whole frame. Three
    column additions are the same additions in the same order -- np.sum
    starts from +0.0 and adds the elements left to right,
    ((0 + x0) + x1) + x2 -- with the leading zero added last instead of
    first, which lands on the same float in every case: x + 0 is x
    unless x is -0.0, and the sum of the three is -0.0 only when all
    three are (the one row where the order of the zero could matter, and
    there both forms give +0.0).

    That order is NumPy's habit, not its promise, so it is asked at
    import (`_sum3_probe`): a build that sums three another way keeps
    np.sum and the picture, and gives up only the time.
    """
    if SUM3 and type(p) is np.ndarray and p.ndim >= 2 and p.shape[-1] == 3 \
            and p.dtype in _SUM3_TYPES:
        s = _sum3_columns(p)
        return s[..., None] if keepdims else s
    return np.sum(p, axis=-1, keepdims=keepdims)


def probe_rows(dtype, seed=255):
    """(K, 3) rows that tell one order of three additions from another:
    every sign of zero, roundings and cancellations in each of their six
    arrangements, the smallest and the largest magnitudes, infinities,
    and seeded noise over forty decades."""
    dt = np.dtype(dtype)
    info = np.finfo(dt)
    eps, tiny, big = float(info.eps), float(info.tiny), float(info.max) / 4.0
    rows = [(a, b, c) for a in (0.0, -0.0) for b in (0.0, -0.0)
            for c in (0.0, -0.0)]
    for t in ((1.0, eps / 2.0, eps / 2.0), (1.0, -1.0, eps),
              (1.0, eps, -eps / 2.0), (big, -big, 1.0), (big, big, -big),
              (tiny, -tiny, tiny / 2.0), (tiny / 4.0, tiny / 4.0, 1.0),
              (-0.0, 1.0, -1.0), (3.0, 1e-7, -3.0),
              (float('inf'), 1.0, -1.0), (float('inf'), -float('inf'), 1.0)):
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0),
                        (2, 0, 1), (2, 1, 0)):
            rows.append((t[i], t[j], t[k]))
    rng = np.random.default_rng(seed)
    with np.errstate(over='ignore'):
        noise = (rng.standard_normal((768, 3))
                 * 10.0 ** rng.uniform(-20.0, 20.0, (768, 3))).astype(dt)
    return np.concatenate([np.array(rows, dt), noise])


def same_floats(a, b):
    """Two float arrays hold the same VALUES bit for bit (a NaN matches
    a NaN: its payload is the processor's business)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    na, nb = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb):
        return False
    bits = np.dtype(f'u{a.dtype.itemsize}')
    return bool(np.array_equal(a[~na].view(bits), b[~nb].view(bits)))


def _sum3_probe():
    """Is three column additions THIS NumPy's sum over a length-3 axis?
    Asked once, at import, on rows no other order survives -- in the
    layouts the renderer hands over (contiguous, strided, with leading
    axes)."""
    try:
        with np.errstate(all='ignore'):
            for dt in _SUM3_TYPES:
                rows = probe_rows(dt)
                tens = (rows.shape[0] // 10) * 10
                for p in (rows, rows[::2], rows[::-1],
                          np.ascontiguousarray(
                              rows[:tens].reshape(-1, 10, 3)),
                          np.asfortranarray(rows)):
                    if not same_floats(_sum3_columns(p),
                                       np.sum(p, axis=-1)):
                        return False
        return True
    except Exception:                                           # noqa: BLE001
        return False


if not _sum3_probe():                                           # pragma: no cover
    SUM3 = False
    print('[Halcyon] this NumPy sums a 3-long axis in an order of its own: '
          'the column sums are off (same picture, a little slower)')


#: R255: whether this NumPy's matrix product gives a ROW of `rows @ m`
#: the same bits whatever rows are multiplied beside it, from two rows
#: up (see rows_matmul). Set at import by `_rows_probe`. False takes
#: nothing off the picture; the real-time viewport then keeps no corner
#: light under a mapped shadow (core/render.corner_light_eye).
ROWS_PURE = True


def rows_matmul(a, m):
    """`a @ m` for (n, k) rows against ONE (k, j) matrix, each row's
    product the row's own: the same bits beside any other rows, and
    alone.

    R255. A shadow lookup projects the points of a batch that READ the
    shadow -- the ones a lamp lights, the ones that fall on one face of
    a cube map -- with one product, `ph @ vp.T`. NumPy hands a product
    of ONE row to another routine than a product of several (a matrix
    times a vector), and on a build that carries a BLAS that routine
    rounds otherwise. Measured on NumPy 2.5 over OpenBLAS 0.3: of 4,000
    points projected alone 3,197 came out otherwise than beside a copy
    of themselves, by up to 259 units in the last place where the terms
    cancel; of 1,310,560 rows in products of 2 to 700 rows, not one. So
    a point's shadow was a function of whether another point of its
    batch read the same map: of the chunk size and the thread count on
    any road, and -- what found it -- of which corners a camera turns
    towards a lamp, in a corner light that is otherwise the same from
    everywhere (corner_light_sides). A row alone is multiplied here
    beside a copy of itself and takes the first.

    That a row among others is its own from two rows up is this
    NumPy's habit, not its promise, and is asked at import
    (`_rows_probe`, ROWS_PURE)."""
    if a.shape[0] == 1:
        return (np.concatenate([a, a]) @ m)[:1]
    return a @ m


#: the row counts `_rows_probe` multiplies: around every width a kernel
#: could unroll by, and a long one
_ROWS_PROBE_SIZES = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63,
                     64, 65, 127, 128, 129, 255, 256)


def _rows_probe(matmul=None):
    """Is a row of THIS NumPy's `rows @ m` the row's own, from two rows
    up, and does rows_matmul make a lone row the same? Asked once, at
    import, of the product the shadow lookups make ((n, 4) float32
    points against a transposed (4, 4)): every probed row count, from
    three places in a block of rows, against each row's product beside
    a copy of itself. `matmul` stands in for rows_matmul (the tests
    hand it a product that is not row-pure)."""
    mm = rows_matmul if matmul is None else matmul
    try:
        rng = np.random.default_rng(255)
        with np.errstate(all='ignore'):
            for _trial in range(2):
                vp = (rng.standard_normal((4, 4))
                      * 10.0 ** rng.uniform(-2.0, 2.0, (4, 4))
                      ).astype(np.float32)
                ph = np.ones((264, 4), np.float32)
                ph[:, :3] = (rng.standard_normal((264, 3))
                             * 10.0 ** rng.uniform(-2.0, 2.0, (264, 3)))
                own = np.empty((264, 4), np.float32)
                for i in range(264):
                    own[i] = (np.concatenate([ph[i:i + 1], ph[i:i + 1]])
                              @ vp.T)[0]
                for n in _ROWS_PROBE_SIZES:
                    for at in (0, 1, 7):
                        if not same_floats(mm(ph[at:at + n], vp.T),
                                           own[at:at + n]):
                            return False
                # the rows a mask picks (a copy, as the lookups make it)
                pick = np.flatnonzero(rng.random(264) < 0.4)
                if not same_floats(mm(ph[pick], vp.T), own[pick]):
                    return False
        return True
    except Exception:                                           # noqa: BLE001
        return False


if not _rows_probe():                                           # pragma: no cover
    ROWS_PURE = False
    print('[Halcyon] this NumPy rounds a row of a matrix product by the '
          'rows beside it: the real-time viewport keeps no corner light '
          'under a mapped shadow (same picture, lit again for each camera)')


def dot(a, b, keepdims=False):
    return sum3(a * b, keepdims)


def length(a, keepdims=False):
    return np.sqrt(np.maximum(sum3(a * a, keepdims), 0.0))


def normalize(a):
    ln = length(a, keepdims=True)
    return a / np.maximum(ln, EPS)


def cross(a, b):
    return np.cross(a, b)


def reflect(i, n):
    """GLSL reflect(): i - 2*dot(n,i)*n  (i points *toward* the surface)."""
    return i - 2.0 * dot(i, n, keepdims=True) * n


def refract(i, n, eta):
    """GLSL refract(). eta may be scalar or (N,1)."""
    eta = np.asarray(eta, dtype=np.float32)
    if eta.ndim == 1:
        eta = eta[:, None]
    ndi = dot(n, i, keepdims=True)
    k = 1.0 - eta * eta * (1.0 - ndi * ndi)
    out = eta * i - (eta * ndi + np.sqrt(np.maximum(k, 0.0))) * n
    return np.where(k < 0.0, 0.0, out)


def faceforward(n, i, nref=None):
    if nref is None:
        nref = n
    return np.where(dot(nref, i, keepdims=True) < 0.0, n, -n)


def saturate(x):
    return np.clip(x, 0.0, 1.0)


def mix(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = saturate((x - e0) / np.maximum(e1 - e0, EPS))
    return t * t * (3.0 - 2.0 * t)


def luminance(rgb, coeffs=(0.2126, 0.7152, 0.0722)):
    c = np.asarray(coeffs, dtype=np.float32)
    return rgb[..., 0] * c[0] + rgb[..., 1] * c[1] + rgb[..., 2] * c[2]


def luminance_601(rgb):
    """NTSC / Rec.601 luma -- what 90s software actually used."""
    return luminance(rgb, (0.299, 0.587, 0.114))


def transform_points(m, p):
    """m: (4,4) row-major numpy. p: (N,3). Returns (N,3)."""
    m = np.asarray(m, dtype=np.float32)
    return p @ m[:3, :3].T + m[:3, 3]


def transform_dirs(m, v):
    m = np.asarray(m, dtype=np.float32)
    return v @ m[:3, :3].T


def transform_normals(m_inv, n):
    """Normal matrix = transpose(inverse(M)); pass the inverse in."""
    m_inv = np.asarray(m_inv, dtype=np.float32)
    return n @ m_inv[:3, :3]


def object_space_points(P, inv):
    """R253: world points back into their object's own frame, one
    inverse matrix per point: (n,3) float32 from P (n,3) and inv
    (n,4,4) (or a single (4,4), broadcast).

    Written as the SEQUENTIAL float32 chain per row r --
    `t = inv[r,0]*x; t += inv[r,1]*y; t += inv[r,2]*z; t += inv[r,3]` --
    because that is the order the GLSL simulator's `dot` (np.sum of
    four float32 products, shaders/builtins.dot_) evaluates
    `dot(hal_obj_rN(td.y), vec4(P, 1.0))`, so the CPU's Generated and
    Object coordinates and the GPU's hal_generated / hal_object are the
    same bits in the simulator (the view_depth precedent in
    core/render.py). Measured on this NumPy: bitwise the np.sum chain
    and bitwise the einsum n_tex_coord used before (200k points, 0
    ULP); a construction on any. At identity it returns P exactly
    (1*x + 0 + 0 + 0)."""
    P = np.asarray(P, np.float32)
    inv = np.asarray(inv, np.float32)
    if inv.ndim == 2:
        inv = np.broadcast_to(inv, (P.shape[0], 4, 4))
    out = np.empty((P.shape[0], 3), np.float32)
    for r in range(3):
        t = inv[:, r, 0] * P[:, 0]
        t += inv[:, r, 1] * P[:, 1]
        t += inv[:, r, 2] * P[:, 2]
        t += inv[:, r, 3]
        out[:, r] = t
    return out


def unproject_far(nx, ny, inv):
    """The far-plane point (nx, ny, 1, 1) of each pixel through the
    inverse view-projection `inv` (4,4): (N,4) float32, homogeneous (the
    caller divides by w). `nx`, `ny` are (N,) float32 NDC.

    Written as the SEQUENTIAL float32 chain per row r --
    `a = nx*inv[r,0]; b = ny*inv[r,1]; a = a + b; a = a + inv[r,2];
    a = a + inv[r,3]` -- which is `gpu/sky.py`'s `hal_sky_ray` statement
    for statement (`((nx*i.x + ny*i.y) + i.z) + i.w`): one correctly
    rounded float32 operation each, never fused, on every NumPy build
    and every CPU. So the CPU's sky ray and the sky pass's are the same
    bits in the simulator by construction (the view_depth /
    object_space_points precedent).

    It replaces `np.stack([nx, ny, 1, 1], 1) @ inv.T`, which is this
    chain only where the BLAS behind NumPy's matmul has no fused
    multiply-add. OpenBLAS's `sgemm` on its Haswell-and-later cores
    (Haswell, Zen, SkylakeX, Cooperlake) computes the second product
    fused into the first -- `fma(ny, i.y, nx*i.x)`, one rounding where
    the chain has two -- and lands an ulp away in about three rows of
    ten on random input; a ONE-row product takes another routine and
    another order again, off the chain in nearly four rows of five on
    fused and unfused cores alike. Which core a NumPy wheel runs is its
    bundled OpenBLAS's reading of the CPU, not the NumPy version: on
    one Xeon, 1.26.4 (OpenBLAS 0.3.23) fell back to the unfused
    Prescott core and gave the chain, the same 1.26.4 forced to Haswell
    did not, and 2.0.2 .. 2.5.3 (OpenBLAS 0.3.27 .. 0.3.34) picked
    Cooperlake / SkylakeX and moved every GPU sky twin held to
    `d == 0.0` (10..13 pixels of the suite's 96x72 frame, 4e-08..8e-07).
    Measured bitwise the unfused matmul on the suite's frames (two rows
    or more), so a machine whose suite was green keeps every CPU sky
    pixel it had."""
    nx = np.asarray(nx, np.float32)
    ny = np.asarray(ny, np.float32)
    inv = np.asarray(inv, np.float32)
    n = nx.shape[0]
    out = np.empty((n, 4), np.float32)
    a = np.empty(n, np.float32)
    b = np.empty(n, np.float32)
    for r in range(4):
        # one ufunc call per statement of the chain, into two scratch
        # rows (the same bits as `((nx*i0 + ny*i1) + i2) + i3` spelled
        # with temporaries, a third less time at 720p)
        np.multiply(nx, inv[r, 0], out=a)
        np.multiply(ny, inv[r, 1], out=b)
        np.add(a, b, out=a)
        np.add(a, inv[r, 2], out=a)
        np.add(a, inv[r, 3], out=out[:, r])
    return out


def transform_h(m, p):
    """Homogeneous transform. p: (N,3) -> (N,4)."""
    m = np.asarray(m, dtype=np.float32)
    n = p.shape[0]
    ph = np.empty((n, 4), dtype=np.float32)
    ph[:, :3] = p
    ph[:, 3] = 1.0
    return ph @ m.T


def orthonormal_basis(n):
    """Build a tangent frame around unit normals n: (N,3) -> (t, b)."""
    up = np.where(np.abs(n[:, 2:3]) < 0.999, np.array([[0.0, 0.0, 1.0]], np.float32),
                  np.array([[1.0, 0.0, 0.0]], np.float32))
    t = normalize(cross(up, n))
    b = cross(n, t)
    return t, b


_SRGB_LUT_256 = None
_SRGB_LEVELS_256 = None


def _srgb_lut():
    """srgb_to_linear of the 256 8-bit levels, by the very same
    expression the general path runs on a float32 vector -- so
    LUT[k] is bit-for-bit what the formula produces for k/255."""
    global _SRGB_LUT_256, _SRGB_LEVELS_256
    if _SRGB_LUT_256 is None:
        lv = np.arange(256, dtype=np.float32) / np.float32(255.0)
        _SRGB_LEVELS_256 = lv
        _SRGB_LUT_256 = np.where(
            lv <= 0.04045, lv / 12.92,
            np.power(np.maximum(lv + 0.055, 0.0) / 1.055, 2.4)
        ).astype(np.float32)
    return _SRGB_LUT_256


def srgb_to_linear(c):
    """sRGB decode. Large 8-bit-quantised inputs -- every PNG/JPG
    texture Blender hands over is bytes/255 in float32 -- can only
    take 256 distinct values, yet the R167 field profile measured the
    pow() formula spending 6.7s of a 23s frame recomputing them pixel
    by pixel. Such arrays go through a 256-entry table instead.

    The gate is EXACT, not a tolerance: a candidate index is rounded
    back to its level (the same arange/255 float32 the table was built
    from) and accepted only where the input EQUALS that level bit for
    bit -- so the table path is bit-identical to the formula by
    construction. True float content, HDR, negatives, NaN all fail
    the equality and fall through to the exact formula unchanged.
    All-float32 arithmetic; the earlier float64 detection draft cost
    more than the pow it saved."""
    c = np.asarray(c, dtype=np.float32)
    if c.size >= (1 << 16):
        flat = c.reshape(-1) if c.flags.c_contiguous else \
            np.ascontiguousarray(c).reshape(-1)
        lut = _srgb_lut()
        levels = _SRGB_LEVELS_256
        idx = flat * np.float32(255.0)
        np.rint(idx, out=idx)
        # no clip: an out-of-range or NaN cast lands on SOME index, and
        # the exact-equality gate below rejects that pixel anyway
        with np.errstate(invalid='ignore'):
            ii = idx.astype(np.uint8)
        if np.array_equal(levels[ii], flat):
            return lut[ii].reshape(c.shape)
    return np.where(c <= 0.04045, c / 12.92, np.power(np.maximum(c + 0.055, 0.0) / 1.055, 2.4))


def linear_to_srgb(c):
    c = np.asarray(c, dtype=np.float32)
    c = np.maximum(c, 0.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def gamma_encode(c, g):
    if abs(g - 1.0) < 1e-6:
        return c
    return np.power(np.maximum(c, 0.0), 1.0 / g)


def gamma_decode(c, g):
    if abs(g - 1.0) < 1e-6:
        return c
    return np.power(np.maximum(c, 0.0), g)


def hsv_to_rgb(h, s, v):
    h = np.asarray(h, np.float32) % 1.0
    s = np.clip(np.asarray(s, np.float32), 0.0, 1.0)
    v = np.asarray(v, np.float32)
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i = (i.astype(np.int32) % 6)
    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v, q, p, p, t, v])
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [t, v, v, q, p, p])
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, t, v, v, q])
    return r, g, b


def rgb_to_hsv(r, g, b):
    r = np.asarray(r, np.float32)
    g = np.asarray(g, np.float32)
    b = np.asarray(b, np.float32)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, EPS), 0.0)
    h = np.zeros_like(mx)
    dd = np.maximum(d, EPS)
    h = np.where(mx == r, ((g - b) / dd) % 6.0, h)
    h = np.where(mx == g, ((b - r) / dd) + 2.0, h)
    h = np.where(mx == b, ((r - g) / dd) + 4.0, h)
    h = np.where(d <= 0, 0.0, h / 6.0) % 1.0
    return h, s, mx


def safe_pow(x, e):
    return np.power(np.maximum(x, 0.0), e)


def rigid_camera_matrix(mw):
    """A camera matrix with any object scale stripped from its basis.

    R205 field find: a .3DS pagoda scene rendered as nothing but fog
    colour while the viewport looked right. The camera sat under the
    import's $$$DUMMY hierarchy, whose parents carry unit scale -- so
    `matrix_world`'s basis vectors were not unit length, and inverting
    it put that scale into every camera-space depth. The PICTURE
    composes identically (the projection divides the scale back out),
    but every METRIC consumer -- fog distance, clip planes, z
    precision, depth of field -- read distances multiplied by 1/S.
    Blender's own renderers ignore camera object scale entirely, and
    its camera-view viewport matrix is rigid, which is exactly why the
    viewport disagreed with F12.

    Basis columns are divided by their own lengths (translation kept,
    handedness kept -- a negatively-scaled camera stays mirrored, as
    Blender draws it). A matrix that is ALREADY rigid passes through
    IDENTICALLY -- not renormalised within an ulp, untouched -- so
    every existing scene renders bit for bit.
    """
    m = np.asarray(mw, np.float32)
    if m.shape != (4, 4):
        return m
    lens = np.sqrt((m[:3, :3] * m[:3, :3]).sum(axis=0))
    if not np.all(np.isfinite(lens)) or np.any(lens < 1e-9):
        return m
    if float(np.abs(lens - 1.0).max()) < 1e-4:
        return m                       # rigid already: bitwise untouched
    out = m.copy()
    out[:3, :3] = m[:3, :3] / lens[None, :]
    return out


def look_at(eye, target, up=(0, 0, 1)):
    """Build a Blender-style camera matrix_world (camera looks down -Z)."""
    eye = np.asarray(eye, np.float32)
    target = np.asarray(target, np.float32)
    up = np.asarray(up, np.float32)
    fwd = target - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), EPS)
    right = np.cross(fwd, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-5:
        right = np.array([1.0, 0.0, 0.0], np.float32)
    else:
        right = right / rn
    trueup = np.cross(right, fwd)
    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = right
    m[:3, 1] = trueup
    m[:3, 2] = -fwd
    m[:3, 3] = eye
    return m


def perspective(fovy, aspect, znear, zfar):
    f = 1.0 / np.tan(fovy * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (zfar + znear) / (znear - zfar)
    m[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    m[3, 2] = -1.0
    return m


def orthographic(scale, aspect, znear, zfar):
    m = np.zeros((4, 4), dtype=np.float32)
    r = scale * 0.5 * aspect
    t = scale * 0.5
    m[0, 0] = 1.0 / r
    m[1, 1] = 1.0 / t
    m[2, 2] = -2.0 / (zfar - znear)
    m[2, 3] = -(zfar + znear) / (zfar - znear)
    m[3, 3] = 1.0
    return m
