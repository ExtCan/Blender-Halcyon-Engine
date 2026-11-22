"""R254 bake-residue: what was left of "Shadow map is slower than ray
traced shadows" after the bake-speed and soft-search packages.

    (a) the depth fill sweeps fewer texels, in long runs    core/raster
    (b) a depth plane is linearised in blocks               core/lights
    (c) the reach pyramid keeps its seam geometry and
        pools a face in one walk                            core/softmap
    (d) a promised map is 'no shadow term' with a BVH too   gpu/shade,
                                                            core/lights
    (e) the worker pool shares its maps instead of
        copying them                                        core/parallel

Every speed-up here builds the SAME texels: each test holds the new code
against the statements of the fork point (31aa3f1), copied below as
`_fp_*` (the fill's fragment generator and the pyramid's builders,
verbatim but for their names), and against the G-buffer road where one
exists; and each is counted by a work counter that the fork point does
not move (or does not have).

    python -m halcyon.tests.test_r254_bake_residue
"""
import contextlib
import copy
import pickle
import sys
import traceback

import numpy as np

from . import utf8_console
from . import test_r254_bake_speed as BS
from ..core import lights as LI
from ..core import raster as CRg
from ..core import render as R
from ..core import softmap as SM
from ..core.scene import Light
from ..gpu import shade as GSH

FAILS = []
f32 = np.float32
W, H = 96, 72


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ------------------------------------------- the fork point's statements
#
# core/raster._large_strips / depth_fragments and core/softmap._pool_first
# / _pool_next / _dilate3 / _seam_grids / _neg_heights / _build_pyramid as
# they stood at 31aa3f1, generated from that tree (names prefixed, module
# constants read from the live modules, docstrings dropped). The planes
# and pyramids these build are what "bitwise" means in this module.

_FP_DEPTH_STRIP = 64
_FP_DEPTH_BATCH_PX = 1_000_000


def _fp_each(fn, jobs, size):
    return [fn(j) for j in jobs]


def _fp__large_strips(t, x0, x1, x2, y0, y1, y2, area, bxmin, bxmax, bymin,
                  bymax):
    xa, xb, xc = x0[t], x1[t], x2[t]
    ya, yb, yc = y0[t], y1[t], y2[t]
    ar = area[t]
    xs = np.arange(bxmin[t], bxmax[t] + 1, dtype=np.float32) + 0.5
    X = xs[None, :]
    c0 = (yc - yb) * (X - xb)
    c1 = (ya - yc) * (X - xc)
    c2 = (yb - ya) * (X - xa)
    a0, a1, a2 = np.abs(c0), np.abs(c1), np.abs(c2)
    row_end = int(bymax[t]) + 1
    for r0 in range(int(bymin[t]), row_end, _FP_DEPTH_STRIP):
        r1 = min(r0 + _FP_DEPTH_STRIP, row_end)
        ys = np.arange(r0, r1, dtype=np.float32) + 0.5
        Y = ys[:, None]
        p0 = (xc - xb) * (Y - yb)
        p1 = (xa - xc) * (Y - yc)
        p2 = (xb - xa) * (Y - ya)
        e0 = p0 - c0
        e1 = p1 - c1
        e2 = p2 - c2
        w0 = np.abs(p0) + a0
        w1 = np.abs(p1) + a1
        w2 = np.abs(p2) + a2
        if ar > 0:
            inside = (e0 >= CRg.EDGE_WOBBLE * -w0) & (e1 >= CRg.EDGE_WOBBLE * -w1) \
                & (e2 >= CRg.EDGE_WOBBLE * -w2)
        else:
            inside = (e0 <= CRg.EDGE_WOBBLE * w0) & (e1 <= CRg.EDGE_WOBBLE * w1) \
                & (e2 <= CRg.EDGE_WOBBLE * w2)
        yield r0, e0, e1, e2, inside


def _fp_depth_fragments(sx, sy, z, W, H, cull='NONE', max_batch_px=None,
                    planes=None):
    n = sx.shape[0]
    if n == 0:
        return
    if max_batch_px is None:
        max_batch_px = _FP_DEPTH_BATCH_PX
    x0, x1, x2 = sx[:, 0], sx[:, 1], sx[:, 2]
    y0, y1, y2 = sy[:, 0], sy[:, 1], sy[:, 2]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

    live = np.abs(area) > 1e-9
    if cull == 'BACK':
        live &= area > 0.0
    elif cull == 'FRONT':
        live &= area < 0.0

    bxmin = np.maximum(np.floor(np.minimum(np.minimum(x0, x1), x2)), 0).astype(np.int64)
    bxmax = np.minimum(np.ceil(np.maximum(np.maximum(x0, x1), x2)), W - 1).astype(np.int64)
    bymin = np.maximum(np.floor(np.minimum(np.minimum(y0, y1), y2)), 0).astype(np.int64)
    bymax = np.minimum(np.ceil(np.maximum(np.maximum(y0, y1), y2)), H - 1).astype(np.int64)
    live &= (bxmax >= bxmin) & (bymax >= bymin)
    bw_px = bxmax - bxmin + 1
    bh_px = bymax - bymin + 1
    big = live & ((bw_px * bh_px) > CRg.LARGE_TRI_PX)
    inf = np.float32(np.inf)

    # ---- large boxes
    for t in np.nonzero(big)[0]:
        inv_area = 1.0 / area[t]
        z0, z1, z2 = z[t, 0], z[t, 1], z[t, 2]
        c0, c1 = int(bxmin[t]), int(bxmax[t]) + 1
        for r0, e0, e1, e2, inside in _fp__large_strips(
                t, x0, x1, x2, y0, y1, y2, area, bxmin, bxmax, bymin, bymax):
            if planes is not None:
                if not inside.any():
                    continue
                # the fragment's own statements over the whole strip
                zz = ((e0 * inv_area) * z0 + (e1 * inv_area) * z1
                      + (e2 * inv_area) * z2) + 0.0
                inside &= zz < inf
                r1 = r0 + inside.shape[0]
                if planes[0] is not None:
                    view = planes[0][r0:r1, c0:c1]
                    np.minimum(view, zz, out=view, where=inside)
                else:
                    _d, z2p, has2, lim = planes
                    inside &= zz > lim[r0:r1, c0:c1]
                    view = z2p[r0:r1, c0:c1]
                    np.minimum(view, zz, out=view, where=inside)
                    has2[r0:r1, c0:c1] |= inside
                continue
            yy, xx = np.nonzero(inside)
            if yy.size == 0:
                continue
            l0 = e0[yy, xx] * inv_area
            l1 = e1[yy, xx] * inv_area
            l2 = e2[yy, xx] * inv_area
            zz = (l0 * z0 + l1 * z1 + l2 * z2) + 0.0
            pix = (yy + r0) * W + (xx + bxmin[t])
            ok = zz < inf
            if not ok.all():
                pix, zz = pix[ok], zz[ok]
            if pix.size:
                yield pix, zz.astype(np.float32, copy=False)

    # ---- small boxes: fill_batched's size classes; each class is swept
    # once per winding, so a sweep takes one branch of the coverage test
    idx_all = np.nonzero(live & ~big)[0]
    if idx_all.size == 0:
        return
    wc = CRg._size_classes(bw_px[idx_all])
    hc = CRg._size_classes(bh_px[idx_all])
    key = (wc * 65536 + hc) * 2 + (area[idx_all] > 0)
    order = np.argsort(key, kind='stable')
    key_s = key[order]
    cuts = np.nonzero(key_s[1:] != key_s[:-1])[0] + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [key_s.size]])
    for s0, s1 in zip(starts, ends):
        k = int(key_s[s0])
        positive = bool(k & 1)
        SW = int((k >> 1) // 65536)
        SH = int((k >> 1) % 65536)
        members = idx_all[order[s0:s1]]
        per = max(int(max_batch_px // max(SW * SH, 1)), 1)
        ox = np.arange(SW, dtype=np.int64)[None, None, :]
        oy = np.arange(SH, dtype=np.int64)[None, :, None]
        for start in range(0, members.size, per):
            t = members[start:start + per]
            bx = bxmin[t][:, None, None]
            by = bymin[t][:, None, None]
            X = (bx + ox).astype(np.float32) + 0.5          # (T, 1, SW)
            Y = (by + oy).astype(np.float32) + 0.5          # (T, SH, 1)
            xa, xb, xc = x0[t][:, None, None], x1[t][:, None, None], x2[t][:, None, None]
            ya, yb, yc = y0[t][:, None, None], y1[t][:, None, None], y2[t][:, None, None]
            p0 = (xc - xb) * (Y - yb)
            c0 = (yc - yb) * (X - xb)
            p1 = (xa - xc) * (Y - yc)
            c1 = (ya - yc) * (X - xc)
            p2 = (xb - xa) * (Y - ya)
            c2 = (yb - ya) * (X - xa)
            e0 = p0 - c0
            e1 = p1 - c1
            e2 = p2 - c2
            # the window: CRg.EDGE_WOBBLE * -w and -(CRg.EDGE_WOBBLE * w) are
            # the same float (a sign never moves a rounding)
            w0 = np.abs(p0) + np.abs(c0)
            w0 *= CRg.EDGE_WOBBLE
            w1 = np.abs(p1) + np.abs(c1)
            w1 *= CRg.EDGE_WOBBLE
            w2 = np.abs(p2) + np.abs(c2)
            w2 *= CRg.EDGE_WOBBLE
            if positive:
                np.negative(w0, out=w0)
                np.negative(w1, out=w1)
                np.negative(w2, out=w2)
                inside = e0 >= w0
                inside &= e1 >= w1
                inside &= e2 >= w2
            else:
                inside = e0 <= w0
                inside &= e1 <= w1
                inside &= e2 <= w2
            inside &= ox < bw_px[t][:, None, None]
            inside &= oy < bh_px[t][:, None, None]
            ti, yy, xx = np.nonzero(inside)
            if ti.size == 0:
                continue
            inv_area = (1.0 / area[t])[ti]
            l0 = e0[ti, yy, xx] * inv_area
            l1 = e1[ti, yy, xx] * inv_area
            l2 = e2[ti, yy, xx] * inv_area
            zz = (l0 * z[t, 0][ti] + l1 * z[t, 1][ti] +
                  l2 * z[t, 2][ti]) + 0.0
            pix = (bymin[t][ti] + yy) * W + (bxmin[t][ti] + xx)
            ok = zz < inf
            if not ok.all():
                pix, zz = pix[ok], zz[ok]
            if pix.size:
                yield pix, zz.astype(np.float32, copy=False)


def _fp__pool_first(d):
    f = 1 << SM.PYR_BASE
    a = np.asarray(d, np.float32)
    # whole rows first (contiguous), then the columns of what is left
    rows = np.full((-(-(a.shape[0] + 1) // f), a.shape[1]), np.inf,
                   np.float32)
    for k in range(f):
        # texel f x - 1 + k of tile x
        src = a[f - 1::f] if k == 0 else a[k - 1::f]
        dst = rows[1:1 + src.shape[0]] if k == 0 else rows[:src.shape[0]]
        np.minimum(dst, src, out=dst)
    out = np.full((rows.shape[0], -(-(a.shape[1] + 1) // f)), np.inf,
                  np.float32)
    for k in range(f):
        src = rows[:, f - 1::f] if k == 0 else rows[:, k - 1::f]
        dst = out[:, 1:1 + src.shape[1]] if k == 0 \
            else out[:, :src.shape[1]]
        np.minimum(dst, src, out=dst)
    return out


def _fp__pool_next(a):
    n = a.shape[-1]
    h = -(-n // 2)
    out = np.full(a.shape[:-2] + (h, h), np.inf, a.dtype)
    for dy in range(2):
        for dx in range(2):
            src = a[..., dy::2, dx::2]
            dst = out[..., :src.shape[-2], :src.shape[-1]]
            np.minimum(dst, src, out=dst)
    return out


def _fp__dilate3(e):
    n = e.shape[-1] - 2
    out = e[..., 1:n + 1, 1:n + 1].copy()
    for dy in range(3):
        for dx in range(3):
            if dy != 1 or dx != 1:
                np.minimum(out, e[..., dy:dy + n, dx:dx + n], out=out)
    return out


def _fp__seam_grids(axes, plain, size, ring):
    t = float(1 << SM.PYR_BASE)
    n = plain.shape[-1]
    e = np.full((6, n + 3 * ring, n + 3 * ring), np.inf, np.float32)
    e[:, ring:ring + n, ring:ring + n] = plain
    s, u, f = axes[:, 0], axes[:, 1], axes[:, 2]
    idx = np.arange(-ring, n + 2 * ring, dtype=np.float64)  # extended tiles
    lo = idx * t - 1.0                                  # texel spans
    hi = lo + t
    fsel = np.arange(6)[:, None, None]
    eps = 1e-4
    to_ndc = 2.0 / size
    # the other way: every extended tile's borders, J + 1 of them
    pb = np.append(lo, hi[-1]) * to_ndc - 1.0
    # each face's own tiles, every one with its eight neighbours folded
    # in: one cell of it answers a bounding box up to three tiles wide
    rim = np.full((6, n + 2, n + 2), np.inf, np.float32)
    rim[:, 1:n + 1, 1:n + 1] = plain
    near3 = _fp__dilate3(rim)

    def per_face(v):
        return v[:, None, None]

    def corners(a, fn):
        # over the four corners of each tile: (6, K + 1, J + 1) -> (6, K, J)
        return fn(fn(a[:, :-1, :-1], a[:, 1:, :-1]),
                  fn(a[:, :-1, 1:], a[:, 1:, 1:]))

    def edge(job):
        along, sign = job
        # the tiles that reach past this edge (a run of neighbours),
        # with the span along the edge's normal clipped to the part
        # beyond it: K + 1 borders
        if sign > 0:
            sel = np.nonzero(hi > size)[0]
            pa = np.append(max(lo[sel[0]], float(size)), hi[sel])
        else:
            sel = np.nonzero(lo < 0.0)[0]
            pa = np.append(lo[sel], min(hi[sel[-1]], 0.0))
        pa = pa * to_ndc - 1.0
        g = np.argmax((axes[:, along] * sign) @ f.T, axis=1)
        sg, ug, fg = s[g], u[g], f[g]
        # the grid of the tiles' corners as directions d = xr s + yr u
        # + f per face: (K + 1, J + 1)
        xr, yr = (pa[:, None], pb[None, :]) if along == 0 \
            else (pb[None, :], pa[:, None])

        def along_axis(ax):
            return xr[None] * per_face((s * ax).sum(1)) \
                + yr[None] * per_face((u * ax).sum(1)) \
                + per_face((f * ax).sum(1))
        md = along_axis(fg)                             # (6, K + 1, J + 1)
        gx = ((along_axis(sg) / md * 0.5 + 0.5) * size + 1.0) / t
        gy = ((along_axis(ug) / md * 0.5 + 0.5) * size + 1.0) / t
        x0 = np.clip(np.floor(corners(gx, np.minimum) - eps), 0, n - 1) \
            .astype(np.int64)
        x1 = np.clip(np.floor(corners(gx, np.maximum) + eps), 0, n - 1) \
            .astype(np.int64)
        y0 = np.clip(np.floor(corners(gy, np.minimum) - eps), 0, n - 1) \
            .astype(np.int64)
        y1 = np.clip(np.floor(corners(gy, np.maximum) + eps), 0, n - 1) \
            .astype(np.int64)
        if int((y1 - y0).max()) <= 2 and int((x1 - x0).max()) <= 2:
            # the image of a tile this fine is under three tiles wide:
            # the folded cell at the box's middle covers it
            low = near3[g[:, None, None], (y0 + y1 + 1) // 2,
                        (x0 + x1 + 1) // 2].astype(np.float64)
        else:
            pg = plain[g]
            low = np.full(x0.shape, np.inf)
            for dy in range(int((y1 - y0).max()) + 1):
                for dx in range(int((x1 - x0).max()) + 1):
                    np.minimum(low, pg[fsel, np.minimum(y0 + dy, y1),
                                       np.minimum(x0 + dx, x1)],
                               out=low)
        low = low / corners(md, np.maximum) * SM._SEAM_SLACK       # (6, K, J)
        # down to float32 without rounding a bound up
        l32 = low.astype(np.float32)
        l32 = np.where(l32 > low, np.nextafter(l32, f32(-np.inf)), l32)
        return along, slice(int(sel[0]), int(sel[-1]) + 1), l32

    # the four directions past an edge, each on its own (in threads for
    # a large map); their corners overlap in `e`, so the minimums are
    # applied here, one after the other
    for along, run, l32 in _fp_each(edge, [(0, 1.0), (0, -1.0), (1, 1.0),
                                        (1, -1.0)], size):
        if along == 0:
            np.minimum(e[:, :, run], l32.transpose(0, 2, 1),
                       out=e[:, :, run])
        else:
            np.minimum(e[:, run, :], l32, out=e[:, run, :])
    return e


def _fp__neg_heights(face):
    size = int(face.size)
    s, u, f = (np.asarray(a, np.float64) for a in SM.face_axes(face))
    c = ((np.arange(size, dtype=np.float64) + 0.5) * (2.0 / size) - 1.0) \
        * float(face.extent)
    depth = np.asarray(face.depth, np.float32)
    oz = float(face.origin[2])
    far = float(np.abs(depth).max()) if depth.size else 0.0
    reach = float(np.abs(c).max()) if size else 0.0
    # minus z = depth (-(x s + y u + f).z) - oz for a perspective face,
    # depth (-f.z) - (x s + y u).z - oz for a parallel one
    row = (-(c * s[2])).astype(np.float32)[None, :]
    if face.persp:
        col = (-(c * u[2] + f[2])).astype(np.float32)[:, None]
        neg = row + col
        np.multiply(neg, depth, out=neg)
        big = far * (reach * (abs(s[2]) + abs(u[2])) + abs(f[2])) + abs(oz)
    else:
        col = (-(c * u[2])).astype(np.float32)[:, None]
        neg = depth * f32(-f[2])
        np.add(neg, row + col, out=neg)
        big = far * abs(f[2]) + reach * (abs(s[2]) + abs(u[2])) + abs(oz)
    # the origin's height and the slack in one pass: the float32 sum of
    # the two constants is rounded up, so the slack is never lost
    off = f32(oz + big * 1e-6)
    if float(off) < oz + big * 1e-6:
        off = np.nextafter(off, f32(np.inf))
    np.subtract(neg, off, out=neg)
    return neg


def _fp__build_pyramid(sm):
    faces = getattr(sm, 'faces', None)
    cube = faces is not None
    if not cube:
        faces = [sm]
    size = int(faces[0].size)
    lay = SM.pyr_layout(size)
    # the first pooling of both parts, per face
    first = _fp_each(lambda j: _fp__pool_first(j[0].depth if j[1] == 0
                                        else _fp__neg_heights(j[0])),
                  [(f, part) for part in (0, 1) for f in faces], size)
    plain = np.stack(first[:len(faces)])
    ring = 0
    if cube:
        axes = np.array([[np.asarray(a, np.float64) for a in SM.face_axes(f)]
                         for f in faces])
        ring = SM.seam_ring(size)
        wide = _fp__seam_grids(axes, plain, size, ring)
    blocks = np.zeros((len(faces), lay['h'], lay['w']), np.float32)
    # THE HEIGHT PART: minus the greatest world height over the same
    # tiles (the minimum of minus z). It answers "does anything within
    # reach stand above this level?" for a receiver whose plane is level
    # -- a floor, a ground, a table top, under any lamp, however the
    # light slants. A cube's part knows nothing past a face's edge: a
    # tile there holds minus infinity (anything may stand above), so a
    # reach that crosses a seam is searched
    high = np.stack(first[len(faces):])
    unknown = f32(-np.inf) if cube else f32(np.inf)
    part = lay['part']

    def edge_tiles(e, t, n, fill):
        # a tile not wholly inside the face: the first always (the
        # grid's offset), the last when it overhangs
        last = n if n * t - 1 > size else n + 1
        e[:, 1, :] = e[:, :, 1] = fill
        e[:, last:, :] = fill
        e[:, :, last:] = fill

    for li, (t, n, ox, oy) in enumerate(lay['levels']):
        if li:
            plain = _fp__pool_next(plain)
            high = _fp__pool_next(high)
            if ring > 1:
                wide = _fp__pool_next(wide)
            ring //= 2
        if ring:
            e = wide[:, ring - 1:ring + n + 1, ring - 1:ring + n + 1]
        else:
            e = np.full((len(faces), n + 2, n + 2),
                        0.0 if cube else np.inf, np.float32)
            e[:, 1:n + 1, 1:n + 1] = plain
            if cube:
                # past the ring a tile knows nothing of its outer part
                edge_tiles(e, t, n, 0.0)
        blocks[:, oy:oy + n, ox:ox + n] = _fp__dilate3(e)
        e = np.full((len(faces), n + 2, n + 2), unknown, np.float32)
        e[:, 1:n + 1, 1:n + 1] = high
        if cube:
            edge_tiles(e, t, n, unknown)
        blocks[:, oy:oy + n, part + ox:part + ox + n] = _fp__dilate3(e)
    return list(blocks)


# ------------------------------------------------------------------ helpers


def _fp_rasterize_depth(verts, tris, vp, width, height, cull='NONE',
                        second=False):
    """The fork point's rasterize_depth: its resolve over its own
    fragment generator (`_fp_depth_fragments`)."""
    def _blank():
        z1 = CRg.blank_depth(height, width)
        if not second:
            return z1
        return z1, z1, np.broadcast_to(np.bool_(False), (height, width))

    emitted = CRg.depth_screen_tris(verts, tris, vp, width, height)
    if emitted is None:
        return _blank()
    sx, sy, z = emitted[0], emitted[1], emitted[3]
    inf = np.float32(np.inf)
    d = np.full((height, width), inf, np.float32)
    flat = d.reshape(-1)
    for pix, zz in _fp_depth_fragments(sx, sy, z, width, height, cull,
                                       planes=(d,)):
        np.minimum.at(flat, pix, zz)
    empty = d == inf
    if empty.all():
        return _blank()
    d[empty] = 1.0
    if not second:
        return d
    z2 = np.full((height, width), 1.0, np.float32)
    has2 = np.zeros((height, width), bool)
    lim = CRg.abuf_depth_limit(d)
    z2f, h2f, limf = z2.reshape(-1), has2.reshape(-1), lim.reshape(-1)
    for pix, zz in _fp_depth_fragments(sx, sy, z, width, height, cull,
                                       planes=(None, z2, has2, lim)):
        sel = zz > limf[pix]
        if not sel.any():
            continue
        np.minimum.at(z2f, pix[sel], zz[sel])
        h2f[pix[sel]] = True
    return d, z2, has2


def _same_plane(a, b):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return isinstance(a, tuple) and isinstance(b, tuple) \
            and len(a) == len(b) \
            and all(_same_plane(x, y) for x, y in zip(a, b))
    return a.shape == b.shape and a.dtype == b.dtype \
        and np.array_equal(a, b, equal_nan=True) \
        and CRg.is_blank(a) == CRg.is_blank(b)


def _fp_work(sx, sy, w, h, cull='NONE'):
    """(candidate texels of the small buckets, texels of the large
    boxes) the fork point's fill sweeps for these emitted triangles: its
    own classification, power-of-two classes and whole boxes."""
    x0, x1, x2 = sx[:, 0], sx[:, 1], sx[:, 2]
    y0, y1, y2 = sy[:, 0], sy[:, 1], sy[:, 2]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    live = np.abs(area) > 1e-9
    if cull == 'BACK':
        live &= area > 0.0
    elif cull == 'FRONT':
        live &= area < 0.0
    bxmin = np.maximum(np.floor(np.minimum(np.minimum(x0, x1), x2)),
                       0).astype(np.int64)
    bxmax = np.minimum(np.ceil(np.maximum(np.maximum(x0, x1), x2)),
                       w - 1).astype(np.int64)
    bymin = np.maximum(np.floor(np.minimum(np.minimum(y0, y1), y2)),
                       0).astype(np.int64)
    bymax = np.minimum(np.ceil(np.maximum(np.maximum(y0, y1), y2)),
                       h - 1).astype(np.int64)
    live &= (bxmax >= bxmin) & (bymax >= bymin)
    bw, bh = bxmax - bxmin + 1, bymax - bymin + 1
    big = live & ((bw * bh) > CRg.LARGE_TRI_PX)
    small = live & ~big
    cand = int((CRg._size_classes(bw[small])
                * CRg._size_classes(bh[small])).sum())
    return cand, int((bw[big] * bh[big]).sum())


def _zero(counter):
    for k in counter:
        counter[k] = 0


def _soup(rng, kind, count):
    """Triangles made to break a fill: needles, slivers with a tip of a
    millionth of a radian, huge ones through the guard band and the
    near plane, six decades of sizes, texel-aligned strips, coincident
    and degenerate ones, tall and wide boxes around the large-box
    bound."""
    c = rng.uniform(-1, 1, (count, 1, 3)) * np.array([3.0, 0.0, 3.0]) \
        + np.array([0.0, 4.0, 0.0])
    if kind == 0:
        v = c + rng.normal(0, 0.08, (count, 3, 3))
    elif kind == 1:
        d = rng.normal(0, 1.0, (count, 1, 3))
        v = c + np.concatenate(
            [d * 0, d, d * rng.uniform(0.2, 0.999999, (count, 1, 1))
             + rng.normal(0, 1e-6, (count, 1, 3))], axis=1)
    elif kind == 2:
        d = rng.normal(0, 0.6, (count, 1, 3))
        e = rng.normal(0, 1.0, (count, 1, 3)) \
            * rng.choice([1e-7, 1e-6, 1e-5, 1e-4], (count, 1, 1))
        v = c + np.concatenate([d * 0, d, d + e], axis=1)
    elif kind == 3:
        pool = rng.normal(0, 6.0, (count // 10 + 3, 3, 3))
        v = c + pool[rng.integers(0, pool.shape[0], count)]
    elif kind == 4:
        v = c + rng.normal(0, 1.0, (count, 3, 3)) \
            * 10.0 ** rng.uniform(-5, 0.8, (count, 1, 1))
    elif kind == 5:
        v = c + rng.integers(-3, 4, (count, 3, 3)) \
            * rng.choice([1 / 64, 1 / 16, 0.25], (count, 1, 1))
    elif kind == 6:
        v = c + rng.normal(0, 0.2, (count, 3, 3))
        v[::3, 2] = v[::3, 1]
        v[1::7] = v[0:1]
    else:
        s = rng.choice([[0.02, 2.0], [2.0, 0.02], [0.5, 0.5]], count)
        v = c + rng.normal(0, 1.0, (count, 3, 3)) \
            * np.stack([s[:, 0], s[:, 0] * 0, s[:, 1]], 1)[:, None, :]
    verts = v.reshape(-1, 3).astype(np.float32)
    return verts, np.arange(verts.shape[0], dtype=np.int32).reshape(-1, 3)


def _soup_views():
    eye = np.zeros(3, np.float32)
    up = np.array([0, 0, 1.0], np.float32)
    return (LI._persp(1.2, 1.0, 0.05, 30.0)
            @ LI._look_at_lh(eye, np.array([0, 1.0, 0], np.float32), up),
            LI._ortho(4.0, 0.01, 30.0)
            @ LI._look_at_lh(np.array([0, -1.0, 0], np.float32),
                             np.array([0, 4.0, 0], np.float32), up))


def _two_lamps(kind, sized=0.0, **kw):
    """The bake-speed acceptance scene's lamp and one INSIDE a sphere
    (most of its faces see the shell from within)."""
    a = BS._lamp(kind, **kw)
    b = BS._lamp(kind, pos=(2.1, 1.4, 1.1), aim=(0.0, 0.0, 0.0), name='In',
                 **kw)
    for l in (a, b):
        if kind == 'AREA':
            l.area_size = (sized * 2.0, sized) if sized else (0.0, 0.0)
        else:
            l.radius = sized * (0.2 if kind == 'SUN' else 1.0)
    return [a, b]


def _built(kind, size, sized=0.0, mid=False, seg=16, **kw):
    """The acceptance scene with its maps baked: (scene, settings)."""
    st = BS._settings(size)
    st.shadow_map_depth = 'MIDPOINT' if mid else 'CLASSIC'
    sc = BS._scene(_two_lamps(kind, sized, **kw), st, seg=seg)
    LI.clear_shadow_cache()
    LI.build_shadow_maps(sc, st)
    return sc, st


# -------------------------------------------------------------------- tests


def test_a_the_fill_sweeps_fewer_texels_and_is_bitwise():
    """The lamp drag: a moved lamp is a new map whatever is cached, and
    on a 2048 map the fill was nine tenths of the bake. Its small-
    triangle buckets tested 8.5 candidate texels per fragment in
    power-of-two boxes, as broadcasts whose inner loop was a box's
    width; its large triangles tested every texel of their box."""
    work = getattr(CRg, 'DEPTH_WORK', None)
    if not check('the depth fill counts what it sweeps (raster.DEPTH_WORK: '
                 'sweeps, candidates, strip texels)', work is not None
                 and {'sweeps', 'candidates', 'strip_texels'} <= set(work)):
        return

    # ---- the planes: the acceptance scene of the bake-speed tests
    planes = bad_fp = bad_gb = 0
    cand_new = cand_old = strip_new = strip_old = 0
    for kind in ('POINT', 'SPOT', 'SUN', 'AREA'):
        for size in (64, 200, 512):
            st = BS._settings(size)
            sc = BS._scene(_two_lamps(kind), st, seg=24)
            fr = LI._Frame(sc, st, None)
            for li in range(2):
                for vp in fr.plan(li).faces:
                    em = CRg.depth_screen_tris(fr.verts, fr.tris, vp, size,
                                               size)
                    if em is not None:
                        c, s = _fp_work(em[0], em[1], size, size)
                        cand_old += c
                        strip_old += s
                    _zero(work)
                    new = CRg.rasterize_depth(fr.verts, fr.tris, vp, size,
                                              size)
                    cand_new += work['candidates']
                    strip_new += work['strip_texels']
                    variants = [({}, new)]
                    if size <= 200:
                        for kw in ({'second': True}, {'cull': 'BACK'},
                                   {'cull': 'FRONT'}):
                            variants.append((kw, CRg.rasterize_depth(
                                fr.verts, fr.tris, vp, size, size, **kw)))
                    for kw, got in variants:
                        planes += 1
                        if not _same_plane(got, _fp_rasterize_depth(
                                fr.verts, fr.tris, vp, size, size, **kw)):
                            bad_fp += 1
                        gb = BS._gbuffer_depth(
                            fr.verts, fr.tris, vp, size,
                            cull=kw.get('cull', 'NONE'),
                            midpoint=kw.get('second', False))
                        if not BS._eq_depth(got, gb):
                            bad_gb += 1
    check('every depth plane of the acceptance scene (POINT / SPOT / SUN / '
          'AREA, a lamp inside a sphere, 64 / 200 / 512, CLASSIC, MIDPOINT, '
          'both culls) is bitwise the fork point\'s fill',
          planes >= 100 and bad_fp == 0, f'{planes} planes, {bad_fp} differ')
    check('...and bitwise the G-buffer road\'s zndc', bad_gb == 0,
          f'{bad_gb} differ')
    check('the small-triangle buckets test fewer candidate texels than the '
          'power-of-two boxes did (the fork point: every one of them)',
          0 < cand_new < 0.8 * cand_old,
          f'{cand_new} against {cand_old} ({cand_new / max(cand_old, 1):.2f})')
    check('the large triangles\' strips test fewer texels than their boxes '
          'hold (the fork point: every texel of the box)',
          0 < strip_new < 0.8 * strip_old,
          f'{strip_new} against {strip_old} '
          f'({strip_new / max(strip_old, 1):.2f})')

    # ---- a class never sweeps more than the power-of-two box, a thin
    # class falls back to it, and every box fits its class
    rng = np.random.default_rng(11)
    bw = rng.integers(1, 130, 40000)
    bh = rng.integers(1, 130, 40000)
    fw, fh = CRg.depth_classes(bw, bh)
    pw, ph = CRg._size_classes(bw), CRg._size_classes(bh)
    check('a size class holds its box and is never larger than the power-'
          'of-two class', bool((fw >= bw).all() and (fh >= bh).all()
                               and (fw <= pw).all() and (fh <= ph).all()))
    few_w, few_h = CRg.depth_classes(np.array([9, 9, 21]),
                                     np.array([9, 9, 33]))
    check('a class too thin for a sweep of its own is swept in its power-'
          'of-two class (three triangles: 16 x 16, 16 x 16, 32 x 64)',
          few_w.tolist() == [16, 16, 32] and few_h.tolist() == [16, 16, 64])
    many_w, many_h = CRg.depth_classes(np.full(4000, 9), np.full(4000, 21))
    check('a populated class keeps its own size (4000 boxes of 9 x 21: '
          '10 x 24, not 16 x 32)', set(many_w.tolist()) == {10}
          and set(many_h.tolist()) == {24})

    # ---- the dials move no texel: sweeps of one triangle (triangles
    # first), of thousands (triangles last), thin classes or none
    st = BS._settings(256)
    sc = BS._scene(_two_lamps('POINT'), st, seg=24)
    fr = LI._Frame(sc, st, None)
    vp = fr.plan(0).faces[5]
    ref = _fp_rasterize_depth(fr.verts, fr.tris, vp, 256, 256)
    ref2 = _fp_rasterize_depth(fr.verts, fr.tris, vp, 256, 256, second=True)
    keep = (CRg.DEPTH_BATCH_PX, CRg.DEPTH_CLASS_MIN_PX)
    same = []
    try:
        for batch in (1, 97, 4096, 1 << 20):
            for thin in (0, 1 << 40):
                CRg.DEPTH_BATCH_PX, CRg.DEPTH_CLASS_MIN_PX = batch, thin
                same.append(_same_plane(CRg.rasterize_depth(
                    fr.verts, fr.tris, vp, 256, 256), ref))
                same.append(_same_plane(CRg.rasterize_depth(
                    fr.verts, fr.tris, vp, 256, 256, second=True), ref2))
    finally:
        CRg.DEPTH_BATCH_PX, CRg.DEPTH_CLASS_MIN_PX = keep
    check('the plane does not depend on how many triangles share a sweep '
          '(1 to a million candidates: triangles first and triangles last) '
          'nor on the thin-class bound', len(same) == 16 and all(same),
          str(same))

    # ---- triangles made to break a fill
    n = bad = 0
    rng = np.random.default_rng(7)
    for rep in range(16):
        size = int(rng.choice([33, 64, 100, 257, 512]))
        verts, tris = _soup(rng, rep % 8, int(rng.choice([50, 400, 2000])))
        if rep % 5 == 4:
            verts[rng.integers(0, verts.shape[0], 5)] = np.nan
            verts[rng.integers(0, verts.shape[0], 3)] = np.inf
        for vp in _soup_views():
            with np.errstate(all='ignore'):
                for kw, h in (({}, size), ({'second': True}, size),
                              ({'cull': 'BACK'}, size - 7)):
                    n += 1
                    if not _same_plane(
                            CRg.rasterize_depth(verts, tris, vp, size, h,
                                                **kw),
                            _fp_rasterize_depth(verts, tris, vp, size, h,
                                                **kw)):
                        bad += 1
    check('needles, slivers with a tip of a millionth of a radian, '
          'triangles through the guard band and the near plane, six '
          'decades of sizes, NaN and infinite corners: bitwise the fork '
          'point\'s planes', n == 96 and bad == 0, f'{n} planes, {bad} differ')

    # ---- a strip's column window holds every texel the box test finds
    rng = np.random.default_rng(5)
    strips = lost = narrower = 0
    for rep in range(60):
        w = h = int(rng.choice([300, 700]))
        p = rng.uniform(-0.6, 1.6, (3, 2)) * w
        if rep % 3 == 0:                    # a needle across the map
            p[2] = p[0] + (p[1] - p[0]) * 0.5 + rng.normal(0, 0.8, 2)
        sx = p[None, :, 0].astype(np.float32)
        sy = p[None, :, 1].astype(np.float32)
        x0, x1, x2 = sx[:, 0], sx[:, 1], sx[:, 2]
        y0, y1, y2 = sy[:, 0], sy[:, 1], sy[:, 2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(float(area[0])) < 1e-3:
            continue
        box = [np.array([v], np.int64) for v in (
            max(int(np.floor(sx.min())), 0), min(int(np.ceil(sx.max())),
                                                 w - 1),
            max(int(np.floor(sy.min())), 0), min(int(np.ceil(sy.max())),
                                                 h - 1))]
        if box[1][0] < box[0][0] or box[3][0] < box[2][0]:
            continue
        got = {r0: (ca, e0, ins) for r0, ca, e0, _e1, _e2, ins
               in CRg._large_strips(0, x0, x1, x2, y0, y1, y2, area, *box)}
        for r0, e0, _e1, _e2, ins in _fp__large_strips(
                0, x0, x1, x2, y0, y1, y2, area, *box):
            strips += 1
            cols = np.nonzero(ins.any(axis=0))[0]
            if r0 not in got:
                lost += int(cols.size > 0)
                continue
            ca, e0n, insn = got[r0]
            cb = ca + insn.shape[1]
            narrower += int(insn.shape[1] < ins.shape[1])
            if cols.size and (cols[0] < ca or cols[-1] >= cb):
                lost += 1
            elif not (np.array_equal(insn, ins[:, ca:cb])
                      and np.array_equal(e0n, e0[:, ca:cb])):
                lost += 1
    check('a large triangle\'s strip spans the columns its texels can lie '
          'in: nothing the whole box finds is outside the window, the '
          'window\'s own planes are the box\'s, and most windows are '
          'narrower than the box', strips > 200 and lost == 0
          and narrower > strips // 3,
          f'{strips} strips, {lost} lost, {narrower} narrower')

    # ---- the frame: the acceptance scene, both trees' fills
    st = BS._settings(128)
    sc = BS._scene([BS._lamp('POINT'), BS._lamp('SPOT', pos=(-3, -2, 4),
                                               name='S'),
                    BS._lamp('SUN', name='N')], st)
    new = BS._cold(sc, st)
    real = CRg.rasterize_depth
    CRg.rasterize_depth = lambda verts, tris, mvp, width, height, \
        cull='NONE', near_eps=1e-5, second=False, front=None: \
        _fp_rasterize_depth(verts, tris, mvp, width, height, cull, second)
    try:
        old = BS._cold(sc, st)
    finally:
        CRg.rasterize_depth = real
    check('the frame through the fork point\'s fill is the same array',
          np.array_equal(new, old))


def _fp_linearise(sm, z):
    """ShadowMap._linearise as it stood at the fork point."""
    z = np.clip(np.asarray(z, np.float32), -1.0, 1.0)
    n, f = sm.near, sm.far
    if sm.persp:
        den = (f + n) - z * (f - n)
        den = np.where(np.abs(den) < LI.EPS, LI.EPS, den)
        return (2.0 * n * f / den).astype(np.float32)
    return ((z * 0.5 + 0.5) * (f - n) + n).astype(np.float32)


def test_b_a_depth_plane_is_linearised_in_blocks():
    """A built map turns its NDC plane into depths in eight passes; over
    a whole 2048 face each pass is 16 MB. The same statements run over
    blocks of rows."""
    rng = np.random.default_rng(3)
    eye = np.array([1.0, -2.0, 3.0], np.float32)
    view = LI._look_at_lh(eye, np.zeros(3, np.float32),
                          np.array([0, 0, 1.0], np.float32))
    seen = []
    real_clip = np.clip

    def clip(a, *args, **kw):
        seen.append(int(np.size(a)))
        return real_clip(a, *args, **kw)
    ok = []
    for persp, near, far in ((True, 0.02, 40.0), (False, 1e-3, 55.0),
                             (True, 1e-3, 1e-3 + 2e-6)):
        vp = (LI._persp(1.1, 1.0, near, far) if persp
              else LI._ortho(7.0, near, far)) @ view
        for size in (64, 363, 600):
            z = rng.uniform(-1.2, 1.2, (size, size)).astype(np.float32)
            z[rng.random((size, size)) < 0.2] = 1.0
            z[0, :7] = [-1.0, 1.0, 0.0, np.inf, -np.inf, 0.5, -0.5]
            z2 = np.maximum(z, rng.uniform(-1, 1.2, (size, size))
                            .astype(np.float32))
            has2 = rng.random((size, size)) < 0.5
            np.clip = clip
            try:
                del seen[:]
                sm = LI.ShadowMap(vp, z, near, far, persp, size, eye, 1.0)
                largest = max(seen)
                mid = LI.ShadowMap(vp, (z, z2, has2), near, far, persp, size,
                                   eye, 1.0)
            finally:
                np.clip = real_clip
            want = _fp_linearise(sm, z)
            d1, d2 = _fp_linearise(sm, z), _fp_linearise(sm, z2)
            empty = _fp_linearise(sm, np.ones(1, np.float32))[0]
            want_mid = np.where(has2, d1 * f32(0.5) + d2 * f32(0.5),
                                empty).astype(np.float32)
            ok.append((size, sm.depth.tobytes() == want.tobytes()
                       and sm.d_min == float(want.min())
                       and mid.depth.tobytes() == want_mid.tobytes(),
                       largest))
    check('a map\'s depth plane (perspective, ortho, a far plane a hair '
          'past the near one; CLASSIC and MIDPOINT; +-1, zeros and '
          'infinities in it) is byte for byte the one-piece statements\'',
          all(o[1] for o in ok), str([o[:2] for o in ok]))
    block = getattr(LI, '_LINEARISE_BLOCK', None)
    check('no statement of it sees more than two blocks of texels at once '
          '(the fork point: the whole plane, 360,000 texels at 600)',
          block is not None
          and all(o[2] <= max(2 * block, o[0]) for o in ok)
          and max(o[2] for o in ok) < 600 * 600,
          str([o[2] for o in ok]))
    one = LI.ShadowMap(LI._persp(1.1, 1.0, 0.02, 40.0) @ view,
                       np.full((8, 8), 0.3, np.float32), 0.02, 40.0, True,
                       8, eye, 1.0)
    z = rng.uniform(-1.5, 1.5, 300000).astype(np.float32)
    check('a lookup\'s own depths (one long row of points) are the '
          'statements as they were', one._linearise(z).tobytes()
          == _fp_linearise(one, z).tobytes())


def _pyr_bytes(blocks):
    return [(b.shape, str(b.dtype), b.tobytes()) for b in blocks]


def test_c_the_pyramid_keeps_its_seams_and_is_bitwise():
    """A sized lamp's lookup builds the map's reach pyramid on first use,
    and a dragged lamp is a new map per step: the pyramid was paid again
    each time, most of it the seam ring's geometry -- which is the same
    for every cube of one size -- and two more walks over each face."""
    work = getattr(SM, 'PYR_WORK', None)
    if not check('the pyramid\'s build counts its work (softmap.PYR_WORK: '
                 'seam plans computed, pyramids built)', work is not None
                 and {'seam_plans', 'pyramids'} <= set(work)):
        return

    # ---- byte for byte the fork point's pyramid
    n = bad = 0
    names = []
    for kind in ('POINT', 'SPOT', 'SUN', 'AREA'):
        for size in (64, 100, 256, 513):
            for mid in (False, True):
                if mid and size != 100:
                    continue
                sc, _st = _built(kind, size, sized=0.3, mid=mid)
                for l in sc.lights:
                    n += 1
                    if _pyr_bytes(SM._build_pyramid(l.shadow_map)) != \
                            _pyr_bytes(_fp__build_pyramid(l.shadow_map)):
                        bad += 1
                        names.append((kind, size, mid, l.name))
    # a wide Spot's cube (faces outside its cone stay blank) and a lamp
    # so far out that most of its faces see nothing
    st = BS._settings(128)
    wide = BS._lamp('SPOT', name='Wide')
    wide.spot_size = 2.6
    far = BS._lamp('POINT', pos=(40.0, 0.0, 3.0), name='Far')
    sc = BS._scene([wide, far], st)
    LI.clear_shadow_cache()
    LI.build_shadow_maps(sc, st)
    blank = 0
    for l in sc.lights:
        n += 1
        blank += sum(1 for f in l.shadow_map.faces
                     if float(f.depth.min()) == float(f.depth.max()))
        if _pyr_bytes(SM._build_pyramid(l.shadow_map)) != \
                _pyr_bytes(_fp__build_pyramid(l.shadow_map)):
            bad += 1
            names.append(l.name)
    # noise: every tile differs from its neighbours, on a cube's frames
    rng = np.random.default_rng(3)
    for size in (96, 257):
        sc, _st = _built('POINT', size, sized=0.3)
        cube = sc.lights[0].shadow_map
        for f in cube.faces:
            f.depth = (rng.random((size, size), dtype=np.float32) * 9.0
                       + 0.3).astype(np.float32)
            f.d_min = float(f.depth.min())
        cube.d_min = min(f.d_min for f in cube.faces)
        for sm in (cube, cube.faces[2]):
            n += 1
            if _pyr_bytes(SM._build_pyramid(sm)) != \
                    _pyr_bytes(_fp__build_pyramid(sm)):
                bad += 1
                names.append(('noise', size))
    check('the reach pyramid of every map of the acceptance scene (cubes '
          'and flat maps, perspective and ortho, 64 / 100 / 256 / 513, '
          'CLASSIC and MIDPOINT, a lamp inside a sphere, blank faces, '
          'noise) is byte for byte the fork point\'s', n >= 40 and bad == 0
          and blank >= 3, f'{n} pyramids, {bad} differ {names}')

    # ---- the helpers, each against its fork-point statement
    rng = np.random.default_rng(9)
    ok = True
    for shape in ((1, 1), (3, 5), (4, 4), (5, 7), (63, 65), (130, 70),
                  (257, 257)):
        a = rng.normal(0, 1, shape).astype(np.float32)
        a[rng.random(shape) < 0.1] = np.inf
        ok &= SM._pool_first(a).tobytes() == _fp__pool_first(a).tobytes()
    check('the first pooling in blocks of rows is the one-piece pooling '
          '(ragged sizes down to one texel)', ok)
    ok = True
    for n_ in (1, 2, 7, 64):
        e = rng.normal(0, 1, (3, n_ + 2, n_ + 2)).astype(np.float32)
        e[rng.random(e.shape) < 0.1] = np.inf
        e[rng.random(e.shape) < 0.05] = -np.inf
        ok &= SM._dilate3(e).tobytes() == _fp__dilate3(e).tobytes()
    check('the 3 x 3 minimum taken rows first is the nine-cell minimum', ok)
    sc, _st = _built('POINT', 128, sized=0.3)
    sun, _st2 = _built('SUN', 128, sized=0.3)
    faces = list(sc.lights[0].shadow_map.faces) + [sun.lights[0].shadow_map]
    check('minus the heights of a face (perspective and ortho) is the '
          'plane it was, whole and by rows',
          all(SM._neg_heights(f).tobytes() == _fp__neg_heights(f).tobytes()
              and np.concatenate([SM._height_rows(f)(r, min(r + 37, 128))
                                  for r in range(0, 128, 37)]).tobytes()
              == _fp__neg_heights(f).tobytes() for f in faces))

    # ---- the seam geometry is computed once per size, not per pyramid
    SM._SEAM_PLANS.clear()
    _zero(work)
    cubes = []
    for k in range(4):
        st = BS._settings(96)
        sc = BS._scene([BS._lamp('POINT', pos=(3.0 - 0.4 * k, -3.0, 5.0),
                                 radius=0.3)], st)
        LI.clear_shadow_cache()
        LI.build_shadow_maps(sc, st)
        cubes.append(sc.lights[0].shadow_map)
    firsts = [_pyr_bytes(SM._build_pyramid(c)) for c in cubes]
    check('four cubes of one size, their lamp at four places: ONE seam '
          'geometry, four pyramids (the fork point computed it four '
          'times)', work['seam_plans'] == 1 and work['pyramids'] == 4,
          str(dict(work)))
    check('...each still the fork point\'s pyramid, the first (which '
          'computed the geometry) and the ones served from it',
          all(a == _pyr_bytes(_fp__build_pyramid(c))
              for a, c in zip(firsts, cubes)))
    whole = []
    real_neg = SM._neg_heights
    SM._neg_heights = lambda face: whole.append(1) or real_neg(face)
    try:
        SM._build_pyramid(cubes[0])
    finally:
        SM._neg_heights = real_neg
    check('a build takes no whole plane of heights (the fork point: one '
          'per face, 16 MB at 2048, before its own pooling walked it)',
          not whole, f'{len(whole)} planes')
    sc, _st = _built('POINT', 160, sized=0.3)
    SM._build_pyramid(sc.lights[0].shadow_map)
    check('another size is another geometry', work['seam_plans'] == 2)
    keep = getattr(SM, '_SEAM_PLAN_KEEP', 0)
    for size in (64, 72, 80, 88):
        sc, _st = _built('POINT', size, sized=0.3)
        SM._build_pyramid(sc.lights[0].shadow_map)
    check('the kept geometries are bounded (the sizes in use: a draft\'s, '
          'a refine\'s, an F12\'s)', 0 < keep <= 4
          and len(SM._SEAM_PLANS) == keep, f'{len(SM._SEAM_PLANS)} kept')
    _zero(work)
    again = _pyr_bytes(SM._build_pyramid(cubes[1]))
    check('a size that left the kept set computes its geometry again and '
          'builds the same pyramid', work['seam_plans'] == 1
          and again == firsts[1])

    # ---- the drag, through the frame: a sized point lamp nudged
    SM._SEAM_PLANS.clear()
    _zero(work)
    st = BS._settings(128, shadow_samples=4)
    sc = BS._scene([BS._lamp('POINT', radius=0.3)], st)
    LI.clear_shadow_cache()
    frames = []
    for k in range(4):
        sc.lights[0].position = (3.0 - 0.05 * k, -3.0, 5.0)
        frames.append(np.asarray(R.render(sc, st)))
    check('a sized lamp nudged four times: four maps, four pyramids, one '
          'seam geometry', work['pyramids'] == 4 and work['seam_plans'] == 1,
          str(dict(work)))
    real = SM._build_pyramid
    SM._build_pyramid = _fp__build_pyramid
    try:
        LI.clear_shadow_cache()
        olds = []
        for k in range(4):
            sc.lights[0].position = (3.0 - 0.05 * k, -3.0, 5.0)
            olds.append(np.asarray(R.render(sc, st)))
    finally:
        SM._build_pyramid = real
    check('...and each frame is the frame through the fork point\'s '
          'pyramid', all(np.array_equal(a, b) for a, b in zip(frames, olds))
          and not np.array_equal(frames[0], frames[3]))


def _small(size=64, **kw):
    """The bake-speed settings on a 64 x 48 frame with two occlusion
    rays (the frames of test d are about who gets a map, and an
    occlusion gather through the GLSL front-end is slow)."""
    st = BS._settings(size, **kw)
    st.resolution_x, st.resolution_y = 64, 48
    st.ao_samples = 2
    return st


def _ray_job(sc, st):
    """The deferred frame's job after render()'s own prologue, with the
    BVH render() would build."""
    w, h = int(st.resolution_x), int(st.resolution_y)
    LI.clear_shadow_cache()
    R.collect_exclusive_lights(sc)
    bvh = R._cached_bvh(sc, sc.mesh)
    R._build_shadows(sc, st, sc.mesh, traced=True)
    st._shadow_cast_tri = R._caster_keep_tri(sc, sc.mesh) \
        if st.shadows and st.ray_shadows else None
    view, _p, vp, eye = R.camera_matrices(sc.camera, w, h)
    g = CRg.GBuffer(w, h)
    CRg.rasterize(sc.mesh.verts, sc.mesh.tris, vp, w, h, gbuf=g)
    return R.ShadeJob(sc, st, R.prepare_textures(sc, st), bvh, view, eye,
                      w, h), g


def _plan(sc, st):
    """(simulated rgb or None, covered, why, the lamps' shadow metas)."""
    job, g = _ray_job(sc, st)
    GSH._PLAN_CACHE.clear()
    metas = [GSH._shadow_meta(l, st, job.bvh, want_atlas=False)
             for l in job.lights]
    passes, why, atl = GSH.plan_frame(job, g)
    if passes is None:
        return None, g.tri >= 0, str(why), metas
    out, hit = GSH.simulate(job, g, passes, atl)
    if out is None:
        return None, g.tri >= 0, str(hit), metas
    return np.asarray(out)[..., :3], g.tri >= 0, None, metas


@contextlib.contextmanager
def _promises_ignored():
    """The plan as it read a promised map before: not at all."""
    real = LI.map_deferred
    LI.map_deferred = lambda light: False
    try:
        yield
    finally:
        LI.map_deferred = real


def test_d_a_promised_map_is_no_shadow_term_with_a_bvh():
    """A frame with a BVH (ambient occlusion, a traced lamp under Per
    Light, ray tracing) still baked the maps of its dark lamps and its
    Screen Spotlights: the GPU plan read a missing map there as a
    request for traced shadows. gpu/shade._shadow_meta now answers 'no
    shadow term' for a promised map before the ray fallback, and
    map_roles defers such a lamp with a BVH as without."""
    def screen():
        return [BS._lamp('POINT'), BS._lamp('SPOT', pos=(-3, -2, 4),
                                            name='SS', screen_spot=True)]

    def off():
        return [BS._lamp('POINT'),
                BS._lamp('POINT', pos=(-3, -2, 4), name='Off', energy=0.0)]

    def black():
        return [BS._lamp('POINT'),
                BS._lamp('SPOT', pos=(0, 3, 5), name='Black',
                         color=(0, 0, 0))]

    def nolobe():
        return [BS._lamp('POINT'),
                BS._lamp('POINT', pos=(2, 2, 4), name='NoLobe',
                         diffuse_only=True, specular_only=True)]

    def per_light(make):
        # Per Light: the key lamp traced (that is what builds the BVH),
        # the other on its Shadow Map
        def lights():
            ls = make()
            ls[0].shadow = 'RAY'
            return ls
        return lights

    # (label, lamps, settings, simulate the frame too)
    ao = {'ambient_occlusion': True}
    pl = {'shadow_default': 'PER_LIGHT'}
    cases = [
        ('a Screen Spotlight, ambient occlusion on', screen, ao, True),
        ('a Power 0 lamp, ambient occlusion on', off, ao, True),
        ('a black lamp, ambient occlusion on', black, ao, False),
        ('a lamp with no lobe, ambient occlusion on', nolobe, ao, False),
        ('a Screen Spotlight beside a traced lamp (Per Light)',
         per_light(screen), pl, True),
        ('a Power 0 lamp beside a traced lamp (Per Light)',
         per_light(off), pl, False),
        ('a black lamp beside a traced lamp (Per Light)',
         per_light(black), pl, False),
        ('a lamp with no lobe beside a traced lamp (Per Light)',
         per_light(nolobe), pl, True)]

    for label, make, kw, simulate in cases:
        # ---- the CPU road: the frame, the faces rasterised, the roles
        out = []
        for every in (False, True):
            st = _small(64, **kw)
            sc = BS._scene(make(), st)
            LI.clear_shadow_cache()
            built = []
            real_bvh = R._cached_bvh
            R._cached_bvh = lambda s, m: built.append(1) or real_bvh(s, m)
            try:
                with BS._spy() as calls:
                    if every:
                        with BS._bake_every_lamp():
                            img = np.asarray(R.render(sc, st))
                    else:
                        img = np.asarray(R.render(sc, st))
            finally:
                R._cached_bvh = real_bvh
            out.append((img, len(calls), sc, len(built)))
        (a, na, sc, nbvh), (b, nb, _sc2, _n2) = out
        other = sc.lights[1]
        check(f'{label}: the frame has a BVH, the lamp\'s map is not baked '
              '(the fork point baked it) and the frame is the every-map '
              'frame', nbvh >= 1 and other.shadow_map is None
              and LI.map_deferred(other) and na < nb
              and np.array_equal(a, b), f'{na} / {nb} faces')

        # ---- the GPU road: no shadow term, no traced fallback, no
        # refusal -- and what the early return is for: without it the
        # promised map reads as a request for traced shadows
        st3 = _small(64, **kw)
        sc3 = BS._scene(make(), st3)
        job, _g = _ray_job(sc3, st3)
        m = GSH._shadow_meta(job.lights[1], st3, job.bvh, want_atlas=False)
        with _promises_ignored():
            m3 = GSH._shadow_meta(job.lights[1], st3, job.bvh,
                                  want_atlas=False)
        check(f'{label}: its shadow meta is (None, None, None) -- no map, '
              'no rays, no refusal; the plan that ignores the promise '
              'would trace for it', m == (None, None, None)
              and isinstance(m3[0], dict) and bool(m3[0].get('ray'))
              and m3[2] is None, f'{str(m)[:30]} / {str(m3)[:40]}')
        if not simulate:
            continue
        st = _small(64, **kw)
        sim, cov, why, _metas = _plan(BS._scene(make(), st), st)
        st2 = _small(64, **kw)
        with BS._bake_every_lamp():
            sim2, _cov2, why2, _metas2 = _plan(BS._scene(make(), st2), st2)
        if not check(f'{label}: the frame plans', sim is not None
                     and sim2 is not None, f'{why} / {why2}'):
            continue
        cpu = a
        check(f'{label}: the simulated frame is the every-map simulated '
              'frame, bit for bit, and the CPU frame within the deferred '
              'bar', np.array_equal(sim, sim2)
              and float(np.abs(sim[cov] - cpu[cov][:, :3]).max()) < 6e-3,
              f'{float(np.abs(sim[cov] - cpu[cov][:, :3]).max()):.6f}')

    # ---- under a caster mask the traced fallback is a refusal of the
    # whole frame: a promised map must not be the reason
    for label, make in (('a Screen Spotlight', screen), ('a Power 0 lamp',
                                                         off)):
        def masked(st):
            sc = BS._scene(make(), st)
            sc.objects[2].cast_shadow = False
            return sc
        st = _small(64, ambient_occlusion=True)
        sim, cov, why, metas = _plan(masked(st), st)
        st2 = _small(64, ambient_occlusion=True)
        with BS._bake_every_lamp():
            sim2, _c, why2, _m = _plan(masked(st2), st2)
        check(f'{label} in a frame with a BVH and an object that casts no '
              'shadow: the frame plans (no refusal for the promised map) '
              'and is the every-map simulated frame',
              sim is not None and sim2 is not None
              and metas[1] == (None, None, None)
              and np.array_equal(sim, sim2), f'{why} / {why2}')
        st3 = _small(64, ambient_occlusion=True)
        job, g = _ray_job(masked(st3), st3)
        with _promises_ignored():
            GSH._PLAN_CACHE.clear()
            passes, why3, _atl = GSH.plan_frame(job, g)
        check(f'{label}: (the plan that ignores the promise refuses the '
              'frame by the caster mask)', passes is None
              and 'opts out of shadow casting' in str(why3), str(why3)[:90])

    # ---- the readers the rule does not name still get the map, on
    # demand, in a frame with a BVH: the ground plane under a Screen
    # Spotlight
    out = []
    for every in (False, True):
        st = _small(64, ambient_occlusion=True)
        sc = BS._scene(screen(), st)
        sc.world.ground_plane = True
        sc.world.ground_lighting = 1.0
        sc.world.ground_height = -0.5
        LI.clear_shadow_cache()
        if every:
            with BS._bake_every_lamp():
                out.append((np.asarray(R.render(sc, st)), sc))
        else:
            out.append((np.asarray(R.render(sc, st)), sc))
    (a, sc), (b, _sc) = out
    check('the ground plane under a Screen Spotlight, ambient occlusion '
          'on: its first lookup bakes the promised map (never a ray) and '
          'the frame is the every-map frame',
          sc.lights[1].shadow_map is not None and np.array_equal(a, b))

    # ---- nothing else moved: a lamp something reads keeps its map, and
    # a frame without a promise plans the terms it planned
    st = _small(64, shadow_default='PER_LIGHT')
    ls = [BS._lamp('POINT'), BS._lamp('SPOT', pos=(-3, -2, 4), name='S')]
    ls[0].shadow = 'RAY'
    sim, cov, why, metas = _plan(BS._scene(ls, st), st)
    check('Per Light, a traced lamp and a mapped one that lights: one ray '
          'term, one map term, as before', sim is not None
          and bool(metas[0][0].get('ray')) and metas[1][0] is not None
          and not metas[1][0].get('ray') and metas[1][2] is None, str(why))


def _pool_scene(st, k=0):
    """A sized point lamp (its lookup reads a pyramid), a Sun and a
    point lamp so far out that most of its faces are blank."""
    return BS._scene([
        BS._lamp('POINT', pos=(3.0 - 0.3 * k, -3.0, 5.0), radius=0.3),
        BS._lamp('SUN', pos=(1, 2, 6), name='S'),
        BS._lamp('POINT', pos=(40.0, 0.0, 3.0), name='Far', energy=9e4)],
        st)


def _plane_list(sc):
    out = []
    for l in sc.lights:
        sm = l.shadow_map
        if sm is None:
            continue
        out += [f.depth for f in BS._faces(sm)]
        out += list(getattr(sm, 'pyr', None) or ())
    return out


def test_e_the_worker_pool_shares_its_maps():
    """The pool's parent bakes once, but the maps travelled inside the
    scene's pickle: 154 MB down four pipes for two 2048 cubes, unpickled
    four times, and every worker built its own reach pyramids. They are
    handed over in one shared-memory segment now, the pyramids with
    them, and any failure falls back to the pipes by name."""
    from ..core import parallel as P
    from ..core import worker as WK
    work = getattr(P, 'SHARE_WORK', None)
    if not check('the hand-over counts its bytes (parallel.SHARE_WORK)',
                 work is not None):
        return
    if sys.version_info < (3, 13):
        keep = P._SHARE_OFF
        P._SHARE_OFF = None
        try:
            st = BS._settings(96)
            sc = _pool_scene(st)
            LI.clear_shadow_cache()
            R.prebake_shadows(sc, st)
            check('before Python 3.13 the maps stay on the pipes, by name',
                  P.share_maps(sc) is None and P._SHARE_OFF is not None
                  and '3.13' in P._SHARE_OFF, str(P._SHARE_OFF))
        finally:
            P._SHARE_OFF = keep
        return
    keep_off, keep_share = P._SHARE_OFF, P.SHARE_MAPS
    P._SHARE_OFF, P.SHARE_MAPS = None, True
    try:
        _pool_checks(P, WK, work)
    finally:
        P._SHARE_OFF, P.SHARE_MAPS = keep_off, keep_share
        P.shutdown()


def _pool_checks(P, WK, work):
    st = BS._settings(96, shadow_samples=4)
    st.resolution_x, st.resolution_y = 160, 120
    sc = _pool_scene(st)
    LI.clear_shadow_cache()
    whole = np.asarray(R.render(sc, st))
    LI.clear_shadow_cache()
    R.prebake_shadows(sc, st)
    carried = LI.build_map_pyramids(sc, st)
    check('the parent builds the pyramid of the one lamp whose lookup '
          'reads one (the sized point lamp; not the Sun\'s, not the far '
          'lamp\'s)', carried == 1
          and [getattr(l.shadow_map, 'pyr', None) is not None
               for l in sc.lights] == [True, False, False])
    plain = pickle.dumps(('scene', sc, st), protocol=pickle.HIGHEST_PROTOCOL)
    shared = P.share_maps(sc)
    if not check('the baked maps go into one shared segment',
                 shared is not None and shared.seg is not None):
        return
    try:
        payload = shared.dumps(('scene', sc, st))
        blanks = list(LI._BLANK_PLANES.values())
        real = [a for a in _plane_list(sc)
                if not any(a is b for b in blanks)]
        want = sum(a.nbytes for a in {id(a): a for a in real}.values())
        check('the segment holds every depth plane and pyramid block once '
              '(blank planes are not sent at all), and the scene\'s pickle '
              'no longer carries them',
              shared.nbytes == want and len(real) < len(_plane_list(sc))
              and len(payload) < len(plain) - 0.95 * want,
              f'{shared.nbytes} bytes shared; pickle {len(plain)} -> '
              f'{len(payload)}')

        # ---- the worker's side, in this interpreter
        LI.clear_shadow_cache()
        _k, sc_w, st_w = WK._loads(payload)
        mine, theirs = _plane_list(sc), _plane_list(sc_w)
        check('a worker reads the same maps and pyramids, bit for bit, as '
              'read-only views into the segment; a blank face is its own '
              'blank plane',
              len(mine) == len(theirs)
              and all(a.tobytes() == b.tobytes() and a.shape == b.shape
                      and a.dtype == b.dtype for a, b in zip(mine, theirs))
              and all(not b.flags.writeable for b in theirs)
              and all(any(b is p for p in LI._BLANK_PLANES.values())
                      or not b.flags.owndata for b in theirs)
              and any(any(b is p for p in LI._BLANK_PLANES.values())
                      for b in theirs)
              and len(WK._SEGMENTS) == 1)
        LI.adopt_shadow_maps(sc_w)
        _zero(SM.PYR_WORK)
        with BS._spy() as wcalls:
            band = np.asarray(R.render(sc_w, st_w, band=(40, 80)))
        check('its band rasterises no map and builds no pyramid (the fork '
              'point: one per worker and sized lamp), and is the in-'
              'process frame\'s rows', not wcalls
              and SM.PYR_WORK['pyramids'] == 0
              and np.array_equal(band, whole[40:80]),
              f'{len(wcalls)} faces, {SM.PYR_WORK["pyramids"]} pyramids')

        # ---- lifetime: the parent lets go, the worker's mapping holds
        name = shared.seg.name
        shared.release()
        shared.release()
        gone = True
        if not sys.platform.startswith('win'):
            from multiprocessing import shared_memory
            try:
                again = shared_memory.SharedMemory(name=name, track=False)
                again.close()
                gone = False
            except FileNotFoundError:
                pass
        check('the parent releases the segment (twice is harmless) and its '
              'name is gone; the worker\'s views still read the maps',
              gone and shared.seg is None
              and all(a.tobytes() == b.tobytes()
                      for a, b in zip(mine, _plane_list(sc_w))))
        # the next scene arrives: the worker unmaps the one it replaces
        del theirs, band
        sc_w = None
        WK._STATE['scene'] = None
        WK._FRESH.clear()
        WK._release_segments()
        check('a worker unmaps the segment of the scene it replaces',
              not WK._SEGMENTS and not WK._ZOMBIES,
              f'{len(WK._SEGMENTS)} mapped, {len(WK._ZOMBIES)} waiting')
    finally:
        shared.release()

    # ---- a segment that is not the one the scene names
    shared = P.share_maps(sc)
    try:
        bad = shared.dumps(('scene', sc, st)).replace(shared.token,
                                                      bytes(16))
        import io
        import struct
        got = WK._read(io.BytesIO(struct.pack('>I', len(bad)) + bad))
        check('a worker refuses a segment whose token is not the scene\'s '
              '-- as an answer, not by dying', got[0] == 'unreadable'
              and 'not the one the scene names' in got[1]
              and not WK._SEGMENTS, str(got)[:120])
    finally:
        shared.release()

    # ---- no shared memory here: named once, then the pipes
    said = []
    real_print = print
    real_cls = P.SharedMaps

    class Refused:
        def __init__(self, scene):
            raise OSError(28, 'No space left on device')
    P.SharedMaps = Refused
    import builtins
    builtins.print = lambda *a, **k: said.append(' '.join(map(str, a)))
    try:
        first = P.share_maps(sc)
        second = P.share_maps(sc)
    finally:
        builtins.print = real_print
        P.SharedMaps = real_cls
    check('when the segment cannot be made the hand-over says so once and '
          'stays on the pipes for the session', first is None
          and second is None and len(said) == 1
          and 'could not be shared' in said[0]
          and 'No space left' in said[0] and P._SHARE_OFF is not None,
          str(said)[:160])
    P._SHARE_OFF = None
    # a /dev/shm too small for the set (a container's 64 MB): refused
    # before a byte is written -- a tmpfs gives out its pages on first
    # write, and a full one answers with a bus error, not an exception
    import os
    import types
    real_statvfs = getattr(os, 'statvfs', None)
    said = []
    os.statvfs = lambda path: types.SimpleNamespace(f_bavail=10,
                                                    f_frsize=4096)
    builtins.print = lambda *a, **k: said.append(' '.join(map(str, a)))
    try:
        small = P.share_maps(sc)
    finally:
        builtins.print = real_print
        if real_statvfs is None:
            del os.statvfs
        else:
            os.statvfs = real_statvfs
    check('a /dev/shm without room for the maps twice over is refused by '
          'name before anything is written', small is None
          and len(said) == 1 and '/dev/shm has 0 MB free' in said[0],
          str(said)[:200])
    P._SHARE_OFF = None

    # ---- the real pool, when this interpreter can start one
    st = BS._settings(96, shadow_samples=4)
    st.resolution_x, st.resolution_y = 320, 240
    refs = []
    for k in range(2):
        LI.clear_shadow_cache()
        refs.append(np.asarray(R.render(_pool_scene(st, k), st)))
    LI.clear_shadow_cache()
    _zero(work)
    img, err = P.render_parallel(_pool_scene(st, 0), st, workers=2,
                                 scene_key='residue-0')
    if img is None:
        check('the worker pool renders (skipped: unavailable here)', True,
              str(err))
        return
    check('two worker processes reading the parent\'s maps from shared '
          'memory render the in-process frame, bitwise; nothing but the '
          'scene went down the pipes', np.array_equal(np.asarray(img),
                                                      refs[0])
          and work['shared'] == 1 and work['piped'] == 0
          and work['shared_bytes'] > 0 and work['pipe_bytes'] > 0
          and P._SHARE_OFF is None, str(dict(work)))
    s0, p0 = work['shared_bytes'], work['pipe_bytes']
    LI.clear_shadow_cache()
    img, err = P.render_parallel(_pool_scene(st, 1), st, workers=2,
                                 scene_key='residue-1')
    check('the next scene (the lamp moved: a new segment, the old one '
          'unmapped by each worker) renders its own in-process frame',
          img is not None and np.array_equal(np.asarray(img), refs[1])
          and work['shared'] == 2 and not np.array_equal(refs[0], refs[1]),
          str(err))
    # a worker that refuses the segment: by name, then the pipes
    real_dumps = P.SharedMaps.dumps
    P.SharedMaps.dumps = lambda self, obj: real_dumps(self, obj).replace(
        self.token, bytes(16))
    said = []
    import builtins
    builtins.print = lambda *a, **k: said.append(' '.join(map(str, a)))
    before = work['pipe_bytes']
    try:
        LI.clear_shadow_cache()
        img, err = P.render_parallel(_pool_scene(st, 0), st, workers=2,
                                     scene_key='residue-2')
    finally:
        builtins.print = real_print
        P.SharedMaps.dumps = real_dumps
    lines = [s for s in said if 'could not be shared' in s]
    check('a worker that cannot map the segment: the frame still comes '
          'from the pool, bitwise, with the maps sent through the pipes '
          '-- and one console line says why', img is not None
          and np.array_equal(np.asarray(img), refs[0])
          and work['piped'] == 1 and len(lines) == 1
          and P._SHARE_OFF is not None, f'{err} {lines[:1]}')
    check('(the same scene down the pipes is the shared upload\'s pickle '
          'plus the bytes that were shared)',
          work['pipe_bytes'] - before >= p0 + 0.95 * s0,
          f'{work["pipe_bytes"] - before} against {p0} + {s0}')
    LI.clear_shadow_cache()
    img, err = P.render_parallel(_pool_scene(st, 1), st, workers=2,
                                 scene_key='residue-3')
    check('...and the session stays on the pipes (the fork point\'s road)',
          img is not None and np.array_equal(np.asarray(img), refs[1])
          and work['piped'] == 2 and work['shared'] == 2)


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
    print('all R254 bake-residue checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
