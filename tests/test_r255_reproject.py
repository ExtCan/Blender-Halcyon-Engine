"""R255 (field): a moving view re-projected from the frames at rest.

The exact real-time road (gpu/realtime.py) refuses, by name, every frame
whose shading it cannot replay, and the user's scene was refused that way
("this frame navigates on drafts (the sky draws on the CPU (the Bryce Sky
Lab is evaluated on the CPU))"): every move of its view was a draft.
gpu/reproject.py draws such a view from KEY frames instead: the hardware
rasterises the scene under the wanted camera, one full-screen pass looks
every pixel's surface point up in the keys. Each test below fails on the
tree before this round (the module did not exist):

    (A) the pass            HAL_RT_REPROJECT on the stand-in is the NumPy
                            reference of this module, pixel for pixel, at
                            four moved cameras, one key and two
    (B) the trial           a key re-projected at its own camera is its own
                            picture; a key whose matrix is another camera's,
                            an upside-down picture, an upside-down ids
                            target are each refused by name and remembered
    (C) quality             an orbit from one key is near the standard
                            road's frame; a second key from the far side
                            brings an in-between view nearer
    (D) the backdrop        a pure rotation re-projects the sky and the
                            geometry within bilinear error
    (E) lifetime            release() gives back every target and texture
                            by the device layer's rules
    (F) verdicts            a geometry pass that raises, an upload that
                            fails, a busy main thread: each named, and
                            remembered as the kit's are (or not)
    (H) which sample        R255 (field): a surface the key saw hidden
                            behind another takes none of its colour; a
                            neighbouring triangle of the same surface
                            still gives its sample; a triangle seen from
                            its back takes nothing of its front's pixels
    (I) the post chain      R255 (field): a key is the frame as shown; a
                            stage that moves its pixels after they are
                            rendered arms no re-projector, by the stage's
                            name; the pairing holds under Preview Scale

    python -m halcyon.tests.test_r255_reproject
"""

import contextlib
import copy
import io
import math
import sys
import traceback
import types

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_realtime as RT5
from ..core import render as R
from ..gpu import device
from ..gpu import gbuffer as GB
from ..gpu import marshal
from ..gpu import realtime as RTM
from ..gpu import reproject as RP

FAILS = []
NS = types.SimpleNamespace
W, H = RT5.W, RT5.H
CAM_A, CAM_B, CAM_C = RT5.CAM_A, RT5.CAM_B, RT5.CAM_C
CAM_FAR, CAM_SIDE = RT5.CAM_FAR, RT5.CAM_SIDE
AIM = RT5.AIM
F32 = np.float32


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ------------------------------------------------------------------ helpers


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def _shown(sc, st, pos, aim=None):
    """The standard road's frame at `pos`, as the viewport shows it."""
    pic, _rec, _facts = _quiet(RT5._frame, sc, st, pos, aim=aim)
    return np.asarray(pic, np.float32)


def _cam(sc, pos, aim=None):
    cam = copy.copy(sc.camera)
    cam.matrix_world = RT5.look_at_matrix(pos, AIM if aim is None else aim)
    return cam


def _orbit(pos, deg):
    a = math.radians(deg)
    x, y, z = pos
    return (x * math.cos(a) - y * math.sin(a),
            x * math.sin(a) + y * math.cos(a), z)


def _arm(sc, st, pos=CAM_A, prior=None, picture=None, aim=None, out=None,
         raster=None):
    """(re-projector, why, out, picture) for a key at `pos`."""
    pic = _shown(sc, st, pos, aim=aim) if picture is None else picture
    sc.camera.matrix_world = RT5.look_at_matrix(pos, AIM if aim is None
                                                else aim)
    out = device.Target(W, H) if out is None else out
    rp, why = _quiet(RP.arm_reprojector, sc, st, pic, out, raster=raster,
                     prior=prior)
    return rp, why, out, pic


def _within(a, b, tol=0.05):
    d = np.abs(np.asarray(a, F32)[:, :, :3] - np.asarray(b, F32)[:, :, :3])
    return float(np.mean(d.max(axis=2) <= tol))


@contextlib.contextmanager
def _spy_draws():
    """Every draw_many the re-projector submits: [(uniforms, samplers)]."""
    seen = []
    real = device.draw_many

    def spy(draws, read=None, read_region=None):
        for d in draws:
            if getattr(d[0], 'name', '') == RP.NAME:
                seen.append((dict(d[1]), dict(d[2])))
        return real(draws, read=read, read_region=read_region)

    device.draw_many = spy
    try:
        yield seen
    finally:
        device.draw_many = real


# ------------------------------------------------------- the NumPy reference


def _pix(tex):
    return np.asarray(tex.pixels, F32)


def _fetch(arr, x, y):
    """texelFetch: integer coordinates, clamped (the simulator's rule)."""
    h, w = arr.shape[:2]
    return arr[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]


def _dot(a, b):
    return np.sum(np.asarray(a, F32) * np.asarray(b, F32), axis=-1)


def reference(ids, keys, table, uniforms):
    """HAL_RT_REPROJECT in NumPy, statement for statement in float32:
    (H, W, 4). `ids` is this frame's ids target (H, W, 4); `keys` the
    keys newest first, each {'pic', 'kids', 'atl', 'par'} as arrays;
    `table` the fallback table; `uniforms` the pass's push constants."""
    ids = np.asarray(ids, F32)
    h, w = ids.shape[:2]
    u = {k: (np.asarray(v, F32) if isinstance(v, tuple) else F32(v))
         for k, v in uniforms.items()}
    snap, shift, size_s = u['hal_rp_raster']
    far = u['hal_rp_far']
    yy, xx = np.mgrid[0:h, 0:w]
    xx, yy = xx.ravel(), yy.ravel()
    n = xx.size
    cur = ids[yy, xx]
    cov = cur[:, 3] >= F32(0.0)
    tri = np.floor(cur[:, 3] + F32(0.5)).astype(F32)
    b = cur[:, :3]
    col = np.tile(u['hal_rp_back'][None, :], (n, 1)).astype(F32)
    found = np.zeros(n, bool)
    got = np.zeros((n, 3), F32)

    def par(k, i):
        return keys[k]['par'][0, i]

    def pos(k, t, corner):
        side = int(par(k, 5)[0])
        index = np.clip((t.astype(np.int64) * 3 + corner) * GB.SLOTS
                        + GB.POSITION, 0, side * side - 1)
        return keys[k]['atl'].reshape(-1, 4)[index][:, :3]

    def rows(k, p):
        q = np.concatenate([p, np.ones((p.shape[0], 1), F32)], 1)
        return np.stack([_dot(par(k, i)[None, :], q) for i in range(4)], 1)

    def snapped(k, c):
        c = c.copy()
        kh, kw = keys[k]['kids'].shape[:2]
        sz = np.array([kw, kh], F32)
        if snap > 0.0 or shift != 0.0:
            m = c[:, 3] > F32(0.00001)
            s = (c[:, :2] / c[:, 3:4] * F32(0.5) + F32(0.5)) * sz
            if snap > 0.0:
                s = np.floor(s / snap + F32(0.5)) * snap
            s = s + shift
            xy = (s / sz * F32(2.0) - F32(1.0)) * c[:, 3:4]
            c[m, :2] = xy[m]
        return c

    def cut_at(c):
        g = F32(RP.GUARD_BAND)
        return ((c[:, 2] + c[:, 3] < F32(0.00001))
                | (np.abs(c[:, 0]) > g * c[:, 3])
                | (np.abs(c[:, 1]) > g * c[:, 3]))

    def step(k, tri, b, s, reach):
        kids = keys[k]['kids']
        kh, kw = kids.shape[:2]
        fl = np.floor(s)
        fl = np.where(np.isfinite(fl), fl, 0.0)
        ax = np.clip(fl[:, 0].astype(np.int64), 0, kw - 1)
        ay = np.clip(fl[:, 1].astype(np.int64), 0, kh - 1)
        kk = _fetch(kids, ax, ay)
        ok = np.floor(kk[:, 3] + F32(0.5)) == tri
        kx = _fetch(kids, np.minimum(ax + 1, kw - 1), ay)
        alt = (ax + 1 > kw - 1) | (np.floor(kx[:, 3] + F32(0.5)) != tri)
        kx = np.where(alt[:, None], _fetch(kids, np.maximum(ax - 1, 0), ay),
                      kx)
        ox = np.where(alt, F32(-1.0), F32(1.0)).astype(F32)
        ky = _fetch(kids, ax, np.minimum(ay + 1, kh - 1))
        alt = (ay + 1 > kh - 1) | (np.floor(ky[:, 3] + F32(0.5)) != tri)
        ky = np.where(alt[:, None], _fetch(kids, ax, np.maximum(ay - 1, 0)),
                      ky)
        oy = np.where(alt, F32(-1.0), F32(1.0)).astype(F32)
        ok &= (np.floor(kx[:, 3] + F32(0.5)) == tri) \
            & (np.floor(ky[:, 3] + F32(0.5)) == tri)
        dx = (kx[:, :2] - kk[:, :2]) * ox[:, None]
        dy = (ky[:, :2] - kk[:, :2]) * oy[:, None]
        det = dx[:, 0] * dy[:, 1] - dy[:, 0] * dx[:, 1]
        ok &= ~(np.abs(det) <= F32(1e-12))
        r2 = b[:, :2] - kk[:, :2]
        dl = np.stack([r2[:, 0] * dy[:, 1] - dy[:, 0] * r2[:, 1],
                       dx[:, 0] * r2[:, 1] - dx[:, 1] * r2[:, 0]], 1) \
            / det[:, None]
        dl = np.minimum(np.maximum(dl, -reach[:, None]), reach[:, None])
        sr = np.stack([ax, ay], 1).astype(F32) + F32(0.5) + dl
        return np.where(ok[:, None], sr, s)

    def bilinear(k, s):
        pic = keys[k]['pic']
        kh, kw = pic.shape[:2]
        f = s - F32(0.5)
        f0 = np.floor(f)
        t = f - f0
        fi = f0.astype(np.int64)
        x0 = np.clip(fi[:, 0], 0, kw - 1)
        y0 = np.clip(fi[:, 1], 0, kh - 1)
        x1 = np.clip(fi[:, 0] + 1, 0, kw - 1)
        y1 = np.clip(fi[:, 1] + 1, 0, kh - 1)
        c00 = _fetch(pic, x0, y0)[:, :3]
        c10 = _fetch(pic, x1, y0)[:, :3]
        c01 = _fetch(pic, x0, y1)[:, :3]
        c11 = _fetch(pic, x1, y1)[:, :3]
        lo = c00 + (c10 - c00) * t[:, 0:1]
        up = c01 + (c11 - c01) * t[:, 0:1]
        return lo + (up - lo) * t[:, 1:2]

    def keep(k, ax, ay, tri, p, tol):
        kk = _fetch(keys[k]['kids'], ax, ay)
        ok = kk[:, 3] >= F32(0.0)
        kt = np.floor(kk[:, 3] + F32(0.5)).astype(F32)
        q0 = pos(k, kt, 0)
        nk = np.cross(pos(k, kt, 1) - q0, pos(k, kt, 2) - q0).astype(F32)
        ln = np.sqrt(np.maximum(_dot(nk, nk), F32(0.0)))
        near = ~(np.abs(_dot(nk, p - q0)) > tol * ln)
        ok &= (kt == tri) | near
        return np.where(ok, F32(1.0), F32(0.0)).astype(F32)

    def filtered(k, s, tri, p, tol):
        pic = keys[k]['pic']
        kh, kw = pic.shape[:2]
        f = s - F32(0.5)
        f0 = np.floor(f)
        t = f - f0
        fi = np.where(np.isfinite(f0), f0, 0.0).astype(np.int64)
        x0 = np.clip(fi[:, 0], 0, kw - 1)
        y0 = np.clip(fi[:, 1], 0, kh - 1)
        x1 = np.clip(fi[:, 0] + 1, 0, kw - 1)
        y1 = np.clip(fi[:, 1] + 1, 0, kh - 1)
        one = F32(1.0)
        w00 = (one - t[:, 0]) * (one - t[:, 1]) * keep(k, x0, y0, tri, p, tol)
        w10 = t[:, 0] * (one - t[:, 1]) * keep(k, x1, y0, tri, p, tol)
        w01 = (one - t[:, 0]) * t[:, 1] * keep(k, x0, y1, tri, p, tol)
        w11 = t[:, 0] * t[:, 1] * keep(k, x1, y1, tri, p, tol)
        total = w00 + w10 + w01 + w11
        fl = np.floor(s)
        fl = np.where(np.isfinite(fl), fl, 0.0).astype(np.int64)
        nearest = _fetch(pic, np.clip(fl[:, 0], 0, kw - 1),
                         np.clip(fl[:, 1], 0, kh - 1))[:, :3]
        c00 = _fetch(pic, x0, y0)[:, :3]
        c10 = _fetch(pic, x1, y0)[:, :3]
        c01 = _fetch(pic, x0, y1)[:, :3]
        c11 = _fetch(pic, x1, y1)[:, :3]
        mix = (c00 * w00[:, None] + c10 * w10[:, None] + c01 * w01[:, None]
               + c11 * w11[:, None]) / total[:, None]
        return np.where((total <= F32(0.000001))[:, None], nearest, mix)

    def inside(k, s):
        kh, kw = keys[k]['kids'].shape[:2]
        return ((s[:, 0] >= 0.0) & (s[:, 1] >= 0.0) & (s[:, 0] < F32(kw))
                & (s[:, 1] < F32(kh)))

    def kids_at(k, s):
        kh, kw = keys[k]['kids'].shape[:2]
        si = s.astype(np.int64)
        return _fetch(keys[k]['kids'], np.clip(si[:, 0], 0, kw - 1),
                      np.clip(si[:, 1], 0, kh - 1))

    with np.errstate(all='ignore'):
        # ---- covered pixels: the keys in order, then the table
        for k in range(len(keys)):
            todo = cov & ~found
            v0, v1, v2 = (pos(k, tri, c) for c in range(3))
            p = v0 * b[:, 0:1] + v1 * b[:, 1:2] + v2 * b[:, 2:3]
            nt = np.cross(v1 - v0, v2 - v0).astype(F32)
            ek = par(k, 6)
            sk = _dot(nt, ek[:3] - p * ek[3])
            sc = _dot(nt, u['hal_rp_eye'] - p * u['hal_rp_eyew'])
            facing = ~(((sk < F32(0.0)) & (sc > F32(0.0)))
                       | ((sk > F32(0.0)) & (sc < F32(0.0))))
            u0, u1, u2 = rows(k, v0), rows(k, v1), rows(k, v2)
            cut = np.zeros(n, bool)
            if snap > 0.0:
                cut = cut_at(u0) | cut_at(u1) | cut_at(u2)
            c_un = u0 * b[:, 0:1] + u1 * b[:, 1:2] + u2 * b[:, 2:3]
            c_sn = snapped(k, u0) * b[:, 0:1] + snapped(k, u1) * b[:, 1:2] \
                + snapped(k, u2) * b[:, 2:3]
            c = np.where(cut[:, None], c_un, c_sn)
            add = np.where(cut[:, None], shift, F32(0.0)).astype(F32)
            kh, kw = keys[k]['kids'].shape[:2]
            sz = np.array([kw, kh], F32)
            s = (c[:, :2] / c[:, 3:4] * F32(0.5) + F32(0.5)) * sz + add
            reach = np.where(cut, snap + F32(1.0), F32(0.0)).astype(F32)
            ok = todo & facing & (c[:, 3] > F32(0.00001))
            ok &= ~((s[:, 0] < -reach) | (s[:, 1] < -reach)
                    | (s[:, 0] >= F32(kw) + reach)
                    | (s[:, 1] >= F32(kh) + reach))
            fl = np.floor(s)
            fl = np.where(np.isfinite(fl), fl, 0.0)
            ax = np.clip(fl[:, 0].astype(np.int64), 0, kw - 1)
            ay = np.clip(fl[:, 1].astype(np.int64), 0, kh - 1)
            kids = keys[k]['kids']
            kk = _fetch(kids, ax, ay)
            ok &= kk[:, 3] >= F32(0.0)
            kt = np.floor(kk[:, 3] + F32(0.5)).astype(F32)
            tol = F32(RP.PX_TOL) * par(k, 5)[1] * c[:, 3] \
                + F32(RP.SCENE_TOL) * size_s
            ok &= keep(k, ax, ay, tri, p, tol) >= F32(0.5)
            # the cut triangle's two steps of the local inverse
            ref = cut & (kt == tri)
            s = np.where(ref[:, None], step(k, tri, b, s, reach), s)
            s = np.where(ref[:, None], step(k, tri, b, s, reach), s)
            ok &= inside(k, s)
            got[ok] = filtered(k, s, tri, p, tol)[ok]
            found |= ok
        side = int(u['hal_rp_tside'])
        ti = np.clip(tri.astype(np.int64), 0, side * side - 1)
        fb = np.asarray(table, F32).reshape(-1, 4)[ti][:, :3]
        surf = np.where(found[:, None], got, fb)
        col[cov] = surf[cov]
        # ---- the backdrop: the view direction in each key
        ndc = (np.stack([xx, yy], 1).astype(F32) + F32(0.5)) \
            / np.array([w, h], F32) * F32(2.0) - F32(1.0)
        r = [u[f'hal_rp_r{i}'] for i in range(4)]
        wv = [u[f'hal_rp_w{i}'] for i in range(4)]
        a3 = np.concatenate([ndc, np.full((n, 1), -1.0, F32)], 1)
        z3 = np.concatenate([ndc, np.full((n, 1), 1.0, F32)], 1)
        an = _dot(r[3][None, :], a3) + wv[3]
        zn = _dot(r[3][None, :], z3) + wv[3]
        pa = np.stack([_dot(r[i][None, :], a3) + wv[i] for i in range(3)],
                      1) / an[:, None]
        pz = np.stack([_dot(r[i][None, :], z3) + wv[i] for i in range(3)],
                      1) / zn[:, None]
        dv = pz - pa
        d = dv / np.sqrt(np.maximum(_dot(dv, dv), F32(1e-30)))[:, None]
        bfound = np.zeros(n, bool)
        for k in range(len(keys)):
            e = par(k, 4)[:3]
            r0, r1, r3 = par(k, 0), par(k, 1), par(k, 3)
            cw = _dot(r3[None, :3], d) + (_dot(r3[:3], e) + r3[3]) / far
            cx = _dot(r0[None, :3], d) + (_dot(r0[:3], e) + r0[3]) / far
            cy = _dot(r1[None, :3], d) + (_dot(r1[:3], e) + r1[3]) / far
            kh, kw = keys[k]['kids'].shape[:2]
            sz = np.array([kw, kh], F32)
            s = (np.stack([cx, cy], 1) / cw[:, None] * F32(0.5) + F32(0.5)) \
                * sz
            ok = ~cov & ~bfound & (cw > F32(0.00001)) & inside(k, s)
            ok &= ~(kids_at(k, s)[:, 3] >= F32(0.0))
            col[ok] = bilinear(k, s)[ok]
            bfound |= ok
        col = np.where(np.isnan(col), F32(0.0), col)
        col = np.where(np.isinf(col), np.where(col > 0, F32(1.0), F32(0.0)),
                       col)
        col = np.clip(col, F32(-65504.0), F32(65504.0))
    out = np.ones((n, 4), F32)
    out[:, :3] = col
    return out.reshape(h, w, 4)


def _ref_of(rp, uni, samplers):
    """The reference's inputs from what the pass was handed."""
    keys = []
    for k in range(len(rp.keys)):
        keys.append({'pic': _pix(samplers[f'hal_rp_pic_{k}']),
                     'kids': _pix(samplers[f'hal_rp_kids_{k}']),
                     'atl': _pix(samplers[f'hal_rp_atl_{k}']),
                     'par': _pix(samplers[f'hal_rp_par_{k}'])})
    return reference(_pix(samplers['hal_rp_ids']), keys,
                     _pix(samplers['hal_rp_table']), uni)


# ------------------------------------------------------------ (A) the pass


#: the looks the pass is held to: the default, and one that exercises
#: every raster fact a key's projection repeats (a vertex snap, the
#: pixel-centre shift, culling, 16-bit depth)
LOOKS_A = (('the default look', {}),
           ('a snapped, shifted, culled look',
            dict(vertex_snap=True, vertex_snap_grid=4.0,
                 pixel_center='INTEGER_D3D', backface_cull=True,
                 depth_precision=16)))


def test_a1_the_pass_is_the_reference_at_four_moved_cameras():
    for label, kw in LOOKS_A:
        st = RT5._settings(**kw)
        sc = RT5._scene(st)
        with fakedevice.installed():
            _a1_look(label, sc, st)


def _a1_look(label, sc, st):
    rp, why, out, _pic = _arm(sc, st, CAM_A)
    check(f'{label}: a key arms on the demo scene', rp is not None,
          f'{why} (trial share {getattr(rp, "trial_share", None)})')
    if rp is None:
        return
    cams = (CAM_B, CAM_C, _orbit(CAM_A, 10.0), _orbit(CAM_A, -25.0))
    for nkeys in (1, 2):
        if nkeys == 2:
            rp2, why2, _o, _p = _arm(sc, st, CAM_SIDE, prior=rp, out=out)
            check(f'{label}: a second key joins the same re-projector',
                  rp2 is rp and len(rp.keys) == 2, str(why2))
            if rp2 is None:
                return
        worst, n_ok, n_cov = 0.0, 0, 0
        for pos in cams:
            with _spy_draws() as seen:
                ok, info = rp.draw(_cam(sc, pos), out, read_after=0)
            if not ok or not seen:
                check(f'{label}, {nkeys} key(s): the pass draws at {pos}',
                      False, str(info)[:300])
                continue
            uni, samp = seen[-1]
            ref = _ref_of(rp, uni, samp)
            d = float(np.abs(info['final'] - ref).max())
            worst = max(worst, d)
            n_ok += d <= 1e-4
            n_cov += int(np.sum(np.asarray(
                samp['hal_rp_ids'].pixels)[:, :, 3] >= 0))
        check(f'{label}, {nkeys} key(s): the pass on the stand-in is the '
              'NumPy reference within 1e-4 on every pixel at four moved '
              'cameras', n_ok == len(cams) and n_cov > 0,
              f'largest difference {worst:.2e}')
    rp.release()


# ------------------------------------------------------------ (B) the trial


def _edges(ids):
    """Pixels within one pixel of a change of triangle (silhouettes and
    the edges between triangles)."""
    t = np.round(np.asarray(ids)[:, :, 3])
    e = np.zeros(t.shape, bool)
    e[:, 1:] |= t[:, 1:] != t[:, :-1]
    e[:, :-1] |= t[:, 1:] != t[:, :-1]
    e[1:, :] |= t[1:, :] != t[:-1, :]
    e[:-1, :] |= t[1:, :] != t[:-1, :]
    return e


def test_b1_a_key_at_its_own_camera_is_its_own_picture():
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed():
        rp, why, out, pic = _arm(sc, st, CAM_A)
        check('the key arms', rp is not None, str(why))
        if rp is None:
            return
        ok, info = rp.draw(None, out, read_after=0, read_ids=True)
        d = np.abs(info['final'][:, :, :3] - pic[:, :, :3]).max(axis=2)
        bad = d > RTM.TRIAL_TOL
        edge = _edges(info['ids'])
        check('re-projected at its own camera, the key is its own picture '
              'but for silhouette pixels', ok and not (bad & ~edge).any()
              and float(bad.mean()) <= RP.TRIAL_SHARE_RP,
              f'{int(bad.sum())} pixels apart, {int((bad & ~edge).sum())} '
              f'of them off an edge; the trial measured '
              f'{rp.trial_share * 100.0:.2f}%')
        check('a re-projector has a structure of its own, never a kit\'s',
              rp.sig[0] == 'reproject' and rp.sig not in
              RTM._session()['refused'], str(rp.sig))
        rp.release()


def _mutant(label, make, expect_flip=None):
    """Arm with wrong inputs: (why, remembered, rearmed why)."""
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed() as dev:
        pic = _shown(sc, st, CAM_A)
        sc.camera.matrix_world = RT5.look_at_matrix(CAM_A, AIM)
        out = device.Target(W, H)
        live0 = sum(1 for t in dev.targets if not t.freed)
        rp, why = make(dev, sc, st, pic, out)
        dev.mesh_quirk = None
        live1 = sum(1 for t in dev.targets if not t.freed)
        sig = RP.structure(RP.plain_raster(st))
        remembered = RTM._session()['refused'].get(sig)
        # the next key of the same structure, with RIGHT inputs, is
        # refused from memory
        rp2, why2 = _quiet(RP.arm_reprojector, sc, st, pic, out)
        check(f'{label}: the trial refuses it, by name',
              rp is None and 'differs from its own picture' in str(why),
              str(why))
        check(f'{label}: remembered for the structure, and the next key '
              'of it is refused from memory without a draw',
              remembered == why and rp2 is None and why2 == why, str(why2))
        check(f'{label}: what the refused key made is given back',
              live1 == live0, f'{live1} targets live where {live0} were')


def test_b2_the_trial_refuses_a_key_of_another_camera():
    def make(dev, sc, st, pic, out):
        # the key's ids are drawn at CAM_A, its picture is CAM_A's; the
        # rows the pass projects with are CAM_B's
        sc2 = copy.copy(sc)
        sc2.camera = _cam(sc, CAM_B)
        _v, _p, vp_b, _e = R.view_setup(sc2, st, W, H)
        real = RP.pack_params
        RP.pack_params = lambda vp, eye, side, *wh: real(vp_b, eye, side,
                                                         *wh)
        try:
            return _quiet(RP.arm_reprojector, sc, st, pic, out)
        finally:
            RP.pack_params = real
    _mutant("a key whose matrix is another camera's", make)


def test_b3_the_trial_refuses_an_upside_down_picture():
    def make(dev, sc, st, pic, out):
        # the picture crosses to the driver upside down: the texel rows
        # of the uploaded picture are not those of the ids target
        real = device.upload

        def flipped(img):
            a = np.asarray(img)
            if a.ndim == 3 and a.shape[:2] == (H, W):
                a = np.ascontiguousarray(a[::-1])
            return real(a)
        device.upload = flipped
        try:
            return _quiet(RP.arm_reprojector, sc, st, pic, out)
        finally:
            device.upload = real
    _mutant('an upside-down picture', make)


def test_b4_the_trial_refuses_an_upside_down_ids_target():
    def make(dev, sc, st, pic, out):
        # the session believes the driver draws upright; this one draws
        # every geometry pass upside down
        RTM._session()['flip'] = (False, 1.0)
        dev.mesh_quirk = lambda p: np.ascontiguousarray(p[::-1])
        return _quiet(RP.arm_reprojector, sc, st, pic, out)
    _mutant('an upside-down ids target', make)


def test_b5_an_upside_down_driver_is_found_before_the_first_key():
    """The convention the pass stands on: a texel of an ids target is the
    CPU's array row once the session's orientation is found -- here on a
    driver that draws upside down, by the re-projector's own question
    when no kit asked it first."""
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed() as dev:
        dev.mesh_quirk = lambda p: np.ascontiguousarray(p[::-1])
        rp, why, out, pic = _arm(sc, st, CAM_A)
        check('an upside-down driver: the orientation is found and the key '
              'arms', rp is not None and RTM._session()['flip'] is not None
              and RTM._session()['flip'][1] < 0.0,
              f'{why}; flip {RTM._session()["flip"]}')
        if rp is not None:
            ok, info = rp.draw(_cam(sc, CAM_B), out, read_after=0)
            ref = _shown(sc, st, CAM_B)
            check('... and a moved view is drawn upright',
                  ok and _within(info['final'], ref)
                  > _within(info['final'][::-1], ref) + 0.2,
                  f'{_within(info["final"], ref):.3f} upright, '
                  f'{_within(info["final"][::-1], ref):.3f} flipped')
            rp.release()


def test_b5b_a_driver_that_samples_a_fraction_of_a_pixel_away_is_taken():
    """R255 (field). The first scene of any size on a real driver was
    refused by the exact road's trial for "a barycentric gap of 0.307":
    a driver's vertices sit on a sub-pixel grid, and across a sliver
    that moves the barycentrics by tenths and the surface point by
    nothing a pixel shows. The re-projector asks the same question when
    no kit asked first, and had been written with the same limit. A
    driver whose ids pass samples 0.4 of a pixel from the CPU's sample
    point stands in for it here: taken; one that samples six pixels away
    is another picture, and refused."""
    from ..core import raster as RA
    st = RT5._settings()
    sc = RT5._scene(st)
    mesh = sc.mesh
    for px, taken in ((0.4, True), (6.0, False)):
        with fakedevice.installed() as dev:
            sc.camera.matrix_world = RT5.look_at_matrix(CAM_A, AIM)
            ra = RP.plain_raster(st, sc)
            _view, _proj, vp, _eye = R.view_setup(sc, st, W, H)

            def drawn(shift):
                gb = RA.rasterize(
                    np.asarray(mesh.verts, np.float32),
                    np.asarray(mesh.tris), np.asarray(vp, np.float32),
                    W, H, cull=str(ra['cull']), snap=float(ra['snap']),
                    depth_bits=int(ra['depth_bits']),
                    subset=ra.get('subset'),
                    opts=RA.RasterOpts(pixel_shift=float(ra['shift'])
                                       + float(shift)))
                return GB.pack_ids(gb)

            true, off = drawn(0.0), drawn(px)
            hit = [0]

            def quirk(p, true=true, off=off, hit=hit):
                # while the orientation is being asked, the key camera's
                # own pass, upright, is answered off-centre (the candidates
                # that turn the picture over are left as drawn). The
                # barycentric gap is what this stand-in is for: 0.4 of a
                # pixel is far more than a driver's sub-pixel grid moves a
                # sample, so every later pass is the true one
                if RTM._session()['flip'] is None \
                        and p.shape == true.shape \
                        and np.array_equal(p[:, :, 3], true[:, :, 3]):
                    hit[0] += 1
                    return off.copy()
                return p

            dev.mesh_quirk = quirk
            _s, gap = RTM._ids_share(off, true)
            rp, why, _out, _pic = _arm(sc, st, CAM_A)
            if taken:
                check('a driver that samples 0.4 of a pixel away '
                      '(barycentrics %.2f apart): the orientation is found '
                      'and the key arms' % gap,
                      hit[0] >= 1 and gap > 0.05 and rp is not None
                      and RTM._session()['flip'] is not None,
                      f'{why}; passes answered off-centre {hit[0]}')
            else:
                check('... one that samples six pixels away is refused, by '
                      'name', hit[0] >= 1 and rp is None
                      and 'differs from the CPU' in str(why), str(why))
            if rp is not None:
                rp.release()


def test_b6_a_picture_of_another_camera_is_told_by_its_own_gbuffer():
    """What the trial cannot see (a key at its own camera returns its
    picture whatever it shows): a picture paired with the wrong camera.
    Where the caller holds the G-buffer the picture was shaded from (a
    recorded refine), the key's hardware ids must show its surface
    points."""
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed() as dev:
        pic, rec, _f = _quiet(RT5._frame, sc, st, CAM_A, record=True)
        cpu = [p for _t, k, p in rec.notes.values()
               if k == 'ids' and p is not None]
        check('the recorded refine kept its G-buffer', len(cpu) == 1)
        if not cpu:
            return
        out = device.Target(W, H)
        live0 = sum(1 for t in dev.targets if not t.freed)
        sc.camera.matrix_world = RT5.look_at_matrix(CAM_B, AIM)
        rp, why = _quiet(RP.arm_reprojector, sc, st, pic, out,
                         cpu_ids=cpu[0])
        live1 = sum(1 for t in dev.targets if not t.freed)
        check("a picture paired with another camera is refused, by name, "
              'and nothing is remembered', rp is None
              and "not of the scene's camera" in str(why)
              and not RTM._session()['refused'] and live1 == live0,
              f'{why}; {live1} targets live where {live0} were')
        sc.camera.matrix_world = RT5.look_at_matrix(CAM_A, AIM)
        rp, why = _quiet(RP.arm_reprojector, sc, st, pic, out,
                         cpu_ids=cpu[0])
        check('... and the right pairing arms', rp is not None, str(why))
        if rp is not None:
            rp.release()


# ------------------------------------------------------------- (C) quality

#: measured on the demo scene at 80 x 60 (the shares of pixels within
#: 0.05 of the standard road's frame): an orbit of +10 degrees from one
#: key 0.719, of -10 degrees 0.702, where the key's picture itself is
#: 0.652; a key at +90 degrees lifts the view at +45 from 0.626 to 0.686.
#: The floor's checker aliases at this size, and no resampling of an
#: aliased picture is the next aliased picture: the shares are what the
#: re-projection is held to, with a margin
ORBIT_SHARE = 0.70
SHARE_MARGIN = 0.03


def test_c1_an_orbit_from_one_key_is_near_the_standard_road():
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed():
        rp, why, out, pic = _arm(sc, st, CAM_A)
        check('the key arms', rp is not None, str(why))
        if rp is None:
            return
        for deg in (10.0, -10.0):
            pos = _orbit(CAM_A, deg)
            ref = _shown(sc, st, pos)
            ok, info = rp.draw(_cam(sc, pos), out, read_after=0)
            got = _within(info['final'], ref) if ok else 0.0
            alone = _within(pic, ref)
            check(f'an orbit of {deg:+.0f} degrees from one key is within '
                  f'0.05 of the standard road on {ORBIT_SHARE - SHARE_MARGIN:.2f}'
                  ' of pixels or more, and nearer than the key itself',
                  got >= ORBIT_SHARE - SHARE_MARGIN and got > alone + 0.03,
                  f'{got:.3f} (the key unmoved: {alone:.3f})')
        rp.release()


def test_c2_a_second_key_from_the_far_side_brings_a_view_nearer():
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed():
        mid, far = _orbit(CAM_A, 45.0), _orbit(CAM_A, 90.0)
        ref = _shown(sc, st, mid)
        rp, why, out, _pic = _arm(sc, st, CAM_A)
        check('the first key arms', rp is not None, str(why))
        if rp is None:
            return
        ok1, i1 = rp.draw(_cam(sc, mid), out, read_after=0)
        one = _within(i1['final'], ref) if ok1 else 0.0
        rp2, why2, _o, _p = _arm(sc, st, far, prior=rp, out=out)
        check('the far key joins it', rp2 is rp and len(rp.keys) == 2,
              str(why2))
        if rp2 is None:
            return
        ok2, i2 = rp.draw(_cam(sc, mid), out, read_after=0)
        two = _within(i2['final'], ref) if ok2 else 0.0
        check('a view between the two keys is nearer the standard road '
              'with both', two >= one + 0.03, f'{one:.3f} -> {two:.3f}')
        # KEYS_MAX: a third key drops the oldest
        rp3, why3, _o, _p = _arm(sc, st, CAM_B, prior=rp, out=out)
        check(f'a third key drops the oldest: {RP.KEYS_MAX} kept, newest '
              'first', rp3 is rp and len(rp.keys) == RP.KEYS_MAX
              and np.allclose(rp.keys[1].eye, np.asarray(far, np.float32),
                              atol=1e-4), str(why3))
        rp.release()


# ----------------------------------------------------------- (D) the backdrop


def _rotation_map(vp_cur, vp_key, w, h):
    """Where each pixel centre of the current view lands in the key's
    when the two share their eye (a pure rotation): (H, W, 2), float64."""
    yy, xx = np.mgrid[0:h, 0:w]
    ndc = np.stack([(xx + 0.5) / w * 2.0 - 1.0, (yy + 0.5) / h * 2.0 - 1.0],
                   axis=2)
    inv = np.linalg.inv(np.asarray(vp_cur, np.float64))

    def un(z):
        p = np.concatenate([ndc, np.full((h, w, 1), z), np.ones((h, w, 1))],
                           2) @ inv.T
        return p[:, :, :3] / p[:, :, 3:4]
    d = un(1.0) - un(-1.0)
    c = np.concatenate([d, np.zeros((h, w, 1))], 2) \
        @ np.asarray(vp_key, np.float64).T
    return (c[:, :, :2] / c[:, :, 3:4] * 0.5 + 0.5) * np.array([w, h])


def _bilinear(pic, s):
    h, w = pic.shape[:2]
    f = s - 0.5
    f0 = np.floor(f)
    t = f - f0
    x0 = np.clip(f0[..., 0].astype(int), 0, w - 1)
    y0 = np.clip(f0[..., 1].astype(int), 0, h - 1)
    x1 = np.clip(f0[..., 0].astype(int) + 1, 0, w - 1)
    y1 = np.clip(f0[..., 1].astype(int) + 1, 0, h - 1)
    tx, ty = t[..., 0:1], t[..., 1:2]
    lo = pic[y0, x0] * (1 - tx) + pic[y0, x1] * tx
    up = pic[y1, x0] * (1 - tx) + pic[y1, x1] * tx
    return lo * (1 - ty) + up * ty


def test_d1_a_pure_rotation_reprojects_the_sky_and_the_geometry():
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed():
        # the eye stays at CAM_A; the view turns up and aside, so that
        # more sky shows
        aim2 = (0.9, 0.3, 1.6)
        rp, why, out, pic = _arm(sc, st, CAM_A)
        check('the key arms', rp is not None, str(why))
        if rp is None:
            return
        cam2 = _cam(sc, CAM_A, aim=aim2)
        ok, info = rp.draw(cam2, out, read_after=0, read_ids=True)
        sc2 = copy.copy(sc)
        sc2.camera = cam2
        _v, _p, vp2, _e = R.view_setup(sc2, st, W, H)
        s = _rotation_map(vp2, rp.keys[0].vp, W, H)
        want = _bilinear(pic[:, :, :3].astype(np.float64), s)
        kids = rp.keys[0].ids.pixels
        cov = info['ids'][:, :, 3] >= 0.0
        tri = np.round(info['ids'][:, :, 3])
        # pixels whose four bilinear taps all lie inside the key and all
        # show what this pixel shows (the backdrop, or its triangle)
        f0 = np.floor(s - 0.5).astype(int)
        inside = (f0[..., 0] >= 0) & (f0[..., 1] >= 0) \
            & (f0[..., 0] + 1 < W) & (f0[..., 1] + 1 < H)
        f0c = np.stack([np.clip(f0[..., 0], 0, W - 2),
                        np.clip(f0[..., 1], 0, H - 2)], 2)
        same = inside.copy()
        for dx in (0, 1):
            for dy in (0, 1):
                kt = np.round(kids[f0c[..., 1] + dy, f0c[..., 0] + dx, 3])
                same &= np.where(cov, kt == tri, kt < 0)
        d = np.abs(info['final'][:, :, :3] - want).max(axis=2)
        sky, geo = same & ~cov, same & cov
        check('a pure rotation: every backdrop pixel the key shows is the '
              "key's picture at the rotated position, within bilinear "
              'error', ok and sky.sum() > 0.2 * W * H
              and float(d[sky].max()) <= 1e-4,
              f'{int(sky.sum())} pixels, largest difference '
              f'{float(d[sky].max()) if sky.any() else -1:.2e}')
        check('... and so is every pixel of geometry it shows',
              geo.sum() > 0.2 * W * H and float(d[geo].max()) <= 1e-4,
              f'{int(geo.sum())} pixels, largest difference '
              f'{float(d[geo].max()) if geo.any() else -1:.2e}')
        ref = _shown(sc, st, CAM_A, aim=aim2)
        dt = np.abs(info['final'][:, :, :3] - ref[:, :, :3]).max(axis=2)
        check('... and the sky is the standard road\'s sky at the rotated '
              'view', float(np.mean(dt[sky] <= 0.02)) >= 0.99,
              f'{float(np.mean(dt[sky] <= 0.02)):.4f} of them within 0.02')
        rp.release()


# ------------------------------------------------------------ (E) lifetime


def test_e1_release_gives_back_every_target_and_texture():
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed() as dev:
        out = device.Target(W, H)
        live0 = sum(1 for t in dev.targets if not t.freed)
        screen, retired = [], []
        real_bs, real_rt = device.bury_screen, device.retire_target
        device.bury_screen = lambda o: (screen.append(o), real_bs(o))[1]
        device.retire_target = lambda t: (retired.append(t), real_rt(t))[1]
        try:
            rp, why, _o, _p = _arm(sc, st, CAM_A, out=out)
            rp2, why2, _o, _p = _arm(sc, st, CAM_SIDE, prior=rp, out=out)
            live1 = sum(1 for t in dev.targets if not t.freed)
            ok, _info = rp.draw(_cam(sc, CAM_B), out)
            check('two keys: the re-projector holds three targets of its '
                  'own (its ids and each key\'s)', rp is not None
                  and rp2 is rp and ok and live1 == live0 + 3,
                  f'{why} {why2}: {live1} live where {live0} were')
            owned = [rp.ids] + [k.ids for k in rp.keys]
            tex = [t for k in rp.keys for t in (k.pic, k.par, k.table)]
            atl = [k.atl for k in rp.keys]
            n_screen = len(screen)
            rp.release()
            live2 = sum(1 for t in dev.targets if not t.freed)
            check('release() retires every target it owns by the road a '
                  'frame without a readback needs (device.retire_target)',
                  live2 == live0 and all(any(t is r for r in retired)
                                         for t in owned),
                  f'{live2} live where {live0} were')
            check("... every texture a key uploaded waits out the SCREEN "
                  'clock (device.bury_screen); the shared atlas is left to '
                  'its cache', all(any(t is o for o in screen[n_screen:])
                                   for t in tex)
                  and not any(any(a is o for o in screen) for a in atl)
                  and all(any(a is c for c in dev.cache.values())
                          for a in atl), f'{len(screen) - n_screen} parked')
            ok2, why3 = rp.draw(_cam(sc, CAM_B), out)
            check('... and a released re-projector draws nothing, by name',
                  not ok2 and rp.dead == 'released' and rp.keys == []
                  and not rp.usable(W, H), str(why3))
        finally:
            device.bury_screen, device.retire_target = real_bs, real_rt


# ------------------------------------------------------------ (F) verdicts


def test_f1_a_geometry_pass_that_raises_ends_the_road_for_the_session():
    st = RT5._settings()
    sc = RT5._scene(st)
    for label, how in (('a mesh pass that raises', 'draw'),
                       ('a geometry program the driver refuses', 'compile')):
        with fakedevice.installed() as dev:
            out = device.Target(W, H)
            live0 = sum(1 for t in dev.targets if not t.freed)
            if how == 'draw':
                def boom(*a, **kw):
                    raise RuntimeError('VK_ERROR_DEVICE_LOST')
                dev_draw = device.draw_mesh
                device.draw_mesh = boom
            else:
                dev.mesh_refuse = 'Shader Compile Error'
            try:
                rp, why, _o, _p = _arm(sc, st, CAM_A, out=out)
            finally:
                if how == 'draw':
                    device.draw_mesh = dev_draw
            live1 = sum(1 for t in dev.targets if not t.freed)
            dead = RTM._session()['dead']
            check(f'{label}: refused by name, the real-time road is off for '
                  'the session (the kit\'s rule), nothing it made stays',
                  rp is None and dead and str(why) == str(dead)
                  and ('geometry pass' in str(why)) and live1 == live0,
                  f'{why}; {live1} live where {live0} were')
            rp2, why2, _o, _p = _arm(sc, st, CAM_A, out=out)
            check(f'{label}: the next key is refused from the session\'s '
                  'verdict', rp2 is None and why2 == dead, str(why2))


def test_f2_an_upload_that_fails_is_a_verdict_on_the_frame_size():
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed() as dev:
        out = device.Target(W, H)
        live0 = sum(1 for t in dev.targets if not t.freed)
        real = device.upload

        def fail(img):
            raise MemoryError('out of device memory')
        pic = _shown(sc, st, CAM_A)
        device.upload = fail
        try:
            rp, why, _o, _p = _arm(sc, st, CAM_A, out=out, picture=pic)
        finally:
            device.upload = real
        live1 = sum(1 for t in dev.targets if not t.freed)
        sess = RTM._session()
        check('an upload that fails: refused by name, nothing it made '
              'stays', rp is None and 'uploading the key frame failed'
              in str(why) and live1 == live0,
              f'{why}; {live1} live where {live0} were')
        check('... remembered for this frame size, never as the session\'s '
              'or the structure\'s verdict', sess['dead'] is None
              and not sess['refused'] and len(sess['rp_uploads']) == 1)
        n_up = dev.calls['upload']
        rp2, why2, _o, _p = _arm(sc, st, CAM_A, out=out, picture=pic)
        check('... and the next key of that size is refused from memory '
              'without an upload', rp2 is None and why2 == why
              and dev.calls['upload'] == n_up, str(why2))


def test_f3_a_busy_main_thread_is_nobodys_verdict():
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed() as dev:
        out = device.Target(W, H)
        live0 = sum(1 for t in dev.targets if not t.freed)
        real = device.read_target

        def busy(*a, **kw):
            raise marshal.MarshalTimeout(marshal.TIMEOUT_WORDS + ' in 5 s')
        device.read_target = busy
        try:
            rp, why, _o, _p = _arm(sc, st, CAM_A, out=out)
        finally:
            device.read_target = real
        live1 = sum(1 for t in dev.targets if not t.freed)
        sess = RTM._session()
        check('a busy main thread while a key is made: named, nothing '
              'remembered, nothing it made stays', rp is None
              and 'the main thread was busy' in str(why)
              and sess['dead'] is None and not sess['refused']
              and not sess.get('rp_uploads') and live1 == live0,
              f'{why}; {live1} live where {live0} were')
        rp, why, _o, _p = _arm(sc, st, CAM_A, out=out)
        check('... and the next key arms', rp is not None, str(why))
        if rp is None:
            return
        real_dm = device.draw_many
        device.draw_many = busy
        try:
            ok, info = rp.draw(_cam(sc, CAM_B), out)
        finally:
            device.draw_many = real_dm
        check('a moving frame the main thread did not pick up says so '
              '(timeout, as a kit\'s), and the re-projector stands',
              not ok and rp.timeout and rp.dead is None
              and rp.usable(W, H), str(info).splitlines()[0])
        ok, info = rp.draw(_cam(sc, CAM_B), out)
        check('... and the next moving frame draws, reading one pixel',
              ok and not rp.timeout and 'final' not in info
              and rp.frames >= 1, str(info)[:200])
        rp.release()


def test_f4_the_slow_frame_valve_is_a_kits():
    """preview's valve counts `slow` and hands the re-projector to
    realtime.refuse(slow=True), exactly as it does a kit: a verdict on
    the frame SIZE, kept under the re-projector's own structure."""
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed() as dev:
        rp, why, out, pic = _arm(sc, st, CAM_A)
        check('the key arms', rp is not None, str(why))
        if rp is None:
            return
        keep = RTM.SLOW_FRAME_MS
        RTM.SLOW_FRAME_MS = 0.0
        try:
            for pos in (CAM_B, CAM_C, CAM_B):
                rp.draw(_cam(sc, pos), out)
        finally:
            RTM.SLOW_FRAME_MS = keep
        check('three moving frames past the limit count as the kit\'s do',
              rp.slow == RTM.SLOW_FRAMES, f'slow {rp.slow}')
        live0 = sum(1 for t in dev.targets if not t.freed)
        RTM.refuse(rp, 'too slow here', slow=True)
        live1 = sum(1 for t in dev.targets if not t.freed)
        sess = RTM._session()
        check('realtime.refuse(slow=True) releases it and remembers the '
              'size under its structure', rp.dead == 'released'
              and live1 == live0 - 2
              and sess['slow'].get(rp.sig, (0, ''))[0] == W * H
              and rp.sig not in sess['refused'], str(sess['slow']))
        rp2, why2 = _quiet(RP.arm_reprojector, sc, st, pic, out)
        check('... and a key of that size is refused from memory',
              rp2 is None and why2 == 'too slow here', str(why2))


# ------------------------------------------------------------ (G) the viewport


def _glass(sc):
    sc.materials[1].opacity = 0.5
    sc.materials[1].alpha_mode = 'BLEND'


def _bryce(sc):
    sc.world.mode = 'BRYCE'


#: the looks the exact road refuses for what the frame's shading or its
#: scene state is: (label, settings, scene edit, the words of the
#: refusal, whether it STANDS -- preview.py `_rt_stand`: no record is
#: made of the refines that follow)
LOOKS = (
    ('Trilinear filtering', dict(tex_filter='TRILINEAR', tex_mipmap=True),
     None, 'texture filtering by the CPU footprint field', False),
    ('a see-through material', dict(transparency='SORTED'), _glass,
     'see-through surfaces', True),
    ('a Bryce sky', {}, _bryce,
     'the sky draws on the CPU (the Bryce Sky Lab is evaluated on the CPU)',
     False),
)

#: the share of pixels within 0.05 of the standard road's frame that a
#: re-projected move of 10 degrees reaches on the demo scene through the
#: Viewport, and how much nearer it is than the key's own picture.
#: Measured on the stand-in (an orbit of 10 degrees from CAM_A): Trilinear
#: 0.719 (the key's own picture 0.558), the Bryce sky 0.719 (0.652), the
#: see-through material 0.677 (0.643) -- its key's ids hold the opaque
#: triangles only, so the ball's pixels are the key's colour of what lay
#: behind it, moved with the floor. Held with a margin
VIEW_SHARE = 0.65
VIEW_GAIN = 0.02


def _look(kw, prep):
    """(settings, scene) of a look, twice: the viewport's and a separate
    one for the standard road's reference frames (RT5._frame moves the
    scene's camera)."""
    pair = []
    for _i in range(2):
        st = RT5._settings(**kw)
        sc = RT5._scene(st)
        if prep is not None:
            prep(sc)
        pair.append((st, sc))
    return pair


def _viewport(sc, st):
    now = [100.0]
    vp = RT5._VP(clock=lambda: now[0])
    eng = RT5._Eng()
    vp.set_scene(sc, st)
    return vp, eng, now


def _rest(vp, eng, now, sc, pos):
    """The view moves to `pos` (a draft) and comes to rest (a refine)."""
    vp.want(RT5._vcam(sc, pos), W, H)
    vp.kick(eng)
    RT5._wait(vp)
    now[0] += 1.0
    vp.kick(eng)
    RT5._wait(vp)


def _said(buf, words):
    return sum(1 for line in buf.getvalue().splitlines() if words in line)


@contextlib.contextmanager
def _records():
    """How many refines were recorded meanwhile: [n]."""
    n = [0]
    real = device.record_begin

    def counted(*a, **kw):
        n[0] += 1
        return real(*a, **kw)

    device.record_begin = counted
    try:
        yield n
    finally:
        device.record_begin = real


def test_g1_a_refused_look_moves_by_reprojection_and_says_so():
    """B: the exact road refuses these looks by name; the viewport arms a
    re-projector from the refine instead, the panel and the console say
    so, a move is a hardware frame of the wanted view, and the next rest
    makes the newest key (a standing refusal's from an unrecorded
    refine)."""
    for label, kw, prep, words, stands in LOOKS:
        (st, sc), (st_r, sc_r) = _look(kw, prep)
        buf = io.StringIO()
        with fakedevice.installed():
            vp, eng, now = _viewport(sc, st)
            try:
                with contextlib.redirect_stdout(buf):
                    _rest(vp, eng, now, sc, CAM_A)
                rp = vp._rt_kit
                check(f'{label}: at rest a re-projector is armed where the '
                      'kit sits', getattr(rp, 'reproject', False)
                      and rp.usable(W, H), str(RTM.LAST.get('why'))[:140])
                if not getattr(rp, 'reproject', False):
                    continue
                line = RTM.status(st)
                check(f'{label}: the panel says moving frames are '
                      're-projected, and why the passes are not replayed',
                      line.startswith('on -- ')
                      and 're-projected from the frame at rest' in line
                      and f'({words}' in line, line[:200])
                check(f'{label}: the standing refusal is marked as before',
                      (vp._rt_stand is not None) == stands,
                      str(vp._rt_stand))
                key_pic = np.array(vp.frame)
                to = _orbit(CAM_A, 10.0)
                ref = _shown(sc_r, st_r, to)
                with contextlib.redirect_stdout(buf):
                    RT5._move(vp, eng, sc, to)
                    ok = bool(vp.slices) and vp._rt_step(vp.slices.pop())
                want = vp.wanted[0]
                check(f'{label}: a move is a hardware frame of the wanted '
                      'view', ok and vp._rt_key == (want, vp.version)
                      and RT5._screen(vp)[0] == 'hardware',
                      str(RTM.LAST.get('why'))[:140])
                got = np.asarray(device.read_target(vp._rt_out))
                near, alone = _within(got, ref), _within(key_pic, ref)
                check(f'{label}: its picture is near the standard road\'s '
                      'frame of that view and far nearer than the key\'s',
                      near >= VIEW_SHARE and near >= alone + VIEW_GAIN,
                      f'{near:.3f} (the key: {alone:.3f})')
                with _records() as n_rec, contextlib.redirect_stdout(buf):
                    now[0] += 1.0
                    vp.kick(eng)
                    RT5._wait(vp)
                check(f'{label}: at rest the refine replaces it on screen '
                      'and becomes the newest key of the same re-projector',
                      vp._rt_kit is rp and len(rp.keys) == 2
                      and np.allclose(rp.keys[0].eye, np.asarray(to, F32),
                                      atol=1e-3)
                      and not vp.done_key[2]
                      and RT5._screen(vp)[0] == 'parked',
                      f'{len(rp.keys)} keys')
                check(f'{label}: '
                      + ('a standing refusal: that refine was not recorded'
                         if stands else 'that refine was recorded and the '
                         'exact road asked again'),
                      n_rec[0] == (0 if stands else 1), f'{n_rec[0]}')
                check(f'{label}: the console said once that moving frames '
                      'are re-projected',
                      _said(buf, 'moving frames are re-projected from the '
                            f'frame at rest ({words}') == 1,
                      f"{_said(buf, 'moving frames are re-projected')} times")
            finally:
                RT5._wait(vp)


def test_g2_the_default_look_arms_the_exact_kit_and_never_a_reprojector():
    st = RT5._settings()
    sc = RT5._scene(st)
    buf = io.StringIO()
    with fakedevice.installed():
        vp, eng, now = _viewport(sc, st)
        with contextlib.redirect_stdout(buf):
            _rest(vp, eng, now, sc, CAM_A)
            kits = [vp._rt_kit]
            RT5._move(vp, eng, sc, CAM_B)
            ok = bool(vp.slices) and vp._rt_step(vp.slices.pop())
            now[0] += 1.0
            vp.kick(eng)
            RT5._wait(vp)
            kits.append(vp._rt_kit)
        check('the default look arms the exact kit, at both rests',
              all(isinstance(k, RTM.Kit) for k in kits) and ok,
              str([type(k).__name__ for k in kits]))
        check('... never a re-projector, and the panel says the exact road',
              not any(getattr(k, 'reproject', False) for k in kits)
              and 're-projected' not in RTM.status(st)
              and not RTM.LAST.get('reproject')
              and 're-projected' not in buf.getvalue(), RTM.status(st))
        RT5._wait(vp)


def test_g3_an_edit_drops_the_reprojector_and_the_next_refine_arms_it():
    _label, kw, prep, words, _stands = LOOKS[0]
    (st, sc), _ref = _look(kw, prep)
    with fakedevice.installed() as dev:
        vp, eng, now = _viewport(sc, st)
        _quiet(_rest, vp, eng, now, sc, CAM_A)
        rp = vp._rt_kit
        if not check('armed', getattr(rp, 'reproject', False)):
            return
        edited = copy.copy(sc)
        edited.lights = [copy.copy(l) for l in sc.lights]
        edited.lights[0].energy = float(sc.lights[0].energy) * 0.5
        vp.set_scene(edited, st)
        _quiet(RT5._move, vp, eng, edited, CAM_B)
        check('a scene edit drops it as it drops a kit: released, and the '
              'move is the standard road\'s draft',
              vp._rt_kit is None and rp.dead == 'released'
              and not vp.slices and vp.busy, f'{rp.dead} {vp.slices}')
        RT5._wait(vp)
        live = sum(1 for t in dev.targets if not t.freed)
        _quiet(_rest, vp, eng, now, edited, CAM_B)
        rp2 = vp._rt_kit
        check('the next refine arms a new one, of the edited scene',
              getattr(rp2, 'reproject', False) and rp2 is not rp
              and rp2.scene.lights[0].energy == edited.lights[0].energy
              and words in RTM.status(st), RTM.status(st)[:140])
        check('... and the dropped one holds nothing on the driver '
              '(its targets went back with it)',
              all(k.ids is None for k in rp.keys) and rp.ids is None,
              f'{live} live')
        # a settings change and a new size drop it too
        st2 = st.copy()
        st2.dither = 'BAYER4'
        vp.set_settings(st2)
        _quiet(RT5._move, vp, eng, edited, CAM_C)
        check('a settings change drops it', vp._rt_kit is None
              and rp2.dead == 'released')
        RT5._wait(vp)
        _quiet(_rest, vp, eng, now, edited, CAM_C)
        rp3 = vp._rt_kit
        if check('armed again', getattr(rp3, 'reproject', False)):
            vp.want(RT5._vcam(edited, CAM_A), W + 8, H)
            _quiet(vp.kick, eng)
            check('a new region size drops it', vp._rt_kit is None
                  and rp3.dead == 'released')
        RT5._wait(vp)


def test_g4_the_slow_valve_and_a_failed_draw_behave_as_for_a_kit():
    _label, kw, prep, words, _stands = LOOKS[0]
    (st, sc), _ref = _look(kw, prep)
    buf = io.StringIO()
    with fakedevice.installed():
        vp, eng, now = _viewport(sc, st)
        _quiet(_rest, vp, eng, now, sc, CAM_A)
        rp = vp._rt_kit
        if not check('armed', getattr(rp, 'reproject', False)):
            return
        keep = RTM.SLOW_FRAME_MS
        RTM.SLOW_FRAME_MS = 0.0
        try:
            with contextlib.redirect_stdout(buf):
                for pos in (CAM_B, CAM_C, CAM_B):
                    RT5._move(vp, eng, sc, pos)
                    if vp.slices:
                        vp._rt_step(vp.slices.pop())
        finally:
            RTM.SLOW_FRAME_MS = keep
        RT5._wait(vp)
        line = RTM.status(st)
        check('three slow moving frames: the valve drops it and says why',
              vp._rt_kit is None and rp.dead == 'released'
              and 'a moving frame takes' in line
              and line.startswith('this frame navigates on drafts')
              and _said(buf, 'real-time navigation stopped: a moving '
                        'frame takes') == 1, line[:160])
        check('... a verdict on the frame size, under its own structure',
              RTM._session()['slow'].get(rp.sig, (0,))[0] == W * H
              and rp.sig not in RTM._session()['refused'])
        with contextlib.redirect_stdout(buf):
            _rest(vp, eng, now, sc, _orbit(CAM_A, 5.0))
        check('the next rest arms no re-projector of that size, and says '
              'why on the console', vp._rt_kit is None
              and _said(buf, 'moving frames cannot be re-projected either '
                        '(a moving frame takes') == 1
              and words in RTM.status(st), RTM.status(st)[:160])
    (st, sc), _ref = _look(kw, prep)
    buf = io.StringIO()
    with fakedevice.installed():
        vp, eng, now = _viewport(sc, st)
        _quiet(_rest, vp, eng, now, sc, CAM_A)
        rp = vp._rt_kit
        if not check('armed again (a fresh session)',
                     getattr(rp, 'reproject', False)):
            return
        real = device.draw_many

        def broken(draws, read=None, read_region=None):
            raise RuntimeError('the driver lost the re-projection')

        device.draw_many = broken
        try:
            with contextlib.redirect_stdout(buf):
                RT5._move(vp, eng, sc, CAM_B)
                ok = vp._rt_step(vp.slices.pop())
        finally:
            device.draw_many = real
        RT5._wait(vp)
        check('a draw that fails on the driver: it is dropped by name, the '
              'target\'s view forgotten, and the standard road drafts the '
              'view', ok is False and vp._rt_kit is None
              and rp.dead == 'released' and rp.at == 'pass'
              and vp._rt_key is None and vp.done_key[2]
              and vp.done_key[0] == vp.wanted[0]
              and 'the driver lost the re-projection' in RTM.status(st)
              and _said(buf, 'real-time navigation stopped: RuntimeError: '
                        'the driver lost the re-projection') == 1,
              RTM.status(st)[:160])
        RT5._wait(vp)


#: the rebuilt brige.blend (the user's scene; a headless reproduction
#: from dumps of the .blend), when its dumps are present on this machine
BRIGE_TOOLS = ('/tmp/claude-0/s/386668136519/scratchpad/blend/repro/tools')


def test_g5_the_users_scene_reads_reprojected_and_draws_a_moved_view():
    """The acceptance scene at 282 x 88. The stand-in cannot trace rays
    (its compute door runs the depth kernel alone), so the scene is drawn
    with ray tracing off: its refusal is then the user's own, the Bryce
    sky's."""
    import os
    import sys as _sys
    if not os.path.exists(os.path.join(os.path.dirname(BRIGE_TOOLS), 'out',
                                       'geo.npz')):
        note('the rebuilt scene\'s dumps are not on this machine: skipped')
        return
    if BRIGE_TOOLS not in _sys.path:
        _sys.path.insert(0, BRIGE_TOOLS)
    import blendscene as BS                                 # noqa: E402
    from .. import preview as PV
    from ..core.scene import Camera
    w, h = 282, 88
    sc, rs, _st, _got, _warn, _t = _quiet(BS.build)
    st = rs.copy()
    st.threads = 1
    st.preview_scale = 1
    st.raytrace = False
    PV.shape_settings(st, w, h)
    st.resolution_x, st.resolution_y = w, h

    def vcam(turn=0.0):
        c = copy.copy(sc.camera)
        m = np.array(c.matrix_world, np.float64)
        if turn:
            a = np.radians(turn)
            rot = np.eye(4)
            rot[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0],
                           [0, 0, 1]]
            p = m[:3, 3].copy()
            m[:3, 3] = 0
            m = rot @ m
            m[:3, 3] = p
        c.matrix_world = m.astype(np.float32)
        view, proj, _v, _e = R.camera_matrices(c, w, h)
        return Camera(matrix_world=np.linalg.inv(view).astype(np.float32),
                      projection=proj.astype(np.float32), type='PERSP')

    buf = io.StringIO()
    with fakedevice.installed():
        now = [100.0]
        vp = RT5._VP(clock=lambda: now[0])
        eng = RT5._Eng()
        vp.set_scene(sc, st)
        with contextlib.redirect_stdout(buf):
            vp.want(vcam(), w, h)
            vp.kick(eng)
            RT5._wait(vp)
            now[0] += 1.0
            vp.kick(eng)
            RT5._wait(vp)
        line = RTM.status(st)
        rp = vp._rt_kit
        check('the user\'s scene arms a re-projector and reads "on -- ... '
              're-projected ... (the sky draws on the CPU ...)"',
              getattr(rp, 'reproject', False) and line.startswith('on -- ')
              and 're-projected from the frame at rest' in line
              and '(the sky draws on the CPU' in line, line[:200])
        if not getattr(rp, 'reproject', False):
            return
        key_pic = np.array(vp.frame)
        with contextlib.redirect_stdout(buf):
            vp.want(vcam(4.0), w, h)
            vp.kick(eng)
            ok = bool(vp.slices) and vp._rt_step(vp.slices.pop())
        got = np.asarray(device.read_target(vp._rt_out))
        check('a turn of 4 degrees is a hardware frame of the moved view',
              ok and vp._rt_key == (vp.wanted[0], vp.version)
              and RT5._screen(vp)[0] == 'hardware'
              and _within(got, key_pic, 0.05) < 0.9,
              f'{_within(got, key_pic, 0.05):.3f} of it as the key')
        note('status line: ' + RTM.status(st))
        for text in dict.fromkeys(l for l in buf.getvalue().splitlines()
                                  if l.startswith('[Halcyon viewport]')):
            note('console: ' + text[:300])
        RT5._wait(vp)


# ------------------------------------------ (H) which key sample a point takes


def _scene_of(st, parts, w, h):
    """The demo scene's materials, lamps and world over the mesh `parts`
    (scenebuild's tuples), at `w` x `h`."""
    from . import scenebuild as SB
    from .. import preview as PV
    sc = SB.demo_scene(st, with_texture=True)
    sc.mesh = SB._mesh_concat(parts)
    sc.mesh.smooth = np.zeros(sc.mesh.tris.shape[0], bool)
    PV.shape_settings(st, w, h)
    st.resolution_x, st.resolution_y = w, h
    return sc


def _frame_at(sc, st, cam):
    """The standard road's frame of `sc` under `cam` (the size is the
    settings')."""
    from ..core import post
    sc2 = copy.copy(sc)
    sc2.camera = cam
    s2 = st.copy()
    s2._viewport = True
    s2._keep_gpu_frame = True
    post.LAST_CHAIN.clear()
    return np.asarray(_quiet(R.render, sc2, s2), F32)


def _looking(sc, eye, aim=(0.0, 0.0, 0.0), lens=None):
    cam = copy.copy(sc.camera)
    if lens is not None:
        cam.lens = float(lens)
        cam.clip_end = 500.0
    cam.matrix_world = RT5.look_at_matrix(tuple(eye), tuple(aim))
    return cam


def _box(centre, scale, mat, obj):
    from . import scenebuild as SB
    V, N, UV, T, _m, _o = SB.cube(centre=(0, 0, 0), size=2.0, mat=mat,
                                  obj=obj)
    V = V * np.asarray(scale, F32) + np.asarray(centre, F32)
    return (V.astype(F32), N, UV, T, mat, obj)


def _grid(n, size, tilt_deg, mat=0, obj=0):
    """A flat square of n x n quads (2 n^2 triangles), tilted about x by
    `tilt_deg` -- a surface whose every point lies on its neighbours'
    planes, in coordinates that are not round."""
    t = np.linspace(-0.5 * size, 0.5 * size, n + 1)
    gx, gy = np.meshgrid(t, t)
    a = math.radians(tilt_deg)
    V = np.stack([gx.ravel(), gy.ravel() * math.cos(a),
                  gy.ravel() * math.sin(a)], 1).astype(F32)
    N = np.tile(np.array([[0.0, -math.sin(a), math.cos(a)]], F32),
                (V.shape[0], 1))
    UV = (np.stack([gx.ravel(), gy.ravel()], 1) / size + 0.5).astype(F32) \
        * 3.0
    T = []
    for j in range(n):
        for i in range(n):
            v = j * (n + 1) + i
            T += [[v, v + 1, v + n + 2], [v, v + n + 2, v + n + 1]]
    return (V, N, UV, np.asarray(T, np.int32), mat, obj)


def _sentinel(rp, value=-7.0):
    """Every key's fallback table replaced by `value`: a covered pixel of
    that colour fell to the fallback."""
    for key in rp.keys:
        old = key.table
        key.table = device.upload(np.full((key.tside, key.tside, 4), value,
                                          F32))
        device.bury_screen(old)


#: the panel scene: a blue wall, a red panel GAP_PANEL in front of it,
#: a long lens 60 units away (the skeptic's scene)
GAP_PANEL = 1.0


def test_h1_a_panel_in_front_of_a_wall_leaves_no_copy_on_the_wall():
    """R255 (field): a wall pixel the key saw hidden behind a panel one
    unit in front of it took the panel's colour -- the visibility rule
    was a distance between two points, 0.02 of the clip w, about two
    pixels of an 80-pixel frame and eight of a 200-pixel one. 168 wall
    pixels (3 columns) at 200 x 150 after an orbit of 10 degrees, 336 (6)
    after 20. Now a different triangle's sample is taken only for a
    point on that triangle's plane, within reproject.PX_TOL of the key's
    pixels -- and a bilinear tap only of a texel that passes the same
    rule (a sample within half a pixel of the panel's outline took up to
    half of the other surface's colour)."""
    from . import scenebuild as SB
    w, h = 200, 150
    st = RT5._settings()
    sc = _scene_of(st, [
        SB.plane(z=-5.0, size=60.0, mat=0, obj=0),
        _box((0, 0, 0), (12, 0.2, 5), 2, 2),
        _box((0, -0.2 - GAP_PANEL - 0.05, 0), (1.5, 0.05, 1.5), 1, 1)],
        w, h)
    sc.camera = _looking(sc, (0.0, -60.0, 0.0), lens=200.0)
    mat = np.asarray(sc.mesh.mat_index)
    with fakedevice.installed():
        key = _frame_at(sc, st, sc.camera)
        out = device.Target(w, h)
        rp, why = _quiet(RP.arm_reprojector, sc, st, key, out)
        if not check('the panel scene arms', rp is not None, str(why)):
            return
        for deg in (10.0, 20.0):
            a = math.radians(deg)
            cam = _looking(sc, (60.0 * math.sin(a), -60.0 * math.cos(a),
                                0.0), lens=200.0)
            ref = _frame_at(sc, st, cam)
            tables = [key_.table for key_ in rp.keys]
            ok, info = rp.draw(cam, out, read_after=0, read_ids=True)
            _sentinel(rp)
            ok2, info2 = rp.draw(cam, out, read_after=0)
            for key_, table in zip(rp.keys, tables):
                device.bury_screen(key_.table)
                key_.table = table
            got = info['final'][:, :, :3]
            tri = np.round(info['ids'][:, :, 3]).astype(np.int64)
            wall = (tri >= 0) & (mat[np.clip(tri, 0, None)] == 2)
            red_got = got[:, :, 0] > 2.0 * got[:, :, 2] + 0.05
            red_ref = ref[:, :, 0] > 2.0 * ref[:, :, 2] + 0.05
            ghost = wall & red_got & ~red_ref
            fell = wall & np.all(np.abs(info2['final'][:, :, :3] + 7.0)
                                 < 1e-3, axis=2)
            check(f'an orbit of {deg:.0f} degrees: no wall pixel takes the '
                  'panel\'s red where the standard road shows the wall',
                  ok and wall.sum() > 0.3 * w * h and not ghost.any(),
                  f'{int(ghost.sum())} pixels in '
                  f'{np.unique(np.nonzero(ghost)[1]).size} columns')
            # measured: 730 of 26,860 wall pixels at 10 degrees, 2,338 of
            # 26,952 at 20 (the strip the panel hid from the key)
            check('... and the wall is drawn from the key\'s picture but '
                  'for the strip the panel hid: 0.15 of it at most falls to '
                  'the fallback', ok2 and fell.sum() <= 0.15 * wall.sum(),
                  f'{int(fell.sum())} of {int(wall.sum())}')
        # a move of half a pixel (at the wall's depth) up and aside: every
        # sample lies between four texels, and along the panel's outline
        # two of them are the panel's
        half = 0.5 * RP.pixel_width(rp.keys[0].vp, w, h) * 60.0
        cam = _looking(sc, (half, -60.0, half), (half, 0.0, half),
                       lens=200.0)
        ref = _frame_at(sc, st, cam)
        ok, info = rp.draw(cam, out, read_after=0, read_ids=True)
        _sentinel(rp)
        ok2, info2 = rp.draw(cam, out, read_after=0)
        tri = np.round(info['ids'][:, :, 3]).astype(np.int64)
        wall = (tri >= 0) & (mat[np.clip(tri, 0, None)] == 2)
        panel = (tri >= 0) & (mat[np.clip(tri, 0, None)] == 1)
        # the pixels within two of the panel's outline, on the wall and on
        # the panel, that the key shows (not the fallback's). The wall's
        # shading steps by up to 0.1 between neighbouring pixels (a step
        # half a pixel away is half a step off); a texel of the other
        # surface in the sample moves it by half the difference of the
        # two, 0.4 and more
        out_ = np.zeros_like(panel)
        in_ = panel.copy()
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                out_ |= np.roll(np.roll(panel, dy, 0), dx, 1)
                in_ &= np.roll(np.roll(panel, dy, 0), dx, 1)
        edge = (wall | panel) & out_ & ~in_ & ~np.all(
            np.abs(info2['final'][:, :, :3] + 7.0) < 1e-3, axis=2)
        d = np.abs(info['final'][:, :, :3] - ref[:, :, :3]).max(axis=2)
        worst = float(d[edge].max()) if edge.any() else -1.0
        check('a move of half a pixel: no pixel along the panel\'s outline '
              'takes the other surface\'s colour (a texel of a surface in '
              'front of the point or behind it weighs nothing in its '
              'bilinear sample)',
              ok and ok2 and edge.sum() > 100 and 0.0 <= worst <= 0.25,
              f'{int((edge & (d > 0.25)).sum())} of {int(edge.sum())} '
              f'off by more than 0.25, the largest {worst:.3f}')
        rp.release()


def test_h2_a_neighbour_triangle_of_the_same_surface_is_still_accepted():
    """The other side of h1's rule: a point near an edge projects into a
    key pixel whose centre the NEIGHBOURING triangle of the same surface
    covers, and the key's sample there is the point's. A flat square of
    2 x 24 x 24 triangles, seen face on and nearly edge-on, orbited: no
    pixel inside it falls to the fallback (every point of it is in the
    key). Fails when only the same triangle is accepted (about a pixel
    along every edge falls back), and when the tolerance is zero (the
    plane distance of a point on it is float noise)."""
    w, h = 120, 90
    for label, tilt, eye in (('seen face on', 0.0, (0.0, -0.6, 7.0)),
                             ('seen at 75 degrees from its normal', 90.0,
                              (0.0, -7.0 * math.sin(math.radians(15.0)),
                               7.0 * math.cos(math.radians(15.0))))):
        st = RT5._settings()
        sc = _scene_of(st, [_grid(24, 4.0, tilt)], w, h)
        sc.camera = _looking(sc, eye)
        with fakedevice.installed():
            key = _frame_at(sc, st, sc.camera)
            out = device.Target(w, h)
            rp, why = _quiet(RP.arm_reprojector, sc, st, key, out)
            if not check(f'{label}: the square arms', rp is not None,
                         str(why)):
                continue
            _sentinel(rp)
            for deg in (8.0, -12.0):
                ok, info = rp.draw(_looking(sc, _orbit(eye, deg)), out,
                                   read_after=0, read_ids=True)
                cov = info['ids'][:, :, 3] >= 0.0
                inner = cov.copy()
                for dy in (-2, -1, 0, 1, 2):
                    for dx in (-2, -1, 0, 1, 2):
                        inner &= np.roll(np.roll(cov, dy, 0), dx, 1)
                fell = inner & np.all(
                    np.abs(info['final'][:, :, :3] + 7.0) < 1e-3, axis=2)
                check(f'{label}, an orbit of {deg:+.0f} degrees: no pixel '
                      'inside the square falls to the fallback',
                      ok and inner.sum() > 0.1 * w * h and not fell.any(),
                      f'{int(fell.sum())} of {int(inner.sum())}')
            rp.release()


def test_h3_a_back_face_is_not_drawn_from_its_front_faces_pixels():
    """R255 (field): with no back-face cull, a triangle the key saw from
    one side and this frame sees from the other took the key's pixels
    of the side it shows no more -- the camera under the floor showed
    the lit checker (mean [0.55 0.60 0.79]) where the standard road
    shows the dark underside ([0.03 0.04 0.07]), inside the box the lit
    blue faces. A key's sample is used only when the key's eye and this
    frame's are on the same side of the triangle; otherwise the
    fallback. (The fallback is the front's mean colour -- nothing in a
    key says what the far side looks like.)"""
    st = RT5._settings()
    sc = RT5._scene(st)
    mesh = sc.mesh
    V = np.asarray(mesh.verts, np.float64)
    T = np.asarray(mesh.tris, np.int64)
    with fakedevice.installed():
        rp, why, out, _pic = _arm(sc, st, CAM_A)
        if not check('the key arms', rp is not None, str(why)):
            return
        _sentinel(rp)
        for label, eye, aim in (('under the floor looking up',
                                 (0.5, 0.5, -3.0), (0.0, 0.0, 1.0)),
                                ('inside the box looking out',
                                 (1.4, -0.4, 0.9), (5.0, -6.0, 2.0)),
                                ('an orbit of 10 degrees',
                                 _orbit(CAM_A, 10.0), AIM)):
            ok, info = rp.draw(_cam(sc, eye, aim=aim), out, read_after=0,
                               read_ids=True)
            ids = info['ids']
            cov = ids[:, :, 3] >= 0.0
            t = np.clip(np.round(ids[:, :, 3]).astype(np.int64), 0, None)
            tv = V[T[t]]
            n_ = np.cross(tv[..., 1, :] - tv[..., 0, :],
                          tv[..., 2, :] - tv[..., 0, :])
            p = (tv * ids[:, :, :3, None].astype(np.float64)).sum(axis=2)
            back = cov & ((n_ * (np.asarray(eye) - p)).sum(axis=2) < 0.0)
            fell = np.all(np.abs(info['final'][:, :, :3] + 7.0) < 1e-3,
                          axis=2)
            if label.startswith('an orbit'):
                # measured: 0.090 with the side test and without it
                check(f'{label}: nothing is seen from its back, and no '
                      'more than 0.12 of the covered pixels fall to the '
                      'fallback (what the key did not see)',
                      ok and not back.any()
                      and float(np.mean(fell[cov])) <= 0.12,
                      f'{float(np.mean(fell[cov])):.3f} of the covered '
                      'pixels fall to the fallback')
                continue
            check(f'{label}: every pixel of a triangle seen from its back '
                  'is the fallback, none the key\'s picture of its front',
                  ok and back.sum() > 0.5 * W * H and fell[back].all(),
                  f'{int(back.sum())} back-face pixels, '
                  f'{int((back & ~fell).sum())} drawn from the key')
        rp.release()


def _means(keys, n, mat):
    """The fallback colours by hand from the keys' own ids and pictures
    (newest first): (per-triangle mean of the newest key that saw it or
    None, per-material mean over all keys or None, the covered pixels'
    mean)."""
    tri_mean = [None] * n
    msum, mcnt = {}, {}
    csum, ccnt = np.zeros(3), 0
    for ids, pic in keys:
        t = np.round(ids[:, :, 3]).astype(np.int64)
        cov = (ids[:, :, 3] >= 0.0) & (t < n)
        p = pic[:, :, :3].astype(np.float64)
        for tri in np.unique(t[cov]):
            sel = cov & (t == tri)
            if tri_mean[tri] is None:
                tri_mean[tri] = p[sel].mean(axis=0)
            m = int(mat[tri])
            msum[m] = msum.get(m, 0.0) + p[sel].sum(axis=0)
            mcnt[m] = mcnt.get(m, 0) + int(sel.sum())
        csum += p[cov].sum(axis=0)
        ccnt += int(cov.sum())
    mmean = {m: msum[m] / mcnt[m] for m in msum}
    return tri_mean, mmean, csum / max(ccnt, 1)


def test_h4_a_surface_no_key_saw_is_drawn_in_its_fallback_colour():
    """A point no key saw takes its triangle's mean in the newest key that
    saw the triangle; a triangle no key saw, its material's mean over
    the keys; a material no key saw, the mean of the keys' surfaces --
    never black. R255 (field): the table was the newest key's alone (a
    triangle only an older key saw took its material's mean in the
    newest), its last resort the picture's mean with the sky in it, and
    a table of zeros drew every unseen surface black with no test to
    say so."""
    # the table's rules on a frame made by hand: triangles 0 and 1 seen
    # (materials 0 and 1), triangle 2 unseen of a seen material,
    # triangle 3 of a material no pixel shows; one backdrop pixel
    mesh = NS(tris=np.zeros((4, 3), np.int32),
              mat_index=np.array([0, 1, 1, 2], np.int32))
    ids = np.full((1, 4, 4), -1.0, F32)
    ids[0, 0] = (1, 0, 0, 0)
    ids[0, 1] = (1, 0, 0, 0)
    ids[0, 2] = (1, 0, 0, 1)
    pic = np.array([[[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.9, 0.1, 0.3],
                     [5.0, 5.0, 5.0]]], F32)
    table, side, back, _st = RP.fallback_table(ids, pic, mesh)
    tab = table.reshape(-1, 4)[:, :3]
    check('a triangle the key saw: the mean of its pixels; an unseen '
          'triangle of a seen material: the material\'s mean; a material '
          'no pixel shows: the mean of the covered pixels (not the '
          'backdrop\'s)',
          np.allclose(tab[0], (0.3, 0.5, 0.7), atol=1e-6)
          and np.allclose(tab[2], (0.9, 0.1, 0.3), atol=1e-6)
          and np.allclose(tab[3], (1.5 / 3.0, 1.1 / 3.0, 1.7 / 3.0),
                          atol=1e-6)
          and np.allclose(back, (5.0, 5.0, 5.0)),
          str(tab[:4].round(4).tolist()))
    st = RT5._settings()
    sc = RT5._scene(st)
    n = int(sc.mesh.tris.shape[0])
    mat = np.asarray(sc.mesh.mat_index)
    with fakedevice.installed():
        rp, why, out, pic_a = _arm(sc, st, CAM_A)
        if not check('the key arms', rp is not None, str(why)):
            return
        far = _orbit(CAM_A, 180.0)
        cam = _cam(sc, far)
        ok, info = rp.draw(cam, out, read_after=0, read_ids=True)
        tables = [key.table for key in rp.keys]
        _sentinel(rp)
        ok2, info2 = rp.draw(cam, out, read_after=0)
        for key, table in zip(rp.keys, tables):
            device.bury_screen(key.table)
            key.table = table
        fell = (info['ids'][:, :, 3] >= 0.0) & np.all(
            np.abs(info2['final'][:, :, :3] + 7.0) < 1e-3, axis=2)
        tri_mean, mmean, frame = _means(
            [(np.asarray(rp.keys[0].ids.pixels), pic_a)], n, mat)
        t = np.round(info['ids'][:, :, 3]).astype(np.int64)
        want = np.zeros(info['final'].shape[:2] + (3,))
        for y, x in zip(*np.nonzero(fell)):
            tm = tri_mean[t[y, x]]
            want[y, x] = tm if tm is not None else \
                mmean.get(int(mat[t[y, x]]), frame)
        got = info['final'][:, :, :3]
        d = np.abs(got - want).max(axis=2)
        check('from the far side, every pixel no key saw is its fallback '
              'colour (its triangle\'s mean, else its material\'s), not '
              'black', ok and ok2 and fell.sum() > 0.1 * W * H
              and float(d[fell].max()) <= 1e-5
              and float(got[fell].max(axis=1).min()) > 0.01,
              f'{int(fell.sum())} pixels, largest difference '
              f'{float(d[fell].max()) if fell.any() else -1:.2e}, darkest '
              f'{float(got[fell].max(axis=1).min()) if fell.any() else -1:.3f}')
        # a second key from the far side: what it did not see of a
        # triangle the first key saw keeps the first key's mean
        rp2, why2, _o, pic_b = _arm(sc, st, far, prior=rp, out=out)
        if not check('the far key joins it', rp2 is rp
                     and len(rp.keys) == 2, str(why2)):
            return
        tri_mean, mmean, frame = _means(
            [(np.asarray(rp.keys[0].ids.pixels), pic_b),
             (np.asarray(rp.keys[1].ids.pixels), pic_a)], n, mat)
        seen_b = np.zeros(n, bool)
        kb = np.asarray(rp.keys[0].ids.pixels)
        seen_b[np.round(kb[:, :, 3][kb[:, :, 3] >= 0]).astype(np.int64)] \
            = True
        tab = np.asarray(rp.keys[0].table.pixels).reshape(-1, 4)[:n, :3]
        only_a = [i for i in range(n)
                  if not seen_b[i] and tri_mean[i] is not None]
        nobody = [i for i in range(n) if tri_mean[i] is None]
        da = max((float(np.abs(tab[i] - tri_mean[i]).max())
                  for i in only_a), default=1.0)
        dn = max((float(np.abs(tab[i] - mmean.get(int(mat[i]), frame))
                        .max()) for i in nobody), default=0.0)
        check('two keys: a triangle the newest key did not see and the '
              'older one did takes the older key\'s mean of it',
              len(only_a) > 10 and da <= 1e-5,
              f'{len(only_a)} triangles, largest difference {da:.2e}')
        check('... and one no key saw takes its material\'s mean over both '
              'keys', dn <= 1e-5,
              f'{len(nobody)} triangles, largest difference {dn:.2e}')
        rp.release()


def test_h5_a_reprojector_is_extended_only_by_its_own_scene_state():
    """preview._rt_arm extends the armed re-projector only with a refine
    of the scene version it was armed at, and reproject._compatible only
    with a key of the same mesh: a scene edit that lands while a refine
    runs, or a changed mesh, starts a new re-projector and releases the
    old one -- its keys show the scene as it was."""
    _label, kw, prep, _words, stands = LOOKS[1]
    (st, sc), (st_r, sc_r) = _look(kw, prep)
    with fakedevice.installed():
        vp, eng, now = _viewport(sc, st)
        try:
            _quiet(_rest, vp, eng, now, sc, CAM_A)
            rp = vp._rt_kit
            if not check('armed, the refusal standing',
                         getattr(rp, 'reproject', False) and stands
                         and vp._rt_stand is not None):
                return
            stood = vp._rt_stand[1]
            # the edit lands while the refine of the new version runs:
            # the worker arms from that refine before any kick drops the
            # old re-projector
            edited = copy.copy(sc)
            edited.lights = [copy.copy(l) for l in sc.lights]
            edited.lights[0].energy = float(sc.lights[0].energy) * 0.5
            vp.set_scene(edited, st)
            pic = _shown(sc_r, st_r, CAM_B)
            _quiet(vp._rt_arm, None, None, st, vp.version, picture=pic,
                   scene=edited, camera=RT5._vcam(edited, CAM_B),
                   stand=stood)
            rp2 = vp._rt_kit
            check('a refine of a newer scene version arms a new '
                  're-projector of the edited scene; the old one is '
                  'released, never extended',
                  getattr(rp2, 'reproject', False) and rp2 is not rp
                  and len(rp2.keys) == 1 and rp.dead == 'released'
                  and rp2.scene.lights[0].energy
                  == edited.lights[0].energy,
                  f'{"the same" if rp2 is rp else "a new"} re-projector, '
                  f'{len(getattr(rp2, "keys", ()))} key(s), the old one '
                  f'{rp.dead}')
        finally:
            RT5._wait(vp)
    # the mesh: the same triangles, one object moved
    st = RT5._settings()
    sc = RT5._scene(st)
    with fakedevice.installed():
        rp, why, out, _pic = _arm(sc, st, CAM_A)
        if not check('a key arms', rp is not None, str(why)):
            return
        moved = copy.copy(sc)
        moved.mesh = copy.copy(sc.mesh)
        verts = np.array(sc.mesh.verts, F32)
        ball = np.unique(np.asarray(sc.mesh.tris)[
            np.asarray(sc.mesh.mat_index) == 1])
        verts[ball, 2] += 0.4
        moved.mesh.verts = verts
        rp2, why2, _o, _p = _arm(moved, st, CAM_B, prior=rp, out=out)
        check('a key of a changed mesh starts a new re-projector and '
              'releases the old one',
              rp2 is not None and rp2 is not rp and len(rp2.keys) == 1
              and rp.dead == 'released',
              f'{why2}; {"the same" if rp2 is rp else "a new"} '
              f're-projector, {len(getattr(rp2, "keys", ()))} key(s)')
        if rp2 is not None:
            rp2.release()


def test_h6_a_busy_main_thread_or_a_render_region_arms_no_reprojector():
    """realtime._reprojectable: the exact road's refusals a re-projector
    does not stand in for -- a busy main thread (nobody's verdict: the
    next refine asks again) and a render region or Camera Frame Only (no
    whole frame to make a key of) -- arm none, by either road (arm,
    arm_plain), and the prior goes."""
    st = RT5._settings()
    sc = RT5._scene(st)
    sc.settings = st
    with fakedevice.installed():
        pic = _shown(sc, st, CAM_A)
        sc.camera.matrix_world = RT5.look_at_matrix(CAM_A, AIM)
        out = device.Target(W, H)
        made = []
        real = RP.arm_reprojector

        def counted(*a, **kw):
            made.append(1)
            return real(*a, **kw)

        rec = NS(meta={}, notes={})
        real_kit = RTM._arm_kit
        for why in ('the main thread was busy (the main thread did not '
                    'answer in 5 s)', 'a render region',
                    'Camera Frame Only'):
            prior, _w, _o, _p = _arm(sc, st, CAM_A, out=out)
            made.clear()
            RP.arm_reprojector = counted
            try:
                got, said = _quiet(RTM.arm_plain, sc, st, pic, out, why,
                                   prior=prior)
            finally:
                RP.arm_reprojector = real
            check(f'arm_plain, "{why[:28]}": no re-projector, none tried, '
                  'the prior released',
                  got is None and not made and said == why
                  and prior.dead == 'released', f'{got} {len(made)}')
            if got is not None:
                got.release()
            prior, _w, _o, _p = _arm(sc, st, CAM_A, out=out)
            made.clear()
            RTM._arm_kit = lambda *a, **kw: (None, why, None)
            RP.arm_reprojector = counted
            try:
                got, said = _quiet(RTM.arm, rec, {}, {}, out, prior=prior,
                                   picture=pic, scene=sc)
            finally:
                RTM._arm_kit = real_kit
                RP.arm_reprojector = real
            check(f'arm, "{why[:28]}": no re-projector, none tried, the '
                  'prior released',
                  got is None and not made and said == why
                  and prior.dead == 'released', f'{got} {len(made)}')
            if got is not None:
                got.release()


# ------------------------------------------------------- (I) the post chain


def _misregister(sc):
    sc.settings.outline = True


#: looks whose post chain MOVES the frame's pixels after they are
#: rendered (gpu/realtime.post_moves): (label, settings, scene edit, the
#: words the console names the stage by). Each moves something by more
#: than a pixel at 80 x 60 on the demo scene's frame (1): the weave at
#: seed 77 by 2.9 pixels, a dye layer by 2.5, the VHS chroma four dubs
#: deep by 4, the RF ghost 3 us late by 5, the paint by 4.3
MOVING = (
    ('Lens Distortion', dict(lens_distortion=0.4), None,
     'Lens Distortion moves the picture after it is rendered'),
    ('Chromatic Aberration', dict(chromatic_aberration=2.0), None,
     'Chromatic Aberration moves the picture after it is rendered'),
    ('both lens dials', dict(lens_distortion=-0.3, chromatic_aberration=1.0),
     None, 'Lens Distortion and Chromatic Aberration moves the picture'),
    ('CRT Curvature', dict(crt=True, crt_curvature=0.5), None,
     'CRT Curvature moves the picture after it is rendered'),
    ('Lens Flare', dict(lens_flare=True), None,
     'Lens Flare draws the picture again after it is rendered'),
    ('Gate Weave', dict(film_weave=8.0, seed=77), None,
     'Gate Weave moves the picture after it is rendered (by 2.9 pixels)'),
    ('a dye Register', dict(film_process='THREE_STRIP', film_register=3.0),
     None, 'the dye Register moves the picture after it is rendered'),
    ('a VHS tape', dict(tape='VHS', tape_generations=4), None,
     'the VHS tape moves the picture after it is rendered (its chroma '
     'lands 4 pixels'),
    ('an RF ghost', dict(signal='RF', rf_ghost=0.5, rf_ghost_delay=3.0),
     None, 'the RF ghost draws the picture again after it is rendered '
     '(5 pixels'),
    ('Paint Misregistration', dict(film_misregister=6.0), _misregister,
     'Paint Misregistration moves the painted colour off the surfaces'),
)

#: the same stages with the dial at zero or moving a pixel at most, and
#: looks anchored to the screen that move nothing: each still arms
STILL = (
    ('Lens Distortion at zero', dict(lens_distortion=0.0)),
    ('CRT scanlines and a mask, no Curvature',
     dict(crt=True, crt_curvature=0.0, crt_scanlines=0.5,
          crt_mask='APERTURE')),
    ('Lens Flare at zero intensity', dict(lens_flare=True,
                                          flare_intensity=0.0)),
    ('Gate Weave of a preset (0.6 pixels)', dict(film_weave=0.6)),
    ('a Betacam tape (no Y/C delay, no tear at this frame)',
     dict(tape='BETACAM')),
    ('an RF cable with no ghost', dict(signal='RF', rf_ghost=0.0)),
    ('an ordered dither to 12 bits', dict(color_depth='12',
                                          dither='BAYER4')),
    ('Composite Video', dict(composite=True, composite_dot_crawl=1.0)),
)

#: a refusal of the exact road a re-projector stands in for
_STAND = RTM._Standing('fog coloured from the backdrop (a CPU sky per frame)')
_EITHER = 'moving frames cannot be re-projected either'


def _forget_either():
    said = RTM._session()['said']
    for line in [x for x in said if _EITHER in x]:
        said.discard(line)


def _either_lines():
    return [x for x in RTM._session()['said'] if _EITHER in x]


def test_h7_a_stage_that_moves_the_picture_arms_no_reprojector():
    """R255 (field). A key is the frame AS SHOWN, after the post chain,
    and the pass reads each of its pixels as the surface point its ids
    name there. With Lens Distortion 0.4 a key armed (identity trial
    0.0%) and a view orbited 10 degrees was within 0.05 of the standard
    road on 0.512 of its pixels, against 0.737 for not moving at all. A
    frame with a stage that moves pixels by more than one is refused by
    the stage's name, by either road (arm, arm_plain), before anything
    is uploaded; the panel keeps the exact road's reason and the prior
    goes. The dial at zero, a shift of a pixel or less and a look
    anchored to the screen still arm."""
    real = RP.arm_reprojector
    real_kit = RTM._arm_kit
    made = []

    def counted(*a, **kw):
        made.append(1)
        return real(*a, **kw)

    with fakedevice.installed():
        for label, kw, prep in [(m[0], m[1], m[2]) for m in MOVING] \
                + [(t[0], t[1], None) for t in STILL]:
            moving = [m for m in MOVING if m[0] == label]
            words = moving[0][3] if moving else None
            st = RT5._settings(**kw)
            sc = RT5._scene(st)
            sc.settings = st
            if prep is not None:
                prep(sc)
            pic = _shown(sc, st, CAM_A)
            sc.camera.matrix_world = RT5.look_at_matrix(CAM_A, AIM)
            out = device.Target(W, H)
            for road in ('arm_plain', 'arm'):
                prior, _w, _o, _p = _arm(sc, st, CAM_A, out=out,
                                         picture=pic)
                if prior is None:
                    check(f'{label}: a prior re-projector to start from',
                          False, str(_w))
                    continue
                made.clear()
                _forget_either()
                RP.arm_reprojector = counted
                RTM.LAST.update(status='refused', why=str(_STAND))
                try:
                    if road == 'arm_plain':
                        got, said = _quiet(RTM.arm_plain, sc, st, pic, out,
                                           _STAND, prior=prior)
                    else:
                        RTM._arm_kit = lambda *a, **k: (None, _STAND, None)
                        got, said = _quiet(
                            RTM.arm, NS(meta={}, notes={}), {}, {}, out,
                            prior=prior, picture=pic, scene=sc)
                finally:
                    RTM._arm_kit = real_kit
                    RP.arm_reprojector = real
                lines = _either_lines()
                if words is not None:
                    check(f'{road}, {label}: no re-projector and none tried; '
                          'the console names the stage; the panel keeps the '
                          "exact road's reason; the prior released",
                          got is None and not made and said == _STAND
                          and len(lines) == 1 and words in lines[0]
                          and RTM.LAST.get('why') == str(_STAND)
                          and prior.dead == 'released',
                          f'{got} tried {len(made)}; {lines}')
                else:
                    check(f'{road}, {label}: a re-projector is armed',
                          getattr(got, 'reproject', False) and not lines
                          and said == _STAND, f'{got} {lines}')
                if got is not None and got is not prior:
                    got.release()
                if prior.dead is None:
                    prior.release()


def test_h8_the_key_the_ids_and_the_moving_frames_are_one_size():
    """R255 (field). Under Preview Scale the refine renders at the
    region's size over the scale (preview.shape_settings, the worker),
    the post chain hands back exactly that size (target_size; the
    viewport's settings carry no Pixel Scale and a square pixel), the
    re-projector's ids target and its moving frames are that size, and a
    move drawn while the user's motion pixel size is set is still that
    size (drafts take the motion pixel size; a re-projected move is no
    draft). A resized region is drawn by the standard road until the
    next refine arms at its size."""
    for scale, orbit in ((2, 0), (1, 4)):
        st = RT5._settings(preview_scale=scale, orbit_scale=orbit)
        st.output_scale, st.pixel_aspect_x = '2X', 2.0
        sc = RT5._scene(st)
        st.preview_scale, st.orbit_scale = scale, orbit
        _bryce(sc)
        tag = f'Preview Scale {scale}, motion pixel size {orbit or "Auto"}'
        w0, h0 = max(W // scale, 4), max(H // scale, 4)
        with fakedevice.installed():
            vp, eng, now = _viewport(sc, st)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    _rest(vp, eng, now, sc, CAM_A)
                rp = vp._rt_kit
                frame = np.asarray(vp.frame)
                check(f'{tag}: the key picture is the refine\'s size, the '
                      're-projector and its ids target too, and its trial '
                      'passed', getattr(rp, 'reproject', False)
                      and frame.shape[:2] == (h0, w0)
                      and (rp.width, rp.height) == (w0, h0)
                      and rp.usable(w0, h0)
                      and float(rp.trial_share) <= RTM.TRIAL_SHARE,
                      f'{frame.shape} {getattr(rp, "width", None)} x '
                      f'{getattr(rp, "height", None)} '
                      f'{getattr(rp, "trial_share", None)}')
                if not getattr(rp, 'reproject', False):
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    RT5._move(vp, eng, sc, _orbit(CAM_A, 10.0))
                    ok = bool(vp.slices) and vp._rt_step(vp.slices.pop())
                got = np.asarray(device.read_target(vp._rt_out))
                check(f'{tag}: a move is a hardware frame of the refine\'s '
                      'size', ok and got.shape[:2] == (h0, w0)
                      and RT5._screen(vp)[0] == 'hardware',
                      f'{ok} {got.shape}')
                vp.want(RT5._vcam(sc, _orbit(CAM_A, 12.0)), W + 8, H)
                check(f'{tag}: a resized region is not drawn by the '
                      're-projector', vp._rt_ready(W + 8, H, None) is None)
            finally:
                RT5._wait(vp)


# ------------------------------------------------------------------ the run


def main():
    utf8_console()
    fakebpy.install()
    print('R255 (field): a moving view re-projected from the frames at rest')
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    # the realtime module's budgets are wall time on a GLSL interpreter
    # in NumPy (see test_r255_realtime.main): lifted, as there
    RTM.SLOW_FRAME_MS = 1e12
    RTM.STEP_BUDGET_MS = 1e12
    RTM.SETTLE_BUDGET_MS = 1e12
    try:
        for name, fn in tests:
            print(f'\n{name}')
            try:
                fn()
            except Exception:                                   # noqa: BLE001
                check(f'{name} ran', False, traceback.format_exc())
    finally:
        RTM.SLOW_FRAME_MS = RT5.SLOW_FRAME_MS_REAL
        RTM.STEP_BUDGET_MS = RT5.STEP_BUDGET_MS_REAL
        RTM.SETTLE_BUDGET_MS = RT5.SETTLE_BUDGET_MS_REAL
    print()
    if FAILS:
        print(f'{len(FAILS)} FAILED:')
        for f in FAILS:
            print(f'  - {f}')
        return 1
    print(f'all {len(tests)} R255 re-projection tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
