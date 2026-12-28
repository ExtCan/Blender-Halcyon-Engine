"""Post chain: everything between the shaded framebuffer and the file on disk.

Order matters, and this is the order the hardware imposed:

    optical (glow / star / flare, in linear light)
      -> display transform (exposure, gamma, contrast, saturation)
      -> colour depth + dither + palette      [the framebuffer]
      -> composite NTSC encode/decode         [the cable]
      -> interlace                            [the signal]
      -> CRT mask, scanlines, curvature       [the glass]
      -> JPEG artefacts                       [the file]
      -> nearest-neighbour upscale / pixel aspect

Doing glow before quantisation and scanlines after it is not a stylistic
choice: a 1996 machine glowed in the framebuffer and scanned on the tube.
"""

import numpy as np

from . import dither as DI
from . import mathx as M
from . import palette as PA
from . import palette_era as PE

DEPTH_BITS = {
    '32': (8, 8, 8), '24': (8, 8, 8), '16': (5, 6, 5), '15': (5, 5, 5),
    '12': (4, 4, 4), '9': (3, 3, 3), '8': (3, 3, 2),
}


# ------------------------------------------------------------------ helpers


def _blur_h(img, radius, passes=3):
    """Separable box blur; at the default three passes, an accurate Gaussian.

    One pass is an honest square box -- the Glow Shape setting hands that
    difference to the user, so the pass count is a parameter, not a constant.
    """
    r = int(max(radius, 0))
    if r <= 0:
        return img
    out = img
    k = 2 * r + 1
    for _ in range(max(int(passes), 1)):
        pad = np.pad(out, ((0, 0), (r, r), (0, 0)), mode='edge')
        cs = np.cumsum(pad, axis=1, dtype=np.float32)
        cs = np.concatenate([np.zeros((cs.shape[0], 1, cs.shape[2]), np.float32), cs], 1)
        out = (cs[:, k:] - cs[:, :-k]) / k
    return out


def blur(img, radius, passes=3):
    if radius <= 0:
        return img
    out = _blur_h(img, radius, passes)
    out = np.transpose(_blur_h(np.transpose(out, (1, 0, 2)), radius, passes),
                       (1, 0, 2))
    return out.astype(np.float32)


def _kawase(img, radius):
    """The Kawase bloom: repeated 4-tap diagonal passes at growing offsets.

    The GPU-era trick (Masaki Kawase, GDC 2003) that stood in for a wide
    Gaussian on hardware that could not afford one: each pass averages the
    four diagonal neighbours a little further out than the last. The result
    spreads wider per tap than a box and carries the slightly ringed,
    bloomier halo the technique is known for.
    """
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = img
    o, total = 0.5, 0.0
    while total < float(radius):
        acc = None
        for dx, dy in ((o, o), (o, -o), (-o, o), (-o, -o)):
            s = _resample(out, xx + dx, yy + dy)
            acc = s if acc is None else acc + s
        out = acc * 0.25
        total += o
        o += 1.0
    return out.astype(np.float32)


def _resample(img, xs, ys):
    """Bilinear sample of an (H,W,C) image at float coords."""
    h, w = img.shape[:2]
    x = np.clip(xs, 0, w - 1)
    y = np.clip(ys, 0, h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    a = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    b = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


# ------------------------------------------------------------------ optical


def glow(rgb, st):
    """Framebuffer bloom: threshold, blur, add back."""
    if not st.glow or st.glow_intensity <= 0:
        return rgb
    lum = M.luminance(rgb)
    over = np.maximum(lum - st.glow_threshold, 0.0)[:, :, None]
    bright = rgb * (over / np.maximum(lum[:, :, None], 1e-5))
    r = max(int(st.glow_radius), 1)
    q = str(st.glow_quality)
    # three genuinely different halos. BOX used to run the same triple box
    # as GAUSS (identical pictures) and KAWASE had no branch at all -- all
    # three enum values produced one glow (found by the settings audit)
    if q == 'BOX':
        b = blur(bright, r, passes=1)      # one square box: the flat halo
    elif q == 'KAWASE':
        b = _kawase(bright, r)
    else:
        b = blur(bright, r)                # triple box: the Gaussian bell
    return (rgb + b * st.glow_intensity).astype(np.float32)


def star_filter(rgb, st):
    """Cross-screen filter: streaks radiating from every highlight."""
    if not st.star_filter or st.star_intensity <= 0:
        return rgb
    lum = M.luminance(rgb)
    mask = (lum > st.glow_threshold)[:, :, None]
    bright = rgb * mask
    if not mask.any():
        return rgb
    h, w = rgb.shape[:2]
    acc = np.zeros_like(rgb)
    n = max(int(st.star_points), 2)
    length = max(int(st.star_length), 1)
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        ang = st.star_rotation + i * (np.pi * 2.0 / n)
        dx, dy = np.cos(ang), np.sin(ang)
        streak = np.zeros_like(rgb)
        for s in range(1, length):
            fall = (1.0 - s / length) ** 2
            sx = np.clip(xx - dx * s, 0, w - 1).astype(np.int32)
            sy = np.clip(yy - dy * s, 0, h - 1).astype(np.int32)
            streak += bright[sy, sx] * fall
        acc += streak / length
    return (rgb + acc * st.star_intensity).astype(np.float32)


def lamp_flares(rgb, st, sources):
    """Per-lamp lens flares: the Video Post / LightWave anatomy.

    Each source (built by the renderer with its screen anchor and its
    VISIBILITY fraction) draws the classic kit in linear light: a hot
    core with a tight spike, chromatic halo rings, a rotatable star of
    streaks, and a march of soft hexagonal aperture ghosts along the
    line through frame centre. Everything is a pure function of the
    source list -- deterministic, no thresholds, no image feedback --
    and every element is scaled by the source's visibility, so a flare
    dies exactly as its lamp slips behind geometry, which is the whole
    period behaviour.
    """
    if not sources:
        return rgb
    h, w = rgb.shape[:2]
    m = float(min(w, h))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    out = rgb
    add = np.zeros_like(rgb)
    for src in sources:
        inten = float(src.get('intensity', 0.0))
        if inten <= 0.0:
            continue
        scale = max(float(src.get('scale', 1.0)), 0.05)
        sx = (float(src['x']) * 0.5 + 0.5) * (w - 1)
        sy = (float(src['y']) * 0.5 + 0.5) * (h - 1)
        col = np.asarray(src.get('color', (1, 1, 1)), np.float32)
        col = col / max(float(col.max()), 1e-6)
        nx = (xx - sx) / (m * scale)
        ny = (yy - sy) / (m * scale)
        nd = np.sqrt(nx * nx + ny * ny)

        # the hot core and its tight spike
        elem = np.exp(-(nd / 0.05) ** 2) * 0.9 \
            + np.exp(-(nd / 0.012) ** 2) * 1.6
        acc = col[None, None, :] * elem[:, :, None]

        # chromatic halo rings: each channel's ring lands at a slightly
        # different radius, which is what smeared the era's halos into
        # little rainbows
        for k in range(max(int(src.get('rings', 0)), 0)):
            rr = 0.14 + 0.11 * k
            for ci, off in enumerate((-0.008, 0.0, 0.008)):
                band = np.exp(-(((nd - (rr + off)) / 0.014) ** 2))
                acc[:, :, ci] += band * (0.22 / (1.0 + k)) * col[ci]

        # the star: N spokes, fixed base rotation, bright near the
        # source and fading along their length
        n_st = max(int(src.get('streaks', 0)), 0)
        if n_st > 0:
            base = 0.4363                     # ~25 degrees, the classic tilt
            for i in range(min(n_st, 16)):
                th = base + i * (2.0 * np.pi / n_st)
                ux, uy = np.cos(th), np.sin(th)
                proj = nx * ux + ny * uy
                perp = np.abs(nx * uy - ny * ux)
                spoke = np.exp(-(perp / 0.006) ** 2) \
                    * np.exp(-np.maximum(proj, 0.0) / 0.45)
                spoke = np.where(proj > 0.0, spoke, 0.0)
                acc += col[None, None, :] * (spoke * 0.35)[:, :, None]

        # aperture ghosts marching through the frame centre: soft
        # hexagons, deterministic sizes and tints per index
        n_gh = max(int(src.get('ghosts', 0)), 0)
        tints = np.array([[1.0, 0.72, 0.45], [0.45, 0.8, 1.0],
                          [0.8, 1.0, 0.6], [1.0, 0.55, 0.9],
                          [0.6, 0.62, 1.0], [1.0, 0.95, 0.6]], np.float32)
        spread = (0.35, 0.62, 0.9, 1.2, 1.55, 1.95, 0.5, 0.76, 1.05,
                  1.38, 1.75, 2.2)
        for g in range(min(n_gh, len(spread))):
            t = spread[g]
            gx = sx + (cx - sx) * t
            gy = sy + (cy - sy) * t
            hsh = (g * 2654435761) % 977
            r_g = (0.02 + 0.03 * (hsh / 977.0)) * m * scale
            dxg = xx - gx
            dyg = yy - gy
            # soft hexagon: the largest of three axis projections
            a0 = np.abs(dxg)
            a1 = np.abs(dxg * 0.5 + dyg * 0.8660254)
            a2 = np.abs(dxg * 0.5 - dyg * 0.8660254)
            dhex = np.maximum(a0, np.maximum(a1, a2))
            iris = np.clip((r_g - dhex) / (0.35 * r_g), 0.0, 1.0)
            iris = iris * iris * (3.0 - 2.0 * iris)
            tint = tints[g % len(tints)] * col
            acc += tint[None, None, :] * (iris * (0.5 / (1.0 + g)))[:, :, None]

        add += acc * inten
    return (out + add).astype(np.float32)


def lens_flare_on(st):
    """R255 (field): whether the Lens Flare stage runs. The chain's
    switch, and the viewport's re-projection reads it, so the two cannot
    drift (gpu/realtime.post_moves)."""
    return bool(st.lens_flare) and float(st.flare_intensity) > 0


def lens_flare(rgb, st):
    """Ghost images of the bright spots mirrored through the frame centre."""
    if not lens_flare_on(st):
        return rgb
    h, w = rgb.shape[:2]
    lum = M.luminance(rgb)
    bright = rgb * (lum > max(st.glow_threshold, 0.9))[:, :, None]
    if not np.any(bright):
        return rgb
    small = blur(bright, max(w // 64, 2))
    acc = np.zeros_like(rgb)
    tints = np.array([[1.0, 0.7, 0.4], [0.4, 0.8, 1.0], [0.8, 1.0, 0.6],
                      [1.0, 0.5, 0.9], [0.6, 0.6, 1.0]], np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    for g in range(max(int(st.flare_ghosts), 1)):
        scale = -(g + 1) * 0.45 + 0.2
        sx = cx + (xx - cx) / max(abs(scale), 0.05) * np.sign(scale)
        sy = cy + (yy - cy) / max(abs(scale), 0.05) * np.sign(scale)
        acc += _resample(small, sx, sy) * tints[g % len(tints)][None, None, :]
    if st.flare_streak > 0:
        wide = blur(bright, max(w // 8, 4))
        acc += wide * st.flare_streak
    return (rgb + acc * st.flare_intensity).astype(np.float32)


# -------------------------------------------------------- display transform


def display_transform(rgb, st):
    out = rgb * float(st.exposure)
    if st.color_management == 'FILMIC':
        out = out / (out + 0.6)
    elif st.color_management == 'REINHARD':
        out = out / (1.0 + out)
    elif st.color_management == 'SRGB':
        out = M.linear_to_srgb(np.clip(out, 0.0, 1.0))
    out = out + float(st.brightness)
    if abs(st.contrast) > 1e-6:
        c = float(st.contrast)
        out = np.clip((out - 0.5) * (1.0 + c) + 0.5, 0.0, None)
    if abs(st.saturation - 1.0) > 1e-6:
        lum = M.luminance(out)[:, :, None]
        out = lum + (out - lum) * float(st.saturation)
    g = float(st.gamma)
    if abs(g - 1.0) > 1e-6:
        out = np.power(np.maximum(out, 0.0), 1.0 / max(g, 1e-3))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------ colour depth


def _palette_for_raw(st, size, rgb, seed, mode=None):
    """The palette for this frame, reused across frames when locked.

    An adaptive palette recomputed every frame does not merely cost time: median
    cut lands somewhere slightly different on each frame, so the colours crawl.
    Locking it is both faster and steadier, which is why it defaults to on.
    """
    mode = mode or st.palette_mode
    if mode == 'CUSTOM':
        # R202: the image IS the palette. Extracted at export from the
        # picked Palette Image (deterministic, luma-sorted); with no
        # image picked, CUSTOM keeps its old adaptive behaviour
        cols = getattr(st, 'palette_colors', None)
        if cols:
            return np.asarray(cols, np.float32).reshape(-1, 3)
    if mode != 'ADAPTIVE' or not getattr(st, 'palette_lock', True):
        return PA.get_palette(mode, size, rgb.reshape(-1, 3),
                              st.palette_method, seed)
    key = ('ADAPTIVE', int(size), str(st.palette_method), int(seed))
    return PA.cached_adaptive(
        key, lambda: PA.get_palette(mode, size, rgb.reshape(-1, 3),
                                    st.palette_method, seed))


def _palette_for(st, size, rgb, seed, mode=None):
    """R251: every palette road sees the registers snapped to the machine's DAC (palette_era.snap_registers)."""
    return PE.snap_registers(_palette_for_raw(st, size, rgb, seed, mode), st)


def reduce_depth(rgb, st, seed=0):
    """Framebuffer quantisation: bit depth, palette and dither together."""
    depth = str(st.color_depth)
    kind = st.dither
    strength = float(st.dither_strength)

    # R251: the era colour roads own the stage when selected (palette_era)
    era = PE.reduce_depth_era(rgb, st, seed)
    if era is not None:
        return era

    if depth in ('HAM6', 'HAM8'):
        bits = 8 if depth == 'HAM8' else 6
        base = _palette_for(st, 16 if bits == 6 else 64, rgb, seed,
                            mode=('ADAPTIVE' if st.palette_mode == 'ADAPTIVE'
                                  else st.palette_mode))
        if kind != 'NONE':
            rgb = DI.apply_dither(rgb, base, kind, strength, st.dither_serpentine,
                                  seed=seed)
        img, _base = PA.ham_encode(rgb, bits)
        return img.astype(np.float32)

    if depth == '1':
        lum = M.luminance(rgb)[:, :, None]
        pal = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], np.float32)
        img = np.repeat(lum, 3, axis=2)
        if kind == 'NONE':
            return (img > 0.5).astype(np.float32)
        return DI.apply_dither(img, pal, kind, strength, st.dither_serpentine,
                               seed=seed)

    if depth in ('8', '4') or st.palette_mode != 'ADAPTIVE' or \
            st.color_depth in ('8', '4'):
        if depth in DEPTH_BITS and st.palette_mode == 'ADAPTIVE' and depth != '8':
            pass
        else:
            size = int(st.palette_size)
            if depth == '4':
                size = min(size, 16)
            elif depth == '8':
                size = min(size, 256)
            pal = _palette_for(st, size, rgb, seed)
            if kind == 'NONE':
                icm = PA.get_inverse_colormap(pal)   # R251: cached, bitwise the fresh one
                idx = icm.lookup(rgb.reshape(-1, 3))
                return pal[idx].reshape(rgb.shape).astype(np.float32)
            return DI.apply_dither(rgb, pal, kind, strength, st.dither_serpentine,
                                   seed=seed)

    bits = DEPTH_BITS.get(depth, (8, 8, 8))
    if kind == 'NONE':
        return PA.snap_bits(rgb, *bits)
    if kind.startswith('BAYER') or kind in ('HALFTONE', 'NOISE'):
        return DI.ordered_bits(rgb, bits, kind, strength)
    levels = [np.linspace(0, 1, 1 << b, dtype=np.float32) for b in bits]
    grid = np.stack(np.meshgrid(*levels, indexing='ij'), -1).reshape(-1, 3)
    if grid.shape[0] > 4096:
        # a 16-bit lattice is 65,536 entries -- too many to diffuse against
        # as a palette, and this used to silently snap_bits instead: Floyd-
        # Steinberg at High Color, THE era pairing, quietly did nothing
        # (found by the settings audit). The lattice is separable, so each
        # channel diffuses against its own level ramp instead.
        return DI.diffusion_bits(rgb, bits, kind, strength,
                                 st.dither_serpentine, seed=seed)
    return DI.apply_dither(rgb, grid.astype(np.float32), kind, strength,
                           st.dither_serpentine, seed=seed)


# --------------------------------------------------------- composite / CRT

RGB2YIQ = np.array([[0.299, 0.587, 0.114],
                    [0.5959, -0.2746, -0.3213],
                    [0.2115, -0.5227, 0.3112]], np.float32)
YIQ2RGB = np.linalg.inv(RGB2YIQ).astype(np.float32)


def composite_ntsc(rgb, st, frame=0):
    """Bandwidth-limit the chroma the way a composite cable did."""
    if not st.composite:
        return rgb
    h, w = rgb.shape[:2]
    yiq = rgb @ RGB2YIQ.T
    bleed = float(st.composite_bleed)
    ri = max(int(round(w / 320.0 * 6.0 * bleed)), 1)
    rq = max(int(round(w / 320.0 * 12.0 * bleed)), 1)
    yiq[:, :, 1] = _blur_h(yiq[:, :, 1:2], ri)[:, :, 0]
    yiq[:, :, 2] = _blur_h(yiq[:, :, 2:3], rq)[:, :, 0]
    if st.composite_ringing > 0:
        y = yiq[:, :, 0]
        soft = _blur_h(y[:, :, None], 2)[:, :, 0]
        yiq[:, :, 0] = y + (y - soft) * float(st.composite_ringing) * 2.0
    if st.composite_dot_crawl > 0:
        xs = np.arange(w, dtype=np.float32)[None, :]
        ys = np.arange(h, dtype=np.float32)[:, None]
        phase = (xs * 0.5 + ys * 0.5 + frame * 0.5) * np.pi
        crawl = np.sin(phase) * float(st.composite_dot_crawl) * 0.06
        chroma = np.sqrt(yiq[:, :, 1] ** 2 + yiq[:, :, 2] ** 2)
        yiq[:, :, 0] += crawl * chroma
    return np.clip(yiq @ YIQ2RGB.T, 0.0, 1.0).astype(np.float32)


def interlace(rgb, st, frame=0):
    if st.interlace == 'NONE':
        return rgb
    out = rgb.copy()
    field = frame % 2 if st.interlace == 'FIELDS' else 0
    rows = np.arange(rgb.shape[0])
    off = (rows % 2) != field
    if st.interlace == 'FIELDS':
        out[off] = rgb[np.clip(rows[off] - 1, 0, rgb.shape[0] - 1)]
    else:
        out[off] *= 0.55
    return out


def crt_curvature_on(st):
    """R255 (field): whether the CRT stage bows the picture (Curvature
    on the glass). The stage's switch, and the viewport's re-projection
    reads it (gpu/realtime.post_moves)."""
    return bool(st.crt) and st.crt_curvature > 0


def crt(rgb, st):
    if not st.crt:
        return rgb
    h, w = rgb.shape[:2]
    out = rgb
    if st.crt_bloom > 0:
        out = np.clip(out + blur(out, max(int(w / 160), 1)) * st.crt_bloom, 0, 2)
    if st.crt_mask != 'NONE' and st.crt_mask_strength > 0:
        out = out * _mask(h, w, st.crt_mask, st.crt_mask_strength)
    if st.crt_scanlines > 0:
        rows = np.arange(h, dtype=np.float32)[:, None, None]
        s = 1.0 - st.crt_scanlines * (0.5 + 0.5 * np.cos(rows * np.pi))
        out = out * np.clip(s, 0.0, 1.0)
    if crt_curvature_on(st):
        out = _barrel(out, st.crt_curvature)
    if st.crt_vignette > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx / max(w - 1, 1)) * 2 - 1
        ny = (yy / max(h - 1, 1)) * 2 - 1
        r2 = nx * nx + ny * ny
        out = out * np.clip(1.0 - r2 * st.crt_vignette * 0.5, 0.0, 1.0)[:, :, None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _mask(h, w, kind, strength):
    m = np.ones((h, w, 3), np.float32)
    cols = np.arange(w)
    if kind == 'APERTURE':
        for c in range(3):
            m[:, :, c] = np.where(cols % 3 == c, 1.0, 1.0 - strength)[None, :]
    elif kind == 'SLOT':
        rows = np.arange(h)[:, None]
        stagger = (rows // 2 % 2) * 1
        idx = (cols[None, :] + stagger) % 3
        for c in range(3):
            m[:, :, c] = np.where(idx == c, 1.0, 1.0 - strength)
        m *= np.where(rows % 4 == 3, 1.0 - strength * 0.5, 1.0)[:, :, None]
    elif kind == 'SHADOW':
        rows = np.arange(h)[:, None]
        idx = (cols[None, :] + (rows % 2) * 2) % 3
        for c in range(3):
            m[:, :, c] = np.where(idx == c, 1.0, 1.0 - strength)
    return m


def _barrel(img, amount):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1)) * 2 - 1
    ny = (yy / max(h - 1, 1)) * 2 - 1
    r2 = nx * nx + ny * ny
    k = amount * 0.25
    sx = nx * (1.0 + k * r2)
    sy = ny * (1.0 + k * r2)
    inside = (np.abs(sx) <= 1.0) & (np.abs(sy) <= 1.0)
    px = (sx * 0.5 + 0.5) * (w - 1)
    py = (sy * 0.5 + 0.5) * (h - 1)
    out = _resample(img, px, py)
    return out * inside[:, :, None]


# ------------------------------------------------------------ lens and depth


def lens_stage(st):
    """R255 (field): the name the Lens Distortion stage runs under, or
    None when both its dials are at zero: one stage, two dials, named by
    the one that is on. The chain's switch and its readback's name, and
    the viewport's re-projection reads it (gpu/realtime.post_moves)."""
    ld = abs(float(st.lens_distortion)) >= 1e-5
    ca = abs(float(st.chromatic_aberration)) >= 1e-5
    if ld and ca:
        return 'lens distortion and chromatic aberration'
    if ca:
        return 'chromatic aberration'
    return 'lens distortion' if ld else None


def lens_distortion(rgb, st):
    """Barrel or pincushion distortion with per-channel dispersion.

    Splitting the three channels by slightly different amounts is chromatic
    aberration: a real lens does not focus red and blue to the same place, and
    the fringing that produces is one of the clearest tells of an image that
    went through glass rather than straight to a framebuffer.
    """
    k = float(st.lens_distortion)
    ca = float(st.chromatic_aberration)
    if abs(k) < 1e-5 and abs(ca) < 1e-5:
        return rgb
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1)) * 2.0 - 1.0
    ny = (yy / max(h - 1, 1)) * 2.0 - 1.0
    r2 = nx * nx + ny * ny
    out = np.empty_like(rgb)
    # red pushed out, blue pulled in, green left alone
    for ch, spread in ((0, 1.0), (1, 0.0), (2, -1.0)):
        amount = k + ca * spread * 0.02
        sx = nx * (1.0 + amount * r2)
        sy = ny * (1.0 + amount * r2)
        px = (sx * 0.5 + 0.5) * (w - 1)
        py = (sy * 0.5 + 0.5) * (h - 1)
        out[:, :, ch] = _resample(rgb[:, :, ch:ch + 1], px, py)[:, :, 0]
    if st.lens_vignette_edges:
        inside = (np.abs(nx * (1.0 + k * r2)) <= 1.0) & \
                 (np.abs(ny * (1.0 + k * r2)) <= 1.0)
        out *= inside[:, :, None]
    return out.astype(np.float32)


def _shaft_step(flat, w, h, xx, yy, cx, cy, t):
    """One resample of the thresholded frame toward (cx, cy): the bilinear
    statements of _resample, with the four taps gathered by np.take through
    flat row * w + column indices (2-D fancy indexing built five temporaries
    per tap). `xx` / `yy` are the destination pixels' own coordinates -- the
    whole frame, or the window of it that can receive light at this step."""
    px = xx + (cx - xx) * t
    py = yy + (cy - yy) * t
    x = np.clip(px, 0, w - 1)
    y = np.clip(py, 0, h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    r0 = y0 * w
    r1 = y1 * w
    a = np.take(flat, r0 + x0, axis=0) * (1 - fx) \
        + np.take(flat, r0 + x1, axis=0) * fx
    b = np.take(flat, r1 + x0, axis=0) * (1 - fx) \
        + np.take(flat, r1 + x1, axis=0) * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


def _shaft_window(lo, hi, c, t, n):
    """The destination pixels [i0, i1) along one axis that can read a
    bright pixel in [lo, hi] at march step `t` toward centre `c`. The
    sample sits at i + (c - i) * t and is clamped into the frame, so a
    bright edge column is read by everything beyond it. One pixel of
    slack each side covers the bilinear tap and the float rounding; a
    wider window only computes zeros, so the picture cannot move."""
    if t >= 1.0:
        return 0, n
    i0, i1 = 0, n
    if lo - 1 > 0:
        i0 = int(np.floor((lo - 1 - c * t) / (1.0 - t))) - 1
    if hi + 1 < n - 1:
        i1 = int(np.ceil((hi + 1 - c * t) / (1.0 - t))) + 2
    return max(i0, 0), min(i1, n)


def _shaft_march(bright, st, centres):
    """The summed smear of `bright` toward each (cx, cy, strength) centre,
    in pixels of `bright` -- light_shafts' march.

    R254: the same sums in the same order as the stage always computed
    (so F12 is bitwise what it was), at a fraction of the cost: the taps
    are gathered through flat indices, each step only visits the window
    of the frame its samples can find a bright pixel from (everything
    else adds an exact zero), and the steps of one source are resampled
    on a few threads and ACCUMULATED IN STEP ORDER -- NumPy releases the
    interpreter lock inside take and the arithmetic, and the order of
    the float additions is what the picture depends on."""
    h, w = bright.shape[:2]
    flat = np.ascontiguousarray(bright).reshape(h * w, bright.shape[2])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nz = np.any(bright != 0.0, axis=2)
    rows = np.nonzero(nz.any(axis=1))[0]
    cols = np.nonzero(nz.any(axis=0))[0]
    # a NaN or an infinity spreads through every tap it touches: no window
    whole = not bool(np.isfinite(flat).all()) or rows.size == 0
    total = np.zeros_like(bright)
    steps = max(int(st.shaft_samples), 1)
    length = float(st.shaft_length)
    decay = float(st.shaft_decay)
    import os as _os
    workers = max(min((_os.cpu_count() or 2) - 1, 4), 1)
    if h * w * steps < 2000000:
        workers = 1                  # a small frame: the pool costs more
    pool = None
    if workers > 1:
        import concurrent.futures as _fut
        pool = _fut.ThreadPoolExecutor(max_workers=workers)

    def one(job):
        t, cx, cy = job
        if whole:
            y0, y1, x0, x1 = 0, h, 0, w
        else:
            x0, x1 = _shaft_window(int(cols[0]), int(cols[-1]), cx, t, w)
            y0, y1 = _shaft_window(int(rows[0]), int(rows[-1]), cy, t, h)
        if x1 <= x0 or y1 <= y0:
            return None
        return (y0, y1, x0, x1,
                _shaft_step(flat, w, h, xx[y0:y1, x0:x1], yy[y0:y1, x0:x1],
                            cx, cy, t))

    try:
        for cx, cy, strength in centres:
            if strength <= 0.0:
                continue
            acc = np.zeros_like(bright)
            weight = 0.0
            amp = 1.0
            jobs = [((i + 1) / steps * length, cx, cy) for i in range(steps)]
            for k in range(0, steps, workers):
                batch = jobs[k:k + workers]
                got = list(pool.map(one, batch)) if pool is not None \
                    else [one(j) for j in batch]
                for res in got:
                    if res is not None:
                        y0, y1, x0, x1, smp = res
                        acc[y0:y1, x0:x1] += smp * amp
                    weight += amp
                    amp *= decay
            total += acc / max(weight, 1e-6) * strength
    finally:
        if pool is not None:
            pool.shutdown()
    return total


def light_shafts(rgb, st, sources, proxy_pixels=0):
    """Radial scattering from a bright source -- the god rays of the era.

    Done exactly as it was then: take what is bright, smear it outward from the
    light's position on screen in a few halving steps, and add it back. No
    volume is integrated; the illusion is entirely in the streaks.

    R254: `proxy_pixels` above zero marches a box-averaged copy of the
    thresholded frame of at most that many pixels and adds the smear
    back upsampled -- the rendered viewport's march (a shaft is a blur
    along a line: it survives the decimation; the viewport would
    otherwise pay seconds per volumetric lamp on every refine). F12
    passes 0 and marches every pixel: bitwise the stage it always was.
    """
    if not sources:
        return rgb
    h, w = rgb.shape[:2]
    lum = M.luminance(rgb)
    bright = rgb * (lum > float(st.shaft_threshold))[:, :, None]
    if not np.any(bright):
        return rgb
    k = 1
    if proxy_pixels and proxy_pixels > 0:
        k = int(np.ceil(np.sqrt(h * w / float(proxy_pixels))))
    if k <= 1:
        centres = [((sx * 0.5 + 0.5) * (w - 1), (sy * 0.5 + 0.5) * (h - 1),
                    strength) for (sx, sy), strength in sources]
        total = _shaft_march(bright, st, centres)
        return (rgb + total).astype(np.float32)
    # the proxy: k x k box averages (the bright energy is kept, a lone
    # highlight cannot fall between the samples), pixel centres mapped
    # x_small = (x + 0.5) / k - 0.5 both ways
    hp, wp = -(-h // k), -(-w // k)
    pad = np.pad(bright, ((0, hp * k - h), (0, wp * k - w), (0, 0)),
                 mode='edge')
    small = pad.reshape(hp, k, wp, k, bright.shape[2]).mean(
        axis=(1, 3)).astype(np.float32)
    centres = [(((sx * 0.5 + 0.5) * (w - 1) + 0.5) / k - 0.5,
                ((sy * 0.5 + 0.5) * (h - 1) + 0.5) / k - 0.5, strength)
               for (sx, sy), strength in sources]
    smear = _shaft_march(small, st, centres)
    xs = (np.arange(w, dtype=np.float32) + 0.5) / k - 0.5
    ys = (np.arange(h, dtype=np.float32) + 0.5) / k - 0.5
    up = _resample(smear, np.broadcast_to(xs[None, :], (h, w)),
                   np.broadcast_to(ys[:, None], (h, w)))
    return (rgb + up).astype(np.float32)


def depth_of_field(rgb, depth, st):
    """Layered defocus: split by depth, blur each slab, composite back to front.

    Sampling a lens properly needs many rays per pixel. Splitting the frame into
    a few depth slabs and blurring each by its circle of confusion is what
    compositors of the era did, and it costs a handful of blurs instead.
    """
    if not st.dof or depth is None:
        return rgb
    finite = np.isfinite(depth)
    if not finite.any():
        return rgb
    focus = float(st.dof_focus)
    scale = float(st.dof_amount)
    layers = max(int(st.dof_layers), 2)
    d = np.where(finite, depth, focus)
    coc = np.clip(np.abs(d - focus) / max(focus, 1e-3) * scale, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, layers + 1)
    out = rgb.copy()
    for i in range(layers):
        lo, hi = edges[i], edges[i + 1]
        m = (coc >= lo) & (coc < hi if i < layers - 1 else coc <= hi)
        if not m.any():
            continue
        radius = int(round(hi * float(st.dof_max_radius)))
        if radius < 1:
            continue
        layer = rgb * m[:, :, None]
        cover = m.astype(np.float32)[:, :, None]
        bl = blur(layer, radius)
        bc = blur(cover, radius)
        a = np.clip(bc, 0.0, 1.0)
        out = out * (1.0 - a) + np.where(bc > 1e-5, bl / np.maximum(bc, 1e-5),
                                         0.0) * a
    return out.astype(np.float32)


# -------------------------------------------------------------- JPEG blocks

_Q_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99],
], np.float32)
_Q_CHROMA = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99], [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99], [47, 66, 99, 99, 99, 99, 99, 99],
] + [[99] * 8] * 4, np.float32)


def _dct_matrix(n=8):
    k = np.arange(n, dtype=np.float32)
    m = np.cos((2 * k[None, :] + 1) * k[:, None] * np.pi / (2 * n))
    m[0] *= np.sqrt(1.0 / n)
    m[1:] *= np.sqrt(2.0 / n)
    return m.astype(np.float32)


def jpeg_artifacts(rgb, st):
    """A real 8x8 DCT round-trip -- the blocking and ringing are the genuine
    article, not a blur pretending to be compression."""
    if not st.jpeg_artifacts:
        return rgb
    q = np.clip(int(st.jpeg_quality), 1, 100)
    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    ql = np.clip(np.floor((_Q_LUMA * scale + 50) / 100), 1, 255)
    qc = np.clip(np.floor((_Q_CHROMA * scale + 50) / 100), 1, 255)
    out = rgb
    bs = int(st.block_size) if st.block_size in (4, 8, 16) else 8
    D = _dct_matrix(bs)
    ql = _fit_q(ql, bs)
    qc = _fit_q(qc, bs)
    for _ in range(max(int(st.jpeg_passes), 1)):
        yiq = out @ RGB2YIQ.T
        h, w = yiq.shape[:2]
        ph = (-h) % bs
        pw = (-w) % bs
        pad = np.pad(yiq, ((0, ph), (0, pw), (0, 0)), mode='edge')
        H, W = pad.shape[:2]
        blocks = pad.reshape(H // bs, bs, W // bs, bs, 3).transpose(0, 2, 4, 1, 3)
        blocks = blocks * 255.0 - 128.0
        coef = np.einsum('ij,abcjk,lk->abcil', D, blocks, D)
        qtab = np.stack([ql, qc, qc])[None, None, :, :, :]
        coef = np.round(coef / qtab) * qtab
        rec = np.einsum('ji,abcjk,kl->abcil', D, coef, D)
        rec = (rec + 128.0) / 255.0
        pad = rec.transpose(0, 3, 1, 4, 2).reshape(H, W, 3)
        out = np.clip(pad[:h, :w] @ YIQ2RGB.T, 0.0, 1.0).astype(np.float32)
    return out


def _fit_q(q, bs):
    if bs == 8:
        return q
    idx = np.linspace(0, 7, bs).astype(np.int32)
    return q[np.ix_(idx, idx)]


# ------------------------------------------------------------ output scaling


def apply_pixel_aspect(rgb, st):
    ax, ay = float(st.pixel_aspect_x), float(st.pixel_aspect_y)
    if abs(ax - ay) < 1e-6:
        return rgb
    h, w = rgb.shape[:2]
    if ax > ay:
        nw = int(round(w * ax / ay))
        nh = h
    else:
        nw = w
        nh = int(round(h * ay / ax))
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float32)
    return _resample(rgb, xx * (w / nw), yy * (h / nh))


def upscale(rgb, st):
    # R251 post-signal: the two machine resamplers, after the final
    # readback on both roads. The 3DO lattice quantises to the frame's
    # depth, so a data pass (DEPTH, NORMAL...) takes nearest 2x instead;
    # the GBA stretch is pure indexing and runs on any pass
    if str(st.output_scale) == 'THREEDO_2X' and str(getattr(st, 'debug_pass', 'BEAUTY')) == 'BEAUTY':
        from . import signal_era as SIG
        return SIG.threedo_2x(rgb, st)
    if str(st.output_scale) == 'GBA_MODE5':
        from . import signal_era as SIG
        return SIG.gba_stretch(rgb, st)
    n = {'NONE': 1, '2X': 2, '3X': 3, '4X': 4, 'THREEDO_2X': 2}.get(str(st.output_scale), 1)   # a debug pass takes nearest 2x (review 2-2)
    if n <= 1:
        return rgb
    out = np.repeat(np.repeat(rgb, n, axis=0), n, axis=1)
    if st.pixel_grid and n >= 2:
        out[::n, :, :] *= 0.82
        out[:, ::n, :] *= 0.82
    return out


# ------------------------------------------------------------------ the chain


def _gpu_stage(name, rgb, st, **extra):
    """Ask the GPU chain for a stage. None means the CPU one runs.

    R250: `rgb` is a gpu/chain.Frame on the resident road (the picture
    on the GPU, drawn stage to stage without a readback); the chain's
    functions take either. `extra` carries the frame number and seed
    the film stages read.

    The gate is DEVICE first: the CPU/GPU switch must mean what it says.
    The original condition was `device != GPU AND not gpu_post` -- with
    gpu_post defaulting on, a CPU-device render fell through and ran its
    post on the driver whenever one was present, silently (the field's
    CPU renders carried GPU dither, up to 0.032 from the CPU chain).
    Found by the device-switch audit; now the switch gates every stage.
    """
    if str(getattr(st, 'render_device', 'CPU')).upper() != 'GPU' or \
            not getattr(st, 'gpu_post', False):
        return None
    if not getattr(st, '_frame_gpu_shaded', False):
        # the frame's shading ran on the CPU (plan refused, guard
        # re-shade, or a path that never attempted the GPU): its post
        # stays on the CPU too. A GPU post pass over a CPU-resident
        # frame is upload + readback overhead for nothing -- and in
        # five field sessions that overhead was the ONLY GPU work
        # in flight when the device was lost right after the frame
        # parked. GPU post now means: the frame is ALREADY on the GPU
        # pipeline because its shading engaged.
        return None
    try:
        from ..gpu import chain
    except Exception:                                           # noqa: BLE001
        return None
    fn = getattr(chain, name, None)
    if fn is None:
        return None
    try:
        # the GPU crossings live at the device boundary (gpu/device.py):
        # the stage's own arithmetic stays here, its driver calls cross
        # as millisecond bursts
        return fn(rgb, st, **extra)
    except Exception as exc:                                    # noqa: BLE001
        print(f'[Halcyon GPU] {name} on the CPU: {exc}')
        return None


def _gpu_road(st):
    """The post chain's device truth: the GPU device, GPU post on, and
    a frame whose shading engaged the GPU."""
    return str(getattr(st, 'render_device', 'CPU')).upper() == 'GPU' and \
        bool(getattr(st, 'gpu_post', False)) and \
        bool(getattr(st, '_frame_gpu_shaded', False))


_POST_WARNED = set()


def _post_warn(msg):
    if msg not in _POST_WARNED:
        _POST_WARNED.add(msg)
        print(f'[Halcyon GPU] {msg}')


#: R250: what the last post chain did on the GPU road, for the console
#: and the field test
LAST_CHAIN = {}


def _open_frame(st, rgb):
    """The chain's Frame on the GPU road: the render's own resident
    target when it is still up at this size (no upload), else a Frame
    that uploads once when the first GPU stage asks. None on the CPU
    road."""
    if not _gpu_road(st):
        return None
    try:
        from ..gpu import chain, frame as FR
    except Exception:                                           # noqa: BLE001
        return None
    fr = chain.Frame(rgb=rgb)
    res = FR.current(st)
    if res is not None:
        if (res.width, res.height) == (rgb.shape[1], rgb.shape[0]):
            # ownership of the target moves to the chain
            fr.target = res.target
            fr.resident = True
            res.target = None
            try:
                st._gpu_frame = None
            except Exception:                                   # noqa: BLE001
                pass
        else:
            _post_warn(f'post: the resident frame is {res.width}x'
                       f'{res.height}, the post chain runs at '
                       f'{rgb.shape[1]}x{rgb.shape[0]}; uploaded once')
            FR.release(st)
    else:
        _post_warn('post: the frame was not kept on the GPU ('
                   + (str(FR.LAST.get('left_gpu')) if FR.LAST.get('left_gpu')
                      else 'a held or stitched frame') + '); uploaded once')
    return fr


def fit_to(rgb, size):
    """Nearest-resample to exactly (w, h). Nearest keeps the pixels crisp."""
    w, h = int(size[0]), int(size[1])
    if rgb.shape[1] == w and rgb.shape[0] == h:
        return rgb
    ys = np.minimum((np.arange(h) * (rgb.shape[0] / h)).astype(np.int64),
                    rgb.shape[0] - 1)
    xs = np.minimum((np.arange(w) * (rgb.shape[1] / w)).astype(np.int64),
                    rgb.shape[1] - 1)
    return np.ascontiguousarray(rgb[ys][:, xs])


def process(image, st, frame=0, seed=0, target_size=None, allow_resize=True,
            depth=None, shaft_sources=None, flare_sources=None,
            stamp_info=None, key_frame=None, fps=24.0,
            cvg=None, coverage=None, gel=None, shaft_proxy=0):
    """Linear RGBA framebuffer -> final display-referred RGBA.

    Row order is preserved; row 0 stays the bottom of the picture.

    `target_size` is a hard guarantee on the returned dimensions. The chain can
    legitimately change the image size -- pixel aspect stretches it, Pixel Scale
    multiplies it -- and a caller writing into a fixed-size buffer must not be
    handed something bigger. Blender's render result is exactly such a buffer,
    and overrunning it corrupts the heap rather than raising.

    R253 -- the render region contract: under Blender's render border the
    input is the FULL frame with RGBA zeros outside the rect (core/render
    `_apply_region`), never a cropped array. The chain runs over that
    canvas unchanged, so every stage that addresses the pixel grid from
    the origin (the dither tiles, the CRT mask and scanlines, interlace
    rows, the N64 / noise hash maps, film halftone lattices, codec
    blocks, every GPU twin's `resolution` uniform) keeps the whole
    frame's anchoring by construction and the rect's pixels equal the
    full render's bitwise; the non-local stages (glow, star, flares,
    DOF, shafts, the NTSC / tape filters, the codec blocks) read those
    zeros past the rect edge and are therefore region-local within their
    own kernel radius of the edge -- the documented tolerance. The crop
    happens AFTER this chain (engine.py for F12, preview.py for the
    viewport's camera-frame mode crops before it, on purpose: the frame's
    own corner is the pattern origin there, as it is for an F12 of the
    camera frame).
    """
    rgb = np.asarray(image, np.float32)
    alpha = rgb[:, :, 3:4].copy() if rgb.shape[2] == 4 else None
    rgb = rgb[:, :, :3]

    # A render pass other than Beauty is *data*, not a picture. Palettes,
    # dither, CRT masks and JPEG blocks destroy it -- a depth ramp quantised to
    # 16 colours reads as black, and an overdraw heat map snaps to one blue.
    if str(getattr(st, 'debug_pass', 'BEAUTY')) != 'BEAUTY':
        rgb = np.clip(rgb, 0.0, 1.0)
        if abs(float(st.gamma) - 1.0) > 1e-6:
            rgb = np.power(np.maximum(rgb, 0.0), 1.0 / max(float(st.gamma), 1e-3))
        rgb = upscale(rgb, st)
        if target_size is not None:
            rgb = fit_to(rgb, target_size)
        if alpha is not None:
            if alpha.shape[:2] != rgb.shape[:2]:
                alpha = fit_to(alpha, (rgb.shape[1], rgb.shape[0]))
            return np.concatenate([rgb, np.clip(alpha, 0, 1)], 2).astype(np.float32)
        return rgb.astype(np.float32)

    _WM_TEXT = str(getattr(st, 'watermark', '') or '')
    from . import film as FILM
    from . import signal_era as SIG      # R251: the post-signal pack's stages
    from . import n64vi as N64VI         # R251 C001: the N64 VI coverage filter (raster pack)
    # R251 C001: the coverage plane the VI stage reads (a shape that is
    # not the frame's means a resize upstream: skipped by name)
    st._n64_cvg = N64VI.plane_for_frame(cvg, rgb.shape[:2], st, _post_warn)
    from . import signal_tape as SIGT    # R251 SIG-2: chroma siting, tape, cable, PAL receiver
    from . import signal_codec as SC     # R251: the codecs and the optical printer

    # R250: on the GPU road the picture rides a gpu/chain.Frame -- the
    # render's own resident target when it is still up, else one upload
    # -- and is drawn stage to stage; a CPU-only stage that is ACTIVE
    # reads it back by name (the stage runs on the array, the next GPU
    # stage uploads again), an inactive one costs nothing. One final
    # readback. The CPU road is this function exactly as it was
    fr = _open_frame(st, rgb)
    stages_gpu = []
    # R251 (C092): the coverage plane Super Black floors by -- the
    # explicit kwarg first, the render's private second (one of them
    # wins, never a blend); a plane of another size is no plane. The
    # fallbacks are named: a transparent film's alpha IS the coverage
    # law; an opaque film with no plane skips the stage, in words
    cov = None
    if bool(getattr(st, 'super_black', False)) and \
            int(getattr(st, 'super_black_threshold', 15)) > 0:
        cov = coverage if coverage is not None \
            else getattr(st, '_last_coverage', None)
        if cov is not None and tuple(np.shape(cov)) != tuple(rgb.shape[:2]):
            cov = None
        if cov is None:
            if bool(getattr(st, 'film_transparent', False)) \
                    and alpha is not None:
                cov = alpha[..., 0] > 0.0
            elif bool(getattr(st, 'use_processes', False)):
                _post_warn('super black: skipped -- the process pool '
                           'returns pixels only (no coverage plane); '
                           'render in-process or use Film Transparent')
            else:
                _post_warn('super black: skipped -- this caller passed no '
                           'coverage plane and the film is opaque')
        if fr is not None:
            fr.coverage = cov

    def _cpu(stage, active, fn, *a, **k):
        nonlocal rgb
        if not active:
            return
        if fr is not None and fr.on_gpu:
            rgb = fr.down(stage, 'runs on the CPU')
        elif fr is not None:
            # R255 (review): the picture is down already -- no readback
            # to log, and still a stage that ran on the CPU
            fr.cpu.append((str(stage), 'runs on the CPU'))
        rgb = fn(rgb, *a, **k)
        if fr is not None:
            fr.rgb = rgb

    def _gpu(name, cpu_fn, *a, **k):
        nonlocal rgb
        if fr is not None:
            got = _gpu_stage(name, fr, st, frame_no=frame, seed=seed, **k)
            if got is not None:
                stages_gpu.append(name)
                if not fr.on_gpu:
                    # R251: the stage read the frame back itself (the
                    # CRTC keeps its output for the next frame); the
                    # array the next CPU stage reads is the chain's
                    rgb = fr.rgb
                return
            if fr.on_gpu:
                rgb = fr.down(name, 'refused by name (the console says why)')
            else:
                rgb = fr.rgb   # R251: a chain function may have read the frame back for its own tables; fr.rgb is current whenever the target is None
                fr.cpu.append((str(name),
                               'refused by name (the console says why)'))
        rgb = cpu_fn(rgb, *a, **k)
        if fr is not None:
            fr.rgb = rgb

    _cpu('depth of field', bool(st.dof) and depth is not None
         and str(getattr(st, 'dof_method', 'POST')) == 'POST',
         depth_of_field, depth, st)
    # R254: `shaft_proxy` (the rendered viewport's pixel budget for the
    # march; 0 = every pixel, what F12 passes)
    _cpu('light shafts', bool(shaft_sources), light_shafts, st, shaft_sources,
         proxy_pixels=int(shaft_proxy or 0))
    _cpu('glow', bool(st.glow) and float(st.glow_intensity) > 0, glow, st)
    _cpu('star filter', bool(st.star_filter) and float(st.star_intensity) > 0,
         star_filter, st)
    _cpu('lens flare', lens_flare_on(st), lens_flare, st)
    _cpu('lamp flares', bool(flare_sources), lamp_flares, st, flare_sources)
    # R251 C134: the optical printer's backlit mattes, summed on the
    # linear negative before the film stages. `gel` rides as a KEYWORD
    # so the closure hands it to chain.matte_glow too; with no gel
    # plane the stage is a named no-op and the frame stays where it is
    if SC.matte_glow_on(st) and SC.matte_glow_ready(st, gel, rgb.shape):
        _gpu('matte_glow', SC.matte_glow, st, gel=gel)
    # R230: the cel photographed -- stock, optics, gate, dust, grain,
    # flicker -- on the linear frame, before the display encode.
    # R250: the grain and the flicker draw on the GPU when they are all
    # the CPU would run; any other film stage keeps the whole film on
    # the CPU by name
    if FILM.film_on(st):
        _film_why = None
        if fr is not None:
            from ..gpu import chain as _chain
            _film_why = _chain.film_refusal(st, rgb.shape[0])
        if fr is not None and _film_why is None:
            _gpu('film', FILM.process_linear, st, frame, seed,
                 key_frame=key_frame, fps=fps)
        else:
            _cpu('film' if _film_why is None else f'film ({_film_why})',
                 True, FILM.process_linear, st, frame, seed,
                 key_frame=key_frame, fps=fps)
    # R251 (field v4, C061 ATARI_ST / AMIGA_OCS): an error-diffusion
    # dither is SEQUENTIAL -- every pixel's quantisation error is carried
    # into the pixels after it (core/dither.py KERNELS: FLOYD, JJN,
    # STUCKI, ATKINSON, BURKES, SIERRA, SIERRA_LITE) -- and the driver's
    # DISPLAY is exact only to 1e-5 (its pow), so the last bits of the
    # gamma decided whole palette entries over 42% of a 720p frame. When
    # the colour depth stage is going to read back for such a kernel, the
    # display transform runs on the CPU BY NAME. That removes ONE source
    # and is NOT a cure: with this routing active the driver runs of
    # 2026-10-05 still measured 351,922 / 67,372 / 354,017 differing
    # pixels of 921,600 on three FLOYD presets (289,708 / 364,620 / 312,123
    # over the CPU's raster), and 0 to 5 on the same presets without the
    # dither -- the diffusion amplifies the GPU shading's and the GPU
    # rasteriser's last bits too. Whether such a frame should render on the
    # CPU by
    # name is an open decision; until then the line below says what is
    # true. The ordered kinds and NOISE quantise per pixel (no carry)
    # and keep DISPLAY on the GPU; with no dither nothing here engages
    _ed_kind = str(getattr(st, 'dither', 'NONE'))
    _ed_why = None
    if fr is not None and _ed_kind in DI.KERNELS:
        from ..gpu import chain as _chain
        if _chain.quant_refusal(st) is not None:
            _ed_why = (f'display (the {_ed_kind} error-diffusion dither '
                       "follows: the driver's gamma ulps would cascade)")
    if _ed_why is not None:
        _post_warn(f'post: {_ed_why}: the display transform runs on the '
                   'CPU. The dither pattern still differs from the CPU '
                   "device's (it amplifies the GPU shading's last-bit "
                   'differences; measured on the driver at 7 to 38 percent '
                   "of a 720p frame): render on the CPU device for the CPU's "
                   'exact pattern')
        _cpu(_ed_why, True, display_transform, st)
    else:
        _gpu('display', display_transform, st)
    # R251: the two video-out stages of the 3D Studio / Max shelf, on the
    # display-referred frame before any dot screen, dither or palette
    if str(getattr(st, 'video_color_check', 'NONE')) != 'NONE':
        _gpu('legalise', PE.video_color_check, st)
    if cov is not None:
        _gpu('superblack', PE.super_black, cov, st)
    # R230: the print's dot screen, on the display-referred frame
    _cpu('halftone', float(getattr(st, 'film_halftone', 0.0)) > 0.0,
         FILM.halftone, st)
    # R251 block A: the digital video the display showed -- its chroma
    # sampled at the format's rate and site (core/signal_tape.py)
    if SIGT.chroma_site_on(st):
        _gpu('chroma_site', SIGT.chroma_site, st)
    # R251 block A: the digital video the display showed -- a file is
    # decoded BEFORE the display quantises it (core/signal_codec.py)
    if SC.mpeg1_on(st):
        _gpu('mpeg1', SC.mpeg1_intra, st, frame)
    if SC.smacker_on(st):
        _gpu('smacker', SC.smacker, st, seed)
    # R250: the bit depth without a dither is a GPU stage (the CPU's own
    # level table); every dither and palette road reads back by name
    if fr is not None:
        from ..gpu import chain as _chain
        _q_why = _chain.quant_refusal(st)
    else:
        _q_why = None
    if fr is not None and _q_why is None:
        _gpu('quant', reduce_depth, st, seed)
    else:
        _cpu('colour depth' + (f' ({_q_why})' if _q_why else ''), True,
             reduce_depth, st, seed)
    # R251 block B: the machine's scan-out, the tape, the cable
    # (core/signal_era.py; the wave-2 lines land between these)
    # R251 C001 (raster pack): the N64 VI's coverage blend and divot on
    # the quantised framebuffer, before the VI's de-dither / gamma
    if N64VI.vi_on(st):
        _gpu('n64vi', N64VI.n64_vi, st)
    if SIG.vi_filter_on(st):
        _gpu('vi_filter', SIG.vi_filter, st, frame, seed)
    if SIG.copy_filter_on(st):
        _gpu('copy_filter', SIG.copy_filter, st)
    if SIGT.xfb_on(st):                  # the EFB-to-XFB copy: filter first, then the 4:2:2 store
        _gpu('chroma_site', SIGT.chroma_site, st)
    if SIG.crtc_blend_on(st):
        _gpu('crtc_blend', SIG.crtc_blend, st, frame)
    if SIG.video_filter_on(st):
        _gpu('video_filter', SIG.video_filter, st)
    if SIGT.tape_on(st):                 # the analogue tape, before the cable
        _gpu('tape', SIGT.tape_path, st, frame, seed)
    if SIGT.cable_chroma_on(st):         # S-Video: the chroma-only cable
        _gpu('cable_chroma', SIGT.svideo, st)
    if bool(st.composite):
        _gpu('ntsc', composite_ntsc, st, frame)
    if SIGT.pal_decode_on(st):           # the PAL receiver, after the cable
        _gpu('pal_decode', SIGT.pal_decode, st, frame)
    if SIGT.cable_rf_on(st):             # the RF modulator over the composite signal
        _gpu('cable_rf', SIGT.rf_modulate, st, frame, seed)
    _cpu('interlace', str(st.interlace) != 'NONE', interlace, st, frame)
    if bool(st.crt):
        _gpu('crt', crt, st)
    # R255 (second review): one stage, two dials, named by the one that
    # is on -- Chromatic Aberration alone was handed back by the
    # real-time road, in the panel, as 'lens distortion'
    _lens = lens_stage(st)
    _cpu(_lens or 'lens distortion', _lens is not None, lens_distortion, st)
    _cpu('jpeg', bool(st.jpeg_artifacts), jpeg_artifacts, st)
    if fr is not None:
        rgb = fr.finish()
        LAST_CHAIN.clear()
        LAST_CHAIN.update(resident=bool(fr.resident), stages=list(fr.stages),
                          readbacks=list(fr.readbacks), uploads=int(fr.uploads),
                          gpu_stages=list(stages_gpu), cpu=list(fr.cpu))
        fr.release()
        if not getattr(st, '_viewport', False):
            _rb = '; '.join(f'{s} ({w})' for s, w in fr.readbacks)
            print('[Halcyon GPU] post: '
                  + (f"resident chain {', '.join(fr.stages)}"
                     if fr.stages else 'no GPU stage engaged')
                  + (f'; frame {"inherited from the render" if fr.resident else "uploaded"}'
                     if fr.stages or fr.uploads else '')
                  + (f'; {len(fr.readbacks)} CPU readback(s): {_rb}'
                     if fr.readbacks else '')
                  + '; 1 final readback')
    if allow_resize:
        rgb = apply_pixel_aspect(rgb, st)
    rgb = upscale(rgb, st)
    if target_size is not None:
        rgb = fit_to(rgb, target_size)
    if _WM_TEXT and not getattr(st, '_viewport', False):
        rgb = stamp(rgb, _WM_TEXT, st, frame, stamp_info)

    if alpha is not None:
        if alpha.shape[:2] != rgb.shape[:2]:
            h, w = rgb.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            alpha = _resample(alpha, xx * (alpha.shape[1] / w),
                              yy * (alpha.shape[0] / h))
        return np.concatenate([rgb, np.clip(alpha, 0, 1)], axis=2).astype(np.float32)
    return rgb.astype(np.float32)


# --------------------------------------------------------------- the stamp
#
# The burn-in every VTR bay and render farm of the era put on frames: a
# line of bitmap text in the corner, white over a black drop shadow. The
# `watermark` setting shipped in the settings table long ago and was read
# by NOTHING until this stage -- the dead-control sweep found it. Drawn
# AFTER every post stage at the final size, as pure array writes: the
# same bits whatever device rendered the frame, and the viewport never
# shows it (a preview with a burn-in is noise).

#: 5x7 glyphs, rows top-down, 5-bit rows. The classic terminal font
#: shapes, defined here as data so both the renderer and the tests read
#: identical pixels.
_FONT57 = {
    '0': (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    '1': (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    '2': (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    '3': (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    '4': (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    '5': (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    '6': (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    '7': (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    '8': (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    '9': (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    'A': (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    'B': (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    'C': (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    'D': (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    'E': (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    'F': (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    'G': (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    'H': (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    'I': (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    'J': (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    'K': (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    'L': (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    'M': (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    'N': (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    'O': (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    'P': (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    'Q': (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    'R': (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    'S': (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    'T': (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    'U': (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    'V': (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    'W': (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    'X': (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    'Y': (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    'Z': (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    '.': (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    ':': (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    '-': (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    '_': (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    '/': (0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10),
    '(': (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ')': (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    '%': (0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13),
    ' ': (0, 0, 0, 0, 0, 0, 0),
}


def _stamp_seconds(seconds):
    """A render duration the 5x7 font can say: 12.4S, or 3M12S past a
    minute, or 2H05M past an hour."""
    s = max(float(seconds), 0.0)
    if s < 60.0:
        return f'{s:.1f}S'
    m, sec = divmod(int(round(s)), 60)
    if m < 60:
        return f'{m}M{sec:02d}S'
    h, m = divmod(m, 60)
    return f'{h}H{m:02d}M'


def stamp_text(text, st, frame=0, info=None):
    """Expand the burn-in tokens.

    %F frame number    %R resolution      %V engine + version
    %D date            %T time of day     %S render time so far
    %B Blender version

    `info` carries what the core cannot know by itself -- the render
    duration and the host version, filled in by the engine -- plus an
    injectable clock ('now') so the tests read fixed pixels. A token
    whose information is genuinely absent says '?', never a guess.
    """
    info = info or {}
    out = str(text)
    if '%F' in out:
        out = out.replace('%F', f'{int(frame):04d}')
    if '%R' in out:
        out = out.replace('%R', f'{int(st.resolution_x)}X'
                                f'{int(st.resolution_y)}')
    if '%V' in out:
        from ..version import version_string
        out = out.replace('%V', f'HALCYON {version_string()}')
    if '%D' in out or '%T' in out:
        now = info.get('now')
        if now is None:
            import datetime
            now = datetime.datetime.now()
        if '%D' in out:
            out = out.replace('%D', now.strftime('%Y-%m-%d'))
        if '%T' in out:
            out = out.replace('%T', now.strftime('%H:%M'))
    if '%S' in out:
        rt = info.get('render_time')
        out = out.replace('%S', _stamp_seconds(rt) if rt is not None
                          else '?')
    if '%B' in out:
        out = out.replace('%B', f"BLENDER {info.get('blender', '?')}")
    return out.upper()


#: the slate's ink pots: `&%x` in the text switches the colour of every
#: glyph after it. Lowercase in the manual, matched case-insensitively.
_STAMP_COLORS = {
    'r': (1.0, 0.0, 0.0), 'g': (0.0, 1.0, 0.0), 'b': (0.0, 0.0, 1.0),
    'y': (1.0, 1.0, 0.0), 'c': (0.0, 1.0, 1.0), 'm': (1.0, 0.0, 1.0),
    'w': (1.0, 1.0, 1.0),
}

#: the secret one. Glyphs after it wear a rainbow that scrolls one
#: character to the side on every step of the slate's clock -- the
#: timeline frame PLUS the engine's render serial, so an animation
#: walks it and a re-rendered still walks it too. And it can never
#: resolve to nothing: an egg left with no visible glyph of its own
#: (the field wrote 'SHOT 4 %F &%c%D %T &%2204355' -- trailing, so it
#: coloured zero characters and the slate stayed cyan) takes the
#: WHOLE line instead.
_STAMP_RAINBOW = '2204355'


def _hue_rgb(h):
    """A pure-arithmetic HSV(h,1,1) -> RGB, deterministic on any device."""
    h = float(h) % 1.0
    x = h * 6.0
    r = min(max(abs(x - 3.0) - 1.0, 0.0), 1.0)
    g = min(max(2.0 - abs(x - 2.0), 0.0), 1.0)
    b = min(max(2.0 - abs(x - 4.0), 0.0), 1.0)
    return (r, g, b)


def _stamp_runs(text, frame=0):
    """Split expanded text into (char, colour) pairs, eating the escapes.

    `&%r` and friends switch the ink; `&%2204355` marks everything after
    it RAINBOW -- the ink is resolved per drawn COLUMN in stamp(), a
    smooth gradient across twelve character widths that slides one
    character per step of the slate's clock. That clock is the timeline
    frame plus the render serial the engine passes in stamp_info: keyed
    to the timeline ALONE it stood perfectly still on the field's
    re-rendered stills, twice reported. The escapes are consumed, never
    drawn. Callers that pass no serial (the tests, the device-parity
    provers) keep the pure-frame clock and its bit-exact pixels.

    THE EGG NEVER RESOLVES TO NOTHING: prefix semantics mean a trailing
    `&%2204355` colours zero characters -- the field wrote exactly that
    ('SHOT 4 %F &%c%D %T &%2204355') and got an all-cyan slate with no
    rainbow anywhere. If the egg is left with no visible glyph, the
    whole line wears the rainbow instead (explicit inks yield -- the
    user typed the egg wanting a rainbow SOMEWHERE). Give it its own
    glyphs ('&%2204355WORDS') and it colours only those, and every
    other ink keeps its section.
    """
    runs = []
    color = _STAMP_COLORS['w']
    rainbow = False
    saw_egg = False
    i = 0
    up = text
    while i < len(up):
        if up[i:i + 2] == '&%':
            rest = up[i + 2:]
            if rest[:len(_STAMP_RAINBOW)] == _STAMP_RAINBOW:
                rainbow = True
                saw_egg = True
                i += 2 + len(_STAMP_RAINBOW)
                continue
            key = rest[:1].lower()
            if key in _STAMP_COLORS:
                color = _STAMP_COLORS[key]
                rainbow = False
                i += 3
                continue
        runs.append((up[i], 'RAINBOW' if rainbow else color))
        i += 1
    if saw_egg and not any(col == 'RAINBOW' and ch != ' '
                           for ch, col in runs):
        # the egg claimed nothing visible: promote it to the whole
        # line rather than vanish (see the docstring's field story)
        runs = [(ch, 'RAINBOW') for ch, _col in runs]
    return runs


def stamp(rgb, text, st, frame=0, info=None):
    """Burn `text` into the bottom-left corner, inked over a shadow."""
    text = stamp_text(text, st, frame, info)
    runs = _stamp_runs(text, frame)[:64]
    # the rainbow's clock: timeline frame + render serial. The slate is
    # the render's logbook, never part of the picture's determinism
    # contract -- %T and %S already print wall-clock truths into it --
    # so the rainbow advances on every render EVENT. An animation walks
    # it a frame at a time; a still re-rendered on one timeline frame
    # walks it too, which is exactly where the field watched it stand
    # still. No serial in `info` means the pure-frame clock: the tests
    # and both parity provers keep their bit-exact expectations.
    ph = float(frame) + float((info or {}).get('scroll', 0) or 0)
    h, w = rgb.shape[:2]
    scale = 2 if min(w, h) >= 480 else 1
    gw, gh, adv = 5 * scale, 7 * scale, 6 * scale
    margin = 4 * scale
    out = rgb.copy()

    def draw(ox, oy, ink):
        x = margin + ox
        for ch, col in runs:
            rows = _FONT57.get(ch, _FONT57[' '])
            value = None
            if ink is not None:
                value = np.asarray((ink, ink, ink), np.float32)
            elif col != 'RAINBOW':
                value = np.asarray(col, np.float32)
            for gy, bits in enumerate(rows):
                if not bits:
                    continue
                # row 0 of the IMAGE is the bottom; glyph row 0 is the top
                y = margin + oy + (gh - scale) - gy * scale
                if y < 0 or y + scale > h:
                    continue
                for gx in range(5):
                    if not (bits >> (4 - gx)) & 1:
                        continue
                    px = x + gx * scale
                    if px < 0 or px + scale > w:
                        continue
                    if value is None:
                        # the rainbow: a smooth gradient by COLUMN, one
                        # full wheel across twelve character widths,
                        # sliding one character per clock step --
                        # visible as a rainbow on a single still, and
                        # walking sideways on every frame AND render.
                        # The phase joins the COLUMN LATTICE inside the
                        # numerator (ph steps of adv px), so one clock
                        # step IS one character advance in exact integer
                        # arithmetic -- the scroll law holds bit-for-bit
                        # at every phase, not just at phases where
                        # `a/72 + b/12` happens to round kindly (phase
                        # 13 vs 14 missed by one ulp under that form)
                        v = _hue_rgb((px - margin + ph * adv)
                                     / float(adv * 12))
                        out[y:y + scale, px:px + scale, :3] = \
                            np.asarray(v, np.float32)
                    else:
                        out[y:y + scale, px:px + scale, :3] = value
            x += adv
            if x >= w:
                break

    draw(scale, -min(scale, margin), 0.0)          # the drop shadow
    draw(0, 0, None)                               # each glyph its ink
    return out
