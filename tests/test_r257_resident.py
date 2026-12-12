"""R257: the frame left on the GPU at render()'s exit is the CPU's frame.

The R255 law (gpu/frame.py): a target installed as the resident frame
holds exactly the CPU array `img` the renderer carries, and a CPU stage
that changes `img` releases it by name (gpu/frame.edited). A caller that
keeps the frame for its post chain (F12, the rendered viewport) hands the
resident to post.process, which draws from it -- so a stale resident is a
picture the CPU device never draws. The round's review traced every door
and the exit of core/render.render() over the feature matrix's rows --
as they ship, with the outline, with a render region, with both -- on the
fake device, and found two holes: the ground plane over sunk geometry
(test_r257_framebuffer C5) and this one. A render region shades a
context ring around its rect, which the exit cuts on the CPU
(_apply_region); the target holding the ring was released by name, but
the GPU ink drew over the uploaded frame after that release and kept its
own output, ring and lines included, and nothing released it before the
cut. The first two tests, the fourth and the fifth fail on the tree before
this round:

    (A) the exit      a render region with the outline on: every row
                      reaches the exit with nothing resident or with a
                      resident equal to its frame, bit for bit, and the
                      region names the release
    (B) the picture   a region frame with the outline and a glow: the
                      post picture is the CPU device's, inside the rect
                      and outside it (the viewport's border mode blits
                      the colour there)
    (C) elsewhere     the same law over rows with no region, plain and
                      with the outline (it held on the tree before too;
                      kept as the law's guard)
    (D) the install   a region frame's shaded target equals the frame
                      render() carries at the moment it is installed,
                      alpha included: the alpha plane was the frame's law
                      over the whole frame, and the scissored target
                      holds zeros outside the region's box (fails on the
                      tree before: 20 of the 22 region rows, 1812 of the
                      baseline's 3072 pixels apart in alpha, every one
                      outside the box; the stipple installs nothing)
    (E) a stage that  a post stage that takes the frame's target off it
        fails         and then fails (one scratch target the driver will
                      not allocate, injected) puts it back: the CPU stage
                      that follows reads the frame the GPU stages drew,
                      and the post picture is the CPU device's as closely
                      as with no failure, and no target is left
                      allocated (fails on the tree before for the NTSC,
                      matte glow, MPEG-1, Voodoo filter and tape rows;
                      the palette cells are the control)

    python -m halcyon.tests.test_r257_resident
"""
import contextlib
import io
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import featurematrix as FM
from .scenebuild import demo_scene
from .test_render import base_settings
from ..core import post as PO
from ..core import render as R
from ..gpu import frame as FR
from ..gpu import shade as GSH

FAILS = []
#: the rows' size (the review's own)
W, H = 64, 48
#: a rect that cuts through the demo scene's objects
BORDER = dict(use_border=True, border_min_x=0.25, border_min_y=0.2,
              border_max_x=0.8, border_max_y=0.9)
#: the release's name (core/render.render, twice: after the readback and
#: before the exit's cut)
REGION = 'render region (the context ring is cut on the CPU)'
#: rows the review traced: the doors (the ink, the resolve, the pack), a
#: film with alpha, a sky model, the stipple (no GPU shading: the ink
#: uploads the frame itself), fog, a post stage
ROWS = ('baseline PHONG + map shadows', 'node Wireframe (cel ink)',
        'supersample 4x', 'transparent film', 'ground MODE7 (SNES)',
        'screen-door stipple', 'fog LINEAR', 'glow / bloom',
        'framebuffer on an opaque frame', 'edge antialias (flicker filter)',
        'render region + ink + bump')


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ helpers


def _stale(st, out):
    """How the resident left at the exit differs from the frame render()
    returned: None when nothing is resident, else (pixels apart, max)."""
    res = FR.current(st)
    if res is None:
        return None
    px = np.asarray(res.target.pixels, np.float32)
    im = np.asarray(out, np.float32)
    if im.ndim == 3 and im.shape[2] == 3:
        px = px[..., :3]
    if px.shape != im.shape:
        return (-1, float('inf'))
    a = np.ascontiguousarray(px).view(np.uint32)
    b = np.ascontiguousarray(im).view(np.uint32)
    bad = (a != b).any(axis=2)
    with np.errstate(invalid='ignore'):
        d = np.nan_to_num(np.abs(px - im), nan=0.0)
    return int(bad.sum()), float(d.max()) if d.size else 0.0


def _gpu(sc, st, post_kw=None, with_gel=False):
    """render() on the fake device with the frame kept, as F12 and the
    viewport run it: (frame, post picture or None, gpu/frame.LAST,
    the resident's difference at the exit, targets left live).
    `with_gel` hands the post chain the scene's gel plane, as the engine
    does (`gel=scene.last_gel`)."""
    st.render_device = 'GPU'
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    post_out = None
    with contextlib.redirect_stdout(io.StringIO()):
        with fakedevice.installed() as dev:
            st._keep_gpu_frame = True
            try:
                out = np.asarray(R.render(sc, st), np.float32)
                last = dict(FR.LAST)
                stale = _stale(st, out)
                if post_kw is not None:
                    kw = dict(post_kw)
                    if with_gel:
                        kw['gel'] = getattr(sc, 'last_gel', None)
                    post_out = np.asarray(
                        PO.process(out.copy(), st, **kw), np.float32)
            finally:
                FR.release(st)
                st._keep_gpu_frame = False
            live = [t for t in dev.targets if not t.freed]
    return out, post_out, last, stale, live


def _cpu(sc, st, post_kw, with_gel=False):
    st.render_device = 'CPU'
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        out = np.asarray(R.render(sc, st), np.float32)
        kw = dict(post_kw)
        if with_gel:
            kw['gel'] = getattr(sc, 'last_gel', None)
        return out, np.asarray(PO.process(out.copy(), st, **kw),
                               np.float32)


def _row(key, region, outline):
    sc, st = FM.build(key, W, H)
    if region and not getattr(st, 'use_border', False):
        for k, v in BORDER.items():
            setattr(st, k, v)
    if outline:
        st.outline = True
    return sc, st


# ------------------------------------------------------------- (A) the exit


def test_a1_a_region_with_the_outline_leaves_nothing_stale():
    """The GPU ink drew over the region frame after the region released
    it, and kept its output -- the context ring the exit zeroes, lines
    and all -- as the frame the post chain inherits: 1812 pixels apart at
    64 x 48 on the tree before, 950 with the stipple, 1089 with a
    transparent film. The region releases again before its cut."""
    for key in ROWS:
        sc, st = _row(key, region=True, outline=True)
        _out, _p, last, stale, live = _gpu(sc, st)
        left = str(last.get('left_gpu') or '')
        check(f'{key}, a region and the outline: nothing resident at the '
              'exit, or a resident equal to the frame bit for bit; nothing '
              'left live',
              (stale is None or stale[0] == 0) and live == [],
              f'{stale}, kept {last.get("kept")}, {len(live)} live')
        check(f'{key}: the region names the release',
              left == REGION, repr(left))


# ---------------------------------------------------------- (B) the picture


def test_b1_a_region_frames_post_picture_is_the_cpu_devices():
    """The post chain drew from the stale resident: a glow over the
    context ring the CPU device has already cut moved 1259 of the rect's
    1260 pixels, up to 0.2, on the tree before; and outside the rect --
    where the viewport's border mode blits the colour under a zero alpha
    -- the ring and its lines came back, up to 0.92 with the glow and
    1.0 with no post stage at all. Both are the CPU device's now."""
    for label, kw in (('a glow', dict(glow=True, glow_threshold=0.0,
                                      glow_intensity=2.0)),
                      ('no post stage', {})):
        def scene():
            st = base_settings(W, H, shadows=False, outline=True,
                               outline_width=3)
            for k, v in BORDER.items():
                setattr(st, k, v)
            for k, v in kw.items():
                setattr(st, k, v)
            return demo_scene(st, with_texture=False), st
        post_kw = dict(frame=0, seed=0, target_size=(W, H),
                       allow_resize=False)
        sc, st = scene()
        x0, y0, x1, y1 = R.region_pixels(st, W, H)
        inside = np.zeros((H, W), bool)
        inside[y0:y1, x0:x1] = True
        _g, gpost, last, stale, live = _gpu(sc, st, post_kw)
        sc, st = scene()
        _c, cpost = _cpu(sc, st, post_kw)
        d = np.abs(gpost - cpost).max(axis=2)
        din, dout = d[inside], d[~inside]
        check(f'{label}: the post picture inside the rect is the CPU '
              "device's to one 8-bit step",
              float(din.max()) <= 1.0 / 255.0 + 1e-6,
              f'max {float(din.max()):.4g}, '
              f'{int((din > 1e-2).sum())} of {din.size} px > 0.01, '
              f'stale {stale}')
        check(f'{label}: outside the rect the colour and alpha are the CPU '
              "device's; nothing left live",
              float(dout.max()) <= 1.0 / 255.0 + 1e-6 and live == [],
              f'max {float(dout.max()):.4g}, {len(live)} live')


# ------------------------------------------------------------ (C) elsewhere


def test_c1_the_law_holds_at_the_exit_without_a_region():
    for outline in (False, True):
        for key in ROWS[:-1]:
            sc, st = _row(key, region=False, outline=outline)
            _out, _p, last, stale, live = _gpu(sc, st)
            check(f'{key}{", the outline" if outline else ""}: nothing '
                  'resident at the exit, or a resident equal to the frame '
                  'bit for bit',
                  (stale is None or stale[0] == 0) and live == [],
                  f'{stale}, kept {last.get("kept")}, '
                  f'left {last.get("left_gpu")!r}')


# ------------------------------------------------------------ (D) the install


def _installs(sc, st):
    """render() on the fake device, every 'shade' install compared with
    the frame render() carries at that moment: [(pixels apart in rgb,
    pixels apart in alpha)] (bitwise)."""
    seen = []
    real = FR.install

    def spy(st_, res, stage):
        img = sys._getframe(1).f_locals.get('img')
        if stage == 'shade' and img is not None and \
                getattr(res, 'live', False):
            px = np.ascontiguousarray(res.target.pixels, np.float32)
            im = np.ascontiguousarray(img, np.float32)
            if px.shape != im.shape:
                seen.append((-1, -1))
            else:
                bad = px.view(np.uint32) != im.view(np.uint32)
                seen.append((int(bad[..., :3].any(axis=2).sum()),
                             int(bad[..., 3].sum())))
        return real(st_, res, stage)

    FR.install = spy
    try:
        _gpu(sc, st)
    finally:
        FR.install = real
    return seen


def test_d1_a_region_frames_target_equals_its_frame_at_the_install():
    """The GPU road wrote the alpha plane over the whole frame -- covered
    1, uncovered the film's -- while a region frame's passes are scissored
    to its box and its target is cleared to zeros: the target and img were
    apart in alpha everywhere outside the box from the install until the
    region released the target (no door read it in between), and the GPU
    road's img apart from the CPU road's, which writes nothing there, until
    the exit's cut: 1812 of the baseline row's 3072 pixels, 7248 of 12288
    at Supersample 4. Zero outside the box now, as both hold it."""
    n = 0
    for region in (True, False):
        for outline in (False, True):
            for key in ROWS:
                if not region and key == ROWS[-1]:
                    continue
                sc, st = _row(key, region=region, outline=outline)
                seen = _installs(sc, st)
                n += len(seen)
                check(f'{key}{", a region" if region else ""}'
                      f'{", the outline" if outline else ""}: the shaded '
                      'target is the frame at its install, bit for bit, '
                      'alpha included',
                      all(s == (0, 0) for s in seen),
                      f'{seen} (rgb px, alpha px)')
    check('...and the installs were seen (a region frame and a whole one '
          'both install the shaded target)', n > 0, f'{n} installs')


# ---------------------------------------------------- (E) a stage that fails

#: the post stages that take the frame's target off it before they make
#: their scratch targets, each with a feature-matrix row that draws it on
#: the GPU; CELLS is the control (it always put the target back)
FAILING = (('ntsc', 'NTSC composite'),
           ('ntsc', 'RF modulator over composite'),
           ('matte_glow', 'Tron matte glow (gel on the ball)'),
           ('mpeg1', 'MPEG-1 intra blocks, Video CD'),
           ('video_filter', '3dfx 22-bit scan-out filter'),
           ('tape', 'VHS tape, third generation'),
           ('cells', 'attribute cells ZX Spectrum'))


def test_e1_a_post_stage_that_fails_puts_the_frame_back():
    """Five GPU post stages took the frame's target off it before making
    their scratch targets and returned None when one failed, leaving the
    frame with no target: core/post._gpu then ran the CPU stage on the
    array `frame.rgb`, the picture as it was before every GPU stage that
    had drawn since. One allocation refused inside the stage (injected
    into the fake device) put the NTSC row 1,073 pixels from the CPU
    device's picture, up to 0.47, the RF modulator's 825, up to 0.29, and
    the Voodoo filter's 4,350, up to 0.035, on the tree before; and every
    one of the five left the frame's target allocated with nothing
    holding it (the matte glow's, MPEG-1's and the tape's rows lost no
    pixel: only DISPLAY had drawn before them there). The stage puts the
    target back now (gpu/chain.put_back), and frees the scratch targets
    it made."""
    real = fakedevice.Device.Target
    inj = {'fn': None, 'fired': 0}

    def target(self, *a, **k):
        if inj['fn'] is not None and inj['fired'] == 0 and \
                sys._getframe(1).f_code.co_name == inj['fn']:
            inj['fired'] += 1
            raise RuntimeError('injected: the driver refused a target')
        return real(self, *a, **k)

    fakedevice.Device.Target = target
    try:
        for fn, key in FAILING:
            sc, st = FM.build(key)
            post_kw = dict(frame=0, seed=int(getattr(st, 'seed', 0) or 0),
                           target_size=(int(st.resolution_x),
                                        int(st.resolution_y)),
                           allow_resize=False)
            _c, cpost = _cpu(sc, st, post_kw, with_gel=True)
            inj['fn'] = None
            sc, st = FM.build(key)
            _g, base, _l, _s, _live = _gpu(sc, st, post_kw, with_gel=True)
            inj['fn'], inj['fired'] = fn, 0
            sc, st = FM.build(key)
            try:
                _g, got, _l, _s, live = _gpu(sc, st, post_kw, with_gel=True)
            finally:
                fired = inj['fired']
                inj['fn'] = None
            d_base = float(np.abs(base - cpost).max())
            d = np.abs(got - cpost).max(axis=2)
            check(f'{key}: an allocation refused inside {fn} -- the post '
                  "picture is the CPU device's as closely as with no "
                  'failure; nothing left live',
                  fired == 1 and float(d.max()) <= max(d_base, 1.0 / 255.0)
                  + 1e-6 and live == [],
                  f'fired {fired}, max {float(d.max()):.4g} '
                  f'({int((d > 1e-2).sum())} px > 0.01; with no failure '
                  f'{d_base:.4g}), {len(live)} live')
    finally:
        fakedevice.Device.Target = real


def main():
    utf8_console()
    fakebpy.install()
    print("R257: the frame left on the GPU at render()'s exit is the CPU's")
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
    print(f'all {len(tests)} R257 resident-frame tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
