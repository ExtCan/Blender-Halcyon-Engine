"""R257: the framebuffer format's pack of an opaque frame, on the GPU.

A frame written into a framebuffer format (PS2_CT16, GC_RGBA6,
VOODOO_565_4X4, VOODOO_565_2X2) with nothing see-through in it is packed
once, over the whole frame, after the shading and the ink
(core/render.framebuffer_pack_frame). Until this round that pack ran on
the CPU on both devices: on the GPU device it released the resident
frame (gpu/frame.edited, 'framebuffer format'), the resolve and the post
chain uploaded the frame again, and the real-time viewport refused every
such frame ("framebuffer format runs on the CPU") -- the GAMECUBE, WII,
VOODOO, VOODOO2, PS2, GTA_PS2 and RENDERWARE_PS2 looks among them. The
pack is the FB_PACK stage now (gpu/stages_fb.py), drawn over the
resident frame by gpu/frame.framebuffer_pack. Each test below fails on
the tree before this round:

    (A) the stage       FB_PACK through the simulator is the CPU's pack
                        bit for bit: every format, dither on and off, on
                        frames holding 0, 1, values past both ends, every
                        8-bit code, every half-step between two codes and
                        the float32 either side of it (a format's own
                        step edges sit on those half-steps, wherever its
                        dither moves them), at odd sizes, the right way up
    (B) the door        the pack over a resident frame is the CPU's pack,
                        its table comes from the cache, its target is the
                        new resident; every refusal names itself and
                        leaves the resident as it was, a frame holding a
                        NaN among them
    (C) the frame       a GPU-device render keeps its frame resident
                        through the pack -- after the ink, before the
                        resolve -- and its picture is the CPU device's;
                        the CPU device never reaches the door; a CPU edit
                        before the pack (the ground plane over geometry
                        sunk below a Mode 7 floor) releases the frame
    (D) a refusal       a stage not enabled, a driver that will not
                        compile it, a draw that fails, a NaN in the frame:
                        the CPU packs, the frame leaves the GPU with the
                        reason named, the picture is the same
    (E) the viewport    the real-time road arms over the pack, and its
                        moving frame is the frame at rest there
    (F) the registry    STAGES / INTERFACE / VALIDATION / ENABLED, the
                        self test's row and the capability table

    python -m halcyon.tests.test_r257_framebuffer
"""
import contextlib
import importlib
import io
import re
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from .scenebuild import demo_scene
from .test_r251_raster import _run_stage
from .test_render import base_settings
from ..core import dither as DI
from ..core import post as PO
from ..core import render as R
from ..core.settings import RenderSettings
from ..gpu import chain
from ..gpu import device
from ..gpu import frame as FR
from ..gpu import shade as GSH
from ..gpu import stages as STG
from ..gpu import stages_fb as SFB
from ..presets.library import apply_preset
from ..shaders.compiler import try_compile

FAILS = []
#: the formats the stage packs (DI.FB_FORMATS[0] is NONE, the identity)
FORMATS = DI.FB_FORMATS[1:]
#: the device renders' size (the transparency pack's own)
W, H = 96, 72
#: the looks that ship a framebuffer format
PRESET_KEYS = ('GAMECUBE', 'WII', 'VOODOO', 'VOODOO2', 'PS2', 'GTA_PS2',
               'RENDERWARE_PS2')


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ helpers


def _bits(a):
    """A float32 array's bit patterns (-0.0 is not 0.0 here)."""
    return np.ascontiguousarray(np.asarray(a, np.float32)).view(np.uint32)


def _same(a, b):
    """Bit for bit, alpha included."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    return a.shape == b.shape and bool(np.array_equal(_bits(a), _bits(b)))


def _edge_values():
    """Every value the pack's round and its steps turn on: 0 (both
    signs), 1, values past both ends out to the infinities and the
    largest finite float32 magnitudes (only the clamp before the round
    keeps those off the integer conversion), every 8-bit code k / 255, every
    half-step (k + 0.5) / 255 between two codes and the float32 either
    side of it. A format's step edges are where c8 + d crosses one of its
    steps, and c8 itself changes only at a half-step, so the half-steps
    are every format's edges under every dither value."""
    k = np.arange(256, dtype=np.float32)
    codes = k / np.float32(255)
    half = (k[:255] + np.float32(0.5)) / np.float32(255)
    one_up = np.nextafter(np.float32(1.0), np.float32(2.0))
    ends = np.array([0.0, -0.0, 1.0, one_up, -1e-7, -0.25, -3.0, 1.25, 7.5,
                     np.inf, -np.inf, 3.4e38, -3.4e38], np.float32)
    return np.concatenate([ends, codes, half,
                           np.nextafter(half, np.float32(-1.0)),
                           np.nextafter(half, np.float32(2.0))]
                          ).astype(np.float32)


def _test_frame(h, w, seed):
    """An (h, w, 4) float32 frame: the edge values in every colour
    channel, each channel shuffled its own way (no two channels and no
    mirror image agree), the rest random over [-0.1, 1.1]; alpha random
    over [-0.5, 1.5] -- the pack must leave it alone."""
    rng = np.random.default_rng(seed)
    img = rng.uniform(-0.1, 1.1, (h, w, 4)).astype(np.float32)
    ev = _edge_values()
    n = min(ev.size, h * w)
    for c in range(3):
        plane = img[:, :, c].copy().reshape(-1)
        plane[rng.permutation(h * w)[:n]] = rng.permutation(ev)[:n]
        img[:, :, c] = plane.reshape(h, w)
    img[:, :, 3] = rng.uniform(-0.5, 1.5, (h, w)).astype(np.float32)
    return img


def _fb_settings(fmt, dither=True):
    st = RenderSettings()
    st.framebuffer = fmt
    st.fb_dither = bool(dither)
    return st


def _sim(img, fmt, dither):
    """FB_PACK over `img` in the simulator, with the door's uniforms."""
    h, w = img.shape[:2]
    return _run_stage('FB_PACK', h, w,
                      {'resolution': (float(w), float(h)),
                       'fmt': DI.FB_FORMATS.index(fmt),
                       'dither_on': int(bool(dither))},
                      {'source': img, 'lut255': chain.quant_lut((8, 8, 8))})


def _resident(st, frame, stage='shade'):
    """`frame` as the resident frame of `st` on the installed fake."""
    h, w = frame.shape[:2]
    t = device.Target(w, h)
    t.pixels = np.array(frame, np.float32)
    return FR.install(st, FR.Resident(t, w, h, stage), stage)


@contextlib.contextmanager
def _refusing(kind):
    """The door refused one way, inside fakedevice.installed(): 'enabled'
    takes FB_PACK out of ENABLED, 'compile' has the driver reject it,
    'draw' has its draw raise."""
    saved = STG.ENABLED
    real_compile = device.compile_stage
    real_draw = device.draw_many
    if kind == 'enabled':
        STG.ENABLED = tuple(k for k in saved if k != 'FB_PACK')
    elif kind == 'compile':
        def compile_stage(name, fragment, vertex=None):
            if name == 'FB_PACK':
                return None, 'FB_PACK: simulated driver refusal'
            return real_compile(name, fragment, vertex)
        device.compile_stage = compile_stage
    elif kind == 'draw':
        def draw_many(draws, read=None, read_region=None):
            if any(getattr(d[0], 'name', '') == 'FB_PACK' for d in draws):
                raise RuntimeError('simulated draw failure')
            return real_draw(draws, read=read, read_region=read_region)
        device.draw_many = draw_many
    try:
        yield
    finally:
        STG.ENABLED = saved
        device.compile_stage = real_compile
        device.draw_many = real_draw


def _road(device_name, refuse=None, preset=None, post=True, **kw):
    """The demo scene (nothing see-through) rendered on one device, the
    way the engine runs it: (render()'s frame, post.process's picture or
    None, gpu/frame.LAST, post.LAST_CHAIN, the targets left live)."""
    st = base_settings(W, H)
    if preset is not None:
        apply_preset(st, preset)
        st.resolution_x, st.resolution_y = W, H
    for k, v in kw.items():
        setattr(st, k, v)
    st.render_device = device_name
    sc = demo_scene(st, with_texture=False)
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    post_kw = dict(frame=0, seed=st.seed, target_size=(W, H),
                   allow_resize=False)
    out, chain_rec, live = None, {}, []
    with contextlib.redirect_stdout(io.StringIO()):
        if device_name == 'CPU':
            img = np.asarray(R.render(sc, st), np.float32)
            lf = dict(FR.LAST)
            if post:
                out = PO.process(img, st, **post_kw)
            return img, out, lf, chain_rec, live
        with fakedevice.installed() as dev:
            with _refusing(refuse):
                st._keep_gpu_frame = True
                try:
                    img = np.asarray(R.render(sc, st), np.float32)
                    lf = dict(FR.LAST)
                    if post:
                        out = PO.process(img, st, **post_kw)
                        chain_rec = dict(PO.LAST_CHAIN)
                finally:
                    FR.release(st)
            live = [t for t in dev.targets if not t.freed]
    return img, out, lf, chain_rec, live


# --------------------------------------------------------- (A) the stage


def test_a1_the_stage_is_the_cpu_pack_bit_for_bit():
    ev = _edge_values()
    for (h, w), seed in (((29, 37), 1), ((35, 33), 2), ((3, 5), 3)):
        img = _test_frame(h, w, seed)
        if h * w >= ev.size:
            held = all(set(_bits(ev).tolist())
                       <= set(_bits(img[:, :, c]).ravel().tolist())
                       for c in range(3))
            check(f'{w} x {h}: the frame holds every edge value in each '
                  'colour channel', held)
        bad = []
        for fmt in DI.FB_FORMATS:
            for dither in (True, False):
                want = R.framebuffer_pack_frame(img.copy(),
                                                _fb_settings(fmt, dither))
                got, err = _sim(img, fmt, dither)
                if got is None:
                    bad.append(f'{fmt}/{dither}: {err}')
                elif not _same(got, want):
                    n = int((_bits(got) != _bits(want)).any(axis=2).sum())
                    bad.append(f'{fmt}/{dither}: {n} px')
        check(f'{w} x {h}: FB_PACK in the simulator is framebuffer_pack_frame '
              'bit for bit -- every format (NONE the identity), dither on '
              'and off, alpha untouched', not bad, '; '.join(bad))


def test_a2_the_stage_is_the_right_way_up():
    """Rows and columns: an even-sized frame, so a mirror moves every 2x2
    and every 4x4 dither cell. A road that read the frame with its rows
    (or its columns) reversed -- an upload the other way up -- packs the
    mirror and mirrors it back; on this frame that is another picture,
    and the stage draws the CPU's."""
    img = _test_frame(30, 38, 4)
    for fmt in FORMATS:
        st = _fb_settings(fmt, True)
        want = R.framebuffer_pack_frame(img.copy(), st)
        rows = R.framebuffer_pack_frame(img[::-1].copy(), st)[::-1]
        cols = R.framebuffer_pack_frame(img[:, ::-1].copy(), st)[:, ::-1]
        got, err = _sim(img, fmt, True)
        check(f'{fmt}: the dither is indexed by the frame row and column '
              'the CPU indexes it by (a mirrored road would draw another '
              'picture here; the stage draws the CPU\'s)',
              got is not None and _same(got, want)
              and not _same(rows, want) and not _same(cols, want),
              str(err or ''))


def test_a3_the_tables_are_the_cpus():
    src = STG.STAGES['FB_PACK']
    consts = {m.group(1): [int(v) for v in m.group(2).split(',')]
              for m in re.finditer(r'const int (FB_\w+)\[\d+\] = '
                                   r'int\[\d+\]\(([^)]*)\);', src)}
    want = {n: getattr(DI, n).ravel().tolist()
            for n in ('FB_DIMX', 'FB_M4', 'FB_D2GC', 'FB_M2')}
    check("the stage's four matrices are core/dither's, row by row",
          consts == want, str(consts))
    lut = chain.quant_lut((8, 8, 8))
    k8 = R._from8(np.arange(256, dtype=np.int32))
    check("the lut255 table's r, g and b are render._from8 of 0..255, bit "
          'for bit (the stage fetches the quotient, never divides)',
          lut.shape == (1, 256, 4)
          and all(_same(lut[0, :, c], k8) for c in range(3)))
    check('the format index is DI.FB_FORMATS order (the stage reads 1..4 '
          'as these four)', DI.FB_FORMATS == (
              'NONE', 'PS2_CT16', 'GC_RGBA6', 'VOODOO_565_4X4',
              'VOODOO_565_2X2'), str(DI.FB_FORMATS))


# ----------------------------------------------------------- (B) the door


def test_b1_the_door_packs_the_resident_frame():
    img = _test_frame(29, 37, 5)
    h, w = img.shape[:2]
    for fmt in FORMATS:
        for dither in (True, False):
            st = _fb_settings(fmt, dither)
            want = R.framebuffer_pack_frame(img.copy(), st)
            label = f'{fmt}, dither {"on" if dither else "off"}'
            FR.release(st)
            FR.LAST.clear()
            with fakedevice.installed() as dev:
                r0 = _resident(st, img)
                t0 = r0.target
                rec = device.record_begin()
                try:
                    got, why = FR.framebuffer_pack(st, w, h)
                finally:
                    device.record_end()
                cur = FR.current(st)
                law = cur is not None and _same(cur.target.pixels, got)
                FR.release(st)
                live = [t for t in dev.targets if not t.freed]
            draws = [e for e in rec.events if e[0] == 'draw']
            reads = [e for e in rec.events if e[0] == 'read']
            binds = draws[0][3] if len(draws) == 1 else {}
            uni = draws[0][2] if len(draws) == 1 else {}
            check(f'{label}: the door returns the CPU\'s pack bit for bit, '
                  'alpha included', why is None and got is not None
                  and _same(got, want), str(why))
            check(f'{label}: its target is the new resident ("framebuffer", '
                  f'{w} x {h}), equal to the frame it returned; the unpacked '
                  'one went back to the pool; nothing live after the release',
                  cur is not None and cur is not r0 and cur.stage == 'framebuffer'
                  and (cur.width, cur.height) == (w, h) and law and t0.freed
                  and live == [], f'{cur and cur.stage}, freed {t0.freed}, '
                                  f'{len(live)} live')
            check(f'{label}: gpu/frame.LAST keeps "framebuffer" after "shade" '
                  'and names the format',
                  FR.LAST.get('kept') == ['shade', 'framebuffer']
                  and (FR.LAST.get('framebuffer') or {}).get('format') == fmt,
                  str(FR.LAST))
            check(f'{label}: one FB_PACK draw and one readback; the frame '
                  'from a target, lut255 from the cache (the replay takes '
                  'both); the format and the switch as ints',
                  len(draws) == 1 and len(reads) == 1
                  and rec.name_of(draws[0][1]) == 'FB_PACK'
                  and binds.get('source', (None, ('',)))[1][0] == 'target'
                  and binds.get('lut255', (None, ('',)))[1]
                  == ('cached', ('quant_lut', 8, 8, 8))
                  and uni.get('fmt') == DI.FB_FORMATS.index(fmt)
                  and type(uni.get('fmt')) is int
                  and uni.get('dither_on') == int(dither)
                  and type(uni.get('dither_on')) is int,
                  str({k: v[1] for k, v in binds.items()}) + f' {uni}')


def test_b2_every_refusal_names_itself_and_leaves_the_resident():
    img = _test_frame(7, 5, 6)
    st = _fb_settings('GC_RGBA6')
    FR.release(st)
    FR.LAST.clear()
    with fakedevice.installed() as dev:
        got, why = FR.framebuffer_pack(st, 5, 7)
        check('nothing resident: refused by name, nothing drawn',
              got is None and why == 'no frame is resident'
              and dev.calls['draws'] == 0, str(why))
        r0 = _resident(st, img)
        t0 = r0.target
        cases = []
        got, why = FR.framebuffer_pack(st, 6, 7)
        cases.append(('a size the resident is not', got, why,
                      'the resident frame is 5x7, not the 6x7'))
        for name in ('NONE', 'PS3_CT32'):
            st.framebuffer = name
            got, why = FR.framebuffer_pack(st, 5, 7)
            cases.append((f'the format {name!r}', got, why, repr(name)))
        st.framebuffer = 'GC_RGBA6'
        # R257's verifier: the CPU pack converts a NaN to an integer the
        # platform's way, the stage's clamp makes it 0 -- the door reads
        # the caller's copy of the frame and refuses
        nan_img = img.copy()
        nan_img[3, 2, 1] = np.nan
        got, why = FR.framebuffer_pack(st, 5, 7, img=nan_img)
        cases.append(('a NaN in the frame', got, why, 'the frame holds a NaN'))
        for kind, token in (('enabled', 'the FB_PACK stage is not enabled'),
                            ('compile', 'the driver rejected the framebuffer '
                                        'pack: FB_PACK: simulated driver '
                                        'refusal'),
                            ('draw', 'the framebuffer pack failed: '
                                     'RuntimeError: simulated draw failure')):
            with _refusing(kind):
                got, why = FR.framebuffer_pack(st, 5, 7)
            cases.append((f'refused ({kind})', got, why, token))
        for label, got, why, token in cases:
            check(f'{label}: refused by name, the resident as it was',
                  got is None and token in str(why)
                  and FR.current(st) is r0 and r0.target is t0
                  and not t0.freed and _same(t0.pixels, img), str(why))
        check('no refusal recorded a stage it did not keep',
              FR.LAST.get('kept') == ['shade']
              and 'framebuffer' not in FR.LAST, str(FR.LAST))
        FR.release(st)
        live = [t for t in dev.targets if not t.freed]
        check('the failed draw\'s target went back to the pool: nothing is '
              'live after the release', live == [], f'{len(live)} live')


# ---------------------------------------------------------- (C) the frame


def test_c1_a_gpu_frame_stays_resident_through_the_pack():
    for fmt in FORMATS:
        for dither in (True, False):
            label = f'{fmt}, dither {"on" if dither else "off"}'
            kw = dict(transparency='NONE', framebuffer=fmt, fb_dither=dither)
            cpu, cpu_out, _lc, _cc, _l = _road('CPU', **kw)
            gpu, gpu_out, lf, rec, live = _road('GPU', **kw)
            left = str(lf.get('left_gpu') or '')
            check(f'{label}: the frame stays resident through the pack '
                  '(shade, framebuffer kept; nothing left the GPU)',
                  lf.get('kept') == ['shade', 'framebuffer'] and not left,
                  f"kept {lf.get('kept')}, left {left!r}")
            check(f'{label}: the GPU device\'s frame is the CPU device\'s, '
                  'bit for bit', _same(gpu, cpu),
                  f'max {float(np.abs(gpu - cpu).max()):.3g}')
            check(f'{label}: the post chain inherits the packed frame (no '
                  'upload) and its picture is the CPU device\'s, bit for bit; '
                  'nothing left live',
                  rec.get('resident') is True and rec.get('uploads') == 0
                  and _same(gpu_out, cpu_out) and live == [],
                  f"resident {rec.get('resident')}, uploads "
                  f"{rec.get('uploads')}, {len(live)} live")


def test_c2_after_the_ink_and_before_the_resolve():
    for fmt, kw, kept in (
            ('GC_RGBA6', dict(outline=True, outline_width=3),
             ['shade', 'ink', 'framebuffer']),
            ('VOODOO_565_4X4', dict(aa_samples=4),
             ['shade', 'framebuffer', 'resolve']),
            ('PS2_CT16', dict(outline=True, aa_samples=4),
             ['shade', 'ink', 'framebuffer', 'resolve'])):
        label = ', '.join([fmt] + [f'{k} {v}' for k, v in kw.items()
                                   if k in ('outline', 'aa_samples')])
        kw = dict(kw, transparency='NONE', shadows=False, framebuffer=fmt)
        cpu, _o, _lc, _cc, _l = _road('CPU', post=False, **kw)
        gpu, _o, lf, _cr, live = _road('GPU', post=False, **kw)
        check(f'{label}: kept {" -> ".join(kept)} (each stage over the '
              'resident the one before it handed over)',
              lf.get('kept') == kept and not lf.get('left_gpu'),
              f"kept {lf.get('kept')}, left {lf.get('left_gpu')!r}")
        check(f'{label}: the frame is the CPU device\'s, bit for bit; '
              'nothing left live', _same(gpu, cpu) and live == [],
              f'max {float(np.abs(gpu - cpu).max()):.3g}, {len(live)} live')


def test_c3_the_looks_that_ship_a_format():
    for key in PRESET_KEYS:
        cpu, _o, _lc, _cc, _l = _road('CPU', preset=key, post=False)
        gpu, _o, lf, _cr, live = _road('GPU', preset=key, post=False)
        left = str(lf.get('left_gpu') or '')
        check(f'{key}: the frame is packed on the GPU ("framebuffer" kept'
              + (f', then {left!r} takes it' if left else '')
              + '), and it is the CPU device\'s, bit for bit',
              'framebuffer' in (lf.get('kept') or [])
              and 'framebuffer format' not in left and _same(gpu, cpu)
              and live == [],
              f"kept {lf.get('kept')}, max {float(np.abs(gpu - cpu).max()):.3g}")


def test_c4_the_cpu_device_never_reaches_the_door():
    real = FR.framebuffer_pack
    calls = []

    def spy(*a, **k):
        calls.append(a)
        return real(*a, **k)

    FR.framebuffer_pack = spy
    try:
        for fmt in FORMATS:
            img, _o, lf, _cc, _l = _road('CPU', post=False,
                                         transparency='NONE', framebuffer=fmt)
            check(f'{fmt} on the CPU device: the door is never knocked on, '
                  'no stage is kept, nothing is said to have left',
                  not calls and not lf.get('kept') and not lf.get('left_gpu'),
                  str(lf))
    finally:
        FR.framebuffer_pack = real


def test_c5_a_cpu_edit_before_the_pack_releases_the_frame():
    """The round's verifier: the world's ground plane over geometry
    (core/render._plane_over_geometry) repaints on the CPU the pixels of
    anything sunk below a sky model's floor, and it released nothing. The
    pack then drew the frame without the plane -- 331 pixels of a Mode 7
    floor over a sunk cube, 0.88 off -- and threw the CPU's pixels away;
    with no format, the post chain inherited the same stale frame. The
    plane releases the frame by name now: with a format the frame and the
    post picture are the CPU device's bit for bit, and with none nothing
    is more than the shading twin's ulps and one 8-bit step apart."""
    from . import test_r251_sky_camera as SKC
    from .scenebuild import cube, sphere

    def road(dev_name, fmt):
        sc, st = SKC.m7_rig()
        sc.mesh = SKC._mesh_concat([
            sphere(centre=(-1.3, 0.2, 1.0), radius=1.0, mat=1, obj=1),
            cube(centre=(1.4, -0.4, 0.2), size=1.8, mat=2, obj=2)])
        smooth = np.zeros(sc.mesh.tris.shape[0], bool)
        smooth[sc.mesh.mat_index == 1] = True
        sc.mesh.smooth = smooth           # the cube sinks 0.7 below the floor
        st.framebuffer = fmt
        st.render_device = dev_name
        R._GBUF_CACHE.clear()
        GSH._PLAN_CACHE.clear()
        kw = dict(frame=0, seed=st.seed, target_size=(SKC.W, SKC.H),
                  allow_resize=False)
        with contextlib.redirect_stdout(io.StringIO()):
            if dev_name == 'CPU':
                img = np.asarray(R.render(sc, st), np.float32)
                return img, PO.process(img.copy(), st, **kw), {}, []
            with fakedevice.installed() as dev:
                st._keep_gpu_frame = True
                try:
                    img = np.asarray(R.render(sc, st), np.float32)
                    lf = dict(FR.LAST)
                    out = PO.process(img.copy(), st, **kw)
                finally:
                    FR.release(st)
                live = [t for t in dev.targets if not t.freed]
        return img, out, lf, live

    for fmt in DI.FB_FORMATS:
        cpu, cpu_out, _lf, _l = road('CPU', fmt)
        gpu, gpu_out, lf, live = road('GPU', fmt)
        left = str(lf.get('left_gpu') or '')
        d = float(np.abs(gpu - cpu).max())
        do = float(np.abs(np.asarray(gpu_out, np.float32)
                          - np.asarray(cpu_out, np.float32)).max())
        check(f'{fmt}, a cube sunk below a Mode 7 floor: the plane released '
              'the frame by name before the pack',
              left == 'ground plane over geometry'
              and lf.get('kept') == ['shade'], f"{left!r}, {lf.get('kept')}")
        if fmt == 'NONE':
            check(f'{fmt}: the frame and the post picture are the CPU '
                  "device's to the shading twin's ulps and one 8-bit step "
                  '(0.88 at 331 pixels on the tree before); nothing left live',
                  d < 1e-4 and do <= 1.0 / 255.0 + 1e-6 and live == [],
                  f'max {d:.3g}, post {do:.3g}, {len(live)} live')
        else:
            check(f"{fmt}: the frame and the post picture are the CPU "
                  "device's, bit for bit (0.88 at 331 pixels on the tree "
                  'before); nothing left live',
                  _same(gpu, cpu) and _same(gpu_out, cpu_out) and live == [],
                  f'max {d:.3g}, post {do:.3g}, {len(live)} live')


# ------------------------------------------------------- (D) a refusal


def test_d1_a_refused_pack_runs_on_the_cpu_and_says_why():
    kw = dict(transparency='NONE', framebuffer='GC_RGBA6')
    cpu, cpu_out, _lc, _cc, _l = _road('CPU', **kw)
    for kind, token in (('enabled', 'the FB_PACK stage is not enabled'),
                        ('compile', 'the driver rejected the framebuffer '
                                    'pack: FB_PACK: simulated driver refusal'),
                        ('draw', 'the framebuffer pack failed: RuntimeError: '
                                 'simulated draw failure')):
        gpu, gpu_out, lf, rec, live = _road('GPU', refuse=kind, **kw)
        left = str(lf.get('left_gpu') or '')
        check(f'refused ({kind}): the frame left the GPU at the pack with '
              'the reason named',
              left == f'framebuffer format ({token})'
              and lf.get('kept') == ['shade'], f'{left!r}, {lf.get("kept")}')
        check(f'refused ({kind}): the CPU packed it -- the frame and the '
              'post picture are the CPU device\'s, bit for bit; the chain '
              'uploaded once; nothing left live',
              _same(gpu, cpu) and _same(gpu_out, cpu_out)
              and rec.get('resident') is False and rec.get('uploads') == 1
              and live == [],
              f"max {float(np.abs(gpu - cpu).max()):.3g}, resident "
              f"{rec.get('resident')}, uploads {rec.get('uploads')}, "
              f"{len(live)} live")


def test_d2_a_frame_holding_a_nan_packs_on_the_cpu():
    """The round's verifier: a NaN is the one input the stage and the CPU
    pack disagree on. The CPU's `_to8` converts it to an integer the
    platform's way (x86 gives INT_MIN, which PS2_CT16 and the Voodoo
    formats turn into a near-white code; ARM gives 0), and the stage's
    clamp gives 0: white against black on llvmpipe. render() hands the
    door its copy of the frame, and the door refuses a frame holding a NaN
    by name, so the CPU packs it on both devices. The NaN goes in after
    the shading, where a shader that divided by zero would leave one."""
    real_after = R.SM.apply_after_readback

    def with_nan(img, job, st):
        img = real_after(img, job, st)
        if img is not None:
            img[H // 2, W // 3, 1] = np.nan
        return img

    R.SM.apply_after_readback = with_nan
    try:
        with np.errstate(invalid='ignore'):
            for fmt in ('PS2_CT16', 'VOODOO_565_4X4'):
                kw = dict(transparency='NONE', framebuffer=fmt)
                cpu, cpu_out, _lc, _cc, _l = _road('CPU', **kw)
                gpu, gpu_out, lf, rec, live = _road('GPU', **kw)
                left = str(lf.get('left_gpu') or '')
                check(f'{fmt}, a NaN in the frame: the door refused it by '
                      'name and the frame left the GPU at the pack',
                      left.startswith('framebuffer format (the frame holds '
                                      'a NaN')
                      and lf.get('kept') == ['shade'],
                      f"{left!r}, {lf.get('kept')}")
                check(f'{fmt}, a NaN in the frame: the CPU packed it -- the '
                      "frame and the post picture are the CPU device's, bit "
                      'for bit, the NaN pixel included; nothing left live',
                      _same(gpu, cpu) and _same(gpu_out, cpu_out)
                      and live == [],
                      f'{len(live)} live')
    finally:
        R.SM.apply_after_readback = real_after


# ---------------------------------------------------- (E) the viewport


def test_e1_the_real_time_road_arms_over_the_pack():
    from ..gpu import realtime as RTM
    from .test_r255_realtime import (CAM_B, _armed, _cam_copy, _frame,
                                     _scene, _settings)
    slow = RTM.SLOW_FRAME_MS
    # the simulator's wall time is no measure of a frame: the valve is
    # out of reach here, as the R255 suite keeps it
    RTM.SLOW_FRAME_MS = 1e12
    try:
        for fmt in FORMATS:
            st = _settings(framebuffer=fmt)
            sc = _scene(st)
            with contextlib.redirect_stdout(io.StringIO()), \
                    fakedevice.installed():
                kit, why, out, _ref = _armed(sc, st)
                if not check(f'{fmt}: the refine arms a kit (no "framebuffer '
                             'format runs on the CPU")', kit is not None,
                             str(why)):
                    continue
                names = [s.name for s in kit.steps]
                ok, info = kit.draw(_cam_copy(sc, CAM_B), out)
                got = device.read_target(out) if ok else None
                ref, _r, _f = _frame(sc, st, CAM_B)
                kit.release()
            check(f'{fmt}: the kit replays FB_PACK, and its moving frame is '
                  'the frame at rest there, bit for bit',
                  'FB_PACK' in names and ok
                  and np.array_equal(got[:, :, :3], ref[:, :, :3]),
                  str(names) if ok else str(info)[:160])
        # the refusal reaches the panel in its own words
        st = _settings(framebuffer='PS2_CT16')
        sc = _scene(st)
        with contextlib.redirect_stdout(io.StringIO()), \
                fakedevice.installed(), _refusing('enabled'):
            kit, why, _out, _ref = _armed(sc, st)
            if kit is not None:
                kit.release()
        check('a refused pack refuses the real-time road by the same name',
              kit is None and 'framebuffer format (the FB_PACK stage is not '
              'enabled) runs on the CPU' in str(why), str(why))
    finally:
        RTM.SLOW_FRAME_MS = slow


# ---------------------------------------------------- (F) the registry


def test_f1_the_stage_is_registered_and_graded():
    from ..gpu import capability as CAP
    from ..gpu.device import strip_declarations
    name = 'FB_PACK'
    check('FB_PACK is in STAGES, INTERFACE, VALIDATION and ENABLED',
          name in STG.STAGES and name in STG.INTERFACE
          and name in STG.VALIDATION and name in STG.ENABLED)
    check('... graded EXACT', STG.VALIDATION[name][0] == 'EXACT',
          str(STG.VALIDATION[name]))
    check("... from gpu/stages_fb.py's own tables",
          STG.STAGES[name] is SFB.FB_PACK
          and STG.INTERFACE[name] == SFB.INTERFACE_FB[name]
          and STG.VALIDATION[name] == SFB.VALIDATION_FB[name])
    prog, err = try_compile(STG.STAGES[name].replace(
        'in vec2 vUV;', 'uniform vec2 vUV;'), 'GLSL')
    check("Halcyon's GLSL front-end compiles it", prog is not None, str(err))
    body = STG.body(name)
    spec = STG.INTERFACE[name]
    used = all(re.search(r'\b' + re.escape(u) + r'\b', body)
               for group in spec.values() for u in group)
    check("its rounding is np.round's, roundEven, after the clamp _to8 "
          "takes: GLSL leaves round()'s half-way direction to the driver "
          'and the simulator runs both as np.round, so only the source can '
          'tell them apart; only the clamp keeps an infinity off the '
          'integer conversion',
          'roundEven(' in body and not re.search(r'\bround\s*\(', body)
          and re.search(r'clamp\(\s*texel\.rgb\s*,\s*vec3\(0\.0\)\s*,'
                        r'\s*vec3\(1\.0\)\s*\)', body) is not None)
    check('its interface is source and lut255, fmt and dither_on as ints, '
          'resolution; the body reads every one and declares none',
          spec == {'samplers': ['source', 'lut255'],
                   'ints': ['fmt', 'dither_on'], 'vec2': ['resolution']}
          and used and body == strip_declarations(body)
          and not re.search(r'^\s*(uniform|in|out)\s', body, re.M))
    # the self test's single-draw table, through the fake device
    SELF = importlib.import_module(__package__.rsplit('.tests', 1)[0]
                                   + '.selftest')
    out = []
    with contextlib.redirect_stdout(io.StringIO()), fakedevice.installed():
        SELF.gpu_stages(out)
    line = next((str(ln) for ln in out if str(ln).split()[:1] == [name]), '')
    check('Run Self Test measures FB_PACK against the CPU pack (through the '
          'fake device: compiled, run, max diff 0.00000)',
          ' ok ' in line and '0.00000' in line and 'FAILED' not in line,
          line.strip())
    row = str(CAP.FEATURES.get('blend_equation', ('', ''))[1])
    check('the capability row names the GPU pack and keeps the composite '
          'on the CPU', 'FB_PACK' in row
          and 'framebuffer formats run in the composite on the CPU' in row)


def main():
    utf8_console()
    fakebpy.install()
    print('R257: the framebuffer format\'s pack of an opaque frame, on the GPU')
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
    print(f'all {len(tests)} R257 framebuffer tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
