"""R257: the post chain's interlace draws on the GPU.

Until this round `post.process` ran `interlace` on the CPU on either
device. On the GPU road the chain read the frame back by name at
'interlace', ran the CPU function on the array and uploaded the result
for every stage after it, and the real-time road refused every such
frame ("'interlace' runs on the CPU") -- ten presets interlace, and on
six of them (PS2, RENDERWARE_PS2, PAL_TV, SGI_BROADCAST, SVIDEO,
RF_MODULATOR) the interlace was a readback. The INTERLACE stage
(gpu/stages_interlace.py, drawn through the `chain.interlace` door) now
draws it in place while the frame is on the GPU, bitwise the CPU
function; a frame an earlier stage already brought down interlaces on
the array, as before (going up for one stage would be a round trip the
tree before this round did not pay). Each test below fails on the tree
before this round:

    (A) the stage           INTERLACE in the simulator is post.interlace
                            bit for bit: FIELDS at even, odd and
                            negative frame numbers, BLEND, at an even
                            and an odd height, on pictures whose rows
                            all differ (a stage that read the rows
                            upside down would show), alpha through
    (B) the registries      STAGES / INTERFACE / VALIDATION (EXACT) /
                            ENABLED, the CreateInfo body, the
                            capability row, the self test's row
    (C) the door            chain.interlace over a Frame on the fake
                            device is post.interlace for every mode and
                            frame number the CPU takes; NONE and the CPU
                            device draw nothing
    (D) the chain           the demo frame on the fake GPU device: the
                            interlace is a stage of the resident chain
                            (no readback, no upload), the picture the
                            CPU device's bit for bit; a refused stage
                            reads back by name and the CPU function runs
                            with the frame number; NONE engages nothing
    (E) the presets         every interlacing preset in the library,
                            its chain's crossings pinned: the frame
                            stays on the GPU through the interlace
                            where it was there, and no preset crosses
                            more than before
    (F) real time           a frame with interlace on arms the real-time
                            road, and its moving frame is the standard
                            road's

    python -m halcyon.tests.test_r257_interlace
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
from .test_render import base_settings
from ..core import post as PO
from ..core import render as R
from ..core.settings import RenderSettings
from ..core.texture import Texture
from ..gpu import capability as CAP
from ..gpu import chain
from ..gpu import frame as FR
from ..gpu import shade as GSH
from ..gpu import stages
from ..gpu import stages_interlace as SI
from ..presets.library import PRESETS as LIBRARY, apply_preset
from ..shaders.compiler import try_compile

FAILS = []
W, H = 96, 72
#: every preset in the library that interlaces, and its post chain's
#: record on the fake device at frame 7 (the demo frame, one sample):
#: (INTERLACE drawn, the stages read back, the uploads). The first six
#: read the frame back at 'interlace' before this round. Where an earlier
#: stage has already brought the frame down -- the composite on VHS and
#: CEL_VHS_80S, the glow and the composite on TOASTER, the CRTC's kept
#: output on GTA_PS2 -- the CPU function runs on the array, and the
#: record is the tree's before this round
CHAINS = {
    'PS2': (True, [], 1),
    'RENDERWARE_PS2': (True, [], 1),
    'PAL_TV': (True, [], 0),
    'SGI_BROADCAST': (True, [], 0),
    'SVIDEO': (True, [], 0),
    'RF_MODULATOR': (True, ['ntsc'], 1),
    'VHS': (False, ['ntsc'], 0),
    'GTA_PS2': (False, ['CRTC_BLEND'], 1),
    'TOASTER': (False, ['glow', 'ntsc'], 2),
    'CEL_VHS_80S': (False, ['film (the stock grade runs on the CPU)',
                            'ntsc'], 2),
}
#: the ones whose every GPU stage is graded EXACT: the CPU device's
#: picture bit for bit (the rest carry a CRT, graded CLOSE)
EXACT_PRESETS = ('PS2', 'RENDERWARE_PS2', 'SGI_BROADCAST', 'VHS',
                 'GTA_PS2')


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ helpers


def _st(mode, **kw):
    """Settings with `interlace` = mode, on the GPU device's switches."""
    st = RenderSettings()
    st.interlace = mode
    st.render_device = 'GPU'
    st.gpu_post = True
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def _uniforms(mode, frame, h, w):
    """What chain.interlace hands the stage, written out by hand."""
    return {'mode': 1 if mode == 'FIELDS' else 2,
            'field': frame % 2 if mode == 'FIELDS' else 0,
            'resolution': (float(w), float(h))}


def _picture(h, w, seed):
    """(rgb, rgba): random rows (no two alike, so a flip shows) and an
    alpha that is not 1 (so a stage that touched it shows)."""
    rng = np.random.default_rng(seed)
    rgb = rng.random((h, w, 3)).astype(np.float32)
    a = rng.random((h, w, 1)).astype(np.float32)
    return rgb, np.concatenate([rgb, a], 2)


def run_stage(name, h, w, uniforms, samplers):
    """One stage through the GLSL simulator: (H, W, 4) or (None, err)."""
    src = stages.STAGES[name].replace('in vec2 vUV;', 'uniform vec2 vUV;')
    prog, err = try_compile(src, 'GLSL')
    if prog is None:
        return None, err
    n = h * w
    yy, xx = np.mgrid[0:h, 0:w]
    u = {'vUV': np.stack([(xx.ravel() + 0.5) / w, (yy.ravel() + 0.5) / h],
                         1).astype(np.float32)}
    for k, v in samplers.items():
        u[k] = Texture(v, colorspace='Non-Color', filt='NEAREST',
                       wrap='EXTEND')
    for k, v in uniforms.items():
        if isinstance(v, int):
            u[k] = np.full(n, int(v), np.int32)
        elif isinstance(v, (tuple, list)):
            u[k] = np.tile(np.asarray(v, np.float32)[None, :], (n, 1))
        else:
            u[k] = np.full(n, float(v), np.float32)
    outs, _d = prog.run(u, {}, n)
    return np.asarray(outs['Color'], np.float32).reshape(h, w, 4), None


def _door(rgb, st, frame_no):
    """chain.interlace over a Frame of `rgb` on the fake device: (drew,
    the picture read back, the Frame's stages, its uploads, live
    targets, the draws it had recorded)."""
    with fakedevice.installed() as dev:
        fr = chain.Frame(rgb=rgb)
        drew = chain.interlace(fr, st, frame_no=frame_no, seed=3) is not None
        pending = len(fr.pending)
        out = fr.finish() if drew else None
        names, uploads = list(fr.stages), fr.uploads
        fr.release()
        live = [t for t in dev.targets if not t.freed]
    return drew, out, names, uploads, live, pending


def _settings(**kw):
    """The post modules' demo-frame settings: no shadows, no
    transparency."""
    st = base_settings(W, H)
    st.shadows = False
    st.transparency = 'NONE'
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def _preset(key):
    """A preset at the module's size and one sample (the post-palette
    module's preset rows)."""
    st = base_settings(W, H)
    apply_preset(st, key)
    st.resolution_x, st.resolution_y = W, H
    st.aa_samples = 1
    return st


def _post_kw(st, frame):
    return dict(frame=frame, seed=st.seed,
                target_size=(st.resolution_x, st.resolution_y),
                allow_resize=False)


def gpu_road(st, frame=7):
    """Render on the fake device and post there, then post the SAME frame
    on the CPU device (only the device switch differs): (out_gpu,
    out_cpu, the chain's record, live targets, the frame, the CPU
    settings)."""
    st.render_device = 'GPU'
    sc = demo_scene(st, with_texture=False)
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    st_c = st.copy()
    st_c.render_device = 'CPU'
    with fakedevice.installed() as dev:
        st._keep_gpu_frame = True
        try:
            img = R.render(sc, st)
            out = PO.process(img, st, **_post_kw(st, frame))
            rec = dict(PO.LAST_CHAIN)
        finally:
            FR.release(st)
        live = [t for t in dev.targets if not t.freed]
    out_c = PO.process(img, st_c, **_post_kw(st_c, frame))
    return out, out_c, rec, live, img, st_c


def _quiet(fn):
    """fn() with its console lines kept off the report."""
    chain._WARNED.clear()
    PO._POST_WARNED.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def _no_interlace_readback(rec):
    """True when no readback of the chain's record names the interlace."""
    return not any('interlace' in str(s) for s, _w in
                   (rec.get('readbacks') or ()))


# ---------------------------------------------------------- (A) the stage


def test_a_the_stage_is_the_cpu_function_bit_for_bit():
    """INTERLACE through the simulator against post.interlace at an even
    and an odd height: FIELDS at frames 0, 1, 7, 8 and the negative -3,
    -4 (Python's `%` makes their fields 1 and 0), BLEND at two frames
    (its field is always 0). Not vacuous: each case changes the
    picture, and the same case read upside down is another picture --
    but BLEND at an odd height, where row r and row h - 1 - r have the
    same parity and the two readings are one picture."""
    cases = [('FIELDS', f) for f in (0, 1, 7, 8, -3, -4)] \
        + [('BLEND', f) for f in (0, 7)]
    for h, w in ((24, 32), (25, 31)):
        rgb, rgba = _picture(h, w, 257 + h)
        for mode, f in cases:
            st = _st(mode)
            want = PO.interlace(rgb.copy(), st, f)
            got, err = run_stage('INTERLACE', h, w, _uniforms(mode, f, h, w),
                                 {'source': rgba})
            if got is None:
                check(f'INTERLACE compiles ({mode}, frame {f}, {h} rows)',
                      False, str(err))
                continue
            d = float(np.abs(got[..., :3] - want).max())
            flipped = np.flipud(PO.interlace(np.flipud(rgb).copy(), st, f))
            shows_flip = mode == 'FIELDS' or h % 2 == 0
            check(f'{mode} at frame {f}, {h} x {w}: the stage is '
                  'post.interlace bitwise (d == 0.0), the alpha through, '
                  'not vacuous (the picture moved; read upside down it is '
                  + ('another one)' if shows_flip else
                     'the same one at this height)'),
                  bool(np.array_equal(got[..., :3], want))
                  and bool(np.array_equal(got[..., 3], rgba[..., 3]))
                  and not np.array_equal(want, rgb)
                  and bool(np.array_equal(want, flipped)) != shows_flip,
                  f'max {d}')
    # the rows each mode keeps and replaces, said directly
    h, w = 9, 4
    rgb, rgba = _picture(h, w, 9)
    got1, _e = run_stage('INTERLACE', h, w, _uniforms('FIELDS', 7, h, w),
                         {'source': rgba})
    got0, _e = run_stage('INTERLACE', h, w, _uniforms('FIELDS', 8, h, w),
                         {'source': rgba})
    check('FIELDS, field 1 (an odd frame): every even row is the row '
          'before it in the array, row 0 is its own, the odd rows stand',
          np.array_equal(got1[0, :, :3], rgb[0])
          and all(np.array_equal(got1[r, :, :3], rgb[r - 1])
                  for r in range(2, h, 2))
          and all(np.array_equal(got1[r, :, :3], rgb[r])
                  for r in range(1, h, 2)))
    check('FIELDS, field 0 (an even frame): every odd row is the row '
          'before it in the array, the even rows stand',
          all(np.array_equal(got0[r, :, :3], rgb[r - 1])
              for r in range(1, h, 2))
          and all(np.array_equal(got0[r, :, :3], rgb[r])
                  for r in range(0, h, 2)))
    gotb, _e = run_stage('INTERLACE', h, w, _uniforms('BLEND', 7, h, w),
                         {'source': rgba})
    check('BLEND: every odd row is the row times float32(0.55), one '
          'float32 multiply, the even rows stand',
          all(np.array_equal(gotb[r, :, :3], rgb[r] * np.float32(0.55))
              for r in range(1, h, 2))
          and all(np.array_equal(gotb[r, :, :3], rgb[r])
                  for r in range(0, h, 2)))
    # the multiply is float32's, and that is a claim with teeth: a float64
    # product rounded afterwards is another number for about one value in
    # four
    x = np.random.default_rng(55).random(4096).astype(np.float32)
    f32 = x * np.float32(0.55)
    f64 = (x.astype(np.float64) * 0.55).astype(np.float32)
    inplace = x.copy()
    inplace *= 0.55
    big = np.ascontiguousarray(np.tile(x.reshape(64, 64, 1), (1, 1, 3)))
    gotx, _e = run_stage('INTERLACE', 64, 64, _uniforms('BLEND', 0, 64, 64),
                         {'source': big})
    odd = gotx[1::2, :, 0].ravel()
    check("numpy's in-place `*= 0.55` on float32 is the float32 multiply by "
          'float32(0.55) (0.550000011920928955078125), and a float64 '
          'product rounded afterwards differs from it',
          np.array_equal(inplace, f32) and not np.array_equal(f32, f64)
          and float(np.float32(0.55)) == 0.550000011920928955078125,
          f'{int((f32 != f64).sum())} of 4096 differ')
    check("... the stage's odd rows are the float32 products, not the "
          'float64 ones',
          np.array_equal(odd, f32.reshape(64, 64)[1::2].ravel())
          and not np.array_equal(odd, f64.reshape(64, 64)[1::2].ravel()))
    got_id, _e = run_stage('INTERLACE', h, w,
                           {'mode': 0, 'field': 0,
                            'resolution': (float(w), float(h))},
                           {'source': rgba})
    check('mode 0 (NONE) is the identity, alpha and all',
          got_id is not None and np.array_equal(got_id, rgba))
    check("the previous row is fetched at max(px.y - 1, 0): the frame-edge "
          'rule is written out (the simulator clamps an out-of-range '
          'fetch where a driver returns zero)',
          'ivec2(px.x, max(px.y - 1, 0))' in SI.INTERLACE)
    check('the stage holds no `%` (GLSL leaves it undefined for a negative '
          'operand) and no division',
          '%' not in SI.INTERLACE
          and '/' not in SI.INTERLACE.replace('//', ''))


# ----------------------------------------------------- (B) the registries


def test_b_the_stage_is_registered_graded_and_measured():
    check('INTERLACE is in STAGES, the module\'s own text',
          stages.STAGES.get('INTERLACE') is SI.INTERLACE
          and set(SI.STAGES_INTERLACE) == {'INTERLACE'})
    check('its interface: the source, two ints (mode, field) and the '
          'resolution',
          stages.INTERFACE.get('INTERLACE')
          == {'samplers': ['source'], 'ints': ['mode', 'field'],
              'vec2': ['resolution']}, str(stages.INTERFACE.get('INTERLACE')))
    check("graded EXACT, and the grade merged before ENABLED was derived "
          '(the chain sees it)',
          stages.VALIDATION.get('INTERLACE', ('', 0))[0] == 'EXACT'
          and set(SI.STAGES_INTERLACE) <= set(stages.ENABLED)
          and 'INTERLACE' in chain.ENABLED, str(stages.VALIDATION.get(
              'INTERLACE')))
    body = stages.body('INTERLACE')
    spec = stages.INTERFACE['INTERLACE']
    names = [n for g in ('floats', 'ints', 'vec2', 'vec3', 'samplers')
             for n in spec.get(g, ())]
    check('the CreateInfo body: no declaration survives the strip, main() '
          'does, and the body reads every name the spec declares',
          not re.search(r'^(uniform|in|out)\s+\w', body, re.M)
          and 'void main()' in body
          and all(re.search(r'\b' + n + r'\b', body) for n in names))
    with fakedevice.installed():
        from ..gpu import device
        shader, err = device.compile_stage('INTERLACE',
                                           stages.STAGES['INTERLACE'])
    check("the fake device compiles it under the driver's rules (every "
          'declaration in the spec)', shader is not None, str(err))
    sup, why = CAP.FEATURES.get('interlace', (None, ''))
    check("the capability table's 'interlace' row is BOTH and carries "
          'its measurement',
          sup == CAP.BOTH and 'measured' in why
          and any(ch.isdigit() for ch in why), str(sup))
    # the self test's single-draw table measures it on the user's driver;
    # through the fake device, the number it would print
    fakebpy.install()
    SELF = importlib.import_module(__package__.rsplit('.tests', 1)[0]
                                   + '.selftest')
    out = []
    with fakedevice.installed():
        _quiet(lambda: SELF.gpu_stages(out))
    lines = {str(ln).split()[0]: str(ln) for ln in out if str(ln).strip()}
    ln = lines.get('INTERLACE', '')
    check('Run Self Test measures INTERLACE (through the fake device: '
          'compiled, run, max diff 0.00000 against post.interlace, EXACT)',
          ' ok ' in ln and '0.00000' in ln and 'EXACT' in ln
          and 'FAILED' not in ln, ln.strip())
    ln = lines.get('FIELDS', '')
    check("Run Self Test measures the FIELDS road too (INTERLACE's second "
          'texelFetch at field 1, the row-0 clamp included: max diff '
          '0.00000 against post.interlace, EXACT)',
          ' ok ' in ln and '0.00000' in ln and 'EXACT' in ln
          and 'field 1' in ln and 'FAILED' not in ln, ln.strip())


# ------------------------------------------------------------ (C) the door


def test_c_the_door_draws_the_cpu_function_for_every_frame_number():
    """chain.interlace over a Frame of a picture on the fake device (the
    driver's rules: ints as ints, the spec's samplers bound), against
    post.interlace with the same frame number. The CPU takes any number:
    a negative one has the field Python's `%` gives it, a fractional one
    keeps no row at all (`rows % 2` never equals 1.5), and a mode it
    does not call FIELDS darkens."""
    cases = ([('FIELDS', f) for f in (0, 1, 7, 8, -3, -2, 7.5)]
             + [('BLEND', f) for f in (0, 7, -1)] + [('ODD', 3)])
    for h, w in ((20, 16), (21, 15)):
        rgb, _rgba = _picture(h, w, 7 + h)
        for mode, f in cases:
            st = _st(mode)
            want = PO.interlace(rgb.copy(), st, f)
            drew, out, names, ups, live, _p = _quiet(
                lambda: _door(rgb, st, f))
            check(f"interlace '{mode}' at frame {f}, {h} x {w}: the door "
                  'draws INTERLACE once, bitwise post.interlace, one upload '
                  '(the picture came from the CPU), nothing left live',
                  drew and names == ['INTERLACE'] and ups == 1 and live == []
                  and out is not None and np.array_equal(out, want)
                  and not np.array_equal(want, rgb),
                  'refused' if not drew else
                  f'max {float(np.abs(out - want).max())}; {names}')
    rgb, _rgba = _picture(12, 10, 1)
    drew, out, names, ups, live, pending = _quiet(
        lambda: _door(rgb, _st('NONE'), 7))
    check('NONE: the door returns None, records no draw and uploads '
          'nothing',
          not drew and names == [] and ups == 0 and pending == 0
          and live == [])
    drew, _o, names, ups, _l, pending = _quiet(
        lambda: _door(rgb, _st('FIELDS', render_device='CPU'), 7))
    check('the CPU device: the door refuses (the render device is CPU) and '
          'records nothing', not drew and names == [] and pending == 0)
    drew, _o, names, _u, _l, pending = _quiet(
        lambda: _door(rgb, _st('FIELDS', gpu_post=False), 7))
    check('GPU Post off: the door refuses and records nothing',
          not drew and names == [] and pending == 0)


# ----------------------------------------------------------- (D) the chain


def test_d_the_chain_keeps_the_frame_on_the_gpu():
    """The demo frame rendered on the fake device and posted there,
    against the CPU device's post of the same frame: FIELDS at an odd and
    an even frame (the second at an odd height), BLEND. The picture is
    also post.interlace over the CPU chain without the interlace: the
    CPU device runs the function it always ran, with the frame number."""
    rows = [('FIELDS', 7, W, H), ('FIELDS', 8, W, H - 1), ('BLEND', 7, W, H)]
    for mode, frame, w, h in rows:
        st = _settings(interlace=mode)
        st.resolution_x, st.resolution_y = w, h
        out_g, out_c, rec, live, img, st_c = _quiet(
            lambda: gpu_road(st, frame))
        st_n = st_c.copy()
        st_n.interlace = 'NONE'
        out_n = PO.process(img, st_n, **_post_kw(st_n, frame))
        by_fn = PO.interlace(np.ascontiguousarray(out_n[..., :3]), st_c,
                             frame)
        stg = rec.get('stages') or []
        check(f'{mode} at frame {frame}, {w} x {h}: the interlace is a GPU '
              'stage of the resident chain -- INTERLACE drawn last, '
              "'interlace' among the GPU stages, no readback, no upload, "
              'nothing live',
              rec.get('resident') is True and stg[-1:] == ['INTERLACE']
              and 'interlace' in (rec.get('gpu_stages') or [])
              and (rec.get('readbacks') or []) == []
              and rec.get('uploads') == 0 and live == [], str(rec))
        check(f'... the picture is the CPU device\'s bit for bit',
              out_g.shape == out_c.shape and np.array_equal(out_g, out_c),
              f'max {float(np.abs(out_g - out_c).max())}'
              if out_g.shape == out_c.shape else 'shape')
        check('... and post.interlace over the CPU chain without it (the '
              'CPU device runs the CPU function with the frame number); '
              'the interlace moved the picture',
              np.array_equal(out_c[..., :3], by_fn)
              and np.array_equal(out_c[..., 3], out_n[..., 3])
              and not np.array_equal(out_c, out_n))
    # the refusal: with the stage out of ENABLED the door returns None,
    # the chain reads back by name and the CPU function runs with the
    # frame number (an odd frame: frame 0's field would be another picture)
    keep = chain.ENABLED
    chain.ENABLED = tuple(k for k in keep if k != 'INTERLACE')
    try:
        st = _settings(interlace='FIELDS')
        out_g, out_c, rec, live, _img, _stc = _quiet(lambda: gpu_road(st, 7))
    finally:
        chain.ENABLED = keep
    check('a refused INTERLACE reads the frame back by name at '
          "'interlace' and the CPU function runs: the picture is the CPU "
          "device's bit for bit, nothing live",
          [s for s, _w in (rec.get('readbacks') or [])] == ['interlace']
          and 'INTERLACE' not in (rec.get('stages') or [])
          and 'interlace' not in (rec.get('gpu_stages') or [])
          and np.array_equal(out_g, out_c) and live == [], str(rec))
    st = _settings(interlace='NONE')
    out_g, out_c, rec, live, _img, _stc = _quiet(lambda: gpu_road(st, 7))
    check('NONE engages nothing: no INTERLACE draw, no interlace GPU stage '
          "or readback, the CPU device's picture",
          'INTERLACE' not in (rec.get('stages') or [])
          and 'interlace' not in (rec.get('gpu_stages') or [])
          and _no_interlace_readback(rec)
          and np.array_equal(out_g, out_c) and live == [], str(rec))


# --------------------------------------------------------- (E) the presets


def test_e_the_interlacing_presets_stay_on_the_gpu():
    """Every preset in the library that interlaces, on the fake device.
    Where the frame is on the GPU when the interlace comes, INTERLACE
    draws and nothing reads back at it; where an earlier stage has
    already brought it down, the CPU function runs on the array and the
    chain crosses no more than before this round. Each record is pinned
    (CHAINS). PS2 and RENDERWARE_PS2 bring the render's frame down
    before the chain and upload it once, as before. Five are the CPU
    device's picture bit for bit; the rest carry a CRT (graded CLOSE)
    and their cables, measured in their own modules."""
    lib = sorted(k for k, v in LIBRARY.items()
                 if str(v.get('settings', {}).get('interlace', 'NONE'))
                 != 'NONE')
    check('the pinned presets are every preset in the library that '
          'interlaces', sorted(CHAINS) == lib, str(lib))
    for key in lib:
        if key not in CHAINS:
            continue
        drawn, rbs, ups = CHAINS[key]
        st = _preset(key)
        mode = str(st.interlace)
        out_g, out_c, rec, live, _img, _stc = _quiet(lambda: gpu_road(st, 7))
        stg = rec.get('stages') or []
        got = [s for s, _w in (rec.get('readbacks') or [])]
        what = ('INTERLACE drawn' if drawn else
                'the frame already down, the interlace on the array')
        check(f'the {key} preset ({mode}): {what}; readbacks '
              f'{rbs or "none"}, {ups} upload(s), nothing live',
              mode != 'NONE' and ('INTERLACE' in stg) == drawn
              and ('interlace' in (rec.get('gpu_stages') or [])) == drawn
              and got == rbs and int(rec.get('uploads') or 0) == ups
              and _no_interlace_readback(rec) and live == [],
              str(rec))
        if key in EXACT_PRESETS:
            check(f'... the {key} picture is the CPU device\'s bit for bit',
                  out_g.shape == out_c.shape and np.array_equal(out_g, out_c),
                  f'max {float(np.abs(out_g - out_c).max())}'
                  if out_g.shape == out_c.shape else 'shape')


# -------------------------------------------------------------- (F) real time


def test_f_a_frame_with_interlace_arms_the_real_time_road():
    """The R255 replay with the interlace on: the refine arms a kit whose
    recorded steps hold the INTERLACE draw, and its moving frame is the
    standard road's frame at that camera, bit for bit."""
    from ..gpu import device
    from ..gpu import realtime as RTM
    from . import test_r255_realtime as RT
    slow = RTM.SLOW_FRAME_MS
    RTM.SLOW_FRAME_MS = 1e12          # the simulator is no measure of speed
    try:
        for mode in ('FIELDS', 'BLEND'):
            st = RT._settings(interlace=mode)
            sc = RT._scene(st)
            with fakedevice.installed():
                kit, why, out, ref_a = _quiet(lambda: RT._armed(sc, st))
                if not check(f'{mode}: the refine arms a kit (it was refused '
                             "as \"'interlace' runs on the CPU\")",
                             kit is not None, str(why)[:160]):
                    continue
                check(f'{mode}: ... its steps draw INTERLACE',
                      'INTERLACE' in [s.name for s in kit.steps],
                      str([s.name for s in kit.steps]))
                ok, info = _quiet(lambda: kit.draw(RT._cam_copy(sc, RT.CAM_B),
                                                   out))
                got = device.read_target(out) if ok else None
                ref_b, _r, _f = _quiet(lambda: RT._frame(sc, st, RT.CAM_B))
                check(f'{mode}: ... the moving frame is the frame at rest '
                      'there, bit for bit, and another picture than the '
                      'refine',
                      ok and np.array_equal(got[:, :, :3], ref_b[:, :, :3])
                      and not np.array_equal(ref_a[:, :, :3],
                                             ref_b[:, :, :3]),
                      str(info)[:160] if not ok else '')
                kit.release()
    finally:
        RTM.SLOW_FRAME_MS = slow


def main():
    utf8_console()
    fakebpy.install()
    print('R257: the post chain\'s interlace draws on the GPU')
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
    print(f'all {len(tests)} R257 interlace tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
