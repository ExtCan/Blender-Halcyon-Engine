"""R255: the Alpha Threshold at every shading rate.

The render's Alpha Threshold is a hard cutoff: a fragment whose Opacity
is under it has no alpha at all (`core/render.ShadeJob._alpha_cutoff`).
It stood in the CPU's pixel road alone. The corner road
(`render._shade_interpolated`: the Vertex and Face rates, and every
console shading model at any rate, whose combine needs the light and the
albedo apart) takes its alpha from the albedo pass, and that pass went
from the Opacity straight to the alpha law -- R253 had factored the law
out of the pixel road for it and left the statement a few lines above
the law behind. So the threshold did nothing there: the demo Ball at
Opacity 0.3 under a threshold of 0.5 and Screen Door was dropped on all
152 of its pixels at the Pixel rate and kept on the stipple's 50 at
every other, and under Sorted Blend the same material's layers (shaded
per pixel at every rate) were cut while its opaque pass was not.

Which of the two was meant is not an open question. The dial's own words
are "below this a pixel is dropped outright", for every rate; the
machines this engine imitates test alpha per fragment whatever is
interpolated between the corners (what a Gouraud polygon interpolates is
its light, never whether a texel is there); and the corner road's own
rule is that its alpha comes from the pixel pass. The corner road now
runs the cutoff where the pixel road has it, and the GPU's frame pass --
which the round's reading of its fixes had made follow the CPU's corner
road, leaving the cutoff out at those rates -- applies it at every rate
again.

    (A) the CPU device        a material under the threshold is dropped
                              at every rate and under every console
                              model, the pixel rate's alpha plane to the
                              bit; at or above the threshold nothing
                              moves; the cutoff runs before the alpha
                              law and before the machine's alpha levels
    (B) the GPU device        the frame pass's Screen Door chain is the
                              CPU's at every rate, in its text and in
                              its picture
    (C) outside Screen Door   the frame pass writes no alpha of its own,
                              so a material the cutoff would cut in the
                              opaque pass shades on the CPU, by name --
                              which the pixel rate needed before this
                              (alpha 1.0 apart, on 1.92 too); and a plan
                              is good for the alpha road it was made for
                              (a moved Clip Threshold was served the
                              plan of the old one, on 1.92 too)

Each test below fails on the tree before this change, but for the pins
of what did not move (marked "unchanged").

    python -m halcyon.tests.test_r255_alpha_threshold
"""
import inspect
import re
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r252_console as C2
from . import test_r255_principled as P
from ..core import render as R
from ..core.settings import RenderSettings
from ..gpu import material as GM
from ..gpu import shade as GS

FAILS = []
#: the driver's pass (the simulator's float32) against the CPU's frame,
#: as the Principled module holds it
TOL = P.TOL
#: the demo Ball's Opacity under the threshold, and the threshold
UNDER, THR = 0.3, 0.5
#: every way onto the corner road, as (label, scene rate, forced model):
#: the two rates, the two shading models that ARE a rate, and console
#: models of each kind of combine at the scene's PIXEL rate (a combine
#: needs the light and the albedo apart, so its material shades per
#: vertex or per face whatever the scene asks: combine.rate_for_model)
CORNER = (('the Vertex rate', 'VERTEX', 'NONE'),
          ('the Face rate', 'FACE', 'NONE'),
          ('a Gouraud material at the Pixel rate', 'PIXEL', 'GOURAUD'),
          ('a Flat material at the Pixel rate', 'PIXEL', 'FLAT'),
          ('PS1 Modulate at the Pixel rate', 'PIXEL', 'PS1_MODULATE'),
          ('the DS decal at the Pixel rate', 'PIXEL', 'DS_DECAL'),
          ('the N64 blend at the Face rate', 'FACE', 'N64_BLENDRGBA'))
#: the combines that READ the albedo pass's alpha (combine.ALPHA_COMBINES)
DECALS = ('DS_DECAL', 'DECAL_ALPHA', 'N64_BLENDRGBA')


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ------------------------------------------------------------------ frames


def _ball(opacity):
    """The demo Ball as one Halcyon Shader at `opacity`."""
    return P._lone(P._with(P._master('m'), Opacity=opacity))


def _kw(rate='PIXEL', model='NONE', thr=0.0, transparency='STIPPLE', **kw):
    out = dict(transparency=transparency, shading_rate=rate,
               alpha_threshold=thr, **kw)
    if model != 'NONE':
        out['force_model'] = model
    return out


def _cpu(graph, prep=None, **kw):
    return P._render({1: graph}, 'CPU', prep=prep, **kw)[0]


def _pair(graph, prep=None, **kw):
    """(the CPU device's frame, the driver road's frame, its verdict)."""
    return P._pair(graph, prep=prep, **kw)


def _agrees(label, graph, **kw):
    cpu, gpu, v = _pair(graph, **kw)
    d = float(np.abs(gpu - cpu).max())
    check(f'{label}: shades on the driver, the CPU\'s frame',
          v.get('engaged') is True and d <= TOL,
          f'engaged {v.get("engaged")}, {d:.2e} apart'
          + (f' ({str(v.get("why"))[:90]})' if v.get('why') else ''))
    return cpu, gpu


def _refuses(label, graph, token, **kw):
    cpu, gpu, v = _pair(graph, **kw)
    why = str(v.get('why') or '')
    check(f'{label}: refused by name', v.get('engaged') is False
          and token in why, why[:150])
    check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))
    return cpu


def _alpha_mode(mode, clip):
    def prep(sc, _st):
        m = sc.materials[1]
        m.alpha_mode, m.alpha_clip = mode, clip
    return prep


def _flagged(sc, _st):
    """What the exporter says of a material whose Opacity is below 1."""
    m = sc.materials[1]
    m.has_alpha, m.alpha_why = True, 'Opacity 0.300'


def _unplanned(graph, prep=None, **kw):
    """What each plan of one driver-road frame left WITHOUT a pass:
    [{material index: the probe's reason}, ...], one per plan."""
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            P._render({1: graph}, 'GPU', prep=prep, **kw)
            plans = list(GS._PLAN_CACHE.values())
        finally:
            GS._PLAN_CACHE.clear()
    return [dict((plan[2] or {}).get('__unplanned') or {}) for plan in plans]


def _ball_pixels():
    """Where the Ball is the surface the camera sees: at Opacity 0 under
    Screen Door it is the only thing the frame's alpha says is absent
    (the film is opaque, so the sky's alpha is 1)."""
    a = _cpu(_ball(0.0), **_kw())[..., 3]
    return a < 0.5


# ------------------------------------------------------- (A) the CPU device


def test_a1_a_material_under_the_threshold_is_dropped_at_every_rate():
    """Screen Door is where the opaque pass's alpha IS the picture: the
    stipple keeps a pixel or drops it. Under the threshold the pixel
    road drops every pixel of the material; the corner road kept the
    stipple's share (50 of the Ball's 152 at 64 x 48)."""
    ball = _ball_pixels()
    n = int(ball.sum())
    ref = _cpu(_ball(UNDER), **_kw(thr=THR))
    check('the pixel rate drops the whole Ball (unchanged)',
          n > 100 and not ref[..., 3][ball].any(),
          f'{n} pixels, {int((ref[..., 3][ball] > 0.5).sum())} kept')
    for label, rate, model in CORNER:
        cut = _cpu(_ball(UNDER), **_kw(rate, model, THR))
        free = _cpu(_ball(UNDER), **_kw(rate, model, 0.0))
        kept_free = int((free[..., 3][ball] > 0.5).sum())
        kept_cut = int((cut[..., 3][ball] > 0.5).sum())
        check(f'{label}: the stipple alone keeps part of the Ball '
              '(unchanged)', 0 < kept_free < n, f'{kept_free} of {n}')
        check(f'{label}: under the threshold no pixel of it is kept',
              kept_cut == 0, f'{kept_cut} of {n} kept')
        check(f'{label}: ... the pixel rate\'s alpha plane, bit for bit',
              np.array_equal(cut[..., 3], ref[..., 3]),
              f'{int((cut[..., 3] != ref[..., 3]).sum())} pixels differ')
    # the N64's noise compare is another law after the same cutoff
    for label, rate, model in CORNER[:2]:
        cut = _cpu(_ball(UNDER), **_kw(rate, model, THR,
                                       stipple_pattern='N64_NOISE'))
        pix = _cpu(_ball(UNDER), **_kw(thr=THR, stipple_pattern='N64_NOISE'))
        check(f'{label}, the N64 noise pattern: dropped, the pixel rate\'s '
              'alpha plane', not cut[..., 3][ball].any()
              and np.array_equal(cut[..., 3], pix[..., 3]),
              f'{int((cut[..., 3][ball] > 0.5).sum())} kept')


def test_a2_at_or_above_the_threshold_nothing_moves():
    """A hard cutoff has no effect on what passes it: the frame of a
    material at or above the threshold is the frame without one, to the
    bit, colour included (the test is `>=`: AT the threshold passes)."""
    for label, rate, model in (('the Pixel rate', 'PIXEL', 'NONE'),) + CORNER:
        for opacity, where in ((0.6, 'above'), (THR, 'at'), (1.0, 'opaque')):
            a = _cpu(_ball(opacity), **_kw(rate, model, THR))
            b = _cpu(_ball(opacity), **_kw(rate, model, 0.0))
            check(f'{label}: Opacity {opacity} ({where} the threshold) is '
                  'the frame without one, bit for bit (unchanged)',
                  np.array_equal(a, b),
                  f'{float(np.abs(a - b).max()):.3g} apart')
    # ... and the threshold is a threshold, not a switch: just under it
    # is cut, at every rate
    ball = _ball_pixels()
    for label, rate, model in CORNER[:2]:
        a = _cpu(_ball(0.4999), **_kw(rate, model, THR))
        check(f'{label}: Opacity 0.4999 is cut', not a[..., 3][ball].any(),
              f'{int((a[..., 3][ball] > 0.5).sum())} kept')


def test_a3_a_decal_combine_reads_the_alpha_that_survived():
    """Three combines read the albedo pass's alpha (the DS decal, the
    decal by texel alpha, the N64 blend). A fragment the cutoff took
    hands them no alpha at all: its colour is the colour of the same
    material at Opacity 0, where it was the colour at the stipple's kept
    pixels."""
    ball = _ball_pixels()
    for model in DECALS:
        cut = _cpu(_ball(UNDER), **_kw('VERTEX', model, THR))
        free = _cpu(_ball(UNDER), **_kw('VERTEX', model, 0.0))
        none = _cpu(_ball(0.0), **_kw('VERTEX', model, 0.0))
        moved = np.abs(cut - free)[..., :3].max(axis=-1) > 1e-6
        check(f'{model}: under the threshold the frame is the one at '
              'Opacity 0, bit for bit', np.array_equal(cut, none),
              f'{float(np.abs(cut - none).max()):.3g} apart')
        check(f'{model}: ... whose colour is another on the pixels the '
              'stipple kept', int(moved.sum()) > 10
              and not moved[~ball].any(), f'{int(moved.sum())} pixels')


def test_a4_the_cutoff_runs_before_the_alpha_law():
    """The punch-through law forces an alpha at or above the material's
    Clip Threshold to 1.0. The render's cutoff comes first, on the
    Opacity itself: an Alpha Clip material at Opacity 0.3 (above its
    Clip Threshold of 0.2, under the render's 0.5) is gone, where the
    corner road kept it solid on every pixel."""
    ball = _ball_pixels()
    n = int(ball.sum())
    for mode in ('CLIP', 'CLIP_BLEND'):
        prep = _alpha_mode(mode, 0.2)
        pix = _cpu(_ball(UNDER), prep, **_kw(thr=THR))
        check(f'{mode}: the pixel rate drops it whole (unchanged)',
              not pix[..., 3][ball].any())
        for label, rate, model in CORNER[:2] + CORNER[5:6]:
            cut = _cpu(_ball(UNDER), prep, **_kw(rate, model, THR))
            free = _cpu(_ball(UNDER), prep, **_kw(rate, model, 0.0))
            check(f'{mode}, {label}: solid without a threshold '
                  '(unchanged)', bool(free[..., 3][ball].all()),
                  f'{int((free[..., 3][ball] > 0.5).sum())} of {n}')
            check(f'{mode}, {label}: gone under it, the pixel rate\'s '
                  'alpha plane', np.array_equal(cut[..., 3], pix[..., 3]),
                  f'{int((cut[..., 3][ball] > 0.5).sum())} of {n} kept')


def _model3(opacity):
    return C2.console_graph(
        {'console': 'MODEL3', 'm3_alpha_steps': True},
        [P._sk('Diffuse Color', 'RGBA', [0.85, 0.2, 0.15, 1.0]),
         P._sk('Opacity', 'VALUE', opacity)])


def test_a5_the_machines_alpha_levels_step_what_survived():
    """The Model 3 node's alpha levels round the polygon's alpha to 32
    steps, on the corner road alone. The cutoff tests the Opacity the
    material was given, before them -- the one number the pixel road,
    the transparent layers and the punch-through z-pass test -- so a
    fragment is there on every road or on none. 0.49 rounds UP to the
    step at 0.5 and is cut all the same; 0.512 rounds DOWN to it, under
    a threshold of 0.51, and stays."""
    ball = _ball_pixels()
    n = int(ball.sum())
    low = _cpu(_model3(0.49), **_kw(thr=0.5))
    check('Opacity 0.49 under a threshold of 0.5: cut, though its step '
          'is 0.5', not low[..., 3][ball].any(),
          f'{int((low[..., 3][ball] > 0.5).sum())} of {n} kept')
    stay = _cpu(_model3(0.512), **_kw(thr=0.51))
    free = _cpu(_model3(0.512), **_kw(thr=0.0))
    kept = int((stay[..., 3][ball] > 0.5).sum())
    check('Opacity 0.512 under a threshold of 0.51: kept, though its '
          'step is 0.5 -- the frame without a threshold, bit for bit '
          '(unchanged)', 0 < kept < n and np.array_equal(stay, free),
          f'{kept} of {n} kept')
    # (the levels are still what the stipple compares: the step at 0.5
    # is not the Opacity 0.512 itself)
    half = _cpu(_model3(0.5), **_kw(thr=0.0))
    check('... and that frame is the step\'s, Opacity 0.5 (unchanged)',
          np.array_equal(free, half))
    # the frame pass does not carry the levels: such a material was
    # refused by name before this, and still is, with the cut frame
    cpu = _refuses('a Model 3 node with its alpha levels on, Opacity '
                   '0.49 under a threshold of 0.5', _model3(0.49),
                   'alpha levels step its Opacity', **_kw(thr=0.5))
    check('... which is the frame the CPU device drew',
          np.array_equal(cpu, low))


def test_a6_one_statement_for_every_road():
    """The cutoff is one statement (ShadeJob._alpha_cutoff) for every
    road that asks whether a fragment is there: the pixel road, the
    corner road's albedo pass and the punch-through z-pass. A road that
    reads the threshold on its own is the next one to disagree, which is
    how this was lost. (The two shading roads reach it through the one
    alpha chain they both run since the rest of that chain was given to
    the corner road: test_r255_alpha_chain holds the chain itself.)"""
    src = inspect.getsource(R)
    reads = re.findall(r'[^\n]*\bst\.alpha_threshold\b[^\n]*', src)
    compares = [ln for ln in reads if '>=' in ln or '<' in ln]
    check('core/render.py compares against the threshold in one place',
          len(compares) == 1 and '_alpha_cutoff'
          in inspect.getsource(R.ShadeJob._alpha_cutoff)
          and compares[0].strip() in inspect.getsource(
              R.ShadeJob._alpha_cutoff), str(compares)[:200])
    chain = inspect.getsource(R.ShadeJob._alpha_chain)
    check('the alpha chain runs it before its alpha levels, the edge '
          'blend and its law',
          0 < chain.find('self._alpha_cutoff(')
          < chain.find('surf.alpha_steps')
          < chain.find('surf.edge_opacity')
          < chain.find('self._alpha_law(')
          and chain.count('self._alpha_cutoff(') == 1, chain[:60])
    batch = inspect.getsource(R.ShadeJob.shade_batch)
    albedo = batch[batch.index("rate_mode == 'ALBEDO'"):
                   batch.index("rate_mode == 'LIGHT'")]
    pixel = batch[batch.index("rate_mode == 'LIGHT'"):]
    check('the albedo pass and the pixel road each run that chain, and '
          'neither tests the threshold on its own',
          albedo.count('self._alpha_chain(') == 1
          and pixel.count('self._alpha_chain(') == 1
          and '_alpha_cutoff(' not in batch)
    check('the punch-through z-pass runs it',
          'ShadeJob._alpha_cutoff(' in inspect.getsource(R._promote_clip))
    # the statement itself: >= keeps, 0 is off, and float32 in is
    # float32 out (the albedo pass hands its result to the law)
    st = RenderSettings()
    a = np.array([0.0, 0.25, 0.5, 0.75, 1.0], np.float32)
    st.alpha_threshold = 0.0
    off = R.ShadeJob._alpha_cutoff(a, st)
    st.alpha_threshold = 0.5
    on = R.ShadeJob._alpha_cutoff(a, st)
    check('the statement: off at 0, a hard `>=` above it, float32',
          off is a and on.dtype == np.float32
          and on.tolist() == [0.0, 0.0, 0.5, 0.75, 1.0], str(on.tolist()))


# ------------------------------------------------------- (B) the GPU device


def test_b1_the_frame_pass_drops_what_the_cpu_drops():
    """1.93 made the frame pass follow the CPU's corner road -- no
    cutoff at the Vertex and Face rates -- so the two devices agreed on
    the wrong picture. They agree on the right one: every row is the
    CPU's frame, and the Ball is gone from both."""
    ball = _ball_pixels()
    n = int(ball.sum())
    rows = (('the Pixel rate', 'PIXEL', 'NONE'),) + CORNER
    for label, rate, model in rows:
        cpu, gpu = _agrees(f'{label}: Opacity {UNDER} under a threshold '
                           f'of {THR}', _ball(UNDER),
                           **_kw(rate, model, THR))
        check(f'{label}: ... and neither device keeps a pixel of it',
              not cpu[..., 3][ball].any() and not gpu[..., 3][ball].any(),
              f'CPU {int((cpu[..., 3][ball] > 0.5).sum())}, driver '
              f'{int((gpu[..., 3][ball] > 0.5).sum())} of {n}')
        _agrees(f'{label}: Opacity 0.6, above it', _ball(0.6),
                **_kw(rate, model, THR))
    for label, rate, model in CORNER[:2] + CORNER[5:6]:
        _agrees(f'{label}, the N64 noise pattern: under the threshold',
                _ball(UNDER), **_kw(rate, model, THR,
                                    stipple_pattern='N64_NOISE'))
        for mode in ('CLIP', 'CLIP_BLEND'):
            _agrees(f'{label}: an {mode} material above its Clip '
                    'Threshold and under the render\'s', _ball(UNDER),
                    prep=_alpha_mode(mode, 0.2), **_kw(rate, model, THR))
    for model in DECALS:
        # the combine reads the bit the pass computes: rgb, not only
        # the alpha the tail writes
        cpu, gpu = _agrees(f'{model}: the combine reads the cut alpha',
                           _ball(UNDER), **_kw('VERTEX', model, THR))
        free = _cpu(_ball(UNDER), **_kw('VERTEX', model, 0.0))
        check(f'{model}: ... another colour than without a threshold, on '
              'the driver too',
              float(np.abs(gpu - free)[..., :3].max()) > 0.05,
              f'{float(np.abs(gpu - free)[..., :3].max()):.3f} in rgb')


def test_b2_the_pass_text_carries_the_cutoff_at_every_rate():
    """The simulator computes whatever the text says; the text is what a
    driver is handed. A Screen Door pass under a threshold tests the
    clamped Opacity against it before the punch-through law and the
    stipple, at every rate, and a pass without a threshold has no such
    line."""
    check('the helper has no rate to ask about',
          list(inspect.signature(GM._stipple_alpha_lines).parameters)
          == ['consts', 'bake', 'perpix_exprs'],
          str(inspect.signature(GM._stipple_alpha_lines)))
    texts = {}
    real_cd = fakedevice.Device.compile_dynamic
    key = [None]

    def keep(self, name, fragment, spec):
        texts.setdefault(key[0], []).append(str(fragment))
        return real_cd(self, name, fragment, spec)

    fakedevice.Device.compile_dynamic = keep
    try:
        for label, rate, model in (('the Pixel rate', 'PIXEL', 'NONE'),) \
                + CORNER:
            for thr in (THR, 0.0):
                key[0] = (label, thr)
                _pair(_ball(UNDER), **_kw(rate, model, thr))
    finally:
        fakedevice.Device.compile_dynamic = real_cd
    cut = re.compile(r'hal_alpha = \(hal_alpha >= 0\.5\) \? hal_alpha : '
                     r'0\.0;')
    for label, _rate, _model in (('the Pixel rate', 0, 0),) + CORNER:
        # the Ball's pass is the one that stipples a baked Opacity
        on = [t for t in texts.get((label, THR), [])
              if 'float hal_alpha' in t and 'hal_stipple' in t]
        off = [t for t in texts.get((label, 0.0), [])
               if 'float hal_alpha' in t and 'hal_stipple' in t]
        ordered = all(
            t.index('float hal_alpha') < cut.search(t).start()
            < t.index('texelFetch(hal_stipple') for t in on
            if cut.search(t))
        check(f'{label}: every Screen Door pass tests the threshold, '
              'between the clamp and the stipple',
              bool(on) and all(len(cut.findall(t)) == 1 for t in on)
              and ordered, f'{len(on)} passes')
        check(f'{label}: ... and none does without a threshold '
              '(unchanged)', bool(off)
              and not any('hal_alpha >=' in t and '? hal_alpha : 0.0' in t
                          for t in off), f'{len(off)} passes')
    if fakedevice.glsl_reference_compiler() is None:
        note('no GLSL reference compiler on this machine: the passes are '
             'held by their text alone')
    else:
        every = [t for (_l, thr), ts in texts.items() if thr == THR
                 for t in ts]
        errs = [fakedevice.reference_compile({'frag': '#version 430\n' + t})
                for t in every]
        check('the reference compiler takes every pass of those frames',
              bool(every) and not any(errs),
              str([e for e in errs if e])[:200])


# -------------------------------------------------- (C) outside Screen Door


def test_c1_the_opaque_pass_of_the_blended_modes():
    """Under Sorted Blend and A-Buffer a see-through material's layers
    shade per pixel at every rate and always ran the cutoff. What the
    corner road missed there is the OPAQUE pass: a material the split
    leaves in it (nothing told the split its Opacity is below 1 -- a
    scene built by hand, or a node the exporter reads no alpha from)
    kept its alpha at the corner rates and lost it at the pixel rate.
    Transparency None forces alpha to 1 after everything, at every
    rate."""
    ball = _ball_pixels()
    n = int(ball.sum())
    for mode in ('SORTED', 'ABUFFER'):
        pix = _cpu(_ball(UNDER), **_kw(thr=THR, transparency=mode))
        check(f'{mode}, the pixel rate: the opaque pass says the Ball has '
              'no alpha (unchanged)', not pix[..., 3][ball].any())
        for label, rate, model in CORNER[:2] + CORNER[4:6]:
            cut = _cpu(_ball(UNDER),
                       **_kw(rate, model, THR, transparency=mode))
            free = _cpu(_ball(UNDER),
                        **_kw(rate, model, 0.0, transparency=mode))
            check(f'{mode}, {label}: Opacity {UNDER} without a threshold '
                  '(unchanged)',
                  bool(np.all(np.abs(free[..., 3][ball] - UNDER) < 1e-6)))
            check(f'{mode}, {label}: no alpha under it, the pixel rate\'s '
                  'alpha plane', np.array_equal(cut[..., 3], pix[..., 3]),
                  f'{int((cut[..., 3][ball] > 0).sum())} of {n} kept')
        # a material the split knows is see-through: its layers, per
        # pixel at every rate, before this and after it. Cut, they are
        # the layers of the same material at Opacity 0
        for label, rate, model in (('the Pixel rate', 'PIXEL', 'NONE'),) \
                + CORNER[:2] + CORNER[5:6]:
            lay = _cpu(_ball(UNDER), _flagged,
                       **_kw(rate, model, THR, transparency=mode))
            free = _cpu(_ball(UNDER), _flagged,
                        **_kw(rate, model, 0.0, transparency=mode))
            none = _cpu(_ball(0.0), _flagged,
                        **_kw(rate, model, 0.0, transparency=mode))
            check(f'{mode}, {label}: a see-through material\'s layers are '
                  'cut (unchanged)', np.array_equal(lay, none)
                  and float(np.abs(lay - free)[..., :3][ball].max()) > 0.05,
                  f'{float(np.abs(lay - none).max()):.3g} from the frame at '
                  f'Opacity 0, {float(np.abs(lay - free)[..., :3].max()):.3f}'
                  ' from the uncut one')
    for label, rate, model in (('the Pixel rate', 'PIXEL', 'NONE'),) \
            + CORNER[:2] + CORNER[5:6]:
        a = _cpu(_ball(UNDER), **_kw(rate, model, THR, transparency='NONE'))
        b = _cpu(_ball(UNDER), **_kw(rate, model, 0.0, transparency='NONE'))
        check(f'Transparency None, {label}: the threshold moves nothing '
              '(unchanged)', np.array_equal(a, b)
              and bool(a[..., 3][ball].all()))


def test_c2_the_frame_pass_refuses_what_the_cutoff_would_cut():
    """Outside Screen Door the frame pass has no alpha of its own: the
    readback says 1.0 at every covered pixel and a decal combine is
    handed 1.0. That stands on the Opacity being inert, or on the
    punch-through z-pass having tested the fragment -- and an Alpha Clip
    material the split left in the opaque pass was let through on the
    z-pass's word without ever meeting it. At an Opacity above its Clip
    Threshold and under the render's the CPU says alpha 0 and the pass
    said 1: at the pixel rate before this (on 1.92 too), and at the
    corner rates the moment their road had the cutoff."""
    clip = _alpha_mode('CLIP', 0.2)
    token = 'under the Alpha Threshold'
    for mode in ('SORTED', 'ABUFFER'):
        for label, rate, model in (('the Pixel rate', 'PIXEL', 'NONE'),) \
                + CORNER[:1] + CORNER[5:6]:
            _refuses(f'{mode}, {label}: an Alpha Clip material in the '
                     f'opaque pass at Opacity {UNDER}, under the threshold',
                     _ball(UNDER), token, prep=clip,
                     **_kw(rate, model, THR, transparency=mode))
    for label, rate, model in (('the Pixel rate', 'PIXEL', 'NONE'),) \
            + CORNER[:1] + CORNER[5:6]:
        # what the cutoff does not cut still shades on the driver
        _agrees(f'{label}: the same material without a threshold '
                '(unchanged)', _ball(UNDER), prep=clip,
                **_kw(rate, model, 0.0, transparency='SORTED'))
        _agrees(f'{label}: ... and at Opacity 0.6, above both thresholds '
                '(unchanged)', _ball(0.6), prep=clip,
                **_kw(rate, model, THR, transparency='SORTED'))
        _agrees(f'{label}: an opaque material under a threshold '
                '(unchanged)', _ball(1.0),
                **_kw(rate, model, THR, transparency='SORTED'))
        # the gate's test is the cutoff's own `>=`: AT the threshold the
        # CPU keeps the fragment, and the pass's 1.0 is right
        _agrees(f'{label}: the Alpha Clip material AT the threshold',
                _ball(THR), prep=clip,
                **_kw(rate, model, THR, transparency='SORTED'))
        _agrees(f'{label}: an opaque material under a threshold of 1.0',
                _ball(1.0), **_kw(rate, model, 1.0, transparency='SORTED'))
        # Transparency None forces alpha to 1 after everything, on both
        # devices: nothing there for the gate to refuse
        _agrees(f'{label}, Transparency None: the Alpha Clip material '
                'under the threshold (unchanged)', _ball(UNDER), prep=clip,
                **_kw(rate, model, THR, transparency='NONE'))
        _agrees(f'{label}, Transparency None: a material under the '
                'threshold (unchanged)', _ball(UNDER),
                **_kw(rate, model, THR, transparency='NONE'))

    # a see-through Alpha Clip material IS tested by the z-pass, with
    # the same cutoff: under the threshold no fragment of it is
    # promoted, on either device, and the frame still engages
    def flagged_clip(sc, st):
        clip(sc, st)
        _flagged(sc, st)

    ball = _ball_pixels()
    for label, rate, model in (('the Pixel rate', 'PIXEL', 'NONE'),) \
            + CORNER[:1]:
        cpu, gpu = _agrees(
            f'{label}: a see-through Alpha Clip material under the '
            'threshold (unchanged)', _ball(UNDER), prep=flagged_clip,
            **_kw(rate, model, THR, transparency='SORTED'))
        solid = _cpu(_ball(UNDER), flagged_clip,
                     **_kw(rate, model, 0.0, transparency='SORTED'))
        check(f'{label}: ... the z-pass promoted none of it (unchanged)',
              float(np.abs(cpu - solid)[..., :3][ball].max()) > 0.05)
        # ... and the gate does not ask such a material: probed off
        # screen (no fragment of it is in the opaque pass), a refusal
        # would leave it without a pass in the plan, which the real-time
        # road reads as a material it cannot draw
        left = _unplanned(_ball(UNDER), flagged_clip,
                          **_kw(rate, model, THR, transparency='SORTED'))
        check(f'{label}: ... and the plan still holds a pass for it',
              bool(left) and not any(1 in u for u in left), str(left)[:160])
    # the other way in: an Opacity inside the inert gate's 1e-4 of 1.0,
    # under a threshold above it
    for label, rate, model in (('the Pixel rate', 'PIXEL', 'NONE'),) \
            + CORNER[:1] + CORNER[5:6]:
        _refuses(f'{label}: Opacity 0.99995 under a threshold of 1.0',
                 _ball(0.99995), token,
                 **_kw(rate, model, 1.0, transparency='SORTED'))
        _agrees(f'{label}: Opacity 0.99995 under a threshold of 0.9 '
                '(unchanged)', _ball(0.99995),
                **_kw(rate, model, 0.9, transparency='SORTED'))


def _after(first, then, graph, **kw):
    """The driver road's frame of the scene `then` prepares, drawn right
    after the one `first` prepares with the plan cache kept (what a
    slider drag is), its verdict, how many plans were hits -- and the
    CPU device's frame of that second scene."""
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            P._render({1: graph}, 'GPU', prep=first, **kw)
            hits = GS.PLAN_STATS['hit']
            gpu, v = P._render({1: graph}, 'GPU', prep=then, **kw)
            hits = GS.PLAN_STATS['hit'] - hits
        finally:
            GS._PLAN_CACHE.clear()
    cpu = P._render({1: graph}, 'CPU', prep=then, **kw)[0]
    return cpu, gpu, v, hits


def test_c3_a_plan_is_good_for_the_alpha_road_it_was_made_for():
    """A plan is kept under a signature of everything it reads, and a
    frame whose signature it matches is drawn from it. Two things the
    alpha roads read were in no signature. The Clip Threshold is a
    literal of the Screen Door chain: a material's threshold moved from
    0.5 to 0.2 at Opacity 0.4 was drawn by the plan of the first, and
    the driver dropped the whole Ball where the CPU device draws it
    solid (152 pixels, on 1.92 too). And the see-through flag decides
    whether the punch-through z-pass or the Alpha Threshold gate above
    answers for a material's opaque pixels."""
    ball = _ball_pixels()
    n = int(ball.sum())
    cpu, gpu, v, hits = _after(_alpha_mode('CLIP', 0.5),
                               _alpha_mode('CLIP', 0.2), _ball(0.4),
                               **_kw())
    d = float(np.abs(gpu - cpu).max())
    check('Screen Door: a Clip Threshold moved under a still scene is '
          'drawn at its new value, the CPU\'s frame',
          v.get('engaged') is True and d <= TOL and hits == 0,
          f'engaged {v.get("engaged")}, {d:.2e} apart, '
          f'{int((gpu[..., 3][ball] > 0.5).sum())} of {n} pixels of the '
          f'Ball kept by the driver, {int((cpu[..., 3][ball] > 0.5).sum())}'
          f' by the CPU, {hits} plan hit(s)')
    # ... and the cache is still a cache: the same scene twice is a hit
    cpu, gpu, v, hits = _after(_alpha_mode('CLIP', 0.2),
                               _alpha_mode('CLIP', 0.2), _ball(0.4),
                               **_kw())
    check('... and the same threshold twice is one plan (unchanged)',
          hits == 1 and float(np.abs(gpu - cpu).max()) <= TOL,
          f'{hits} plan hit(s)')
    # a Blend material does not read its Clip Threshold: no new plan
    cpu, gpu, v, hits = _after(_alpha_mode('BLEND', 0.5),
                               _alpha_mode('BLEND', 0.2), _ball(0.4),
                               **_kw())
    check('... and so is a Blend material at two Clip Thresholds it never '
          'reads (unchanged)', hits == 1
          and float(np.abs(gpu - cpu).max()) <= TOL, f'{hits} plan hit(s)')

    # the see-through flag: flagged, the z-pass tests the material and
    # the frame engages (test_c2); the same scene with the flag off is
    # the gate's to refuse, not the first plan's to draw
    def flagged_clip(sc, st):
        _alpha_mode('CLIP', 0.2)(sc, st)
        _flagged(sc, st)

    cpu, gpu, v, hits = _after(flagged_clip, _alpha_mode('CLIP', 0.2),
                               _ball(UNDER),
                               **_kw(thr=THR, transparency='SORTED'))
    why = str(v.get('why') or '')
    check('Sorted Blend: the see-through flag taken off an Alpha Clip '
          'material under the threshold is a new question, refused by '
          'name', v.get('engaged') is False
          and 'under the Alpha Threshold' in why and hits == 0,
          f'engaged {v.get("engaged")}, {hits} plan hit(s) {why[:90]}')
    check('... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu),
          f'{float(np.abs(gpu - cpu).max()):.3g} apart')


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R255: the Alpha Threshold at every shading rate')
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
    print(f'all {len(tests)} R255 Alpha Threshold tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
