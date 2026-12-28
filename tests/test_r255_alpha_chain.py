"""R255: the rest of the alpha chain at every shading rate.

The Alpha Threshold round (test_r255_alpha_threshold) gave the CPU's
corner road the pixel road's hard cutoff and left, under "Not right yet",
everything else the pixel road does to a fragment's alpha. The corner
road (`render._shade_interpolated`: the Vertex and Face rates, and every
console shading model at any rate) takes its alpha from the albedo pass,
and that pass ran the clamp, the cutoff, the Model 3 alpha levels and the
alpha law, then returned -- before the rest of the same function:

    Transparency Fresnel    the Blender Internal node's, which REPLACES
                            the alpha by a function of the bent normal
    Transparency Specular   its highlights turn opaque
    Edge Opacity            the blend at the silhouette (bent normal)
    Shadows Only            the catcher: black, its alpha the mean of
                            the lamps' shadow at the fragment
    Cast Only               invisible to the camera
    Object Color            the Blender Internal node's, whose alpha
                            scales the material's under Transparency
    an Env hole             the world along the view ray at alpha 0

Measured on the demo Ball (152 pixels at 64 x 48, Device: CPU), pixels of
the frame's alpha plane that differed between the Pixel and the Vertex
rate: Edge Opacity 0.1, 9 under Screen Door and 151 in the opaque pass of
Sorted Blend; Transparency Fresnel 2.0, 66 and 152; Transparency Specular
at Alpha 0.3 over a wide highlight, 37 and 131; Shadows Only 136, Cast
Only 152, Object Color 152 and an Env hole 152 in EVERY mode, Transparency
None included -- where an Env hole was also another colour on every pixel
(the corners' sky times the albedo, up to 1.5 apart).

The decision is the one already taken for the threshold: these are per
fragment at every rate. What a Gouraud polygon interpolates is its light,
never whether the fragment is there. So the pixel road's statements are
one chain (`ShadeJob._alpha_chain`) that both roads run, the albedo pass
bends its normal the moment a step reads it and asks the lamps at the
fragment where a step reads them, and the corner road shows a catcher
black and a hole as the world, as the pixel road does.

    (A) the CPU device        every step, at every corner row, is the
                              Pixel rate's alpha plane to the bit; the
                              chain's order, statement by statement; what
                              the albedo pass costs, and when
    (B) the GPU device        refuses each of these materials by name
                              wherever its frame pass carries no such
                              term -- a Transparency Fresnel and a
                              Transparency Specular material under Screen
                              Door among them, which engaged and drew
                              another alpha (66 pixels, on 1.92 too)

Each test below fails on the tree before this change. Inside a test, a
check that held there already is a pin of what must not move and is
marked "(unchanged)" -- but for the rows of a sweep that were right by
their nature (the Pixel rate's own row; a combine whose integers hide the
difference).

    python -m halcyon.tests.test_r255_alpha_chain
"""
import inspect
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r252_console as C2
from . import test_r255_principled as P
from . import test_r255_alpha_threshold as T
from ..core import render as R
from ..core import scene as SC
from ..core import shading as SH
from ..core.nodeeval import ShadeContext
from ..core.settings import RenderSettings
from ..gpu import shade as GS

FAILS = []
TOL = P.TOL
CORNER = T.CORNER
PIXEL = (('the Pixel rate', 'PIXEL', 'NONE'),)
#: the rows whose colour is the plain product `light x albedo`
PLAIN = CORNER[:4]
#: a sample of the rows for the tests that sweep something else
SOME = CORNER[:2] + CORNER[4:6]
_kw = T._kw


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ------------------------------------------------------------------ graphs


def _edge_node(edge=0.1, opacity=1.0, power=None):
    """The demo Ball's Halcyon Shader with an Edge Opacity (and, when
    given, a Fresnel Power: the exponent of the blend, 3 by default)."""
    node = P._with(P._master('m'), Opacity=opacity)
    ins = list(node['inputs']) + [P._sk('Edge Opacity', 'VALUE', edge)]
    if power is not None:
        ins.append(P._sk('Fresnel Power', 'VALUE', power))
    return dict(node, inputs=ins)


def _edge(edge=0.1, opacity=1.0, power=None):
    return P._lone(_edge_node(edge, opacity, power))


_BI_SOCKETS = (
    ('Color', 'Diffuse Color', 'RGBA', [0.8, 0.3, 0.2, 1.0]),
    ('Intensity', 'Diffuse Level', 'VALUE', 0.8),
    ('Roughness', 'Roughness', 'VALUE', 0.5),
    ('Darkness', 'Darkness', 'VALUE', 1.0),
    ('Toon Size', 'Toon Size', 'VALUE', 0.5),
    ('Toon Smooth', 'Toon Smooth', 'VALUE', 0.1),
    ('Fresnel', 'BI Fresnel', 'VALUE', 0.1),
    ('Fresnel Factor', 'BI Fresnel Factor', 'VALUE', 0.5),
    ('Specular Color', 'Specular Color', 'RGBA', [1.0, 1.0, 1.0, 1.0]),
    ('Specular Intensity', 'Specular Level', 'VALUE', 0.5),
    ('Hardness', 'Glossiness', 'VALUE', 50.0),
    ('Refr', 'IOR', 'VALUE', 4.0),
    ('Slope', 'Slope', 'VALUE', 0.1),
    ('Spec Toon Size', 'Spec Toon Size', 'VALUE', 0.5),
    ('Spec Toon Smooth', 'Spec Toon Smooth', 'VALUE', 0.1),
    ('Emit', 'Emit', 'VALUE', 0.0),
    ('Ambient', 'Ambient', 'VALUE', 1.0),
    ('Translucency', 'Translucency', 'VALUE', 0.0),
    ('Alpha', 'Opacity', 'VALUE', 1.0),
    ('Transp Fresnel', 'Transp Fresnel', 'VALUE', 0.0),
    ('Transp Blend', 'Transp Blend', 'VALUE', 1.25),
    ('Transp Specular', 'Transp Specular', 'VALUE', 1.0),
    ('Ray IOR', 'Ray IOR', 'VALUE', 1.3),
    ('Filter', 'Filter', 'VALUE', 0.0),
    ('Mirror', 'Reflection', 'VALUE', 0.0),
    ('Mirror Color', 'Reflection Color', 'RGBA', [1.0, 1.0, 1.0, 1.0]),
    ('Mirror Fresnel', 'Mirror Fresnel', 'VALUE', 0.0),
    ('Mirror Blend', 'Mirror Blend', 'VALUE', 1.25),
    ('Normal', 'Normal', 'VECTOR', [0.0, 0.0, 0.0]),
    ('Bump Strength', 'Bump Strength', 'VALUE', 1.0),
    ('Bump Height', 'Bump Height', 'VALUE', 0.5),
)


def _bi_node(props=None, **vals):
    """A Blender Internal material node the way the exporter writes one:
    `vals` by socket identifier (underscores for spaces), `props` its
    panel switches. The Transparency panel is OFF unless `props` turns
    it on, as on the node."""
    want = {k.replace('_', ' '): v for k, v in vals.items()}
    missing = set(want) - {s[1] for s in _BI_SOCKETS}
    if missing:
        raise KeyError(f'no socket called {sorted(missing)}')
    ins = [{'name': name, 'identifier': ident, 'type': kind,
            'default': want.get(ident, default), 'link': None}
           for name, ident, kind, default in _BI_SOCKETS]
    p = {'diff_shader': 'LAMBERT', 'spec_shader': 'COOKTORR',
         'shadeless': False}
    p.update(props or {})
    return {'id': 'bi', 'bl_idname': 'HALCYON_BIMaterialNode', 'props': p,
            'inputs': ins, 'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}


def _bi(props=None, **vals):
    return P._lone(_bi_node(props, **vals))


def _linked_bi(ident):
    """A Blender Internal node, its Transparency panel on, whose socket
    `ident` is fed by a Value node (the dial itself left at 0)."""
    node = _bi_node(_GLASS, Transp_Specular=0.0)
    ins = [dict(sk, link=['val', 0]) if sk['identifier'] == ident else sk
           for sk in node['inputs']]
    return P._lone(dict(node, inputs=ins), P._VALUE)


#: the Transparency panel on, with Transparency Specular at 0 so that a
#: test of another dial does not ask the lamps for it
_GLASS = {'use_transparency': True}

_NOISE = {'id': 'n', 'bl_idname': 'ShaderNodeTexNoise',
          'props': {'noise_dimensions': '3D'},
          'inputs': [P._sk('Vector', 'VECTOR', [0, 0, 0]),
                     P._sk('Scale', 'VALUE', 14.0),
                     P._sk('Detail', 'VALUE', 3.0),
                     P._sk('Roughness', 'VALUE', 0.5),
                     P._sk('Distortion', 'VALUE', 0.0)],
          'outputs': [{'name': 'Fac', 'type': 'VALUE'},
                      {'name': 'Color', 'type': 'RGBA'}]}
_BUMP = {'id': 'bp', 'bl_idname': 'ShaderNodeBump', 'props': {},
         'inputs': [P._sk('Strength', 'VALUE', 1.0),
                    P._sk('Distance', 'VALUE', 1.0),
                    P._sk('Height', 'VALUE', 0.0, ['n', 0]),
                    P._sk('Normal', 'VECTOR', [0, 0, 0])],
         'outputs': [{'name': 'Normal', 'type': 'VECTOR'}]}
_DISP = {'id': 'd', 'bl_idname': 'ShaderNodeDisplacement',
         'props': {'space': 'OBJECT'},
         'inputs': [P._sk('Height', 'VALUE', 0.0, ['n', 0]),
                    P._sk('Midlevel', 'VALUE', 0.5),
                    P._sk('Scale', 'VALUE', 1.0),
                    P._sk('Normal', 'VECTOR', [0, 0, 0])],
         'outputs': [{'name': 'Displacement', 'type': 'VECTOR'}]}


def _bumped(node):
    """`node` with a Bump node (a noise for its height) on its Normal
    socket: a normal that differs from the interpolated one per pixel,
    and from a batch's neighbours (nodeeval.n_bump)."""
    ins = [dict(s, link=['bp', 0]) if s['name'] == 'Normal' else s
           for s in node['inputs']]
    if not any(s['name'] == 'Normal' for s in ins):
        ins.append(P._sk('Normal', 'VECTOR', [0, 0, 0], ['bp', 0]))
    return P._lone(dict(node, inputs=ins), _NOISE, _BUMP)


def _displaced(node):
    """`node` under a Material Output whose Displacement is linked: with
    the render's Displacement Scale above 0 the height bends the shading
    normal (render.bump_from_height)."""
    g = P._lone(node, _NOISE, _DISP)
    g['nodes']['out']['inputs'].append(
        P._sk('Displacement', 'VECTOR', [0, 0, 0], ['d', 0]))
    return g


def _console(props, edge=None, opacity=1.0):
    ins = [P._sk('Diffuse Color', 'RGBA', [0.85, 0.2, 0.15, 1.0]),
           P._sk('Opacity', 'VALUE', opacity)]
    if edge is not None:
        ins.append(P._sk('Edge Opacity', 'VALUE', edge))
    return C2.console_graph(props, ins)


# ------------------------------------------------------------------ frames


def _cpu(graph, prep=None, **kw):
    return P._render({1: graph}, 'CPU', prep=prep, **kw)[0]


def _pair(graph, prep=None, **kw):
    return P._pair(graph, prep=prep, **kw)


def _agrees(label, graph, prep=None, **kw):
    cpu, gpu, v = _pair(graph, prep=prep, **kw)
    d = float(np.abs(gpu - cpu).max())
    check(f'{label}: shades on the driver, the CPU\'s frame',
          v.get('engaged') is True and d <= TOL,
          f'engaged {v.get("engaged")}, {d:.2e} apart'
          + (f' ({str(v.get("why"))[:90]})' if v.get('why') else ''))
    return cpu, gpu


def _refuses(label, graph, token, prep=None, **kw):
    cpu, gpu, v = _pair(graph, prep=prep, **kw)
    why = str(v.get('why') or '')
    check(f'{label}: refused by name', v.get('engaged') is False
          and token in why, why[:150])
    check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))
    return cpu, gpu


def _ball_pixels():
    return T._ball_pixels()


def _layer_plans(graph, prep=None, **kw):
    """What each plan of one driver-road frame says of its transparent
    LAYERS: [(the material indices that have a layer pass, the planner's
    refusal or None), ...], one per plan."""
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            P._render({1: graph}, 'GPU', prep=prep, **kw)
            plans = list(GS._PLAN_CACHE.values())
        finally:
            GS._PLAN_CACHE.clear()
    out = []
    for plan in plans:
        info = plan[2] or {}
        out.append((sorted(int(e[0]) for e in (info.get('__layers') or ())),
                    info.get('__layers_why')))
    return out


def _pixel_road(graph, prep=None, **kw):
    """The CPU frame with EVERY material sent down the pixel road,
    whatever its shading model says of its rate (the dispatch asks
    combine.rate_for_model first): what the pixel road answers for a
    material that never takes it. The reference for a step that reads
    the lamps, whose highlight is the model's own -- a Gouraud material
    and a console combine have no Pixel rate to be compared with."""
    real = R.CB.rate_for_model
    R.CB.rate_for_model = lambda model, st, mat=None: 'PIXEL'
    try:
        return _cpu(graph, prep, **kw)
    finally:
        R.CB.rate_for_model = real


def _same_plane(label, img, ref):
    """The whole frame's alpha plane, to the bit."""
    d = int((img[..., 3] != ref[..., 3]).sum())
    return check(f'{label}: the pixel rate\'s alpha plane, bit for bit',
                 d == 0, f'{d} pixels differ')


def _object_alpha(sc, _st):
    """Every object a colour whose alpha is 0.4 (Object Color reads it)."""
    for o in sc.objects:
        o.color = (0.5, 0.9, 0.7, 0.4)


def _hole(sc, _st):
    sc.materials[1].blend_mode = 'ENV_HOLE'


def _lamp_calls(graph, prep=None, **kw):
    """The batches of one CPU frame in which the ALBEDO pass asked the
    lamps: [fragments, ...] (render.light_surface is the one door)."""
    real = R.light_surface
    calls = []

    def spy(surf, model, ctx, *a, **k):
        if getattr(getattr(ctx, 'job', None), 'rate_mode', None) == 'ALBEDO':
            calls.append(int(ctx.n))
        return real(surf, model, ctx, *a, **k)

    R.light_surface = spy
    try:
        img = _cpu(graph, prep, **kw)
    finally:
        R.light_surface = real
    return calls, img


# ------------------------------------------------------- (A) the CPU device


def test_a1_edge_opacity_at_every_rate():
    """Edge Opacity blends the alpha toward its value at the silhouette,
    after the threshold and before the law. Under Screen Door that
    decides which pixels of the rim are kept; the corner road kept the
    stipple's share of the plain Opacity on every one."""
    ball = _ball_pixels()
    n = int(ball.sum())
    planes = {}
    for opacity in (1.0, 0.6):
        g = _edge(0.1, opacity)
        pix = _cpu(g, **_kw())
        planes[opacity] = pix
        solid = _cpu(_edge(1.0, opacity), **_kw())
        rim = pix[..., 3] != solid[..., 3]
        check(f'Opacity {opacity}: the pixel rate drops pixels of the rim '
              'the stipple of the Opacity alone keeps (unchanged)',
              int(rim.sum()) > 3 and not rim[~ball].any(),
              f'{int(rim.sum())} of {n}')
        for label, rate, model in CORNER:
            img = _cpu(g, **_kw(rate, model))
            free = _cpu(_edge(1.0, opacity), **_kw(rate, model))
            _same_plane(f'{label}, Opacity {opacity}', img, pix)
            if model not in T.DECALS:
                # the blend is the alpha's: nothing else reads it
                check(f'{label}, Opacity {opacity}: ... and the colour is '
                      'the colour without it (unchanged)',
                      np.array_equal(img[..., :3], free[..., :3]))
    # a Console Emulation Shader carries the socket too, and never
    # shades at the pixel rate: its alpha is the Halcyon Shader's there
    for props in ({'console': 'PS1'}, {'console': 'DS'}):
        img = _cpu(_console(props, edge=0.1), **_kw())
        _same_plane(f'a Console Emulation Shader ({props["console"]}) with '
                    'an Edge Opacity', img, planes[1.0])
    # the opaque pass of the blended modes: a material nothing flagged
    # see-through writes its alpha to the frame
    for mode in ('SORTED', 'ABUFFER'):
        pix = _cpu(_edge(0.1), **_kw(transparency=mode))
        a = pix[..., 3][ball]
        check(f'{mode}, the pixel rate: the opaque pass writes the blended '
              'alpha (unchanged)', float(a.min()) < 0.9 < float(a.max()),
              f'{float(a.min()):.3f} to {float(a.max()):.3f}')
        for label, rate, model in SOME:
            _same_plane(f'{mode}, {label}',
                        _cpu(_edge(0.1), **_kw(rate, model,
                                               transparency=mode)), pix)
    # Transparency None forces the alpha after the blend, at every rate
    for label, rate, model in PIXEL + SOME:
        a = _cpu(_edge(0.1), **_kw(rate, model, transparency='NONE'))
        b = _cpu(_edge(1.0), **_kw(rate, model, transparency='NONE'))
        check(f'Transparency None, {label}: Edge Opacity moves nothing '
              '(unchanged)', np.array_equal(a, b)
              and bool(a[..., 3][ball].all()))
    # ... and an Edge Opacity of 1 is no blend: the frame is the frame of
    # a material without the socket
    for label, rate, model in PIXEL + SOME:
        a = _cpu(_edge(1.0, 0.6), **_kw(rate, model))
        b = _cpu(T._ball(0.6), **_kw(rate, model))
        check(f'{label}: Edge Opacity 1 is the material without one '
              '(unchanged)', np.array_equal(a, b))


def test_a2_the_blend_and_the_fresnel_read_the_bent_normal():
    """Both read `N . V` of the normal the lamps are given: the graph's
    own (a Bump node, a normal map), the face's under Normal Source:
    Face, the one a linked Displacement bends. The albedo pass returned
    before any of that was applied; it bends its normal the moment a
    step reads it. Held in the opaque pass of Sorted Blend, where the
    frame's alpha is the chain's own number on every pixel of the Ball:
    a normal that is another one is another alpha on all of them (under
    Screen Door the stipple hides most such moves)."""
    ball = _ball_pixels()
    mode = dict(transparency='SORTED')
    for which, node in (
            ('Edge Opacity', _edge_node(0.1)),
            ('Transparency Fresnel',
             _bi_node(_GLASS, Transp_Fresnel=2.0, Transp_Specular=0.0))):
        smooth = _cpu(P._lone(node), **_kw(**mode))
        for what, extra, graph in (
                ('Normal Source: Face', dict(normal_source='FACE'),
                 P._lone(node)),
                ('a Bump node on the Normal socket', {}, _bumped(node)),
                ('a linked Displacement', dict(displacement_scale=1.0),
                 _displaced(node))):
            pix = _cpu(graph, **_kw(**mode, **extra))
            moved = int((pix[..., 3] != smooth[..., 3])[ball].sum())
            check(f'{which}, {what}: the pixel rate\'s alpha is another '
                  'one than under the interpolated normal (unchanged)',
                  moved > 100, f'{moved} of {int(ball.sum())} pixels')
            for label, rate, model in SOME[:3]:
                _same_plane(f'{which}, {what}, {label}',
                            _cpu(graph, **_kw(rate, model, **mode, **extra)),
                            pix)


def test_a3_transparency_fresnel_at_every_rate():
    """The Blender Internal node's Transparency Fresnel REPLACES the
    alpha: the Ball is see-through where it faces the camera and solid
    at its rim, whatever the Alpha slider says. The corner road stippled
    the slider."""
    ball = _ball_pixels()
    n = int(ball.sum())
    g = _bi(_GLASS, Transp_Fresnel=2.0, Transp_Specular=0.0)
    off = _bi(_GLASS, Transp_Specular=0.0)
    pix = _cpu(g, **_kw())
    kept = int((pix[..., 3][ball] > 0.5).sum())
    check('the pixel rate stipples the Fresnel alpha: part of the Ball '
          '(unchanged)', 30 < kept < n - 30, f'{kept} of {n} kept')
    for label, rate, model in CORNER:
        _same_plane(f'Transparency Fresnel 2, {label}',
                    _cpu(g, **_kw(rate, model)), pix)
    # the threshold tests the alpha the Fresnel left, not the slider
    cut = _cpu(g, **_kw(thr=0.5))
    check('under an Alpha Threshold of 0.5 the pixel rate cuts the facing '
          'part, where the Fresnel alpha is low (unchanged)',
          0 < int((cut[..., 3][ball] > 0.5).sum()) < kept,
          f'{int((cut[..., 3][ball] > 0.5).sum())} of {n} kept')
    for label, rate, model in SOME:
        _same_plane(f'Transparency Fresnel under a threshold, {label}',
                    _cpu(g, **_kw(rate, model, 0.5)), cut)
    for mode in ('SORTED', 'ABUFFER'):
        pm = _cpu(g, **_kw(transparency=mode))
        for label, rate, model in SOME[:2]:
            _same_plane(f'{mode}, Transparency Fresnel, {label}',
                        _cpu(g, **_kw(rate, model, transparency=mode)), pm)
    # a Fresnel of 0 is the slider, and the panel off is opaque
    for label, rate, model in PIXEL + SOME[:2]:
        a = _cpu(off, **_kw(rate, model))
        b = _cpu(_bi(Transp_Fresnel=2.0), **_kw(rate, model))
        check(f'{label}: the Transparency panel off, the Fresnel dial does '
              'nothing (unchanged)', np.array_equal(a, b)
              and bool(a[..., 3][ball].all()))


def test_a4_transparency_specular_at_every_rate():
    """Transparency Specular turns the highlight opaque: `alpha = (1 -
    t) alpha + t`, t the lamps' specular at the fragment times the dial.
    Per fragment means the lamps are asked AT the fragment: what the
    corner road interpolates is the light it shows, and this is whether
    the fragment is there. The highlight is the shading model's own, so
    each row is held to the pixel road under ITS model (`_pixel_road`):
    at the Vertex and Face rates that is the Pixel rate's frame; a
    Gouraud material or a console combine has no Pixel rate, and its
    lobe is another one."""
    ball = _ball_pixels()
    wide = dict(Opacity=0.3, Specular_Level=2.0, Glossiness=12.0)
    g = _bi(_GLASS, Transp_Specular=1.0, **wide)
    off = _bi(_GLASS, Transp_Specular=0.0, **wide)
    pix = _cpu(g, **_kw())
    flat = _cpu(off, **_kw())
    more = int((pix[..., 3][ball] > 0.5).sum()) \
        - int((flat[..., 3][ball] > 0.5).sum())
    check('the pixel rate keeps more of the Ball inside its highlight '
          '(unchanged)', more > 10, f'{more} pixels more than without')
    for label, rate, model in CORNER:
        ref = _pixel_road(g, **_kw(rate, model))
        if model == 'NONE':
            check(f'{label}: the pixel road under the material\'s own '
                  'model is the Pixel rate (unchanged)',
                  np.array_equal(ref[..., 3], pix[..., 3]))
        else:
            lit = int((ref[..., 3][ball] > 0.5).sum()) \
                - int((_pixel_road(off, **_kw(rate, model))[..., 3][ball]
                       > 0.5).sum())
            check(f'{label}: its own highlight turns pixels opaque on the '
                  'pixel road too (unchanged)', lit > 3,
                  f'{lit} pixels more than without')
        _same_plane(f'Transparency Specular at Alpha 0.3, {label}',
                    _cpu(g, **_kw(rate, model)), ref)
    # ... on top of the Fresnel's alpha, where there is one
    both = _bi(_GLASS, Transp_Fresnel=2.0, Transp_Specular=1.0,
               Specular_Level=2.0, Glossiness=12.0)
    pb = _cpu(both, **_kw())
    fres = _cpu(_bi(_GLASS, Transp_Fresnel=2.0, Transp_Specular=0.0,
                    Specular_Level=2.0, Glossiness=12.0), **_kw())
    check('with a Transparency Fresnel under it, the highlight still '
          'turns pixels opaque at the pixel rate (unchanged)',
          int((pb[..., 3] != fres[..., 3]).sum()) > 5,
          f'{int((pb[..., 3] != fres[..., 3]).sum())} pixels')
    for label, rate, model in SOME:
        _same_plane(f'Transparency Fresnel and Specular, {label}',
                    _cpu(both, **_kw(rate, model)),
                    _pixel_road(both, **_kw(rate, model)))
    for mode in ('SORTED', 'ABUFFER'):
        pm = _cpu(g, **_kw(transparency=mode))
        for label, rate, model in SOME[:2]:
            _same_plane(f'{mode}, Transparency Specular, {label}',
                        _cpu(g, **_kw(rate, model, transparency=mode)), pm)
    # the lamps the albedo pass asks are given the normal the pixel
    # road's are: a highlight on the faces' own normals is another one
    # (held in the opaque pass of Sorted Blend: the alpha as a number)
    face = dict(transparency='SORTED', normal_source='FACE')
    pf = _cpu(g, **_kw(**face))
    ps = _cpu(g, **_kw(transparency='SORTED'))
    check('Normal Source: Face: the pixel rate\'s highlight alpha is '
          'another one (unchanged)',
          int((pf[..., 3] != ps[..., 3])[ball].sum()) > 50,
          f'{int((pf[..., 3] != ps[..., 3])[ball].sum())} pixels')
    for label, rate, model in SOME[:2]:
        _same_plane(f'Transparency Specular, Normal Source: Face, {label}',
                    _cpu(g, **_kw(rate, model, **face)), pf)


def test_a5_shadows_only_at_every_rate():
    """The catcher renders black at the mean of its lamps' shadow: its
    alpha is the only picture it has, in every transparency mode (it is
    written after the law, so Transparency None does not force it). The
    corner road drew an opaque black object. The shadow is the
    fragment's own: two triangles of floor would otherwise catch what
    their four corners see."""
    ball = _ball_pixels()
    n = int(ball.sum())
    g = _bi({'shadow_only': True})
    for mode in ('STIPPLE', 'NONE', 'SORTED'):
        pix = _cpu(g, **_kw(transparency=mode))
        a = pix[..., 3][ball]
        check(f'{mode}, the pixel rate: black, its alpha the shadow on it '
              '(unchanged)', not pix[..., :3][ball].any()
              and int((a > 0).sum()) > 5 and int((a < 0.5).sum()) > 60,
              f'alpha {float(a.min()):.2f} to {float(a.max()):.2f}, mean '
              f'{float(a.mean()):.3f}')
        for label, rate, model in (CORNER if mode == 'STIPPLE' else SOME):
            img = _cpu(g, **_kw(rate, model, transparency=mode))
            _same_plane(f'{mode}, Shadows Only, {label}', img, pix)
            check(f'{mode}, Shadows Only, {label}: ... and the Ball is the '
                  'pixel rate\'s, colour and alpha', np.array_equal(
                      img[ball], pix[ball]),
                  f'{float(np.abs(img[ball] - pix[ball]).max()):.3g} apart')
    # black under EVERY combine: the Saturn's add, the carried highlight
    # of the PS2 and the DS, the Mega Drive's ramp and the decals each
    # made something of a light of zero (up to 1.0 on the Ball)
    pix = _cpu(g, **_kw())
    for model in ('SATURN_ADD', 'PS2_HIGHLIGHT', 'D3D_SEPARATE_SPEC',
                  'DS_HIGHLIGHT', 'MEGA_DRIVE_SH', 'DECAL_ALPHA',
                  'ADD8_COMBINE', 'THREEDO_PIXC'):
        img = _cpu(g, **_kw('VERTEX', model))
        check(f'an overridden {model}: the catcher is black, the pixel '
              'rate\'s alpha', not img[..., :3][ball].any()
              and np.array_equal(img[..., 3], pix[..., 3]),
              f'rgb up to {float(img[..., :3][ball].max()):.3f}')
    # a catcher behind the Transparency panel: its Alpha scales the catch
    half = _bi({'shadow_only': True, 'use_transparency': True},
               Opacity=0.5, Transp_Specular=0.0)
    ph = _cpu(half, **_kw())
    check('at Alpha 0.5 the pixel rate\'s catch is half (unchanged)',
          np.allclose(ph[..., 3][ball], 0.5 * pix[..., 3][ball], atol=1e-6)
          and float(pix[..., 3][ball].max()) > 0.9)
    for label, rate, model in SOME[:2]:
        _same_plane(f'a catcher at Alpha 0.5, {label}',
                    _cpu(half, **_kw(rate, model)), ph)
    check('(the Ball is the whole object in these counts)', n > 100)


def test_a6_cast_only_at_every_rate():
    """Cast Only: invisible to the camera, in every mode, while shadow
    maps and rays keep seeing the geometry. The corner road drew it."""
    ball = _ball_pixels()
    g = _bi({'shadow_cast_only': True})
    for mode in ('STIPPLE', 'NONE', 'SORTED', 'ABUFFER'):
        pix = _cpu(g, **_kw(transparency=mode))
        check(f'{mode}, the pixel rate: no alpha on the Ball (unchanged)',
              not pix[..., 3][ball].any())
        for label, rate, model in (CORNER if mode == 'STIPPLE' else SOME):
            _same_plane(f'{mode}, Cast Only, {label}',
                        _cpu(g, **_kw(rate, model, transparency=mode)), pix)


def test_a7_object_colour_alpha_at_every_rate():
    """Found beside the four: the Blender Internal node's Object Color
    multiplies the material's alpha by the object's, under its
    Transparency panel, at the very end of the chain (after the law: a
    kept pixel carries the object's alpha, in every mode). The corner
    road gave the colour to its corners and dropped the alpha."""
    ball = _ball_pixels()
    g = _bi({'use_transparency': True, 'use_obcolor': True},
            Transp_Specular=0.0)
    for mode in ('STIPPLE', 'NONE'):
        pix = _cpu(g, _object_alpha, **_kw(transparency=mode))
        check(f'{mode}, the pixel rate: the object\'s alpha of 0.4 on the '
              'Ball (unchanged)',
              bool(np.all(np.abs(pix[..., 3][ball] - 0.4) < 1e-6)))
        for label, rate, model in (CORNER if mode == 'STIPPLE' else SOME):
            _same_plane(f'{mode}, Object Color, {label}',
                        _cpu(g, _object_alpha,
                             **_kw(rate, model, transparency=mode)), pix)
    # without the Transparency panel the colour alone is the object's
    solid = _bi({'use_obcolor': True})
    for label, rate, model in PIXEL + SOME[:2]:
        a = _cpu(solid, _object_alpha, **_kw(rate, model))
        check(f'{label}: Object Color without Transparency leaves the '
              'alpha at 1 (unchanged)', bool(np.all(a[..., 3][ball] == 1.0)),
              f'{float(a[..., 3][ball].min()):.3f} to '
              f'{float(a[..., 3][ball].max()):.3f}')
    # Blender Internal skips the modulation for a material whose scatter
    # tree is built (sss_pass_done), and with the scene's SSS switched
    # off: the albedo pass asks the same two questions
    wax = _bi(dict(use_transparency=True, use_obcolor=True, sss_enable=True,
                   sss_scale=0.5, sss_radius=[0.4, 0.2, 0.1],
                   sss_color=[0.9, 0.5, 0.3], sss_ior=1.3, sss_error=0.05,
                   sss_colfac=1.0, sss_texfac=0.0, sss_front=1.0,
                   sss_back=1.0), Transp_Specular=0.0)
    for what, extra in (('its scatter tree built', {}),
                        ('the scene\'s SSS off', dict(sss=False))):
        pix = _cpu(wax, _object_alpha, **_kw(**extra))
        check(f'a subsurface material, {what}: the pixel rate leaves the '
              'alpha (unchanged)', bool(np.all(pix[..., 3][ball] == 1.0)))
        for label, rate, model in SOME[:2]:
            _same_plane(f'a subsurface material, {what}, {label} '
                        '(unchanged)',
                        _cpu(wax, _object_alpha, **_kw(rate, model, **extra)),
                        pix)


def test_a8_an_env_hole_at_every_rate():
    """Found beside the four: an Env hole shows the world along the view
    ray at alpha 0, after every alpha law, per fragment. The corner road
    multiplied its albedo by the sky its CORNERS saw and kept the
    albedo pass's alpha: a lit-looking solid, 152 pixels of another
    colour (up to 1.5 apart) and of alpha 1."""
    ball = _ball_pixels()
    g = P._lone(P._master('m'))
    for mode in ('STIPPLE', 'NONE', 'SORTED'):
        pix = _cpu(g, _hole, **_kw(transparency=mode))
        lit = _cpu(g, **_kw(transparency=mode))
        check(f'{mode}, the pixel rate: the world\'s colour at alpha 0 '
              '(unchanged)', not pix[..., 3][ball].any()
              and float(np.abs(pix - lit)[..., :3][ball].max()) > 0.2)
        for label, rate, model in (CORNER if mode == 'STIPPLE' else SOME):
            img = _cpu(g, _hole, **_kw(rate, model, transparency=mode))
            check(f'{mode}, an Env hole, {label}: the pixel rate\'s Ball, '
                  'colour and alpha, bit for bit',
                  np.array_equal(img[ball], pix[ball]),
                  f'{float(np.abs(img[ball] - pix[ball]).max()):.3g} apart, '
                  f'alpha on {int((img[..., 3][ball] > 0).sum())} pixels')
            _same_plane(f'{mode}, an Env hole, {label}', img, pix)
    # the Super FX plot reads an albedo at each face's centre, where
    # there is no pixel to finish: the hole is still the pixels' own
    plot = dict(palette_mode='SUPERFX16')
    pix = _cpu(g, _hole, **_kw(**plot))
    img = _cpu(g, _hole, **_kw('FACE', 'SUPERFX_PLOT', **plot))
    check('an Env hole under the Super FX plot: the pixel rate\'s Ball, '
          'colour and alpha', np.array_equal(img[ball], pix[ball])
          and not img[..., 3][ball].any(),
          f'{float(np.abs(img[ball] - pix[ball]).max()):.3g} apart')


# ----------------------------------------- the chain, statement by statement


def _fragments(n, st, facing=1.0, px=None):
    """(job, surf, ctx) of `n` made-up fragments whose normal makes the
    cosine `facing` with the eye: enough of a ShadeJob for the chain."""
    job = R.ShadeJob.__new__(R.ShadeJob)
    job.settings = st
    surf = SH.Surface(n)
    ctx = ShadeContext(n)
    f = np.broadcast_to(np.asarray(facing, np.float32), (n,))
    ctx.N = np.stack([np.sqrt(1.0 - f * f), np.zeros(n, np.float32), f],
                     axis=1).astype(np.float32)
    ctx.I = np.tile(np.array([0.0, 0.0, -1.0], np.float32), (n, 1))
    ctx.is_camera_ray = True
    if px is not None:
        ctx.px = np.asarray(px, np.int64)
        ctx.py = np.zeros(n, np.int64)
    return job, surf, ctx


def _settings(**kw):
    st = RenderSettings()
    st.transparency = 'SORTED'
    st.alpha_threshold = 0.0
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def test_a9_the_chain_statement_by_statement():
    """`ShadeJob._alpha_chain` is the pixel road's statements, in the
    pixel road's order, with the corner road's alpha levels between the
    cutoff and the Edge blend. Each line below holds one statement to
    its place: a chain that swapped two of them answers another number
    here."""
    f32 = np.float32
    # the Fresnel REPLACES the slider (0.25 where the surface faces the
    # eye at Fresnel 2, Blend 1.25), and the cutoff tests what it left
    job, surf, ctx = _fragments(2, _settings(), facing=[1.0, 0.0])
    surf.opacity[:] = 0.9
    surf.bi_transp_fresnel[:] = 2.0
    a, only = job._alpha_chain(surf, ctx, job.settings)
    check('the Fresnel replaces the alpha: 0.25 facing the eye, 1 at the '
          'rim', np.allclose(a, [0.25, 1.0], atol=1e-6) and only is None,
          str(np.asarray(a).tolist()))
    job.settings.alpha_threshold = 0.5
    a, _ = job._alpha_chain(surf, ctx, job.settings)
    check('... and the cutoff tests the Fresnel\'s alpha, not the slider',
          np.asarray(a).tolist() == [0.0, 1.0], str(np.asarray(a).tolist()))
    # the highlight: on top of the Fresnel, under the cutoff
    job, surf, ctx = _fragments(2, _settings(alpha_threshold=0.5))
    surf.opacity[:] = [0.2, 0.2]
    surf.bi_spectra[:] = 1.0
    extras = {'spec_acc': np.array([[0.5, 0.1, 0.0], [0.1, 0.0, 0.0]], f32)}
    a, _ = job._alpha_chain(surf, ctx, job.settings, extras)
    check('Transparency Specular: (1 - t) alpha + t of the strongest '
          'channel, then the cutoff', np.allclose(a, [0.6, 0.0], atol=1e-6),
          str(np.asarray(a).tolist()))
    a, _ = job._alpha_chain(surf, ctx, job.settings, None)
    check('... and without the lamps\' word there is no such step',
          np.asarray(a).tolist() == [0.0, 0.0])
    # ... on top of what the Fresnel left, not under it
    job, surf, ctx = _fragments(1, _settings(), facing=1.0)
    surf.bi_transp_fresnel[:] = 2.0
    surf.bi_spectra[:] = 1.0
    a, _ = job._alpha_chain(surf, ctx, job.settings,
                            {'spec_acc': np.array([[0.5, 0.0, 0.0]], f32)})
    check('the highlight turns the Fresnel\'s alpha opaque: half way from '
          '0.25 to 1', np.allclose(a, [0.625], atol=1e-6),
          str(np.asarray(a).tolist()))
    surf.bi_spectra[:] = 0.5
    a, _ = job._alpha_chain(surf, ctx, job.settings,
                            {'spec_acc': np.array([[0.5, 0.2, 0.9]], f32)})
    check('... by the dial times the strongest channel (0.5 x 0.9)',
          np.allclose(a, [0.55 * 0.25 + 0.45], atol=1e-6),
          str(np.asarray(a).tolist()))
    # the levels: after the cutoff, before the Edge blend, and only on
    # the road that asks for them
    job, surf, ctx = _fragments(3, _settings(alpha_threshold=0.5),
                                facing=0.5)
    surf.opacity[:] = [0.49, 0.512, 0.512]
    surf.alpha_steps[:] = 32.0
    a, _ = job._alpha_chain(surf, ctx, job.settings, levels=True)
    check('the alpha levels step what the cutoff kept: 0.49 is cut though '
          'its step is 0.5, 0.512 steps down to it',
          np.asarray(a).tolist() == [0.0, 0.5, 0.5],
          str(np.asarray(a).tolist()))
    a, _ = job._alpha_chain(surf, ctx, job.settings)
    check('... and the pixel road has none', np.allclose(
        a, [0.0, 0.512, 0.512], atol=1e-7), str(np.asarray(a).tolist()))
    job.settings.alpha_threshold = 0.0
    surf.edge_opacity[:] = 0.2
    surf.fresnel_power[:] = 1.0
    a, _ = job._alpha_chain(surf, ctx, job.settings, levels=True)
    want = f32(0.5) * f32(0.5) + f32(0.2) * f32(0.5)
    check('the Edge blend comes after the levels, and is not stepped: '
          '0.5 (1 - t) + 0.2 t at t 0.5 is 0.35, on no step of 32',
          np.allclose(a, want, atol=1e-7)
          and abs(float(want) * 32 - round(float(want) * 32)) > 0.1,
          f'{np.asarray(a).tolist()} against {float(want)}')
    # the blend's weight is (1 - N.V) to the Fresnel Power: an eighth at
    # 60 degrees under the default power of 3, a half under a power of 1
    job, surf, ctx = _fragments(2, _settings(), facing=0.5)
    surf.opacity[:] = 0.9
    surf.edge_opacity[:] = 0.1
    surf.fresnel_power[:] = [3.0, 1.0]
    a, _ = job._alpha_chain(surf, ctx, job.settings)
    check('the Edge blend\'s weight is (1 - N.V) to the Fresnel Power',
          np.allclose(a, [0.9 * 0.875 + 0.1 * 0.125, 0.9 * 0.5 + 0.1 * 0.5],
                      atol=1e-6), str(np.asarray(a).tolist()))
    # the Edge blend comes after the cutoff: a cut surface keeps its rim
    job, surf, ctx = _fragments(2, _settings(alpha_threshold=0.5),
                                facing=[1.0, 0.0])
    surf.opacity[:] = 0.3
    surf.edge_opacity[:] = 0.9
    a, _ = job._alpha_chain(surf, ctx, job.settings)
    check('the Edge blend comes after the cutoff: no alpha facing the eye, '
          'the Edge Opacity at the rim', np.allclose(a, [0.0, 0.9],
                                                     atol=1e-6),
          str(np.asarray(a).tolist()))
    # the law after the blend: Alpha Clip punches what the blend left
    job, surf, ctx = _fragments(2, _settings(), facing=[1.0, 0.0])
    surf.opacity[:] = 0.3
    surf.edge_opacity[:] = 0.9
    surf.alpha_clip[:] = 0.5
    a, _ = job._alpha_chain(surf, ctx, job.settings)
    check('the law comes after the blend: Alpha Clip at 0.5 punches 0.3 '
          'out and the rim\'s 0.9 solid',
          np.asarray(a).tolist() == [0.0, 1.0], str(np.asarray(a).tolist()))
    # the catcher: after the law (Transparency None does not force it),
    # its alpha the slider times the mean shadow
    job, surf, ctx = _fragments(3, _settings(transparency='NONE'))
    surf.opacity[:] = [1.0, 0.5, 1.0]
    surf.shadows_only[:] = [1.0, 1.0, 0.0]
    extras = {'only_shadow': (np.array([1.0, 1.0, 1.0], f32), 2.0)}
    a, only = job._alpha_chain(surf, ctx, job.settings, extras)
    check('Shadows Only: the slider times the mean of the lamps\' shadow, '
          'after the law, for the catcher\'s fragments alone',
          np.allclose(a, [0.5, 0.25, 1.0], atol=1e-7)
          and np.asarray(only).tolist() == [True, True, False],
          f'{np.asarray(a).tolist()}, {only}')
    a, only = job._alpha_chain(surf, ctx, job.settings, {})
    check('... no lamp that shadows, no catch: the law\'s alpha stands',
          np.asarray(a).tolist() == [1.0, 1.0, 1.0] and only is None)
    extras = {'only_shadow': (np.zeros(3, f32), 0.0)}
    a, _ = job._alpha_chain(surf, ctx, job.settings, extras)
    check('... and with lamps that cast none the catcher has no alpha',
          np.asarray(a).tolist() == [0.0, 0.0, 1.0],
          str(np.asarray(a).tolist()))
    # Cast Only: after the catcher, for the camera alone
    surf.cast_only[:] = [1.0, 0.0, 0.0]
    extras = {'only_shadow': (np.array([1.0, 1.0, 1.0], f32), 2.0)}
    a, _ = job._alpha_chain(surf, ctx, job.settings, extras)
    check('Cast Only: no alpha for the camera, the catcher\'s catch '
          'included', np.allclose(a, [0.0, 0.25, 1.0], atol=1e-7),
          str(np.asarray(a).tolist()))
    ctx.is_camera_ray = False
    a, _ = job._alpha_chain(surf, ctx, job.settings, extras)
    check('... and a ray that is not the camera\'s still sees it',
          np.allclose(a, [0.5, 0.25, 1.0], atol=1e-7),
          str(np.asarray(a).tolist()))
    # a discard is the last word
    ctx.is_camera_ray = True
    a, _ = job._alpha_chain(surf, ctx, job.settings, extras,
                            discard=np.array([False, True, True]))
    check('a discarded fragment has no alpha, whatever came before',
          np.asarray(a).tolist() == [0.0, 0.0, 0.0],
          str(np.asarray(a).tolist()))
    # the stipple is the law's, on the alpha the blend left: 0.9 blended
    # half way to an Edge Opacity of 0 is 0.45, kept or dropped against
    # the ordered map -- a law that ran before the blend would hand back
    # a fraction
    from ..core.dither import threshold_map
    job, surf, ctx = _fragments(4, _settings(transparency='STIPPLE'),
                                facing=0.5, px=[0, 1, 2, 3])
    surf.opacity[:] = 0.9
    surf.edge_opacity[:] = 0.0
    surf.fresnel_power[:] = 1.0
    a, _ = job._alpha_chain(surf, ctx, job.settings)
    row = np.asarray(threshold_map('BAYER4', 64, 64), f32)[0, :4]
    want = (f32(0.9) * f32(0.5) > row).astype(f32)
    check('Screen Door compares what the blend left, pixel by pixel',
          np.asarray(a).tolist() == want.tolist()
          and 0.0 < float(want.mean()) < 1.0,
          f'{np.asarray(a).tolist()} against {want.tolist()}')


def test_a10_one_chain_for_every_road():
    """The statements stand once. `shade_batch` held the pixel road's
    chain inline and a shorter copy of it in its ALBEDO branch, and the
    copy fell behind twice (the law in R253, the cutoff in R255) before
    this. Both roads call the chain now, and neither holds a statement
    of it."""
    batch = inspect.getsource(R.ShadeJob.shade_batch)
    chain = inspect.getsource(R.ShadeJob._alpha_chain)
    calls = batch.count('self._alpha_chain(')
    albedo = batch[batch.index("rate_mode == 'ALBEDO'"):
                   batch.index("rate_mode == 'LIGHT'")]
    pixel = batch[batch.index("rate_mode == 'LIGHT'"):]
    check('shade_batch runs the chain twice: its albedo pass with the '
          'alpha levels, its pixel road without',
          calls == 2 and albedo.count('self._alpha_chain(') == 1
          and 'levels=True' in albedo
          and pixel.count('self._alpha_chain(') == 1
          and 'levels=True' not in pixel, f'{calls} call(s)')
    for token, what in (('self._alpha_cutoff(', 'the cutoff'),
                        ('self._alpha_law(', 'the law'),
                        ('surf.bi_transp_fresnel != 0.0', 'the Fresnel'),
                        ('surf.edge_opacity', 'the Edge blend'),
                        ('surf.alpha_steps', 'the alpha levels'),
                        ('surf.cast_only', 'Cast Only'),
                        ("'only_shadow' in extras", 'the catcher'),
                        ("'spec_acc' in extras", 'the highlight')):
        check(f'{what}: a statement of the chain, and of nothing else in '
              'shade_batch', token in chain and token not in batch)
    order = [chain.find(t) for t in (
        'np.clip(surf.opacity', 'surf.bi_transp_fresnel != 0.0',
        "'spec_acc' in extras", 'self._alpha_cutoff(', 'surf.alpha_steps',
        'surf.edge_opacity', 'self._alpha_law(', "'only_shadow' in extras",
        'surf.cast_only', 'discard is not None')]
    check('the chain\'s order: clamp, Fresnel, highlight, cutoff, levels, '
          'Edge blend, law, catcher, Cast Only, discard',
          all(o > 0 for o in order) and order == sorted(order), str(order))
    # the albedo pass asks the lamps through the door the pixel road
    # uses, and bends its normal with the pixel road's statement
    check('one statement bends the normal for both roads',
          batch.count('self._bend(') == 2 and 'M.normalize(nrm)' not in batch
          and 'M.normalize(nrm)' in inspect.getsource(R.ShadeJob._bend))
    check('one door to the lamps for both roads',
          batch.count('self._lit(') == 2 and 'light_surface(' not in batch
          and 'light_surface(' in inspect.getsource(R.ShadeJob._lit))


def test_a11_what_the_albedo_pass_costs_and_when():
    """Asking the lamps per pixel is what the pixel rate costs, so the
    albedo pass asks them only where a step would read the answer: the
    catcher always; the highlight where an alpha below 1 could be turned
    opaque by it and the law does not force the result. A Blender
    Internal node's Transparency Specular is 1 by default: an opaque
    material with the panel on must not light itself twice."""
    ball = _ball_pixels()
    n = int(ball.sum())
    glass = dict(Specular_Level=2.0, Glossiness=12.0)
    for what, graph, kw, asked in (
            ('a catcher', _bi({'shadow_only': True}), _kw('VERTEX'), True),
            ('a catcher under Transparency None',
             _bi({'shadow_only': True}),
             _kw('VERTEX', transparency='NONE'), True),
            ('Transparency Specular at Alpha 0.3',
             _bi(_GLASS, Opacity=0.3, **glass), _kw('VERTEX'), True),
            ('Transparency Specular over a Transparency Fresnel',
             _bi(_GLASS, Transp_Fresnel=2.0, **glass), _kw('FACE'), True),
            ('Transparency Specular at Alpha 1',
             _bi(_GLASS, **glass), _kw('VERTEX'), False),
            ('Transparency Specular at Alpha 0.3 under Transparency None',
             _bi(_GLASS, Opacity=0.3, **glass),
             _kw('VERTEX', transparency='NONE'), False),
            ('Transparency Specular at 0',
             _bi(_GLASS, Opacity=0.3, Transp_Specular=0.0, **glass),
             _kw('VERTEX'), False),
            ('an Edge Opacity', _edge(0.1), _kw('VERTEX'), False),
            ('a Transparency Fresnel alone',
             _bi(_GLASS, Transp_Fresnel=2.0, Transp_Specular=0.0),
             _kw('VERTEX'), False),
            ('Cast Only', _bi({'shadow_cast_only': True}), _kw('VERTEX'),
             False),
            ('a plain material', T._ball(0.3), _kw('VERTEX'), False)):
        calls, img = _lamp_calls(graph, **kw)
        if asked:
            check(f'{what}: the albedo pass asks the lamps, once, at the '
                  'Ball\'s own fragments', calls == [n], str(calls))
        else:
            check(f'{what}: the albedo pass does not ask the lamps '
                  '(unchanged)', calls == [], str(calls))
        if not asked and 'Alpha 1' in what:
            b = _cpu(_bi(_GLASS, Transp_Specular=0.0, **glass), **kw)
            check(f'{what}: ... and its frame is the frame without the '
                  'dial, bit for bit (unchanged)', np.array_equal(img, b))
    # nor where there is no pixel: the Super FX plot reads an albedo at
    # a face's centre, and nobody reads that alpha
    calls, _img = _lamp_calls(_bi({'shadow_only': True}),
                              **_kw('FACE', 'SUPERFX_PLOT',
                                    palette_mode='SUPERFX16'))
    check('a catcher under the Super FX plot: the lamps are asked at its '
          'pixels, never at the plot\'s face centres', calls == [n],
          str(calls))


def test_a12_a_material_too_large_for_one_batch():
    """The albedo pass shades every corner-rate fragment of the frame in
    chunks that cut ACROSS materials; the pixel road shades one material
    per call, and a Bump node's gradients come from whole-material
    fields when a material is cut. A normal bent by a Bump node is now
    read by the albedo pass, so a material whose alpha reads past its
    Opacity is dispatched as the pixel road dispatches it. A floor of 32
    fragments a chunk cuts the Ball's 152 into four batches."""
    node = _edge_node(0.1)
    graph = _bumped(node)
    mode = dict(transparency='SORTED')
    whole = _cpu(graph, **_kw(**mode))
    saved = R.MIN_CHUNK
    R.MIN_CHUNK = 32
    try:
        pix = _cpu(graph, **_kw(**mode))
        check('the pixel rate in four batches is the pixel rate in one '
              '(unchanged)', np.array_equal(pix, whole))
        for label, rate, model in SOME[:3]:
            _same_plane(f'the Ball in four batches, {label}',
                        _cpu(graph, **_kw(rate, model, **mode)), pix)
        # the catcher's alpha is the lamps' answer per batch on the
        # pixel road; the same batches, the same answer
        g = _bi({'shadow_only': True})
        ps = _cpu(g, **_kw())
        for label, rate, model in SOME[:2]:
            _same_plane(f'a catcher in four batches, {label}',
                        _cpu(g, **_kw(rate, model)), ps)
    finally:
        R.MIN_CHUNK = saved
    # the dispatch itself: one call of its own for the material that
    # asks, none for the material that does not -- whose fragments stay
    # in the shared chunks, cut where they always were
    real = R._shade_material
    for what, g, want in (('an Edge Opacity', _edge(0.1), [1]),
                          ('a catcher', _bi({'shadow_only': True}), [1]),
                          ('a plain material', T._ball(0.3), []),
                          ('an Edge Opacity of 1', _edge(1.0), [])):
        calls = []

        def spy(job, m, *a, **k):
            calls.append(int(m))
            return real(job, m, *a, **k)

        R._shade_material = spy
        try:
            _cpu(g, **_kw('VERTEX'))
        finally:
            R._shade_material = real
        check(f'{what} at the Vertex rate: '
              f'{"dispatched on its own" if want else "no call of its own"}',
              calls == want, str(calls))
    # which materials: read from the tree, before anything is evaluated
    for what, graph, late in (
            ('an Edge Opacity below 1', _edge(0.1), True),
            ('a linked Edge Opacity, its dial left at 1',
             P._lone(dict(node, inputs=[
                 dict(s, link=['val', 0], default=1.0)
                 if s['name'] == 'Edge Opacity' else s
                 for s in node['inputs']]), P._VALUE), True),
            ('a Transparency Fresnel',
             _bi(_GLASS, Transp_Fresnel=2.0, Transp_Specular=0.0), True),
            ('a Transparency Specular', _bi(_GLASS), True),
            ('a linked Transparency Fresnel', _linked_bi('Transp Fresnel'),
             True),
            ('a linked Transparency Specular',
             _linked_bi('Transp Specular'), True),
            ('a Transparency Specular of 0 and no Fresnel',
             _bi(_GLASS, Transp_Specular=0.0), False),
            ('a catcher', _bi({'shadow_only': True}), True),
            ('an Edge Opacity of 1', _edge(1.0), False),
            ('the Transparency panel off', _bi(Transp_Fresnel=2.0), False),
            ('a plain Halcyon Shader', T._ball(0.3), False),
            ('no graph at all', None, False)):
        mat = SC.Material(name='m', index=1, graph=graph)
        check(f'{what}: {"dispatched per material" if late else "left in the shared chunks"}',
              bool(SC.alpha_reads_past_opacity(mat)) is late)
    # ... and inside a node group
    inner = _edge(0.1)
    grouped = {'output': 'out', 'nodes': {
        'g': {'id': 'g', 'bl_idname': 'ShaderNodeGroup', 'props': {},
              'group': inner, 'inputs': [],
              'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
        'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial',
                'props': {}, 'outputs': [],
                'inputs': [P._sk('Surface', 'SHADER', None, ['g', 0])]}}}
    check('an Edge Opacity inside a node group: dispatched per material',
          SC.alpha_reads_past_opacity(SC.Material(name='m', index=1,
                                                  graph=grouped)) is True)


def test_a13_the_decal_combines_read_the_alpha_the_chain_left():
    """Three combines read the albedo pass's alpha. It is the chain's
    last word now: a Cast Only fragment hands them none (the colour of
    the same material at Opacity 0), where they were handed 1."""
    ball = _ball_pixels()
    for model in T.DECALS:
        cast = _cpu(_bi({'shadow_cast_only': True}), **_kw('VERTEX', model))
        solid = _cpu(_bi(), **_kw('VERTEX', model))
        none = _cpu(_bi(_GLASS, Opacity=0.0, Transp_Specular=0.0),
                    **_kw('VERTEX', model))
        check(f'{model}: a Cast Only fragment is combined as one of no '
              'alpha', np.array_equal(cast[..., :3], none[..., :3])
              and float(np.abs(cast - solid)[..., :3][ball].max()) > 0.05,
              f'{float(np.abs(cast - none)[..., :3].max()):.3g} from the '
              'frame at Alpha 0, '
              f'{float(np.abs(cast - solid)[..., :3][ball].max()):.3f} from '
              'the solid one')


def test_a14_a_discard_would_reach_both_roads():
    """A Coded Shader's `discard` does not reach the frame yet (the
    evaluator never files the mask where the shading looks for it: its
    own item under "Not right yet"). When it does it is the chain's last
    word, and the albedo pass had no such statement at all. Held here by
    filing a mask the way the shading reads it: every other column of
    the Ball, on both roads."""
    ball = _ball_pixels()
    real = R.GraphEvaluator.evaluate_surface

    def with_discard(self):
        out = real(self)
        px = getattr(self.ctx, 'px', None)
        mesh = self.ctx.scene.mesh
        if px is not None and int(mesh.mat_index[self.ctx.tri[0]]) == 1:
            self.cache['__discard'] = (np.asarray(px) % 2) == 0
        return out

    g = T._ball(1.0)
    solid = _cpu(g, **_kw())
    R.GraphEvaluator.evaluate_surface = with_discard
    try:
        pix = _cpu(g, **_kw())
        gone = (pix[..., 3] != solid[..., 3])
        check('the pixel rate drops every other column of the Ball '
              '(unchanged)', 40 < int(gone[ball].sum()) < int(ball.sum())
              and not gone[~ball].any(), f'{int(gone[ball].sum())} pixels')
        for label, rate, model in SOME:
            _same_plane(f'a discard mask, {label}',
                        _cpu(g, **_kw(rate, model)), pix)
    finally:
        R.GraphEvaluator.evaluate_surface = real


def test_a15_the_light_passes_are_the_corner_roads_own():
    """A corner-rate material reports its whole lit colour as the
    Diffuse pass (R253: the corners have no pixel to split per lobe).
    The finish of a hole and of a catcher is the beauty's: the pass is
    written before it and stays the product it was -- held against the
    frame with the finish switched off, which is the frame before this
    change."""
    ball = _ball_pixels()
    g = P._lone(P._master('m'))
    seen = {}

    def keep(sc, st):
        _hole(sc, st)
        seen['scene'] = sc

    kw = _kw('VERTEX', pass_diffuse=True)
    img = _cpu(g, keep, **kw)
    diffuse = np.asarray(seen['scene'].last_passes['Diffuse'], np.float32)
    real = R.ShadeJob._final
    R.ShadeJob._final = lambda self, ctx, mask, rgb: None
    try:
        before = _cpu(g, _hole, **kw)
    finally:
        R.ShadeJob._final = real
    check('an Env hole at the Vertex rate: the Diffuse pass is the corner '
          'road\'s product, as it was (unchanged)',
          np.array_equal(diffuse[ball], before[..., :3][ball]))
    apart = float(np.abs(img[..., :3][ball] - diffuse[ball]).max())
    check('... and the beauty is the world, which the pass is not (the '
          'corners\' sky times a red albedo)', apart > 0.05
          and not np.array_equal(img[..., :3][ball], before[..., :3][ball]),
          f'{apart:.3f} apart')


def _frame(graph, prep=None, band=None, **kw):
    """One CPU frame of the demo scene with `graph` on the Ball -- or,
    with `band` (y0, y1), those rows alone, as a pool worker renders
    them."""
    from .scenebuild import demo_scene
    st = RenderSettings()
    st.resolution_x, st.resolution_y = P.W, P.H
    st.threads = 1
    for k, v in kw.items():
        if not hasattr(st, k):
            raise AttributeError(f'no setting called {k}')
        setattr(st, k, v)
    sc = demo_scene(st, with_texture=True)
    sc.materials[1] = SC.Material(name='P1', index=sc.materials[1].index,
                                  graph=graph)
    if prep is not None:
        prep(sc, st)
    R.clear_caches()
    return np.asarray(R.render(sc, st, None, band), np.float32)


def test_a16_in_any_band_at_any_sample_count():
    """The engine's frame is the same in any band and on any worker.
    What the albedo pass now fetches is per pixel, and two of its pieces
    are frame-sized: the finish of a catcher and a hole is written at
    the batch's pixels, and a bumped material's gradient fields are
    built from the whole frame's coverage when a band shades. Each band
    is the whole frame's rows, to the bit, and the alpha plane is the
    Pixel rate's -- at one sample a pixel and at four."""
    for what, graph, prep in (
            ('a catcher', _bi({'shadow_only': True}), None),
            ('an Env hole', P._lone(P._master('m')), _hole),
            ('a bumped Edge Opacity', _bumped(_edge_node(0.1)), None)):
        for samples in (1, 4):
            kw = _kw('VERTEX', transparency='SORTED')
            if samples > 1:
                kw.update(aa_mode='SUPERSAMPLE', aa_samples=samples)
            whole = _frame(graph, prep, **kw)
            worst = max(
                float(np.abs(_frame(graph, prep, band, **kw)
                             - whole[band[0]:band[1]]).max())
                for band in ((0, 16), (16, 32), (10, 23), (32, P.H)))
            check(f'{what}, {samples} sample(s) a pixel: every band is the '
                  'whole frame\'s rows, bit for bit (unchanged)',
                  worst == 0.0, f'{worst:.3g} apart')
            _same_plane(f'{what}, {samples} sample(s) a pixel, the Vertex '
                        'rate', whole,
                        _frame(graph, prep, **dict(kw, shading_rate='PIXEL')))


# ------------------------------------------------------- (B) the GPU device


def test_b1_the_frame_pass_refuses_what_it_does_not_carry():
    """The frame pass writes the Opacity's stipple under Screen Door and
    no alpha of its own elsewhere. An Edge Opacity, a catcher, a Cast
    Only material, an Object Color alpha and an Env hole were refused by
    name before this, so the frame was the CPU's -- and at the corner
    rates the CPU's was the wrong one. Both devices draw the Pixel
    rate's alpha plane now."""
    rows = PIXEL + CORNER[:1] + CORNER[5:6]
    for what, graph, prep, token, modes in (
            ('an Edge Opacity', _edge(0.1), None, 'edge_opacity',
             ('STIPPLE', 'SORTED')),
            ('a catcher', _bi({'shadow_only': True}), None, 'Shadows Only',
             ('STIPPLE', 'NONE')),
            ('Cast Only', _bi({'shadow_cast_only': True}), None,
             'Cast Only', ('STIPPLE', 'NONE')),
            ('an Object Color alpha',
             _bi({'use_transparency': True, 'use_obcolor': True},
                 Transp_Specular=0.0), _object_alpha, 'Object Color',
             ('STIPPLE',)),
            ('an Env hole', P._lone(P._master('m')), _hole, 'Env hole',
             ('STIPPLE',))):
        for mode in modes:
            pix = _cpu(graph, prep, **_kw(transparency=mode))
            for label, rate, model in rows:
                # (the refusal stood before; what it hands back moved)
                _cpu_f, gpu = _refuses(
                    f'{mode}, {what}, {label} (unchanged)', graph, token,
                    prep=prep, **_kw(rate, model, transparency=mode))
                _same_plane(f'{mode}, {what}, {label}: on Device: GPU',
                            gpu, pix)
    # Transparency None forces the alpha: an Edge Opacity is inert
    # there on both devices, and the frame still shades on the driver
    for label, rate, model in rows:
        _agrees(f'Transparency None, an Edge Opacity, {label} (unchanged)',
                _edge(0.1), **_kw(rate, model, transparency='NONE'))


def test_b2_a_fresnel_or_a_highlight_alpha_is_refused_by_name():
    """The frame pass engaged for a Blender Internal node with a
    Transparency Fresnel and stippled its Alpha slider: alpha 1.0 apart
    from the CPU's pixel road on 66 pixels of the Ball (on 1.92 too),
    and on the same 66 at the corner rates the moment their road had
    the Fresnel. Its Transparency Specular was the same hole (37 pixels
    over a wide highlight). Both are an alpha per pixel under an ordered
    compare -- the keep / drop cliff the probe already refuses a linked
    Opacity for -- so the material shades on the CPU, by name."""
    ball = _ball_pixels()
    rows = PIXEL + CORNER[:2] + CORNER[5:6]
    fres = _bi(_GLASS, Transp_Fresnel=2.0, Transp_Specular=0.0)
    spec = _bi(_GLASS, Opacity=0.3, Specular_Level=2.0, Glossiness=12.0)
    for what, graph, token in (
            ('a Transparency Fresnel', fres, 'Transparency Fresnel'),
            ('a Transparency Specular at Alpha 0.3', spec,
             'Transparency Specular')):
        for label, rate, model in rows:
            _c, gpu = _refuses(f'Screen Door, {what}, {label}', graph,
                               token, **_kw(rate, model))
            # (the highlight is the row's own model's: _pixel_road)
            _same_plane(f'Screen Door, {what}, {label}: on Device: GPU',
                        gpu, _pixel_road(graph, **_kw(rate, model)))
    # the opaque pass of the blended modes: no alpha test there at all
    for mode in ('SORTED', 'ABUFFER'):
        pix = _cpu(fres, **_kw(transparency=mode))
        for label, rate, model in rows[:2]:
            _c, gpu = _refuses(f'{mode}, a Transparency Fresnel in the '
                               f'opaque pass, {label}', fres,
                               'Transparency Fresnel',
                               **_kw(rate, model, transparency=mode))
            _same_plane(f'{mode}, a Transparency Fresnel, {label}: on '
                        'Device: GPU', gpu, pix)
    # ... and what the gates must NOT take off the card
    for label, rate, model in rows[:2]:
        _agrees(f'{label}: the panel on, the Fresnel at 0 and the '
                'highlight dial at 0, Alpha 0.3 (unchanged)',
                _bi(_GLASS, Opacity=0.3, Transp_Specular=0.0),
                **_kw(rate, model))
        _agrees(f'{label}: Transparency Specular at Alpha 1, where it '
                'cannot turn anything opaque (unchanged)',
                _bi(_GLASS, Specular_Level=2.0, Glossiness=12.0),
                **_kw(rate, model))
        _agrees(f'{label}: the panel off, the Fresnel dial at 2 '
                '(unchanged)', _bi(Transp_Fresnel=2.0), **_kw(rate, model))
        for what, graph in (('a Transparency Fresnel', fres),
                            ('a Transparency Specular at Alpha 0.3', spec)):
            _agrees(f'Transparency None, {what}, {label}: the alpha is '
                    'forced (unchanged)', graph,
                    **_kw(rate, model, transparency='NONE'))
    # a material the split knows is see-through has no fragment in the
    # opaque pass of the blended modes: the gate does not ask it, and
    # the plan still holds a pass for it (a refusal there would leave
    # it without one, which the real-time road reads as a material it
    # cannot draw)

    def flagged(sc, _st):
        m = sc.materials[1]
        m.has_alpha = True
        m.alpha_why = 'its Transparency Fresnel 2.000 makes alpha ' \
                      'view-dependent'

    for label, rate, model in rows[:2]:
        left = T._unplanned(fres, flagged,
                            **_kw(rate, model, transparency='SORTED'))
        check(f'Sorted Blend, {label}: a see-through Fresnel material '
              'keeps its pass in the plan (unchanged)',
              bool(left) and not any(1 in u for u in left), str(left)[:160])
        if rate == 'PIXEL':
            # ... and its LAYERS, which carry the Fresnel term, are
            # still the driver's: the gate is the opaque pass's alone
            # (at the corner rates a layer pass has no pass on the card
            # for another reason, older than this: it lights per pixel)
            lay = _layer_plans(fres, flagged,
                               **_kw(rate, model, transparency='SORTED'))
            check(f'Sorted Blend, {label}: ... and its layers still shade '
                  'on the driver (unchanged)',
                  bool(lay) and all(1 in ids and why is None
                                    for ids, why in lay), str(lay)[:200])
        # under Screen Door there is no split: the flagged material's
        # fragments ARE in the frame pass, and the gate asks it
        _c, gpu = _refuses(f'Screen Door, {label}: a Fresnel material the '
                           'exporter flagged see-through', fres,
                           'Transparency Fresnel', prep=flagged,
                           **_kw(rate, model))
    check('(the Ball is on screen in these frames)', int(ball.sum()) > 100)


def _away(sc, _st):
    """The camera close on the Box: the Ball leaves the frame."""
    from .scenebuild import look_at_matrix
    from ..core.scene import Camera
    sc.camera = Camera(matrix_world=look_at_matrix((4.5, -2.0, 1.2),
                                                   (1.4, -0.4, 0.9)),
                       lens=120.0, sensor=36.0, clip_start=0.1,
                       clip_end=200.0)


def test_b4_the_gate_is_the_camera_passes_alone():
    """What the gates of b2 protect is the alpha the frame pass writes
    for the camera. A material that is not in the frame costs it nothing
    (the plan names it and goes on, as for every refusal off screen),
    and the pass that shades it where a mirror's ray lands has no alpha
    for anyone to read: a hit is composited by its colour."""
    fres = _bi(_GLASS, Transp_Fresnel=2.0, Transp_Specular=0.0)
    mirror = P._lone(P._with(P._master('m', (0.5, 0.5, 0.55, 1.0)),
                             Reflection=0.4))
    graphs = {0: mirror, 1: fres}
    gone = _cpu(T._ball(0.0), _away, **_kw())
    check('(the Ball is out of this frame)',
          not (gone[..., 3] < 0.5).any())
    for what, extra in (('no rays', {}),
                        ('a mirror floor under ray tracing',
                         dict(raytrace=True, ray_reflection=True))):
        cpu, gpu, v = P._pair(graphs, prep=_away, **_kw(**extra))
        d = float(np.abs(gpu - cpu).max())
        check(f'a Fresnel material out of the frame, {what}: the frame '
              'still shades on the driver, the CPU\'s frame (unchanged)',
              v.get('engaged') is True and d <= TOL,
              f'engaged {v.get("engaged")}, {d:.2e} apart '
              f'{str(v.get("why") or "")[:110]}')
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            P._render(graphs, 'GPU', prep=_away, **_kw())
            plans = list(GS._PLAN_CACHE.values())
        finally:
            GS._PLAN_CACHE.clear()
    left = [dict((plan[2] or {}).get('__unplanned') or {}) for plan in plans]
    check('... its pass is the one the plan names and leaves out, with '
          'the gate\'s reason', bool(left) and all(
              'Transparency Fresnel' in str(u.get(1, '')) for u in left),
          str(left)[:200])


def test_b3_a_moved_dial_is_a_new_question():
    """The gates of b2 read the bake. A plan made while the Fresnel dial
    stood at 0 must not serve the frame after it moved (the node's
    sockets are in the plan's signature: pinned here, not assumed)."""
    was = lambda sc, st: None                                   # noqa: E731

    def moved(sc, _st):
        for s in sc.materials[1].graph['nodes']['bi']['inputs']:
            if s['identifier'] == 'Transp Fresnel':
                s['default'] = 2.0

    def graph():
        return _bi(_GLASS, Transp_Specular=0.0, Opacity=0.3)

    cpu, gpu, v, hits = T._after(was, moved, graph(), **_kw('VERTEX'))
    why = str(v.get('why') or '')
    check('a Transparency Fresnel turned up under a still scene is a new '
          'plan, refused by name', v.get('engaged') is False
          and 'Transparency Fresnel' in why and hits == 0,
          f'engaged {v.get("engaged")}, {hits} plan hit(s) {why[:90]}')
    check('... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))
    cpu, gpu, v, hits = T._after(was, was, graph(), **_kw('VERTEX'))
    check('... and the same dial twice is one plan (unchanged)',
          hits == 1 and v.get('engaged') is True
          and float(np.abs(gpu - cpu).max()) <= TOL, f'{hits} plan hit(s)')


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R255: the rest of the alpha chain at every shading rate')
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
    print(f'all {len(tests)} R255 alpha chain tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
