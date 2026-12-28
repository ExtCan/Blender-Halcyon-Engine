"""R255: the Blender Internal node's own alpha in the opaque frame pass.

The Blender Internal Material node has two alpha terms of its own, both
Blender 2.79's (`shade_lamp_loop`), both on the CPU's pixel road before
the Alpha Threshold, the alpha law and the Screen Door compare
(`core/render.ShadeJob.shade_batch`):

    Transparency > Fresnel    REPLACES the Alpha slider outright by a
                              Fresnel of the view angle, per pixel
    Transparency > Specular   lifts the alpha toward 1 by the highlight's
                              own light, per pixel (the node's default is
                              1.0: on, on every see-through Blender
                              Internal material)

The GPU's frame pass knew both in its transparent LAYERS and neither in
its opaque pass, whose Screen Door chain is built from the Opacity alone
(`gpu/material._stipple_alpha_lines`) -- and `gpu/shade._probe_material`
did not refuse such a material, so the frame engaged and drew another
picture. Measured on the demo Ball at 64 x 48, the driver's pass run by
the simulator against the CPU's frame, on 1.92.0 too:

    Screen Door, Pixel rate, Fresnel 2.0              alpha 1.0 apart on
                                                      66 of 152 pixels
    ... Fresnel 2.0 at Blend 1.0, Alpha 0.3           on 102
    ... Alpha 0.3 as the node is added (Specular 1)   on 6 (25 under a
                                                      strong highlight)
    Sorted Blend / A-Buffer, Fresnel 2.0, a material  alpha up to 0.75
    left in the opaque pass                           apart on all 152
    Sorted Blend / A-Buffer, a see-through material   1.11 apart on 22
    whose Fresnel is wired to a mask (its LAYERS      pixels (a wired
    bake the slider as one number)                    Specular: 1.84 on
                                                      33)

They are refused by name now, and shade on the CPU. Why refused and not
emitted: under Screen Door the alpha is kept or dropped WHOLE against an
ordered threshold, and both terms are the driver's own per-pixel
arithmetic (a `pow` of the view angle; the light loop's highlight), which
a driver is held to the deferred bar for (6e-3), never to the bit. At
1920 x 1080, 1,625 of the Ball's 136,529 pixels sit within that bar of
their own threshold under Fresnel 2.0 (495 under Transparency Specular):
each is a pixel one device would keep and the other drop. It is the rule
the planner already has for a per-pixel Opacity under Screen Door ("a
keep/drop cliff"); an Edge Opacity, whose blend is the same kind of
`pow`, is refused there too.

    (A) Screen Door, Pixel rate   refused by name, the CPU's frame bit
                                  for bit; read from the tree where the
                                  sixteen probed fragments cannot say
    (B) what did not move         what the chain does carry still shades
                                  on the driver; the corner road is not
                                  asked (neither device applies the
                                  terms there: that road's own open
                                  item)
    (C) outside Screen Door       a Transparency Fresnel material the
                                  split leaves in the opaque pass is
                                  refused by name; a see-through one's
                                  layers emit the terms, and shade on
                                  the CPU, by name, where a slider is
                                  wired
    (D) the plan                  what the gate reads is in the plan's
                                  signature

The change was read by a second pair of eyes before it was called done.
The reading found the layer row of the table above (older than the
change, which had said the layers carry the term), two refusals of
frames that were right (a wired slider on a node that carries no weight,
or on one wired to nothing), and six mutants of the gate that every
check survived. Each has its rows below.

Each test below fails on the tree before this change, but for the pins
of what did not move (marked "unchanged").

    python -m halcyon.tests.test_r255_bi_alpha
"""
import sys
import traceback
import types

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_alpha_threshold as AT
from . import test_r255_principled as P
from .scenebuild import demo_scene, look_at_matrix
from ..core import raster
from ..core import render as R
from ..core.scene import Camera, Material
from ..core.settings import RenderSettings
from ..gpu import shade as GS

FAILS = []
#: the driver's pass (the simulator's float32) against the CPU's frame,
#: as the Principled module holds it
TOL = P.TOL
#: the three refusals, by the words a frame's verdict carries
FRESNEL = 'a Transparency Fresnel under Screen Door is a keep/drop cliff'
SPECULAR = 'Transparency Specular under Screen Door is a keep/drop cliff'
OPAQUE = 'Transparency Fresnel replaces its alpha in the opaque pass'
#: the corner road, as (label, scene rate, forced model): the two rates,
#: a shading model that IS a rate and a console combine at the scene's
#: Pixel rate (the Alpha Threshold module's rows)
CORNER = AT.CORNER[:3] + AT.CORNER[4:5]

_KINDS = {'NodeSocketColor': 'RGBA', 'NodeSocketFloat': 'VALUE',
          'NodeSocketVector': 'VECTOR'}
_BALL = []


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


def _bi_node(nid='bi', props=None, links=None, **sockets):
    """A Blender Internal Material node the way the exporter writes one:
    every socket of the node's own table (nodes/shader_nodes.BI_SOCKETS)
    under BI's label and the master shader's identifier, at the node's
    own default -- Transp Specular at 1.0 among them -- with its
    Transparency panel on. `sockets` sets a default by IDENTIFIER
    (underscores for spaces), `links` wires one, `props` sets a
    property."""
    from ..nodes.shader_nodes import HALCYON_BIMaterialNode as BI
    want = {k.replace('_', ' '): v for k, v in sockets.items()}
    links = dict(links or {})
    ins = []
    for kind, label, ident, default in BI.BI_SOCKETS:
        d = want.pop(ident, default)
        if d is None:
            d = [0.0, 0.0, 0.0]
        ins.append({'name': label, 'identifier': ident,
                    'type': _KINDS[kind],
                    'default': list(d) if isinstance(d, (tuple, list)) else d,
                    'link': links.pop(ident, None)})
    if want or links:
        raise KeyError(f'no socket called {sorted(set(want) | set(links))}')
    p = {'diff_shader': 'LAMBERT', 'spec_shader': 'COOKTORR',
         'shadeless': False, 'use_transparency': True,
         'transp_mode': 'Z_TRANSPARENCY'}
    p.update(props or {})
    return {'id': nid, 'bl_idname': 'HALCYON_BIMaterialNode', 'props': p,
            'inputs': ins, 'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}


def _bi(*extra, **kw):
    """The graph of one such node on the Surface; `extra` are the nodes
    its links name."""
    return P._tree(_bi_node(**kw), *extra)


def _fresnel(*extra, **kw):
    """The node at Transparency Fresnel 2.0 with its Specular term off:
    the Fresnel alone (the frame the defect was reported on)."""
    return _bi(*extra, **dict(dict(Transp_Fresnel=2.0, Transp_Specular=0.0),
                              **kw))


#: a mask by world position the frame probe's sixteen fragments do not
#: see (11 of the Ball's 152 pixels; the Principled module's), times 4
_TIMES4 = {'id': 'x4', 'bl_idname': 'ShaderNodeMath',
           'props': {'operation': 'MULTIPLY'},
           'inputs': [P._sk('Value', 'VALUE', 0.5, ['gt', 0]),
                      P._sk('Value', 'VALUE', 4.0)],
           'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
_MASK = (P._GEO, P._SEP, P._gt(-0.5), _TIMES4)


def _below(thr):
    """A mask by world position the LAYER probe's sixteen do not see:
    y under `thr`, times 4 (the layer probe draws its own fragments)."""
    lt = {'id': 'gt', 'bl_idname': 'ShaderNodeMath',
          'props': {'operation': 'LESS_THAN'},
          'inputs': [P._sk('Value', 'VALUE', 0.5, ['sep', 1]),
                     P._sk('Value', 'VALUE', thr)],
          'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
    return (P._GEO, P._SEP, lt, _TIMES4)


def _value(v):
    return dict(P._VALUE, props={'value': v})


# ------------------------------------------------------------------ frames


def _kw(rate='PIXEL', model='NONE', transparency='STIPPLE', **kw):
    out = dict(transparency=transparency, shading_rate=rate, **kw)
    if model != 'NONE':
        out['force_model'] = model
    return out


def _cpu(graph, prep=None, **kw):
    return P._render({1: graph}, 'CPU', prep=prep, **kw)[0]


def _agrees(label, graph, prep=None, **kw):
    cpu, gpu, v = P._pair(graph, prep=prep, **kw)
    d = float(np.abs(gpu - cpu).max())
    check(f'{label}: shades on the driver, the CPU\'s frame',
          v.get('engaged') is True and d <= TOL,
          f'engaged {v.get("engaged")}, {d:.2e} apart'
          + (f' ({str(v.get("why"))[:90]})' if v.get('why') else ''))
    return cpu, gpu


def _refuses(label, graph, token, prep=None, **kw):
    cpu, gpu, v = P._pair(graph, prep=prep, **kw)
    why = str(v.get('why') or '')
    check(f'{label}: refused by name', v.get('engaged') is False
          and token in why and "'P1'" in why, why[:160])
    check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu),
          f'{float(np.abs(gpu - cpu).max()):.3g} apart')
    return cpu


def _layers_refused(label, graph, name, **kw):
    """A see-through material (flagged as an export of `graph` flags it)
    whose layers must shade on the CPU for the slider `name`, by name,
    with the opaque frame still on the driver."""
    prep = _exported(graph)
    cpu, gpu, v = P._pair(graph, prep=prep, **kw)
    plans = _plans(graph, prep, **kw)
    whys = [str(atl.get('__layers_why') or '') for atl in plans]
    check(f'{label}: its layers shade on the CPU, by name',
          v.get('engaged') is True and bool(plans) and all(
              not atl.get('__layers') for atl in plans) and all(
              f"node's {name} is wired" in w
              and "'P1' (as a transparent layer)" in w for w in whys),
          f'engaged {v.get("engaged")}, layers on the driver '
          f'{[[q[0] for q in (atl.get("__layers") or ())] for atl in plans]}'
          f' {whys[0][:90] if whys else ""}')
    d = float(np.abs(gpu - cpu).max())
    check(f'{label}: ... and the frame is the CPU\'s', d <= TOL,
          f'{d:.2e} apart')
    return cpu


def _ball():
    """Where the Ball is the surface the camera sees (the Alpha
    Threshold module's mask), rendered once."""
    if not _BALL:
        _BALL.append(AT._ball_pixels())
    return _BALL[0]


def _kept(img, mask):
    return int((img[..., 3][mask] > 0.5).sum())


def _alpha_reason(graph):
    """What the exporter says of a material of this graph
    (export._alpha_reason: the reason it is see-through, or None)."""
    import importlib
    EX = importlib.import_module('halcyon.export')
    return EX._alpha_reason(types.SimpleNamespace(blend_method='OPAQUE'),
                            Material(name='t', graph=graph))


def _exported(graph):
    """prep: flag the Ball's material the way an export of `graph` does."""
    why = _alpha_reason(graph)

    def prep(sc, _st):
        m = sc.materials[1]
        m.has_alpha, m.alpha_why = why is not None, why
    return prep


def _plans(graph, prep=None, **kw):
    """The atlases of each plan one driver-road frame made (the
    material left without a pass under '__unplanned', the transparent
    layers' passes under '__layers', why there are none under
    '__layers_why')."""
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            P._render({1: graph}, 'GPU', prep=prep, **kw)
            plans = list(GS._PLAN_CACHE.values())
        finally:
            GS._PLAN_CACHE.clear()
    return [dict(plan[2] or {}) for plan in plans]


def _aside(sc, _st):
    """A camera straight down beside the Box: the floor and the Box, no
    pixel of the Ball."""
    sc.camera = Camera(matrix_world=look_at_matrix((3.5, -0.39, 5.0),
                                                   (3.5, -0.4, 0.0)),
                       lens=42.0, sensor=36.0, clip_start=0.1,
                       clip_end=200.0)


def _probe(graph, prep=None, on_screen=True, **kw):
    """gpu/shade._probe_material's (bake, why) for the Ball's material
    in the scene the frame tests draw: `kw` are the probe's own (layer,
    secondary) and the settings; `on_screen` False probes the material
    over its own triangles, as the planner does one no pixel shows."""
    probe_kw = {k: kw.pop(k) for k in ('layer', 'secondary') if k in kw}
    st = RenderSettings()
    st.resolution_x, st.resolution_y = P.W, P.H
    st.threads = 1
    for k, v in kw.items():
        setattr(st, k, v)
    sc = demo_scene(st, with_texture=True)
    sc.materials[1] = Material(name='P1', index=sc.materials[1].index,
                               graph=graph)
    if prep is not None:
        prep(sc, st)
    R.clear_caches()
    view, _proj, vp, eye = R.camera_matrices(sc.camera, P.W, P.H)
    g = raster.GBuffer(P.W, P.H)
    raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, P.W, P.H, gbuf=g,
                     depth_bits=st.depth_precision)
    job = R.ShadeJob(sc, st, R.prepare_textures(sc, st), None, view, eye,
                     P.W, P.H)
    if on_screen:
        py, px = np.nonzero((g.tri >= 0)
                            & (sc.mesh.mat_index[np.maximum(g.tri, 0)] == 1))
        pick = np.linspace(0, py.size - 1, GS.PROBE_FRAGMENTS).astype(int)
        bake, _idx, why = GS._probe_material(job, g, 1, py[pick], px[pick],
                                             **probe_kw)
    else:
        tris = np.nonzero(sc.mesh.mat_index == 1)[0]
        pick = tris[np.linspace(0, tris.size - 1,
                                GS.PROBE_FRAGMENTS).astype(int)]
        bary = np.full((pick.size, 3), 1.0 / 3.0, np.float32)
        bake, _idx, why = GS._probe_material(
            job, g, 1, None, None, frags=(pick.astype(np.int32), bary),
            **probe_kw)
    return bake, str(why or '')


# ---------------------------------------- (A) Screen Door at the Pixel rate


def test_a1_a_transparency_fresnel_under_screen_door_is_refused_by_name():
    """The reported frame: Transparency Fresnel 2.0 at Alpha 1. The CPU
    replaces the alpha by the Fresnel and stipples THAT (86 of the
    Ball's 152 pixels kept); the frame pass stippled the Alpha slider
    (all 152) and the frame engaged, alpha 1.0 apart on 66 pixels."""
    ball = _ball()
    n = int(ball.sum())
    solid = _cpu(_bi(Transp_Specular=0.0), **_kw())
    cpu = _refuses('Transparency Fresnel 2.0 at Alpha 1', _fresnel(),
                   FRESNEL, **_kw())
    kept = _kept(cpu, ball)
    check('... a frame that stipples the Fresnel alpha, where the Alpha '
          'slider alone keeps every pixel (unchanged)',
          n > 100 and _kept(solid, ball) == n and 0 < kept < n,
          f'{kept} of {n} kept, {n - kept} dropped that the pass kept')
    clip = AT._alpha_mode('CLIP', 0.5)
    for label, graph, prep, kw in (
            ('... under the N64 noise pattern', _fresnel(), None,
             _kw(stipple_pattern='N64_NOISE')),
            ('... under an Alpha Threshold of 0.5', _fresnel(), None,
             _kw(alpha_threshold=0.5)),
            ('... on an Alpha Clip material', _fresnel(), clip, _kw()),
            ('... flagged see-through, as an export flags it (Screen Door '
             'has no split)', _fresnel(), _exported(_fresnel()), _kw()),
            ('... in the node\'s Raytrace mode',
             _fresnel(props={'transp_mode': 'RAYTRACE'}), None, _kw()),
            ('... with the Specular term at the node\'s default too',
             _bi(Transp_Fresnel=2.0), None, _kw()),
            # (where both terms are live it is the Fresnel that is named:
            # the Specular refusal's way back to the driver, "Alpha 1",
            # is none for a material whose alpha the Fresnel replaces)
            ('... at Alpha 0.3 under a strong highlight, both terms live',
             _bi(Transp_Fresnel=2.0, Opacity=0.3, Specular_Level=2.0,
                 Glossiness=20.0), None, _kw()),
            # (the rule reads the TERM, not this frame: at 0.05 the
            # Fresnel alpha is above every threshold of this map and both
            # devices kept all 152 pixels -- from this view, on this map)
            ('Transparency Fresnel 0.05', _fresnel(Transp_Fresnel=0.05),
             None, _kw()),
            # the Fresnel REPLACES the slider: at Blend 1.0 it is 1.0
            # from every view, and the pass stippled the Alpha of 0.3
            # (102 pixels); a negative one clamps to 1.0 likewise
            ('Transparency Fresnel 2.0 at Blend 1.0, Alpha 0.3',
             _fresnel(Transp_Blend=1.0, Opacity=0.3), None, _kw()),
            ('Transparency Fresnel -1.5 at Alpha 0.3',
             _fresnel(Transp_Fresnel=-1.5, Opacity=0.3), None, _kw())):
        _refuses(label, graph, FRESNEL, prep=prep, **kw)
    full = _cpu(_fresnel(Transp_Blend=1.0, Opacity=0.3), **_kw())
    check('... (at Blend 1.0 the CPU keeps the whole Ball: the slider is '
          'not what it stipples) (unchanged)', _kept(full, ball) == n,
          f'{_kept(full, ball)} of {n}')


def test_a2_transparency_specular_under_screen_door_is_refused_by_name():
    """The node's Transparency Specular is 1.0 as the node is added (and
    as Blender 2.79 had it): a highlight turns the alpha opaque. On the
    CPU that is before the stipple, so a highlight keeps pixels the
    Alpha slider alone drops; the frame pass stippled the slider."""
    ball = _ball()
    n = int(ball.sum())
    shiny = dict(Opacity=0.3, Specular_Level=2.0, Glossiness=20.0)
    for label, sock in (('as the node is added, at Alpha 0.3',
                         dict(Opacity=0.3)),
                        ('under a strong highlight', shiny)):
        off = _cpu(_bi(Transp_Specular=0.0, **sock), **_kw())
        cpu = _refuses(f'a Blender Internal material {label}', _bi(**sock),
                       SPECULAR, **_kw())
        on, base = cpu[..., 3] > 0.5, off[..., 3] > 0.5
        check(f'{label}: ... a frame that keeps highlight pixels the Alpha '
              'slider alone drops, and drops none it keeps (unchanged)',
              int((on & ~base)[ball].sum()) > 0 and not (base & ~on).any()
              and 0 < _kept(off, ball) < n,
              f'{int((on & ~base)[ball].sum())} more than the '
              f'{_kept(off, ball)} of {n}')
    for label, graph, kw in (
            ('... under the N64 noise pattern', _bi(**shiny),
             _kw(stipple_pattern='N64_NOISE')),
            ('... under an Alpha Threshold of 0.2', _bi(**shiny),
             _kw(alpha_threshold=0.2)),
            ('Transparency Specular 0.25', _bi(Transp_Specular=0.25, **shiny),
             _kw()),
            ('Alpha 0', _bi(Opacity=0.0), _kw())):
        _refuses(label, graph, SPECULAR, **kw)
    # (review) the case an export produces: the exporter flags an Alpha
    # under 0.999 see-through, and Screen Door has no split to send such
    # a material anywhere but the opaque pass
    why = _alpha_reason(_bi(**shiny))
    check('an export flags Alpha 0.3 see-through (unchanged)',
          why is not None and 'Alpha' in why, str(why))
    _refuses('... flagged see-through, as an export flags it', _bi(**shiny),
             SPECULAR, prep=_exported(_bi(**shiny)), **_kw())
    # (review) ... and under the punch-through law, which reads the
    # LIFTED alpha: an Alpha of 0.3 under a Clip Threshold of 0.5 is
    # absent but for the highlight, which the law then makes solid (39
    # pixels kept by the CPU where the pass kept none; 30 more than the
    # slider's 50 under Clip+Blend)
    for mode, base in (('CLIP', 0), ('CLIP_BLEND', 50)):
        clip = AT._alpha_mode(mode, 0.5)
        cpu = _refuses(f'... on a material whose alpha mode is {mode}, '
                       'under its Clip Threshold', _bi(**shiny), SPECULAR,
                       prep=clip, **_kw())
        off = _cpu(_bi(Transp_Specular=0.0, **shiny), clip, **_kw())
        check(f'{mode}: ... a frame the highlight alone puts pixels in '
              '(unchanged)', _kept(off, ball) == base
              and _kept(cpu, ball) > base + 20,
              f'{_kept(cpu, ball)} kept, {_kept(off, ball)} with the '
              'Specular term off')
    # the edge is exact: an Alpha under 1 by ANY margin is lifted to 1.0
    # by a saturated highlight alone, which then passes an Alpha
    # Threshold the slider fails (the CPU kept 23 pixels, the pass none)
    near = dict(shiny, Opacity=0.99995)
    cpu = _refuses('Alpha 0.99995 under an Alpha Threshold of 1.0',
                   _bi(**near), SPECULAR, **_kw(alpha_threshold=1.0))
    off = _cpu(_bi(Transp_Specular=0.0, **near), **_kw(alpha_threshold=1.0))
    check('... a frame that keeps the saturated highlight alone '
          '(unchanged)', 0 < _kept(cpu, ball) < n and _kept(off, ball) == 0,
          f'{_kept(cpu, ball)} of {n}, none with the Specular term off')


def test_a3_the_rule_reads_the_tree_where_the_tree_can_say():
    """The frame probe looks at sixteen fragments. A Transparency
    Fresnel (or Specular) wired to a texture or a mask is whatever that
    reads elsewhere on the surface, and the plan outlives the view it
    was made from: a link that is not one number for the whole surface
    is refused from the node's own socket, whatever the sixteen read. A
    Value node is the constant it is. And the tree is read at the nodes
    that can carry weight under the Surface, through Reroutes and
    blends -- every one of them, and no other."""
    ball = _ball()
    cpu = _refuses('a Transparency Fresnel wired to a mask the probe does '
                   'not see', _bi(*_MASK, Transp_Specular=0.0,
                                  links={'Transp Fresnel': ['x4', 0]}),
                   FRESNEL, **_kw())
    n = int(ball.sum())
    check('... which the CPU applies on the mask\'s pixels (unchanged)',
          0 < n - _kept(cpu, ball) < 16, f'{n - _kept(cpu, ball)} dropped')
    shiny = dict(Opacity=0.3, Specular_Level=2.0, Glossiness=20.0)
    cpu = _refuses('a Transparency Specular wired to that mask, at Alpha '
                   '0.3', _bi(*_MASK, links={'Transp Specular': ['x4', 0]},
                              **shiny), SPECULAR, **_kw())
    off = _cpu(_bi(Transp_Specular=0.0, **shiny), **_kw())
    check('... which the CPU applies where the mask meets the highlight '
          '(unchanged)', _kept(cpu, ball) > _kept(off, ball),
          f'{_kept(cpu, ball)} kept, {_kept(off, ball)} with the Specular '
          'term off')
    # (review) a wired socket is read by its WIRE: the number the socket
    # holds beside the wire is not read by anything
    _refuses('... the same wire into a socket whose own number is 0',
             _bi(*_MASK, Transp_Specular=0.0,
                 links={'Transp Specular': ['x4', 0]}, **shiny),
             SPECULAR, **_kw())
    _refuses('a Transparency Fresnel fed by a Value node at 2',
             _bi(_value(2.0), Transp_Specular=0.0,
                 links={'Transp Fresnel': ['val', 0]}), FRESNEL, **_kw())
    _agrees('a Transparency Fresnel fed by a Value node at 0 (unchanged)',
            _bi(_value(0.0), Opacity=0.3, Transp_Specular=0.0,
                links={'Transp Fresnel': ['val', 0]}), **_kw())
    # ---- under a blend of shader nodes the surface holds the WEIGHED
    # term, which is what the CPU tests: one that carries no weight is
    # not there, one that carries some is. A weight the probe cannot see
    # is the route rule's to read from the tree, as before
    plain = _bi_node('pb', Transp_Specular=0.0)
    fres = _bi_node('pa', Transp_Fresnel=2.0, Transp_Specular=0.0)
    _refuses('Mix Shader at 0.5 of the node and one at Transparency '
             'Fresnel 2.0', P._tree(P._mix(plain, fres), plain, fres),
             FRESNEL, **_kw())
    _agrees('Mix Shader at Fac 0, which keeps the node without one '
            '(unchanged)', P._tree(P._mix(plain, fres, 0.0), plain, fres),
            **_kw())
    _refuses('Mix Shader by a mask the probe does not see: the route '
             'rule\'s, from the tree (unchanged)',
             P._tree(P._mix(plain, fres, fac_link=['gt', 0]), plain, fres,
                     P._GEO, P._SEP, P._gt(-0.5)),
             'differ in bi_transp_fresnel', **_kw())
    # (review) ... and the tree is read at every node that carries
    # weight, wherever it stands in the node table: a wired Fresnel on
    # ONE side of a Mix Shader at 0.5 (3 pixels apart, either way round)
    wired = _bi_node('pa', Transp_Specular=0.0,
                     links={'Transp Fresnel': ['x4', 0]})
    for label, a, b in (('the second side', plain, wired),
                        ('the first side', wired, plain)):
        _refuses(f'Mix Shader at 0.5 with a wired Transparency Fresnel on '
                 f'{label}', P._tree(P._mix(a, b), a, b, *_MASK), FRESNEL,
                 **_kw())
    # (review) ... and ONLY there. A node that hands the Surface nothing
    # has no say at any pixel, whatever is wired into it: the side a
    # held Fac drops, a node left in the tree unconnected. Both were
    # refused by this change's first form, with frames that were right
    _agrees('Mix Shader at Fac 0, which drops the node with the wired '
            'Fresnel (unchanged)',
            P._tree(P._mix(plain, wired, 0.0), plain, wired, *_MASK),
            **_kw())
    _refuses('Mix Shader at Fac 1, which keeps it',
             P._tree(P._mix(plain, wired, 1.0), plain, wired, *_MASK),
             FRESNEL, **_kw())
    _agrees('a Halcyon Shader on the Surface, a Blender Internal node with '
            'a wired Fresnel left unconnected beside it (unchanged)',
            P._lone(P._master('m'), wired, *_MASK), **_kw())
    # ---- the reading itself: (the Fresnel replaces, the Specular lifts)
    def surf(fresnel=0.0, spectra=0.0):
        return types.SimpleNamespace(
            bi_transp_fresnel=np.full(4, fresnel, np.float32),
            bi_spectra=np.full(4, spectra, np.float32))

    terms = GS._bi_alpha_terms
    rr = {'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {},
          'inputs': [P._sk('Input', 'VALUE', 0.0, ['val', 0])],
          'outputs': [{'name': 'Output', 'type': 'VALUE'}]}
    for label, got, want in (
            ('nothing on the surface, no graph',
             terms(surf(), None), (False, False)),
            ('a Fresnel on the surface', terms(surf(fresnel=0.5), None),
             (True, False)),
            ('a negative one', terms(surf(fresnel=-0.5), None),
             (True, False)),
            ('a Specular on the surface', terms(surf(spectra=0.5), None),
             (False, True)),
            ('a node at its defaults: what the surface reads',
             terms(surf(), _bi()), (False, False)),
            ('a linked Fresnel the surface reads as 0',
             terms(surf(), _bi(*_MASK, links={'Transp Fresnel': ['x4', 0]})),
             (True, False)),
            ('a linked Specular the surface reads as 0',
             terms(surf(), _bi(*_MASK, links={'Transp Specular': ['x4', 0]})),
             (False, True)),
            ('a Fresnel fed by a Value node',
             terms(surf(), _bi(_value(0.0),
                               links={'Transp Fresnel': ['val', 0]})),
             (False, False)),
            ('... through a Reroute',
             terms(surf(), _bi(_value(0.0), rr,
                               links={'Transp Fresnel': ['rr', 0]})),
             (False, False)),
            ('a linked Fresnel with the Transparency panel off (the node '
             'reads none of its sliders)',
             terms(surf(), _bi(*_MASK, props={'use_transparency': False},
                               links={'Transp Fresnel': ['x4', 0]})),
             (False, False)),
            ('a link of that name on another kind of node',
             terms(surf(), P._lone(dict(P._master('m'), inputs=[
                 P._sk('Transp Fresnel', 'VALUE', 0.0, ['x4', 0])]),
                 *_MASK)), (False, False)),
            ('a wired Fresnel on the side a Mix Shader at Fac 0 drops',
             terms(surf(), P._tree(P._mix(plain, wired, 0.0), plain, wired,
                                   *_MASK)), (False, False)),
            ('... on the side it keeps at Fac 1',
             terms(surf(), P._tree(P._mix(plain, wired, 1.0), plain, wired,
                                   *_MASK)), (True, False)),
            ('... on a node the Surface is not wired to',
             terms(surf(), P._lone(P._master('m'), wired, *_MASK)),
             (False, False))):
        check(f'the reading: {label}', got == want, f'{got}')
    # ---- which sliders are wired, and on which nodes
    sockets = GS._bi_wired_sockets
    rr2 = {'id': 'r2', 'bl_idname': 'NodeReroute', 'props': {},
           'inputs': [P._sk('Input', 'SHADER', None, ['pa', 0])],
           'outputs': [{'name': 'Output', 'type': 'SHADER'}]}
    odd = {'id': 'm', 'bl_idname': 'X_FutureBlendNode', 'props': {},
           'inputs': [P._sk('One', 'SHADER', None, ['pb', 0]),
                      P._sk('Two', 'SHADER', None, ['pa', 0])],
           'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}
    every = _bi(*_MASK, links={'Transp Fresnel': ['x4', 0],
                              'Transp Blend': ['x4', 0],
                              'Transp Specular': ['x4', 0]})
    for label, got, want in (
            ('no graph', sockets(None), set()),
            ('a node at its defaults', sockets(_bi()), set()),
            ('all three sliders wired', sockets(every),
             {'Transp Fresnel', 'Transp Blend', 'Transp Specular'}),
            ('the Blend alone',
             sockets(_bi(*_MASK, links={'Transp Blend': ['x4', 0]})),
             {'Transp Blend'}),
            ('the Alpha wired is not one of them',
             sockets(_bi(*_MASK, links={'Opacity': ['x4', 0]})), set()),
            ('behind a Reroute', sockets(P._tree(rr2, wired, *_MASK)),
             {'Transp Fresnel'}),
            ('under a blend node nobody listed',
             sockets(P._tree(odd, plain, wired, *_MASK)),
             {'Transp Fresnel'}),
            ('on the side a Max Blend at Mix Amount 0 drops',
             sockets(P._tree(P._blend(plain, wired, 0.0), plain, wired,
                             *_MASK)), set()),
            ('on a node wired to nothing',
             sockets(P._lone(P._master('m'), wired, *_MASK)), set())):
        check(f'the wired sliders: {label}', got == want, f'{sorted(got)}')


# ------------------------------------------------- (B) what did not move


def test_b1_what_the_chain_does_carry_still_shades_on_the_driver():
    """A constant Alpha is one number on both devices and passes the
    threshold identically: the Screen Door chain carries it, as before.
    So does every material on which the two terms are inert by the
    CPU's own arithmetic -- an alpha of exactly 1, a model that lights
    nothing, a panel that is off -- and not because a frame happened to
    agree. (What the arithmetic stands on, "the Alpha is 1", is the
    probe's reading, as every number the pass bakes is.)"""
    ball = _ball()
    n = int(ball.sum())
    for pattern in ('BAYER4', 'N64_NOISE'):
        cpu, gpu = _agrees(f'Alpha 0.3 with the Specular term off, '
                           f'{pattern} (unchanged)',
                           _bi(Opacity=0.3, Transp_Specular=0.0),
                           **_kw(stipple_pattern=pattern))
        check(f'{pattern}: ... and the stipple is live on both (unchanged)',
              0 < _kept(cpu, ball) < n and _kept(gpu, ball)
              == _kept(cpu, ball), f'{_kept(cpu, ball)} of {n}')
    for label, graph, kw in (
            # (1 - t) * 1 + t is 1: no highlight lifts an alpha of 1
            ('as the node is added, at Alpha 1 (its Specular term has '
             'nothing to lift)', _bi(), _kw()),
            ('... under a strong highlight',
             _bi(Specular_Level=2.0, Glossiness=20.0), _kw()),
            # no light is evaluated, so there is no highlight
            ('Shadeless at Alpha 0.3, the Specular term at its default',
             _bi(Opacity=0.3, props={'shadeless': True}), _kw()),
            # the CPU's test is `> 0`: a negative one lifts nothing
            ('Transparency Specular -0.5 at Alpha 0.3, a strong highlight',
             _bi(Opacity=0.3, Transp_Specular=-0.5, Specular_Level=2.0,
                 Glossiness=20.0), _kw()),
            # the panel off: the node reads none of the three sliders
            ('the Transparency panel off over Fresnel 2.0 and Alpha 0.3',
             _bi(Transp_Fresnel=2.0, Opacity=0.3,
                 props={'use_transparency': False}), _kw()),
            # Transparency None forces alpha to 1 after everything
            ('Transparency None: Transparency Fresnel 2.0', _fresnel(),
             _kw(transparency='NONE')),
            ('Transparency None: Alpha 0.3 as the node is added',
             _bi(Opacity=0.3), _kw(transparency='NONE')),
            # outside Screen Door an alpha of 1 is all the Specular term
            # can make of an alpha of 1 -- and of one inside the inert
            # gate's 0.0001 of it, where the term moves the alpha nearer
            # to the 1.0 the pass says
            ('Sorted Blend: as the node is added, at Alpha 1',
             _bi(Specular_Level=2.0, Glossiness=20.0),
             _kw(transparency='SORTED')),
            ('Sorted Blend: ... at Alpha 0.99995',
             _bi(Opacity=0.99995, Specular_Level=2.0, Glossiness=20.0),
             _kw(transparency='SORTED')),
            ('A-Buffer: ... at Alpha 0.99995',
             _bi(Opacity=0.99995, Specular_Level=2.0, Glossiness=20.0),
             _kw(transparency='ABUFFER'))):
        _agrees(f'{label} (unchanged)', graph, **kw)


def test_b2_the_corner_road_is_not_asked():
    """On the corner road -- the Vertex and Face rates, and at any rate
    the shading models whose combine needs the light and the albedo
    apart -- the CPU takes its alpha from the albedo pass, which runs
    the Alpha Threshold and the alpha law and neither of these two terms
    (that road's own open item, older than this). Both devices stipple
    the Alpha slider there, so the pass is the CPU's frame and is left
    on the driver. The day the corner road is given the terms, the
    "where the CPU does not apply" checks below fail -- and the gate
    must ask those rates as well.

    (review) Not every console shading model is on that road: the two
    console LIGHT UNITS, GX and the DS's, shade per pixel at the Pixel
    rate, where the CPU does apply the terms and the gate asks."""
    ball = _ball()
    n = int(ball.sum())
    for label, rate, model in CORNER:
        cpu, _gpu = _agrees(f'{label}: Transparency Fresnel 2.0 '
                            '(unchanged)', _fresnel(), **_kw(rate, model))
        flat = _cpu(_bi(Transp_Specular=0.0), **_kw(rate, model))
        check(f'{label}: ... where the CPU does not apply the Fresnel: the '
              'alpha plane of the node without one (unchanged)',
              _kept(cpu, ball) == n
              and np.array_equal(cpu[..., 3], flat[..., 3]),
              f'{_kept(cpu, ball)} of {n} kept')
        shiny = dict(Opacity=0.3, Specular_Level=2.0, Glossiness=20.0)
        cpu, _gpu = _agrees(f'{label}: Alpha 0.3 under a strong highlight, '
                            'the Specular term on (unchanged)',
                            _bi(**shiny), **_kw(rate, model))
        flat = _cpu(_bi(Transp_Specular=0.0, **shiny), **_kw(rate, model))
        check(f'{label}: ... where the CPU does not apply it either '
              '(unchanged)', 0 < _kept(cpu, ball) < n
              and np.array_equal(cpu[..., 3], flat[..., 3]),
              f'{_kept(cpu, ball)} of {n} kept')
    for model in ('GX_LIGHT', 'DS_FIXED'):
        cpu = _refuses(f'{model} at the Pixel rate (a light unit: the '
                       'pixel road): Transparency Fresnel 2.0', _fresnel(),
                       FRESNEL, **_kw('PIXEL', model))
        check(f'{model}: ... where the CPU does apply it (unchanged)',
              0 < _kept(cpu, ball) < n, f'{_kept(cpu, ball)} of {n} kept')


def test_b3_each_kind_of_pass_is_asked_its_own_question():
    """One probe serves three kinds of pass. The OPAQUE pass carries
    neither term, and is asked whether one is there. A transparent LAYER
    emits both from the bake, and is asked only whether the bake can be
    right: a slider that is one number is, a wired one is not. A ray
    HIT's alpha is coverage, and a hit never stipples: it is asked
    nothing, and a refusal there would take the frame of every mirror
    that can see such a material, on or off screen. A material no pixel
    shows is probed over its own triangles and its opaque pass is asked
    all the same -- left without a pass, by name, at no cost to the
    frame, and refused the first frame that shows it (test_d1)."""
    for label, graph, token in (
            ('a Transparency Fresnel', _fresnel(), FRESNEL),
            ('a Transparency Specular at Alpha 0.3', _bi(Opacity=0.3),
             SPECULAR)):
        bake, why = _probe(graph, **_kw())
        check(f'Screen Door, {label}: the opaque pass is refused',
              bake is None and token in why, why[:100])
        bake, why = _probe(graph, on_screen=False, **_kw())
        check(f'Screen Door, {label}: ... and so is the material probed '
              'off screen', bake is None and token in why, why[:100])
        bake, why = _probe(graph, secondary=True, **_kw())
        check(f'Screen Door, {label}: a hit pass is not asked (unchanged)',
              bake is not None, why[:100])
        bake, why = _probe(graph, on_screen=False, secondary=True, **_kw())
        check(f'Screen Door, {label}: ... nor one probed off screen, as a '
              'mirror sees it (unchanged)', bake is not None, why[:100])
    for mode in ('SORTED', 'ABUFFER'):
        bake, why = _probe(_fresnel(), **_kw(transparency=mode))
        check(f'{mode}, a Transparency Fresnel: the opaque pass is refused',
              bake is None and OPAQUE in why, why[:100])
        bake, why = _probe(_fresnel(), layer=True, **_kw(transparency=mode))
        check(f'{mode}, a Transparency Fresnel: a layer pass is not asked, '
              'and bakes the term it emits (unchanged)', bake is not None
              and bake.get('bi_transp_fresnel') == 2.0
              and bake.get('bi_transp_blend') == 1.25, why[:100])
        bake, why = _probe(_fresnel(), secondary=True,
                           **_kw(transparency=mode))
        check(f'{mode}, a Transparency Fresnel: a hit pass is not asked '
              '(unchanged)', bake is not None, why[:100])
        bake, why = _probe(_bi(Opacity=0.3), layer=True,
                           **_kw(transparency=mode))
        check(f'{mode}, a Transparency Specular at Alpha 0.3: a layer pass '
              'is not asked (unchanged)', bake is not None
              and bake.get('bi_spectra') == 1.0, why[:100])
        # (review) ... but a WIRED slider is not what a layer bakes
        for name, graph in (
                ('Transparency Fresnel',
                 _bi(*_MASK, Transp_Specular=0.0,
                     links={'Transp Fresnel': ['x4', 0]})),
                ('Transparency Blend',
                 _fresnel(*_MASK, links={'Transp Blend': ['x4', 0]})),
                ('Transparency Specular',
                 _bi(*_MASK, Opacity=0.3,
                     links={'Transp Specular': ['x4', 0]}))):
            bake, why = _probe(graph, layer=True, **_kw(transparency=mode))
            check(f'{mode}, a wired {name}: the layer pass is refused, by '
                  'the slider\'s name', bake is None
                  and f"node's {name} is wired" in why, why[:110])
            bake, why = _probe(graph, secondary=True,
                               **_kw(transparency=mode))
            check(f'{mode}, a wired {name}: a hit pass is not asked '
                  '(unchanged)', bake is not None, why[:100])
        # ... and a wire nothing reads is no reason: the Blend shapes a
        # Fresnel that is off, the Specular lifts an alpha that is 1
        for label, graph in (
                ('a wired Blend under a Transparency Fresnel of 0',
                 _bi(*_MASK, Transp_Specular=0.0,
                     links={'Transp Blend': ['x4', 0]})),
                ('a wired Specular at Alpha 1',
                 _bi(*_MASK, links={'Transp Specular': ['x4', 0]}))):
            bake, why = _probe(graph, layer=True, **_kw(transparency=mode))
            check(f'{mode}, {label}: the layer pass is not refused '
                  '(unchanged)', bake is not None, why[:100])


# -------------------------------------------------- (C) outside Screen Door


def test_c1_the_opaque_pass_of_the_blended_modes():
    """Outside Screen Door the frame pass writes no alpha of its own:
    the readback says 1.0 at every covered pixel, on the strength of the
    Alpha slider being inert. A Transparency Fresnel REPLACES the slider,
    so an Alpha of 1 says nothing: the CPU's opaque pass writes the
    Fresnel alpha (0.25 to 0.93 across the Ball) and the pass wrote 1.0
    on all 152 pixels. An export flags such a material see-through and
    its layers carry the term; a scene built by hand may leave it in the
    opaque pass."""
    ball = _ball()
    n = int(ball.sum())
    why = _alpha_reason(_fresnel())
    check('an export flags a Transparency Fresnel material see-through '
          '(unchanged)', why is not None and 'Transparency Fresnel' in why,
          str(why))
    for mode in ('SORTED', 'ABUFFER'):
        cpu = _refuses(f'{mode}: Transparency Fresnel 2.0 on a material '
                       'left in the opaque pass', _fresnel(), OPAQUE,
                       **_kw(transparency=mode))
        a = cpu[..., 3][ball]
        check(f'{mode}: ... whose alpha on the CPU is the Fresnel, not 1 '
              '(unchanged)', float(a.min()) < 0.5 < float(a.max()) < 1.0,
              f'{float(a.min()):.3f} to {float(a.max()):.3f}')
        _refuses(f'{mode}: ... wired to a mask the probe does not see',
                 _bi(*_MASK, Transp_Specular=0.0,
                     links={'Transp Fresnel': ['x4', 0]}), OPAQUE,
                 **_kw(transparency=mode))
        # a see-through material's opaque pass is not asked: no
        # fragment of it is in that pass, so its alpha there is in no
        # picture, and a refusal would only name the material for a
        # pass it never draws. Its layers emit the term
        flag = _exported(_fresnel())
        _agrees(f'{mode}: the same material flagged see-through, as an '
                'export flags it (unchanged)', _fresnel(), prep=flag,
                **_kw(transparency=mode))
        plans = _plans(_fresnel(), flag, **_kw(transparency=mode))
        check(f'{mode}: ... the plan still holds a pass for it (unchanged)',
              bool(plans) and not any(
                  1 in (atl.get('__unplanned') or {}) for atl in plans),
              str([atl.get('__unplanned') for atl in plans])[:160])
        check(f'{mode}: ... and its layers still shade on the driver, '
              'where the term is emitted (unchanged)',
              bool(plans) and all(
                  [p[0] for p in (atl.get('__layers') or ())] == [1]
                  and not atl.get('__layers_why') for atl in plans),
              str([atl.get('__layers_why') for atl in plans])[:160])
        # the corner road does not apply the Fresnel (test_b2)
        _agrees(f'{mode}, the Vertex rate: left in the opaque pass '
                '(unchanged)', _fresnel(), **_kw('VERTEX',
                                                 transparency=mode))
    note(f'the Ball is {n} pixels at {P.W} x {P.H}')


def test_c2_a_layer_bakes_a_slider_that_is_one_number():
    """(review) The layers of a see-through material emit both terms --
    from the BAKE: the Fresnel, its Blend and the Specular slider as one
    number each for the material, read at sixteen fragments. A slider
    wired to a texture or a mask is another number at another pixel, and
    where the sixteen happened to read one, the layers drew that one
    everywhere: an EXPORTED material (the exporter flags a wired
    Transparency Fresnel see-through) under the default transparency
    mode, 1.11 from the CPU's frame on 22 pixels of the Ball, and for a
    wired Transparency Specular 1.84 on 33. Older than this change,
    which had said of such a material that its layers carry the term.
    The layers of a material with a wired slider shade on the CPU now,
    by the slider's name; the opaque frame keeps its driver."""
    shiny = dict(Opacity=0.3, Specular_Level=2.0, Glossiness=20.0)
    wired = (
        ('Transparency Fresnel',
         _bi(*_below(-0.7), Transp_Specular=0.0,
             links={'Transp Fresnel': ['x4', 0]})),
        ('Transparency Blend',
         _fresnel(*_below(-0.7), links={'Transp Blend': ['x4', 0]})),
        ('Transparency Specular',
         _bi(*_below(-0.6), links={'Transp Specular': ['x4', 0]}, **shiny)))
    for name, graph in wired:
        why = _alpha_reason(graph)
        check(f'an export flags a material with a wired {name} see-through '
              '(unchanged)', why is not None, str(why))
    for mode in ('SORTED', 'ABUFFER'):
        for name, graph in wired:
            _layers_refused(f'{mode}: a see-through material whose {name} '
                            'is wired to a mask the probe does not see',
                            graph, name, **_kw(transparency=mode))
        # one number is what a layer bakes: unwired, or a Value node
        for label, graph in (
                ('Transparency Fresnel 2.0', _fresnel()),
                ('Alpha 0.3 under a strong highlight, as the node is '
                 'added', _bi(**shiny)),
                ('a Transparency Fresnel fed by a Value node at 2',
                 _bi(_value(2.0), Transp_Specular=0.0,
                     links={'Transp Fresnel': ['val', 0]}))):
            prep = _exported(graph)
            _agrees(f'{mode}: {label}, see-through (unchanged)', graph,
                    prep=prep, **_kw(transparency=mode))
            plans = _plans(graph, prep, **_kw(transparency=mode))
            check(f'{mode}: ... its layers on the driver (unchanged)',
                  bool(plans) and all(
                      [q[0] for q in (atl.get('__layers') or ())] == [1]
                      and not atl.get('__layers_why') for atl in plans),
                  str([atl.get('__layers_why') for atl in plans])[:120])


# ---------------------------------------------------------- (D) the plan


def _then(first, second, **kw):
    """The driver road's frame of the scene `second` describes, drawn
    right after the one `first` describes with the plan cache kept (what
    a slider drag is), its verdict, how many plans were hits -- and the
    CPU device's frame of that second scene. Each is (graph, prep)."""
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            P._render({1: first[0]}, 'GPU', prep=first[1], **kw)
            hits = GS.PLAN_STATS['hit']
            gpu, v = P._render({1: second[0]}, 'GPU', prep=second[1], **kw)
            hits = GS.PLAN_STATS['hit'] - hits
        finally:
            GS._PLAN_CACHE.clear()
    cpu = P._render({1: second[0]}, 'CPU', prep=second[1], **kw)[0]
    return cpu, gpu, v, hits


def test_d1_a_plan_is_good_for_the_alpha_it_was_made_for():
    """A plan is kept under a signature of everything it reads, and a
    frame whose signature it matches is drawn from it without a probe.
    What these refusals read -- the node's sockets, the transparency
    mode, the shading rate, the see-through flag -- must each be in it,
    or a slider dragged off 0 is drawn by the plan made at 0."""
    plain = _bi(Opacity=0.3, Transp_Specular=0.0)
    for label, second, token, kw in (
            ('Screen Door: a Transparency Fresnel dragged off 0',
             _fresnel(Opacity=0.3), FRESNEL, _kw()),
            ('Screen Door: a Transparency Specular dragged off 0',
             _bi(Opacity=0.3, Transp_Specular=1.0), SPECULAR, _kw())):
        cpu, gpu, v, hits = _then((plain, None), (second, None), **kw)
        why = str(v.get('why') or '')
        check(f'{label} is a new question, refused by name',
              v.get('engaged') is False and token in why and hits == 0,
              f'engaged {v.get("engaged")}, {hits} plan hit(s) {why[:80]}')
        check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
              np.array_equal(cpu, gpu),
              f'{float(np.abs(gpu - cpu).max()):.3g} apart')
    # ... and the cache is still a cache: the same material twice
    cpu, gpu, v, hits = _then((plain, None), (plain, None), **_kw())
    check('... and the same material twice is one plan (unchanged)',
          hits == 1 and v.get('engaged') is True
          and float(np.abs(gpu - cpu).max()) <= TOL, f'{hits} plan hit(s)')
    # the see-through flag decides whether the opaque gate asks at all
    g = _fresnel()
    cpu, gpu, v, hits = _then((g, _exported(g)), (g, None),
                              **_kw(transparency='SORTED'))
    why = str(v.get('why') or '')
    check('Sorted Blend: the see-through flag taken off a Transparency '
          'Fresnel material is a new question, refused by name',
          v.get('engaged') is False and OPAQUE in why and hits == 0,
          f'engaged {v.get("engaged")}, {hits} plan hit(s) {why[:80]}')
    check('... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu),
          f'{float(np.abs(gpu - cpu).max()):.3g} apart')
    # a plan holds no camera: one made while no pixel showed the
    # material leaves it without a pass, by name, and keeps the frame on
    # the driver; the first frame that shows it plans again and refuses
    g = _fresnel()
    for mode, token in (('STIPPLE', FRESNEL), ('SORTED', OPAQUE),
                        ('ABUFFER', OPAQUE)):
        kw = _kw(transparency=mode)
        hidden = _plans(g, _aside, **kw)
        c0, g0, v0 = P._pair(g, prep=_aside, **kw)
        check(f'{mode}: off screen, a Transparency Fresnel material does '
              'not cost the frame its driver, and is named',
              v0.get('engaged') is True
              and float(np.abs(g0 - c0).max()) <= TOL and bool(hidden)
              and all(token in str((atl.get('__unplanned') or {}).get(1))
                      for atl in hidden),
              f'engaged {v0.get("engaged")}, '
              f'{str([atl.get("__unplanned") for atl in hidden])[:90]}')
        cpu, gpu, v, hits = _then((g, _aside), (g, None), **kw)
        why = str(v.get('why') or '')
        check(f'{mode}: ... and the first frame that shows it is refused '
              'by name, not drawn from that plan', v.get('engaged') is False
              and token in why and hits == 0,
              f'engaged {v.get("engaged")}, {hits} plan hit(s) {why[:80]}')
        check(f'{mode}: ... the CPU\'s frame, bit for bit',
              np.array_equal(cpu, gpu),
              f'{float(np.abs(gpu - cpu).max()):.3g} apart')
    # the transparency mode: Transparency None's plan (the gate asks
    # nothing there) is not Screen Door's
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            _i, v1 = P._render({1: g}, 'GPU', **_kw(transparency='NONE'))
            hits = GS.PLAN_STATS['hit']
            _i, v2 = P._render({1: g}, 'GPU', **_kw())
            hits = GS.PLAN_STATS['hit'] - hits
        finally:
            GS._PLAN_CACHE.clear()
    check('Transparency None\'s plan is not served to Screen Door',
          v1.get('engaged') is True and v2.get('engaged') is False
          and FRESNEL in str(v2.get('why')) and hits == 0,
          f'{v1.get("engaged")} / {v2.get("engaged")}, {hits} plan hit(s)')
    # the rate: the Vertex rate's plan (test_b2) is not the Pixel rate's
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            _i, v1 = P._render({1: g}, 'GPU', **_kw('VERTEX'))
            _i, v2 = P._render({1: g}, 'GPU', **_kw('PIXEL'))
        finally:
            GS._PLAN_CACHE.clear()
    check('Screen Door: the Vertex rate\'s plan is not served to the Pixel '
          'rate', v1.get('engaged') is True and v2.get('engaged') is False
          and FRESNEL in str(v2.get('why')),
          f'{v1.get("engaged")} / {v2.get("engaged")}')


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R255: the Blender Internal node\'s alpha in the opaque pass')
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
    print(f'all {len(tests)} R255 Blender Internal alpha tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
