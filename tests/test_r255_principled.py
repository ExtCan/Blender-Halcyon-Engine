"""R255: Blender's own default material shades on the driver.

The real-time viewport (test_r255_realtime) replays a frame the graphics
card shaded. Until this round ONE Principled BSDF in a scene -- which is
any scene nobody converted -- sent the whole frame to CPU shading on
Device: GPU, by name ("no GLSL emitter for ShaderNodeBsdfPrincipled"),
so the road this round builds could not arm for the scenes people open.

Giving the node an emitter put a second question on the table: the frame
pass carries ONE colour chain per material, and a blend of shader nodes
(Mix Shader, Add Shader, the Max compound materials) blends whatever
colour each node carries. Measured on the tree before this round, with
the driver's own pass run by the simulator against the CPU's frame:

    Mix (Glossy, Diffuse) at 0.5          0.45 apart, every pixel of it
    Add (Diffuse, Diffuse)                1.14
    Mix (Diffuse, Transparent), None      0.54
    Mix (master, Glossy)                  0.36 in the highlight
    Max Shellac (Diffuse, Diffuse)        0.57

-- frames that ENGAGED and drew another picture, since the Glossy emitter
existed. A Principled leaf would have joined them. Each test below fails
on the tree before this round:

    (P) the Principled BSDF      shades on the driver where it is the
                                 spec/gloss pair, the CPU's frame; what
                                 one chain cannot carry is refused by
                                 name, from the node's own sockets
    (Q) blends of shader nodes   the ones that drew another picture
                                 refuse by name and shade on the CPU;
                                 the ones the chain does carry still
                                 shade on the driver, the CPU's frame
    (R) real time                a Principled scene arms, and its moving
                                 frame is the standard road's

The round was read again before it was called done, and the reading found
four more things in this file's ground (tests p4, q4 to q7, each failing
on the tree the reviewers read): the decal combines were handed the
colour chain's alpha where the CPU hands them the surface's; a blend
weighed PER PIXEL -- by a mask, a normal, a facing -- baked one side's
numbers for the whole surface whenever the sixteen probed fragments saw
one side only, and kept them for every later view of the plan; a lone
side under such a weight was painted over the empty one; and a compound
with nothing wired into it drew black where the CPU draws the fallback
surface. And the rule had gone too far in one direction: an amount held
at an end is no blend, for every compound and not for the Mix Shader
alone.

One item was left open then and is held by tests q12 to q16: a shader
node's OWN linked socket. A Specular BSDF's Specular colour, a Glossy
BSDF's Roughness, any socket of a master shader inside a blend -- a field
the pass bakes as one number, fed by something the sixteen fragments read
as one value -- engaged with that value and kept it for every later view
(1.705 from the CPU's frame on 56 pixels). It is read from the node tree
now (gpu/shade._socket_block): refused by name where the socket can vary
and the pass bakes the field, on the driver where it cannot, where the
pass carries it per pixel, and at the Vertex and Face rates, where the
pass is handed its alpha and no more. tests/fuzz_r255_trees.py draws the
trees nobody thought of.

What that generator found first is held by tests q17 to q19: a master
shader a blend holds at ZERO WEIGHT. Mix Shader at Fac 1 of (a Halcyon
Shader, a Diffuse BSDF) was not the Diffuse BSDF alone on Device: CPU
(1.674 apart on 136 of the Ball's 152 pixels): the collapse of the closure
weighed a master's fields by a share of nothing, and every one read 0;
and a lobe that weighed nothing still named the model, the normal's
carrier and -- before any closure was read -- the material's shading
rate, wire carve and combine. A master lobe at zero weight contributes
nothing now: per pixel (a pixel no master lobe reaches is its plain
lobes' own surface) and per material (an amount the tree holds at an end
drops its side: nodeeval.DROPPED, dropped_inputs).

    python -m halcyon.tests.test_r255_principled
"""
import re
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from .scenebuild import checker_image, demo_scene, look_at_matrix
from ..core import nodeeval as NE
from ..core import raster
from ..core import render as R
from ..core.nodeeval import Closure, GraphEvaluator, ShadeContext
from ..core.scene import Camera, ImageBuffer, Material, clip_road
from ..core.settings import RenderSettings
from ..gpu import emit as EM
from ..gpu import material as GM
from ..gpu import shade as GS

FAILS = []
W, H = 64, 48
#: the driver's pass (the simulator's float32) against the CPU's frame:
#: the widest any case below measures is 3.4e-05, in a glossy highlight;
#: the pictures this file is about were 0.2 to 2.2 apart
TOL = 1e-4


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


def _sk(name, kind, default, link=None):
    return {'name': name, 'type': kind, 'default': default, 'link': link}


def _out(nodes, link):
    nodes = dict(nodes)
    nodes['out'] = {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial',
                    'props': {},
                    'inputs': [_sk('Surface', 'SHADER', None, list(link))],
                    'outputs': []}
    return {'output': 'out', 'nodes': nodes}


_IMAGE = {'id': 'tex', 'bl_idname': 'ShaderNodeTexImage',
          'props': {'image': 'checker', 'interpolation': 'Closest'},
          'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0])],
          'outputs': [{'name': 'Color', 'type': 'RGBA'},
                      {'name': 'Alpha', 'type': 'VALUE'}]}
_VALUE = {'id': 'val', 'bl_idname': 'ShaderNodeValue',
          'props': {'value': 0.4}, 'inputs': [],
          'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
_RGB = {'id': 'rgb', 'bl_idname': 'ShaderNodeRGB',
        'props': {'value': [0.2, 0.9, 0.3, 1.0]}, 'inputs': [],
        'outputs': [{'name': 'Color', 'type': 'RGBA'}]}
#: a clock: one value for the whole surface, another in every frame
_CLOCK = {'id': 'osc', 'bl_idname': 'HALCYON_OscillatorNode',
          'props': {'wave': 'SAW'},
          'inputs': [_sk('Speed', 'VALUE', 0.25), _sk('Phase', 'VALUE', 0.0),
                     _sk('Min', 'VALUE', 0.0), _sk('Max', 'VALUE', 1.0)],
          'outputs': [{'name': 'Value', 'type': 'VALUE'}]}


def _principled(nid='p', base=(0.8, 0.3, 0.2, 1.0), tex=False, old=False,
                **over):
    """A Principled BSDF node the way the exporter writes one. `over`
    sets a socket (underscores for spaces); a LIST value links it.
    `old` spells the sockets the way Blender 3.x did."""
    vals = {'Metallic': 0.0, 'Roughness': 0.5, 'IOR': 1.45, 'Alpha': 1.0,
            'Specular IOR Level': 0.5, 'Transmission Weight': 0.0,
            'Emission Strength': 0.0, 'Anisotropic': 0.0}
    links = {}
    for k, v in over.items():
        k = k.replace('_', ' ')
        if isinstance(v, list):
            links[k] = v
        else:
            vals[k] = v
    spell = {'Specular IOR Level': 'Specular',
             'Transmission Weight': 'Transmission',
             'Emission Color': 'Emission'} if old else {}
    ins = [_sk('Base Color', 'RGBA', list(base), ['tex', 0] if tex else None)]
    for k in ('Metallic', 'Roughness', 'IOR', 'Alpha'):
        ins.append(_sk(k, 'VALUE', vals[k], links.get(k)))
    ins.append(_sk('Normal', 'VECTOR', [0, 0, 0], links.get('Normal')))
    for k in ('Specular IOR Level', 'Transmission Weight', 'Anisotropic'):
        ins.append(_sk(spell.get(k, k), 'VALUE', vals[k], links.get(k)))
    ins.append(_sk(spell.get('Emission Color', 'Emission Color'), 'RGBA',
                   [1, 1, 1, 1]))
    ins.append(_sk('Emission Strength', 'VALUE', vals['Emission Strength'],
                   links.get('Emission Strength')))
    return {'id': nid, 'bl_idname': 'ShaderNodeBsdfPrincipled',
            'props': {'distribution': 'GGX', 'subsurface_method': 'BURLEY'},
            'inputs': ins, 'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}


def _lone(node, *extra):
    nodes = {node['id']: node}
    for e in extra:
        nodes[e['id']] = e
    return _out(nodes, [node['id'], 0])


def _bsdf(nid, idname, **ins):
    return {'id': nid, 'bl_idname': idname, 'props': {},
            'inputs': [_sk(k.replace('_', ' '),
                           'RGBA' if isinstance(v, tuple) else 'VALUE',
                           list(v) if isinstance(v, tuple) else v)
                       for k, v in ins.items()],
            'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}


def _diffuse(nid, color=(0.1, 0.7, 0.2, 1.0)):
    return _bsdf(nid, 'ShaderNodeBsdfDiffuse', Color=color, Roughness=0.0)


def _glossy(nid, color=(0.9, 0.2, 0.9, 1.0)):
    return _bsdf(nid, 'ShaderNodeBsdfGlossy', Color=color, Roughness=0.3,
                 Anisotropy=0.0, Rotation=0.0)


def _metallic(nid, color=(0.9, 0.6, 0.2, 1.0)):
    return _bsdf(nid, 'ShaderNodeBsdfMetallic', Base_Color=color,
                 Roughness=0.3)


def _specular(nid, color=(0.2, 0.5, 0.8, 1.0)):
    return _bsdf(nid, 'ShaderNodeEeveeSpecular', Base_Color=color,
                 Specular=(1.0, 0.9, 0.7, 1.0), Roughness=0.25)


def _transparent(nid, color=(1.0, 1.0, 1.0, 1.0)):
    return _bsdf(nid, 'ShaderNodeBsdfTransparent', Color=color)


def _master(nid, color=(1.0, 0.1, 0.1, 1.0)):
    ins = [_sk('Diffuse Color', 'RGBA', list(color)),
           _sk('Diffuse Level', 'VALUE', 1.0),
           _sk('Specular Color', 'RGBA', [1, 1, 1, 1]),
           _sk('Specular Level', 'VALUE', 0.5),
           _sk('Glossiness', 'VALUE', 40.0), _sk('Roughness', 'VALUE', 0.3),
           _sk('Ambient', 'VALUE', 1.0),
           _sk('Self-Illumination', 'RGBA', [0, 0, 0, 1]),
           _sk('Opacity', 'VALUE', 1.0), _sk('IOR', 'VALUE', 1.45),
           _sk('Anisotropy', 'VALUE', 0.0),
           _sk('Anisotropic Rotation', 'VALUE', 0.0),
           _sk('Metalness', 'VALUE', 0.0), _sk('Soften', 'VALUE', 0.0),
           _sk('Reflection', 'VALUE', 0.0), _sk('Translucency', 'VALUE', 0.0),
           _sk('Toon Size', 'VALUE', 0.5), _sk('Toon Smooth', 'VALUE', 0.05),
           _sk('Rim Amount', 'VALUE', 0.0), _sk('Normal', 'VECTOR', [0, 0, 0])]
    return {'id': nid, 'bl_idname': 'HALCYON_ShaderNode',
            'props': {'model': 'PHONG'}, 'inputs': ins,
            'outputs': [{'name': 'Surface', 'type': 'SHADER'},
                        {'name': 'BSDF', 'type': 'SHADER'}]}


def _tree(root, *nodes):
    """A graph of `nodes` whose Surface is the output of `root`."""
    table = {}
    for n in (root,) + nodes:
        table[n['id']] = n
    return _out(table, [root['id'], 0])


def _mix(a, b, fac=0.5, nid='m', fac_link=None):
    """(the Mix Shader node, its two sides): `a` / `b` are nodes, or None
    for an empty socket; `fac_link` wires the Fac."""
    return {'id': nid, 'bl_idname': 'ShaderNodeMixShader', 'props': {},
            'inputs': [_sk('Fac', 'VALUE', fac, fac_link),
                       _sk('Shader', 'SHADER', None, a and [a['id'], 0]),
                       _sk('Shader', 'SHADER', None, b and [b['id'], 0])],
            'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}


def _add(a, b, nid='m'):
    return {'id': nid, 'bl_idname': 'ShaderNodeAddShader', 'props': {},
            'inputs': [_sk('Shader', 'SHADER', None, a and [a['id'], 0]),
                       _sk('Shader', 'SHADER', None, b and [b['id'], 0])],
            'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}


def _max(idname, sides, nid='m', props=None, links=None, **values):
    """One of the Max compound materials: `sides` is ((socket, node or
    None), ...), `values` its plain sockets, `links` {socket: link} for
    the ones that are wired."""
    ins = [_sk(name, 'SHADER', None, n and [n['id'], 0]) for name, n in sides]
    links = links or {}
    ins += [_sk(k.replace('_', ' '), 'VALUE', v,
                links.get(k.replace('_', ' '))) for k, v in values.items()]
    return {'id': nid, 'bl_idname': idname, 'props': dict(props or {}),
            'inputs': ins, 'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}


def _blend(a, b, amount=0.5, **kw):
    return _max('HALCYON_MaxBlendNode', (('Material 1', a), ('Material 2', b)),
                Mix_Amount=amount, Lower=0.25, Upper=0.75, **kw)


def _shellac(a, b, k=0.5, **kw):
    return _max('HALCYON_MaxShellacNode', (('Base', a), ('Shellac', b)),
                Color_Blend=k, **kw)


def _composite(base, layer, mode='MIX', second=None, amount=0.5, **kw):
    sides = [('Base', base), ('Material 1', layer)]
    vals = {'Amount_1': amount}
    if second is not None:
        sides.append(('Material 2', second))
        vals['Amount_2'] = 0.5
    return _max('HALCYON_MaxCompositeNode', tuple(sides),
                props={'mode1': mode, 'mode2': 'MIX'}, **dict(vals, **kw))


def _topbottom(top, bottom, position=0.5, blend=0.0):
    return _max('HALCYON_MaxTopBottomNode', (('Top', top), ('Bottom', bottom)),
                Position=position, Blend=blend)


def _doublesided(facing, back, translucency=0.0):
    return _max('HALCYON_MaxDoubleSidedNode',
                (('Facing', facing), ('Back', back)),
                Translucency=translucency)


#: a mask by world position: Geometry -> Separate XYZ -> x > threshold.
#: At -0.5 it covers 11 of the demo Ball's 152 pixels at 64 x 48 and none
#: of the sixteen fragments the frame probe draws; at -0.9, 81 of them
_GEO = {'id': 'geo', 'bl_idname': 'ShaderNodeNewGeometry', 'props': {},
        'inputs': [], 'outputs': [{'name': 'Position', 'type': 'VECTOR'},
                                  {'name': 'Normal', 'type': 'VECTOR'}]}
_SEP = {'id': 'sep', 'bl_idname': 'ShaderNodeSeparateXYZ', 'props': {},
        'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0], ['geo', 0])],
        'outputs': [{'name': 'X', 'type': 'VALUE'},
                    {'name': 'Y', 'type': 'VALUE'},
                    {'name': 'Z', 'type': 'VALUE'}]}


def _gt(thr):
    return {'id': 'gt', 'bl_idname': 'ShaderNodeMath',
            'props': {'operation': 'GREATER_THAN'},
            'inputs': [_sk('Value', 'VALUE', 0.5, ['sep', 0]),
                       _sk('Value', 'VALUE', thr)],
            'outputs': [{'name': 'Value', 'type': 'VALUE'}]}


def _masked(a, b, thr=-0.5):
    """Mix Shader (a, b) whose Fac is the mask x > thr."""
    return _tree(_mix(a, b, fac_link=['gt', 0]), a, b, _GEO, _SEP, _gt(thr))


def _with(node, **sockets):
    """A copy of `node` with some sockets' defaults replaced (by socket
    name, underscores for spaces) and, under `props`, its properties."""
    out = dict(node, props=dict(node.get('props', {}),
                                **sockets.pop('props', {})))
    want = {k.replace('_', ' '): v for k, v in sockets.items()}
    out['inputs'] = [dict(sk, default=want[sk['name']])
                     if sk['name'] in want else sk for sk in node['inputs']]
    missing = set(want) - {sk['name'] for sk in node['inputs']}
    if missing:
        raise KeyError(f'no socket called {sorted(missing)}')
    return out


def _link(node, links=None, **more):
    """A copy of `node` with some sockets LINKED: `links` by socket name
    (or identifier), `more` by name with underscores for spaces."""
    want = dict(links or {})
    want.update({k.replace('_', ' '): v for k, v in more.items()})
    hit = set()
    ins = []
    for sk in node['inputs']:
        key = sk['name'] if sk['name'] in want else sk.get('identifier')
        if key in want:
            hit.add(key)
            sk = dict(sk, link=list(want[key]))
        ins.append(sk)
    if set(want) - hit:
        raise KeyError(f'no socket called {sorted(set(want) - hit)}')
    return dict(node, inputs=ins)


def _math(nid, operation, a, b=0.5, c=0.0):
    """A Math node: `a`, `b`, `c` are numbers, or links."""
    return {'id': nid, 'bl_idname': 'ShaderNodeMath',
            'props': {'operation': operation},
            'inputs': [_sk('Value', 'VALUE', 0.5 if isinstance(v, list) else v,
                           v if isinstance(v, list) else None)
                       for v in (a, b, c)],
            'outputs': [{'name': 'Value', 'type': 'VALUE'}]}


def _nodes_of(*maybe):
    return tuple(n for n in maybe if n is not None)


# ------------------------------------------------------------------ frames


def _render(graphs, device_name, prep=None, size=None, **kw):
    """`prep(scene, settings)` runs on the built scene before the frame
    (an image to add, a camera to move); `size` is (width, height)."""
    st = RenderSettings()
    st.resolution_x, st.resolution_y = size or (W, H)
    st.threads = 1
    for k, v in kw.items():
        if not hasattr(st, k):
            raise AttributeError(f'no setting called {k}')
        setattr(st, k, v)
    st.render_device = device_name
    sc = demo_scene(st, with_texture=True)
    for mi, g in graphs.items():
        sc.materials[mi] = Material(name=f'P{mi}', index=sc.materials[mi].index,
                                    graph=g)
    if prep is not None:
        prep(sc, st)
    R.clear_caches()
    img = np.asarray(R.render(sc, st), np.float32)
    return img, dict(R.LAST_GPU_VERDICT)


def _pair(graph, **kw):
    """(the CPU device's frame, the driver road's frame, its verdict) for
    `graph` on the Ball -- or on the materials a dict names."""
    graphs = graph if isinstance(graph, dict) and 'nodes' not in graph \
        else {1: graph}
    cpu, _v = _render(graphs, 'CPU', **kw)
    with fakedevice.installed():
        gpu, verdict = _render(graphs, 'GPU', **kw)
    return cpu, gpu, verdict


def _agrees(label, graph, **kw):
    cpu, gpu, v = _pair(graph, **kw)
    d = float(np.abs(gpu - cpu).max())
    return check(f'{label}: shades on the driver, the CPU\'s frame',
                 v.get('engaged') is True and d <= TOL,
                 f'engaged {v.get("engaged")}, {d:.2e} apart'
                 + (f' ({str(v.get("why"))[:90]})' if v.get('why') else ''))


def _refuses(label, graph, token, **kw):
    cpu, gpu, v = _pair(graph, **kw)
    why = str(v.get('why') or '')
    check(f'{label}: refused by name', v.get('engaged') is False
          and token in why, why[:150])
    check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))


# --------------------------------------------------------- (P) Principled


def test_p1_a_principled_material_shades_on_the_driver():
    check('the node has an emitter',
          'ShaderNodeBsdfPrincipled' in EM.EMITTERS)
    _agrees('a Principled BSDF as Blender adds it', _lone(_principled()))
    _agrees('every material of the scene a Principled BSDF',
            {0: _lone(_principled(base=(0.6, 0.6, 0.55, 1.0))),
             1: _lone(_principled()),
             2: _lone(_principled(base=(0.2, 0.4, 0.8, 1.0)))})
    _agrees('an image on Base Color', _lone(_principled(tex=True), _IMAGE))
    _agrees('Roughness 0.15', _lone(_principled(Roughness=0.15)))
    _agrees('Roughness 0.9', _lone(_principled(Roughness=0.9)))
    _agrees('Specular 0', _lone(_principled(Specular_IOR_Level=0.0)))
    _agrees('Specular 1', _lone(_principled(Specular_IOR_Level=1.0)))
    _agrees('the sockets as Blender 3.x spelled them',
            _lone(_principled(old=True, Specular_IOR_Level=0.8)))
    _agrees('... with an Emission Strength no lobe answers there',
            _lone(_principled(old=True, Emission_Strength=2.0)))
    _agrees('Metallic 0.4 over a plain colour',
            _lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=0.4)))
    _agrees('Metallic 1 over a plain colour',
            _lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=1.0)))
    _agrees('Metallic 1 over an image (the chain IS the highlight)',
            _lone(_principled(tex=True, Metallic=1.0), _IMAGE))
    _agrees('with ray-traced shadows', _lone(_principled()),
            shadow_default='RAY')
    _agrees('with shadows off', _lone(_principled()), shadows=False)
    # the chain is LIVE: another Base Color is another picture
    _c, red, _v = _pair(_lone(_principled(base=(0.9, 0.1, 0.1, 1.0))))
    _c, blue, _v = _pair(_lone(_principled(base=(0.1, 0.1, 0.9, 1.0))))
    check('the Base Color reaches the driver\'s picture',
          float(np.abs(red - blue).max()) > 0.2,
          f'{float(np.abs(red - blue).max()):.3f}')


def test_p2_what_one_chain_cannot_carry_is_refused_by_name():
    _refuses('Transmission', _lone(_principled(Transmission_Weight=0.5)),
             'GLASS')
    _refuses('Emission Strength', _lone(_principled(Emission_Strength=2.0)),
             'EMISSION')
    _refuses('Alpha below 1', _lone(_principled(Alpha=0.5)), 'opacity')
    _refuses('a linked Metallic',
             _lone(_principled(Metallic=['val', 0]), _VALUE),
             'a Principled BSDF with a linked Metallic')
    _refuses('a linked Roughness',
             _lone(_principled(Roughness=['val', 0]), _VALUE),
             'a Principled BSDF with a linked Roughness')
    _refuses('a linked Specular',
             _lone(_principled(Specular_IOR_Level=['val', 0]), _VALUE),
             'a Principled BSDF with a linked Specular IOR Level')
    _refuses('a Metallic past 1',
             _lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=2.0)),
             'Metallic outside 0 to 1')
    _refuses('an image on Base Color under Metallic 0.5',
             _lone(_principled(tex=True, Metallic=0.5), _IMAGE), 'specular')


class _Em:
    """What e_bsdf_principled asks of an Emitter, and nothing else."""

    def input(self, node, name, gtype):
        return f'<{name}>'

    def tmp(self, gtype, expr):
        return expr, gtype


def test_p3_the_emitter_reads_its_fences_from_the_sockets():
    """The frame probe looks at sixteen fragments; a lobe or a second
    per-pixel colour somewhere else on the surface must not get past the
    EMITTER, which reads the node itself."""
    def said(node):
        try:
            return EM.e_bsdf_principled(_Em(), node, 0)
        except EM.Unsupported as exc:
            return str(exc)

    check('the chain it writes is the Base Color',
          said(_principled()) == ('<Base Color>', EM.VEC4),
          str(said(_principled())))
    for label, node, token in (
            ('Transmission above 0', _principled(Transmission_Weight=0.2),
             'Transmission (a glass lobe)'),
            ('a linked Transmission',
             _principled(Transmission_Weight=['val', 0]),
             'Transmission (a glass lobe)'),
            ('Transmission, spelled the old way',
             _principled(old=True, Transmission_Weight=0.2),
             'Transmission (a glass lobe)'),
            ('Emission Strength above 0', _principled(Emission_Strength=1.0),
             'Emission (Emission Strength above 0)'),
            ('a linked Emission Strength',
             _principled(Emission_Strength=['val', 0]),
             'Emission (Emission Strength above 0)'),
            ('Alpha below 1', _principled(Alpha=0.99), 'Alpha'),
            ('a linked Alpha', _principled(Alpha=['tex', 1]), 'Alpha'),
            ('a linked Metallic', _principled(Metallic=['val', 0]),
             'a linked Metallic'),
            ('a linked Roughness', _principled(Roughness=['val', 0]),
             'a linked Roughness'),
            ('a linked Specular', _principled(Specular_IOR_Level=['val', 0]),
             'a linked Specular IOR Level'),
            ('a linked Specular, spelled the old way',
             _principled(old=True, Specular_IOR_Level=['val', 0]),
             'a linked Specular IOR Level'),
            ('a linked Anisotropic', _principled(Anisotropic=['val', 0]),
             'a linked Anisotropic'),
            ('a linked Normal', _principled(Normal=['bump', 0]),
             'a linked Normal'),
            ('an image under Metallic 0.5',
             _principled(tex=True, Metallic=0.5),
             'a linked Base Color under Metallic between 0 and 1'),
            ('a Metallic past 1', _principled(Metallic=1.5),
             'Metallic outside 0 to 1'),
            ('a Metallic below 0', _principled(Metallic=-0.2),
             'Metallic outside 0 to 1')):
        got = said(node)
        check(f'{label}: refused by the emitter, by name',
              isinstance(got, str) and token in got
              and got.startswith('a Principled BSDF with '), str(got))
    for label, node in (
            ('an image under Metallic 0', _principled(tex=True)),
            ('an image under Metallic 1', _principled(tex=True, Metallic=1.0)),
            ('a plain colour under Metallic 0.5', _principled(Metallic=0.5)),
            ('an Emission Strength beside the 3.x sockets (the CPU adds '
             'that lobe for the 4.x pair alone)',
             _principled(old=True, Emission_Strength=1.0)),
            ('no Emission sockets at all', dict(
                _principled(), inputs=[s for s in _principled()['inputs']
                                       if not s['name'].startswith('Emission')]))):
        check(f'{label}: emitted', said(node) == ('<Base Color>', EM.VEC4),
              str(said(node)))


def _rgba_checker(sc, _st):
    """The scene's checker with an alpha channel that means something:
    0.25 on its dark squares."""
    px = checker_image()
    px[px[:, :, 0] < 0.5, 3] = 0.25
    sc.images['rgba'] = ImageBuffer(name='rgba', pixels=px)


_IMAGE_RGBA = dict(_IMAGE, props=dict(_IMAGE['props'], image='rgba'))


def test_p4_the_decal_combines_read_the_surfaces_alpha():
    """Three combines read an alpha per pixel: Decal (Nintendo DS), Decal
    by texel alpha, Blend by texel alpha (N64). On the CPU it is the
    albedo pass's fourth channel -- the SURFACE's alpha after the alpha
    law, which an opaque material answers with 1.0. The frame pass
    handed them the colour chain's own alpha instead: a Base Color whose
    alpha was 0.3, or an image with an alpha channel on it, drew 0.56 to
    0.64 from the CPU's frame on every such texel. New for the
    Principled; a Diffuse BSDF and every master shader had done so since
    the combines arrived."""
    faint = (0.8, 0.3, 0.2, 0.3)
    for model in ('DS_DECAL', 'DECAL_ALPHA', 'N64_BLENDRGBA'):
        _agrees(f'{model}: a Principled whose Base Color carries alpha 0.3',
                _lone(_principled(base=faint)), force_model=model)
        _agrees(f'{model}: ... an image with an alpha channel on it',
                _lone(_principled(tex=True), _IMAGE_RGBA),
                force_model=model, prep=_rgba_checker)
        _agrees(f'{model}: a Diffuse BSDF in that colour',
                _lone(_diffuse('d', faint)), force_model=model)
        _agrees(f'{model}: a Halcyon Shader in that colour',
                _lone(_master('m', faint)), force_model=model)
        # under Screen Door the CPU hands the combine the stipple's own
        # bit, so the pass computes it before the combine: a Halcyon
        # Shader at Opacity 0.5 was 0.90 from the CPU's frame
        _agrees(f'{model} under Screen Door: a Halcyon Shader at Opacity '
                '0.5', _lone(_with(_master('m'), Opacity=0.5)),
                force_model=model, transparency='STIPPLE',
                shading_rate='VERTEX')
    _agrees('DS_DECAL under the N64 noise stipple: an opaque Halcyon '
            'Shader', _lone(_master('m')), force_model='DS_DECAL',
            transparency='STIPPLE', stipple_pattern='N64_NOISE',
            shading_rate='VERTEX')
    # what never read that alpha does not move
    for model in ('NONE', 'PS1_MODULATE', 'N64_SHADE'):
        _agrees(f'{model}: no alpha is read, and nothing moved',
                _lone(_principled(tex=True), _IMAGE_RGBA),
                force_model=model, prep=_rgba_checker)
    # ... and the alpha is still a live thing where the surface has one:
    # Opacity 0.5 under Screen Door is another picture than Opacity 1
    _c, a, _v = _pair(_lone(_with(_master('m'), Opacity=0.5)),
                      force_model='DS_DECAL', transparency='STIPPLE',
                      shading_rate='VERTEX')
    _c, b, _v = _pair(_lone(_master('m')), force_model='DS_DECAL',
                      transparency='STIPPLE', shading_rate='VERTEX')
    # (second review: on the COLOUR alone. Over all four channels this
    # passed when the combine read nothing -- the pass's tail writes the
    # stipple bit into alpha whatever the combine is handed)
    check('the surface\'s own alpha reaches the combine',
          float(np.abs(a - b)[..., :3].max()) > 0.2,
          f'{float(np.abs(a - b)[..., :3].max()):.3f} in rgb')
    # ---- (second review) the bit is the CPU's for Clip+Blend too: the
    # alpha law keeps such a material's sub-threshold alpha and stipples
    # THAT, where the pass wrote a hard 0 (the CPU kept 69 pixels of the
    # Ball, the driver none -- at every rate, on 1.92 as well)

    def clip_blend(sc, _st):
        m = sc.materials[1]
        m.alpha_mode, m.alpha_clip = 'CLIP_BLEND', 0.5

    for model, rate in (('DS_DECAL', 'VERTEX'), ('PS1_MODULATE', 'VERTEX'),
                        ('NONE', 'PIXEL')):
        _agrees(f'{model} at the {rate} rate under Screen Door: a '
                'Clip+Blend material under its threshold',
                _lone(_with(_master('m'), Opacity=0.4)), force_model=model,
                transparency='STIPPLE', shading_rate=rate, prep=clip_blend)
    # ... and for Alpha Clip, the law's hard 0 / 1 before the stipple

    def clip(sc, _st):
        m = sc.materials[1]
        m.alpha_mode, m.alpha_clip = 'CLIP', 0.5

    for model, rate, opacity in (('DS_DECAL', 'VERTEX', 0.4),
                                 ('DS_DECAL', 'VERTEX', 0.6),
                                 ('NONE', 'PIXEL', 0.4)):
        _agrees(f'{model} at the {rate} rate under Screen Door: an Alpha '
                f'Clip material at Opacity {opacity}',
                _lone(_with(_master('m'), Opacity=opacity)),
                force_model=model, transparency='STIPPLE',
                shading_rate=rate, prep=clip)
    # (a decal pass has no ray-hit twin to take the bit into: a hit pass
    # lights per pixel, and these combines shade at the corner rates.
    # If that ever changes, the hoist's `not secondary` needs a frame)
    _refuses('DS_DECAL with ray tracing on, a mirror floor seeing the Ball',
             {0: _lone(_with(_master('f', (0.6, 0.6, 0.6, 1.0)),
                             Reflection=0.6)),
              1: _lone(_with(_master('m'), Opacity=0.5))},
             'a hit pass lights per pixel', force_model='DS_DECAL',
             transparency='STIPPLE', raytrace=True)
    # ... and for an Alpha Threshold: the CPU's corner road takes its
    # alpha from the albedo pass, which applies the alpha law with no
    # threshold before it (the hard cutoff is the pixel road's own
    # step). The pass applied the cutoff at every rate, so a material
    # under the threshold was dropped everywhere by the driver and kept
    # on the stipple's pixels by the CPU (alpha 1.0 apart on 50 pixels,
    # on 1.92 too)
    for model, rate in (('NONE', 'VERTEX'), ('NONE', 'FACE'),
                        ('DS_DECAL', 'VERTEX'), ('NONE', 'PIXEL')):
        _agrees(f'{model} at the {rate} rate under Screen Door: Opacity '
                '0.3 under an Alpha Threshold of 0.5',
                _lone(_with(_master('m'), Opacity=0.3)), force_model=model,
                transparency='STIPPLE', shading_rate=rate,
                alpha_threshold=0.5)
    # ... and the Model 3 node's alpha levels step the Opacity before
    # the compare on the CPU's corner road; nothing on the driver's side
    # reads them, so that material says so and shades on the CPU
    from . import test_r252_console as C2
    m3 = C2.console_graph(
        {'console': 'MODEL3', 'm3_alpha_steps': True},
        [_sk('Diffuse Color', 'RGBA', [0.85, 0.2, 0.15, 1.0]),
         _sk('Opacity', 'VALUE', 0.26)])
    _refuses('a Model 3 node with its alpha levels on, Opacity 0.26, under '
             'Screen Door', m3, 'alpha levels step its Opacity',
             transparency='STIPPLE')
    _agrees('... the same node at Opacity 1', C2.console_graph(
        {'console': 'MODEL3', 'm3_alpha_steps': True},
        [_sk('Diffuse Color', 'RGBA', [0.85, 0.2, 0.15, 1.0]),
         _sk('Opacity', 'VALUE', 1.0)]), transparency='STIPPLE')
    # ---- the texts. Halcyon's front-end compiles a local declared
    # twice, and the simulator computes the same numbers from it: only
    # the text (and a real compiler, where one is installed) can say
    # that the bit's lines are in a decal pass ONCE
    texts = []
    real_cd = fakedevice.Device.compile_dynamic

    def keep(self, name, fragment, spec):
        texts.append(str(fragment))
        return real_cd(self, name, fragment, spec)

    fakedevice.Device.compile_dynamic = keep
    try:
        for pattern in ('BAYER4', 'N64_NOISE'):
            _pair(_lone(_with(_master('m'), Opacity=0.5)),
                  force_model='DS_DECAL', transparency='STIPPLE',
                  stipple_pattern=pattern, shading_rate='VERTEX')
    finally:
        fakedevice.Device.compile_dynamic = real_cd
    decal = [t for t in texts if 'hal_cb_dsdecal(hal_vl' in t
             and 'hal_alpha' in t]
    once = all(len(re.findall(r'\bfloat\s+' + name + r'\b', t)) <= 1
               for t in decal
               for name in ('hal_alpha', 'hal_spx', 'hal_spy', 'hal_sthr',
                            'hal_a8', 'hal_sq', 'hal_sc'))
    check('a decal pass under Screen Door computes the bit once, before '
          'its combine', len(decal) >= 2 and once and all(
              t.index('float hal_alpha') < t.index('hal_cb_dsdecal(hal_vl')
              for t in decal), f'{len(decal)} passes')
    if fakedevice.glsl_reference_compiler() is None:
        note('no GLSL reference compiler on this machine: the decal '
             'passes are held by their text alone')
    else:
        errs = [fakedevice.reference_compile({'frag': '#version 430\n' + t})
                for t in decal]
        check('... and the reference compiler takes each of them',
              bool(decal) and not any(errs), str([e for e in errs if e])[:200])


# ------------------------------------------------- (Q) blends of shader nodes


def _wrong_before():
    """(label, graph, the refusal's words, settings): every one of these
    ENGAGED on the tree before this round and drew another picture (or,
    with a Principled leaf, would have the moment the node had an
    emitter)."""
    d, d2, g = _diffuse('a'), _diffuse('b', (0.9, 0.1, 0.1, 1.0)), _glossy('g')
    ma, p = _master('ma'), _principled('p')
    pm = _principled('pm', base=(0.9, 0.6, 0.2, 1.0), Metallic=0.5)
    p2 = _principled('p2', base=(0.2, 0.4, 0.9, 1.0))
    t = _transparent('t')
    rr = {'id': 'r', 'bl_idname': 'NodeReroute', 'props': {},
          'inputs': [_sk('Input', 'SHADER', None, ['m', 0])],
          'outputs': [{'name': 'Output', 'type': 'SHADER'}]}
    return [
        ('Mix (Glossy, Diffuse)', _tree(_mix(g, d), g, d),
         'a Mix Shader blends ShaderNodeBsdfGlossy into the diffuse', {}),
        ('... behind a Reroute', _tree(rr, _mix(g, d), g, d),
         'a Mix Shader blends ShaderNodeBsdfGlossy into the diffuse', {}),
        ('Add (Diffuse, Diffuse)', _tree(_add(d, d2), d, d2),
         'an Add Shader over a Blender BSDF node', {}),
        ('Add (Glossy, Glossy)',
         _tree(_add(g, _glossy('g2', (0.2, 0.9, 0.3, 1.0))), g,
               _glossy('g2', (0.2, 0.9, 0.3, 1.0))),
         'an Add Shader over a Blender BSDF node', {}),
        ('Mix (Diffuse, Transparent), Transparency None',
         _tree(_mix(d, t), d, t),
         'a Mix Shader blends ShaderNodeBsdfTransparent into the diffuse',
         {'transparency': 'NONE'}),
        ('Mix (master, Transparent), Screen Door',
         _tree(_mix(ma, t), ma, t),
         'a Mix Shader blends ShaderNodeBsdfTransparent into the diffuse',
         {'transparency': 'STIPPLE'}),
        ('Mix (master, Glossy)', _tree(_mix(ma, g), ma, g),
         'a Mix Shader blends a master shader with a glossy lobe alone', {}),
        ('Add (master, Diffuse)', _tree(_add(ma, d), ma, d),
         'an Add Shader over a Blender BSDF node', {}),
        ('Max Blend (Glossy, Diffuse)', _tree(_blend(g, d), g, d),
         'a Max Blend material blends ShaderNodeBsdfGlossy into the '
         'diffuse', {}),
        ('Max Shellac (Diffuse, Diffuse)', _tree(_shellac(d, d2), d, d2),
         'a Max Shellac material over a Blender BSDF node', {}),
        ('Max Composite, an Add layer of a Diffuse over a master',
         _tree(_composite(ma, d, 'ADD'), ma, d),
         'a Max Composite material over a Blender BSDF node', {}),
        ('Max Composite, two Diffuse layers over an empty Base',
         _tree(_composite(None, d, 'MIX', second=d2), d, d2),
         'a Max Composite material with an empty side', {}),
        ('Max Composite, one Add layer of a Diffuse over an empty Base',
         _tree(_composite(None, d, 'ADD'), d),
         'a Max Composite material with an empty side', {}),
        ('Mix (Principled at Metallic 0.5, Diffuse)',
         _tree(_mix(pm, d), pm, d),
         'a Mix Shader over a Principled BSDF above Metallic 0', {}),
        ('Mix (Principled, Glossy)', _tree(_mix(p, g), p, g),
         'a Mix Shader blends ShaderNodeBsdfGlossy into the diffuse', {}),
        ('Add (Principled, Principled)', _tree(_add(p, p2), p, p2),
         'an Add Shader over a Blender BSDF node', {}),
        ('Max Shellac (Principled, Principled)',
         _tree(_shellac(p, p2), p, p2),
         'a Max Shellac material over a Blender BSDF node', {}),
    ]


def test_q1_a_blend_the_chain_cannot_carry_refuses_by_name():
    for label, graph, token, kw in _wrong_before():
        _refuses(label, graph, token, **kw)
    # an empty side of Blender's own blends never drew: the emitter
    # tripped over the bare socket and the frame fell back with a Python
    # error for a reason. It has a name now.
    d = _diffuse('a')
    _refuses('Mix (Diffuse, nothing)', _tree(_mix(d, None), d),
             'a Mix Shader with an empty side over a Blender BSDF node')
    _refuses('Add (Diffuse, nothing)', _tree(_add(d, None), d),
             'an Add Shader with an empty side over a Blender BSDF node')
    # (second review) ... and with the Fac held at the end that keeps the
    # linked side: the emitter writes both sides whatever the Fac holds,
    # and a Value node at 0 had brought the Python error back
    _refuses('Mix (Diffuse, nothing) at Fac 0', _tree(_mix(d, None, 0.0), d),
             'a Mix Shader with an empty side over a Blender BSDF node')
    _refuses('... the Fac held at 0 by a Value node',
             _tree(_mix(d, None, fac_link=['val', 0]), d,
                   dict(_VALUE, props={'value': 0.0})),
             'a Mix Shader with an empty side over a Blender BSDF node')


def test_q2_a_blend_the_chain_does_carry_still_shades_on_the_driver():
    d, d2 = _diffuse('a'), _diffuse('b', (0.9, 0.1, 0.1, 1.0))
    d3 = _diffuse('c', (0.1, 0.1, 0.9, 1.0))
    g, g2 = _glossy('g'), _glossy('g2', (0.2, 0.9, 0.3, 1.0))
    ma, mb = _master('ma'), _master('mb', (0.1, 0.1, 1.0, 1.0))
    sp, me = _specular('sp'), _metallic('me')
    p = _principled('p')
    p2 = _principled('p2', base=(0.2, 0.4, 0.9, 1.0), Roughness=0.8)
    pt = _principled('pt', tex=True)
    for label, graph in (
            # what shaded right before this round keeps its road ...
            ('Mix (Diffuse, Diffuse)', _tree(_mix(d, d2), d, d2)),
            ('Mix (Glossy, Glossy)', _tree(_mix(g, g2), g, g2)),
            ('Mix (Metallic, Glossy)', _tree(_mix(me, g), me, g)),
            ('Mix (Specular, Diffuse)', _tree(_mix(sp, d), sp, d)),
            ('Mix (master, master)', _tree(_mix(ma, mb), ma, mb)),
            ('Add (master, master)', _tree(_add(ma, mb), ma, mb)),
            ('Mix (master, Diffuse)', _tree(_mix(ma, d), ma, d)),
            ('Mix (Mix (master, Diffuse), Diffuse)',
             _tree(_mix(_mix(ma, d, nid='m1'), d3, 0.3),
                   _mix(ma, d, nid='m1'), ma, d, d3)),
            ('Mix (Glossy, Diffuse) at Fac 0',
             _tree(_mix(g, d, 0.0), g, d)),
            ('Mix (Glossy, Diffuse) at Fac 1',
             _tree(_mix(g, d, 1.0), g, d)),
            ('Max Blend (Diffuse, Diffuse)', _tree(_blend(d, d2), d, d2)),
            ('Max Blend (master, Diffuse)', _tree(_blend(ma, d), ma, d)),
            ('Max Blend (Diffuse, nothing)', _tree(_blend(d, None), d)),
            ('Max Blend (Glossy, nothing)', _tree(_blend(g, None), g)),
            ('Max Shellac (nothing, Diffuse)', _tree(_shellac(None, d), d)),
            ('Max Composite, one Mix layer of a Diffuse over a Diffuse',
             _tree(_composite(d, d2), d, d2)),
            ('Max Composite, one Mix layer of a Diffuse over an empty Base',
             _tree(_composite(None, d), d)),
            # ... and a Principled leaf joins it where it is the diffuse
            # lobe at full weight
            ('Mix (Principled, Diffuse)', _tree(_mix(p, d), p, d)),
            ('Mix (Principled, Principled)', _tree(_mix(p, p2), p, p2)),
            ('Mix (Principled with an image, Diffuse)',
             _tree(_mix(pt, d), pt, d, _IMAGE)),
            ('Mix (master, Principled)', _tree(_mix(ma, p), ma, p)),
            ('Max Blend (Principled, Principled)',
             _tree(_blend(p, p2), p, p2)),
            ('Max Blend (Principled, nothing)', _tree(_blend(p, None), p))):
        _agrees(label, graph)


def _values(graph):
    """The evaluator's output cache as lobe_route_block reads it: a
    closure on every shader node's first output."""
    return {(nid, 0): Closure() for nid, n in graph['nodes'].items()
            if n['bl_idname'] not in ('ShaderNodeOutputMaterial',
                                      'ShaderNodeTexImage',
                                      'ShaderNodeValue')}


def _block(graph, slot='diffuse'):
    return GM.lobe_route_block(graph, _values(graph), slot)


def test_q3_the_rule_reads_the_structure_of_the_tree():
    d, d2, g = _diffuse('a'), _diffuse('b'), _glossy('g')
    ma, mb, me = _master('ma'), _master('mb'), _metallic('me')
    p = _principled('p')
    for label, graph, slot in (
            ('one shader node', _lone(d), 'diffuse'),
            ('one glossy node, the specular slot', _lone(g), 'specular'),
            ('master shaders under an Add Shader',
             _tree(_add(ma, mb), ma, mb), 'diffuse'),
            ('master shaders under a Max Shellac',
             _tree(_shellac(ma, mb), ma, mb), 'diffuse'),
            ('ONE Diffuse on both sides of a Mix Shader',
             _tree(_mix(d, d), d), 'diffuse'),
            ('Glossy and Metallic, the specular slot',
             _tree(_mix(g, me), g, me), 'specular'),
            ('a Principled alone under a Max Blend, at any Metallic',
             _tree(_blend(_principled('p', Metallic=0.7), None),
                   _principled('p', Metallic=0.7)), 'diffuse')):
        check(f'{label}: the chain is the slot\'s colour',
              _block(graph, slot) is None, str(_block(graph, slot)))
    for label, graph, slot, token in (
            ('ONE Diffuse on both sides of an Add Shader',
             _tree(_add(d, d), d), 'diffuse', 'an Add Shader over'),
            ('a Glossy beside a master, the specular slot',
             _tree(_mix(g, ma), g, ma), 'specular',
             'blends a master shader with a glossy lobe alone'),
            ('a Diffuse in the specular slot',
             _tree(_mix(g, d), g, d), 'specular',
             'blends ShaderNodeBsdfDiffuse into the specular colour'),
            ('a Principled in the specular slot',
             _tree(_mix(g, p), g, p), 'specular',
             'blends ShaderNodeBsdfPrincipled into the specular colour'),
            ('a Principled at Transmission 0.00005 under a Mix Shader',
             _tree(_mix(_principled('p', Transmission_Weight=5e-5), d),
                   _principled('p', Transmission_Weight=5e-5), d),
             'diffuse', 'a Principled BSDF above Transmission 0'),
            ('a Principled with a linked Metallic under a Mix Shader',
             _tree(_mix(_principled('p', Metallic=['val', 0]), d),
                   _principled('p', Metallic=['val', 0]), d, _VALUE),
             'diffuse', 'a Principled BSDF above Metallic 0'),
            ('an empty side below another blend',
             _tree(_mix(_blend(d, None, nid='m1'), d2),
                   _blend(d, None, nid='m1'), d, d2), 'diffuse',
             'a Max Blend material with an empty side'),
            ('a Mix Shader with one side, alone',
             _tree(_mix(d, None), d), 'diffuse',
             'a Mix Shader with an empty side')):
        got = _block(graph, slot)
        check(f'{label}: refused by name', got is not None and token in got
              and got.endswith('(Convert to Halcyon Shader puts it on the '
                               'driver)'), str(got))
    # a Fac that is LINKED is a blend whatever the probe sampled; pinned
    # at an end it is the one side
    lk = _tree(dict(_mix(g, d), inputs=[
        _sk('Fac', 'VALUE', 1.0, ['val', 0])] + _mix(g, d)['inputs'][1:]),
        g, d, _VALUE)
    check('a linked Fac is a blend, whatever its default says',
          _block(lk) is not None, str(_block(lk)))
    check('a Fac pinned at 1 is the second side alone',
          _block(_tree(_mix(g, d, 1.0), g, d)) is None)
    check('... and at 0 the first, in the specular slot',
          _block(_tree(_mix(g, d, 0.0), g, d), 'specular') is None)
    # a node nobody listed that takes closures in: its law is unknown
    odd = {'id': 'm', 'bl_idname': 'X_FutureBlendNode', 'props': {},
           'inputs': [_sk('One', 'SHADER', None, ['a', 0]),
                      _sk('Two', 'SHADER', None, ['b', 0])],
           'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}
    got = _block(_tree(odd, d, d2))
    check('a blend node nobody listed is one that sums: refused, by its '
          'own name', got is not None and got.startswith(
              'X_FutureBlendNode over a Blender BSDF node'), str(got))
    check('... over master shaders alone it is left to its emitter',
          _block(_tree(dict(odd, inputs=[
              _sk('One', 'SHADER', None, ['ma', 0]),
              _sk('Two', 'SHADER', None, ['mb', 0])]), ma, mb)) is None)
    # a graph that loops back on itself ends
    loop = _tree(_mix(d, {'id': 'm'}), d)
    check('a tree that feeds itself is walked once',
          isinstance(_block(loop), (str, type(None))))


def _cache(graph, n=4):
    """The evaluator's REAL output cache for a graph, on a bare context:
    the closures lobe_route_block's weight rule compares, with no frame
    and no probe's luck in them."""
    ev = GraphEvaluator(graph, ShadeContext(n), {}, None)
    ev.evaluate_surface()
    return ev.cache


def _weighs(graph, slot='diffuse'):
    return GM.lobe_route_block(graph, _cache(graph), slot)


_BALL = (-1.3, 0.2, 1.0)


def _from(eye):
    def prep(sc, _st):
        sc.camera = Camera(matrix_world=look_at_matrix(eye, _BALL),
                           lens=42.0, sensor=36.0, clip_start=0.1,
                           clip_end=200.0)
    return prep


def test_q4_a_weight_per_pixel_bakes_what_every_side_agrees_on():
    """The pass bakes every field but ONE colour as one number per
    material, from sixteen probed fragments. A Mix Shader with a linked
    Fac (a Max Blend with a linked amount, a Max Top/Bottom, a Max Double
    Sided) weighs its sides per pixel, and two shader nodes that differ
    in Roughness or Specular under it are a Roughness and a Specular per
    pixel. The rule asked the leaves for their node type only, so the
    sixteen fragments were the one guard: a mask on 11 of the object's
    152 pixels is missed, and the frame engaged with one side's numbers
    for the whole surface."""
    red, blue = (0.8, 0.3, 0.2, 1.0), (0.2, 0.4, 0.9, 1.0)
    p0 = _principled('pa', Specular_IOR_Level=0.0)
    p1 = _principled('pb', Specular_IOR_Level=1.0, Roughness=1.0)
    m0 = _with(_master('pa', red), Specular_Level=0.0)
    m1 = _with(_master('pb', red), Specular_Level=1.0, Glossiness=1.0)
    toon = _with(_master('pb', blue), props={'model': 'TOON'})
    # ---- the rule itself, on the evaluator's own closures
    for label, graph, token in (
            ('a mask over Principled Specular 0 and Specular 1',
             _masked(_principled('pa', Specular_IOR_Level=0.0),
                     _principled('pb', Specular_IOR_Level=1.0)),
             'the weight of the glossy lobe'),
            ('a mask over Principled Roughness 0.5 and 0.9',
             _masked(_principled('pa'), _principled('pb', Roughness=0.9)),
             "the diffuse lobe's roughness"),
            ('a mask over two Halcyon Shaders, Specular Level 0.5 and 1',
             _masked(_master('pa'), _with(_master('pb'),
                                          Specular_Level=1.0)),
             'spec_level'),
            ('a mask over a Halcyon Shader and one at Anisotropy 0.6',
             _masked(_master('pa'), _with(_master('pb'), Anisotropy=0.6)),
             'anisotropy'),
            ('a mask over a Diffuse and a Specular BSDF',
             _masked(_diffuse('pa'), _specular('pb')),
             'the lobes they carry'),
            ('a mask over two Glossy BSDFs, Roughness 0.3 and 0.6',
             _masked(_glossy('pa'), _with(_glossy('pb'), Roughness=0.6)),
             "the glossy lobe's roughness"),
            ('a Max Top/Bottom of two Principled that differ',
             _tree(_topbottom(_principled('pa'),
                              _principled('pb', Roughness=0.9)),
                   _principled('pa'), _principled('pb', Roughness=0.9)),
             "the diffuse lobe's roughness"),
            ('a Max Double Sided of two Halcyon Shaders that differ',
             _tree(_doublesided(_master('pa'),
                                _with(_master('pb'), Specular_Level=1.0)),
                   _master('pa'), _with(_master('pb'), Specular_Level=1.0)),
             'spec_level'),
            ('a Max Blend whose Mix Amount is the mask',
             _tree(_blend(_principled('pa'), _principled('pb', Roughness=0.9),
                          links={'Mix Amount': ['gt', 0]}),
                   _principled('pa'), _principled('pb', Roughness=0.9),
                   _GEO, _SEP, _gt(-0.5)), "the diffuse lobe's roughness"),
            ('the differing node UNDER the mask, one blend down',
             _tree(_mix(_mix(_principled('pa', base=red),
                             _principled('pc', Roughness=0.9), nid='m1'),
                        _principled('pb', base=blue), fac_link=['gt', 0]),
                   _mix(_principled('pa', base=red),
                        _principled('pc', Roughness=0.9), nid='m1'),
                   _principled('pa', base=red),
                   _principled('pc', Roughness=0.9),
                   _principled('pb', base=blue), _GEO, _SEP, _gt(-0.5)),
             "the diffuse lobe's roughness")):
        slot = 'specular' if 'Glossy' in label else 'diffuse'
        got = _weighs(graph, slot)
        check(f'{label}: refused, and for what differs',
              got is not None and 'weighs its sides per pixel' in got
              and token in got and got.endswith(
                  'this material shades on the CPU exactly'), str(got))
    for label, graph, slot in (
            ('a mask over a red and a blue Principled',
             _masked(_principled('pa', base=red),
                     _principled('pb', base=blue)), 'diffuse'),
            ('a mask over a red and a blue Halcyon Shader',
             _masked(_master('pa', red), _master('pb', blue)), 'diffuse'),
            # what the CPU never blends by weight may differ: the model
            # is the material's own vote, a plain lobe's the last of its
            # kind (material.UNBLENDED_MASTER / UNBLENDED_PLAIN)
            ('a mask over a Phong and a Toon Halcyon Shader',
             _masked(_master('pa', red), toon), 'diffuse'),
            ('a mask over a Glossy and a Metallic BSDF, one Roughness',
             _masked(_glossy('pa'), _metallic('pb')), 'specular'),
            ('a CONSTANT factor over two Principled that differ',
             _tree(_mix(_principled('pa'), _principled('pb', Roughness=0.9)),
                   _principled('pa'), _principled('pb', Roughness=0.9)),
             'diffuse'),
            # a Value node is one number for the whole surface, by its
            # type: no weight varies under it
            ('a factor fed by a Value node over two that differ',
             _tree(_mix(_principled('pa'), _principled('pb', Roughness=0.9),
                        fac_link=['val', 0]),
                   _principled('pa'), _principled('pb', Roughness=0.9),
                   _VALUE), 'diffuse'),
            ('the differing node OUTSIDE the mask',
             _tree(_mix(_mix(_principled('pa', base=red),
                             _principled('pb', base=blue), nid='m1',
                             fac_link=['gt', 0]),
                        _principled('pc', Roughness=0.9), 0.3),
                   _mix(_principled('pa', base=red),
                        _principled('pb', base=blue), nid='m1',
                        fac_link=['gt', 0]),
                   _principled('pa', base=red), _principled('pb', base=blue),
                   _principled('pc', Roughness=0.9), _GEO, _SEP, _gt(-0.5)),
             'diffuse')):
        got = _weighs(graph, slot)
        check(f'{label}: the pass carries it', got is None, str(got))
    # ---- frames. The mask at -0.5 is on 11 of the Ball's 152 pixels,
    # and on none of the sixteen the probe draws
    _refuses('a mask on 11 pixels over two Principled that differ',
             _masked(p0, p1), 'weighs its sides per pixel')
    _refuses('... over two Halcyon Shaders that differ', _masked(m0, m1),
             'weighs its sides per pixel')
    _agrees('a mask over a red and a blue Principled',
            _masked(_principled('pa', base=red),
                    _principled('pb', base=blue), -0.9))
    _agrees('... with an image on one of them',
            _tree(_mix(_principled('pa', tex=True),
                       _principled('pb', base=blue), fac_link=['gt', 0]),
                  _principled('pa', tex=True), _principled('pb', base=blue),
                  _IMAGE, _GEO, _SEP, _gt(-0.9)))
    _agrees('a mask over a Phong and a Toon Halcyon Shader',
            _masked(_master('pa', red), toon, -0.9))
    _agrees('a mask over a Glossy and a Metallic BSDF',
            _masked(_glossy('pa'), _metallic('pb'), -0.9))
    _agrees('a Max Top/Bottom of a red and a blue Principled',
            _tree(_topbottom(_principled('pa', base=red),
                             _principled('pb', base=blue)),
                  _principled('pa', base=red), _principled('pb', base=blue)))
    _agrees('a factor fed by a Value node over two Principled that differ',
            _tree(_mix(_principled('pa'), _principled('pb', Roughness=0.9),
                       fac_link=['val', 0]),
                  _principled('pa'), _principled('pb', Roughness=0.9),
                  _VALUE))
    # ---- the plan outlives the view it was made from: a frame from the
    # side the mask does not show, then the default camera. The second
    # was served the first one's bake (2.2 apart on 117 pixels at
    # 96 x 72), where alone it refused
    graph = _masked(p0, p1, -0.9)
    size = (96, 72)
    cpu, _v = _render({1: graph}, 'CPU', size=size)
    GS._PLAN_CACHE.clear()
    with fakedevice.installed():
        _one, v1 = _render({1: graph}, 'GPU', size=size,
                           prep=_from((-9.0, 0.2, 2.0)))
        two, v2 = _render({1: graph}, 'GPU', size=size)
    check('from the side the mask does not show: refused there too',
          v1.get('engaged') is False
          and 'weighs its sides per pixel' in str(v1.get('why')),
          str(v1.get('why'))[:120])
    check('... and the view that shows it is the CPU\'s frame',
          v2.get('engaged') is False and np.array_equal(two, cpu),
          f'engaged {v2.get("engaged")}, '
          f'{float(np.abs(two - cpu).max()):.3f} apart')
    # the same two views of a pair that agrees: both engage, and the
    # second is right from the first one's plan
    graph = _masked(_principled('pa', base=red),
                    _principled('pb', base=blue), -0.9)
    cpu, _v = _render({1: graph}, 'CPU', size=size)
    GS._PLAN_CACHE.clear()
    with fakedevice.installed():
        _one, v1 = _render({1: graph}, 'GPU', size=size,
                           prep=_from((-9.0, 0.2, 2.0)))
        two, v2 = _render({1: graph}, 'GPU', size=size)
    d = float(np.abs(two - cpu).max())
    check('a pair that agrees engages from both views, the CPU\'s frame',
          v1.get('engaged') is True and v2.get('engaged') is True
          and d <= TOL, f'{v1.get("engaged")} / {v2.get("engaged")}, '
          f'{d:.2e} apart')


def test_q5_a_lone_side_under_a_weight_per_pixel_is_not_the_node_alone():
    """One node alone under a Max compound is the single shader node at
    ONE constant weight: the probe bakes the level. A Max Top/Bottom
    weighs by the normal and a Max Double Sided by the facing, so their
    lone side is the node on one part of the surface and NOTHING on the
    other -- the CPU draws the empty side black, the chain painted the
    node there (0.44 apart on the Ball's bottom cap at Position 0.2; at
    Position 0.5 and 96 x 72, 1.48 on 102 pixels once a frame from above
    had planned it)."""
    p, d, m = _principled('p'), _diffuse('d'), _master('ma')
    token = 'with an empty side weighs its linked side per pixel'
    _refuses('Max Top/Bottom (Principled, nothing)',
             _tree(_topbottom(p, None, 0.2), p), token)
    _refuses('Max Top/Bottom (nothing, Diffuse)',
             _tree(_topbottom(None, d, 0.2), d), token)
    _refuses('Max Top/Bottom (Halcyon Shader, nothing)',
             _tree(_topbottom(m, None, 0.2), m), token)
    _refuses('Max Double Sided (Diffuse, nothing)',
             _tree(_doublesided(d, None), d), token)
    for label, graph in (
            ('a Max Top/Bottom with one side', _tree(_topbottom(p, None), p)),
            ('a Max Double Sided with one side',
             _tree(_doublesided(None, d), d)),
            ('a Max Blend with one side and a linked Mix Amount',
             _tree(_blend(p, None, links={'Mix Amount': ['tex', 1]}),
                   p, _IMAGE)),
            ('a Max Shellac with one side and a linked Color Blend',
             _tree(_shellac(None, d, links={'Color Blend': ['tex', 1]}),
                   d, _IMAGE)),
            ('a Max Composite layer alone with a linked Amount',
             _tree(_composite(None, d, links={'Amount 1': ['tex', 1]}),
                   d, _IMAGE))):
        got = _block(graph)
        check(f'{label}: refused by name', got is not None and token in got,
              str(got))
    # a constant weight still bakes: the rows of test_q2, and with the
    # mixing curve on (a constant in is a constant out)
    for label, graph in (
            ('a Max Blend with one side, the amount unlinked',
             _tree(_blend(p, None), p)),
            ('... with the mixing curve on',
             _tree(_blend(p, None, props={'use_curve': True}), p)),
            ('... the amount fed by a Value node',
             _tree(_blend(p, None, links={'Mix Amount': ['val', 0]}),
                   p, _VALUE)),
            ('a Max Shellac with one side, Color Blend unlinked',
             _tree(_shellac(None, d), d)),
            ('a Max Composite Mix layer alone, Amount unlinked',
             _tree(_composite(None, d), d))):
        got = _block(graph)
        check(f'{label}: still the single shader node', got is None,
              str(got))
    _agrees('Max Blend (Principled, nothing), the mixing curve on',
            _tree(_blend(p, None, props={'use_curve': True}), p))


def test_q6_an_amount_held_at_an_end_is_no_blend():
    """mix(a, b, 0) IS a and a + b * 0 IS a on the driver, and the
    dropped side carries no weight on the CPU. The rule knew that for a
    Mix Shader's unlinked Fac and for nothing else, so blends 1.92 drew
    within 0.00004 of the CPU's frame were sent to it: a Max Blend at Mix
    Amount 0 or 1, a Max Shellac at Color Blend 0, a Max Composite layer
    at Amount 0, or a Mix layer at its DEFAULT Amount of 1, and any of
    them fed by a Value node."""
    d, d2 = _diffuse('a'), _diffuse('b', (0.9, 0.1, 0.1, 1.0))
    g, sp, ma = _glossy('g'), _specular('sp'), _master('ma')
    v0 = dict(_VALUE, props={'value': 0.0})
    v1 = dict(_VALUE, props={'value': 1.0})
    for label, graph, kw in (
            ('Max Blend at Mix Amount 0 (Diffuse, Glossy)',
             _tree(_blend(d, g, 0.0), d, g), {}),
            ('Max Blend at Mix Amount 1 (Glossy, Specular)',
             _tree(_blend(g, sp, 1.0), g, sp), {}),
            ('Mix Shader, Fac fed by a Value node at 0 (Diffuse, Glossy)',
             _tree(_mix(d, g, fac_link=['val', 0]), d, g, v0), {}),
            ('Mix Shader, Fac fed by a Value node at 1 (master, Glossy)',
             _tree(_mix(ma, g, fac_link=['val', 0]), ma, g, v1), {}),
            ('Max Shellac at Color Blend 0 (Diffuse, Diffuse)',
             _tree(_shellac(d, d2, 0.0), d, d2), {}),
            ('Max Composite, a Mix layer at its default Amount 1 (a Glossy '
             'over a Diffuse)', _tree(_composite(d, g, amount=1.0), d, g),
             {}),
            ('Max Composite, a Mix layer at Amount 0 (a Glossy over a '
             'Diffuse)', _tree(_composite(d, g, amount=0.0), d, g), {}),
            ('Max Composite, one Add layer at Amount 1 over an empty Base',
             _tree(_composite(None, d, 'ADD', amount=1.0), d), {}),
            ('Mix (Max Blend at 0 (Diffuse, nothing), Diffuse)',
             _tree(_mix(_blend(d, None, 0.0, nid='m1'), d2),
                   _blend(d, None, 0.0, nid='m1'), d, d2), {})):
        _agrees(label, graph, **kw)
    # ... and only at an end, only held: the curve, a link that is not a
    # Value node and an amount in between keep the blend's rules
    for label, graph, token in (
            ('Max Blend at Mix Amount 0 with the mixing curve on',
             _tree(_blend(d, g, 0.0, props={'use_curve': True}), d, g),
             'a Max Blend material blends'),
            ('Max Blend whose Mix Amount is linked to an image, default 0',
             _tree(_blend(d, g, 0.0, links={'Mix Amount': ['tex', 1]}),
                   d, g, _IMAGE), 'a Max Blend material blends'),
            ('Max Blend at Mix Amount 0.5 (Diffuse, Glossy)',
             _tree(_blend(d, g), d, g), 'a Max Blend material blends'),
            ('Mix Shader, Fac fed by a Value node at 0.4 (Diffuse, Glossy)',
             _tree(_mix(d, g, fac_link=['val', 0]), d, g, _VALUE),
             'a Mix Shader blends'),
            ('Max Shellac at Color Blend 0.5 (Diffuse, Diffuse)',
             _tree(_shellac(d, d2), d, d2), 'a Max Shellac material over'),
            ('Max Composite, one Add layer at Amount 0.5 over an empty Base',
             _tree(_composite(None, d, 'ADD'), d),
             'a Max Composite material with an empty side'),
            ('Max Composite, an Add layer at Amount 1 over a Diffuse',
             _tree(_composite(d, d2, 'ADD', amount=1.0), d, d2),
             'a Max Composite material over')):
        got = _block(graph)
        check(f'{label}: still a blend, refused by name',
              got is not None and token in got, str(got))
    # a Reroute between the Value node and the socket changes nothing
    rr = {'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {},
          'inputs': [_sk('Input', 'VALUE', 0.0, ['val', 0])],
          'outputs': [{'name': 'Output', 'type': 'VALUE'}]}
    check('a Value node behind a Reroute is the same constant',
          _block(_tree(_mix(d, g, fac_link=['rr', 0]), d, g, v0, rr)) is None)
    check('GM._held_constant: unlinked, a Value node, anything else',
          GM._held_constant({}, _sk('Fac', 'VALUE', 0.25)) == (True, 0.25)
          and GM._held_constant({'val': v1}, _sk('Fac', 'VALUE', 0.25,
                                                 ['val', 0])) == (True, 1.0)
          and GM._held_constant({'tex': _IMAGE}, _sk(
              'Fac', 'VALUE', 0.25, ['tex', 1])) == (False, None))


def test_q7_a_compound_with_nothing_wired_into_it_says_so():
    """A Max compound material just added, nothing linked: the CPU shades
    the material's fallback surface for an empty closure, the emitters
    hand the pass a black chain. It engaged, 1.9 from the CPU's frame on
    every pixel of the object."""
    token = 'with no shader node under it that carries weight'
    inner = _blend(None, None, nid='m1')
    for label, graph in (
            ('Max Blend', _tree(_blend(None, None))),
            ('Max Top/Bottom', _tree(_topbottom(None, None))),
            ('Max Double Sided', _tree(_doublesided(None, None))),
            ('Max Shellac', _tree(_shellac(None, None))),
            ('Max Composite', _tree(_composite(None, None))),
            ('Max Blend over an empty Max Blend',
             _tree(_blend(inner, None), inner))):
        _refuses(f'{label} with nothing linked', graph, token)
    # a Surface that is not linked at all is not this rule's business
    bare = {'output': 'out', 'nodes': {'out': {
        'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
        'inputs': [_sk('Surface', 'SHADER', None)], 'outputs': []}}}
    check('a Surface with no link is left alone',
          GM.lobe_route_block(bare, {}, 'diffuse') is None)


def test_q8_a_plan_is_valid_for_one_vote():
    """What the CPU cannot blend between two master shaders -- the
    shading model, the extras, the normal's carrier -- it takes from the
    material's HEAVIER side, by a vote over the material's own surface
    read through the frame's camera. Under a weight BY THE VIEW (a Max
    Double Sided, a factor that reads the eye) the heavier side changes
    as the camera moves, and a plan was made once: a floor whose sides
    were a Phong and a Toon Halcyon Shader, planned from below and then
    seen from above, was shaded with the other side's model on all of
    its pixels (1.06 apart). Older than this round. What the vote names
    is part of what a plan is valid for (gpu/shade._vote_sig): such a
    material stays on the driver, and a view that votes otherwise plans
    again."""
    red, blue = (0.9, 0.2, 0.1, 1.0), (0.1, 0.3, 0.9, 1.0)
    phong = _master('pa', red)
    toon = _with(_master('pb', blue), props={'model': 'TOON'})
    blue_phong = _master('pb', blue)
    lw = {'id': 'lw', 'bl_idname': 'ShaderNodeLayerWeight', 'props': {},
          'inputs': [_sk('Blend', 'VALUE', 0.5),
                     _sk('Normal', 'VECTOR', [0, 0, 0])],
          'outputs': [{'name': 'Fresnel', 'type': 'VALUE'},
                      {'name': 'Facing', 'type': 'VALUE'}]}
    two_sided = _tree(_doublesided(phong, toon), phong, toon)
    by_facing = _tree(_mix(phong, toon, fac_link=['lw', 1]), phong, toon, lw)
    # ---- the rule frees what the vote names, under every weight
    for label, graph in (
            ('a Max Double Sided of a Phong and a Toon Halcyon Shader',
             two_sided),
            ('a Mix by Layer Weight of a Phong and a Toon one', by_facing),
            ('a Max Blend whose Mix Amount is Layer Weight',
             _tree(_blend(phong, toon, links={'Mix Amount': ['lw', 0]}),
                   phong, toon, lw)),
            ('a mask by position over a Phong and a Toon one',
             _masked(phong, toon)),
            ('a Max Top/Bottom of a Phong and a Toon one',
             _tree(_topbottom(phong, toon), phong, toon))):
        got = _weighs(graph)
        check(f'{label}: the pass carries it', got is None, str(got))
    # ---- ... and the plan's signature reads the vote where it can matter
    carrier = dict(blue_phong, inputs=[
        dict(sk, link=['geo', 1]) if sk['name'] == 'Normal' else sk
        for sk in blue_phong['inputs']])
    anime = {'id': 'pa', 'bl_idname': 'HALCYON_AnimeShaderNode',
             'props': {}, 'inputs': [],
             'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}
    nobody = {'id': 'm', 'bl_idname': 'SomeAddon_BlendNode', 'props': {},
              'inputs': [_sk('A', 'SHADER', None, ['pa', 0]),
                         _sk('B', 'SHADER', None, ['pb', 0])],
              'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}
    gate = GM.lobe_vote_gate
    for label, graph, want in (
            ('a Max Double Sided of a Phong and a Toon master', two_sided,
             True),
            ('a Mix by Layer Weight of the two', by_facing, True),
            ('a mask by position over the two', _masked(phong, toon), True),
            ('two Phong masters, one with a Normal of its own',
             _tree(_doublesided(phong, carrier), phong, carrier, _GEO),
             True),
            ('two Anime nodes (their extras are what is linked to them)',
             _tree(_doublesided(anime, dict(anime, id='pb')), anime,
                   dict(anime, id='pb')), True),
            ('a node nobody listed over the two', _tree(nobody, phong, toon),
             True),
            ('a red and a blue Phong master under a Max Double Sided',
             _tree(_doublesided(phong, blue_phong), phong, blue_phong),
             False),
            ('a Phong and a Toon master at a constant Fac',
             _tree(_mix(phong, toon, 0.3), phong, toon), False),
            ('... the Fac fed by a Value node',
             _tree(_mix(phong, toon, fac_link=['val', 0]), phong, toon,
                   _VALUE), False),
            ('one master under a Max Double Sided',
             _tree(_doublesided(phong, None), phong), False),
            ('a master and a Principled under a mask',
             _masked(phong, _principled('pb')), False),
            ('two Diffuse BSDFs under a Max Double Sided',
             _tree(_doublesided(_diffuse('pa'), _diffuse('pb')),
                   _diffuse('pa'), _diffuse('pb')), False)):
        check(f'{label}: the vote is {"" if want else "not "}read into '
              'the plan', gate(graph) is want, str(gate(graph)))
    check('no graph, no vote', gate(None) is False and gate({}) is False)
    # ---- frames: the floor, from below and then from above
    size = (96, 72)
    below = _from((5.2, -6.4, -3.6))

    def two_views(graphs, first, second):
        """(the second view's CPU frame, its driver frame, both verdicts,
        plan-cache hits and misses of the second frame, and of a third
        from the second view again)."""
        cpu, _v = _render(graphs, 'CPU', size=size, prep=second)
        GS._PLAN_CACHE.clear()
        with fakedevice.installed():
            _one, v1 = _render(graphs, 'GPU', size=size, prep=first)
            h0, m0 = GS.PLAN_STATS['hit'], GS.PLAN_STATS['miss']
            two, v2 = _render(graphs, 'GPU', size=size, prep=second)
            h1, m1 = GS.PLAN_STATS['hit'], GS.PLAN_STATS['miss']
            _three, _v3 = _render(graphs, 'GPU', size=size, prep=second)
            h2 = GS.PLAN_STATS['hit']
        return cpu, two, v1, v2, (h1 - h0, m1 - m0, h2 - h1)

    cpu, two, v1, v2, (hit, miss, again) = two_views({0: two_sided},
                                                    below, None)
    d = float(np.abs(two - cpu).max())
    check('a two-sided floor of a Phong and a Toon side shades on the '
          'driver from below', v1.get('engaged') is True,
          str(v1.get('why'))[:140])
    check('... and from above, where the other side is the heavier, it '
          'is the CPU\'s frame', v2.get('engaged') is True and d <= TOL,
          f'engaged {v2.get("engaged")}, {d:.2e} apart')
    check('... on a plan of its own (the first view\'s was not served), '
          'which the next frame from there is served',
          hit == 0 and miss == 1 and again == 1,
          f'hits {hit}, misses {miss}, then hits {again}')
    box = (1.4, -0.4, 0.9)

    def at(eye):
        def prep(sc, _st):
            sc.camera = Camera(matrix_world=look_at_matrix(eye, box),
                               lens=42.0, sensor=36.0, clip_start=0.1,
                               clip_end=200.0)
        return prep

    cpu, two, v1, v2, _n = two_views({2: by_facing}, at((1.4, -0.39, 9.0)),
                                     at((6.4, -5.4, 5.9)))
    d = float(np.abs(two - cpu).max())
    check('a Mix by Layer Weight of the two on the Box, straight down and '
          'then along its diagonal: the CPU\'s frame',
          v1.get('engaged') is True and v2.get('engaged') is True
          and d <= TOL, f'{v1.get("engaged")} / {v2.get("engaged")}, '
          f'{d:.2e} apart')
    # two sides that name the same picks keep ONE plan across the flip
    cpu, two, v1, v2, (hit, miss, _a) = two_views(
        {0: _tree(_doublesided(phong, blue_phong), phong, blue_phong)},
        below, None)
    d = float(np.abs(two - cpu).max())
    check('a two-sided floor of a red and a blue Phong side: one plan for '
          'both views, the CPU\'s frame',
          v2.get('engaged') is True and d <= TOL and hit == 1 and miss == 0,
          f'{d:.2e} apart, hits {hit}, misses {miss}')
    _agrees('a Max Top/Bottom of a Phong and a Toon side on the Ball',
            _tree(_topbottom(phong, toon), phong, toon))
    # ---- a vote that cannot be read is no vote a plan can follow
    real = R.ShadeJob.lobe_rank
    R.ShadeJob.lobe_rank = lambda self, mat: None
    try:
        with fakedevice.installed():
            GS._PLAN_CACHE.clear()
            _img, v = _render({0: two_sided}, 'GPU', size=size)
    finally:
        R.ShadeJob.lobe_rank = real
        GS._PLAN_CACHE.clear()
    check('a material whose vote cannot be read is refused by name',
          v.get('engaged') is False and 'lobe vote of this material could '
          'not be read' in str(v.get('why')), str(v.get('why'))[:140])


def test_q9_a_blend_is_planned_as_the_machine_the_cpu_dispatches():
    """The CPU dispatches a material's shading RATE and its corner
    COMBINE by render.material_model: the FIRST master shader of the
    tree, read without evaluating it. The frame probe took both from the
    model the closure votes: its HEAVIEST lobe. In a blend whose heavier
    master is not the first, and whose two models are of another rate or
    another combine, the pass was planned as the other machine -- a
    Phong Halcyon Shader mixed 0.8 toward a Gouraud one shaded per
    vertex where the CPU shades per pixel, 0.77 apart on the whole
    object. Older than this round for master shaders; the Principled
    emitter brought a Console node mixed with Blender's own BSDF in."""
    from . import test_r252_console as C2
    red, blue = (1.0, 0.1, 0.1, 1.0), (0.1, 0.2, 1.0, 1.0)

    def master(nid, model, color):
        return _with(_master(nid, color), props={'model': model})

    def console(nid, props, color):
        g = C2.console_graph(props, [
            _sk('Diffuse Color', 'RGBA', list(color)),
            _sk('Opacity', 'VALUE', 1.0)])
        node = next(n for n in g['nodes'].values()
                    if n['bl_idname'] == 'HALCYON_ConsoleShaderNode')
        return dict(node, id=nid)

    token = 'another shading rate or combine'
    for m1, m2 in (('PHONG', 'GOURAUD'), ('FLAT', 'PHONG'),
                   ('GOURAUD', 'FLAT')):
        a, b = master('a', m1, red), master('b', m2, blue)
        _refuses(f'Mix at 0.8 of a {m1} Halcyon Shader (the first) and a '
                 f'{m2} one', _tree(_mix(a, b, 0.8), a, b), token)
        _agrees(f'... at 0.2, where the first is the heavier',
                _tree(_mix(a, b, 0.2), a, b))
    ds = console('a', {'console': 'DS', 'ds_type': 'DECAL'},
                 (0.85, 0.2, 0.15, 1.0))
    ps1 = console('b', {'console': 'PS1'}, (0.1, 0.3, 0.9, 1.0))
    _refuses('Mix at 0.8 of a DS Decal node (the first) and a PS1 node',
             _tree(_mix(ds, ps1, 0.8), ds, ps1), token)
    _agrees('... at 0.2', _tree(_mix(ds, ps1, 0.2), ds, ps1))
    p = _principled('b')
    cpu, gpu, v = _pair(_tree(_mix(ds, p, 0.8), ds, p))
    check('Mix at 0.8 of a DS Decal node and a Principled BSDF: refused, '
          'the CPU\'s frame', v.get('engaged') is False
          and np.array_equal(cpu, gpu), str(v.get('why'))[:140])
    # models of one rate and one combine may still differ, in either
    # order and under a mask
    for m1, m2 in (('PHONG', 'TOON'), ('LAMBERT', 'PHONG')):
        a, b = master('a', m1, red), master('b', m2, blue)
        _agrees(f'Mix at 0.8 of a {m1} and a {m2} Halcyon Shader',
                _tree(_mix(a, b, 0.8), a, b))
    a, b = master('pa', 'PHONG', red), master('pb', 'GOURAUD', blue)
    _refuses('a mask over a Phong (the first) and a Gouraud Halcyon '
             'Shader, the Gouraud on most of the surface',
             _masked(a, b, -9.0), token)
    # ---- a REYES Shading Rate snaps the barycentrics on the CPU's
    # pixel-rate road ALONE; the pass snapped them in its corner-rate
    # passes as well (0.76 to 1.63 apart, on 1.92 too)
    for label, kw in (('Override Gouraud', dict(force_model='GOURAUD')),
                      ('the Face rate', dict(shading_rate='FACE')),
                      ('Override PS1', dict(force_model='PS1_MODULATE'))):
        _agrees(f'a REYES Shading Rate of 4 with {label}',
                _lone(_master('m')), shading_rate_area=4.0, **kw)
    _agrees('... and at the pixel rate, where both roads snap',
            _lone(_master('m')), shading_rate_area=4.0)


# ----------------------------------------------------------- (R) real time


def test_q10_master_shaders_under_an_empty_socket_weigh_as_the_cpu_does():
    """Second review. 'Master shaders alone: the chain is the slot's
    colour by construction' holds while every socket is LINKED -- the
    weights then total one or more, and the CPU's un-normalised sum is
    the emitters' chain term for term. An empty socket breaks it both
    ways: the CPU gives the empty side its share and weighs what is left
    back to full strength (or scales the colour by a total above one),
    the Max emitters hand a lone side through as it stands and blend the
    rest as if the empty side took nothing. Older than this release, on
    materials that are not wired up yet; the documents had named only
    the Max Composite's empty Base (1.08 apart on every pixel), and the
    rule's first form left a per-pixel weight over such a side to the
    sixteen fragments again (1.98 on the 11 pixels of a mask)."""
    red, blue = (0.9, 0.2, 0.1, 1.0), (0.1, 0.3, 0.9, 1.0)
    a, b = _master('a', red), _master('b', blue)
    none = {'transparency': 'NONE'}
    beside = 'with an empty side beside other shader nodes'
    lone = 'does not hand its one linked side through as it stands'
    bare = 'has no colour chain for a side that is not linked'
    # ---- one node at the end of a chain, scaled on the way
    _refuses('Max Shellac (nothing, Halcyon) at Color Blend 1.5',
             _tree(_shellac(None, a, 1.5), a),
             'with an empty Base above Color Blend 1', **none)
    _refuses('Max Composite (nothing | an Add layer of a Halcyon at 0.5)',
             _tree(_composite(None, a, 'ADD'), a), lone, **none)
    _refuses('Add Shader (Halcyon, nothing)', _tree(_add(a, None), a),
             bare, **none)
    # ---- an empty side beside other shader nodes
    kept = _blend(a, None, 1.0, nid='bl')        # keeps its EMPTY socket
    _refuses('Mix Shader at 0.5 (Max Blend at Mix Amount 1 (Halcyon, '
             'nothing), Halcyon)', _tree(_mix(kept, b), kept, a, b),
             beside, **none)
    _refuses('Mix by a mask (Halcyon, Max Blend at Mix Amount 1 (Halcyon, '
             'nothing))',
             _tree(_mix(b, kept, fac_link=['gt', 0]), kept, a, b,
                   _GEO, _SEP, _gt(-0.5)), beside, **none)
    part = _blend(a, None, 0.4, nid='bl')
    half = _blend(None, b, 0.5, nid='b2')
    two = _shellac(a, b, 0.5, nid='sh')
    heavy = _composite(None, a, 'ADD', amount=2.0, nid='c2')
    for label, graph, token in (
            ('Max Top/Bottom over two Max Blends with an empty side each',
             _tree(_topbottom(part, half, 0.5, 0.4), part, half, a, b),
             beside),
            ('Max Double Sided (Halcyon, Max Blend at 1 (Halcyon, nothing))',
             _tree(_doublesided(b, kept), kept, a, b), beside),
            ('Max Composite (Halcyon | Add: Max Blend at 0.4 (Halcyon, '
             'nothing))', _tree(_composite(a, part, 'ADD'), part, a),
             beside),
            ('Max Shellac at 1 (Halcyon, Max Blend at 0 (nothing, Halcyon))',
             _tree(_shellac(b, _blend(None, a, 0.0, nid='bl'), 1.0),
                   _blend(None, a, 0.0, nid='bl'), a, b), beside),
            ('Max Blend at 0.5 (Max Shellac (Halcyon, Halcyon), nothing)',
             _tree(_blend(two, None), two, a, b), beside),
            ('Add Shader (Add Shader (Halcyon, nothing), Halcyon)',
             _tree(_add(_add(a, None, nid='ad'), b),
                   _add(a, None, nid='ad'), a, b), bare),
            ('Mix Shader at 0.5 (Halcyon, nothing)',
             _tree(_mix(a, None), a), bare),
            ('Max Shellac at 0.5 (nothing, Composite (nothing | Add at 2))',
             _tree(_shellac(None, heavy), heavy, a), lone),
            ('Max Blend at 0.5 (Composite (nothing | Add at 2), nothing)',
             _tree(_blend(heavy, None), heavy, a), lone),
            ('Max Shellac (nothing, Halcyon), Color Blend 1.5 from a Value '
             'node', _tree(_shellac(None, a,
                                    links={'Color Blend': ['val', 0]}),
                           a, dict(_VALUE, props={'value': 1.5})),
             'with an empty Base above Color Blend 1')):
        got = _block(graph)
        check(f'{label}: refused by name', got is not None and token in got,
              str(got))
    # ---- what IS the node alone still shades on the driver
    one = _blend(a, None, 0.3, nid='bl')
    under = _shellac(a, None, 0.5, nid='sh')     # nothing on its Base
    _agrees('Max Shellac (nothing, Halcyon) at Color Blend 1',
            _tree(_shellac(None, a, 1.0), a), **none)
    _agrees('Max Composite (nothing | an Add layer of a Halcyon at 1)',
            _tree(_composite(None, a, 'ADD', amount=1.0), a), **none)
    _agrees('Max Composite (nothing | a Mix layer of a Halcyon at 0.5)',
            _tree(_composite(None, a), a), **none)
    _agrees('Max Blend at 0.5 (Max Blend at 0.3 (Halcyon, nothing), '
            'nothing)', _tree(_blend(one, None), one, a), **none)
    _agrees('Mix Shader at 0.5 (Max Shellac (Halcyon, nothing on it), '
            'Halcyon)', _tree(_mix(under, b), under, a, b), **none)
    _agrees('Max Shellac (Halcyon, nothing on it), Color Blend from an '
            'image', _tree(_shellac(a, None, links={'Color Blend':
                                                    ['tex', 1]}),
                           a, _IMAGE), **none)
    for label, graph in (
            ('Max Shellac (nothing, Halcyon) at Color Blend 0.5',
             _tree(_shellac(None, a), a)),
            ('Max Shellac (nothing, Halcyon), Color Blend 1 from a Value '
             'node', _tree(_shellac(None, a,
                                    links={'Color Blend': ['val', 0]}),
                           a, dict(_VALUE, props={'value': 1.0}))),
            ('Max Blend at 0.5 (Max Shellac at 1 (nothing, Halcyon), '
             'nothing)', _tree(_blend(_shellac(None, a, 1.0, nid='sh'),
                                      None),
                               _shellac(None, a, 1.0, nid='sh'), a)),
            ('Max Composite (Halcyon | nothing)',
             _tree(_composite(a, None), a)),
            ('every socket linked: Max Top/Bottom (Halcyon, Halcyon)',
             _tree(_topbottom(a, a), a))):
        got = _block(graph)
        check(f'{label}: still shades on the driver', got is None, str(got))


def test_q11_the_rules_edges_are_held_one_by_one():
    """Second review, of the tests. Mutants of the rule that every check
    survived, each with the picture it lets through: 'every lobe's
    colour is free' (a mask over two Specular BSDFs of two Specular
    colours, 1.53 from the CPU's frame on 56 pixels); a BLENDED master
    field added to the free set (Glossiness 40 and 2: 1.82 on 117); the
    Mix Shader's held ends swapped (0.48 on every pixel of the Ball); a
    free key dropped, the empty side a Max Blend keeps, a full Mix
    layer's resets (exact frames sent to the CPU unseen). One row each,
    and one check that no field closure_to_surface blends by weight is
    in the free set at all."""
    red, blue = (0.8, 0.3, 0.2, 1.0), (0.2, 0.4, 0.9, 1.0)
    d, d2 = _diffuse('a'), _diffuse('b', (0.9, 0.1, 0.1, 1.0))
    d3, g = _diffuse('c', (0.2, 0.3, 0.9, 1.0)), _glossy('g')
    # ---- only the slot's own colour is free
    got = _weighs(_masked(_specular('pa'), _with(
        _specular('pb'), Specular=[0.2, 0.9, 0.3, 1.0])))
    check('a mask over two Specular BSDFs of two Specular colours: '
          'refused for it', got is not None
          and "differ in the glossy lobe's color (" in got, str(got))
    for sock, value, key in (
            ('Glossiness', 2.0, 'glossiness'), ('Roughness', 0.9, 'roughness'),
            ('Opacity', 0.5, 'opacity'), ('Ambient', 0.2, 'ambient'),
            ('Diffuse Level', 0.4, 'diffuse_level'),
            ('Specular Color', [1.0, 0.2, 0.2, 1.0], 'spec_color'),
            ('Metalness', 0.8, 'metallic'),
            ('Self-Illumination', [0.5, 0.5, 0.0, 1.0], 'emission'),
            ('Reflection', 0.5, 'reflect'), ('Toon Size', 0.9, 'toon_size')):
        got = _weighs(_masked(_master('pa'), _with(_master('pb'),
                                                   **{sock: value})))
        check(f'a mask over two Halcyon Shaders that differ in {sock}: '
              'refused for it', got is not None
              and f'differ in {key} (' in got, str(got))
    import inspect
    src = inspect.getsource(R.closure_to_surface)
    blended = set(re.findall(r"hmix\('(\w+)'", src)) | set(
        re.findall(r"\(\s*'(\w+)',\s*'\w+',\s*'[vc]',", src))
    check('no field closure_to_surface blends by weight is in the free set',
          len(blended) > 100 and {'glossiness', 'rim', 'alpha_steps'}
          <= blended and not blended & GM.UNBLENDED_MASTER,
          f'{len(blended)} blended; in the set: '
          f'{sorted(blended & GM.UNBLENDED_MASTER)}')
    # ---- what IS free and decides something stays on the driver
    for label, graph in (
            ('a mask over two Glossy BSDFs at Anisotropy 0 and 0.6',
             _masked(_glossy('pa'), _with(_glossy('pb'), Anisotropy=0.6),
                     -0.9)),
            ('... and at two Rotations',
             _masked(_with(_glossy('pa'), Anisotropy=0.6),
                     _with(_glossy('pb'), Anisotropy=0.6, Rotation=0.25),
                     -0.9))):
        got = _weighs(graph, 'specular')
        check(f'{label}: the pass carries it', got is None, str(got))
        _agrees(label, graph)
    _agrees('a mask over a Halcyon Shader and a Faceted one, the Faceted '
            'side the lighter',
            _masked(_master('pa', red),
                    _with(_master('pb', blue), props={'faceted': True})))
    # ---- an end that keeps an EMPTY side is that side: nothing, baked
    _agrees('Max Blend (Diffuse, nothing) at Mix Amount 1',
            _tree(_blend(d, None, 1.0), d))
    _agrees('Max Shellac (nothing, Diffuse) at Color Blend 0',
            _tree(_shellac(None, d, 0.0), d))
    # ---- a Mix layer at full Amount is that layer, whatever lay under it
    full = _tree(_composite(d, d2, 'ADD', second=d3, Amount_2=1.0),
                 d, d2, d3)
    check('Max Composite, an Add layer UNDER a Mix layer at Amount 1: the '
          'Mix layer alone', _block(full) is None, str(_block(full)))
    _agrees('... and its frame', full)
    # (beside another node the rule asks whether a compound SUMS: the
    # full Mix layer took the Add layer under it away, so it does not)
    d4 = _diffuse('e', (0.7, 0.7, 0.1, 1.0))
    comp = _composite(d, d2, 'ADD', second=d3, Amount_2=1.0, nid='cm')
    beside = _tree(_mix(comp, d4), comp, d, d2, d3, d4)
    check('... and beside another shader node nothing under it is summed',
          _block(beside) is None, str(_block(beside)))
    _agrees('... that frame', beside)
    # ---- WHICH side a held Fac keeps
    v0 = dict(_VALUE, props={'value': 0.0})
    v1 = dict(_VALUE, props={'value': 1.0})
    inner = _mix(g, d2, nid='m1')
    token = 'a Mix Shader blends ShaderNodeBsdfGlossy'
    _agrees('Mix Shader at Fac 0 (Diffuse, Mix at 0.5 (Glossy, Diffuse))',
            _tree(_mix(d, inner, 0.0), inner, d, g, d2))
    _refuses('Mix Shader at Fac 1 (Diffuse, Mix at 0.5 (Glossy, Diffuse))',
             _tree(_mix(d, inner, 1.0), inner, d, g, d2), token)
    got0 = _block(_tree(_mix(d, inner, fac_link=['val', 0]),
                        inner, d, g, d2, v0))
    got1 = _block(_tree(_mix(d, inner, fac_link=['val', 0]),
                        inner, d, g, d2, v1))
    check('... the same two with the Fac fed by a Value node',
          got0 is None and got1 is not None and token in got1,
          f'{got0} / {got1}')


# ------------------------------------- what a shader node's own socket holds


#: the sockets Blender gives its own shader nodes, (name, kind, default):
#: the node as it is added, not the two or three sockets _bsdf writes
_BLENDER_SOCKETS = {
    'ShaderNodeBsdfDiffuse': (
        ('Color', 'RGBA', (0.1, 0.7, 0.2, 1.0)), ('Roughness', 'VALUE', 0.0),
        ('Normal', 'VECTOR', (0.0, 0.0, 0.0))),
    'ShaderNodeBsdfGlossy': (
        ('Color', 'RGBA', (0.9, 0.2, 0.9, 1.0)), ('Roughness', 'VALUE', 0.6),
        ('Anisotropy', 'VALUE', 0.0), ('Rotation', 'VALUE', 0.0),
        ('Normal', 'VECTOR', (0.0, 0.0, 0.0)),
        ('Tangent', 'VECTOR', (0.0, 0.0, 0.0))),
    'ShaderNodeBsdfMetallic': (
        ('Base Color', 'RGBA', (0.9, 0.6, 0.2, 1.0)),
        ('Edge Tint', 'RGBA', (0.7, 0.8, 0.9, 1.0)),
        ('IOR', 'VECTOR', (2.7, 0.8, 0.14)),
        ('Extinction', 'VECTOR', (2.3, 3.6, 1.4)),
        ('Roughness', 'VALUE', 0.6), ('Anisotropy', 'VALUE', 0.0),
        ('Rotation', 'VALUE', 0.0), ('Normal', 'VECTOR', (0.0, 0.0, 0.0)),
        ('Tangent', 'VECTOR', (0.0, 0.0, 0.0))),
    'ShaderNodeEeveeSpecular': (
        ('Base Color', 'RGBA', (0.2, 0.5, 0.8, 1.0)),
        ('Specular', 'RGBA', (1.0, 0.9, 0.7, 1.0)),
        ('Roughness', 'VALUE', 1.0),
        ('Emissive Color', 'RGBA', (0.0, 0.0, 0.0, 1.0)),
        ('Transparency', 'VALUE', 0.0), ('Normal', 'VECTOR', (0.0, 0.0, 0.0)),
        ('Clear Coat', 'VALUE', 0.0), ('Clear Coat Roughness', 'VALUE', 0.0),
        ('Clear Coat Normal', 'VECTOR', (0.0, 0.0, 0.0))),
    'ShaderNodeBsdfTransparent': (
        ('Color', 'RGBA', (1.0, 1.0, 1.0, 1.0)),),
    'ShaderNodeEmission': (
        ('Color', 'RGBA', (0.9, 0.5, 0.1, 1.0)), ('Strength', 'VALUE', 1.0)),
}


def _plain(idname, nid='pb', links=None, **values):
    """One of Blender's own shader nodes with EVERY socket Blender gives
    it; `links` wires some by name, `values` sets some (underscores for
    spaces)."""
    links = links or {}
    vals = {k.replace('_', ' '): v for k, v in values.items()}
    rows = _BLENDER_SOCKETS[idname]
    unknown = (set(links) | set(vals)) - {name for name, _k, _d in rows}
    if unknown:
        raise KeyError(f'no socket called {sorted(unknown)}')
    ins = []
    for name, kind, default in rows:
        v = vals.get(name, default)
        ins.append(_sk(name, kind, list(v) if kind != 'VALUE' else float(v),
                       links.get(name)))
    return {'id': nid, 'bl_idname': idname, 'props': {}, 'inputs': ins,
            'outputs': [{'name': 'Emission' if idname == 'ShaderNodeEmission'
                         else 'BSDF', 'type': 'SHADER'}]}


_SOCKET_KIND = {'NodeSocketColor': 'RGBA', 'NodeSocketFloat': 'VALUE',
                'NodeSocketVector': 'VECTOR',
                'HALCYON_BlendValueSocket': 'VALUE'}
#: the seven master shaders, as the Add menu makes them
_MASTERS = ('HALCYON_ShaderNode', 'HALCYON_ConsoleShaderNode',
            'HALCYON_AnimeShaderNode', 'HALCYON_CartoonNode',
            'HALCYON_BIMaterialNode', 'HALCYON_MaxStandardNode',
            'HALCYON_MaxRaytraceNode')


def _declared(idname):
    """(kind, name, identifier or None, default) of every input socket a
    master shader's own class declares (nodes/shader_nodes,
    nodes/max_nodes): the node as Blender builds it."""
    from ..nodes import max_nodes as MN
    from ..nodes import shader_nodes as SN
    cls = getattr(SN, idname, None) or getattr(MN, idname)
    rows = getattr(cls, 'BI_SOCKETS', None) or cls.SOCKETS
    out = []
    for row in rows:
        kind, name = row[0], row[1]
        out.append((_SOCKET_KIND[kind], name,
                    row[2] if len(row) == 4 else None, row[-1]))
    return out


def _real(idname, nid='pb', props=None, links=None, **values):
    """A master shader with every socket its class declares, at its
    defaults: `links` wires some by display name, `values` sets some."""
    links = links or {}
    vals = {k.replace('_', ' '): v for k, v in values.items()}
    rows = _declared(idname)
    unknown = (set(links) | set(vals)) - {name for _k, name, _i, _d in rows}
    if unknown:
        raise KeyError(f'{idname} has no socket called {sorted(unknown)}')
    ins = []
    for kind, name, ident, default in rows:
        v = vals.get(name, default)
        if v is None:
            v = {'VALUE': 0.0, 'RGBA': [0, 0, 0, 1], 'VECTOR': [0, 0, 0]}[kind]
        sk = _sk(name, kind, list(v) if hasattr(v, '__len__') else float(v),
                 links.get(name))
        if ident is not None:
            sk['identifier'] = ident
        ins.append(sk)
    return {'id': nid, 'bl_idname': idname, 'props': dict(props or {}),
            'inputs': ins, 'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}


def _reads(graph, slot=None, paint=False, clock=(0.0, 1), corner=None):
    """The socket rule itself (GS._socket_block) on the evaluator's own
    closures: its refusal, or None. No frame, no probe, nothing the
    sixteen fragments could have been lucky with. `slot` is the routed
    chain's ('specular' for a glossy node alone, 'emission'), `paint`
    whether the mesh has a colour layer, `corner` what a vertex- or
    face-rate pass is handed of the bake (None: the pixel rate)."""
    mat = Material(name='P', index=0, graph=graph)
    why, _plain_colour = GS._socket_block(
        graph, _cache(graph), mat, RenderSettings(), {}, paint,
        set(GM.per_pixel_fields(graph)), slot, clock=clock, corner=corner)
    return why


def _named(why):
    """(the node, the socket, the field) a refusal of the socket rule
    names, or its text when it names none."""
    m = re.match(r"(.+?)'s (.+?) is linked to \w+, which can vary across "
                 r'the surface, and the frame pass bakes (\w+) as one '
                 r'value for the material', str(why))
    return m.groups() if m else str(why)


def _mask(thr=-0.5):
    """The mask by position of _masked, as nodes: ['gt', 0] is 1 where
    x > thr. At -0.5 it is on 11 of the Ball's 152 pixels and on none of
    the sixteen the probe draws; at -0.9 on 81."""
    return (_GEO, _SEP, _gt(thr))


def test_q12_a_shader_nodes_own_socket_is_read_from_the_tree():
    """The pass carries ONE colour chain and bakes every other field as
    one number per material, from sixteen probed fragments. test_q4 reads
    from the tree what a blend's WEIGHTS do to those numbers; what a
    shader node's OWN socket does to them was still the sample's to say.
    A Diffuse or a Specular BSDF's linked Roughness or Specular colour,
    and any socket of a master shader inside a blend (where no per-pixel
    chain is emitted for it): where the sixteen fragments saw one value
    the frame engaged with it, and the plan, which holds no camera,
    served every later view. On the tree this test was written against:
    a Specular BSDF whose Specular colour is a mask, planned from the
    side the mask does not show and seen from the other, 1.705 from the
    CPU device's frame on 56 pixels; Mix Shader at 0.5 of two Halcyon
    Shaders with the mask on one's Specular Level, 0.821 on 46; a mask
    on 11 pixels over a Specular BSDF's Emissive Color, 1.000 on all 11
    from the one view."""
    red, blue = (0.8, 0.3, 0.2, 1.0), (0.2, 0.4, 0.9, 1.0)
    m = ['gt', 0]
    ma = _master('pa', red)

    def mixed(node, *extra, fac=0.5):
        return _tree(_mix(ma, node, fac), ma, node, *extra)

    # ---- one view. The mask at -0.5 is on 11 of the Ball's 152 pixels
    # and on none of the sixteen the probe draws: every one of these ENGAGED
    # (apart: Specular colour 0.126 on 4 pixels, Glossy Roughness 1.726
    # on 6, Emissive Color 1.000 on 11, Self-Illumination 0.500 on 11,
    # Diffuse Level 0.596 on 7, Specular Level 0.025 on 2, Ambient 0.110
    # on 11, Rim Amount 0.166 on 10, the Diffuse's Roughness 0.488 on 7)
    rough = _with(_specular('pb'), Roughness=1.0)
    _refuses('a mask on 11 pixels on a Specular BSDF\'s Specular colour',
             _tree(_link(rough, Specular=m), *_mask()),
             "a Specular BSDF's Specular is linked to")
    _refuses('... on a Glossy BSDF\'s Roughness',
             _tree(_link(_with(_glossy('pb'), Roughness=0.6), Roughness=m),
                   *_mask()), "a Glossy BSDF's Roughness is linked to")
    _refuses('... on a Specular BSDF\'s Emissive Color',
             _tree(_plain('ShaderNodeEeveeSpecular',
                          links={'Emissive Color': m}), *_mask()),
             "a Specular BSDF's Emissive Color is linked to")
    for sock, field in (('Specular Level', 'specular_level'),
                        ('Self-Illumination', 'emission'),
                        ('Diffuse Level', 'diffuse_level')):
        _refuses(f'Mix at 0.5 of two Halcyon Shaders, the mask on one\'s '
                 f'{sock}',
                 mixed(_link(_master('pb', blue), {sock: m}), *_mask()),
                 f"a Halcyon Shader's {sock} is linked to ShaderNodeMath, "
                 f'which can vary across the surface, and the frame pass '
                 f'bakes {field}')
    _refuses('one Halcyon Shader, the mask on its Ambient',
             _tree(_link(_master('pb'), Ambient=m), *_mask()),
             "a Halcyon Shader's Ambient is linked to")
    _refuses('... on its Rim Amount',
             _tree(_link(_master('pb'), Rim_Amount=m), *_mask()),
             "a Halcyon Shader's Rim Amount is linked to")
    _refuses('a Diffuse BSDF\'s Roughness under Override Oren-Nayar',
             _tree(_link(_diffuse('pb'), Roughness=m), *_mask()),
             "a Diffuse BSDF's Roughness is linked to",
             force_model='OREN_NAYAR')
    # ... and what stays on the driver: the CPU's frame
    _agrees('one Halcyon Shader with the mask on its own Specular Level '
            '(a chain per pixel: the way to keep the look on the driver)',
            _tree(_link(_master('pb'), Specular_Level=m), *_mask(-0.9)))
    _agrees('... on its Glossiness and Roughness as well',
            _tree(_link(_master('pb'), Specular_Level=m, Glossiness=m,
                        Roughness=m), *_mask(-0.9)))
    _agrees('a Specular BSDF, Roughness from a Value node and Specular '
            'from an RGB node',
            _tree(_link(_specular('pb'), Roughness=['val', 0],
                        Specular=['rgb', 0]),
                  dict(_VALUE, props={'value': 0.9}), _RGB))
    _agrees('a Halcyon Shader in a Mix, Specular Level from a Value node',
            mixed(_link(_master('pb', blue), Specular_Level=['val', 0]),
                  dict(_VALUE, props={'value': 0.9})))
    _agrees('... from arithmetic over the Value node',
            mixed(_link(_master('pb', blue), Specular_Level=['half', 0]),
                  dict(_VALUE, props={'value': 0.9}),
                  _math('half', 'MULTIPLY', ['val', 0], 2.0)))
    _agrees('... from a clock',
            mixed(_link(_master('pb', blue), Specular_Level=['osc', 0]),
                  dict(_CLOCK, inputs=[
                      _sk('Speed', 'VALUE', 0.25),
                      _sk('Phase', 'VALUE', 0.6), _sk('Min', 'VALUE', 0.0),
                      _sk('Max', 'VALUE', 1.0)])))
    _agrees('an image on the Diffuse Color of a Halcyon Shader in a Mix',
            mixed(_link(_master('pb', blue), Diffuse_Color=['tex', 0]),
                  _IMAGE))
    _agrees('an image on a Glossy BSDF\'s Color',
            _tree(_link(_glossy('pb'), Color=['tex', 0]), _IMAGE))
    _agrees('Mix at Fac 0 (Diffuse, Diffuse whose Roughness is the mask)',
            _tree(_mix(_diffuse('pa'), _link(_diffuse('pb'), Roughness=m),
                       0.0), _diffuse('pa'),
                  _link(_diffuse('pb'), Roughness=m), *_mask()))
    # ---- the plan outlives the view it was made from (test_q4's two
    # frames): from the side the mask does not show, then the default
    # camera. The second was served the first one's bake
    size = (96, 72)
    for label, graph, token in (
            ('a Specular BSDF whose Specular colour is the mask',
             _tree(_link(rough, Specular=m), *_mask(-0.9)),
             "a Specular BSDF's Specular is linked to"),
            ('Mix at 0.5 of two Halcyon Shaders, the mask on one\'s '
             'Specular Level',
             mixed(_link(_master('pb', blue), Specular_Level=m),
                   *_mask(-0.9)),
             "a Halcyon Shader's Specular Level is linked to")):
        cpu, _v = _render({1: graph}, 'CPU', size=size)
        GS._PLAN_CACHE.clear()
        with fakedevice.installed():
            _one, v1 = _render({1: graph}, 'GPU', size=size,
                               prep=_from((-9.0, 0.2, 2.0)))
            two, v2 = _render({1: graph}, 'GPU', size=size)
        check(f'{label}, from the side the mask does not show: refused '
              'there, from the tree',
              v1.get('engaged') is False and token in str(v1.get('why')),
              str(v1.get('why'))[:150])
        check('... and the view that shows it is the CPU\'s frame',
              v2.get('engaged') is False and np.array_equal(two, cpu),
              f'engaged {v2.get("engaged")}, '
              f'{float(np.abs(two - cpu).max()):.3f} apart on '
              f'{int((np.abs(two - cpu).max(axis=2) > TOL).sum())} pixels')
    # the same two views of the look kept on the driver: both engage,
    # and the second is right from the first one's plan
    graph = _tree(_link(_master('pb'), Specular_Level=m), *_mask(-0.9))
    cpu, _v = _render({1: graph}, 'CPU', size=size)
    GS._PLAN_CACHE.clear()
    with fakedevice.installed():
        _one, v1 = _render({1: graph}, 'GPU', size=size,
                           prep=_from((-9.0, 0.2, 2.0)))
        h0 = GS.PLAN_STATS['hit']
        two, v2 = _render({1: graph}, 'GPU', size=size)
        hits = GS.PLAN_STATS['hit'] - h0
    d = float(np.abs(two - cpu).max())
    check('one Halcyon Shader with the mask on its own Specular Level '
          'engages from both views, the second on the first one\'s plan: '
          'the CPU\'s frame',
          v1.get('engaged') is True and v2.get('engaged') is True
          and hits == 1 and d <= TOL,
          f'{v1.get("engaged")} / {v2.get("engaged")}, hits {hits}, '
          f'{d:.2e} apart')


def test_q13_the_socket_rule_names_the_socket_and_the_field():
    """The rule of test_q12 itself, on the evaluator's own closures: no
    frame, no probe, nothing sixteen fragments could have been lucky
    with. What can vary is read from the tree by the TYPE of the node
    behind a socket (material._can_vary); which field of the surface a
    socket lands in is asked of the node's own evaluator and of
    closure_to_surface (shade._socket_block); and a refusal names the
    node, the socket and the field."""
    said = 'which can vary across the surface, and the frame pass bakes'
    red, blue = (0.8, 0.3, 0.2, 1.0), (0.2, 0.4, 0.9, 1.0)
    m = ['gt', 0]
    ma = _master('pa', red)

    def mixed(node, *extra, fac=0.5):
        return _tree(_mix(ma, node, fac), ma, node, *extra)

    # ---- what can vary: read from the tree, by the node's type
    nodes = {n['id']: n for n in (
        _VALUE, _RGB, _CLOCK, _IMAGE, _math('half', 'MULTIPLY', ['val', 0]),
        _math('wave', 'MULTIPLY', ['osc', 0]),
        _math('part', 'MULTIPLY', ['gt', 0]),
        dict(_CLOCK, id='fast', inputs=[
            _sk('Speed', 'VALUE', 0.25, ['gt', 0])] + _CLOCK['inputs'][1:]),
        _math('self', 'ADD', ['self', 0]),
        {'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {},
         'inputs': [_sk('Input', 'VALUE', 0.0, ['val', 0])],
         'outputs': [{'name': 'Output', 'type': 'VALUE'}]},
        {'id': 'bare', 'bl_idname': 'NodeReroute', 'props': {},
         'inputs': [_sk('Input', 'VALUE', 0.0)],
         'outputs': [{'name': 'Output', 'type': 'VALUE'}]}) + _mask()}
    for label, link, want in (
            ('an unlinked socket', None, False),
            ('a Value node', ['val', 0], False),
            ('an RGB node, its twin for a colour', ['rgb', 0], False),
            ('a Value node behind a Reroute', ['rr', 0], False),
            ('arithmetic over a Value node', ['half', 0], False),
            ('a clock', ['osc', 0], False),
            ('arithmetic over a clock', ['wave', 0], False),
            ('an image', ['tex', 0], True),
            ('a mask by position', ['gt', 0], True),
            ('arithmetic over the mask', ['part', 0], True),
            ('a clock whose Speed is the mask', ['fast', 0], True),
            ('a Reroute fed by nothing', ['bare', 0], True),
            ('a node that feeds itself', ['self', 0], True)):
        got = GM._can_vary(nodes, _sk('Roughness', 'VALUE', 0.5, link))
        check(f'{label}: {"can vary" if want else "one value"} across the '
              'surface', got is want, str(got))
    # ---- the rule itself, on the evaluator's own closures: refused, and
    # for the socket and the field
    for label, graph, slot, want in (
            ('a Diffuse BSDF whose Roughness is the mask',
             _tree(_link(_diffuse('pb'), Roughness=m), *_mask()), None,
             ('a Diffuse BSDF', 'Roughness', 'glossiness')),
            ('a Specular BSDF whose Specular colour is the mask',
             _tree(_link(_specular('pb'), Specular=m), *_mask()), None,
             ('a Specular BSDF', 'Specular', 'specular')),
            ('... whose Specular colour is an image',
             _tree(_link(_specular('pb'), Specular=['tex', 0]), _IMAGE),
             None, ('a Specular BSDF', 'Specular', 'specular')),
            ('... whose Roughness is an image\'s alpha',
             _tree(_link(_specular('pb'), Roughness=['tex', 1]), _IMAGE),
             None, ('a Specular BSDF', 'Roughness', 'glossiness')),
            ('... whose Emissive Color is the mask',
             _tree(_plain('ShaderNodeEeveeSpecular',
                          links={'Emissive Color': m}), *_mask()), None,
             ('a Specular BSDF', 'Emissive Color', 'emission')),
            ('... whose Transparency is the mask',
             _tree(_plain('ShaderNodeEeveeSpecular',
                          links={'Transparency': m}), *_mask()), None,
             ('a Specular BSDF', 'Transparency', 'opacity')),
            ('a Glossy BSDF whose Roughness is the mask',
             _tree(_link(_glossy('pb'), Roughness=m), *_mask()), 'specular',
             ('a Glossy BSDF', 'Roughness', 'glossiness')),
            ('... whose Anisotropy is the mask',
             _tree(_link(_glossy('pb'), Anisotropy=m), *_mask()), 'specular',
             ('a Glossy BSDF', 'Anisotropy', 'anisotropy')),
            ('... whose Rotation is the mask',
             _tree(_link(_glossy('pb'), Rotation=m), *_mask()), 'specular',
             ('a Glossy BSDF', 'Rotation', 'aniso_rot')),
            ('a Metallic BSDF whose Roughness is the mask',
             _tree(_link(_metallic('pb'), Roughness=m), *_mask()),
             'specular', ('a Metallic BSDF', 'Roughness', 'glossiness')),
            ('Mix at 0.5 of two Halcyon Shaders, the mask on one\'s '
             'Specular Level',
             mixed(_link(_master('pb', blue), Specular_Level=m), *_mask()),
             None, ('a Halcyon Shader', 'Specular Level',
                    'specular_level')),
            ('... on its Glossiness',
             mixed(_link(_master('pb', blue), Glossiness=m), *_mask()),
             None, ('a Halcyon Shader', 'Glossiness', 'glossiness')),
            ('... on its Roughness',
             mixed(_link(_master('pb', blue), Roughness=m), *_mask()),
             None, ('a Halcyon Shader', 'Roughness', 'roughness')),
            ('... an image on its Specular Color',
             mixed(_link(_master('pb', blue), Specular_Color=['tex', 0]),
                   _IMAGE), None,
             ('a Halcyon Shader', 'Specular Color', 'specular')),
            ('... the mask on its Self-Illumination',
             mixed(_link(_master('pb', blue), {'Self-Illumination': m}),
                   *_mask()), None,
             ('a Halcyon Shader', 'Self-Illumination', 'emission')),
            ('... on its Opacity',
             mixed(_link(_master('pb', blue), Opacity=m), *_mask()), None,
             ('a Halcyon Shader', 'Opacity', 'opacity')),
            ('... arithmetic over the mask on its Diffuse Level',
             mixed(_link(_master('pb', blue), Diffuse_Level=['part', 0]),
                   _math('part', 'MULTIPLY', m), *_mask()), None,
             ('a Halcyon Shader', 'Diffuse Level', 'diffuse_level')),
            ('Max Blend at 0.5 of the same two',
             _tree(_blend(ma, _link(_master('pb', blue), Specular_Level=m)),
                   ma, _link(_master('pb', blue), Specular_Level=m),
                   *_mask()), None,
             ('a Halcyon Shader', 'Specular Level', 'specular_level')),
            ('Add Shader of the same two',
             _tree(_add(ma, _link(_master('pb', blue), Specular_Level=m)),
                   ma, _link(_master('pb', blue), Specular_Level=m),
                   *_mask()), None,
             ('a Halcyon Shader', 'Specular Level', 'specular_level')),
            ('Mix of a Halcyon Shader and a Diffuse BSDF, the mask on the '
             'Diffuse\'s Roughness',
             mixed(_link(_diffuse('pb'), Roughness=m), *_mask()), None,
             ('a Diffuse BSDF', 'Roughness', 'glossiness')),
            # a master that feeds the Surface ALONE: the sockets no
            # per-pixel chain is emitted for (material.per_pixel_fields)
            ('one Halcyon Shader, the mask on its Ambient',
             _tree(_link(_master('pb'), Ambient=m), *_mask()), None,
             ('a Halcyon Shader', 'Ambient', 'ambient')),
            ('... on its Rim Amount',
             _tree(_link(_master('pb'), Rim_Amount=m), *_mask()), None,
             ('a Halcyon Shader', 'Rim Amount', 'rim')),
            ('... on its Reflection',
             _tree(_link(_master('pb'), Reflection=m), *_mask()), None,
             ('a Halcyon Shader', 'Reflection', 'reflect'))):
        got = _reads(graph, slot)
        check(f'{label}: refused, for the socket and the field',
              got is not None and said in got and _named(got) == want
              and ' -- this material shades on the CPU exactly' in got,
              str(got)[:200])
    # (the way back onto the driver is named where there is one: the
    # converter moves the link of one of Blender's own nodes to a socket
    # a Halcyon Shader carries per pixel -- core/convert.SOURCES)
    hint = '(Convert to Halcyon Shader carries the socket per pixel)'
    for label, graph, slot, want in (
            ('a Specular BSDF alone, its Specular colour',
             _tree(_link(_specular('pb'), Specular=m), *_mask()), None, True),
            ('a Glossy BSDF alone, its Rotation',
             _tree(_link(_glossy('pb'), Rotation=m), *_mask()), 'specular',
             True),
            ('a Specular BSDF alone, its Transparency (the converter does '
             'not move it)',
             _tree(_plain('ShaderNodeEeveeSpecular',
                          links={'Transparency': m}), *_mask()), None, False),
            ('a Diffuse BSDF in a Mix',
             mixed(_link(_diffuse('pb'), Roughness=m), *_mask()), None,
             False),
            ('one Halcyon Shader, its Ambient',
             _tree(_link(_master('pb'), Ambient=m), *_mask()), None, False)):
        got = str(_reads(graph, slot))
        check(f'{label}: the refusal {"names" if want else "does not name"} '
              'the converter', got.endswith(hint) is want, got[-90:])
    # ---- ... and what the pass carries, or a constant, refuses nothing
    for label, graph, slot in (
            # the ONE colour chain
            ('an image on a Diffuse BSDF\'s Color',
             _tree(_link(_diffuse('pb'), Color=['tex', 0]), _IMAGE), None),
            ('an image on a Specular BSDF\'s Base Color',
             _tree(_link(_specular('pb'), Base_Color=['tex', 0]), _IMAGE),
             None),
            ('an image on a Glossy BSDF\'s Color (the routed chain)',
             _tree(_link(_glossy('pb'), Color=['tex', 0]), _IMAGE),
             'specular'),
            ('an Emission whose Color and Strength are both linked',
             _tree(_plain('ShaderNodeEmission', links={
                 'Color': ['tex', 0], 'Strength': m}), _IMAGE, *_mask()),
             'emission'),
            ('an image on the Diffuse Color of a Halcyon Shader in a Mix',
             mixed(_link(_master('pb', blue), Diffuse_Color=['tex', 0]),
                   _IMAGE), None),
            # one value by the node's type
            ('a Specular BSDF, Roughness from a Value node',
             _tree(_link(_specular('pb'), Roughness=['val', 0]), _VALUE),
             None),
            ('... Specular from an RGB node',
             _tree(_link(_specular('pb'), Specular=['rgb', 0]), _RGB), None),
            ('a Halcyon Shader in a Mix, Specular Level from a Value node',
             mixed(_link(_master('pb', blue), Specular_Level=['val', 0]),
                   _VALUE), None),
            ('... from arithmetic over the Value node',
             mixed(_link(_master('pb', blue), Specular_Level=['half', 0]),
                   _VALUE, _math('half', 'MULTIPLY', ['val', 0])), None),
            ('... from a clock',
             mixed(_link(_master('pb', blue), Specular_Level=['osc', 0]),
                   _CLOCK), None),
            # a master alone: what per_pixel_fields grants is a chain
            ('one Halcyon Shader, the mask on its Specular Level',
             _tree(_link(_master('pb'), Specular_Level=m), *_mask()), None),
            ('... on its Glossiness, Roughness and Opacity',
             _tree(_link(_master('pb'), Glossiness=m, Roughness=m,
                         Opacity=m), *_mask()), None),
            ('... an image on its Specular Color and Self-Illumination',
             _tree(_link(_master('pb'), {'Self-Illumination': ['tex', 0]},
                         Specular_Color=['tex', 0]), _IMAGE), None),
            # a socket its node does not read
            ('a Glossy BSDF whose Tangent is linked',
             _tree(_plain('ShaderNodeBsdfGlossy',
                          links={'Tangent': ['geo', 1]}), _GEO), 'specular'),
            ('a Specular BSDF whose Clear Coat is the mask',
             _tree(_plain('ShaderNodeEeveeSpecular',
                          links={'Clear Coat': m}), *_mask()), None),
            ('a Metallic BSDF whose Edge Tint is an image',
             _tree(_plain('ShaderNodeBsdfMetallic',
                          links={'Edge Tint': ['tex', 0]}), _IMAGE),
             'specular'),
            # the side a held Fac drops carries no weight
            ('Mix at Fac 0 (Diffuse, Diffuse whose Roughness is the mask)',
             _tree(_mix(_diffuse('pa'), _link(_diffuse('pb'), Roughness=m),
                        0.0), _diffuse('pa'),
                   _link(_diffuse('pb'), Roughness=m), *_mask()), None)):
        got = _reads(graph, slot)
        check(f'{label}: the pass carries it', got is None, str(got)[:200])


def _ball_job(**kw):
    """(scene, job, G-buffer, the Ball's pixels): what GS._probe_material
    is handed, on the demo scene -- to call the probe on EVERY pixel of
    a material instead of sixteen."""
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
    st.threads = 1
    for k, v in kw.items():
        if not hasattr(st, k):
            raise AttributeError(f'no setting called {k}')
        setattr(st, k, v)
    sc = demo_scene(st, with_texture=True)
    R.clear_caches()
    view, _p, vp, eye = R.camera_matrices(sc.camera, W, H)
    g = raster.GBuffer(W, H)
    raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g,
                     depth_bits=st.depth_precision)
    R._build_shadows(sc, st, sc.mesh)
    job = R.ShadeJob(sc, st, R.prepare_textures(sc, st), None, view, eye,
                     W, H)
    py, px = np.nonzero(g.tri >= 0)
    mine = sc.mesh.mat_index[g.tri[py, px]] == 1
    return sc, job, g, py[mine], px[mine]


def _probed(rig, graph, rule=True):
    """(bake, why) of the frame probe for `graph` on the Ball, shown ALL
    of its pixels. `rule=False` leaves the socket rule out: the answer
    of the sample alone."""
    sc, job, g, py, px = rig
    sc.materials[1] = Material(name='P1', index=sc.materials[1].index,
                               graph=graph)
    job.__dict__.pop('_lobe_rank', None)
    real = GS._socket_block
    if not rule:
        GS._socket_block = lambda *a, **k: (None, True)
        GS._SOCKET_VERDICTS.clear()       # (not what was answered before)
    try:
        bake, _idx, why = GS._probe_material(job, g, 1, py, px)
    finally:
        GS._socket_block = real
        if not rule:
            GS._SOCKET_VERDICTS.clear()
    return bake, why


def _only_reads_its_sockets_and_the_clock(fn):
    """What is wrong with an evaluator that claims to read nothing of the
    surface, from its source: every use of the evaluator it is handed
    must be a read of one of the node's own sockets (ev.input,
    ev.has_link, _opt(ev, ...)) or of the batch size, and every use of
    the shading context one of the clock (.time, .frame) or the batch
    size. [] when nothing is."""
    import ast
    import inspect
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    fdef = tree.body[0]
    ev = fdef.args.args[0].arg
    clock = ('time', 'frame', 'n')
    wrong = []
    alias = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Name) and node.id == ev):
            continue
        up = parent.get(node)
        if isinstance(up, ast.Attribute) and up.attr in ('input', 'has_link',
                                                         'n'):
            continue
        if isinstance(up, ast.Call) and isinstance(up.func, ast.Name) \
                and up.func.id == '_opt' and up.args and up.args[0] is node:
            continue
        if isinstance(up, ast.Attribute) and up.attr == 'ctx':
            upup = parent.get(up)
            if isinstance(upup, ast.Attribute) and upup.attr in clock:
                continue
            if isinstance(upup, ast.Assign) and len(upup.targets) == 1 \
                    and isinstance(upup.targets[0], ast.Name):
                alias.add(upup.targets[0].id)
                continue
            wrong.append(f'line {node.lineno}: the context is handed on')
            continue
        wrong.append(f'line {node.lineno}: `{ev}` used for something else')
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in alias \
                and isinstance(node.ctx, ast.Load):
            up = parent.get(node)
            if not (isinstance(up, ast.Attribute) and up.attr in clock):
                wrong.append(f'line {node.lineno}: reads the context for '
                             f'{getattr(up, "attr", "itself")}')
    return wrong


def test_q14_the_socket_rule_is_the_probes_own_answer_shown_everything():
    """The socket rule holds no table of which socket lands in which
    field: it asks each node's own evaluator and closure_to_surface, on
    a surface where nothing is hidden (GS._unhidden_surface). So it must
    answer as the frame probe answers when the probe is shown EVERY
    pixel of the material and every linked socket varies in plain sight
    -- for every socket of every shader node, as its class declares
    them, alone and inside a blend, under each property that changes
    what a node reads. 1,300 sockets are asked. The two roads may differ
    in one thing, and do: a cel key's Light Azimuth and Elevation, which
    the node takes from the first fragment of each BATCH -- one value at
    every point the sample holds, and another in the next batch."""
    rig = _ball_job(transparency='NONE')
    # a mask no clamp flattens: 0.25 on one part of the Ball, 3.25 on
    # the rest (an IOR is floored at 1, a level capped there)
    wide = _math('wide', 'MULTIPLY_ADD', ['gt', 0], 3.0, 0.25)
    feed = {'VALUE': ['wide', 0], 'RGBA': ['tex', 0], 'VECTOR': ['geo', 1]}
    extra = _mask(-0.9) + (wide, _IMAGE)
    asked = 0
    wrong = []
    batch_reads = []

    def ask(label, graph):
        nonlocal asked
        asked += 1
        _bake, sample = _probed(rig, graph, rule=False)
        if sample is not None and 'varies' not in sample:
            return                # refused before the fields are read
        if sample is None:
            _bake, tree = _probed(rig, graph)
        else:
            tree = _reads(graph)
        if (sample is None) == (tree is None):
            return
        if sample is None and 'bakes cel_dir' in str(tree):
            batch_reads.append(label)
            return
        wrong.append(f'{label}: the sample {str(sample)[:60]!r}, the tree '
                     f'{str(tree)[:60]!r}')

    other = _real('HALCYON_ShaderNode', 'pa')
    for idname, prop_sets in (
            ('HALCYON_ShaderNode', ({},)),
            ('HALCYON_ConsoleShaderNode', ({},)),
            ('HALCYON_AnimeShaderNode', (
                {}, {'light_source': 'CAMERA'}, {'compat': 'ARCSYS'},
                {'compat': 'GENSHIN'}, {'compat': 'ZZZ'},
                {'compat': 'SPARKING'})),
            ('HALCYON_CartoonNode', ({}, {'light_source': 'WORLD'})),
            ('HALCYON_BIMaterialNode', (
                {}, {'use_transparency': True, 'use_mirror': True,
                     'diff_shader': 'MINNAERT'},
                {'diff_shader': 'FRESNEL', 'spec_shader': 'WARDISO'})),
            ('HALCYON_MaxStandardNode', (
                {}, {'ad_lock': False, 'self_illum_color': True},
                {'shader_type': 'MULTI_LAYER'})),
            ('HALCYON_MaxRaytraceNode', ({},))):
        for props in prop_sets:
            for kind, name, _ident, _d in _declared(idname):
                node = _real(idname, 'pb', props, {name: feed[kind]})
                tag = f'{idname} {props or ""} {name}'
                ask(f'{tag}, alone', _tree(node, *extra))
                ask(f'{tag}, in a Mix',
                    _tree(_mix(other, node), other, node, *extra))
    partner = {'ShaderNodeBsdfDiffuse': 'ShaderNodeBsdfDiffuse',
               'ShaderNodeBsdfGlossy': 'ShaderNodeBsdfMetallic',
               'ShaderNodeBsdfMetallic': 'ShaderNodeBsdfGlossy',
               'ShaderNodeEeveeSpecular': 'ShaderNodeEeveeSpecular',
               'ShaderNodeEmission': 'ShaderNodeEmission'}
    for idname, rows in _BLENDER_SOCKETS.items():
        for name, kind, _d in rows:
            node = _plain(idname, 'pb', {name: feed[kind]})
            ask(f'{idname} {name}, alone', _tree(node, *extra))
            if idname in partner:
                mate = _plain(partner[idname], 'pa')
                ask(f'{idname} {name}, in a Mix',
                    _tree(_mix(mate, node), mate, node, *extra))
    check('every socket of every shader node: the tree answers as the '
          'probe does when it is shown every pixel',
          not wrong and asked >= 1300, f'{asked} asked; ' + '; '.join(
              wrong[:6]) + (f' ... {len(wrong)} in all' if wrong else ''))
    check('... but for what a node takes from the first fragment of a '
          'batch, which no sample shows: a cel key\'s Light Azimuth and '
          'Elevation, on the Anime and the Cartoon Shader, alone and in '
          'a Mix',
          len(batch_reads) == 8 and all(
              ('Light Azimuth' in b or 'Light Elevation' in b)
              and ('CAMERA' in b or 'WORLD' in b) for b in batch_reads),
          f'{len(batch_reads)}: ' + '; '.join(batch_reads[:8]))
    # ---- the nodes the rule takes for ONE value read nothing of the
    # surface: held to their evaluators' own source
    listed = sorted(GM.SURFACE_BLIND_NODES)
    missing = [n for n in listed if n not in NE.DISPATCH]
    check('every node named as reading nothing of the surface has an '
          'evaluator', not missing, str(missing))
    for idname in listed:
        fn = NE.DISPATCH.get(idname)
        if fn is None:
            continue
        bad = _only_reads_its_sockets_and_the_clock(fn)
        check(f'{idname}: its evaluator reads its own sockets and the '
              'clock, and nothing of the shading point', not bad,
              '; '.join(bad))
    for idname in ('ShaderNodeTexImage', 'ShaderNodeNewGeometry',
                   'ShaderNodeTexCoord', 'ShaderNodeVertexColor',
                   'ShaderNodeObjectInfo', 'ShaderNodeLayerWeight',
                   'HALCYON_MeasureNode', 'HALCYON_RandomPerObjectNode',
                   'HALCYON_DitherNode', 'HALCYON_MarbleNode'):
        check(f'{idname} reads the surface: not on the list, and the '
              'guard says why',
              idname not in GM.SURFACE_BLIND_NODES
              and bool(_only_reads_its_sockets_and_the_clock(
                  NE.DISPATCH[idname])))


def test_q15_the_socket_rules_edges_are_held_one_by_one():
    """What the socket rule reads besides a socket, and where it stops:
    one row each, so that the part of it a row stands on cannot be taken
    out unseen."""
    m = ['gt', 0]
    red, blue = (0.8, 0.3, 0.2, 1.0), (0.2, 0.4, 0.9, 1.0)
    ma = _master('pa', red)

    def mixed(node, *extra):
        return _tree(_mix(ma, node), ma, node, *extra)

    # ---- what can vary is listed by its SOURCE: two sockets fed by one
    # output hold one value, and a blend is counted for what it weighs by
    both = _link(_master('pb', blue), Specular_Level=['tex', 1],
                 Glossiness=['tex', 1], Diffuse_Color=['tex', 0])
    feeds, blends = GM.varying_feeds(
        mixed(both, _IMAGE), _cache(mixed(both, _IMAGE)))
    check('varying_feeds: three sockets, two sources, one blend',
          blends == 1 and [(key, sk['name']) for key, _n, sk in feeds] == [
              (('tex', 0), 'Diffuse Color'), (('tex', 1), 'Specular Level'),
              (('tex', 1), 'Glossiness')],
          f'{blends}: {[(k, sk["name"]) for k, _n, sk in feeds]}')
    lone = _tree(_link(_master('pb'), Specular_Level=['val', 0],
                       Ambient=['rr', 0]), _VALUE,
                 {'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {},
                  'inputs': [_sk('Input', 'VALUE', 0.0, ['tex', 1])],
                  'outputs': [{'name': 'Output', 'type': 'VALUE'}]}, _IMAGE)
    feeds, blends = GM.varying_feeds(lone, _cache(lone))
    check('... a Value node is no feed, a Reroute is seen through to what '
          'feeds it, and one node is no blend',
          blends == 0 and [(key, sk['name']) for key, _n, sk in feeds] == [
              (('tex', 1), 'Ambient')],
          f'{blends}: {[(k, sk["name"]) for k, _n, sk in feeds]}')
    wired = _out({'tex': _IMAGE}, ['tex', 0])
    feeds, _b = GM.varying_feeds(wired, {})
    check('... a colour wired straight into the Surface is a feed of the '
          'Material Output (the implicit Emission: the chain)',
          [(key, node['bl_idname']) for key, node, _sk_ in feeds] == [
              (('tex', 0), 'ShaderNodeOutputMaterial')]
          and _reads(wired, 'emission') is None, str(feeds)[:120])
    # ---- the surface that hides nothing is the same one every time,
    # and a second reading shares no value with the first
    a, b = GS._stand_in('x', 'VALUE'), GS._stand_in('x', 'VALUE')
    c4 = GS._stand_in('x', 'RGBA')
    check('a stand-in is the same values in every call, and another '
          'thing\'s are in another order',
          np.array_equal(a, b) and a.shape == (GS.UNHIDDEN_POINTS,)
          and c4.shape == (GS.UNHIDDEN_POINTS, 4)
          and GS._stand_in('x', 'VECTOR').shape == (GS.UNHIDDEN_POINTS, 3)
          and not np.array_equal(a, GS._stand_in('y', 'VALUE'))
          and not np.array_equal(c4[:, 0], c4[:, 1])
          and set(np.unique(a)) == set(np.float32(GS.UNHIDDEN_VALUES)))
    again = np.float32(GS.UNHIDDEN_VALUES) * np.float32(0.5) \
        + np.float32(0.015625)
    check('the second reading\'s values are none of the first\'s',
          not set(again.tolist()) & set(
              np.float32(GS.UNHIDDEN_VALUES).tolist()))
    check('ONE value is taken against the size of the number (245 to '
          'float32\'s last bits is 245; 0.5 and 0.5001 are two values)',
          GS._one_value(np.float32([245.0, 245.0001, 245.0]))
          and not GS._one_value(np.float32([0.5, 0.5001]))
          and not GS._one_value(np.float32([0.5, np.nan]))
          and GS._one_value(np.zeros((0, 3), np.float32)))
    names = GS._baked_names({'specular_level', 'emission'}, 'specular')
    check('what the pass bakes: its lists, less the granted fields and '
          'the routed chain, and the colour under a routed chain',
          'specular_level' not in names and 'emission' not in names
          and 'specular' not in names and 'diffuse' in names
          and {'glossiness', 'rim', 'ambient', 'cel_dir'} <= set(names)
          and 'diffuse' not in GS._baked_names(set(), None)
          and 'specular' in GS._baked_names(set(), None))
    # ---- the LAST lobe of its kind names what closure_to_surface never
    # blends, whatever it weighs: at Fac 0 the Glossy the Mix keeps is
    # shaded with the dropped one's anisotropy (material.UNBLENDED_PLAIN)
    g1 = _with(_glossy('pa'), Roughness=0.6)
    g2 = _link(_with(_glossy('pb', (0.2, 0.9, 0.3, 1.0)), Roughness=0.6),
               Anisotropy=m)
    got = _reads(_tree(_mix(g1, g2, 0.0), g1, g2, *_mask()), 'specular')
    check('Mix at Fac 0 (Glossy, Glossy whose Anisotropy is the mask): '
          'the dropped side still names the anisotropy, refused',
          _named(got) == ('a Glossy BSDF', 'Anisotropy', 'anisotropy'),
          str(got)[:160])
    got = _reads(_tree(_mix(g2, g1, 1.0), g1, g2, *_mask()), 'specular')
    check('Mix at Fac 1 (Glossy whose Anisotropy is the mask, Glossy): '
          'the kept side is the last, carried', got is None, str(got)[:160])
    _refuses('Mix at Fac 0 (Glossy, Glossy whose Anisotropy is a mask on '
             '11 pixels)', _tree(_mix(g1, g2, 0.0), g1, g2, *_mask()),
             "a Glossy BSDF's Anisotropy is linked to")
    # ---- both sides of a blend that weighs by the surface itself are
    # read: the Back of a Max Double Sided and the Bottom of a Max
    # Top/Bottom carry no weight wherever a sample faces the other way.
    # (Here the second side's Specular Level is 0.5 by arithmetic over
    # the mask: equal to the first side's wherever it is sampled, so the
    # weight rule has nothing to say)
    same = _math('same', 'MULTIPLY_ADD', m, 0.0, 0.5)
    mb = _link(_master('pb', blue), Specular_Level=['same', 0])
    for label, graph in (
            ('Max Double Sided (Halcyon, Halcyon whose Specular Level is '
             'arithmetic over the mask)',
             _tree(_doublesided(ma, mb), ma, mb, same, *_mask())),
            ('Max Top/Bottom of the same two',
             _tree(_topbottom(ma, mb), ma, mb, same, *_mask())),
            ('... the other way up',
             _tree(_topbottom(mb, ma), ma, mb, same, *_mask()))):
        got = _reads(graph)
        check(f'{label}: the weight rule passes it, the socket rule names '
              'the socket',
              _weighs(graph) is None and _named(got) == (
                  'a Halcyon Shader', 'Specular Level', 'specular_level'),
              f'{_weighs(graph)} / {str(got)[:120]}')
    # ---- the mesh's colour layer is something that can vary too: a BI
    # Material's Vertex Color Light is granted per pixel to the node
    # alone, and baked inside a blend
    bi = _real('HALCYON_BIMaterialNode', 'pb', {'vcol_light': True})
    vao = _real('HALCYON_AnimeShaderNode', 'pb', {'use_vertex_ao': True})
    layer = 'the mesh\'s colour layer, which a shader node of this ' \
            'material reads, can vary across the surface'
    for label, graph, paint, want in (
            ('a BI Material with Vertex Color Light in a Mix, on a mesh '
             'with a colour layer', mixed(bi), True, 'emission'),
            ('... on a mesh without one', mixed(bi), False, None),
            ('... alone (the node\'s own per-pixel emission)',
             _tree(bi), True, None),
            ('an Anime Shader with Vertex Occlusion in a Mix, on a mesh '
             'with a colour layer', mixed(vao), True, 'anime_bias'),
            ('... alone', _tree(vao), True, None)):
        got = _reads(graph, paint=paint)
        check(f'{label}: {"refused, for the layer" if want else "carried"}',
              (got is None) if want is None else (
                  got is not None and got.startswith(layer)
                  and f'bakes {want} as one value' in got), str(got)[:160])
    # ---- one number for the whole BATCH: a cel key under Shading Light
    # Camera or World takes its Light Azimuth from the first fragment of
    # each batch. One value at every point of any sample, and another in
    # the next batch: the second reading is what sees it
    for label, props, link, want in (
            ('an Anime Shader, Shading Light Camera, the mask on its Light '
             'Azimuth', {'light_source': 'CAMERA'}, m, True),
            ('... under Shading Light Scene, which reads no azimuth', {}, m,
             False),
            ('... the azimuth from a Value node',
             {'light_source': 'CAMERA'}, ['val', 0], False)):
        node = _real('HALCYON_AnimeShaderNode', 'pb', props,
                     {'Light Azimuth': link})
        got = _reads(_tree(node, _VALUE, *_mask()))
        check(f'{label}: {"refused, for the key" if want else "carried"}',
              (_named(got) == ('an Anime Shader', 'Light Azimuth',
                               'cel_dir')) if want else got is None,
              str(got)[:160])
    # ---- a clock is read at the frame's own time: an Anime Shader in a
    # Mix with an image on its Self-Illumination glows by Emission
    # Strength, here a saw from 0 -- nothing at the frame it starts on,
    # the image's own glow a second later
    glow = _real('HALCYON_AnimeShaderNode', 'pb', links={
        'Self-Illumination': ['tex', 0], 'Emission Strength': ['osc', 0]})
    graph = mixed(glow, _IMAGE, _CLOCK)
    check('a glow whose strength is a clock at 0: nothing to bake wrong, '
          'carried', _reads(graph, clock=(0.0, 1)) is None,
          str(_reads(graph, clock=(0.0, 1)))[:160])
    got = _reads(graph, clock=(2.0, 49))
    check('... two seconds on: refused, for the image',
          _named(got) == ('an Anime Shader', 'Self-Illumination',
                          'emission'), str(got)[:160])
    rig = _ball_job(transparency='NONE')
    flat = dict(_IMAGE, id='tex', props=dict(_IMAGE['props'], image='flat'))
    rig[1].textures['flat'] = rig[1].textures['checker'].__class__(
        np.full((4, 4, 4), 0.5, np.float32)) \
        if not isinstance(rig[1].textures.get('checker'), np.ndarray) \
        else np.full((4, 4, 4), 0.5, np.float32)
    graph = mixed(_real('HALCYON_AnimeShaderNode', 'pb', links={
        'Self-Illumination': ['tex', 0], 'Emission Strength': ['osc', 0]}),
        flat, _CLOCK)
    rig[0].time, rig[0].frame = 0.0, 1
    _bake, at_start = _probed(rig, graph)
    rig[0].time, rig[0].frame = 2.0, 49
    _bake, later = _probed(rig, graph)
    rig[0].time, rig[0].frame = 0.0, 1
    check('the probe hands the rule the scene\'s own clock (an image of '
          'one colour, so the sample has nothing to say)',
          at_start is None and 'Self-Illumination is linked to' in str(later),
          f'{at_start} / {str(later)[:120]}')
    # ... and the mesh's own colour layer (painted ONE colour here, so
    # the sample has nothing to say; without a layer BI strips the mode)
    mesh = rig[0].mesh
    keep = mesh.colors
    try:
        mesh.colors = np.ones_like(keep)
        _bake, painted = _probed(rig, mixed(bi))
        mesh.colors = None
        _bake, bare = _probed(rig, mixed(bi))
    finally:
        mesh.colors = keep
    check('the probe hands the rule the mesh\'s own colour layer',
          'the mesh\'s colour layer' in str(painted) and bare is None,
          f'{str(painted)[:100]} / {bare}')
    # ---- the rule is asked ONCE per material for as long as nothing it
    # reads has changed (shade._socket_verdict): a scene with one
    # animated material plans again at every frame, and the materials
    # that read no clock are the same answer in each
    asked = []
    real_block = GS._socket_block

    def counted(*a, **k):
        asked.append(k.get('clock'))
        return real_block(*a, **k)

    still = mixed(_link(_master('pb', blue), Specular_Level=['val', 0],
                        Diffuse_Color=['tex', 0]), _VALUE, _IMAGE)
    timed = mixed(_link(_master('pb', blue), Specular_Level=['osc', 0],
                        Diffuse_Color=['tex', 0]), _CLOCK, _IMAGE)
    GS._SOCKET_VERDICTS.clear()
    GS._socket_block = counted
    try:
        for graph in (still, timed):
            for clock in ((0.0, 1), (0.0, 1), (2.0, 49)):
                rig[0].time, rig[0].frame = clock
                _probed(rig, graph)
        n_before = len(asked)
        # (the same tree with another number in its Value node)
        edited = mixed(_link(_master('pb', blue), Specular_Level=['val', 0],
                             Diffuse_Color=['tex', 0]),
                       dict(_VALUE, props={'value': 0.9}), _IMAGE)
        _probed(rig, edited)
        _probed(rig, edited)
    finally:
        GS._socket_block = real_block
        rig[0].time, rig[0].frame = 0.0, 1
        GS._SOCKET_VERDICTS.clear()
    check('a material is asked once while nothing the rule reads changes; '
          'one that holds a clock, once per frame; an edited one, once '
          'more',
          asked[:n_before] == [(0.0, 1), (0.0, 1), (2.0, 49)]
          and len(asked) == n_before + 1, str(asked))
    # ---- the flat base colour the refraction blend is handed is the
    # sample's word too: sixteen fragments that agree on a colour do not
    # make a linked colour flat
    never = _tree(_link(_master('pb'), Diffuse_Color=m), *_mask(50.0))
    bake, why = _probed(rig, never)
    was, _w = _probed(rig, never, rule=False)
    check('a colour the tree says can vary is not flat because the sample '
          'agreed on it (a mask no pixel of the Ball is in)',
          why is None and 'diffuse_flat' not in bake
          and 'diffuse_flat' in was, f'{why}: {sorted(k for k in bake if "diffuse" in k)}')
    for label, graph in (
            ('a colour nothing is linked to', _lone(_master('pb'))),
            ('a colour from an RGB node',
             _tree(_link(_master('pb'), Diffuse_Color=['rgb', 0]), _RGB))):
        bake, why = _probed(rig, graph)
        check(f'{label} is flat by the tree, and remembered',
              why is None and 'diffuse_flat' in bake, str(why))
    # ---- an evaluator that cannot take the stand-ins is no answer, and
    # no answer is not a yes
    graph = mixed(_link(_master('pb', blue), Specular_Level=['val', 0]),
                  _VALUE, _IMAGE)
    graph['nodes']['pb'] = _link(graph['nodes']['pb'], Glossiness=['tex', 1])
    real = GS._unhidden_surface
    try:
        GS._unhidden_surface = lambda *a, **k: (None, 'SomeNode: it said no')
        said_no = _reads(graph)

        def boom(*a, **k):
            raise RuntimeError('boom')
        GS._unhidden_surface = boom
        raised = _reads(graph)
    finally:
        GS._unhidden_surface = real
    check('a tree that cannot be read is refused by name, with what the '
          'evaluator said',
          'could not be read from the node tree (SomeNode: it said no)'
          in str(said_no) and 'could not be read from the node tree '
          '(RuntimeError: boom)' in str(raised)
          and str(raised).endswith('this material shades on the CPU exactly'),
          f'{str(said_no)[:90]} / {str(raised)[:90]}')
    # ---- the Principled BSDF is read like any other node; its emitter's
    # own fences (test_p2, test_p3) still speak for a link that is one
    # value -- a Value node on Roughness is no feed
    got = _reads(_lone(_principled(Roughness=['tex', 1]), _IMAGE))
    check('a Principled BSDF whose Roughness is an image\'s alpha: refused '
          'for the socket',
          _named(got) == ('a Principled BSDF', 'Roughness', 'glossiness'),
          str(got)[:160])
    check('... fed by a Value node the rule has nothing to say (the '
          'emitter refuses the link from the socket)',
          _reads(_lone(_principled(Roughness=['val', 0]), _VALUE)) is None)


def test_q16_a_corner_rate_pass_is_handed_its_alpha_and_no_more():
    """At the Vertex and the Face rate (the rates themselves, Override
    Gouraud, every console combine) the pass lights nothing: the CPU
    lights the corners of each triangle with the surface it evaluates
    THERE, every socket at the corner's own value, and the pass
    interpolates that light over the colour chain. Of all the probe
    bakes, such a pass is handed the Opacity its alpha is made of
    (gpu/shade._corner_reads) and nothing else, so a linked socket that
    lands anywhere else was right from every view and stays on the
    driver -- and one that lands in the Opacity was the sample's to say.
    On the tree test_q12 was written against, Mix Shader at 0.5 of two
    Halcyon Shaders with the mask on one's Opacity, at the Vertex rate:
    under Screen Door 1.000 from the CPU device's frame on 4 pixels from
    the one view and on 88 from a second view on the first one's plan;
    under Sorted, where the sample read an Opacity of one, 0.500 on 11
    and on 176."""
    red, blue = (0.8, 0.3, 0.2, 1.0), (0.2, 0.4, 0.9, 1.0)
    m = ['gt', 0]
    ma = _master('pa', red)
    inv = _math('inv', 'SUBTRACT', 1.0, m)

    def mixed(sock, src=m, thr=-0.5, *extra):
        b = _real('HALCYON_ShaderNode', 'pb', {'model': 'PHONG'},
                  {sock: src}, Diffuse_Color=blue)
        return _tree(_mix(ma, b), ma, b, inv, *_mask(thr), *extra)

    token = ("a Halcyon Shader's Opacity is linked to ShaderNodeMath, which "
             'can vary across the surface, and the frame pass bakes opacity')
    # ---- one view, the mask on 11 pixels the sample does not draw
    for label, kw in (('the Vertex rate', {'shading_rate': 'VERTEX'}),
                      ('the Face rate', {'shading_rate': 'FACE'}),
                      ('Override Gouraud', {'force_model': 'GOURAUD'}),
                      ('the PlayStation combine',
                       {'force_model': 'PS1_MODULATE'})):
        _refuses(f'a mask on a mixed Halcyon Shader\'s Opacity under Screen '
                 f'Door, {label}', mixed('Opacity'), token,
                 transparency='STIPPLE', **kw)
        _agrees(f'... on its Specular Level, {label}',
                mixed('Specular Level'), **kw)
    for mode in ('SORTED', 'ABUFFER'):
        _refuses(f'an Opacity of one wherever the sample looks, the Vertex '
                 f'rate under {mode}', mixed('Opacity', ['inv', 0]), token,
                 transparency=mode, shading_rate='VERTEX')
    _agrees('the same Opacity under Transparency None, the Vertex rate '
            '(alpha is one on both devices)',
            mixed('Opacity', ['inv', 0]), transparency='NONE',
            shading_rate='VERTEX')
    _agrees('a mask on its Edge Opacity under Screen Door, the Vertex rate '
            '(no corner-rate picture holds it)',
            mixed('Edge Opacity', ['inv', 0]), transparency='STIPPLE',
            shading_rate='VERTEX')
    _agrees('... under Sorted', mixed('Edge Opacity', ['inv', 0]),
            transparency='SORTED', shading_rate='VERTEX')
    _agrees('a mask on its Self-Illumination, the Face rate',
            mixed('Self-Illumination'), shading_rate='FACE')
    _agrees('a Specular BSDF whose Specular colour is the mask, the Vertex '
            'rate',
            _tree(_link(_with(_specular('pb'), Roughness=1.0), Specular=m),
                  *_mask()), shading_rate='VERTEX')
    # ---- two views, the second on the first one's plan (test_q4's)
    size = (96, 72)

    def two_views(graph, **kw):
        cpu, _v = _render({1: graph}, 'CPU', size=size, **kw)
        GS._PLAN_CACHE.clear()
        with fakedevice.installed():
            _one, v1 = _render({1: graph}, 'GPU', size=size,
                               prep=_from((-9.0, 0.2, 2.0)), **kw)
            h0 = GS.PLAN_STATS['hit']
            two, v2 = _render({1: graph}, 'GPU', size=size, **kw)
            hits = GS.PLAN_STATS['hit'] - h0
        d = np.abs(two - cpu).max(axis=2)
        return (v1, v2, hits, float(d.max()), int((d > TOL).sum()),
                np.array_equal(two, cpu))

    for label, graph, kw in (
            ('the mask on a mixed Halcyon Shader\'s Opacity under Screen '
             'Door, the Vertex rate', mixed('Opacity', thr=-0.9),
             {'transparency': 'STIPPLE', 'shading_rate': 'VERTEX'}),
            ('... the Face rate', mixed('Opacity', thr=-0.9),
             {'transparency': 'STIPPLE', 'shading_rate': 'FACE'}),
            ('an Opacity of one on the side the plan is made from, the '
             'Vertex rate under Sorted',
             mixed('Opacity', ['inv', 0], thr=-0.9),
             {'transparency': 'SORTED', 'shading_rate': 'VERTEX'})):
        v1, v2, _hits, far, px, same = two_views(graph, **kw)
        check(f'{label}, from the side the mask does not show: refused '
              'there, from the tree',
              v1.get('engaged') is False and token in str(v1.get('why')),
              str(v1.get('why'))[:150])
        check('... and the view that shows it is the CPU\'s frame',
              v2.get('engaged') is False and same,
              f'engaged {v2.get("engaged")}, {far:.3f} apart on {px} pixels')
    for label, graph, kw in (
            ('the mask on its Specular Level, the Vertex rate',
             mixed('Specular Level', thr=-0.9), {'shading_rate': 'VERTEX'}),
            ('... the Face rate', mixed('Specular Level', thr=-0.9),
             {'shading_rate': 'FACE'}),
            ('... Override Gouraud', mixed('Specular Level', thr=-0.9),
             {'force_model': 'GOURAUD'}),
            ('... the PlayStation combine under Screen Door',
             mixed('Specular Level', thr=-0.9),
             {'force_model': 'PS1_MODULATE', 'transparency': 'STIPPLE'}),
            ('the mask on its Self-Illumination, the Vertex rate',
             mixed('Self-Illumination', thr=-0.9),
             {'shading_rate': 'VERTEX'}),
            ('the mask on its Edge Opacity, the Vertex rate under Sorted',
             mixed('Edge Opacity', ['inv', 0], thr=-0.9),
             {'transparency': 'SORTED', 'shading_rate': 'VERTEX'}),
            ('a Specular BSDF whose Specular colour is the mask, the '
             'Vertex rate',
             _tree(_link(_with(_specular('pb'), Roughness=1.0), Specular=m),
                   *_mask(-0.9)), {'shading_rate': 'VERTEX'})):
        v1, v2, hits, far, px, _same = two_views(graph, **kw)
        check(f'{label}: engages from both views, the second on the first '
              'one\'s plan, the CPU\'s frame',
              v1.get('engaged') is True and v2.get('engaged') is True
              and hits == 1 and far <= TOL,
              f'{v1.get("engaged")} / {v2.get("engaged")}, hits {hits}, '
              f'{far:.3f} apart on {px} pixels '
              f'({str(v2.get("why") or v1.get("why") or "")[:90]})')
    # ---- the rule itself: what a corner-rate pass is handed
    st = RenderSettings()
    plain_mat = Material(name='P', index=0, graph=mixed('Opacity'))
    got = {}
    for mode in ('NONE', 'STIPPLE', 'SORTED', 'ABUFFER'):
        st.transparency = mode
        got[mode] = GS._corner_reads(st, plain_mat)
    check('a corner-rate pass is handed the Opacity under Screen Door, '
          'Sorted and A-Buffer, and nothing under Transparency None',
          got == {'NONE': (), 'STIPPLE': ('opacity',),
                  'SORTED': ('opacity',), 'ABUFFER': ('opacity',)}, str(got))
    # (a cut-out the z-pass resolves: one Halcyon Shader, Alpha Mode Clip)
    cut = Material(name='P', index=0, graph=_tree(
        _link(_master('pb'), Opacity=['tex', 1]), _IMAGE))
    cut.alpha_mode = 'CLIP'
    on_road = clip_road(cut)[0] is not None
    for mode in ('STIPPLE', 'SORTED', 'ABUFFER'):
        st.transparency = mode
        got[mode] = GS._corner_reads(st, cut)
    check('... and none where the punch-through z-pass resolves the alpha '
          'before shading -- but under Screen Door, whose keep or drop the '
          'pass emits from the bake',
          on_road and got['SORTED'] == () and got['ABUFFER'] == ()
          and got['STIPPLE'] == ('opacity',), f'{on_road}: {got}')
    check('the fields a corner-rate pass holds as one value: what it is '
          'handed, less what it computes per pixel, and the routed '
          'chain\'s constant colour',
          GS._baked_names(set(), None, ()) == []
          and GS._baked_names(set(), None, ('opacity',)) == ['opacity']
          and GS._baked_names({'opacity'}, None, ('opacity',)) == []
          and GS._baked_names(set(), 'specular', ()) == ['diffuse']
          and GS._baked_names(set(), 'emission', ('opacity',))
          == ['opacity', 'diffuse']
          and 'specular_level' in GS._baked_names(set(), None, None))
    spec = mixed('Specular Level')
    check('the rule, asked for a corner-rate pass: a mask on a mixed '
          'Halcyon Shader\'s Specular Level is nothing it holds',
          _named(_reads(spec)) == ('a Halcyon Shader', 'Specular Level',
                                   'specular_level')
          and _reads(spec, corner=('opacity',)) is None
          and _reads(spec, corner=()) is None, str(_reads(spec))[:120])
    check('... a mask on its Opacity is, where the pass is handed the '
          'Opacity',
          _named(_reads(mixed('Opacity'), corner=('opacity',)))
          == ('a Halcyon Shader', 'Opacity', 'opacity')
          and _reads(mixed('Opacity'), corner=()) is None,
          str(_reads(mixed('Opacity'), corner=('opacity',)))[:120])
    own = _tree(_link(_master('pb'), Opacity=m), *_mask())
    check('... and one Halcyon Shader\'s own Opacity is a chain per pixel, '
          'at either rate',
          _reads(own, corner=('opacity',)) is None and _reads(own) is None)
    # (a Glossy BSDF alone: the chain is the specular colour, and the
    # diffuse colour the pass multiplies the corner light by is a constant)
    gloss = _tree(_link(_glossy('pb'), Roughness=m), *_mask())
    check('a corner-rate pass holds nothing of a Glossy BSDF whose '
          'Roughness is the mask',
          _named(_reads(gloss, 'specular'))[:2]
          == ('a Glossy BSDF', 'Roughness')
          and _reads(gloss, 'specular', corner=()) is None,
          str(_reads(gloss, 'specular'))[:120])
    # ---- one material, two rates: two answers, each kept under its own
    rig = _ball_job()
    asked = []
    real_block = GS._socket_block

    def counted(*a, **k):
        asked.append(k.get('corner'))
        return real_block(*a, **k)

    GS._SOCKET_VERDICTS.clear()
    GS._socket_block = counted
    try:
        mat = Material(name='P1', index=1, graph=spec)
        said = [GS._socket_verdict(spec, _cache(spec), mat, rig[1].settings,
                                   {}, False, set(), None, (0.0, 1),
                                   corner=c)[0]
                for c in (None, ('opacity',), None, ('opacity',), ())]
    finally:
        GS._socket_block = real_block
        GS._SOCKET_VERDICTS.clear()
    check('the answer for a pixel-rate pass is not served to a corner-rate '
          'one, nor the other way: one asking each',
          asked == [None, ('opacity',), ()]
          and [w is None for w in said] == [False, True, False, True, True],
          f'{asked}: {[str(w)[:40] for w in said]}')
    # ---- a tree that cannot be read is no answer where there was a
    # question; a pass that is handed nothing asked none
    real = GS._unhidden_surface
    try:
        GS._unhidden_surface = lambda *a, **k: (None, 'SomeNode: it said no')
        asked_one = _reads(spec, corner=('opacity',))
        asked_none = GS._socket_block(
            spec, _cache(spec), Material(name='P', index=0, graph=spec),
            RenderSettings(), {}, False, set(), None, corner=())
    finally:
        GS._unhidden_surface = real
    check('a tree that cannot be read refuses a corner-rate pass that is '
          'handed the Opacity, by name; one that is handed nothing is not '
          'refused, and its colour is not called flat',
          'could not be read from the node tree (SomeNode: it said no)'
          in str(asked_one) and asked_none == (None, False),
          f'{str(asked_one)[:80]} / {asked_none}')
    # ---- what moves a field with nothing linked and no blend is the
    # node's own reading of the frame, and is called that
    import types

    def turning(*a, **k):
        n = GS.UNHIDDEN_POINTS
        return types.SimpleNamespace(
            n=n, diffuse=np.ones((n, 3), np.float32),
            opacity=np.linspace(0.0, 1.0, n, dtype=np.float32)), None

    real = GS._unhidden_surface
    try:
        GS._unhidden_surface = turning
        alone = _reads(_lone(_master('pb')), paint=True,
                       corner=('opacity',))
        blended = _reads(_tree(_mix(ma, _master('pb', blue)), ma,
                               _master('pb', blue)), corner=('opacity',))
    finally:
        GS._unhidden_surface = real
    check('one node that moves the Opacity by itself is not called a '
          'blend; a blend whose weights do is',
          str(alone).startswith('a shader node of this material moves '
                                'opacity across the surface with the '
                                'normal or the side it is seen from, and '
                                'the frame pass bakes opacity')
          and str(blended).startswith('the weights of its blend move '
                                      'opacity across the surface'),
          f'{str(alone)[:70]} / {str(blended)[:70]}')
    # ---- the probe itself, shown every pixel of the Ball at the Vertex
    # rate under Screen Door
    rig = _ball_job(shading_rate='VERTEX', transparency='STIPPLE')
    bake, why = _probed(rig, mixed('Specular Level', ['val', 0], -0.5,
                                   _VALUE))
    check('the probe at the Vertex rate bakes a mixed Halcyon Shader as '
          'before', why is None and bake.get('__rate') == 'VERTEX', str(why))
    bake, why = _probed(rig, mixed('Opacity', thr=50.0))
    was, was_why = _probed(rig, mixed('Opacity', thr=50.0), rule=False)
    check('... and refuses a mask on its Opacity that no pixel of the Ball '
          'is in (the sample\'s answer alone: a bake)',
          bake is None and token in str(why) and was is not None
          and was_why is None, f'{str(why)[:100]} / {was_why}')
    bake, why = _probed(rig, mixed('Specular Level', thr=50.0))
    check('... but not one on its Specular Level',
          why is None and bake is not None, str(why))


# ------------------------------------------- a master shader at zero weight


#: the generator's second view (fuzz_r255_trees.SIDE_VIEW): the Box's faces
#: are turned away from both lamps there
_SIDE = (-9.0, 0.2, 2.0)
_WARM = (0.8, 0.3, 0.2, 1.0)


def _halcyon(model='PHONG', nid='a', color=(0.1, 0.2, 0.9, 1.0)):
    return _with(_master(nid, color), props={'model': model})


def _is_alone(label, graph, alone, slot=1, **kw):
    """`graph` on Device: CPU is the picture of `alone`, bit for bit."""
    want = _render({slot: alone}, 'CPU', **kw)[0]
    got = _render({slot: graph}, 'CPU', **kw)[0]
    d = np.abs(want - got).max(axis=2)
    return check(label, np.array_equal(want, got),
                 f'{float(d.max()):.3f} apart on {int((d > 1e-4).sum())} '
                 f'pixels')


def test_q17_a_master_shader_a_blend_drops_changes_nothing():
    """Found by fuzz_r255_trees, older than 1.93.0. Mix Shader at Fac 1 of
    (a Halcyon Shader, a Diffuse BSDF) keeps the Diffuse BSDF, and on
    Device: CPU it was not the picture of that Diffuse BSDF alone: 1.674
    apart on 136 of the demo Ball's 152 pixels, 1.180 on 527 of the Box's,
    0.844 on 1,184 of the floor's (64 x 48).

    render.closure_to_surface blends a master shader's fields by its
    share of the master weight, and at a share of nothing every one came
    out 0 whatever its neutral value -- Brilliance among them, whose
    neutral value is 1, so the diffuse term stopped following the lamp.
    And a master lobe at weight zero still named everything that cannot
    blend: its model shaded the Blender BSDF node (a Toon one, bands), its
    Faceted flag and its Normal bent it, and the model picked the
    material's shading rate, wire carve and combine before any closure
    was read (a Gouraud one: 0.537 on 146 pixels with the fields put
    right; a Console Emulation Shader 0.819 on all 152; a BI Material's
    Subsurface Scattering panel 0.447 on 152).

    Both devices drew it, since the frame probe bakes what this function
    hands it -- and where Brilliance 0 met a face turned away from the
    lamps the driver road left the CPU device as well: ten of the twelve
    frames the generator counted as engaged apart (1.928 on 19 pixels of
    the Box).

    An amount the tree holds at an end is no blend (nodeeval.DROPPED):
    the side it keeps is the material."""
    blue = _halcyon()
    nodes = (('a Diffuse BSDF', _plain('ShaderNodeBsdfDiffuse', 'b',
                                       Color=_WARM)),
             ('a Glossy BSDF', _plain('ShaderNodeBsdfGlossy', 'b',
                                      Color=_WARM)),
             ('a Principled BSDF', _principled('b', base=_WARM)))
    for where, slot in (('the Ball', 1), ('the Box', 2), ('the floor', 0)):
        for label, node in nodes:
            _is_alone(f'Mix Shader at Fac 1 of (a Halcyon Shader, {label}) '
                      f'on {where}: {label} alone, bit for bit',
                      _tree(_mix(blue, node, 1.0), blue, node), _tree(node),
                      slot)
    for label, node in (
            ('a Metallic BSDF', _plain('ShaderNodeBsdfMetallic', 'b',
                                       Base_Color=_WARM)),
            ('a Specular BSDF', _plain('ShaderNodeEeveeSpecular', 'b',
                                       Base_Color=_WARM)),
            ('a Principled BSDF at Metallic 0.5',
             _principled('b', base=_WARM, Metallic=0.5)),
            ('a Transparent BSDF', _plain('ShaderNodeBsdfTransparent', 'b')),
            ('an Emission', _plain('ShaderNodeEmission', 'b', Color=_WARM))):
        _is_alone(f'... of (a Halcyon Shader, {label}): {label} alone',
                  _tree(_mix(blue, node, 1.0), blue, node), _tree(node))
    d = _plain('ShaderNodeBsdfDiffuse', 'b', Color=_WARM)
    alone = _tree(d)
    # ---- every master shader, as the Add menu makes it; and the models
    # that name a shading rate, the wire carve or a console's combine
    for idname in _MASTERS:
        m = _real(idname, 'a')
        _is_alone(f'Mix Shader at Fac 1 of ({GM.SHADER_NODE_LABELS[idname]}, '
                  f'a Diffuse BSDF): the Diffuse BSDF alone',
                  _tree(_mix(m, d, 1.0), m, d), alone)
    for model in ('TOON', 'GOURAUD', 'FLAT', 'WIREFRAME', 'CONSTANT'):
        m = _halcyon(model)
        _is_alone(f'... of (a Halcyon Shader set to {model}, a Diffuse '
                  f'BSDF): the Diffuse BSDF alone (not its model, its rate '
                  f'or its wires)', _tree(_mix(m, d, 1.0), m, d), alone)
    for what, props in (('Subsurface Scattering on', {'sss_enable': True}),
                        ('Shadow > Cast off', {'shadow_cast': False}),
                        ('Shadeless', {'shadeless': True})):
        m = _real('HALCYON_BIMaterialNode', 'a', props=props)
        _is_alone(f'... of (a BI Material with {what}, a Diffuse BSDF): the '
                  f'panel is the dropped node\'s, not the material\'s',
                  _tree(_mix(m, d, 1.0), m, d), alone)
    m = _real('HALCYON_MaxStandardNode', 'a', props={'faceted': True})
    _is_alone('... of (a Max Standard material with Faceted, a Diffuse '
              'BSDF): its face normals are not the Diffuse BSDF\'s',
              _tree(_mix(m, d, 1.0), m, d), alone)
    # ---- under the settings that take another road
    toon = _halcyon('TOON')
    for label, kw in (('the Vertex rate', dict(shading_rate='VERTEX')),
                      ('the Face rate', dict(shading_rate='FACE')),
                      ('Override Oren-Nayar', dict(force_model='OREN_NAYAR')),
                      ('Override PS1', dict(force_model='PS1_MODULATE')),
                      ('Screen Door', dict(transparency='STIPPLE')),
                      ('the A-Buffer', dict(transparency='ABUFFER')),
                      ('ray-traced shadows', dict(shadow_default='RAY'))):
        _is_alone(f'Mix Shader at Fac 1 of (a Toon Halcyon Shader, a Diffuse '
                  f'BSDF) under {label}: the Diffuse BSDF alone',
                  _tree(_mix(toon, d, 1.0), toon, d), alone, **kw)
    # ---- every blend that holds an amount at an end, and what holds it
    one = dict(_VALUE, id='v1', props={'value': 1.0})
    zero = dict(_VALUE, id='v0', props={'value': 0.0})
    hop = {'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {},
           'inputs': [_sk('Input', 'VALUE', 0.0, ['v1', 0])],
           'outputs': [{'name': 'Output', 'type': 'VALUE'}]}
    d2 = _plain('ShaderNodeBsdfDiffuse', 'b2', Color=(0.2, 0.7, 0.3, 1.0))
    inner = _mix(toon, d, 1.0, nid='mi')
    for label, graph, kept in (
            ('Mix Shader at Fac 0 of (a Diffuse BSDF, the Toon one)',
             _tree(_mix(d, toon, 0.0), toon, d), alone),
            ('Mix Shader, its Fac a Value node at 1',
             _tree(_mix(toon, d, 0.5, fac_link=['v1', 0]), toon, d, one),
             alone),
            ('... behind a Reroute',
             _tree(_mix(toon, d, 0.5, fac_link=['rr', 0]), toon, d, one, hop),
             alone),
            ('... a Value node at 0, the Toon one second',
             _tree(_mix(d, toon, 0.5, fac_link=['v0', 0]), toon, d, zero),
             alone),
            ('Max Blend at Mix Amount 1', _tree(_blend(toon, d, 1.0), toon, d),
             alone),
            ('Max Blend at Mix Amount 0, the Toon one second',
             _tree(_blend(d, toon, 0.0), toon, d), alone),
            ('Max Blend at Mix Amount 1 through the mixing curve',
             _tree(_blend(toon, d, 1.0, props={'use_curve': True}), toon, d),
             alone),
            ('Max Blend at Mix Amount 0 through the mixing curve',
             _tree(_blend(d, toon, 0.0, props={'use_curve': True}), toon, d),
             alone),
            ('Max Shellac at Color Blend 0, the Toon one its Shellac',
             _tree(_shellac(d, toon, 0.0), toon, d), alone),
            ('Max Composite, a Mix layer at Amount 1 over the Toon one',
             _tree(_composite(toon, d, 'MIX', amount=1.0), toon, d), alone),
            ('Max Composite, the Toon one a Mix layer at Amount 0',
             _tree(_composite(d, toon, 'MIX', amount=0.0), toon, d), alone),
            ('Max Composite, the Toon one an Add layer at Amount 0',
             _tree(_composite(d, toon, 'ADD', amount=0.0), toon, d), alone),
            ('Mix Shader at 0.5 of (Mix Shader at Fac 1 of (the Toon one, a '
             'Diffuse BSDF), another)',
             _tree(_mix(inner, d2, 0.5), inner, toon, d, d2),
             _tree(_mix(d, d2, 0.5), d, d2)),
            ('Mix Shader at Fac 1 of (the Toon one, nothing): what Mix '
             'Shader at Fac 1 of (a Diffuse BSDF, nothing) is, black',
             _tree(_mix(toon, None, 1.0), toon),
             _tree(_mix(d, None, 1.0), d))):
        _is_alone(f'{label}: the side it keeps', graph, kept)
    # ---- between master shaders: the one the blend keeps is the
    # material, whatever the other one names
    red = _halcyon('PHONG', 'k', (0.9, 0.2, 0.1, 1.0))
    bent = _link(_halcyon('TOON'), Normal=['geo', 0])
    for label, m, more in (
            ('a Gouraud Halcyon Shader (the first master of the tree)',
             _halcyon('GOURAUD'), ()),
            ('a Halcyon Shader with a linked Normal', bent, (_GEO,)),
            ('a Max Standard material with Faceted',
             _real('HALCYON_MaxStandardNode', 'a', props={'faceted': True}),
             ()),
            ('a Console Emulation Shader',
             _real('HALCYON_ConsoleShaderNode', 'a'), ())):
        _is_alone(f'Mix Shader at Fac 1 of ({label}, a Phong Halcyon '
                  f'Shader): the Phong one alone',
                  _tree(_mix(m, red, 1.0), m, red, *more), _tree(red))
    # ...and the dials of a material that sit on a master node and are
    # read off the tree: the dropped node's are not the material's
    from . import test_r252_console as C2
    ds = next(n for n in C2.console_graph(
        {'console': 'DS', 'ds_type': 'TOON'},
        [_sk('Diffuse Color', 'RGBA', [0.1, 0.3, 0.9, 1.0]),
         _sk('Opacity', 'VALUE', 1.0),
         _sk('Toon Size', 'VALUE', 0.3)])['nodes'].values()
        if n['bl_idname'] == 'HALCYON_ConsoleShaderNode')
    ds = dict(ds, id='k')
    wide = _with(_halcyon('TOON'), Toon_Size=0.9)
    _is_alone('Mix Shader at Fac 1 of (a Toon Halcyon Shader at Toon Size '
              '0.9, a DS Toon node at 0.3): the DS node alone, its own toon '
              'table', _tree(_mix(wide, ds, 1.0), wide, ds), _tree(ds))
    near = _real('HALCYON_AnimeShaderNode', 'a', Screen_Shadow=1.0,
                 Screen_Shadow_Length=4.0)
    far = _real('HALCYON_AnimeShaderNode', 'k', Screen_Shadow=1.0)
    _is_alone('Mix Shader at Fac 1 of (an Anime Shader whose Screen Shadow '
              'reaches 4 pixels, one whose reaches 24): the second alone, '
              'its own cel dials', _tree(_mix(near, far, 1.0), near, far),
              _tree(far))
    # ---- the driver road follows: the probe bakes from the same function
    p = _principled('b', base=_WARM)
    rig = _ball_job()
    con = _real('HALCYON_ConsoleShaderNode', 'a')
    for label, graph, kept in (
            ('Mix Shader at Fac 1 of (a Halcyon Shader, a Diffuse BSDF)',
             _tree(_mix(blue, d, 1.0), blue, d), alone),
            ('... of (a Toon Halcyon Shader, a Principled BSDF)',
             _tree(_mix(toon, p, 1.0), toon, p), _tree(p)),
            ('... of (a Gouraud Halcyon Shader, a Diffuse BSDF)',
             _tree(_mix(_halcyon('GOURAUD'), d, 1.0), _halcyon('GOURAUD'),
                   d), alone),
            ('... of (a Console Emulation Shader, a Diffuse BSDF)',
             _tree(_mix(con, d, 1.0), con, d), alone)):
        _agrees(label, graph)
        (bake, why), (want, _w) = _probed(rig, graph), _probed(rig, kept)
        off = sorted(k for k in set(bake or ()) | set(want or ())
                     if (bake or {}).get(k) != (want or {}).get(k))
        check('... and the frame probe bakes for it what it bakes for the '
              'node alone, shown every pixel of the Ball',
              bake is not None and want is not None and not off,
              f'{why} / {", ".join(off[:8])}')
    # the generator's own trees: the Box from the side, where its faces
    # are turned away from both lamps (engaged, 1.928 apart on 19 pixels)
    sp = _plain('ShaderNodeEeveeSpecular', 'b', Base_Color=_WARM)
    lam, bli = _halcyon('LAMBERT'), _halcyon('BLINN')
    for label, graph, kw in (
            ('Mix Shader at Fac 1 of (a Lambert Halcyon Shader, a Principled '
             'BSDF)', _tree(_mix(lam, p, 1.0), lam, p), {}),
            ('Mix Shader at Fac 1 of (a Blinn Halcyon Shader, a Specular '
             'BSDF)', _tree(_mix(bli, sp, 1.0), bli, sp), {}),
            ('Max Blend at Mix Amount 1 through the curve of (a Toon Halcyon '
             'Shader, a Diffuse BSDF)',
             _tree(_blend(toon, d, 1.0, props={'use_curve': True}), toon, d),
             {}),
            ('Mix Shader at Fac 0 of (a Diffuse BSDF, a Lambert Halcyon '
             'Shader) under Screen Door',
             _tree(_mix(d, lam, 0.0), lam, d), dict(transparency='STIPPLE')),
            ('Max Blend at Mix Amount 1 of (a Halcyon Shader, a Specular '
             'BSDF) under Override PS1 and Screen Door',
             _tree(_blend(blue, sp, 1.0), blue, sp),
             dict(force_model='PS1_MODULATE', transparency='STIPPLE')),
            ('Mix Shader at Fac 1 of (a Halcyon Shader, a Diffuse BSDF) at '
             'the Vertex rate', _tree(_mix(blue, d, 1.0), blue, d),
             dict(shading_rate='VERTEX'))):
        GS._PLAN_CACHE.clear()
        cpu, gpu, v = _pair({2: graph}, prep=_from(_SIDE), **kw)
        dd = np.abs(gpu - cpu).max(axis=2)
        check(f'the Box from the side, {label}: the driver road is the CPU '
              f'device\'s frame', v.get('engaged') is True
              and float(dd.max()) <= TOL,
              f'engaged {v.get("engaged")}, {float(dd.max()):.3f} apart on '
              f'{int((dd > TOL).sum())} pixels')


def _lobe_of(node, n, **ctx_kw):
    """The parameters of the ONE lobe a shader node hands on, evaluated
    at `n` points (its own evaluator's, every key it writes)."""
    ctx = ShadeContext(n)
    ctx.settings = RenderSettings()
    ctx.N[:] = (0.0, 0.0, 1.0)
    ctx.Ng[:] = (0.0, 0.0, 1.0)
    ctx.I[:] = (0.0, 0.0, -1.0)
    ev = GraphEvaluator(_lone(node), ctx, {}, None)
    cl, _disp = ev.evaluate_surface()
    return cl.items[0][2]


def _slots(surf, i):
    """Every per-fragment slot of pixel `i` of a Surface, as bytes."""
    from ..core import shading as SH
    out = {}
    for name in SH.Surface.__slots__:
        v = getattr(surf, name, None)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == surf.n:
            out[name] = np.ascontiguousarray(v[i]).tobytes()
    return out


def test_q18_a_pixel_no_master_lobe_reaches_is_its_plain_lobes_surface():
    """The same collapse, per pixel. Under a mask as the Fac of Mix Shader
    (a Halcyon Shader, a Diffuse BSDF), 71 of the Ball's 152 pixels were
    the Halcyon Shader's picture, 16 the Diffuse BSDF's and 65 neither's
    (up to 1.177 from the nearer): the plain side's pixels were derived a
    second way inside the master branch, and every field only a master
    carries read 0 there.

    A pixel no master lobe reaches is the plain branch's own surface now,
    slot for slot, whatever the lobe that is not there holds -- and its
    normal too. What a LIVE master names for the material is still one
    answer: the model, the extras."""
    from ..core import shading as SH
    # ---- frames: whose picture is each pixel of the Ball
    blue = _halcyon()
    marker = _plain('ShaderNodeEmission', 'e', Color=(0.0, 1.0, 1.0, 1.0))
    ball = np.abs(_render({1: _tree(marker)}, 'CPU')[0][..., :3]
                  - np.array([0.0, 1.0, 1.0], np.float32)).max(axis=2) < 1e-5

    def picture(*nodes):
        return _render({1: _tree(*nodes)}, 'CPU')[0]

    def whose(mine, theirs, m, node, thr, *more, bar=0.0):
        """(pixels that are the master's picture `mine`, the node's
        `theirs`, neither's, how far the last are from the nearer) under
        the mask x > thr, which is the node"""
        both = picture(_mix(m, node, fac_link=['gt', 0]), m, node,
                       _GEO, _SEP, _gt(thr), *more)
        dm = np.abs(both - mine).max(axis=2)
        dn = np.abs(both - theirs).max(axis=2)
        is_m = ball & (dm <= bar)
        is_n = ball & (dn <= bar) & ~is_m
        rest = ball & ~is_m & ~is_n
        far = float(np.minimum(dm, dn)[rest].max()) if rest.any() else 0.0
        return int(is_m.sum()), int(is_n.sum()), int(rest.sum()), far

    blue_alone = picture(blue)
    for label, node in (
            ('a Diffuse BSDF', _plain('ShaderNodeBsdfDiffuse', 'b',
                                      Color=_WARM)),
            ('a Principled BSDF', _principled('b', base=_WARM)),
            ('a Glossy BSDF', _plain('ShaderNodeBsdfGlossy', 'b',
                                     Color=_WARM)),
            ('an Emission', _plain('ShaderNodeEmission', 'b', Color=_WARM))):
        node_alone = picture(node)
        for thr, on in ((-0.9, 81), (-0.5, 11)):
            got = whose(blue_alone, node_alone, blue, node, thr)
            check(f'a mask on {on} of the Ball\'s 152 pixels over (a Halcyon '
                  f'Shader, {label}): every pixel is one side\'s picture, '
                  f'bit for bit', got[:3] == (152 - on, on, 0),
                  f'{got[0]} the Halcyon Shader\'s, {got[1]} the node\'s, '
                  f'{got[2]} neither\'s (up to {got[3]:.3f} from the nearer)')
    d = _plain('ShaderNodeBsdfDiffuse', 'b', Color=_WARM)
    d_alone = picture(d)
    bent = _link(_halcyon(), Normal=['geo', 0])
    # (to float32's last bits there: the batch's normal is an array, which
    # the shading normalises, and the Diffuse BSDF alone hands none back)
    got = whose(picture(bent, _GEO), d_alone, bent, d, -0.9, _GEO, bar=1e-5)
    check('... with a Normal linked on the Halcyon Shader: the Diffuse '
          'BSDF\'s 81 pixels are not bent by it', got[:3] == (71, 81, 0),
          f'{got[0]} / {got[1]} / {got[2]} (up to {got[3]:.3f})')
    got = whose(picture(_halcyon('TOON')), d_alone, _halcyon('TOON'), d, -0.9)
    check('... under a Toon Halcyon Shader its own 71 pixels are its '
          'picture, and nothing of the Diffuse BSDF\'s 81 is further from '
          'that node alone than Toon is from Phong on one surface',
          got[0] == 71 and got[1] + got[2] == 81 and got[3] < 0.7,
          f'{got[0]} / {got[1]} / {got[2]} (up to {got[3]:.3f})')
    note(f'the model is the material\'s, one answer by the vote: under a '
         f'Toon master {got[1]} of the Diffuse BSDF\'s 81 pixels are its '
         f'own picture and {got[2]} are its surface lit through Toon, up to '
         f'{got[3]:.3f} away (1.177 before, with every master-only field '
         f'at 0)')

    # ---- the collapse itself, on closures: every master shader's own
    # lobe (each key its evaluator writes, off its neutral value where a
    # socket sets it) beside every kind of plain lobe
    n = 5
    weight = np.array([0.0, 1.0, 0.0, 0.4, 1e-7], np.float32)
    absent = weight <= 1e-6
    mat = Material(name='m', index=0, diffuse=(0.31, 0.47, 0.11),
                   specular=(0.9, 0.8, 0.7), ambient_level=0.6,
                   roughness=0.45, glossiness=33.0, ior=1.7, metallic=0.2,
                   reflect_level=0.1, emission=(0.2, 0.1, 0.0),
                   emission_level=0.5)
    st = RenderSettings()
    c4 = lambda c: np.tile(np.array([c], np.float32), (n, 1))     # noqa: E731
    full = lambda v: np.full(n, v, np.float32)                    # noqa: E731

    def plain(kind):
        """The plain lobes of one kind of Blender node, at the weight the
        blend leaves them (1 - the master's)."""
        w = (1.0 - weight).astype(np.float32)
        cl = Closure()
        if kind == 'DIFFUSE':
            cl.add('DIFFUSE', w, color=c4((0.9, 0.6, 0.2, 1.0)),
                   roughness=full(0.35), model='LAMBERT')
        elif kind == 'GLOSSY':
            cl.add('GLOSSY', w, color=c4((0.9, 0.6, 0.2, 1.0)),
                   roughness=full(0.35), model='COOK_TORRANCE',
                   metallic=full(1.0), anisotropy=full(0.3),
                   rotation=full(0.25))
        elif kind == 'PRINCIPLED':
            cl.add('DIFFUSE', w * 0.5, color=c4((0.9, 0.6, 0.2, 1.0)),
                   roughness=full(0.5), model='LAMBERT')
            cl.add('GLOSSY', w * 0.5, color=c4((1.0, 1.0, 1.0, 1.0)),
                   roughness=full(0.5), model='COOK_TORRANCE')
            cl.add('TRANSPARENT', w * 0.25, color=c4((1.0, 1.0, 1.0, 1.0)))
        elif kind in ('GLASS', 'REFRACTION'):
            cl.add(kind, w, color=c4((0.7, 0.9, 0.8, 1.0)),
                   roughness=full(0.1), ior=full(1.33))
        elif kind == 'EMISSION':
            cl.add('EMISSION', w, color=c4((0.9, 0.3, 0.1, 1.0)),
                   strength=full(2.0))
        elif kind == 'HOLDOUT':
            cl.add('HOLDOUT', w)
        elif kind is not None:              # TRANSPARENT, TRANSLUCENT
            cl.add(kind, w, color=c4((0.3, 0.8, 0.3, 1.0)))
        else:
            # no plain lobe at all: what a lobe that weighs nothing makes
            cl.add('DIFFUSE', np.zeros(n, np.float32),
                   color=c4((0.5, 0.5, 0.5, 1.0)))
        return cl

    def collapse(cl, sub=None):
        """closure_to_surface on `cl`; on the pixels `sub` alone when one
        is given (every lobe's arrays cut down to them)."""
        k = n
        if sub is not None:
            k = int(np.count_nonzero(sub))
            cut = Closure()
            for kind, w, pr in cl.items:
                cut.items.append((kind, np.asarray(w)[sub], {
                    key: (v[sub] if isinstance(v, np.ndarray)
                          and v.ndim >= 1 and v.shape[0] == n else v)
                    for key, v in pr.items()}))
            cl = cut
        ctx = ShadeContext(k)
        ctx.N[:] = (0.0, 0.0, 1.0)
        ctx.Ng[:] = (0.0, 0.0, 1.0)
        return R.closure_to_surface(cl, ctx, st, mat)

    kinds = (None, 'DIFFUSE', 'GLOSSY', 'PRINCIPLED', 'GLASS', 'REFRACTION',
             'EMISSION', 'TRANSPARENT', 'TRANSLUCENT', 'HOLDOUT')
    hot = dict(Diffuse_Level=1.5, Specular_Level=2.0, Glossiness=77.0,
               Roughness=0.9, Ambient=0.3, Opacity=0.4, IOR=2.4,
               Anisotropy=0.6, Metalness=0.7, Soften=0.5, Reflection=0.8,
               Translucency=0.3, Toon_Size=0.9, Toon_Smooth=0.4,
               Rim_Amount=0.6)
    for idname in _MASTERS:
        who = GM.SHADER_NODE_LABELS[idname]
        node = _real(idname, 'a')
        if idname == 'HALCYON_ShaderNode':
            node = _with(node, **{k: v for k, v in hot.items() if any(
                sk['name'] == k.replace('_', ' ') for sk in node['inputs'])})
        lobe = _lobe_of(node, n)
        off, moved = [], []
        for kind in kinds:
            cl = Closure([('HALCYON', weight.copy(), lobe)])
            alone = plain(kind)
            if kind is not None:
                cl.items += alone.items
            surf, model, nrm = collapse(cl)
            want, _wm, _wn = collapse(alone)
            for i in np.nonzero(absent)[0]:
                a, b = _slots(surf, i), _slots(want, i)
                off += [f'{name}@{kind}' for name in b
                        if a.get(name) != b[name]]
            # a pixel a master does reach is what it is in a batch with
            # no such pixel beside it
            there, _m, _n = collapse(cl, ~absent)
            for j, i in enumerate(np.nonzero(~absent)[0]):
                a, b = _slots(surf, i), _slots(there, j)
                moved += [f'{name}@{kind}' for name in b
                          if a.get(name) != b[name]]
        check(f'{who} beside every kind of plain lobe: where it weighs '
              f'nothing (0, and float noise under 1e-6) every slot is the '
              f'plain lobes\' own, bitwise', not off,
              ', '.join(sorted(set(off))[:8]))
        check('... where it weighs anything, every slot is what it is in a '
              'batch with no such pixel, bitwise', not moved,
              ', '.join(sorted(set(moved))[:8]))
    # the neutral values that read 0: named, on one closure
    lobe = _lobe_of(_real('HALCYON_ShaderNode', 'a'), n)
    cl = Closure([('HALCYON', np.zeros(n, np.float32), lobe)])
    cl.add('DIFFUSE', np.ones(n, np.float32), color=c4((0.9, 0.6, 0.2, 1.0)))
    surf, model, _nrm = collapse(cl)
    check('a LIVE master lobe that weighs nothing in a whole batch (a mask '
          'the batch lies outside of) still names the model, the '
          'material\'s one answer: Toon here, by the batch\'s own vote',
          collapse(Closure([('HALCYON', np.zeros(n, np.float32),
                             dict(lobe, model='TOON'))] + cl.items[1:]))[1]
          == 'TOON' and model == lobe.get('model'), str(model))
    fresh = SH.Surface(n)
    wrong = [name for name in ('brilliance', 'fresnel_power', 'rim_power',
                               'fresnel_color', 'rim_color', 'reflect_color',
                               'sheen_color', 'sheen_roughness', 'refraction',
                               'toon_size', 'toon_smooth', 'toon_steps',
                               'specular2', 'glossiness2')
             if not np.array_equal(getattr(surf, name), getattr(fresh, name))]
    check('a Halcyon Shader at weight 0 beside a Diffuse BSDF: Brilliance, '
          'the Fresnel and Rim powers and colours, the reflection and sheen '
          'colours and the toon dials are their neutral values (each read '
          '0)', not wrong, ', '.join(wrong))
    check('... and the IOR, the roughness and the specular colour are the '
          'material\'s own, as for the Diffuse BSDF alone (1, 0 and black)',
          bool(np.all(surf.ior == np.float32(1.7)))
          and bool(np.all(surf.ray_ior == np.float32(1.7)))
          and bool(np.all(surf.roughness == np.float32(0.45)))
          and bool(np.all(surf.specular == np.array((0.9, 0.8, 0.7),
                                                   np.float32))),
          f'{surf.ior[0]} {surf.ray_ior[0]} {surf.roughness[0]} '
          f'{surf.specular[0]}')
    # ...and a plain lobe's own picks, which the master branch overwrote
    cl = Closure([('HALCYON', np.zeros(n, np.float32), lobe)])
    cl.items += plain('GLOSSY').items
    cl.items[1] = ('GLOSSY', np.ones(n, np.float32), cl.items[1][2])
    surf = collapse(cl)[0]
    check('a Halcyon Shader at weight 0 beside a Metallic BSDF: metallic, '
          'anisotropy and rotation are the glossy lobe\'s (each read the '
          'master\'s 0)', bool(np.all(surf.metallic == 1.0))
          and bool(np.all(surf.anisotropy == np.float32(0.3)))
          and bool(np.all(surf.aniso_rot == np.float32(0.25))),
          f'{surf.metallic[0]} {surf.anisotropy[0]} {surf.aniso_rot[0]}')
    # three plain lobes at once: the ambient level the mix reached
    # another way (it read 1 - what is neither transparent nor diffuse)
    cl = Closure([('HALCYON', np.zeros(n, np.float32), lobe)])
    three = Closure()
    three.add('DIFFUSE', full(0.4), color=c4((0.9, 0.6, 0.2, 1.0)))
    three.add('GLOSSY', full(0.3), color=c4((1.0, 1.0, 1.0, 1.0)),
              roughness=full(0.3), model='COOK_TORRANCE')
    three.add('TRANSPARENT', full(0.3), color=c4((1.0, 1.0, 1.0, 1.0)))
    cl.items += three.items
    got, want = collapse(cl)[0].ambient, collapse(three)[0].ambient
    check('... beside a Diffuse, a Glossy and a Transparent lobe at 0.4 / '
          '0.3 / 0.3: the ambient level is the diffuse share of what is '
          'covered, 0.6 x 4/7 (it read 0.7)',
          bool(np.array_equal(got, want))
          and abs(float(got[0]) - 0.6 * 0.4 / 0.7) < 1e-6,
          f'{got[0]} against {want[0]}')
    # ---- the normal: no master's Normal bends a pixel it does not reach
    up = c4((0.0, 0.0, 1.0))
    tilt = c4((1.0, 0.0, 0.0))
    side = c4((0.0, 1.0, 0.0))
    cl = Closure([('HALCYON', weight.copy(), dict(lobe, normal=tilt))])
    cl.add('DIFFUSE', (1.0 - weight).astype(np.float32),
           color=c4((0.9, 0.6, 0.2, 1.0)))
    nrm = np.asarray(collapse(cl)[2])
    check('the normal of a pixel no master reaches is the surface\'s own; '
          'of the others, the master\'s',
          nrm.shape == (n, 3) and bool(np.array_equal(nrm[absent], up[absent]))
          and bool(np.array_equal(nrm[~absent], tilt[~absent])), str(nrm))
    cl.items[1] = ('DIFFUSE', cl.items[1][1], dict(cl.items[1][2],
                                                   normal=side))
    nrm = np.asarray(collapse(cl)[2])
    check('... or the plain lobe\'s, where that has one',
          bool(np.array_equal(nrm[absent], side[absent]))
          and bool(np.array_equal(nrm[~absent], tilt[~absent])), str(nrm))
    faceted = Closure([('HALCYON', weight.copy(),
                        dict(lobe, faceted=True))])
    faceted.add('DIFFUSE', (1.0 - weight).astype(np.float32),
                color=c4((0.9, 0.6, 0.2, 1.0)))
    ctx = ShadeContext(n)
    ctx.N[:] = (0.0, 0.0, 1.0)
    ctx.Ng[:] = (0.6, 0.0, 0.8)
    nrm = np.asarray(R.closure_to_surface(faceted, ctx, st, mat)[2])
    check('... and a master\'s Faceted flag is its own pixels\' too',
          bool(np.array_equal(nrm[absent], ctx.N[absent]))
          and bool(np.array_equal(nrm[~absent], ctx.Ng[~absent])), str(nrm))
    nrm_all = np.asarray(collapse(cl, absent)[2])
    check('a batch no master reaches at all hands back an array as well '
          '(no pixel\'s normal hangs on its batch)',
          nrm_all.shape == (int(absent.sum()), 3)
          and bool(np.array_equal(nrm_all, side[absent])), str(nrm_all))
    no_bend = Closure([('HALCYON', weight.copy(), lobe)])
    no_bend.add('DIFFUSE', (1.0 - weight).astype(np.float32),
                color=c4((0.9, 0.6, 0.2, 1.0)))
    check('a master that bends nothing leaves the normal as it was: none',
          collapse(no_bend)[2] is None)

    # ---- a master lobe its blend has DROPPED is no lobe of the material
    tooned = dict(lobe, model='TOON', normal=tilt, faceted=True,
                  bi_extras={'who': 'bi'}, anime_extras={'who': 'anime'})
    for kind in kinds[1:]:
        alone = plain(kind)
        cl = Closure([(NE.DROPPED, np.zeros(n, np.float32), tooned)]
                     + alone.items)
        surf, model, nrm = collapse(cl)
        want, wmodel, wnrm = collapse(alone)
        same = all(_slots(surf, i) == _slots(want, i) for i in range(n))
        check(f'a dropped master lobe beside {kind.lower()} lobes: the '
              f'surface, the model, the normal and the extras of those '
              f'lobes alone', same and model == wmodel and nrm is wnrm
              and surf.bi is None and surf.anime_ramp is None,
              f'slots {same}, {model} / {wmodel}, normal {nrm is wnrm}, '
              f'{surf.bi} {surf.anime_ramp}')
    surf, model, nrm = collapse(Closure([(NE.DROPPED, np.zeros(n, np.float32),
                                          tooned)]))
    check('a dropped master lobe ALONE is a closure whose lobes weigh '
          'nothing -- no diffuse, no ambient, opaque, the material\'s model '
          '-- and not the empty closure, the material\'s fallback surface',
          bool(np.all(surf.diffuse_level == 0.0))
          and bool(np.all(surf.ambient == 0.0))
          and bool(np.all(surf.opacity == 1.0))
          and bool(np.all(surf.specular_level == 0.0))
          and bool(np.all(surf.emission == 0.0)) and model == 'PHONG'
          and nrm is None,
          f'{surf.diffuse_level[0]} {surf.ambient[0]} {surf.opacity[0]} '
          f'{model}')
    live = dict(lobe, model='BLINN')
    two = Closure([(NE.DROPPED, np.zeros(n, np.float32), tooned),
                   ('HALCYON', np.ones(n, np.float32), live)])
    surf, model, nrm = collapse(two)
    want, wmodel, wnrm = collapse(Closure([('HALCYON', np.ones(n, np.float32),
                                            live)]))
    check('... and beside a live master lobe: that master alone (the '
          'dropped one\'s Normal carried the bend while it was a lobe)',
          all(_slots(surf, i) == _slots(want, i) for i in range(n))
          and model == wmodel == 'BLINN' and nrm is None and wnrm is None
          and surf.bi is None and surf.anime_ramp is None,
          f'{model} / {wmodel}, normal {nrm is None}')
    rank = R.closure_rank(two, n)
    check('closure_rank: a dropped lobe has no vote',
          rank['masters'] == (1.0,) and rank['hw'] == 1.0, str(rank))
    was = Closure([('HALCYON', np.zeros(n, np.float32), tooned),
                   ('HALCYON', np.ones(n, np.float32), live)])
    check('(the same two as LIVE lobes, the first at weight 0 by a factor '
          'that varies: its Normal still carries -- the vote\'s, as before)',
          np.asarray(collapse(was)[2]).shape == (n, 3)
          and collapse(was)[1] == 'BLINN')


def test_q19_the_side_a_blend_drops_is_read_from_the_tree():
    """nodeeval.dropped_inputs: which side a blend drops, read from the
    tree without evaluating anything -- the rule its evaluators shade by
    (a dropped side's master lobes go on as DROPPED) and the rule the
    questions asked of a tree before any closure exists are answered by
    (first_in_trees: the model, and with it the shading rate, the wire
    carve and a console's combine; render.bi_node_props: a BI Material's
    panels). One reading, so the closure and the dispatch cannot name two
    different master shaders for one material."""
    from ..core import console as CON
    d = _plain('ShaderNodeBsdfDiffuse', 'b', Color=_WARM)
    d2 = _plain('ShaderNodeBsdfDiffuse', 'b2', Color=(0.2, 0.7, 0.3, 1.0))
    toon = _halcyon('TOON')
    val = lambda v, nid='v': dict(_VALUE, id=nid, props={'value': v})  # noqa

    def drops(node, *others):
        nodes = {x['id']: x for x in (node, toon, d, d2) + others}
        return sorted(NE.dropped_inputs(nodes, node))

    # ---- the Mix Shader
    for label, fac, link, others, want in (
            ('at Fac 1', 1.0, None, (), [1]),
            ('at Fac 0', 0.0, None, (), [2]),
            ('at Fac 0.5', 0.5, None, (), []),
            ('at Fac 0.999999', 0.999999, None, (), []),
            ('at Fac 0.99999999, which is 1 in the float32 the node '
             'computes with', 0.99999999, None, (), [1]),
            ('at a Fac past 1 (the node clamps it)', 1.5, None, (), [1]),
            ('at a Fac under 0', -0.25, None, (), [2]),
            ('its Fac a Value node at 1', 0.5, ['v', 0], (val(1.0),), [1]),
            ('its Fac a Value node at 0', 1.0, ['v', 0], (val(0.0),), [2]),
            ('its Fac a Value node at 0.3', 1.0, ['v', 0], (val(0.3),), []),
            ('its Fac an image (which reads 1 wherever it may)', 1.0,
             ['tex', 1], (_IMAGE,), []),
            ('its Fac arithmetic over a Value node (1 in fact)', 1.0,
             ['mth', 0], (val(1.0), _math('mth', 'MULTIPLY', ['v', 0], 1.0)),
             []),
            ('its Fac a clock', 1.0, ['osc', 0], (_CLOCK,), []),
            ('its Fac a number that is none', float('nan'), None, (), []),
            ('its Fac a socket with nothing to read', None, None, (), [])):
        got = drops(_mix(toon, d, fac, fac_link=link), *others)
        check(f'a Mix Shader {label}: drops {want or "nothing"}', got == want,
              str(got))
    hop = {'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {},
           'inputs': [_sk('Input', 'VALUE', 0.0, ['v', 0])],
           'outputs': [{'name': 'Output', 'type': 'VALUE'}]}
    check('... a Value node at 1 behind a Reroute: the first',
          drops(_mix(toon, d, 0.5, fac_link=['rr', 0]), val(1.0), hop) == [1])
    check('... a Reroute fed by nothing: nothing',
          drops(_mix(toon, d, 1.0, fac_link=['rr', 0]),
                dict(hop, inputs=[_sk('Input', 'VALUE', 1.0)])) == [])
    table = {'v': val(1.0), 'rr': hop, 'tex': _IMAGE}
    socks = (_sk('Fac', 'VALUE', 0.25), _sk('Fac', 'VALUE', 0.25, ['v', 0]),
             _sk('Fac', 'VALUE', 0.25, ['rr', 0]),
             _sk('Fac', 'VALUE', 0.25, ['tex', 1]), _sk('Fac', 'VALUE', None))
    check('"held at an end" is ONE reading of the tree on both devices: '
          'gpu/material._held_constant is nodeeval.held_amount',
          [GM._held_constant(table, sk) for sk in socks]
          == [NE.held_amount(table, sk) for sk in socks]
          == [(True, 0.25), (True, 1.0), (True, 1.0), (False, None),
              (True, None)],
          str([GM._held_constant(table, sk) for sk in socks]))
    # ---- the Max Blend, with and without its curve
    for label, amount, props, links, others, want in (
            ('at Mix Amount 1', 1.0, {}, None, (), [0]),
            ('at Mix Amount 0', 0.0, {}, None, (), [1]),
            ('at Mix Amount 0.75', 0.75, {}, None, (), []),
            ('at Mix Amount 1 through the curve', 1.0, {'use_curve': True},
             None, (), [0]),
            ('at Mix Amount 0.75 through the curve, its Upper (a factor of '
             '1)', 0.75, {'use_curve': True}, None, (), [0]),
            ('at Mix Amount 0.25 through the curve, its Lower (a factor of '
             '0)', 0.25, {'use_curve': True}, None, (), [1]),
            ('at Mix Amount 0.5 through the curve', 0.5, {'use_curve': True},
             None, (), []),
            ('at Mix Amount 1 through a curve whose Upper is an image', 1.0,
             {'use_curve': True}, {'Upper': ['tex', 1]}, (_IMAGE,), []),
            ('its Mix Amount a Value node at 1', 0.5, {},
             {'Mix Amount': ['v', 0]}, (val(1.0),), [0])):
        got = drops(_blend(toon, d, amount, props=props, links=links),
                    *others)
        check(f'a Max Blend {label}: drops {want or "nothing"}',
              got == want, str(got))
    # ---- the Max Shellac and the Max Composite
    check('a Max Shellac at Color Blend 0 drops its Shellac; above 0 '
          'nothing; never its Base',
          drops(_shellac(d, toon, 0.0)) == [1]
          and drops(_shellac(d, toon, 0.5)) == []
          and drops(_shellac(d, toon, 1.5)) == [])
    check('a Max Composite drops a layer at Amount 0, in either mode',
          drops(_composite(d, toon, 'MIX', amount=0.0)) == [1]
          and drops(_composite(d, toon, 'ADD', amount=0.0)) == [1])
    check('... and what is under a Mix layer at Amount 1; under an Add '
          'layer nothing', drops(_composite(toon, d, 'MIX', amount=1.0)) == [0]
          and drops(_composite(toon, d, 'ADD', amount=1.0)) == []
          and drops(_composite(toon, d, 'MIX', amount=0.5)) == [])
    three = _composite(toon, d, 'MIX', second=d2, amount=1.0, Amount_2=1.0)
    check('... a second Mix layer at Amount 1 drops the Base and the first',
          drops(three) == [0, 1], str(drops(three)))
    inner = _mix(d, d2, 0.5, nid='mi')
    over = _composite(toon, inner, 'MIX', amount=1.0)
    check('... but for a layer that is not one shader node, the tree cannot '
          'say it covers (an empty one covers nothing): nothing is named',
          drops(over, inner) == [], str(drops(over, inner)))
    cl = GraphEvaluator(_tree(over, inner, toon, d, d2), ShadeContext(3),
                        {}, None).evaluate_surface()[0]
    check('... and the evaluator, which has the layer in hand, drops the '
          'Base all the same (more than the tree names, never less)',
          [k for k, _w, _p in cl.items] == [NE.DROPPED, 'DIFFUSE', 'DIFFUSE'],
          str([k for k, _w, _p in cl.items]))
    check('a Max Top/Bottom, a Max Double Sided and an Add Shader hold no '
          'end', drops(_topbottom(toon, d)) == []
          and drops(_doublesided(toon, d)) == []
          and drops(_add(toon, d)) == [] and drops(d) == [])

    # ---- what the evaluators hand on
    def kinds(graph, n=3):
        cl = GraphEvaluator(graph, ShadeContext(n), {}, None) \
            .evaluate_surface()[0]
        return [(k, float(np.asarray(w, np.float32).reshape(-1)[0]))
                for k, w, _p in cl.items]

    check('Mix Shader at Fac 1 of (a master, a Diffuse BSDF): the master '
          'lobe goes on as a dropped one, the Diffuse BSDF at its own '
          'weight', kinds(_tree(_mix(toon, d, 1.0), toon, d))
          == [(NE.DROPPED, 0.0), ('DIFFUSE', 1.0)],
          str(kinds(_tree(_mix(toon, d, 1.0), toon, d))))
    check('... at Fac 0.5 both are lobes',
          kinds(_tree(_mix(toon, d, 0.5), toon, d))
          == [('HALCYON', 0.5), ('DIFFUSE', 0.5)])
    check('... of (a Diffuse BSDF, a Glossy BSDF): a plain lobe is handed '
          'on as it was, at weight zero',
          kinds(_tree(_mix(d, _glossy('g'), 1.0), d, _glossy('g')))
          == [('DIFFUSE', 0.0), ('GLOSSY', 1.0)])
    summed = _add(toon, d, nid='ad')
    check('a dropped side that holds a master AND a plain lobe: the master '
          'lobe alone is renamed',
          kinds(_tree(_mix(summed, _glossy('g'), 1.0), summed, toon, d,
                      _glossy('g')))
          == [(NE.DROPPED, 0.0), ('DIFFUSE', 0.0), ('GLOSSY', 1.0)],
          str(kinds(_tree(_mix(summed, _glossy('g'), 1.0), summed, toon, d,
                          _glossy('g')))))
    check('a Max Composite\'s Add layer at Amount 1 covers nothing: the '
          'master under it is a lobe at its full weight',
          kinds(_tree(_composite(toon, d, 'ADD', amount=1.0), toon, d))
          == [('HALCYON', 1.0), ('DIFFUSE', 1.0)],
          str(kinds(_tree(_composite(toon, d, 'ADD', amount=1.0), toon, d))))
    outer = _mix(_mix(toon, d, 1.0, nid='mi'), d2, 0.5)
    check('a dropped lobe stays dropped through the blends above it',
          kinds(_tree(outer, _mix(toon, d, 1.0, nid='mi'), toon, d, d2))
          == [(NE.DROPPED, 0.0), ('DIFFUSE', 0.5), ('DIFFUSE', 0.5)])
    # (the frame pass's rule for a blend weighed per pixel compares a
    # dropped lobe as the master lobe at weight zero it was)
    lobe = _lobe_of(_halcyon(), 3)
    flat = lambda w: np.full(3, w, np.float32)                    # noqa: E731
    dif = ('DIFFUSE', flat(1.0), {'color': np.ones((3, 4), np.float32)})
    gone_a = Closure([(NE.DROPPED, flat(0.0), dict(lobe, model='TOON',
                                                   bi_extras={'a': 1})), dif])
    gone_b = Closure([(NE.DROPPED, flat(0.0), dict(lobe, model='PHONG',
                                                   bi_extras={'b': 2})), dif])
    live_b = Closure([('HALCYON', flat(0.0), dict(lobe, model='PHONG')), dif])
    check('lobe_route_block\'s comparison of two shader nodes reads a '
          'dropped lobe as the master lobe it was: its model and extras '
          'are free, and it is the same lobes as a master at weight zero',
          GM._lobe_mismatch(gone_a, gone_b, 'diffuse') is None
          and GM._lobe_mismatch(gone_a, live_b, 'diffuse') is None
          and GM._lobe_mismatch(gone_a, Closure([dif]), 'diffuse')
          == 'the lobes they carry',
          f'{GM._lobe_mismatch(gone_a, gone_b, "diffuse")} / '
          f'{GM._lobe_mismatch(gone_a, live_b, "diffuse")}')
    curve = _max('HALCYON_MaxBlendNode',
                 (('Material 1', d), ('Material 2', toon)),
                 props={'use_curve': True}, Mix_Amount=0.3, Lower=0.3,
                 Upper=0.7)
    got = {n: kinds(_tree(curve, toon, d), n)
           for n in (1, 2, 3, 5, 7, 11, 64, 100, 1000, 4099)}
    check('Max Blend at Mix Amount 0.3 through a curve from 0.3 to 0.7: '
          'the side the tree keeps is kept whole and the dropped one '
          'weighs exactly nothing in every batch (the curve reads batch '
          'means of Lower and Upper, a float32 sum from the numbers)',
          all(v == [('DIFFUSE', 1.0), (NE.DROPPED, 0.0)]
              for v in got.values()),
          str({n: v for n, v in got.items()
               if v != [('DIFFUSE', 1.0), (NE.DROPPED, 0.0)]}))

    # ---- the questions asked of the tree before any closure exists
    st = RenderSettings()

    def model_of(graph):
        return R.material_model(Material(name='m', index=0, graph=graph), st)

    gou = _halcyon('GOURAUD')
    check('material_model: a Gouraud Halcyon Shader a blend drops does not '
          'name the model -- the material\'s own, Phong',
          model_of(_tree(_mix(gou, d, 1.0), gou, d)) == 'PHONG',
          str(model_of(_tree(_mix(gou, d, 1.0), gou, d))))
    check('... at Fac 0.5 it does, as it did',
          model_of(_tree(_mix(gou, d, 0.5), gou, d)) == 'GOURAUD')
    check('... and under a factor that is 1 in fact but linked (the tree '
          'does not hold it)',
          model_of(_tree(_mix(gou, d, 1.0, fac_link=['tex', 1]), gou, d,
                         _IMAGE)) == 'GOURAUD')
    loose = _tree(d, gou)
    check('... a master that is not wired at all answers as it always did '
          '(the old question)', model_of(loose) == 'GOURAUD')
    check('... beside a blend that holds an end as well: it is not wired '
          'to the side that blend drops, or to any',
          model_of(_tree(_mix(d2, d, 1.0), d, d2, gou)) == 'GOURAUD')
    red = _halcyon('PHONG', 'k', (0.9, 0.2, 0.1, 1.0))
    check('... between two masters the one the blend keeps names it, '
          'whichever comes first in the tree',
          model_of(_tree(_mix(gou, red, 1.0), gou, red)) == 'PHONG'
          and model_of(_tree(_mix(red, gou, 0.0), gou, red)) == 'PHONG'
          and model_of(_tree(_mix(red, gou, 1.0), red, gou)) == 'GOURAUD')
    both = _tree(_mix(gou, gou, 1.0), gou)
    check('... one master on BOTH sides is kept by the side that keeps it',
          model_of(both) == 'GOURAUD')
    con = _real('HALCYON_ConsoleShaderNode', 'a')
    check('console_node: a Console Emulation Shader a blend drops is not '
          'the material\'s (no combine, no rate of its own)',
          CON.console_node(_tree(_mix(con, d, 1.0), con, d)) is None
          and CON.console_node(_tree(_mix(con, d, 0.5), con, d)) is not None)
    wire = _with(_halcyon('WIREFRAME'), props={'wire_size': 3.0})
    mat = Material(name='m', index=0, graph=_tree(_mix(wire, d, 1.0), wire, d))
    check('material_wire_size: nor is its wire width',
          R.material_wire_size(mat) == 1.0
          and R.material_wire_size(Material(
              name='m', index=0, graph=_tree(_mix(wire, d, 0.5), wire, d)))
          == 3.0, str(R.material_wire_size(mat)))
    bi = _real('HALCYON_BIMaterialNode', 'a', props={'sss_enable': True})
    check('bi_node_props: a BI Material a blend drops has no panel '
          '(Subsurface Scattering, Shadow, the light group)',
          R.bi_node_props(Material(name='m', index=0, graph=_tree(
              _mix(bi, d, 1.0), bi, d))) is None
          and R.bi_sss_params(Material(name='m', index=0, graph=_tree(
              _mix(bi, d, 0.5), bi, d))) is not None
          and R.bi_sss_params(Material(name='m', index=0,
                                       graph=_tree(d, bi))) is not None
          and R.bi_sss_params(Material(name='m', index=0, graph=_tree(
              _mix(d2, d, 1.0), d, d2, bi))) is not None)
    # a node group on a dropped side goes with it; one on the kept side
    # is asked
    grouped = {'id': 'grp', 'bl_idname': 'ShaderNodeGroup', 'props': {},
               'inputs': [], 'outputs': [{'name': 'Shader', 'type': 'SHADER'}],
               'group': {'nodes': {
                   'a': gou,
                   'gout': {'id': 'gout', 'bl_idname': 'NodeGroupOutput',
                            'props': {}, 'outputs': [], 'inputs': [
                                _sk('Shader', 'SHADER', None, ['a', 0])]}},
                   'group_output': 'gout'}}
    check('a master inside a node group: named while the group\'s side is '
          'kept, not when the blend drops it',
          model_of(_tree(_mix(grouped, d, 0.5), grouped, d)) == 'GOURAUD'
          and model_of(_tree(_mix(grouped, d, 0.0), grouped, d)) == 'GOURAUD'
          and model_of(_tree(_mix(grouped, d, 1.0), grouped, d)) == 'PHONG')
    held_in = dict(grouped, group={'nodes': {
        'a': gou, 'b': d,
        'm': _mix(gou, d, 1.0),
        'gout': {'id': 'gout', 'bl_idname': 'NodeGroupOutput', 'props': {},
                 'outputs': [], 'inputs': [
                     _sk('Shader', 'SHADER', None, ['m', 0])]}},
        'group_output': 'gout'})
    check('... and a blend INSIDE a group drops its own side',
          model_of(_tree(held_in)) == 'PHONG')
    # ...but the tree of the material does not see into a group's wiring
    # from outside: where the sides of that blend come IN through the
    # group's own sockets, the evaluator, which has the closures in hand,
    # still drops the master, and the node wired to the socket answers
    # for the model as it always did
    through = dict(grouped, inputs=[
        _sk('A', 'SHADER', None, ['a', 0]),
        _sk('B', 'SHADER', None, ['b', 0])],
        group={'nodes': {
            'gin': {'id': 'gin', 'bl_idname': 'NodeGroupInput', 'props': {},
                    'inputs': [], 'outputs': [
                        {'name': 'A', 'type': 'SHADER'},
                        {'name': 'B', 'type': 'SHADER'}]},
            'm': dict(_mix(None, None, 1.0), inputs=[
                _sk('Fac', 'VALUE', 1.0),
                _sk('Shader', 'SHADER', None, ['gin', 0]),
                _sk('Shader', 'SHADER', None, ['gin', 1])]),
            'gout': {'id': 'gout', 'bl_idname': 'NodeGroupOutput',
                     'props': {}, 'outputs': [], 'inputs': [
                         _sk('Shader', 'SHADER', None, ['m', 0])]}},
            'group_output': 'gout'})
    check('a blend inside a group over shaders that come in through the '
          'group\'s sockets: the evaluator drops the master all the same '
          '(more than the tree names, never less)',
          kinds(_tree(through, gou, d))
          == [(NE.DROPPED, 0.0), ('DIFFUSE', 1.0)],
          str(kinds(_tree(through, gou, d))))
    note(f'... there the tree\'s question is still answered by the node '
         f'wired to the socket: {model_of(_tree(through, gou, d))}')

    # ---- the two readings cannot disagree: over random trees, every
    # master node the tree names as dropped hands on no live lobe
    from . import fuzz_r255_trees as F
    rng = np.random.default_rng(255)
    named = unsound = trees = held = 0
    for _i in range(400):
        graph, _words = F.Tree(rng, 0.25).build()
        nodes = graph['nodes']
        gone = NE.dropped_nodes(nodes, graph['output'], 'Surface')
        ev = GraphEvaluator(graph, ShadeContext(4), {}, None)
        cl = ev.evaluate_surface()[0]
        live = {id(p) for k, _w, p in cl.items if k == 'HALCYON'}
        trees += 1
        held += bool(gone)
        for nid in gone:
            own = ev.cache.get((nid, 0))
            if nodes[nid]['bl_idname'] not in GM.MASTER_NODES \
                    or not isinstance(own, Closure):
                continue
            named += 1
            unsound += any(id(p) in live for _k, _w, p in own.items)
    check(f'over {trees} random trees, {held} with a held end: none of the '
          f'{named} master shaders the tree names as dropped hands a live '
          f'lobe to the Surface', named > 20 and unsound == 0,
          f'{unsound} of {named}')


def test_r1_a_principled_scene_navigates_in_real_time():
    from . import test_r255_realtime as T
    from ..gpu import device
    from ..gpu import realtime as RTM
    st = T._settings()
    sc = T._scene(st)
    for mi, base in ((0, (0.6, 0.6, 0.55, 1.0)), (1, (0.8, 0.3, 0.2, 1.0)),
                     (2, (0.2, 0.4, 0.8, 1.0))):
        sc.materials[mi] = Material(name=f'P{mi}',
                                    index=sc.materials[mi].index,
                                    graph=_lone(_principled(base=base)))
    keep = (RTM.SLOW_FRAME_MS, RTM.STEP_BUDGET_MS, RTM.SETTLE_BUDGET_MS)
    # the "hardware" here is NumPy, on whatever share of a core the
    # suite is given: the road's wall-clock limits are out of reach
    RTM.SLOW_FRAME_MS = RTM.STEP_BUDGET_MS = RTM.SETTLE_BUDGET_MS = 1e12
    try:
        with fakedevice.installed():
            kit, why, out, ref_a = T._armed(sc, st)
            check('the refine shaded on the driver',
                  R.LAST_GPU_VERDICT.get('engaged') is True,
                  str(R.LAST_GPU_VERDICT.get('why'))[:120])
            if not check('a refine of Principled materials arms the '
                         'real-time road', kit is not None, str(why)):
                return
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            ref_b, _r, _f = T._frame(sc, st, T.CAM_B)
            # (review: to the bit, as test_c1 of the real-time module
            # has it -- the driver trial's 2 % allowance passed a replay
            # whose highlights sat where the refine's eye had seen them)
            same = ok and np.array_equal(got[:, :, :3], ref_b[:, :, :3])
            check('its moving frame is the standard road\'s at that camera',
                  same, '' if same else str(info)[:200] if not ok else
                  f'{RTM._differ_share(got, ref_b) * 100.0:.2f}% of pixels '
                  'differ')
            check('... a different picture from the refine',
                  float(np.abs(ref_a[:, :, :3] - ref_b[:, :, :3]).max())
                  > 0.03)
            kit.release()
    finally:
        RTM.SLOW_FRAME_MS, RTM.STEP_BUDGET_MS, RTM.SETTLE_BUDGET_MS = keep


def test_r2_a_move_across_a_flip_of_the_vote_is_handed_back():
    """The real-time road replays the plan its refine recorded, and asks
    the plan cache for it at every moving frame. Where the camera's
    answer to a material's lobe vote changes (test_q8), the plan of that
    view is another one: the frame is handed back by name, the kit is
    kept for the views it was made for, and the refine at rest on the
    other side arms a kit of its own."""
    from . import test_r255_realtime as T
    from ..gpu import device
    from ..gpu import realtime as RTM
    red, blue = (0.9, 0.2, 0.1, 1.0), (0.1, 0.3, 0.9, 1.0)
    phong = _master('pa', red)
    toon = _with(_master('pb', blue), props={'model': 'TOON'})
    st = T._settings()
    sc = T._scene(st)
    sc.materials[0] = Material(name='Floor', index=sc.materials[0].index,
                               graph=_tree(_doublesided(phong, toon),
                                           phong, toon))
    below = (T.CAM_A[0], T.CAM_A[1], -T.CAM_A[2])
    keep = (RTM.SLOW_FRAME_MS, RTM.STEP_BUDGET_MS, RTM.SETTLE_BUDGET_MS)
    RTM.SLOW_FRAME_MS = RTM.STEP_BUDGET_MS = RTM.SETTLE_BUDGET_MS = 1e12
    try:
        with fakedevice.installed():
            GS._PLAN_CACHE.clear()
            kit, why, out, _ref = T._armed(sc, st)
            if not check('a two-sided floor of two shading models arms the '
                         'real-time road', kit is not None, str(why)):
                return
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            ref_b, _r, _f = T._frame(sc, st, T.CAM_B)
            check('a move on the side it was made from is the standard '
                  'road\'s frame', ok and np.array_equal(
                      got[:, :, :3], ref_b[:, :, :3]), str(info)[:160])
            ok, info = kit.draw(T._cam_copy(sc, below), out)
            check('a move to where the other side is the heavier is '
                  'handed back, by name',
                  ok is False and 'the frame plan' in str(info)
                  and kit.declined and kit.dead is None,
                  f'{ok} {str(info)[:120]} declined={kit.declined} '
                  f'dead={kit.dead}')
            ok, _info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            check('... and the kit still draws the views it was made for',
                  ok is True)
            kit.release()
            kit2, why2, out2, ref2 = T._armed(sc, st, below)
            if check('at rest on the other side the refine arms a kit of '
                     'its own', kit2 is not None, str(why2)):
                ok, info = kit2.draw(T._cam_copy(sc, below), out2)
                got = device.read_target(out2) if ok else None
                check('... whose frame there is the refine\'s',
                      ok and RTM._differ_share(got, ref2) <= RTM.TRIAL_SHARE,
                      str(info)[:160])
                kit2.release()
    finally:
        RTM.SLOW_FRAME_MS, RTM.STEP_BUDGET_MS, RTM.SETTLE_BUDGET_MS = keep
        GS._PLAN_CACHE.clear()


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R255: the Principled BSDF on the driver; blends of shader nodes')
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
    print(f'all {len(tests)} R255 Principled tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
