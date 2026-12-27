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
from ..core import render as R
from ..core.nodeeval import Closure, GraphEvaluator, ShadeContext
from ..core.scene import Camera, ImageBuffer, Material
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
    # ... and for an Alpha Threshold. The CPU's corner road takes its
    # alpha from the albedo pass, which went from the Opacity to the
    # alpha law with no threshold before it, while the pass applied the
    # cutoff at every rate: a material under the threshold was dropped
    # everywhere by the driver and kept on the stipple's pixels by the
    # CPU (alpha 1.0 apart on 50 pixels, on 1.92 too). The second review
    # closed that from the driver's side (no cutoff in a corner-rate
    # pass) and left the question of the CPU's pictures open; it was
    # answered the other way -- the alpha test is per fragment at every
    # rate, the corner road has the cutoff (ShadeJob._alpha_cutoff) and
    # the pass applies it at every rate again. These rows hold that the
    # two devices agree; test_r255_alpha_threshold holds what they
    # agree on (the Ball is gone from both)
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
