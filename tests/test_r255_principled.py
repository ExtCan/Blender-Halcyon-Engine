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

    python -m halcyon.tests.test_r255_principled
"""
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from .scenebuild import demo_scene
from ..core import render as R
from ..core.nodeeval import Closure
from ..core.scene import Material
from ..core.settings import RenderSettings
from ..gpu import emit as EM
from ..gpu import material as GM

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


def _mix(a, b, fac=0.5, nid='m'):
    """(the Mix Shader node, its two sides): `a` / `b` are nodes, or None
    for an empty socket."""
    return {'id': nid, 'bl_idname': 'ShaderNodeMixShader', 'props': {},
            'inputs': [_sk('Fac', 'VALUE', fac),
                       _sk('Shader', 'SHADER', None, a and [a['id'], 0]),
                       _sk('Shader', 'SHADER', None, b and [b['id'], 0])],
            'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}


def _add(a, b, nid='m'):
    return {'id': nid, 'bl_idname': 'ShaderNodeAddShader', 'props': {},
            'inputs': [_sk('Shader', 'SHADER', None, a and [a['id'], 0]),
                       _sk('Shader', 'SHADER', None, b and [b['id'], 0])],
            'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}


def _max(idname, sides, nid='m', props=None, **values):
    """One of the Max compound materials: `sides` is ((socket, node or
    None), ...), `values` its plain sockets."""
    ins = [_sk(name, 'SHADER', None, n and [n['id'], 0]) for name, n in sides]
    ins += [_sk(k.replace('_', ' '), 'VALUE', v) for k, v in values.items()]
    return {'id': nid, 'bl_idname': idname, 'props': dict(props or {}),
            'inputs': ins, 'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}


def _blend(a, b, **kw):
    return _max('HALCYON_MaxBlendNode', (('Material 1', a), ('Material 2', b)),
                Mix_Amount=0.5, Lower=0.25, Upper=0.75, **kw)


def _shellac(a, b):
    return _max('HALCYON_MaxShellacNode', (('Base', a), ('Shellac', b)),
                Color_Blend=0.5)


def _composite(base, layer, mode='MIX', second=None):
    sides = [('Base', base), ('Material 1', layer)]
    vals = {'Amount_1': 0.5}
    if second is not None:
        sides.append(('Material 2', second))
        vals['Amount_2'] = 0.5
    return _max('HALCYON_MaxCompositeNode', tuple(sides),
                props={'mode1': mode, 'mode2': 'MIX'}, **vals)


def _nodes_of(*maybe):
    return tuple(n for n in maybe if n is not None)


# ------------------------------------------------------------------ frames


def _render(graphs, device_name, **kw):
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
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
    _refuses('a linked Anisotropic',
             _lone(_principled(Anisotropic=['val', 0]), _VALUE),
             'a Principled BSDF with a linked Anisotropic')
    # R256 changed the rest of this list, on purpose. For a Principled
    # BSDF alone on the Surface the frame pass now carries more than the
    # one chain -- the two lobes folded per pixel, the emission, the
    # opacity (material.principled_surface reads which from the node's
    # sockets and links) -- so six of the refusals R255 pinned here are
    # pictures now. The same six graphs, pinned the other way round;
    # test_r256_principled holds the variations:
    _agrees('Emission Strength (refused until R256: the pass adds the '
            'lobe)', _lone(_principled(Emission_Strength=2.0)))
    _agrees('a linked Metallic (refused until R256)',
            _lone(_principled(Metallic=['val', 0]), _VALUE))
    _agrees('a linked Roughness (refused until R256)',
            _lone(_principled(Roughness=['val', 0]), _VALUE))
    _agrees('a linked Specular (refused until R256)',
            _lone(_principled(Specular_IOR_Level=['val', 0]), _VALUE))
    _agrees('a Metallic past 1 (refused until R256: the fold is the '
            'CPU\'s, which clamps nothing)',
            _lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=2.0)))
    _agrees('an image on Base Color under Metallic 0.5 (refused until '
            'R256: the highlight\'s colour follows the texture)',
            _lone(_principled(tex=True, Metallic=0.5), _IMAGE))
    # ...and an Alpha below 1 on a material nothing flags see-through is
    # still refused, but no longer by the probe's sampled "opacity 0.5":
    # the fence is read from the node now and says what the user did. (A
    # material the exporter flags see-through blends as layers or cuts out
    # on the driver: test_r256_principled, section A.)
    _refuses('Alpha below 1', _lone(_principled(Alpha=0.5)),
             'a Principled BSDF with an Alpha the opaque pass would have '
             'to blend')


class _Em:
    """What e_bsdf_principled asks of an Emitter, and nothing else."""

    def input(self, node, name, gtype):
        return f'<{name}>'

    def tmp(self, gtype, expr):
        return expr, gtype


def test_p3_the_emitter_reads_its_fences_from_the_sockets():
    """The frame probe looks at sixteen fragments; a lobe or a second
    per-pixel colour somewhere else on the surface must not get past the
    EMITTER, which reads the node itself.

    R256: every fence below still stands for an Emitter the frame pass
    granted nothing -- a leaf of a blend, a world, a height pass -- which
    is what this bare `_Em` is. (What the pass takes over for the lone
    node, and by which right: test_r256_principled.)"""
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


# ----------------------------------------------------------- (R) real time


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
    keep = RTM.SLOW_FRAME_MS
    RTM.SLOW_FRAME_MS = 1e12          # the "hardware" here is NumPy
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
            share = RTM._differ_share(got, ref_b) if ok else 1.0
            check('its moving frame is the standard road\'s at that camera',
                  ok and share <= RTM.TRIAL_SHARE,
                  f'{share * 100.0:.2f}% of pixels differ'
                  if ok else str(info)[:200])
            check('... a different picture from the refine',
                  float(np.abs(ref_a[:, :, :3] - ref_b[:, :, :3]).max())
                  > 0.03)
            kit.release()
    finally:
        RTM.SLOW_FRAME_MS = keep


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
