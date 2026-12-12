"""R256: a blend of master shaders with an empty side.

The frame pass carries ONE colour chain per material. For master shaders
the CPU builds that colour from the closure's lobes: each lobe's colour
by its SHARE of the weight total, times the total where it passes one
(render.closure_to_surface, the master branch). The blend emitters wrote
the weighted SUM, which is the same colour as long as every side of
every blend is linked -- and an empty side "dropped out", handing the
other sides on as if it had taken no weight with it. Measured on the
tree before this round, the driver's own pass run by the simulator
against the CPU's frame (the demo scene's Ball, this file's 64 x 48):

    Max Composite, an empty Base, two Mix layers at 0.5     0.36 apart
    ... at 0.25                                             0.70
    ... one Add layer at 0.5                                1.14
    ... at 0.25                                             1.70
    Max Shellac (nothing, master) at Color Blend 1.5        1.14
    Max Blend (Max Blend (master, nothing), master)         0.36
    a blend with nothing linked to it at all                1.92
    Max Blend (master, nothing) by a mask on a twentieth
        of the object                                       1.63
    Max Double Sided (master, nothing), a cap of the
        object's faces stored facing away                   1.63

-- frames that ENGAGED and drew another picture; the Max Composite's are
the ones 1.93.0 found and wrote down (1.92.0 draws them too). Every test
below fails on the tree before this round, but for (B)'s first, which
holds on both:

    (A) the Max Composite    an empty Base weighs its layers as the CPU
                             does, at every Amount, Mix and Add
    (B) what was right       keeps its road, and its GLSL
    (C) the other blends     carry an empty side the same way; a blend
                             no shader node reaches is refused by name
    (D) a weight at zero     a weight total that changes from pixel to
                             pixel and can reach zero is refused by
                             name, from the structure of the tree
    (E) random trees         the CPU's frame, or a refusal by name

    python -m halcyon.tests.test_r256_empty_side
"""
import random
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
from .test_r255_principled import (H, TOL, W, _IMAGE, _add, _diffuse,
                                   _master, _max, _mix, _out, _pair,
                                   _render, _sk, _tree)

FAILS = []
#: the Amounts the Composite is asked at: under one, one, past one
AMOUNTS = (0.25, 0.5, 1.0, 1.5)


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ graphs


def _composite(base, *layers, nid='m'):
    """A Max Composite: `layers` are (node or None, 'MIX' or 'ADD',
    Amount), in the node's own order."""
    sides = [('Base', base)]
    values, props = {}, {}
    for i, (node, mode, amount) in enumerate(layers, 1):
        sides.append((f'Material {i}', node))
        values[f'Amount_{i}'] = amount
        props[f'mode{i}'] = mode
    return _max('HALCYON_MaxCompositeNode', tuple(sides), nid=nid,
                props=props, **values)


def _blend(a, b, amount=0.5, nid='m', curve=False):
    return _max('HALCYON_MaxBlendNode', (('Material 1', a), ('Material 2', b)),
                nid=nid, props={'use_curve': curve}, Mix_Amount=amount,
                Lower=0.25, Upper=0.75)


def _shellac(a, b, k=0.5, nid='m'):
    return _max('HALCYON_MaxShellacNode', (('Base', a), ('Shellac', b)),
                nid=nid, Color_Blend=k)


def _dsided(a, b, t=0.0, nid='m'):
    return _max('HALCYON_MaxDoubleSidedNode', (('Facing', a), ('Back', b)),
                nid=nid, Translucency=t)


def _topbottom(a, b, nid='m'):
    return _max('HALCYON_MaxTopBottomNode', (('Top', a), ('Bottom', b)),
                nid=nid, Blend=0.4, Position=0.5)


def _driven(node, socket, link):
    """`node` with a chain linked to its `socket`."""
    return dict(node, inputs=[dict(s, link=list(link))
                              if s['name'] == socket else s
                              for s in node['inputs']])


def _mask(threshold):
    """Three nodes; the last one ('msk') gives 1.0 where the shading
    normal's z passes `threshold` and 0.0 everywhere else. At 0.9 that is
    a cap on a twentieth of the Ball."""
    return (
        {'id': 'geo', 'bl_idname': 'ShaderNodeNewGeometry', 'props': {},
         'inputs': [], 'outputs': [{'name': 'Position', 'type': 'VECTOR'},
                                   {'name': 'Normal', 'type': 'VECTOR'}]},
        {'id': 'sep', 'bl_idname': 'ShaderNodeSeparateXYZ', 'props': {},
         'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0], ['geo', 1])],
         'outputs': [{'name': n, 'type': 'VALUE'} for n in 'XYZ']},
        {'id': 'msk', 'bl_idname': 'ShaderNodeMath',
         'props': {'operation': 'GREATER_THAN', 'use_clamp': False},
         'inputs': [_sk('Value', 'VALUE', 0.0, ['sep', 2]),
                    _sk('Value', 'VALUE', threshold)],
         'outputs': [{'name': 'Value', 'type': 'VALUE'}]})


def _masters():
    return (_master('ma'), _master('mb', (0.1, 0.1, 1.0, 1.0)),
            _master('mc', (0.1, 0.9, 0.2, 1.0)))


# ------------------------------------------------------------------ frames


def _driver(graph, **kw):
    """(the driver road's frame of `graph` on the Ball, its verdict)."""
    with fakedevice.installed():
        return _render({1: graph}, 'GPU', **kw)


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
          and token in why, why[:170])
    check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))


def _apart(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def _turned_pair(graph, **kw):
    """_pair on a Ball with a cap of its faces STORED facing away: the
    faces a Max Double Sided gives to its Back side. (The frame, the
    driver road's frame, its verdict, how many faces are turned.)"""
    out = []
    for device in ('CPU', 'GPU'):
        st = RenderSettings()
        st.resolution_x, st.resolution_y = W, H
        st.threads = 1
        for k, v in kw.items():
            setattr(st, k, v)
        st.render_device = device
        sc = demo_scene(st, with_texture=True)
        fn = np.array(sc.mesh.face_normals, np.float32)
        cap = (np.asarray(sc.mesh.mat_index) == 1) & (fn[:, 2] > 0.9)
        fn[cap] = -fn[cap]
        sc.mesh.face_normals = fn
        sc.materials[1] = Material(name='P1', index=sc.materials[1].index,
                                   graph=graph)
        R.clear_caches()
        if device == 'CPU':
            out.append(np.asarray(R.render(sc, st), np.float32))
        else:
            with fakedevice.installed():
                out.append(np.asarray(R.render(sc, st), np.float32))
            out.append(dict(R.LAST_GPU_VERDICT))
    return out[0], out[1], out[2], int(cap.sum())


# ------------------------------------------- (A) the Max Composite's Base


def test_a1_an_empty_base_weighs_its_layers_as_the_cpu_does():
    ma, mb, _mc = _masters()
    for amt in AMOUNTS:
        for label, graph in (
                ('two Mix layers',
                 _tree(_composite(None, (ma, 'MIX', amt), (mb, 'MIX', amt)),
                       ma, mb)),
                ('one Add layer',
                 _tree(_composite(None, (ma, 'ADD', amt)), ma)),
                ('two Add layers',
                 _tree(_composite(None, (ma, 'ADD', amt), (mb, 'ADD', amt)),
                       ma, mb)),
                ('an Add layer over a Mix layer',
                 _tree(_composite(None, (ma, 'MIX', amt), (mb, 'ADD', amt)),
                       ma, mb)),
                ('a Mix layer over an Add layer',
                 _tree(_composite(None, (ma, 'ADD', amt), (mb, 'MIX', amt)),
                       ma, mb))):
            _agrees(f'an empty Base, {label} at Amount {amt}', graph)
    _agrees('an empty Base, layers at 0.25, 0.5 and 1.5, Mix, Add, Mix',
            _tree(_composite(None, (ma, 'MIX', 0.25), (mb, 'ADD', 0.5),
                             (_mc, 'MIX', 1.5)), ma, mb, _mc))
    _agrees('an empty Base, the first layer left out, two Mix layers after',
            _tree(_composite(None, (None, 'MIX', 0.5), (ma, 'MIX', 0.5),
                             (mb, 'MIX', 0.5)), ma, mb))


def test_a2_the_drivers_frame_is_the_weights_the_cpu_gives():
    """Driver against driver: the same weights spelled another way, with
    every side linked, are the same picture."""
    ma, mb, _mc = _masters()
    two, v = _driver(_tree(_composite(None, (ma, 'MIX', 0.5),
                                      (mb, 'MIX', 0.5)), ma, mb))
    third, _v = _driver(_tree(_mix(ma, mb, 2.0 / 3.0), ma, mb))
    half, _v = _driver(_tree(_mix(ma, mb, 0.5), ma, mb))
    check('two Mix layers at 0.5 over an empty Base are a third of the '
          'first and two thirds of the second (weights 0.25 and 0.5)',
          v.get('engaged') is True and _apart(two, third) <= TOL,
          f'{_apart(two, third):.2e} from Mix Shader at Fac 2/3')
    check('... and no longer half of each',
          _apart(two, half) > 0.1, f'{_apart(two, half):.2f} from Fac 0.5')
    alone, _v = _driver(_tree(ma))
    low, v = _driver(_tree(_composite(None, (ma, 'ADD', 0.5)), ma))
    check('one Add layer at 0.5 over an empty Base is the layer at full '
          'strength (one lobe is all of the weight there is)',
          v.get('engaged') is True and _apart(low, alone) <= TOL,
          f'{_apart(low, alone):.2e} from the node alone')
    high, v = _driver(_tree(_composite(None, (ma, 'ADD', 1.5)), ma))
    over, _v = _driver(_tree(_shellac(ma, ma, 0.5), ma))
    check('... and at 1.5 one and a half of it (a Shellac of the node '
          'over itself at 0.5)',
          v.get('engaged') is True and _apart(high, over) <= TOL,
          f'{_apart(high, over):.2e} from the Shellac')
    check('... another picture than the layer alone',
          _apart(high, alone) > 0.1, f'{_apart(high, alone):.2f}')
    quarter, _v = _driver(_tree(_composite(None, (ma, 'MIX', 0.25),
                                           (mb, 'MIX', 0.25)), ma, mb))
    check('the Amounts reach the driver\'s picture',
          _apart(quarter, two) > 0.03, f'{_apart(quarter, two):.2f}')


# ------------------------------------------------- (B) what was right


def test_b1_what_shaded_right_keeps_its_road():
    ma, mb, mc = _masters()
    for amt in AMOUNTS:
        _agrees(f'a linked Base under one Mix layer at Amount {amt}',
                _tree(_composite(mc, (ma, 'MIX', amt)), ma, mc))
        _agrees(f'a linked Base under two Mix layers at Amount {amt}',
                _tree(_composite(mc, (ma, 'MIX', amt), (mb, 'MIX', amt)),
                      ma, mb, mc))
        _agrees(f'one node alone under the Composite, a Mix layer at '
                f'Amount {amt}',
                _tree(_composite(None, (ma, 'MIX', amt)), ma))
    _agrees('a linked Base under an Add layer at Amount 0.5',
            _tree(_composite(mc, (ma, 'ADD', 0.5)), ma, mc))
    _agrees('a linked Base with no layer', _tree(_composite(mc), mc))
    _agrees('a linked Base under a Mix layer, lit at the vertices',
            _tree(_composite(mc, (ma, 'MIX', 0.5)), ma, mc),
            shading_rate='VERTEX')


def _emitted(graph, **flags):
    """(the emitters' statements for `graph`'s Surface, the Emitter)."""
    em = EM.Emitter(graph)
    em.frame_mode = True
    em.camera = 'PERSP'
    for k, v in flags.items():
        setattr(em, k, v)
    link = GM.find_surface_link(graph)
    em.output(link[0], link[1])
    return em.body(), em


def _by_share(graph, **flags):
    """Does the Surface's blend take the CPU's arithmetic over its lobes?"""
    em = EM.Emitter(graph)
    for k, v in flags.items():
        setattr(em, k, v)
    return EM._blend_by_share(em, graph['nodes'][
        GM.find_surface_link(graph)[0]])


def test_b2_a_blend_with_every_side_linked_keeps_its_text():
    ma, mb, _mc = _masters()
    d, d2 = _diffuse('a'), _diffuse('b', (0.9, 0.1, 0.1, 1.0))
    inner = _blend(ma, None, nid='m1')
    for label, graph in (
            ('Mix Shader (master, master)', _tree(_mix(ma, mb), ma, mb)),
            ('Add Shader (master, master)', _tree(_add(ma, mb), ma, mb)),
            ('Max Blend (master, master)', _tree(_blend(ma, mb), ma, mb)),
            ('Max Shellac (master, master)', _tree(_shellac(ma, mb), ma, mb)),
            ('Max Double Sided (master, master)',
             _tree(_dsided(ma, mb, 0.3), ma, mb)),
            ('Max Top/Bottom (master, master)',
             _tree(_topbottom(ma, mb), ma, mb)),
            ('Max Composite, a linked Base under a Mix and an Add layer',
             _tree(_composite(ma, (mb, 'MIX', 0.5), (ma, 'ADD', 0.4)),
                   ma, mb)),
            # the trees the R255 route rule reads: Blender's own BSDF
            # nodes among the leaves, empty sides and all
            ('Max Blend (Diffuse, nothing)', _tree(_blend(d, None), d)),
            ('Max Shellac (nothing, Diffuse)', _tree(_shellac(None, d), d)),
            ('Max Composite, a Diffuse layer over an empty Base',
             _tree(_composite(None, (d, 'MIX', 0.5)), d)),
            ('Max Composite, a Diffuse and a master layer over an empty '
             'Base', _tree(_composite(None, (d, 'MIX', 0.5),
                                      (ma, 'MIX', 0.5)), d, ma)),
            ('Mix Shader (Diffuse, Diffuse)', _tree(_mix(d, d2), d, d2))):
        body, _em = _emitted(graph)
        check(f'{label}: the emitter\'s own text, no share arithmetic',
              _by_share(graph) is False and '1.000001' not in body
              and '1e-6' not in body, body[-120:].replace('\n', ' | '))
    body, _em = _emitted(_tree(_composite(ma, (mb, 'MIX', 0.5)), ma, mb))
    check('a linked Base under a Mix layer is still one mix()',
          body.count('mix(') == 1 and ' / ' not in body,
          body.replace('\n', ' | '))
    body, _em = _emitted(_tree(_add(ma, mb), ma, mb))
    check('an Add Shader of two masters is still one sum',
          body.rstrip().splitlines()[-1].strip() == 'vec4 _v3 = _v1 + _v2;',
          body.replace('\n', ' | '))
    for label, graph in (
            ('Max Composite, two Mix layers over an empty Base',
             _tree(_composite(None, (ma, 'MIX', 0.5), (mb, 'MIX', 0.5)),
                   ma, mb)),
            ('Max Composite, an Add layer over an empty Base',
             _tree(_composite(None, (ma, 'ADD', 0.5)), ma)),
            ('Max Blend (master, nothing)', _tree(_blend(ma, None), ma)),
            ('Max Shellac (nothing, master)', _tree(_shellac(None, ma), ma)),
            ('Max Double Sided (master, nothing)',
             _tree(_dsided(ma, None, 0.3), ma)),
            ('Max Top/Bottom (nothing, master)',
             _tree(_topbottom(None, ma), ma)),
            ('Mix Shader (master, nothing)', _tree(_mix(ma, None), ma)),
            ('Add Shader (nothing, master)', _tree(_add(None, ma), ma)),
            ('Mix Shader over a Max Blend with an empty side',
             _tree(_mix(inner, mb), inner, ma, mb)),
            ('Max Composite, a linked Base under a Max Blend with an '
             'empty side', _tree(_composite(mb, (inner, 'MIX', 0.5)),
                                 inner, ma, mb))):
        body, _em = _emitted(graph)
        check(f'{label}: the CPU\'s arithmetic over the lobes',
              _by_share(graph) is True and '1.000001' in body
              and '1e-6' in body and 'mix(' not in body,
              body[-150:].replace('\n', ' | '))
    body, _em = _emitted(_tree(_composite(None, (ma, 'MIX', 0.5),
                                          (mb, 'MIX', 0.5)), ma, mb))
    check('... one share to a lobe, each a statement of its own',
          body.count(' / ') == 2 and body.count('max(') == 3
          and body.count('1.000001') == 1, body.replace('\n', ' | '))
    # the emission slot reads a bare socket as zero and never shares out
    check('under the emission slot routing an empty side stays the '
          'emitter\'s zero',
          _by_share(_tree(_mix(ma, None), ma), bare_shader_zero=True)
          is False)
    check('the master shaders the arithmetic is for are the seven '
          'material.master_node knows, each with an emitter',
          len(EM.MASTER_NODES) == 7 and all(
              name in EM.EMITTERS and GM.master_node(_out(
                  {'x': {'id': 'x', 'bl_idname': name, 'props': {},
                         'inputs': [], 'outputs': []}}, ['x', 0]))
              is not None for name in EM.MASTER_NODES),
          str(sorted(EM.MASTER_NODES)))


# ------------------------------------------------- (C) the other blends


def test_c1_the_other_blends_carry_an_empty_side_too():
    ma, mb, _mc = _masters()
    inner = _blend(ma, None, nid='m1')
    lone = _composite(None, (ma, 'MIX', 0.5), nid='m1')
    one_side = _mix(ma, None, nid='m1')
    reroute = {'id': 'r', 'bl_idname': 'NodeReroute', 'props': {},
               'inputs': [_sk('Input', 'SHADER', None, ['m', 0])],
               'outputs': [{'name': 'Output', 'type': 'SHADER'}]}
    two = _composite(None, (ma, 'MIX', 0.5), (mb, 'MIX', 0.5))
    for label, graph, kw in (
            # the lost weight, one node further down or further up
            ('Max Shellac (nothing, master) at Color Blend 1.5',
             _tree(_shellac(None, ma, 1.5), ma), {}),
            ('Max Blend (Max Blend (master, nothing), master)',
             _tree(_blend(inner, mb), inner, ma, mb), {}),
            ('Mix Shader (Max Blend (master, nothing), master)',
             _tree(_mix(inner, mb), inner, ma, mb), {}),
            ('Add Shader (Max Blend (master, nothing), master)',
             _tree(_add(inner, mb), inner, ma, mb), {}),
            ('Max Shellac (Max Blend (master, nothing), master)',
             _tree(_shellac(inner, mb), inner, ma, mb), {}),
            ('Max Composite, a Max Blend (master, nothing) for its Base',
             _tree(_composite(inner, (mb, 'MIX', 0.5)), inner, ma, mb), {}),
            ('Max Composite, a Max Blend (master, nothing) for a layer',
             _tree(_composite(mb, (inner, 'MIX', 0.5)), inner, ma, mb), {}),
            ('Max Composite, an empty Base, in a Max Composite with one',
             _tree(_composite(None, (lone, 'MIX', 0.5), (mb, 'MIX', 0.5)),
                   lone, ma, mb), {}),
            ('Max Blend (Max Double Sided (master, nothing), master)',
             _tree(_blend(_dsided(ma, None, 0.3, nid='m1'), mb),
                   _dsided(ma, None, 0.3, nid='m1'), ma, mb), {}),
            ('Max Blend (Max Top/Bottom (master, nothing), master)',
             _tree(_blend(_topbottom(ma, None, nid='m1'), mb),
                   _topbottom(ma, None, nid='m1'), ma, mb), {}),
            ('Max Composite, a linked Base under a Max Blend of nothing '
             '(no layer at all)',
             _tree(_composite(ma, (_blend(None, None, nid='m1'), 'MIX',
                                   0.5)), _blend(None, None, nid='m1'), ma),
             {}),
            ('two Mix layers over an empty Base behind a Reroute',
             _tree(reroute, two, ma, mb), {}),
            ('... lit at the vertices', _tree(two, ma, mb),
             {'shading_rate': 'VERTEX'}),
            ('... lit at the faces', _tree(two, ma, mb),
             {'shading_rate': 'FACE'}),
            ('... under Transparency None', _tree(two, ma, mb),
             {'transparency': 'NONE'}),
            # Blender's own two fell over the bare socket: the frame was
            # the CPU's, for a Python error's reason
            ('Mix Shader (master, nothing)', _tree(_mix(ma, None), ma), {}),
            ('Mix Shader (nothing, master) at Fac 0.25',
             _tree(_mix(None, ma, 0.25), ma), {}),
            ('Add Shader (master, nothing)', _tree(_add(ma, None), ma), {}),
            ('Mix Shader (Mix Shader (master, nothing), master)',
             _tree(_mix(one_side, mb, nid='m'), one_side, ma, mb), {}),
            ('Mix Shader pinned at Fac 0 on its linked side',
             _tree(_mix(ma, None, 0.0), ma), {}),
            # ...and onto its empty one, as a layer: a lobe at weight
            # zero that still weighs the Base down (n_mx_composite)
            ('Max Composite, a linked Base under a Mix layer at Amount '
             '0.5 that is a Mix Shader pinned onto its empty side',
             _tree(_composite(mb, (_mix(None, ma, 0.0, nid='m1'), 'MIX',
                                   0.5)), _mix(None, ma, 0.0, nid='m1'),
                   ma, mb), {}),
            ('... at Amount 1, Transparency None (no weight left at all)',
             _tree(_composite(mb, (_mix(None, ma, 0.0, nid='m1'), 'MIX',
                                   1.0)), _mix(None, ma, 0.0, nid='m1'),
                   ma, mb), {'transparency': 'NONE'}),
            # no weight at all, everywhere: the CPU's surface with none
            ('a Mix layer at Amount 0 over an empty Base, Transparency '
             'None', _tree(_composite(None, (ma, 'MIX', 0.0)), ma),
             {'transparency': 'NONE'})):
        _agrees(label, graph, **kw)


def test_c2_a_blend_no_shader_node_reaches_is_refused_by_name():
    ma, _mb, _mc = _masters()
    token = 'with no shader node on a side that carries weight'
    for node, who in (
            (_composite(None), 'a Max Composite material'),
            (_blend(None, None), 'a Max Blend material'),
            (_shellac(None, None), 'a Max Shellac material'),
            (_dsided(None, None), 'a Max Double Sided material'),
            (_topbottom(None, None), 'a Max Top/Bottom material'),
            (_mix(None, None), 'a Mix Shader'),
            (_add(None, None), 'an Add Shader')):
        _refuses(f'{who} with nothing linked to it', _tree(node),
                 f'{who} {token}')
    empty = _blend(None, None, nid='m1')
    _refuses('a Max Composite whose one layer is a Max Blend of nothing',
             _tree(_composite(None, (empty, 'MIX', 0.5)), empty),
             f'a Max Composite material {token}')
    # the CPU shades a master at weight zero there; the frame pass has
    # no chain to write for the side the Fac keeps
    _refuses('a Mix Shader pinned at Fac 0 on its empty side',
             _tree(_mix(None, ma, 0.0), ma), f'a Mix Shader {token}',
             transparency='NONE')


# ------------------------------------------------ (D) a weight at zero


def _wanders():
    """(label, graph, the blend the refusal names, settings): a weight
    total that changes from pixel to pixel and can reach zero."""
    ma, mb, _mc = _masters()
    cap = _mask(0.9)
    # a Mix Shader pinned onto its EMPTY side: the CPU's closure keeps
    # the other side's lobe, at weight zero
    pinned = _mix(None, mb, 0.0, nid='m1')
    return [
        ('Max Blend (master, nothing), its Mix Amount a mask on a '
         'twentieth of the object',
         _tree(_driven(_blend(ma, None), 'Mix Amount', ['msk', 0]),
               ma, *cap), 'a Max Blend material', {}),
        ('... under Transparency None',
         _tree(_driven(_blend(ma, None), 'Mix Amount', ['msk', 0]),
               ma, *cap), 'a Max Blend material', {'transparency': 'NONE'}),
        ('Max Composite, one Mix layer over an empty Base, its Amount '
         'the mask',
         _tree(_driven(_composite(None, (ma, 'MIX', 0.5)), 'Amount 1',
                       ['msk', 0]), ma, *cap),
         'a Max Composite material', {'transparency': 'NONE'}),
        ('... an Add layer',
         _tree(_driven(_composite(None, (ma, 'ADD', 0.5)), 'Amount 1',
                       ['msk', 0]), ma, *cap),
         'a Max Composite material', {}),
        ('Max Shellac (nothing, master), its Color Blend the mask',
         _tree(_driven(_shellac(None, ma), 'Color Blend', ['msk', 0]),
               ma, *cap), 'a Max Shellac material', {}),
        ('Mix Shader (master, nothing), its Fac the mask',
         _tree(_driven(_mix(ma, None), 'Fac', ['msk', 0]), ma, *cap),
         'a Mix Shader', {'transparency': 'NONE'}),
        ('Max Top/Bottom (master, nothing)',
         _tree(_topbottom(ma, None), ma), 'a Max Top/Bottom material', {}),
        ('Max Double Sided (master, nothing) at Translucency 0',
         _tree(_dsided(ma, None, 0.0), ma),
         'a Max Double Sided material', {}),
        # a lobe at weight zero is still a layer to the Max Composite,
        # and its Amount weighs the Base down with nothing to replace it
        ('Max Composite, a linked Base under a Mix layer by the mask, the '
         'layer a Mix Shader pinned onto its empty side',
         _tree(_driven(_composite(ma, (pinned, 'MIX', 1.0)), 'Amount 1',
                       ['msk', 0]), pinned, ma, mb, *cap),
         'a Mix Shader', {'transparency': 'NONE'}),
    ]


def test_d1_a_weight_that_can_reach_zero_is_refused_by_name():
    ma, mb, _mc = _masters()
    for label, graph, who, kw in _wanders():
        _refuses(label, graph, f'{who} with an empty side leaves its '
                 f'shader nodes a weight that changes from pixel to pixel '
                 f'and can reach zero', **kw)
    # what the rule is for, as a frame: the Ball's faces all look at the
    # camera, so the one-sided Max Double Sided above drew the CPU's
    # picture there. Turn a cap of them away -- too few for the sixteen
    # fragments the frame probes to land on -- and the faces the CPU
    # gives no weight took the facing side's level and highlight
    cpu, gpu, v, turned = _turned_pair(_tree(_dsided(ma, None, 0.0), ma))
    why = str(v.get('why') or '')
    check('Max Double Sided (master, nothing), a cap of the faces turned '
          'away: refused by name',
          turned > 0 and v.get('engaged') is False
          and 'a Max Double Sided material with an empty side' in why,
          f'{turned} faces turned; {why[:120]}')
    check('... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu), f'{_apart(cpu, gpu):.2e} apart')
    whole, _g, _v, _n = _turned_pair(_tree(ma))
    check('... a picture the turned faces are in (the CPU shades them '
          'with no weight at all)', _apart(cpu, whole) > 0.1,
          f'{_apart(cpu, whole):.2f} from the node alone')
    cpu, gpu, v, _n = _turned_pair(_tree(_dsided(ma, mb, 0.0), ma, mb))
    check('with both sides linked the same Ball shades on the driver, '
          'the CPU\'s frame',
          v.get('engaged') is True and _apart(cpu, gpu) <= TOL,
          f'engaged {v.get("engaged")}, {_apart(cpu, gpu):.2e} apart')


def _values(graph):
    """The evaluator's output cache as lobe_route_block reads it: a
    closure on every shader node's first output."""
    return {(nid, 0): Closure() for nid, n in graph['nodes'].items()
            if n['bl_idname'] in EM.MASTER_NODES
            or n['bl_idname'] in GM.SHADER_COMPOSITORS
            or n['bl_idname'] in ('NodeReroute', 'ShaderNodeBsdfDiffuse')}


def _block(graph):
    return GM.lobe_route_block(graph, _values(graph), 'diffuse')


def _reach(graph):
    return GM._weight_reach(graph['nodes'], GM.find_surface_link(graph), {})


def test_d2_the_rule_reads_the_structure_of_the_tree():
    ma, mb, _mc = _masters()
    d = _diffuse('a')
    tb = _topbottom(ma, None, nid='m1')
    val = {'id': 'val', 'bl_idname': 'ShaderNodeValue',
           'props': {'value': 0.4}, 'inputs': [],
           'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
    two = _composite(None, (ma, 'MIX', 0.5), (mb, 'MIX', 0.5))
    pinned = _mix(None, ma, 0.0, nid='m1')
    # (least weight total, does it change from pixel to pixel, any lobe)
    for label, graph, want in (
            ('one master', _tree(ma), (1.0, False, True)),
            ('two Mix layers at 0.5 over an empty Base',
             _tree(two, ma, mb), (0.75, False, True)),
            ('an Add layer at 1.5 over an empty Base',
             _tree(_composite(None, (ma, 'ADD', 1.5)), ma),
             (1.5, False, True)),
            ('an Add layer past its range (Amount 3 is 2)',
             _tree(_composite(None, (ma, 'ADD', 3.0)), ma),
             (2.0, False, True)),
            ('a linked Base under a Mix layer by an image',
             _tree(_driven(_composite(mb, (ma, 'MIX', 0.5)), 'Amount 1',
                           ['tex', 0]), ma, mb, _IMAGE),
             (1.0, False, True)),
            ('Max Double Sided (master, nothing) at Translucency 0.3',
             _tree(_dsided(ma, None, 0.3), ma), (0.3, True, True)),
            ('... at 0.5, the same weight on both faces',
             _tree(_dsided(ma, None, 0.5), ma), (0.5, False, True)),
            ('Max Blend (Max Top/Bottom (master, nothing), master)',
             _tree(_blend(tb, mb), tb, ma, mb), (0.5, True, True)),
            ('Max Top/Bottom (master, nothing)',
             _tree(_topbottom(ma, None), ma), (0.0, True, True)),
            ('Max Shellac (master, master), a linked Color Blend',
             _tree(_driven(_shellac(ma, mb), 'Color Blend', ['tex', 0]),
                   ma, mb, _IMAGE), (1.0, True, True)),
            ('Max Blend (master, nothing) through the curve at 0.5',
             _tree(_blend(ma, None, 0.5, curve=True), ma),
             (0.5, False, True)),
            # n_mix_shader keeps both sides in the closure: the one a
            # pinned Fac drops is a lobe at weight zero
            ('Mix Shader pinned at Fac 1 on its empty side (one lobe, at '
             'no weight)', _tree(_mix(ma, None, 1.0), ma),
             (0.0, False, True)),
            ('... as a Mix layer at Amount 1 over a linked Base: the '
             'Base weighed down to nothing',
             _tree(_composite(mb, (pinned, 'MIX', 1.0)), pinned, ma, mb),
             (0.0, False, True)),
            ('... at Amount 0.25',
             _tree(_composite(mb, (pinned, 'MIX', 0.25)), pinned, ma, mb),
             (0.75, False, True)),
            ('a blend with nothing linked to it',
             _tree(_composite(None)), (0.0, False, False))):
        got = _reach(graph)
        check(f'{label}: weighs {want[0]:g}'
              + (', changing' if want[1] else '')
              + ('' if want[2] else ', no lobe'),
              abs(got[0] - want[0]) < 1e-6 and got[1:] == want[1:],
              str(got))
    for label, graph in (
            ('two Mix layers over an empty Base', _tree(two, ma, mb)),
            ('... one Amount driven by an image, the other 0.5',
             _tree(_driven(two, 'Amount 1', ['tex', 0]), ma, mb, _IMAGE)),
            ('... the other one',
             _tree(_driven(two, 'Amount 2', ['tex', 0]), ma, mb, _IMAGE)),
            ('Max Double Sided (master, nothing) at Translucency 0.3',
             _tree(_dsided(ma, None, 0.3), ma)),
            ('Max Blend (Max Top/Bottom (master, nothing), master)',
             _tree(_blend(tb, mb), tb, ma, mb)),
            ('Max Blend (master, master), its Mix Amount an image',
             _tree(_driven(_blend(ma, mb), 'Mix Amount', ['tex', 0]),
                   ma, mb, _IMAGE)),
            ('Max Top/Bottom (master, master)',
             _tree(_topbottom(ma, mb), ma, mb)),
            ('Max Double Sided (master, master) at Translucency 0',
             _tree(_dsided(ma, mb, 0.0), ma, mb)),
            ('a blend with nothing linked to it (the emitter\'s to '
             'refuse)', _tree(_composite(None)))):
        check(f'{label}: the weight total holds, left to the emitters',
              _block(graph) is None, str(_block(graph)))
    for label, graph, who, _kw in _wanders() + [
            ('Max Blend (nothing, master), a linked Mix Amount',
             _tree(_driven(_blend(None, ma), 'Mix Amount', ['tex', 0]),
                   ma, _IMAGE), 'a Max Blend material', {}),
            ('... through the curve',
             _tree(_driven(_blend(ma, None, curve=True), 'Mix Amount',
                           ['tex', 0]), ma, _IMAGE),
             'a Max Blend material', {}),
            ('a Value node on the factor (a link is a link)',
             _tree(_driven(_blend(ma, None), 'Mix Amount', ['val', 0]),
                   ma, val), 'a Max Blend material', {}),
            ('Max Double Sided (nothing, master) at Translucency 1',
             _tree(_dsided(None, ma, 1.0), ma),
             'a Max Double Sided material', {}),
            ('Max Double Sided (master, nothing), a linked Translucency',
             _tree(_driven(_dsided(ma, None, 0.3), 'Translucency',
                           ['tex', 0]), ma, _IMAGE),
             'a Max Double Sided material', {}),
            ('Max Top/Bottom (nothing, master)',
             _tree(_topbottom(None, ma), ma),
             'a Max Top/Bottom material', {}),
            ('an empty Base over a Max Top/Bottom (master, nothing)',
             _tree(_composite(None, (tb, 'MIX', 0.5)), tb, ma),
             'a Max Composite material', {})]:
        got = _block(graph)
        check(f'{label}: refused from the tree alone',
              got is not None and got.startswith(
                  f'{who} with an empty side leaves its shader nodes a '
                  f'weight that changes from pixel to pixel and can reach '
                  f'zero') and got.endswith('(with every side linked it '
                                            'shades on the driver)'),
              str(got))
    # Blender's own BSDF nodes among the leaves stay the R255 rule's
    got = _block(_tree(_composite(None, (d, 'MIX', 0.5), (ma, 'MIX', 0.5)),
                       d, ma))
    check('a Diffuse BSDF among the layers is refused by the R255 rule, '
          'in its words',
          got is not None and got.startswith(
              'a Max Composite material with an empty side over a Blender '
              'BSDF node'), str(got))


def test_d3_a_weight_that_stays_above_zero_shades_on_the_driver():
    ma, mb, _mc = _masters()
    two = _composite(None, (ma, 'MIX', 0.5), (mb, 'MIX', 0.5))
    tb = _topbottom(ma, None, nid='m1')
    for label, graph in (
            ('Max Double Sided (master, nothing) at Translucency 0.3',
             _tree(_dsided(ma, None, 0.3), ma)),
            ('Max Double Sided (nothing, master) at Translucency 0.3',
             _tree(_dsided(None, ma, 0.3), ma)),
            ('two Mix layers over an empty Base, the first Amount driven '
             'by an image',
             _tree(_driven(two, 'Amount 1', ['tex', 0]), ma, mb, _IMAGE)),
            ('... the second',
             _tree(_driven(two, 'Amount 2', ['tex', 0]), ma, mb, _IMAGE)),
            ('Max Blend (Max Top/Bottom (master, nothing), master)',
             _tree(_blend(tb, mb), tb, ma, mb))):
        _agrees(label, graph)


# ------------------------------------------------------ (E) random trees


def _random_tree(seed):
    """(graph, what it is, settings): a blend of Halcyon Shaders drawn
    from `seed` -- every blend node there is, up to three deep, a socket
    left empty about one time in four, a factor driven by an image or by
    a mask one time in five."""
    rng = random.Random(seed)
    nodes = {}
    count = [0]

    def nid(prefix):
        count[0] += 1
        return f'{prefix}{count[0]}'

    def master():
        m = _master(nid('ma'), (round(rng.uniform(0.05, 1.0), 2),
                                round(rng.uniform(0.05, 1.0), 2),
                                round(rng.uniform(0.05, 1.0), 2), 1.0))
        nodes[m['id']] = m
        return m

    def factor(node, socket):
        if rng.random() > 0.2:
            return node
        if rng.random() < 0.5:
            nodes['tex'] = _IMAGE
            return _driven(node, socket, ['tex', rng.choice((0, 1))])
        for m in _mask(rng.choice((-0.5, 0.0, 0.6, 0.9))):
            nodes[m['id']] = m
        return _driven(node, socket, ['msk', 0])

    def side(depth):
        x = rng.random()
        if x < 0.28:
            return None, '-'
        if depth <= 0 or x < 0.62:
            return master(), 'm'
        return blend(depth - 1)

    def blend(depth):
        kind = rng.choice(('mix', 'add', 'blend', 'dsided', 'topbottom',
                           'shellac', 'composite', 'composite'))
        me = nid('c')
        if kind == 'composite':
            base, text = side(depth)
            layers = []
            for _i in range(rng.choice((1, 1, 2, 2, 3))):
                layer, lt = side(depth)
                mode = rng.choice(('MIX', 'MIX', 'ADD'))
                amount = rng.choice((0.0, 0.25, 0.5, 1.0, 1.5))
                layers.append((layer, mode, amount))
                text += f' / {mode} {lt} {amount}'
            node = factor(_composite(base, *layers, nid=me),
                          f'Amount {rng.randint(1, len(layers))}')
            text = f'Composite({text})'
        else:
            a, ta = side(depth)
            b, tb = side(depth)
            if kind == 'mix':
                f = rng.choice((0.0, 0.25, 0.5, 0.7, 1.0))
                node = factor(_mix(a, b, f, nid=me), 'Fac')
                text = f'Mix({ta}, {tb}, {f})'
            elif kind == 'add':
                node = _add(a, b, nid=me)
                text = f'Add({ta}, {tb})'
            elif kind == 'blend':
                f = rng.choice((0.0, 0.25, 0.5, 0.7, 1.0))
                curve = rng.random() < 0.25
                node = factor(_blend(a, b, f, nid=me, curve=curve),
                              'Mix Amount')
                text = f'Blend({ta}, {tb}, {f}{", curve" if curve else ""})'
            elif kind == 'dsided':
                t = rng.choice((0.0, 0.3, 0.5, 1.0))
                node = factor(_dsided(a, b, t, nid=me), 'Translucency')
                text = f'DoubleSided({ta}, {tb}, {t})'
            elif kind == 'topbottom':
                node = _topbottom(a, b, nid=me)
                text = f'TopBottom({ta}, {tb})'
            else:
                k = rng.choice((0.0, 0.5, 1.0, 1.5))
                node = factor(_shellac(a, b, k, nid=me), 'Color Blend')
                text = f'Shellac({ta}, {tb}, {k})'
        if any(s.get('link') and s['type'] == 'VALUE'
               for s in node['inputs']):
            text += '*'
        nodes[node['id']] = node
        return node, text

    root, text = blend(rng.choice((0, 1, 1, 2, 2, 3)))
    kw = {}
    if rng.random() < 0.5:
        kw['transparency'] = 'NONE'
    x = rng.random()
    if x < 0.12:
        kw['shading_rate'] = 'VERTEX'
    elif x < 0.2:
        kw['shading_rate'] = 'FACE'
    return _out(nodes, [root['id'], 0]), text, kw


#: what a refusal must not be: a Python error for a reason
_NOT_A_NAME = ('float()', 'NoneType', 'Traceback', 'Error', 'object has no',
               'not subscriptable', 'unsupported operand')


def test_e1_a_random_blend_is_the_cpus_frame_or_a_refusal_by_name():
    engaged = refused = 0
    for seed in range(40):
        graph, text, kw = _random_tree(seed)
        cpu, gpu, v = _pair(graph, **kw)
        d = _apart(cpu, gpu)
        why = str(v.get('why') or '')
        if v.get('engaged') is True:
            engaged += 1
            ok = d <= TOL
        else:
            refused += 1
            ok = np.array_equal(cpu, gpu) and why.startswith('\'P1\': ') \
                and not any(t in why for t in _NOT_A_NAME)
        check(f'tree {seed}: {text}'
              + (f' {kw}' if kw else ''), ok,
              f'engaged {v.get("engaged")}, {d:.2e} apart'
              + (f' ({why[:80]})' if why else ''))
    check('the trees went both ways: most shade on the driver, some are '
          'refused', engaged >= 20 and refused >= 5,
          f'{engaged} engaged, {refused} refused')


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R256: a blend of master shaders with an empty side')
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
    print(f'all {len(tests)} R256 empty-side tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
