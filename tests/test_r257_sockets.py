"""R257: two sockets the driver read another value from than the CPU.

Both are older than R256, which met them at the Principled BSDF and
dealt with them there alone: it handed the decal combines the surface's
alpha for graphs of Blender's own BSDF nodes, and refused a vector wired
into a Principled BSDF's number sockets. A Halcyon Shader -- every
converted material -- still engaged and drew another picture.

Each look below is rendered on the CPU device and on the driver's road
(the fake device runs the pass's own GLSL through the simulator) and the
two frames are compared at test_r256_principled's bar; each refusal is
checked by its text and by the frame being the CPU's bit for bit. Every
test fails on the tree before this round:

    (D) the alpha the decal     DS_DECAL, DECAL_ALPHA and N64_BLENDRGBA
        combines read           read the SURFACE's alpha after the alpha
                                law (the CPU's albedo pass), which is one
                                at every pixel an opaque pass draws. The
                                pass handed them the colour chain's
                                fourth component. All seven master-family
                                shaders took that road, and the Console
                                shader's own three types built on a
                                texel alpha with them
    (V) a vector wired into     the evaluator reads a three-wide value as
        a number socket         the mean of its components, Emitter.cast
                                read its luminance: one conversion, under
                                every number socket of every node. Vector
                                Math's two outputs were one value on the
                                driver (its Value under Add was the sum
                                itself), and its Multiply Add was an
                                operation the evaluator did not have:
                                it has it now, the one CPU picture this
                                round changes, and it was asked for
    (P) the Principled BSDF     R256's fence on a vector wired into its
                                number sockets is lifted: the reason it
                                gave no longer holds

    python -m halcyon.tests.test_r257_sockets
"""
import importlib
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import test_r255_principled as P55
from . import test_r256_principled as P56
from .scenebuild import demo_scene
from ..core import console as CON
from ..core import nodeeval as NE
from ..core import raster
from ..core import render as R
from ..core.settings import RenderSettings
from ..gpu import emit as EM

FAILS = []
#: the driver's pass against the CPU's frame, the bar of the two rounds
#: before this one. The widest any look below measures is 1.0e-05
TOL = P56.TOL

_sk = P55._sk
_lone = P55._lone
_tree = P55._tree
_pair = P56._pair
_said = P56._said

#: the three combines whose rule reads an alpha (core/combine.py)
_DECALS = ('DS_DECAL', 'DECAL_ALPHA', 'N64_BLENDRGBA')
#: the Console shader's types that resolve to them
_CONSOLE_DECALS = (
    ('DS / Decal', {'console': 'DS', 'ds_type': 'DECAL'}, 'DS_DECAL'),
    ('PSP / Decal', {'console': 'PSP', 'psp_type': 'DECAL'}, 'DECAL_ALPHA'),
    ('N64 / Blend by texel alpha', {'console': 'N64', 'n64_type': 'BLENDRGBA'},
     'N64_BLENDRGBA'))
#: the nodes gpu/material.master_node knows, and the socket each takes
#: its colour from
_FAMILY = (('HALCYON_ShaderNode', 'Diffuse Color'),
           ('HALCYON_AnimeShaderNode', 'Diffuse Color'),
           ('HALCYON_CartoonNode', 'Paint Color'),
           ('HALCYON_BIMaterialNode', 'Diffuse Color'),
           ('HALCYON_MaxStandardNode', 'Diffuse Color'),
           ('HALCYON_MaxRaytraceNode', 'Diffuse Color'),
           ('HALCYON_ConsoleShaderNode', 'Diffuse Color'))
#: the Material fields the exporter writes for a master shader whose
#: Opacity is wired, by Alpha Mode
_CLIP = {'alpha_mode': 'CLIP', 'alpha_clip': 0.5, 'has_alpha': True,
         'alpha_why': 'its Opacity socket is linked'}
_CLIP_BLEND = dict(_CLIP, alpha_mode='CLIP_BLEND')


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ graphs


def _family(idn, nid='ma', props=None, **over):
    """One of the master-family nodes with every socket of its own table
    at its own default. `over` sets a socket by name or identifier
    (underscores for spaces); a LIST value links it."""
    mod = importlib.import_module(
        'halcyon.nodes.' + ('max_nodes' if 'Max' in idn else 'shader_nodes'))
    cls = getattr(mod, idn)
    table = getattr(cls, 'SOCKETS', None) or cls.BI_SOCKETS
    over = {k.replace('_', ' '): v for k, v in over.items()}
    ins = []
    for row in table:
        # (socket class, name, default), or with the identifier third
        sclass, name, ident, default = row if len(row) == 4 \
            else (row[0], row[1], row[1], row[2])
        kind = {'NodeSocketColor': 'RGBA',
                'NodeSocketVector': 'VECTOR'}.get(sclass, 'VALUE')
        sock = {'name': name, 'identifier': ident, 'type': kind,
                'default': list(default) if isinstance(default, tuple)
                else default}
        for key in (ident, name):
            if key in over:
                v = over.pop(key)
                if isinstance(v, list):
                    sock['link'] = v
                else:
                    sock['default'] = list(v) if isinstance(v, tuple) else v
                break
        if kind == 'VECTOR' and 'link' not in sock:
            continue                # an unlinked Normal: the geometric one
        ins.append(sock)
    if over:
        raise KeyError(f'{idn} has no socket called {sorted(over)}')
    return {'id': nid, 'bl_idname': idn, 'props': dict(props or {}),
            'inputs': ins, 'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}


def _master(**over):
    """The Halcyon Shader of test_r255_principled with sockets set or
    linked (underscores for spaces)."""
    color = over.pop('color', (1.0, 0.1, 0.1, 1.0))
    node = P55._master('ma', color)
    for sock in node['inputs']:
        key = sock['name'].replace(' ', '_').replace('-', '_')
        if key in over:
            v = over.pop(key)
            if isinstance(v, list):
                sock['link'] = v
            else:
                sock['default'] = v
    if over:
        raise KeyError(str(sorted(over)))
    return node


#: Texture Coordinate as the exporter writes it: seven vector outputs
_TC_OUTS = ('Generated', 'Normal', 'UV', 'Object', 'Camera', 'Window',
            'Reflection')
_TC = {'id': 'tc', 'bl_idname': 'ShaderNodeTexCoord', 'props': {},
       'inputs': [],
       'outputs': [{'name': n, 'type': 'VECTOR'} for n in _TC_OUTS]}
_UV = ['tc', 2]
_SEP = {'id': 'sep', 'bl_idname': 'ShaderNodeSeparateXYZ', 'props': {},
        'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0], _UV)],
        'outputs': [{'name': n, 'type': 'VALUE'} for n in 'XYZ']}
_HAIR = {'id': 'hair', 'bl_idname': 'ShaderNodeHairInfo', 'props': {},
         'inputs': [],
         'outputs': [{'name': n, 'type': t} for n, t in (
             ('Is Strand', 'VALUE'), ('Intercept', 'VALUE'),
             ('Length', 'VALUE'), ('Thickness', 'VALUE'),
             ('Tangent Normal', 'VECTOR'), ('Random', 'VALUE'))]}


def _math(op, a, b, nid):
    """A Math node; an operand is a link (a list) or a number."""
    def sock(v):
        return _sk('Value', 'VALUE', 0.5 if isinstance(v, list) else v,
                   v if isinstance(v, list) else None)
    return {'id': nid, 'bl_idname': 'ShaderNodeMath',
            'props': {'operation': op, 'use_clamp': False},
            'inputs': [sock(a), sock(b), _sk('Value', 'VALUE', 0.0)],
            'outputs': [{'name': 'Value', 'type': 'VALUE'}]}


def _vmath(op, nid='vm', a=None):
    """A Vector Math node over the UV (or the link `a`), with both of its
    outputs as the exporter writes them."""
    return {'id': nid, 'bl_idname': 'ShaderNodeVectorMath',
            'props': {'operation': op},
            'inputs': [_sk('Vector', 'VECTOR', [0.2, 0.7, 0.4], a or _UV),
                       _sk('Vector', 'VECTOR', [0.9, 0.3, 0.6]),
                       _sk('Vector', 'VECTOR', [0.1, 0.2, 0.3]),
                       _sk('Scale', 'VALUE', 1.7)],
            'outputs': [{'name': 'Vector', 'type': 'VECTOR'},
                        {'name': 'Value', 'type': 'VALUE'}]}


def _node(nid, idname, inputs, outputs, **props):
    return {'id': nid, 'bl_idname': idname, 'props': props,
            'inputs': inputs,
            'outputs': [{'name': n, 'type': t} for n, t in outputs]}


# ------------------------------------------------------------------ frames


def _agrees(label, graph, **kw):
    cpu, gpu, v = _pair(graph, **kw)
    d = float(np.abs(gpu - cpu).max())
    check(f'{label}: shades on the driver, the CPU\'s frame',
          v.get('engaged') is True and d <= TOL,
          f'engaged {v.get("engaged")}, {d:.2e} apart'
          + (f' ({str(v.get("why"))[:110]})' if v.get('why') else ''))
    return cpu, gpu


def _refuses(label, graph, token, **kw):
    cpu, gpu, v = _pair(graph, **kw)
    why = str(v.get('why') or '')
    check(f'{label}: refused by name', v.get('engaged') is False
          and token in why, why[:170])
    check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))


# ------------------------------------------------- (D) the decal combines


def test_d1_an_image_with_an_alpha_on_each_master_shader():
    """The CPU's combine reads `alb[:, 3]` (core/combine.recombine): the
    albedo pass's fourth channel, surf.opacity through the alpha law
    (render.ShadeJob.shade_batch, 'ALBEDO'). The colour's own alpha never
    reaches the surface -- closure_to_surface keeps its rgb -- and the
    pass handed the combine exactly that: 0.84 to 0.87 from the CPU's
    frame on 152 pixels of the Ball, on every one of the seven nodes."""
    for idn, colour in _FAMILY:
        node = _family(idn, **{colour.replace(' ', '_'): ['cut', 0]})
        for model in _DECALS:
            _agrees(f'{model}: an image with an alpha on the {colour} of '
                    f'a {idn[8:]}', _tree(node, P56._SOFT),
                    force_model=model)


def test_d2_the_console_types_built_on_a_texel_alpha():
    """DS / Decal, PSP / Decal and N64 / Blend by texel alpha, measured
    before anything was changed: the CPU hands their combine the
    polygon's alpha (the Opacity socket after the law), whatever the
    type's name says, and the pass handed it the texel's -- so they
    carried the fault whole (0.84 / 0.87 / 0.87 on 152 pixels under
    Sorted, A-Buffer and None, at the machine's rate and at both the
    Rate menu offers). With no alpha in the colour chain they agreed
    already, and under Screen Door since R256: those looks are held
    here unchanged."""
    def console(props, **over):
        return _family('HALCYON_ConsoleShaderNode', props=props, **over)

    for label, props, model in _CONSOLE_DECALS:
        check(f'{label} resolves to {model}',
              CON.resolve(props)['model'] == model)
        _agrees(f'{label}: a plain colour (unchanged)',
                _tree(console(props)))
        _agrees(f'{label}: an image without an alpha (unchanged)',
                _tree(console(props, Diffuse_Color=['tex', 0]),
                      P56._COLOUR))
        for rate in ('MACHINE', 'VERTEX', 'FACE'):
            _agrees(f'{label}: an image with an alpha, Rate {rate}',
                    _tree(console(dict(props, rate=rate),
                                  Diffuse_Color=['cut', 0]), P56._SOFT))
        soft = _tree(console(props, Diffuse_Color=['cut', 0]), P56._SOFT)
        _agrees(f'{label}: ... under A-Buffer', soft,
                transparency='ABUFFER')
        _agrees(f'{label}: ... under Transparency None', soft,
                transparency='NONE')
        _agrees(f'{label}: ... under Screen Door (unchanged)', soft,
                transparency='STIPPLE')
        _agrees(f'{label}: an image whose alpha is 0 or 1',
                _tree(console(props, Diffuse_Color=['cut', 0]), P56._CUT))


def test_d3_an_alpha_in_the_colour_that_is_no_image():
    """The same fourth component by its two other roads: the colour
    picker's own alpha on an unlinked socket (0.54 off), and Vertex
    Color Mix over a painted layer whose alpha varies (0.79 to 0.83 off
    at a mix of one)."""
    for model in _DECALS:
        _agrees(f'{model}: a Diffuse Color whose own alpha is 0.4',
                _tree(_master(color=(1.0, 0.1, 0.1, 0.4))),
                force_model=model)
    with P56._painted(11):
        for model in _DECALS:
            _agrees(f'{model}: Vertex Color Mix over a painted layer',
                    _tree(_family('HALCYON_ShaderNode',
                                  Vertex_Color_Mix=1.0)),
                    force_model=model)
        for label, props, _m in _CONSOLE_DECALS:
            _agrees(f'{label}: Vertex Color Mix over a painted layer',
                    _tree(_family('HALCYON_ConsoleShaderNode', props=props,
                                  Vertex_Color_Mix=1.0)))


def test_d4_the_roads_an_opacity_takes():
    """Where the surface's alpha is NOT simply one, the pass that
    engages still draws only pixels where it is: a cut-out's kept
    pixels were promoted (the law forces one; 0.37 off on 109 pixels
    with a soft-edged image), Transparency None forces one (0.84 to 0.87
    off). The fences beside them stand as they were."""
    for model in _DECALS:
        ma = _master(Diffuse_Color=['cut', 0], Opacity=['cut', 1])
        soft = _tree(ma, P56._SOFT)
        _agrees(f'{model}: colour and Opacity from one image, Alpha Mode '
                f'Clip', (soft, _CLIP), force_model=model)
        _agrees(f'{model}: ... Alpha Mode Clip+Blend', (soft, _CLIP_BLEND),
                force_model=model)
        _agrees(f'{model}: ... under Transparency None', soft,
                force_model=model, transparency='NONE')
        _agrees(f'{model}: ... a cut-out under Transparency None',
                (soft, _CLIP), force_model=model, transparency='NONE')
    ma = _master(Diffuse_Color=['cut', 0], Opacity=['cut', 1])
    _refuses('DS_DECAL: a wired Opacity the opaque pass would have to '
             'blend', _tree(ma, P56._SOFT), 'the material uses opacity',
             force_model='DS_DECAL')
    _refuses('DS_DECAL: a wired Opacity under Screen Door',
             _tree(ma, P56._SOFT), 'a per-pixel Opacity under Screen Door',
             force_model='DS_DECAL', transparency='STIPPLE')


# --------------------------------------- (V) a vector on a number socket


def _mean_spelled():
    """((x + y) + z) / 3 of the UV, in number nodes: (the nodes, the
    link)."""
    return (_math('ADD', ['sep', 0], ['sep', 1], 'a1'),
            _math('ADD', ['a1', 0], ['sep', 2], 'a2'),
            _math('DIVIDE', ['a2', 0], 3.0, 'dv'), _SEP, _TC), ['dv', 0]


def test_v1_texture_coordinate_uv_on_diffuse_level():
    """The brief's own graph: 0.51 from the CPU's frame. to_value
    (core/nodeeval.py) reads a three-wide value as the mean of its
    components -- NumPy's row mean, ((x + y) + z) / 3 in float32 --
    and Emitter.cast read its Rec.709 luminance, which is what a COLOUR
    reads as. The proof that the link now reads that number and no
    other: the same mean spelled with Separate XYZ and three Math nodes
    is the same frame, bit for bit, on each device."""
    cpu, gpu = _agrees('Texture Coordinate\'s UV on a Halcyon Shader\'s '
                       'Diffuse Level',
                       _tree(_master(Diffuse_Level=_UV), _TC))
    nodes, link = _mean_spelled()
    cpu2, gpu2, v2 = _pair(_tree(_master(Diffuse_Level=link), *nodes))
    check('the CPU reads the mean: its frame is the frame of ((x + y) + '
          'z) / 3 spelled in number nodes, bit for bit',
          np.array_equal(cpu, cpu2))
    check('... and so is the driver\'s, bit for bit',
          v2.get('engaged') is True and np.array_equal(gpu, gpu2),
          f'{float(np.abs(gpu - gpu2).max()):.2e} apart')
    em = EM.Emitter({})
    check('Emitter.cast spells the CPU\'s statement for a name',
          em.cast('_v7', EM.VEC3, EM.FLOAT)
          == '(((_v7.x + _v7.y) + _v7.z) / 3.0)' and not em.lines,
          em.cast('_v7', EM.VEC3, EM.FLOAT))
    expr = em.cast('vec3(hal_uv, 0.0)', EM.VEC3, EM.FLOAT)
    check('... and binds anything else to a temp first, once',
          len(em.lines) == 1 and 'vec3(hal_uv, 0.0)' in em.lines[0]
          and 'hal_uv' not in expr, f'{em.lines} -> {expr}')
    check('a colour still reads as its luminance',
          em.cast('c', EM.VEC4, EM.FLOAT)
          == 'dot((c).rgb, vec3(0.2126, 0.7152, 0.0722))')


def test_v2_every_texture_coordinate_output():
    """Seven vector outputs, on a number socket of the pass and on one
    of a node on the way (0.33 to 7.8 off before: Camera's components
    are not in 0..1)."""
    for i, name in enumerate(_TC_OUTS):
        _agrees(f'{name} on Diffuse Level',
                _tree(_master(Diffuse_Level=['tc', i]), _TC))
        _agrees(f'{name} through a Math node\'s operand',
                _tree(_master(Diffuse_Level=['mt', 0]),
                      _math('MULTIPLY', ['tc', i], 0.8, 'mt'), _TC))


def test_v3_vector_math_has_two_outputs():
    """n_vector_math: a vector operation's Value is the LENGTH of its
    result, a scalar operation's Vector is zero. e_vector_math handed
    both outputs the operation's own result: Value under Add was the
    sum (a vec3: 0.68 to 6.1 off on a number or a colour socket), Vector
    under Dot Product was the dot product (1.6 to 2.7 off)."""
    for op in sorted(EM.VECMATH) + sorted(EM.VECMATH_UNARY) + ['SCALE']:
        vm = _vmath(op)
        _agrees(f'{op}: Value on Diffuse Level',
                _tree(_master(Diffuse_Level=['vm', 1]), vm, _TC))
        _agrees(f'{op}: Vector on Diffuse Level',
                _tree(_master(Diffuse_Level=['vm', 0]), vm, _TC))
    for op in sorted(EM.VECMATH_SCALAR):
        vm = _vmath(op)
        _agrees(f'{op}: Vector on Diffuse Color',
                _tree(_master(Diffuse_Color=['vm', 0]), vm, _TC))
        _agrees(f'{op}: Vector on Diffuse Level',
                _tree(_master(Diffuse_Level=['vm', 0]), vm, _TC))
        _agrees(f'{op}: Value on Diffuse Level (unchanged)',
                _tree(_master(Diffuse_Level=['vm', 1]), vm, _TC))
    # what the Value IS: the length of the Vector, by a second node
    cpu, gpu = _agrees('ADD: Value on Diffuse Color',
                       _tree(_master(Diffuse_Color=['vm', 1]),
                             _vmath('ADD'), _TC))
    cpu2, gpu2, v2 = _pair(_tree(
        _master(Diffuse_Color=['ln', 1]), _vmath('ADD'),
        _vmath('LENGTH', 'ln', ['vm', 0]), _TC))
    check('... the length of its Vector, as a Length node reads it: the '
          'same frame on each device, bit for bit',
          np.array_equal(cpu, cpu2) and np.array_equal(gpu, gpu2))
    # an output neither side can name keeps what it had
    bare = _vmath('ADD')
    bare['outputs'] = []
    em = EM.Emitter({'nodes': {'vm': bare, 'tc': _TC}})
    em.frame_mode = True
    check('an output with no name is the operation\'s own result, as '
          'before', em.output('vm', 0)[1] == EM.VEC3
          and em.output('vm', 1)[1] == EM.VEC3)
    named = _vmath('ADD')
    named['outputs'] = [{'name': 'Vec', 'identifier': 'Vector'},
                        {'name': 'Val'}]
    em = EM.Emitter({'nodes': {'vm': named, 'tc': _TC}})
    em.frame_mode = True
    check('the identifier and the renamed alias name an output, as '
          'eval_output reads them',
          em.output('vm', 0)[1] == EM.VEC3
          and em.output('vm', 1)[1] == EM.FLOAT)


def test_v4_vector_math_multiply_add():
    """Found measuring v3: the evaluator had no Multiply Add. The
    operation fell to n_vector_math's last branch and the FIRST vector
    was handed on, where the pass drew a * b + c (0.73 off as a colour).
    The fix first made the pass stand down by name, because CPU pictures
    were not to change; asked whether to change this one, the answer was
    to fix it. n_vector_math computes a * b + c now -- Blender's
    operation, and the one CPU picture the round changes -- and the
    pass's branch is the same statement. The proof that it is that and
    nothing else: a Multiply node feeding an Add node is the same frame,
    bit for bit, on each device."""
    vm = _vmath('MULTIPLY_ADD')
    cpu, gpu = _agrees('Multiply Add, its Vector on a colour',
                       _tree(_master(Diffuse_Color=['vm', 0]), vm, _TC))
    _agrees('Multiply Add, its Vector on a number',
            _tree(_master(Diffuse_Level=['vm', 0]), vm, _TC))
    _agrees('Multiply Add, its Value on a number',
            _tree(_master(Diffuse_Level=['vm', 1]), vm, _TC))
    three = _vmath('MULTIPLY_ADD')
    three['inputs'][1]['link'] = ['tc', 0]
    three['inputs'][2]['link'] = ['tc', 1]
    _agrees('Multiply Add of three linked vectors',
            _tree(_master(Diffuse_Color=['vm', 0]), three, _TC))
    add = _vmath('ADD', 'vm', ['m1', 0])
    add['inputs'][1] = _sk('Vector', 'VECTOR', [0.1, 0.2, 0.3])
    cpu2, gpu2, v2 = _pair(_tree(_master(Diffuse_Color=['vm', 0]), add,
                                 _vmath('MULTIPLY', 'm1'), _TC))
    check('it is a Multiply node feeding an Add node: the same frame on '
          'the CPU device, bit for bit', np.array_equal(cpu, cpu2),
          f'{float(np.abs(cpu - cpu2).max()):.2e} apart')
    check('... and the same frame on the driver, bit for bit',
          v2.get('engaged') is True and np.array_equal(gpu, gpu2),
          f'{float(np.abs(gpu - gpu2).max()):.2e} apart')
    const = _vmath('MULTIPLY_ADD')
    const['inputs'][0] = _sk('Vector', 'VECTOR', [0.2, 0.7, 0.4])
    vals = NE.GraphEvaluator({'nodes': {'vm': const}},
                             NE.ShadeContext(4)).eval_node(const)
    want = np.float32([0.2, 0.7, 0.4]) * np.float32([0.9, 0.3, 0.6]) \
        + np.float32([0.1, 0.2, 0.3])
    check('the evaluator computes a * b + c',
          np.array_equal(np.asarray(vals['Vector'], np.float32)[0], want),
          str(np.asarray(vals['Vector'])[0]))
    check('... and its Value is the length of that',
          abs(float(np.asarray(vals['Value'])[0])
              - float(np.sqrt(np.sum(want * want)))) < 1e-6,
          str(np.asarray(vals['Value'])[0]))


#: the master-family number sockets a vector moved off the CPU's frame
#: (0.004 to 1.03), by node; every other number socket of the seven
#: agreed already or refuses by name ("only the base colour may vary"),
#: but for Max Raytrace's Glossiness (docs-dev/r257/sockets.md, 3)
_FAMILY_SOCKETS = (
    ('HALCYON_ShaderNode', ('Diffuse Level', 'Specular Level', 'Glossiness',
                            'Bump Height', 'Vertex Color Mix')),
    ('HALCYON_AnimeShaderNode', ('Specular Level', 'Specular Size',
                                 'Light Response', 'Hair Shine',
                                 'Airbrush')),
    ('HALCYON_CartoonNode', ('Shadow Amount', 'Shadow Threshold',
                             'Highlight Size', 'Lamp Influence', 'Airbrush',
                             'Hair Shine')),
    ('HALCYON_BIMaterialNode', ('Diffuse Level', 'Specular Level', 'Emit',
                                'Translucency', 'Bump Height')),
    ('HALCYON_ConsoleShaderNode', ('Vertex Color Mix',)),
    ('HALCYON_MaxStandardNode', ('Bump Height',)),
    ('HALCYON_MaxRaytraceNode', ('Bump Height',)))


def test_v5_the_number_sockets_of_the_master_family():
    for idn, socks in _FAMILY_SOCKETS:
        for sock in socks:
            _agrees(f'the UV on the {sock} of a {idn[8:]}',
                    _tree(_family(idn, **{sock.replace(' ', '_'): _UV}),
                          _TC))


def test_v6_the_number_sockets_of_other_nodes():
    """The conversion sits under Emitter.input, so every node's number
    sockets read through it. A sample with the sockets Blender gives
    them (a sweep of all 193 node types the two devices share is in
    docs-dev/r257)."""
    colour = [0.9, 0.5, 0.2, 1.0]
    looks = (
        ('Map Range, Value', _node('n', 'ShaderNodeMapRange', [
            _sk('Value', 'VALUE', 0.5, _UV), _sk('From Min', 'VALUE', 0.0),
            _sk('From Max', 'VALUE', 1.0), _sk('To Min', 'VALUE', 0.2),
            _sk('To Max', 'VALUE', 1.6)], [('Result', 'VALUE')],
            clamp=False), 'level'),
        ('Mix (legacy), Fac', _node('n', 'ShaderNodeMixRGB', [
            _sk('Fac', 'VALUE', 0.5, _UV), _sk('Color1', 'RGBA', colour),
            _sk('Color2', 'RGBA', [0.1, 0.3, 0.9, 1.0])],
            [('Color', 'RGBA')], blend_type='MIX'), 'colour'),
        ('Color Ramp, Fac', _node('n', 'ShaderNodeValToRGB', [
            _sk('Fac', 'VALUE', 0.5, _UV)],
            [('Color', 'RGBA'), ('Alpha', 'VALUE')]), 'colour'),
        ('Invert, Fac', _node('n', 'ShaderNodeInvert', [
            _sk('Fac', 'VALUE', 1.0, _UV), _sk('Color', 'RGBA', colour)],
            [('Color', 'RGBA')]), 'colour'),
        ('Gamma, Gamma', _node('n', 'ShaderNodeGamma', [
            _sk('Color', 'RGBA', colour), _sk('Gamma', 'VALUE', 1.0, _UV)],
            [('Color', 'RGBA')]), 'colour'),
        ('Brightness/Contrast, Bright', _node(
            'n', 'ShaderNodeBrightContrast', [
                _sk('Color', 'RGBA', colour),
                _sk('Bright', 'VALUE', 0.0, _UV),
                _sk('Contrast', 'VALUE', 0.0)], [('Color', 'RGBA')]),
         'colour'),
        ('Combine XYZ, X', _node('n', 'ShaderNodeCombineXYZ', [
            _sk('X', 'VALUE', 0.0, _UV), _sk('Y', 'VALUE', 0.4),
            _sk('Z', 'VALUE', 0.1)], [('Vector', 'VECTOR')]), 'colour'),
        ('Clamp, Value', _node('n', 'ShaderNodeClamp', [
            _sk('Value', 'VALUE', 0.5, _UV), _sk('Min', 'VALUE', 0.1),
            _sk('Max', 'VALUE', 0.5)], [('Result', 'VALUE')],
            clamp_type='MINMAX'), 'level'),
        ('a Halcyon Threshold, Level', _node(
            'n', 'HALCYON_ThresholdNode', [
                _sk('Fac', 'VALUE', 0.3), _sk('Level', 'VALUE', 0.5, _UV),
                _sk('Smooth', 'VALUE', 0.2)], [('Fac', 'VALUE')]),
         'level'),
    )
    for label, node, where in looks:
        ma = _master(Diffuse_Level=['n', 0]) if where == 'level' \
            else _master(Diffuse_Color=['n', 0])
        _agrees(f'the UV on {label}', _tree(ma, node, _TC))
    # the two that are not a colour chain: a Bump's Height on the
    # Normal, and an Emission's Strength on the Surface
    bump = _node('bump', 'ShaderNodeBump', [
        _sk('Strength', 'VALUE', 0.8), _sk('Distance', 'VALUE', 0.6),
        _sk('Height', 'VALUE', 0.5, _UV),
        _sk('Normal', 'VECTOR', [0, 0, 0])], [('Normal', 'VECTOR')],
        invert=False)
    ma = P55._master('ma')
    for sock in ma['inputs']:
        if sock['name'] == 'Normal':
            sock['link'] = ['bump', 0]
    _agrees('the UV on Bump, Height', _tree(ma, bump, _TC))
    glow = _node('em', 'ShaderNodeEmission', [
        _sk('Color', 'RGBA', [0.9, 0.5, 0.2, 1.0]),
        _sk('Strength', 'VALUE', 1.0, _UV)], [('Emission', 'SHADER')])
    _agrees('the UV on Emission, Strength', _tree(glow, _TC))


def test_v7_the_coded_shader():
    """A vec3 `out` behind a socket the graph declares a number
    (n_halcyon_code coerces to the socket's type: the mean; 0.47 off),
    and a float uniform fed by a vector link (0.49 off)."""
    from ..shaders.compiler import compile_shader
    tint = '''
in vec3 vNormal;
out vec3 Tint;
out vec4 Color;
void main() {
    Tint = vNormal * 0.5 + vec3(0.5);
    Color = vec4(Tint, 1.0);
}
'''
    gain = '''
uniform float gain = 1.0;
out vec4 Color;
void main() {
    Color = vec4(vec3(0.9, 0.5, 0.2) * gain, 1.0);
}
'''

    def coded(src, sockets, outs):
        return _node('code', 'HALCYON_CodeNode', sockets, outs,
                     source_text=src, language='GLSL')

    node = coded(tint, [], [('Tint', 'VALUE'), ('Color', 'RGBA')])
    for out in node['outputs']:
        out['key'] = out['name']
    fields = {'programs': {'code': compile_shader(tint)}}
    _agrees('a vec3 out variable behind a number socket, on Diffuse Level',
            (_tree(_master(Diffuse_Level=['code', 0]), node), fields))
    _agrees('... on Diffuse Color',
            (_tree(_master(Diffuse_Color=['code', 0]), node), fields))
    node = coded(gain, [{'name': 'Gain', 'type': 'VALUE', 'uniform': 'gain',
                         'default': 1.0, 'link': _UV}],
                 [('Color', 'RGBA')])
    node['outputs'][0]['key'] = 'Color'
    _agrees('a float uniform fed by the UV',
            (_tree(_master(Diffuse_Color=['code', 0]), node, _TC),
             {'programs': {'code': compile_shader(gain)}}))


#: the property values under which a node's outputs change what they
#: are; every other node is read as built
def _audit_variants():
    ops = sorted(EM.VECMATH) + sorted(EM.VECMATH_UNARY) \
        + sorted(EM.VECMATH_SCALAR) + ['SCALE', 'MULTIPLY_ADD']
    return {'ShaderNodeVectorMath': [{'operation': o} for o in ops],
            'ShaderNodeMix': [{'data_type': d}
                              for d in ('FLOAT', 'VECTOR', 'RGBA')],
            'ShaderNodeMapRange': [{'data_type': d}
                                   for d in ('FLOAT', 'FLOAT_VECTOR')]}


def test_v8_every_output_is_typed_as_the_evaluator_returns_it():
    """The rule the conversion rests on, over every node type both
    devices know: to_value goes by the WIDTH of what a node returned (a
    number, three wide, four wide), Emitter.cast by the emitter's TYPE.
    They agree exactly when the type is the width. Three outputs broke
    it: Vector Math's Value under a vector operation (a number, typed
    vec3) and its Vector under a scalar one (three wide, typed float),
    and Hair Info's Tangent Normal (four wide on the CPU, typed vec3:
    it read the right luminance only while a vec3 read as one)."""
    W, H = 32, 24
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
    st.threads = 1
    sc = demo_scene(st, with_texture=True)
    R.clear_caches()
    tex = R.prepare_textures(sc, st)
    view, _proj, vp, eye = R.camera_matrices(sc.camera, W, H)
    gb = raster.GBuffer(W, H)
    raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=gb)
    job = R.ShadeJob(sc, st, tex, None, view, eye, W, H)
    py, px = np.nonzero(gb.tri >= 0)
    sel = np.linspace(0, py.size - 1, 24).astype(int)
    py, px = py[sel], px[sel]
    ctx = job.context(gb.tri[py, px], gb.bary[py, px], px, py,
                      np.ones(px.size, bool), None, 0, True)

    def width(v):
        if isinstance(v, NE.Closure):
            return 'a closure'
        a = np.asarray(v)
        return 'a number' if a.ndim < 2 else \
            {3: 'three wide', 4: 'four wide'}.get(a.shape[1], str(a.shape))

    alike = {('a number', EM.FLOAT), ('three wide', EM.VEC3),
             ('four wide', EM.VEC4), ('a closure', EM.VEC4)}
    both = sorted(set(NE.DISPATCH) & set(EM.EMITTERS))
    variants = _audit_variants()
    odd, seen, refused = [], 0, 0
    with np.errstate(all='ignore'):
        for idn in both:
            for props in variants.get(idn, [{}]):
                node = {'id': 'x', 'bl_idname': idn, 'props': dict(props),
                        'inputs': [], 'outputs': []}
                ev = NE.GraphEvaluator({'output': None,
                                        'nodes': {'x': node}}, ctx, tex, {})
                vals = NE.DISPATCH[idn](ev, node)
                keys = [k for k in vals if isinstance(k, str)
                        and not k.startswith('__') and vals[k] is not None]
                node['outputs'] = [{'name': k} for k in keys]
                for i, key in enumerate(keys):
                    em = EM.Emitter({'output': None, 'nodes': {'x': node}})
                    em.frame_mode = True
                    em.resolution = (W, H)
                    em.camera = 'PERSP'
                    em.has_vcol = True
                    em.programs = {}
                    try:
                        _var, vt = EM.EMITTERS[idn](em, node, i)
                    except EM.Unsupported:
                        refused += 1
                        continue
                    seen += 1
                    if (width(vals[key]), vt) not in alike:
                        tag = ', '.join(f'{k} {v}' for k, v in props.items())
                        odd.append(f'{idn} {key!r}' + (f' ({tag})' if tag
                                                       else '')
                                   + f': {width(vals[key])} on the CPU, '
                                   f'{vt} on the driver')
    check(f'{len(both)} node types, {seen} outputs: each is typed as the '
          f'width the evaluator returns ({refused} refuse by name)',
          not odd and seen > 300, '; '.join(odd[:6]))
    # and the one that agreed by accident still agrees, for the reason
    _agrees('Hair Info\'s Tangent Normal on Diffuse Level (its luminance, '
            'as the CPU reads a four-wide value)',
            _tree(_master(Diffuse_Level=['hair', 4]), _HAIR))


# ------------------------------------------------ (P) the Principled BSDF


def test_p1_a_principled_bsdf_reads_a_vector_too():
    """R256 refused a vector output on Roughness, Metallic, Specular IOR
    Level and Alpha by name, because 'the CPU reads the mean of its
    components there, the pass their luminance'. The pass reads the mean
    now, so the fence is lifted (test_r256_principled's s8 held it; its
    pins moved here). The one beside it stands: an output the graph
    declares a number for which the emitter hands a colour."""
    nmap = (P56._normal_map(), P56._NTEX)
    for sock in ('Roughness', 'Metallic', 'Specular IOR Level'):
        key = sock.replace(' ', '_')
        _agrees(f'a Normal Map\'s output on {sock}',
                _lone(P56._principled(**{key: ['nmap', 0]}), *nmap))
        _agrees(f'the UV on {sock}',
                _lone(P56._principled(**{key: _UV}), _TC))
    _agrees('Vector Math\'s Value (a vector operation) on Roughness',
            _lone(P56._principled(Roughness=['vm', 1]), _vmath('MULTIPLY'),
                  _TC))
    vec_alpha = _lone(P56._principled(Alpha=['nmap', 0]), *nmap)
    _agrees('a vector output on Alpha, on a cut-out',
            (vec_alpha, P56._CLIP))
    _agrees('... under Transparency: None', vec_alpha, transparency='NONE')
    _agrees('... under Alpha Mode Clip+Blend',
            (vec_alpha, dict(P56._CLIP, alpha_mode='CLIP_BLEND')))
    cpu, gpu, v, said = _said((vec_alpha, P56._BLEND))
    check('... under Alpha Mode Blend: its layers shade on the driver',
          v.get('engaged') is True
          and 'transparent layers on the CPU' not in said
          and float(np.abs(gpu - cpu).max()) <= TOL,
          f'{float(np.abs(gpu - cpu).max()):.2e} apart')
    odd = dict(P56._PAINT, outputs=[{'name': 'Color', 'type': 'VALUE'}])
    _refuses('a number output the pass would read as a colour, on '
             'Metallic (R256\'s other fence, unchanged)',
             _lone(P56._principled(Metallic=['vc', 0]), odd),
             'a Principled BSDF with a number output the pass would read '
             'as a colour wired into Metallic')


def main():
    utf8_console()
    fakebpy.install()
    print('R257: the alpha the decal combines read, and a vector on a '
          'number socket')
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
    print(f'all {len(tests)} R257 socket tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
