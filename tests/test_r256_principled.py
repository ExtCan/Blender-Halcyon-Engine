"""R256: a Principled BSDF's maps shade on the driver.

R255 gave Blender's default material an emitter for ONE per-pixel chain,
its Base Color, and refused the rest by name. The rest is what an
ordinary material is made of: a normal map, a roughness map, a metallic
map, an alpha cut-out, a glow. One such material in a scene sent the
whole frame to CPU shading on Device: GPU, and the real-time viewport
(test_r255_realtime) can only arm from a frame the card shaded whole.

Each look below is rendered on the CPU device and on the driver's road
(the fake device runs the pass's own GLSL through the simulator) and the
two frames are compared; each fence that remains is checked by its
refusal text. Every test fails on the tree before this round:

    (N) the Normal socket        a Normal Map or a Bump on a Principled
                                 BSDF bends the shading normal on the
                                 driver, the CPU's frame
    (A) Alpha                    a cut-out (Alpha Mode: Clip) shades on
                                 the driver by the clip road a master
                                 shader's Opacity rides, and a blended
                                 Alpha rides the layer road; an Alpha the
                                 opaque pass would have to blend refuses
                                 by name. Two corners of the CPU device
                                 found on the way are pinned here too
                                 (a3, a6), and one of the ray plan (a8)
    (S) Roughness, Metallic,     the three scalar maps, alone and
        Specular IOR Level       together: the pass writes the CPU's two
                                 lobes per pixel, so R255's two Metallic
                                 fences are lifted. The rule is read from
                                 the node's sockets and links (s9). The
                                 Color Attribute node's Alpha output,
                                 which the driver read as the colour's
                                 luminance, is pinned here too (s9b)
    (E) Emission                 an unlinked Emission Strength adds the
                                 CPU's lobe beside the others; a linked
                                 one refuses by name
    (C) the corner rates         what a sweep of random materials found
                                 in the pass every material shares: the
                                 alpha the decal combines read, and
                                 Screen Door at Shading Rate Vertex and
                                 Face
    (R) real time                scenes of such materials arm, and their
                                 moving frame is the standard road's --
                                 the cut-outs among them since R257
                                 (test_r257_cutouts); a frame with
                                 BLENDED layers still navigates on
                                 drafts, by name

    python -m halcyon.tests.test_r256_principled
"""
import contextlib
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_principled as P55
from .scenebuild import ImageBuffer, demo_scene
from ..core import render as R
from ..core.scene import Material
from ..core.settings import RenderSettings
from ..gpu import emit as EM
from ..gpu import material as GM

FAILS = []
W, H = 64, 48
#: the driver's pass (the simulator's float32) against the CPU's frame,
#: the bar test_r255_principled set. The widest any case below measures
#: is printed beside its check
TOL = 1e-4

_sk = P55._sk
_lone = P55._lone
_tree = P55._tree


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ graphs


def _image(nid, image, interpolation='Closest'):
    return {'id': nid, 'bl_idname': 'ShaderNodeTexImage',
            'props': {'image': image, 'interpolation': interpolation},
            'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0])],
            'outputs': [{'name': 'Color', 'type': 'RGBA'},
                        {'name': 'Alpha', 'type': 'VALUE'}]}


#: the demo scene's own checker, and this file's maps (_images)
_BASE = _image('tex', 'checker')
_COLOUR = _image('tex', 'r256_colour')
_NTEX = _image('ntex', 'r256_normal')
_HTEX = _image('htex', 'r256_height')
_CUT = _image('cut', 'r256_cut')
_SOFT = _image('cut', 'r256_soft')
_RTEX = _image('rtex', 'r256_rough')
_MTEX = _image('mtex', 'r256_metal')
_STEX = _image('stex', 'r256_spec')

#: the Material fields the exporter writes for an alpha cut-out: Alpha
#: Mode Clip, and the alpha evidence its tree reader found
_CLIP = {'alpha_mode': 'CLIP', 'alpha_clip': 0.5, 'has_alpha': True,
         'alpha_why': 'its Principled Alpha socket is linked'}
_BLEND = {'alpha_mode': 'BLEND', 'has_alpha': True,
          'alpha_why': 'its Principled Alpha socket is linked'}

#: the Color Attribute node as the exporter writes it: two outputs, the
#: painted layer's colour and its alpha channel alone
_PAINT = {'id': 'vc', 'bl_idname': 'ShaderNodeVertexColor',
          'props': {'layer_name': ''}, 'inputs': [],
          'outputs': [{'name': 'Color', 'type': 'RGBA'},
                      {'name': 'Alpha', 'type': 'VALUE'}]}


def _principled(nid='p', base=(0.8, 0.3, 0.2, 1.0), old=False, **over):
    """A Principled BSDF node the way the exporter writes one. `over`
    sets a socket (underscores for spaces); a LIST value links it.
    `old` spells the sockets the way Blender 3.x did."""
    vals = {'Base Color': list(base), 'Metallic': 0.0, 'Roughness': 0.5,
            'IOR': 1.45, 'Alpha': 1.0, 'Normal': [0.0, 0.0, 0.0],
            'Specular IOR Level': 0.5, 'Transmission Weight': 0.0,
            'Anisotropic': 0.0, 'Emission Color': [1.0, 1.0, 1.0, 1.0],
            'Emission Strength': 0.0}
    links = {}
    for k, v in over.items():
        k = k.replace('_', ' ')
        if k not in vals:
            raise KeyError(k)
        if isinstance(v, list):
            links[k] = v
        else:
            vals[k] = list(v) if isinstance(v, tuple) else v
    spell = {'Specular IOR Level': 'Specular',
             'Transmission Weight': 'Transmission',
             'Emission Color': 'Emission'} if old else {}
    kinds = {'Base Color': 'RGBA', 'Emission Color': 'RGBA',
             'Normal': 'VECTOR'}
    ins = [_sk(spell.get(k, k), kinds.get(k, 'VALUE'), vals[k], links.get(k))
           for k in ('Base Color', 'Metallic', 'Roughness', 'IOR', 'Alpha',
                     'Normal', 'Specular IOR Level', 'Transmission Weight',
                     'Anisotropic', 'Emission Color', 'Emission Strength')]
    return {'id': nid, 'bl_idname': 'ShaderNodeBsdfPrincipled',
            'props': {'distribution': 'GGX', 'subsurface_method': 'BURLEY'},
            'inputs': ins, 'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}


def _normal_map(strength=0.8, space='TANGENT', nid='nmap', link=('ntex', 0)):
    return {'id': nid, 'bl_idname': 'ShaderNodeNormalMap',
            'props': {'space': space},
            'inputs': [_sk('Strength', 'VALUE', strength),
                       _sk('Color', 'RGBA', [0.5, 0.5, 1.0, 1.0],
                           list(link) if link else None)],
            'outputs': [{'name': 'Normal', 'type': 'VECTOR'}]}


def _bump(strength=0.8, nid='bump', normal=None):
    return {'id': nid, 'bl_idname': 'ShaderNodeBump',
            'props': {'invert': False},
            'inputs': [_sk('Strength', 'VALUE', strength),
                       _sk('Distance', 'VALUE', 0.6),
                       _sk('Height', 'VALUE', 0.5, ['htex', 0]),
                       _sk('Normal', 'VECTOR', [0, 0, 0], normal)],
            'outputs': [{'name': 'Normal', 'type': 'VECTOR'}]}


def _rgb(color, nid='rgb'):
    return {'id': nid, 'bl_idname': 'ShaderNodeRGB',
            'props': {'value': list(color)}, 'inputs': [],
            'outputs': [{'name': 'Color', 'type': 'RGBA',
                         'default': list(color)}]}


def _value(value, nid='val'):
    return {'id': nid, 'bl_idname': 'ShaderNodeValue',
            'props': {'value': value}, 'inputs': [],
            'outputs': [{'name': 'Value', 'type': 'VALUE'}]}


def _mirror(nid='mir'):
    """A master shader that ray-traces its reflection."""
    node = P55._master(nid, (0.5, 0.5, 0.5, 1.0))
    for s in node['inputs']:
        if s['name'] == 'Reflection':
            s['default'] = 0.6
    return node


def _math(op, a, b, nid='math'):
    """A Math node: each operand is a link (a list) or a number."""
    def sock(v):
        return _sk('Value', 'VALUE', 0.5 if isinstance(v, list) else v,
                   v if isinstance(v, list) else None)
    return {'id': nid, 'bl_idname': 'ShaderNodeMath',
            'props': {'operation': op, 'use_clamp': False},
            'inputs': [sock(a), sock(b)],
            'outputs': [{'name': 'Value', 'type': 'VALUE'}]}


def _pbr(image=_COLOUR, **over):
    """The ordinary Blender material: an image on Base Color, a metallic
    map and a roughness map."""
    over.setdefault('Base_Color', ['tex', 0])
    over.setdefault('Metallic', ['mtex', 0])
    over.setdefault('Roughness', ['rtex', 0])
    return _lone(_principled(**over), image, _MTEX, _RTEX)


# ------------------------------------------------------------------ frames


def _images(sc):
    """This file's maps, beside the demo scene's own checker."""
    rng = np.random.default_rng(256)
    nrm = np.ones((16, 16, 4), np.float32)
    nrm[:, :, :2] = rng.random((16, 16, 2)) * 0.5 + 0.25
    nrm[:, :, 2] = 0.9
    sc.images['r256_normal'] = ImageBuffer(name='r256_normal', pixels=nrm)
    hgt = np.ones((16, 16, 4), np.float32)
    hgt[:, :, :3] = rng.random((16, 16))[:, :, None]
    sc.images['r256_height'] = ImageBuffer(name='r256_height', pixels=hgt)
    col = np.ones((16, 16, 4), np.float32)
    col[:, :, :3] = rng.random((16, 16, 3)) * 0.8 + 0.1
    sc.images['r256_colour'] = ImageBuffer(name='r256_colour', pixels=col)
    # a cut-out: a colour under an alpha that is 0 or 1 (a leaf card)...
    cut = col.copy()
    cut[:, :, 3] = (rng.random((16, 16)) > 0.4).astype(np.float32)
    sc.images['r256_cut'] = ImageBuffer(name='r256_cut', pixels=cut)
    # ...and one whose alpha takes every value (what a Clip Threshold
    # keeps of it still carries an alpha below one into the surface)
    soft = col.copy()
    soft[:, :, 3] = rng.random((16, 16))
    sc.images['r256_soft'] = ImageBuffer(name='r256_soft', pixels=soft)
    # greyscale maps for the scalar sockets: a roughness and a specular
    # that take every value, a metallic that is mostly 0 or 1 with the
    # in-between a filtered edge would give it
    for name, lo, hi in (('r256_rough', 0.08, 0.95), ('r256_spec', 0.0, 1.0)):
        g = np.ones((16, 16, 4), np.float32)
        g[:, :, :3] = (rng.random((16, 16)) * (hi - lo) + lo)[:, :, None]
        sc.images[name] = ImageBuffer(name=name, pixels=g)
    met = rng.random((16, 16))
    met = np.where(met < 0.35, 0.0, np.where(met > 0.65, 1.0, met))
    g = np.ones((16, 16, 4), np.float32)
    g[:, :, :3] = met[:, :, None]
    sc.images['r256_metal'] = ImageBuffer(name='r256_metal', pixels=g)


def _wear(sc, graphs):
    """Put `graphs` (material index -> graph, or (graph, fields)) on the
    scene. The fields are set the way the exporter sets them: Alpha Mode
    and its threshold are Material fields, the alpha evidence (has_alpha)
    an attribute it adds after reading the tree."""
    for mi, g in graphs.items():
        opts = {}
        if isinstance(g, tuple):
            g, opts = g
        mat = Material(name=f'P{mi}', index=sc.materials[mi].index, graph=g)
        for k, v in opts.items():
            setattr(mat, k, v)
        sc.materials[mi] = mat


@contextlib.contextmanager
def _painted(seed=7):
    """The demo mesh under a painted colour layer whose four channels
    vary from vertex to vertex. As built its layer is white at alpha
    one, which no test of an Alpha output can tell from the colour."""
    global _images
    plain = _images

    def painted(sc):
        plain(sc)
        rng = np.random.default_rng(seed)
        sc.mesh.colors = rng.random(
            (sc.mesh.verts.shape[0], 4)).astype(np.float32)
    _images = painted
    try:
        yield
    finally:
        _images = plain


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
    _images(sc)
    _wear(sc, graphs)
    R.clear_caches()
    img = np.asarray(R.render(sc, st), np.float32)
    return img, dict(R.LAST_GPU_VERDICT)


def _pair(graph, **kw):
    """(the CPU device's frame, the driver road's frame, its verdict) for
    `graph` on the Ball -- or on the materials a dict names. A material
    is a graph, or (graph, Material fields)."""
    graphs = graph if isinstance(graph, dict) and 'nodes' not in graph \
        else {1: graph}
    cpu, _v = _render(graphs, 'CPU', **kw)
    with fakedevice.installed():
        gpu, verdict = _render(graphs, 'GPU', **kw)
    return cpu, gpu, verdict


def _traced(graphs, **kw):
    """(the CPU's frame, the plan's own passes run by the simulator, the
    material under each pixel, why not, the plan's atlases) for a
    RAY-TRACED frame. The stand-in driver
    has no twin of the ray kernel, so these frames are proven the way
    test_render proves them: the plan's passes and its ray sweeps through
    gpu.shade.simulate, against render() itself."""
    from ..core import raster
    from ..core.bvh import BVH
    from ..gpu import shade as GSH
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
    st.threads = 1
    st.aa_samples = 1
    st.color_depth = '24'
    st.dither = 'NONE'
    st.output_scale = 'NONE'
    st.raytrace = True
    st.ray_depth = 1
    for k, v in kw.items():
        if not hasattr(st, k):
            raise AttributeError(f'no setting called {k}')
        setattr(st, k, v)
    sc = demo_scene(st, with_texture=True)
    _images(sc)
    _wear(sc, graphs)
    R.clear_caches()
    tex = R.prepare_textures(sc, st)
    cpu = np.asarray(R.render(sc, st), np.float32).copy()
    view, _proj, vp, eye = R.camera_matrices(sc.camera, W, H)
    gb = raster.GBuffer(W, H)
    raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=gb)
    job = R.ShadeJob(sc, st, tex, BVH(sc.mesh.verts, sc.mesh.tris), view,
                     eye, W, H)
    GSH._PLAN_CACHE.clear()
    passes, why, atlases = GSH.plan_frame(job, gb)
    # the material under each pixel (-1 where nothing is)
    mats = np.where(gb.tri >= 0,
                    sc.mesh.mat_index[np.clip(gb.tri, 0, None)], -1)
    if passes is None:
        return cpu, None, mats, why, {}
    img, _hit = GSH.simulate(job, gb, passes, atlases)
    return cpu, img, mats, None, atlases or {}


def _agrees(label, graph, **kw):
    cpu, gpu, v = _pair(graph, **kw)
    d = float(np.abs(gpu - cpu).max())
    check(f'{label}: shades on the driver, the CPU\'s frame',
          v.get('engaged') is True and d <= TOL,
          f'engaged {v.get("engaged")}, {d:.2e} apart'
          + (f' ({str(v.get("why"))[:110]})' if v.get('why') else ''))
    return gpu


def _refuses(label, graph, token, **kw):
    cpu, gpu, v = _pair(graph, **kw)
    why = str(v.get('why') or '')
    check(f'{label}: refused by name', v.get('engaged') is False
          and token in why, why[:170])
    check(f'{label}: ... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))


def _said(graph, **kw):
    """_pair, and what the render printed while the driver's road ran."""
    import contextlib
    import io
    graphs = graph if isinstance(graph, dict) and 'nodes' not in graph \
        else {1: graph}
    cpu, _v = _render(graphs, 'CPU', **kw)
    buf = io.StringIO()
    with fakedevice.installed(), contextlib.redirect_stdout(buf):
        gpu, verdict = _render(graphs, 'GPU', **kw)
    return cpu, gpu, verdict, buf.getvalue()


def _moves(label, one, other, least=0.03):
    d = float(np.abs(np.asarray(one) - np.asarray(other)).max())
    check(f'{label}', d > least, f'{d:.3f}')


# --------------------------------------------------- (N) the Normal socket


def test_n1_a_normal_map_on_a_principled_bsdf_shades_on_the_driver():
    flat = _agrees('no map (the yardstick)', _lone(_principled()))
    bent = _agrees('a Normal Map', _lone(_principled(Normal=['nmap', 0]),
                                         _normal_map(), _NTEX))
    _moves('... and the map is in the driver\'s picture', flat, bent)
    _agrees('a Normal Map at Strength 0.25',
            _lone(_principled(Normal=['nmap', 0]), _normal_map(0.25), _NTEX))
    _agrees('a Normal Map past Strength 1',
            _lone(_principled(Normal=['nmap', 0]), _normal_map(1.6), _NTEX))
    _agrees('an object-space Normal Map',
            _lone(_principled(Normal=['nmap', 0]),
                  _normal_map(space='OBJECT'), _NTEX))
    _agrees('... under an image on Base Color',
            _lone(_principled(Base_Color=['tex', 0], Normal=['nmap', 0]),
                  _normal_map(), _NTEX, _BASE))
    _agrees('... filtered (Linear)',
            _lone(_principled(Normal=['nmap', 0]), _normal_map(),
                  _image('ntex', 'r256_normal', 'Linear')))
    _agrees('... on a metal (Metallic 1, the chain is the highlight)',
            _lone(_principled(Base_Color=['tex', 0], Metallic=1.0,
                              Normal=['nmap', 0]),
                  _normal_map(), _NTEX, _BASE))
    _agrees('... at Metallic 0.4 over a plain colour',
            _lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=0.4,
                              Roughness=0.25, Normal=['nmap', 0]),
                  _normal_map(), _NTEX))
    _agrees('... with the sockets as Blender 3.x spelled them',
            _lone(_principled(old=True, Normal=['nmap', 0]),
                  _normal_map(), _NTEX))
    _agrees('... with shadows off',
            _lone(_principled(Normal=['nmap', 0]), _normal_map(), _NTEX),
            shadows=False)
    _agrees('... with ray-traced shadows',
            _lone(_principled(Normal=['nmap', 0]), _normal_map(), _NTEX),
            shadow_default='RAY')
    _agrees('... under Normal Source: Face (the face normal wins)',
            _lone(_principled(Normal=['nmap', 0]), _normal_map(), _NTEX),
            normal_source='FACE')
    _agrees('... lit at the corners (Shading Rate: Vertex)',
            _lone(_principled(Normal=['nmap', 0]), _normal_map(), _NTEX),
            shading_rate='VERTEX')
    _agrees('... lit per face (Shading Rate: Face)',
            _lone(_principled(Normal=['nmap', 0]), _normal_map(), _NTEX),
            shading_rate='FACE')
    for model in ('PHONG', 'STRAUSS', 'ANISOTROPIC'):
        _agrees(f'... under Force Model {model}',
                _lone(_principled(Normal=['nmap', 0]), _normal_map(), _NTEX),
                force_model=model)
    _agrees('a plain colour wired into Normal (one direction for the '
            'whole surface)',
            _lone(_principled(Normal=['rgb', 0]), _rgb((0.2, 0.3, 0.9, 1.0))))
    _agrees('black wired into Normal (a zero vector is a zero normal on '
            'both devices)',
            _lone(_principled(Normal=['rgb', 0]), _rgb((0.0, 0.0, 0.0, 1.0))))
    _agrees('every material of the scene normal-mapped',
            {0: _lone(_principled(base=(0.6, 0.6, 0.55, 1.0),
                                  Normal=['nmap', 0]),
                      _normal_map(), _NTEX),
             1: _lone(_principled(Base_Color=['tex', 0], Normal=['nmap', 0]),
                      _normal_map(), _NTEX, _BASE),
             2: _lone(_principled(base=(0.2, 0.4, 0.8, 1.0),
                                  Normal=['nmap', 0]),
                      _normal_map(0.5), _NTEX)})


def test_n2_a_bump_on_a_principled_bsdf_shades_on_the_driver():
    flat = _agrees('no map (the yardstick)', _lone(_principled()))
    bent = _agrees('a Bump', _lone(_principled(Normal=['bump', 0]),
                                   _bump(), _HTEX))
    _moves('... and the bump is in the driver\'s picture', flat, bent)
    _agrees('a Bump at Strength 0.3',
            _lone(_principled(Normal=['bump', 0]), _bump(0.3), _HTEX))
    _agrees('a Bump over a Normal Map',
            _lone(_principled(Normal=['bump', 0]),
                  _bump(normal=['nmap', 0]), _HTEX, _normal_map(), _NTEX))
    _agrees('... under an image on Base Color',
            _lone(_principled(Base_Color=['tex', 0], Normal=['bump', 0]),
                  _bump(), _HTEX, _BASE))
    _agrees('... with shadows off',
            _lone(_principled(Normal=['bump', 0]), _bump(), _HTEX),
            shadows=False)
    _agrees('... with ray-traced shadows',
            _lone(_principled(Normal=['bump', 0]), _bump(), _HTEX),
            shadow_default='RAY')


def test_n3_a_bent_principled_surface_in_a_mirror():
    """A reflection ray that lands on the material shades it at the hit,
    where the CPU's Bump is a wire (no pixel to difference) and its
    Normal Map still bends."""
    seen = {}
    for label, extra in (
            ('no map', ()),
            ('a Normal Map', (_normal_map(), _NTEX)),
            ('a Bump', (_bump(), _HTEX))):
        over = {'Normal': [extra[0]['id'], 0]} if extra else {}
        cpu, img, mats, why, atlases = _traced(
            {0: _tree(_mirror()), 1: _lone(_principled(**over), *extra)})
        if not check(f'{label}, in a scene with a ray-traced mirror: the '
                     f'frame plans', img is not None
                     and '__reflect' in atlases, str(why)[:170]):
            continue
        cov = mats >= 0
        d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
        check(f'{label}: ... and it is the CPU\'s frame, the reflection '
              f'included', d <= TOL, f'{d:.2e} apart')
        # the mirror's own pixels: what the rays brought back
        seen[label] = img[mats == 0]
    if len(seen) == 3:
        _moves('the Normal Map is in the mirror\'s pixels (a hit shades '
               'the bent surface)', seen['no map'], seen['a Normal Map'])
        d = float(np.abs(seen['no map'] - seen['a Bump']).max())
        check('the Bump is NOT (at a hit the CPU\'s Bump is a wire, and '
              'so is the driver\'s)', d <= TOL, f'{d:.2e}')


def test_n4_the_normal_stays_fenced_where_the_pass_does_not_bend_it():
    d = P55._diffuse('a')
    p = _principled('p', Normal=['nmap', 0])
    _refuses('a normal-mapped Principled BSDF under a Mix Shader',
             _tree(P55._mix(p, d), p, d, _normal_map(), _NTEX),
             'the graph bends the shading normal outside')
    _refuses('a normal-mapped Diffuse BSDF',
             _tree(dict(d, inputs=d['inputs'] + [
                 _sk('Normal', 'VECTOR', [0, 0, 0], ['nmap', 0])]),
                 _normal_map(), _NTEX),
             'the graph bends the shading normal outside')

    class _Em:
        """What e_bsdf_principled asks of an Emitter, and nothing else:
        no grant, so the node is one the pass reads the colour of."""

        def input(self, node, name, gtype):
            return f'<{name}>'

        def tmp(self, gtype, expr):
            return expr, gtype

    class _Granted(_Em):
        def __init__(self, node, *sockets):
            self.principled_rights = {id(node): frozenset(sockets)}

    def said(em, node):
        try:
            return EM.e_bsdf_principled(em, node, 0)
        except EM.Unsupported as exc:
            return str(exc)

    node = _principled(Normal=['nmap', 0])
    got = said(_Em(), node)
    check('the emitter refuses a linked Normal it was not granted',
          isinstance(got, str) and 'a linked Normal' in got
          and got.startswith('a Principled BSDF with '), str(got))
    check('... and emits the Base Color where the pass bends it',
          said(_Granted(node, 'Normal'), node) == ('<Base Color>', EM.VEC4),
          str(said(_Granted(node, 'Normal'), node)))
    other = _principled(Normal=['nmap', 0])
    got = said(_Granted(other, 'Normal'), node)
    check('the grant is that node\'s alone',
          isinstance(got, str) and 'a linked Normal' in got, str(got))
    check('the rule is read from the graph: a lone Principled BSDF with '
          'a linked Normal',
          GM.principled_rights(_lone(node, _normal_map(), _NTEX))
          == {'Normal'}
          and GM.principled_rights(_lone(_principled())) == set()
          and GM.principled_rights(
              _tree(P55._mix(p, d), p, d, _normal_map(), _NTEX)) is None,
          str(GM.principled_rights(_lone(node, _normal_map(), _NTEX))))


# ------------------------------------------------------ (A) Alpha, cut out


def _cutout(image=_CUT, **over):
    """A Principled BSDF whose Alpha is an image's alpha -- and, unless
    told otherwise, whose Base Color is that image's colour."""
    over.setdefault('Base_Color', ['cut', 0])
    return _lone(_principled(Alpha=['cut', 1], **over), image)


def test_a1_an_alpha_cut_out_shades_on_the_driver():
    solid = _agrees('no Alpha (the yardstick)',
                    _lone(_principled(Base_Color=['cut', 0]), _CUT))
    cut = _agrees('an image\'s alpha on Alpha, Alpha Mode Clip',
                  (_cutout(), _CLIP))
    _moves('... and the holes are in the driver\'s picture', solid, cut)
    _agrees('an alpha of every value, clipped at 0.5 (what is kept '
            'carries its alpha into the surface)', (_cutout(_SOFT), _CLIP))
    _agrees('... clipped at 0.2', (_cutout(_SOFT),
                                   dict(_CLIP, alpha_clip=0.2)))
    _agrees('... clipped at 0.8', (_cutout(_SOFT),
                                   dict(_CLIP, alpha_clip=0.8)))
    _agrees('... filtered (Linear)',
            (_cutout(_image('cut', 'r256_soft', 'Linear')), _CLIP))
    _agrees('... over a plain Base Color',
            (_cutout(_SOFT, Base_Color=(0.8, 0.3, 0.2, 1.0)), _CLIP))
    _agrees('... on a metal (Metallic 1)',
            (_cutout(_SOFT, Metallic=1.0), _CLIP))
    _agrees('... under a Normal Map',
            (_lone(_principled(Base_Color=['cut', 0], Alpha=['cut', 1],
                               Normal=['nmap', 0]),
                   _SOFT, _normal_map(), _NTEX), _CLIP))
    _agrees('... under Force Model STRAUSS (it reads the opacity)',
            (_cutout(_SOFT), _CLIP), force_model='STRAUSS')
    _agrees('... with shadows off', (_cutout(_SOFT), _CLIP), shadows=False)
    _agrees('... with ray-traced shadows', (_cutout(_SOFT), _CLIP),
            shadow_default='RAY')
    _agrees('... under Transparency: A-Buffer', (_cutout(_SOFT), _CLIP),
            transparency='ABUFFER')
    _agrees('... under the global Alpha Threshold',
            (_cutout(_SOFT), _CLIP), alpha_threshold=0.7)
    _agrees('... lit at the corners (Shading Rate: Vertex)',
            (_cutout(_SOFT), _CLIP), shading_rate='VERTEX')
    _agrees('every material of the scene a cut-out',
            {0: (_cutout(), _CLIP), 1: (_cutout(_SOFT), _CLIP),
             2: (_cutout(Base_Color=(0.2, 0.4, 0.8, 1.0)), _CLIP)})
    # a chain that can only say 0 or 1 takes the same road unasked
    gt = {'id': 'gt', 'bl_idname': 'ShaderNodeMath',
          'props': {'operation': 'GREATER_THAN'},
          'inputs': [_sk('Value', 'VALUE', 0.5, ['cut', 1]),
                     _sk('Value', 'VALUE', 0.45)],
          'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
    _agrees('a Greater Than on Alpha under Alpha Mode Blend (binary, '
            'so the clip road takes it)',
            (_lone(_principled(Base_Color=['cut', 0], Alpha=['gt', 0]),
                   _SOFT, gt), _BLEND))


def test_a2_a_constant_alpha_under_clip_is_there_or_absent():
    solid = _agrees('Alpha 1 (the yardstick)', (_lone(_principled()), _CLIP))
    there = _agrees('Alpha 0.7 at Clip Threshold 0.5: there',
                    (_lone(_principled(Alpha=0.7)), _CLIP))
    check('... and solid (the law forces the alpha to 1)',
          float(np.abs(there - solid).max()) <= TOL,
          f'{float(np.abs(there - solid).max()):.2e}')
    gone = _agrees('Alpha 0.3 at Clip Threshold 0.5: absent',
                   (_lone(_principled(Alpha=0.3)), _CLIP))
    _moves('... and the surface is not in the picture', solid, gone)
    _agrees('Alpha 0.7 on a metal at Metallic 0.4 (the ambient share '
            'reads the alpha)',
            (_lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=0.4,
                               Alpha=0.7)), _CLIP))


def test_a3_the_clip_stage_and_the_shading_law_agree():
    """n_principled weighs a TRANSPARENT lobe 1 - alpha and the surface's
    opacity is the complement of that weight: 1 - (1 - a), which is not
    a in float32 below one half. An alpha EQUAL to the Clip Threshold
    was promoted by the clip stage (a >= t) and then zeroed by the
    shading law (1 - (1 - a) < t): on the CPU device, a surface in the
    z-buffer drawn with alpha 0 -- 152 pixels of the Ball at Alpha 0.2,
    Clip Threshold 0.2. The stage now tests the alpha the law will."""
    for a in (0.2, 0.4):
        opts = dict(_CLIP, alpha_clip=a)
        ghost, _v = _render({1: (_lone(_principled(Alpha=a)), opts)}, 'CPU')
        gone, _v = _render({1: (_lone(_principled(Alpha=0.0)), opts)}, 'CPU')
        check(f'Alpha {a} at Clip Threshold {a} on the CPU device: no '
              f'surface the law would zero is left in the z-buffer',
              np.array_equal(ghost, gone),
              f'{int((np.abs(ghost - gone).max(axis=2) > 0).sum())} px')
        _agrees(f'Alpha {a} at Clip Threshold {a}',
                (_lone(_principled(Alpha=a)), opts))
        for mode in ('NONE', 'STIPPLE'):
            one, _v = _render({1: (_lone(_principled(Alpha=a)), opts)},
                              'CPU', transparency=mode)
            two, _v = _render({1: (_lone(_principled(Alpha=0.0)), opts)},
                              'CPU', transparency=mode)
            check(f'... and absent under Transparency {mode} too (there '
                  f'or absent, the same on every road)',
                  np.array_equal(one, two))
    for a in (0.3, 0.6):
        opts = dict(_CLIP, alpha_clip=a)
        solid, _v = _render({1: (_lone(_principled()), opts)}, 'CPU')
        there, _v = _render({1: (_lone(_principled(Alpha=a)), opts)}, 'CPU')
        check(f'Alpha {a} at Clip Threshold {a}: there, as it was',
              np.array_equal(solid, there))
    from ..core.scene import principled_shaded_alpha
    a = np.float32(0.2)
    check('the helper is closure_to_surface\'s arithmetic',
          float(principled_shaded_alpha(a)) == float(
              np.float32(1.0) - (np.float32(1.0) - a))
          and float(principled_shaded_alpha(a)) < float(a)
          and float(principled_shaded_alpha(np.float32(1.7))) == 1.0
          and float(principled_shaded_alpha(np.float32(-0.2))) == 0.0)


def test_a4_an_alpha_under_transparency_none_is_solid():
    _agrees('an image\'s alpha, Alpha Mode Clip, Transparency: None',
            (_cutout(_SOFT), _CLIP), transparency='NONE')
    _agrees('an image\'s alpha, Alpha Mode Blend, Transparency: None',
            (_cutout(_SOFT), _BLEND), transparency='NONE')
    _agrees('Alpha 0.5, Transparency: None',
            (_lone(_principled(Alpha=0.5)), _BLEND), transparency='NONE')
    _agrees('... on a metal at Metallic 0.4',
            (_cutout(_SOFT, Metallic=0.4), _BLEND), transparency='NONE')
    _agrees('... under Force Model STRAUSS',
            (_cutout(_SOFT), _BLEND), transparency='NONE',
            force_model='STRAUSS')


def _blends(label, mat, **kw):
    """`mat` is flagged see-through and off the clip road: its surface is
    transparent layers. The layers shade on the driver (the routing
    record says so, and nothing was refused) and the frame is the
    CPU's. Returns the driver road's frame."""
    cpu, gpu, v, said = _said(mat, **kw)
    route = dict(R.LAST_ROUTING)
    lines = [ln for ln in said.splitlines()
             if 'transparent layers on the CPU' in ln]
    d = float(np.abs(gpu - cpu).max())
    check(f'{label}: its layers shade on the driver, the CPU\'s frame',
          route.get('gpu_ranks', 0) >= 1 and 'refused' not in route
          and not lines and d <= TOL,
          f'{route.get("gpu_ranks", 0)} layer(s) on the driver, {d:.2e} '
          f'apart' + (f' ({lines[0][:150]})' if lines else ''))
    return gpu


def test_a5_a_blended_alpha_rides_the_layer_road():
    """Alpha Mode Blend (or Hashed, or anything but Clip) on a material
    the exporter flagged see-through: its triangles are transparent
    layers, shaded by the layer pass -- which emits the alpha chain, the
    road a master shader's Opacity rides -- and blended by the layer
    compositor."""
    solid, _v = _render({1: _lone(_principled())}, 'CPU')
    half = _blends('Alpha 0.5, Alpha Mode Blend',
                   (_lone(_principled(Alpha=0.5)), _BLEND))
    _moves('... and the surface is see-through in the driver\'s picture',
           solid, half)
    soft = _blends('an image\'s alpha, Alpha Mode Blend',
                   (_cutout(_SOFT), _BLEND))
    cut, _v = _render({1: (_cutout(_SOFT), _CLIP)}, 'CPU')
    _moves('... a soft edge, not the cut-out\'s', cut, soft, least=0.01)
    _blends('... filtered (Linear)',
            (_cutout(_image('cut', 'r256_soft', 'Linear')), _BLEND))
    _blends('... under Transparency: A-Buffer', (_cutout(_SOFT), _BLEND),
            transparency='ABUFFER')
    _blends('... under the global Alpha Threshold', (_cutout(_SOFT), _BLEND),
            alpha_threshold=0.3)
    _blends('... over a plain Base Color',
            (_cutout(_SOFT, Base_Color=(0.8, 0.3, 0.2, 1.0)), _BLEND))
    _blends('... at Metallic 0.4 (the ambient share reads the alpha)',
            (_cutout(_SOFT, Metallic=0.4), _BLEND))
    _blends('... on a metal (Metallic 1)',
            (_cutout(_SOFT, Metallic=1.0), _BLEND))
    _blends('... under a Normal Map',
            (_lone(_principled(Base_Color=['cut', 0], Alpha=['cut', 1],
                               Normal=['nmap', 0]),
                   _SOFT, _normal_map(), _NTEX), _BLEND))
    _blends('... under Force Model STRAUSS (it reads the opacity)',
            (_cutout(_SOFT), _BLEND), force_model='STRAUSS')
    _blends('... with shadows off', (_cutout(_SOFT), _BLEND), shadows=False)
    _blends('... with ray-traced shadows', (_cutout(_SOFT), _BLEND),
            shadow_default='RAY')
    _blends('two blended materials over an opaque one',
            {0: _lone(_principled(base=(0.6, 0.6, 0.55, 1.0))),
             1: (_cutout(_SOFT), _BLEND),
             2: (_lone(_principled(base=(0.2, 0.4, 0.8, 1.0), Alpha=0.6)),
                 _BLEND)})


def test_a5b_the_alpha_fences_that_remain():
    blend = 'a Principled BSDF with an Alpha the opaque pass would have ' \
            'to blend'
    # a hand-built material nobody flagged stays in the opaque pass,
    # where an alpha below one cannot be drawn: refused whole, from the
    # node's sockets (an image that reads 1 at the sixteen probed
    # fragments is still an alpha everywhere else)
    _refuses('Alpha 0.5 on a material not flagged see-through',
             _lone(_principled(Alpha=0.5)), blend)
    _refuses('an image\'s alpha on a material not flagged see-through',
             _cutout(_SOFT), blend)
    _refuses('... Alpha Mode Clip without the flag (its alpha is never '
             'promoted)', (_cutout(_SOFT), {'alpha_mode': 'CLIP'}), blend)
    _refuses('a linked Alpha under Screen Door (a keep/drop cliff)',
             (_cutout(_SOFT), _BLEND), 'a per-pixel Alpha under Screen '
             'Door', transparency='STIPPLE')
    # the PS2 two-pass mode: the opaque half is promoted and shades on
    # the driver; the blend half's keep/drop against the threshold is a
    # cliff between devices, the layer loop's own fence
    two = dict(_BLEND, alpha_mode='CLIP_BLEND', alpha_clip=0.5)
    cpu, gpu, v, said = _said((_cutout(_SOFT), two))
    lines = [ln for ln in said.splitlines()
             if 'transparent layers on the CPU' in ln]
    check('an image\'s alpha under Alpha Mode Clip+Blend: the blend half '
          'is refused by name', len(lines) == 1
          and 'Clip+Blend with a per-pixel alpha' in lines[0],
          (lines or [said[-200:]])[0][:220])
    dd = float(np.abs(gpu - cpu).max())
    check('... the opaque half shades on the driver, the CPU\'s frame',
          v.get('engaged') is True and dd <= TOL,
          f'engaged {v.get("engaged")}, {dd:.2e} apart')
    # ...and a Principled BSDF that is a LEAF of a blend keeps the
    # emitter's own fence: the pass carries the alpha of the lone node
    d = P55._diffuse('a')
    p = _principled('p', Alpha=['cut', 1])
    _refuses('an image\'s alpha on a Principled BSDF under a Mix Shader '
             '(Transparency: None: the probe sees the opacity vary, and '
             'only the lone node carries one per pixel)',
             _tree(P55._mix(p, d), p, d, _SOFT),
             'opacity varies across the frame', transparency='NONE')
    p = _principled('p', Alpha=0.5)
    cpu, gpu, v, said = _said((_tree(P55._mix(p, d), p, d), _BLEND))
    lines = [ln for ln in said.splitlines()
             if 'transparent layers on the CPU' in ln]
    check('Alpha 0.5 on a Principled BSDF under a Mix Shader, flagged '
          'see-through: its layers are refused by the emitter',
          len(lines) == 1 and 'a Principled BSDF with Alpha' in lines[0],
          (lines or [said[-200:]])[0][:220])
    dd = float(np.abs(gpu - cpu).max())
    check('... and the frame is the CPU\'s', dd <= TOL, f'{dd:.2e} apart')

    class _Em:
        def input(self, node, name, gtype):
            return f'<{name}>'

        def tmp(self, gtype, expr):
            return expr, gtype

    def said_em(node, *rights):
        em = _Em()
        if rights:
            em.principled_rights = {id(node): frozenset(rights)}
        try:
            return EM.e_bsdf_principled(em, node, 0)
        except EM.Unsupported as exc:
            return str(exc)

    for label, node in (('a linked Alpha', _principled(Alpha=['cut', 1])),
                        ('Alpha 0.5', _principled(Alpha=0.5))):
        got = said_em(node)
        check(f'the emitter refuses {label} it was not granted',
              isinstance(got, str) and 'Alpha (linked or below 1)' in got,
              str(got))
        check(f'... and emits the Base Color where the pass carries {label}',
              said_em(node, 'Alpha') == ('<Base Color>', EM.VEC4),
              str(said_em(node, 'Alpha')))


def test_a6_the_clip_memo_knows_the_global_alpha_threshold():
    """The alpha-tested raster of a cut-out is memoised, so an idle
    viewport refine replays it. Its key did not carry the global Alpha
    Threshold, which that raster applies before the material's own: a
    frame rendered after the dial moved replayed the old visibility, and
    the shading law -- which reads the new setting -- zeroed surfaces the
    replay had left in the z-buffer. On the CPU device, before any
    driver: found here because the driver's road disagreed with it."""
    mat = {1: (_cutout(_SOFT), _CLIP)}
    R._CLIP_CACHE.clear()
    fresh, _v = _render(mat, 'CPU', alpha_threshold=0.7)
    R._CLIP_CACHE.clear()
    before, _v = _render(mat, 'CPU')
    after, _v = _render(mat, 'CPU', alpha_threshold=0.7)
    check('a frame at Alpha Threshold 0.7 after one at 0 is the frame a '
          'fresh session renders', np.array_equal(fresh, after),
          f'{int((np.abs(fresh - after).max(axis=2) > 0).sum())} px differ')
    _moves('... and the threshold is in the picture', before, after)
    back, _v = _render(mat, 'CPU')
    check('... and back at 0 it is the first frame again',
          np.array_equal(before, back))


def test_a7_a_constant_alpha_under_screen_door_and_under_rays():
    _agrees('Alpha 0.5 under Screen Door (one opacity, one stipple)',
            (_lone(_principled(Alpha=0.5)), _BLEND), transparency='STIPPLE')
    _agrees('... on a metal at Metallic 0.4',
            (_lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=0.4,
                               Alpha=0.5)), _BLEND), transparency='STIPPLE')
    # ray tracing refracts through every shaded point whose opacity is
    # below one, in every Transparency mode: a constant Alpha is one lerp
    # for the whole material, which the ray plan carries
    cpu, img, mats, why, atlases = _traced(
        {1: _lone(_principled(Alpha=0.5))}, transparency='NONE')
    if check('Alpha 0.5 under ray-traced refraction: the frame plans, the '
             'material among the refractive', img is not None
             and 1 in (atlases.get('__reflect') or {}).get('refractive', ()),
             str(why)[:170]):
        cov = mats >= 0
        d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
        check('... and it is the CPU\'s frame, the refraction included',
              d <= TOL, f'{d:.2e} apart')
    # a per-pixel Alpha is a per-pixel lerp, which the plan does not
    # carry: by name, for this node and for the master shader's Opacity
    # (which drew another picture before this round)
    cpu, img, mats, why, atlases = _traced({1: _cutout(_SOFT)},
                                           transparency='NONE')
    check('an image\'s alpha under ray-traced refraction: refused by name',
          img is None and 'refracts through a per-pixel Alpha' in str(why),
          str(why)[:170])
    cpu, img, mats, why, atlases = _traced(
        {1: _lone(_principled(Base_Color=['tex', 0], Alpha=0.5), _BASE)},
        transparency='NONE')
    check('a textured Base Color under a refracting Alpha 0.5: refused by '
          'name (the tint would vary per pixel)',
          img is None and 'tints its refraction by a base colour that '
          'varies per pixel' in str(why), str(why)[:170])
    cpu, img, mats, why, atlases = _traced(
        {0: _tree(_mirror()), 1: _cutout(_SOFT)}, transparency='NONE',
        ray_refraction=False)
    if check('... with Refraction off the alpha is inert: the frame '
             'plans', img is not None, str(why)[:170]):
        cov = mats >= 0
        d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
        check('... and it is the CPU\'s frame', d <= TOL, f'{d:.2e} apart')


def _master_opacity(link):
    node = P55._master('m')
    for sk in node['inputs']:
        if sk['name'] == 'Opacity':
            sk['link'] = list(link)
    return node


def test_a8_a_master_opacity_map_under_ray_traced_refraction():
    """Found while wiring the Alpha: the CPU refracts wherever a shaded
    point's opacity is below one and lerps by that point's own opacity;
    the ray plan lerps by one opacity per material, read from the bake,
    where a per-pixel Opacity is not -- so the plan traced no refraction
    at all. A master shader with an image on Opacity drew 1.5 off the
    CPU's frame on every pixel of the object under Transparency: None.
    Refused by name now."""
    gt = {'id': 'gt', 'bl_idname': 'ShaderNodeMath',
          'props': {'operation': 'GREATER_THAN'},
          'inputs': [_sk('Value', 'VALUE', 0.5, ['cut', 1]),
                     _sk('Value', 'VALUE', 0.5)],
          'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
    for label, graph in (
            ('an image\'s alpha on a master shader\'s Opacity',
             _lone(_master_opacity(['cut', 1]), _SOFT)),
            ('a Greater Than on a master shader\'s Opacity',
             _lone(_master_opacity(['gt', 0]), _SOFT, gt))):
        cpu, img, mats, why, atlases = _traced({1: graph},
                                               transparency='NONE')
        check(f'{label}, ray-traced refraction, Transparency: None: '
              f'refused by name', img is None
              and 'refracts through a per-pixel Opacity' in str(why),
              str(why)[:170])
        cpu, img, mats, why, atlases = _traced(
            {1: graph}, transparency='NONE', ray_refraction=False)
        if check(f'{label}, Refraction off: the frame plans',
                 img is not None, str(why)[:170]):
            cov = mats >= 0
            d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
            check('... and it is the CPU\'s frame', d <= TOL,
                  f'{d:.2e} apart')


def _layered(graphs, **kw):
    """(the CPU's frame, the frame whose transparent layers the layer
    passes shaded -- run by the simulator -- what the layer road said,
    its routing record) for a frame under Transparency: Sorted. The
    stand-in driver has no twin of the ray kernel; this is the road
    test_render proves ray-traced layers by: gpu.shade.simulate_fragments
    in the driver's place, its ray sweeps included."""
    from ..gpu import shade as GSH
    out = []
    for device_name in ('CPU', 'GPU'):
        st = RenderSettings()
        st.resolution_x, st.resolution_y = W, H
        st.threads = 1
        st.aa_samples = 1
        st.transparency = 'SORTED'
        for k, v in kw.items():
            if not hasattr(st, k):
                raise AttributeError(f'no setting called {k}')
            setattr(st, k, v)
        st.render_device = device_name
        if device_name == 'GPU':
            st.gpu_shading = True
            st.gpu_raster = False
            st.gpu_post = False
            st.layer_gpu_min_frac = 0.0
        sc = demo_scene(st, with_texture=True)
        _images(sc)
        _wear(sc, graphs)
        R.clear_caches()
        whys = []

        def stub(job, gbuf, tri, bary, px, py, rank):
            got, why = GSH.simulate_fragments(job, gbuf, tri, bary, px, py,
                                              rank)
            whys.append(why)
            return got, why

        real = GSH.shade_fragments_frame
        if device_name == 'GPU':
            GSH.shade_fragments_frame = stub
        try:
            out.append(np.asarray(R.render(sc, st), np.float32))
        finally:
            GSH.shade_fragments_frame = real
    return out[0], out[1], whys, dict(R.LAST_ROUTING)


def test_a9_blended_layers_under_ray_tracing():
    for label, graphs, kw in (
            ('Alpha 0.5, Alpha Mode Blend, refracting',
             {1: (_lone(_principled(Alpha=0.5)), _BLEND)}, {}),
            ('... at ray depth 2',
             {1: (_lone(_principled(Alpha=0.5)), _BLEND)},
             {'ray_depth': 2}),
            ('... over a ray-traced mirror',
             {0: _tree(_mirror()),
              1: (_lone(_principled(Alpha=0.5)), _BLEND)}, {}),
            ('an image\'s alpha, Alpha Mode Blend, over a ray-traced '
             'mirror with Refraction off',
             {0: _tree(_mirror()), 1: (_cutout(_SOFT), _BLEND)},
             {'ray_refraction': False})):
        opts = dict(raytrace=True, ray_depth=1)
        opts.update(kw)
        cpu, gpu, whys, route = _layered(graphs, **opts)
        d = float(np.abs(gpu - cpu).max())
        check(f'{label}: the layer passes shade it, the CPU\'s frame',
              whys == [None] and 'refused' not in route and d <= TOL,
              f'{d:.2e} apart, {whys}')
    cpu, gpu, whys, route = _layered(
        {1: (_cutout(_SOFT), _BLEND)}, raytrace=True, ray_depth=1)
    check('an image\'s alpha, Alpha Mode Blend, refracting: its layers are '
          'refused by name (a per-pixel lerp)', len(whys) == 1
          and 'refracts through a per-pixel Alpha' in str(whys[0])
          and 'refused' in route, str(whys)[:200])
    check('... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))


# ---------------------------------- (S) Roughness, Metallic, Specular


def test_s1_a_roughness_map_shades_on_the_driver():
    flat = _agrees('Roughness 0.5 (the yardstick)', _lone(_principled()))
    rough = _agrees('an image on Roughness',
                    _lone(_principled(Roughness=['rtex', 0]), _RTEX))
    _moves('... and the map is in the driver\'s picture', flat, rough,
           least=0.01)
    _agrees('... filtered (Linear)',
            _lone(_principled(Roughness=['rtex', 0]),
                  _image('rtex', 'r256_rough', 'Linear')))
    _agrees('an image\'s Alpha output on Roughness (a number, not a colour)',
            _lone(_principled(Roughness=['cut', 1]), _SOFT))
    _agrees('a Value node on Roughness',
            _lone(_principled(Roughness=['val', 0]), _value(0.35)))
    _agrees('a Math node on Roughness (the map times 1.6: past 1 in '
            'places, where the fold clips it)',
            _lone(_principled(Roughness=['math', 0]),
                  _math('MULTIPLY', ['rtex', 0], 1.6), _RTEX))
    _agrees('... under an image on Base Color',
            _lone(_principled(Base_Color=['tex', 0], Roughness=['rtex', 0]),
                  _COLOUR, _RTEX))
    _agrees('... on a metal (Metallic 1 over an image)',
            _lone(_principled(Base_Color=['tex', 0], Metallic=1.0,
                              Roughness=['rtex', 0]), _COLOUR, _RTEX))
    _agrees('... at Metallic 0.4 over a plain colour',
            _lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=0.4,
                              Roughness=['rtex', 0]), _RTEX))
    _agrees('... with the sockets as Blender 3.x spelled them',
            _lone(_principled(old=True, Roughness=['rtex', 0]), _RTEX))
    _agrees('... with shadows off',
            _lone(_principled(Roughness=['rtex', 0]), _RTEX), shadows=False)
    _agrees('... with ray-traced shadows',
            _lone(_principled(Roughness=['rtex', 0]), _RTEX),
            shadow_default='RAY')
    _agrees('... lit at the corners (Shading Rate: Vertex)',
            _lone(_principled(Roughness=['rtex', 0]), _RTEX),
            shading_rate='VERTEX')
    for model in ('PHONG', 'BLINN', 'COOK_TORRANCE', 'WARD', 'ANISOTROPIC'):
        _agrees(f'... under Force Model {model}',
                _lone(_principled(Roughness=['rtex', 0]), _RTEX),
                force_model=model)


def test_s2_a_metallic_map_shades_on_the_driver():
    flat = _agrees('Metallic 0 over a plain colour (the yardstick)',
                   _lone(_principled(base=(0.9, 0.6, 0.2, 1.0))))
    metal = _agrees('an image on Metallic',
                    _lone(_principled(base=(0.9, 0.6, 0.2, 1.0),
                                      Metallic=['mtex', 0]), _MTEX))
    _moves('... and the map is in the driver\'s picture', flat, metal)
    _agrees('... filtered (Linear: every value between 0 and 1)',
            _lone(_principled(base=(0.9, 0.6, 0.2, 1.0),
                              Metallic=['mtex', 0]),
                  _image('mtex', 'r256_metal', 'Linear')))
    both = _agrees('... under an image on Base Color (the highlight\'s '
                   'colour follows the texture where the metal is)',
                   _lone(_principled(Base_Color=['tex', 0],
                                     Metallic=['mtex', 0]), _COLOUR, _MTEX))
    plain = _agrees('the same image on Base Color at Metallic 0',
                    _lone(_principled(Base_Color=['tex', 0]), _COLOUR))
    _moves('... and that is in the driver\'s picture', plain, both)
    _agrees('a Value node on Metallic over an image',
            _lone(_principled(Base_Color=['tex', 0], Metallic=['val', 0]),
                  _COLOUR, _value(0.4)))
    _agrees('a Math node on Metallic (the map times 1.6 less 0.3: below 0 '
            'and past 1 in places, which nothing clamps on the CPU)',
            _lone(_principled(Base_Color=['tex', 0], Metallic=['sub', 0]),
                  _COLOUR, _MTEX, _math('MULTIPLY', ['mtex', 0], 1.6),
                  _math('SUBTRACT', ['math', 0], 0.3, nid='sub')))
    _agrees('... with shadows off',
            _lone(_principled(Base_Color=['tex', 0], Metallic=['mtex', 0]),
                  _COLOUR, _MTEX), shadows=False)
    _agrees('... with ray-traced shadows',
            _lone(_principled(Base_Color=['tex', 0], Metallic=['mtex', 0]),
                  _COLOUR, _MTEX), shadow_default='RAY')
    for rate in ('VERTEX', 'FACE'):
        _agrees(f'... lit at Shading Rate: {rate.title()} (no diffuse '
                f'where the metal is: the albedo there is white)',
                _lone(_principled(Base_Color=['tex', 0],
                                  Metallic=['mtex', 0]), _COLOUR, _MTEX),
                shading_rate=rate)
    for model in ('STRAUSS', 'METAL', 'COOK_TORRANCE'):
        _agrees(f'... under Force Model {model}',
                _lone(_principled(Base_Color=['tex', 0],
                                  Metallic=['mtex', 0]), _COLOUR, _MTEX),
                force_model=model)


def test_s3_a_specular_map_shades_on_the_driver():
    flat = _agrees('Specular 0.5 (the yardstick)',
                   _lone(_principled(Roughness=0.2)))
    spec = _agrees('an image on Specular IOR Level (0 in places: no '
                   'glossy lobe there at all)',
                   _lone(_principled(Roughness=0.2,
                                     Specular_IOR_Level=['stex', 0]), _STEX))
    _moves('... and the map is in the driver\'s picture', flat, spec,
           least=0.01)
    _agrees('... on the socket Blender 3.x called Specular',
            _lone(_principled(old=True, Roughness=0.2,
                              Specular_IOR_Level=['stex', 0]), _STEX))
    _agrees('a Math node on Specular (the map times 2: past 1)',
            _lone(_principled(Roughness=0.2, Specular_IOR_Level=['math', 0]),
                  _STEX, _math('MULTIPLY', ['stex', 0], 2.0)))
    _agrees('... beside a metallic map (the glossy lobe weighs the larger '
            'of the two)',
            _lone(_principled(Base_Color=['tex', 0], Metallic=['mtex', 0],
                              Specular_IOR_Level=['stex', 0]),
                  _COLOUR, _MTEX, _STEX))
    _agrees('... with shadows off',
            _lone(_principled(Roughness=0.2,
                              Specular_IOR_Level=['stex', 0]), _STEX),
            shadows=False)
    _agrees('... lit at the corners (Shading Rate: Vertex)',
            _lone(_principled(Roughness=0.2,
                              Specular_IOR_Level=['stex', 0]), _STEX),
            shading_rate='VERTEX')


def test_s4_the_two_metallic_fences_of_r255_are_lifted():
    """R255 refused a linked Base Color under a Metallic strictly between
    0 and 1 (the highlight would follow the texture as well, and the
    pass carried one chain) and a Metallic outside 0 to 1 (the
    highlight's colour leaves the Base Color). The lobes block writes
    the highlight's colour per pixel, so both shade."""
    half = _agrees('an image on Base Color under Metallic 0.5',
                   _lone(_principled(Base_Color=['tex', 0], Metallic=0.5),
                         _COLOUR))
    none = _agrees('... and under Metallic 0',
                   _lone(_principled(Base_Color=['tex', 0]), _COLOUR))
    _moves('the metal is in the driver\'s picture', none, half)
    for m in (0.02, 0.25, 0.75, 0.98):
        _agrees(f'an image on Base Color under Metallic {m}',
                _lone(_principled(Base_Color=['tex', 0], Metallic=m),
                      _COLOUR))
    for m in (1.5, 2.0, -0.3):
        _agrees(f'Metallic {m} over a plain colour',
                _lone(_principled(base=(0.9, 0.6, 0.2, 1.0), Metallic=m)))
        _agrees(f'Metallic {m} over an image',
                _lone(_principled(Base_Color=['tex', 0], Metallic=m),
                      _COLOUR))
    _agrees('Metallic 0.5 over an image, lit at the corners',
            _lone(_principled(Base_Color=['tex', 0], Metallic=0.5),
                  _COLOUR), shading_rate='VERTEX')
    _agrees('Metallic 1.5 over an image, with shadows off',
            _lone(_principled(Base_Color=['tex', 0], Metallic=1.5),
                  _COLOUR), shadows=False)


def test_s5_the_ordinary_material_shades_on_the_driver():
    """Base colour texture, metallic map, roughness map, normal map --
    the material this round is for."""
    plain = _agrees('an image on Base Color alone (the yardstick)',
                    _lone(_principled(Base_Color=['tex', 0]), _COLOUR))
    pbr = _agrees('Base Color, Metallic and Roughness maps', _pbr())
    _moves('... and the maps are in the driver\'s picture', plain, pbr)
    full = _agrees('... and a Normal Map',
                   _lone(_principled(Base_Color=['tex', 0],
                                     Metallic=['mtex', 0],
                                     Roughness=['rtex', 0],
                                     Normal=['nmap', 0]),
                         _COLOUR, _MTEX, _RTEX, _normal_map(), _NTEX))
    _moves('... which is in the picture too', pbr, full)

    def whole(**over):
        return _lone(_principled(Base_Color=['tex', 0], Metallic=['mtex', 0],
                                 Roughness=['rtex', 0],
                                 Specular_IOR_Level=['stex', 0],
                                 Normal=['nmap', 0], **over),
                     _COLOUR, _MTEX, _RTEX, _STEX, _normal_map(), _NTEX)

    _agrees('... and a Specular map (every socket this round wires)',
            whole())
    _agrees('... with shadows off', whole(), shadows=False)
    _agrees('... with ray-traced shadows', whole(), shadow_default='RAY')
    _agrees('... under Normal Source: Face', whole(), normal_source='FACE')
    _agrees('... lit at the corners (Shading Rate: Vertex)', whole(),
            shading_rate='VERTEX')
    _agrees('... lit per face (Shading Rate: Face)', whole(),
            shading_rate='FACE')
    _agrees('... under Transparency: None', whole(), transparency='NONE')
    _agrees('... under Transparency: A-Buffer', whole(),
            transparency='ABUFFER')
    _agrees('... under Screen Door', whole(), transparency='STIPPLE')
    for model in ('PHONG', 'STRAUSS', 'TOON', 'GOURAUD', 'PS1_MODULATE'):
        _agrees(f'... under Force Model {model}', whole(), force_model=model)
    _agrees('... with a Bump for the Normal',
            _lone(_principled(Base_Color=['tex', 0], Metallic=['mtex', 0],
                              Roughness=['rtex', 0], Normal=['bump', 0]),
                  _COLOUR, _MTEX, _RTEX, _bump(), _HTEX))
    _agrees('every material of the scene such a material',
            {0: _pbr(Base_Color=(0.6, 0.6, 0.55, 1.0)),
             1: whole(),
             2: _lone(_principled(Base_Color=['tex', 0],
                                  Metallic=['mtex', 0],
                                  Roughness=['rtex', 0],
                                  Normal=['nmap', 0]),
                      _BASE, _MTEX, _RTEX, _normal_map(0.5), _NTEX)})


def test_s6_the_maps_beside_an_alpha():
    cut = _agrees('a cut-out (the yardstick)', (_cutout(_SOFT), _CLIP))
    maps = _agrees('a cut-out with Metallic and Roughness maps',
                   (_lone(_principled(Base_Color=['cut', 0],
                                      Alpha=['cut', 1],
                                      Metallic=['mtex', 0],
                                      Roughness=['rtex', 0]),
                          _SOFT, _MTEX, _RTEX), _CLIP))
    _moves('... and the maps are in the driver\'s picture', cut, maps)
    _agrees('a cut-out at Metallic 0.4 (the ambient level reads the '
            'alpha per pixel)', (_cutout(_SOFT, Metallic=0.4), _CLIP))
    _agrees('... under Transparency: None',
            (_cutout(_SOFT, Metallic=0.4), _BLEND), transparency='NONE')
    _agrees('Alpha 0.7 under Clip with a Roughness map',
            (_lone(_principled(Alpha=0.7, Roughness=['rtex', 0]), _RTEX),
             _CLIP))
    _agrees('Alpha 0.5 under Screen Door with a Metallic map',
            (_lone(_principled(Alpha=0.5, Metallic=['mtex', 0]), _MTEX),
             _BLEND), transparency='STIPPLE')
    _blends('a blended alpha with Metallic and Roughness maps',
            (_lone(_principled(Base_Color=['cut', 0], Alpha=['cut', 1],
                               Metallic=['mtex', 0], Roughness=['rtex', 0]),
                   _SOFT, _MTEX, _RTEX), _BLEND))
    # a material flagged see-through for another reason (the Material's
    # own opacity): its layers carry the maps too
    _blends('the maps on a transparent layer (Material opacity 0.5)',
            (_pbr(), {'opacity': 0.5}))
    _blends('... with a Normal Map',
            (_lone(_principled(Base_Color=['tex', 0], Metallic=['mtex', 0],
                               Roughness=['rtex', 0], Normal=['nmap', 0]),
                   _COLOUR, _MTEX, _RTEX, _normal_map(), _NTEX),
             {'opacity': 0.5}))


def test_s7_the_maps_under_ray_tracing():
    for label, graphs, kw in (
            ('the maps seen in a ray-traced mirror',
             {0: _tree(_mirror()), 1: _pbr()}, {}),
            ('... at ray depth 2',
             {0: _tree(_mirror()), 1: _pbr()}, {'ray_depth': 2}),
            ('a Roughness map under a refracting Alpha 0.5',
             {1: _lone(_principled(Alpha=0.5, Roughness=['rtex', 0]),
                       _RTEX)}, {'transparency': 'NONE'})):
        cpu, img, mats, why, atlases = _traced(graphs, **kw)
        if not check(f'{label}: the frame plans', img is not None
                     and '__reflect' in atlases, str(why)[:170]):
            continue
        cov = mats >= 0
        d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
        check(f'{label}: ... and it is the CPU\'s frame', d <= TOL,
              f'{d:.2e} apart')
    cpu, img, mats, why, atlases = _traced(
        {1: _lone(_principled(Alpha=0.5, Metallic=['mtex', 0]), _MTEX)},
        transparency='NONE')
    check('a Metallic map under a refracting Alpha 0.5: refused by name '
          '(the diffuse the refraction is tinted by varies per pixel)',
          img is None and 'tints its refraction by a base colour that '
          'varies per pixel' in str(why), str(why)[:170])


def test_s8_the_fences_that_remain():
    _refuses('a vector output wired into Roughness',
             _lone(_principled(Roughness=['nmap', 0]), _normal_map(), _NTEX),
             'a Principled BSDF with a vector output wired into Roughness')
    _refuses('a vector output wired into Metallic',
             _lone(_principled(Metallic=['nmap', 0]), _normal_map(), _NTEX),
             'a Principled BSDF with a vector output wired into Metallic')
    _refuses('a vector output wired into Specular IOR Level',
             _lone(_principled(Specular_IOR_Level=['nmap', 0]),
                   _normal_map(), _NTEX),
             'a Principled BSDF with a vector output wired into Specular '
             'IOR Level')
    # ...and into Alpha, on each road an alpha takes: the cut-out's pass,
    # the solid pass of Transparency: None, the layer pass
    vec_alpha = _lone(_principled(Alpha=['nmap', 0]), _normal_map(), _NTEX)
    _refuses('a vector output wired into Alpha, on a cut-out',
             (vec_alpha, _CLIP),
             'a Principled BSDF with a vector output wired into Alpha')
    _refuses('... under Transparency: None', vec_alpha,
             'a Principled BSDF with a vector output wired into Alpha',
             transparency='NONE')
    cpu, gpu, v, said = _said((vec_alpha, _BLEND))
    lines = [ln for ln in said.splitlines()
             if 'transparent layers on the CPU' in ln]
    check('... under Alpha Mode Blend: its layers are refused by name',
          bool(lines) and 'a vector output wired into Alpha' in lines[0],
          (lines or [said[-200:]])[0][:200])
    check('... and the frame is the CPU\'s',
          float(np.abs(gpu - cpu).max()) <= TOL,
          f'{float(np.abs(gpu - cpu).max()):.2e} apart')
    _refuses('a linked Anisotropic',
             _lone(_principled(Anisotropic=['val', 0]), _value(0.4)),
             'a Principled BSDF with a linked Anisotropic')
    _refuses('Transmission beside the maps',
             _pbr(Transmission_Weight=0.5), 'GLASS')
    _refuses('the maps under Force Model DS_FIXED (its shininess table is '
             'one row per material)', _pbr(),
             'the DS shininess table is one row per material',
             force_model='DS_FIXED')
    # a leaf of a blend is never handed a right: every fence stands
    d = P55._diffuse('a')
    for sock in ('Roughness', 'Metallic'):
        p = _principled('p', **{sock: ['rtex', 0]})
        cpu, gpu, v = _pair(_tree(P55._mix(p, d), p, d, _RTEX))
        check(f'a {sock} map on a Principled BSDF under a Mix Shader: '
              f'refused by name', v.get('engaged') is False
              and str(v.get('why')), str(v.get('why'))[:170])
        check('... and the frame is the CPU\'s, bit for bit',
              np.array_equal(cpu, gpu))

    class _Em:
        def input(self, node, name, gtype):
            return f'<{name}>'

        def tmp(self, gtype, expr):
            return expr, gtype

    # an output the graph declares a NUMBER for which the emitter hands
    # a colour (one that does not tell its outputs apart, as the Color
    # Attribute node's did until this round: test_s9b): the cast would
    # read a luminance where the evaluator reads the output's own value
    odd = dict(_PAINT, outputs=[{'name': 'Color', 'type': 'VALUE'}])
    _refuses('a number output the pass would read as a colour, wired '
             'into Metallic', _lone(_principled(Metallic=['vc', 0]), odd),
             'a Principled BSDF with a number output the pass would read '
             'as a colour wired into Metallic')

    def said(node, *rights):
        em = _Em()
        em.principled_rights = {id(node): frozenset(rights)} if rights \
            else {}
        try:
            return EM.e_bsdf_principled(em, node, 0)
        except EM.Unsupported as exc:
            return str(exc)

    for sock, text in (('Metallic', 'a linked Metallic'),
                       ('Roughness', 'a linked Roughness'),
                       ('Specular_IOR_Level', 'a linked Specular IOR Level')):
        node = _principled(**{sock: ['val', 0]})
        check(f'the emitter refuses {text} it was not granted',
              text in str(said(node)), str(said(node)))
        right = sock.replace('_', ' ')
        check(f'... and emits the Base Color where the pass carries it',
              said(node, 'lobes', right) == ('<Base Color>', EM.VEC4),
              str(said(node, 'lobes', right)))
        check('... one right does not open another socket',
              text in str(said(node, 'Normal', 'Alpha', 'Emission')),
              str(said(node, 'Normal', 'Alpha', 'Emission')))
    node = _principled(Base_Color=['tex', 0], Metallic=0.5)
    check('a linked Base Color under Metallic 0.5: refused without the '
          'lobes right, emitted with it',
          'a linked Base Color under Metallic between 0 and 1'
          in str(said(node))
          and said(node, 'lobes') == ('<Base Color>', EM.VEC4),
          str(said(node)))
    node = _principled(Metallic=1.5)
    check('a Metallic past 1: refused without the lobes right, emitted '
          'with it', 'Metallic outside 0 to 1' in str(said(node))
          and said(node, 'lobes') == ('<Base Color>', EM.VEC4),
          str(said(node)))
    node = _principled(Anisotropic=['val', 0])
    check('a linked Anisotropic is refused whatever the pass carries',
          'a linked Anisotropic' in str(said(
              node, 'lobes', 'Metallic', 'Roughness', 'Specular IOR Level',
              'Normal', 'Alpha', 'Emission')))
    node = _principled(Transmission_Weight=0.2)
    check('Transmission is refused whatever the pass carries',
          'Transmission (a glass lobe)' in str(said(
              node, 'lobes', 'Metallic', 'Roughness', 'Specular IOR Level',
              'Normal', 'Alpha', 'Emission')))


def test_s9_the_rule_is_read_from_the_node():
    """What the pass carries is decided from the node's sockets and
    links (material.principled_surface) -- never from what sixteen
    fragments of a texture happen to read."""
    def facts(graph):
        ps = GM.principled_surface(graph)
        return (ps['lobes'], ps['alpha'], ps['emission'],
                set(GM.per_pixel_fields(graph)),
                GM.principled_rights(graph))

    lobes = set(GM.PB_LOBE_FIELDS) | {'ambient'}
    for label, graph, want in (
            ('a Principled BSDF as Blender adds it', _lone(_principled()),
             (False, None, False, set(), set())),
            ('an image on Base Color',
             _lone(_principled(Base_Color=['tex', 0]), _COLOUR),
             (False, None, False, set(), set())),
            ('... under Metallic 1 (the routed chain R255 gave it)',
             _lone(_principled(Base_Color=['tex', 0], Metallic=1.0),
                   _COLOUR), (False, None, False, set(), set())),
            ('... under Metallic 0.5',
             _lone(_principled(Base_Color=['tex', 0], Metallic=0.5),
                   _COLOUR), (True, None, False, lobes, {'lobes'})),
            ('a plain colour under Metallic 0.5',
             _lone(_principled(Metallic=0.5)),
             (False, None, False, set(), set())),
            ('a plain colour under Metallic 1.5',
             _lone(_principled(Metallic=1.5)),
             (True, None, False, lobes, {'lobes'})),
            ('a linked Roughness',
             _lone(_principled(Roughness=['rtex', 0]), _RTEX),
             (True, None, False, lobes, {'lobes', 'Roughness'})),
            ('a linked Metallic',
             _lone(_principled(Metallic=['mtex', 0]), _MTEX),
             (True, None, False, lobes, {'lobes', 'Metallic'})),
            ('a linked Specular, 3.x spelling',
             _lone(_principled(old=True, Specular_IOR_Level=['stex', 0]),
                   _STEX),
             (True, None, False, lobes, {'lobes', 'Specular IOR Level'})),
            ('a linked Alpha at Metallic 0',
             _cutout(_SOFT),
             (False, 'linked', False, {'opacity'}, {'Alpha'})),
            ('a linked Alpha at Metallic 0.4 (the ambient share)',
             _cutout(_SOFT, Metallic=0.4),
             (True, 'linked', False, lobes | {'opacity'},
              {'Alpha', 'lobes'})),
            ('a linked Alpha at Metallic 1',
             _cutout(_SOFT, Metallic=1.0),
             (False, 'linked', False, {'opacity'}, {'Alpha'})),
            ('Alpha 0.5', _lone(_principled(Alpha=0.5)),
             (False, 'const', False, set(), {'Alpha'})),
            ('Emission Strength 2',
             _lone(_principled(Emission_Strength=2.0)),
             (False, None, True, {'emission'}, {'Emission'})),
            ('Emission Strength 2 beside the 3.x sockets (no lobe)',
             _lone(_principled(old=True, Emission_Strength=2.0)),
             (False, None, False, set(), set())),
            ('a linked Emission Strength (refused by name: never a right)',
             _lone(_principled(Emission_Strength=['val', 0]), _value(2.0)),
             (False, None, False, set(), set()))):
        got = facts(graph)
        check(f'{label}: {sorted(want[4])} and {len(want[3])} per-pixel '
              f'field(s)', got == want, str(got))
    d = P55._diffuse('a')
    p = _principled('p', Roughness=['rtex', 0])
    mixed = _tree(P55._mix(p, d), p, d, _RTEX)
    check('under a Mix Shader there is no lone node: no rule, no right, '
          'no per-pixel field',
          GM.principled_surface(mixed) is None
          and GM.principled_rights(mixed) is None
          and GM.per_pixel_fields(mixed) == {})


# ---------------------------------------------------------- (E) Emission


def _glow(strength=2.0, color=(0.2, 0.9, 0.4, 1.0), **over):
    return _principled(Emission_Strength=strength, Emission_Color=color,
                       **over)


def test_s9b_a_painted_layers_alpha_is_its_alpha():
    """Found by asking, for every node both devices know, what a scalar
    socket reads from each of its outputs. The Color Attribute node's
    emitter handed the layer's COLOUR for both of its outputs, so a
    scalar socket fed by the Alpha output read the colour's luminance on
    the driver (Emitter.cast) where the CPU reads the alpha channel.
    Older than this round -- a Halcyon Shader's Diffuse Level from a
    painted layer's alpha drew 1.0 off the CPU's frame -- and reachable
    through every scalar socket this round opens (Metallic: 0.86 off).
    The emitter tells its two outputs apart now."""
    graph = {'output': None, 'nodes': {'vc': _PAINT}}
    col = EM.e_vertex_color(EM.Emitter(graph), _PAINT, 0)
    alp = EM.e_vertex_color(EM.Emitter(graph), _PAINT, 1)
    check('the emitter hands the Color output a colour and the Alpha '
          'output a number', col[1] == EM.VEC4 and alp[1] == EM.FLOAT,
          f'{col[1]}, {alp[1]}')
    nameless = dict(_PAINT, outputs=[])
    alp = EM.e_vertex_color(EM.Emitter({'output': None,
                                        'nodes': {'vc': nameless}}),
                            nameless, 1)
    check('... by position in a graph that names no output',
          alp[1] == EM.FLOAT, str(alp[1]))
    with _painted():
        for sock in ('Roughness', 'Metallic', 'Specular_IOR_Level'):
            name = sock.replace('_', ' ')
            a = _agrees(f'a painted layer\'s Alpha on {name}',
                        _lone(_principled(**{sock: ['vc', 1]}), _PAINT))
            c = _agrees(f'... its Color there (the luminance, on both '
                        f'devices)',
                        _lone(_principled(**{sock: ['vc', 0]}), _PAINT))
            _moves('... and the two outputs are two pictures', a, c)
        both = _lone(_principled(Roughness=['vc', 1], Metallic=['vc', 1]),
                     _PAINT)
        _agrees('the Alpha on Roughness and Metallic, Shading Rate Vertex',
                both, shading_rate='VERTEX')
        _agrees('... Shading Rate Face', both, shading_rate='FACE')
        _agrees('... with shadows off', both, shadows=False)
        _agrees('a painted layer\'s Alpha on Alpha, a cut-out',
                (_lone(_principled(Alpha=['vc', 1]), _PAINT), _CLIP))
        _blends('... a blended alpha, beside a map of it on Roughness',
                (_lone(_principled(Alpha=['vc', 1], Roughness=['vc', 1],
                                   Metallic=0.4), _PAINT), _BLEND))
        # the fault as it stood before this round: a master shader
        level = P55._master('ma')
        for sk in level['inputs']:
            if sk['name'] == 'Diffuse Level':
                sk['link'] = ['vc', 1]
        _agrees('a Halcyon Shader, Diffuse Level from the Alpha output',
                _tree(level, _PAINT))
        cpu, img, mats, why, atlases = _traced(
            {0: _tree(_mirror()), 1: both})
        if check('the Alpha on Roughness and Metallic, in a scene with a '
                 'ray-traced mirror: the frame plans', img is not None,
                 str(why)[:170]):
            cov = mats >= 0
            d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
            check('... and it is the CPU\'s frame, the reflection '
                  'included', d <= TOL, f'{d:.2e} apart')


def test_e1_an_emission_shades_on_the_driver():
    dark = _agrees('Emission Strength 0 (the yardstick)',
                   _lone(_principled()))
    glow = _agrees('Emission Strength 2 in a plain colour', _lone(_glow()))
    _moves('... and the glow is in the driver\'s picture', dark, glow)
    _agrees('Emission Strength 0.05', _lone(_glow(0.05)))
    _agrees('Emission Strength 40 (past the highlight clamp: added after '
            'it)', _lone(_glow(40.0)))
    tex = _agrees('an image on Emission Color',
                  _lone(_glow(1.5, ['tex', 0]), _COLOUR))
    _moves('... which is in the picture', glow, tex)
    _agrees('... filtered (Linear)',
            _lone(_glow(1.5, ['tex', 0]),
                  _image('tex', 'r256_colour', 'Linear')))
    _agrees('one image on Base Color and on Emission Color',
            _lone(_glow(1.5, ['tex', 0], Base_Color=['tex', 0]), _COLOUR))
    _agrees('a number wired into Emission Color (a grey)',
            _lone(_glow(1.5, ['cut', 1]), _SOFT))
    _agrees('... beside Metallic and Roughness maps',
            _pbr(Emission_Strength=1.5, Emission_Color=(0.9, 0.5, 0.1, 1.0)))
    _agrees('... on a textured metal (Metallic 1: the chain is the '
            'highlight, the glow its own term)',
            _lone(_glow(1.5, Base_Color=['tex', 0], Metallic=1.0), _COLOUR))
    _agrees('... under a Normal Map',
            _lone(_glow(1.5, ['tex', 0], Normal=['nmap', 0]), _COLOUR,
                  _normal_map(), _NTEX))
    _agrees('... with shadows off', _lone(_glow(1.5, ['tex', 0]), _COLOUR),
            shadows=False)
    _agrees('... with ray-traced shadows',
            _lone(_glow(1.5, ['tex', 0]), _COLOUR), shadow_default='RAY')
    for rate in ('VERTEX', 'FACE'):
        _agrees(f'... lit at Shading Rate: {rate.title()}',
                _lone(_glow(1.5, ['tex', 0]), _COLOUR), shading_rate=rate)
    for model in ('PHONG', 'STRAUSS', 'TOON', 'CONSTANT'):
        _agrees(f'... under Force Model {model}',
                _lone(_glow(1.5, ['tex', 0]), _COLOUR), force_model=model)
    _agrees('... under Transparency: None',
            _lone(_glow(1.5, ['tex', 0]), _COLOUR), transparency='NONE')
    _agrees('a glowing cut-out',
            (_lone(_glow(1.5, (0.9, 0.5, 0.1, 1.0), Base_Color=['cut', 0],
                         Alpha=['cut', 1]), _SOFT), _CLIP))
    _blends('a glowing blended alpha',
            (_lone(_glow(1.5, (0.9, 0.5, 0.1, 1.0), Base_Color=['cut', 0],
                         Alpha=['cut', 1]), _SOFT), _BLEND))
    _agrees('every material of the scene glowing',
            {0: _lone(_glow(0.3, base=(0.6, 0.6, 0.55, 1.0))),
             1: _lone(_glow(1.5, ['tex', 0]), _COLOUR),
             2: _pbr(Emission_Strength=0.8)})


def test_e2_an_emission_under_ray_tracing():
    seen = {}
    for label, node in (('no glow', _principled()),
                        ('a glow', _glow(1.5, ['tex', 0]))):
        cpu, img, mats, why, atlases = _traced(
            {0: _tree(_mirror()), 1: _lone(node, _COLOUR)})
        if not check(f'{label}, in a scene with a ray-traced mirror: the '
                     f'frame plans', img is not None
                     and '__reflect' in atlases, str(why)[:170]):
            continue
        cov = mats >= 0
        d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
        check(f'{label}: ... and it is the CPU\'s frame, the reflection '
              f'included', d <= TOL, f'{d:.2e} apart')
        seen[label] = img[mats == 0]
    if len(seen) == 2:
        _moves('the glow is in the mirror\'s pixels (a hit shades it)',
               seen['no glow'], seen['a glow'])


def test_e3_the_emission_fences_that_remain():
    # the CPU decides the lobe's presence per BATCH from a linked
    # Strength (any fragment above 1e-6), which no per-pixel expression
    # is the twin of
    _refuses('a linked Emission Strength',
             _lone(_principled(Emission_Strength=['val', 0]), _value(2.0)),
             'a Principled BSDF with a linked Emission Strength')
    # ...whatever the sixteen probed fragments read through the link: at 0
    # the probe sees no lobe at all, and the emitter says the same words
    _refuses('a linked Emission Strength that reads 0',
             _lone(_principled(Emission_Strength=['val', 0]), _value(0.0)),
             'a Principled BSDF with a linked Emission Strength')
    d = P55._diffuse('a')
    p = _glow(2.0, nid='p')
    cpu, gpu, v = _pair(_tree(P55._mix(p, d), p, d))
    check('a glowing Principled BSDF under a Mix Shader: refused by name',
          v.get('engaged') is False and str(v.get('why')),
          str(v.get('why'))[:170])
    check('... and the frame is the CPU\'s, bit for bit',
          np.array_equal(cpu, gpu))
    # Blender 3.x named the colour socket Emission; n_principled adds
    # the lobe for the 4.x pair alone, and so does the pass
    old, _v = _render({1: _lone(_principled(old=True))}, 'CPU')
    lit = _agrees('Emission Strength 2 beside the 3.x sockets',
                  _lone(_principled(old=True, Emission_Strength=2.0)))
    check('... adds no glow on either device',
          float(np.abs(lit - old).max()) <= TOL,
          f'{float(np.abs(lit - old).max()):.2e}')
    _agrees('a negative Emission Strength (no lobe)',
            _lone(_glow(-1.0)))

    class _Em:
        def input(self, node, name, gtype):
            return f'<{name}>'

        def tmp(self, gtype, expr):
            return expr, gtype

    def said(node, granted=None):
        em = _Em()
        if granted is not None:
            em.principled_rights = {id(node): frozenset(granted)}
        try:
            return EM.e_bsdf_principled(em, node, 0)
        except EM.Unsupported as exc:
            return str(exc)

    node = _glow(2.0)
    check('the emitter refuses an Emission it was not granted',
          'Emission (Emission Strength above 0)' in str(said(node)),
          str(said(node)))
    check('... and emits the Base Color where the pass adds the glow',
          said(node, {'Emission'}) == ('<Base Color>', EM.VEC4),
          str(said(node, {'Emission'})))
    node = _principled(Emission_Strength=['val', 0])
    check('a linked Strength on the lone node is refused under its own '
          'name', 'a linked Emission Strength' in str(said(node, set())),
          str(said(node, set())))
    check('... and as a leaf of a blend under the name R255 gave it',
          'Emission (Emission Strength above 0)' in str(said(node)),
          str(said(node)))


# ---------------------------- (C) the corner rates' decal combines


def test_c1_a_colour_image_with_an_alpha_under_the_decal_combines():
    """The three combines that read 'the texel's alpha' read the albedo
    pass's fourth channel on the CPU: the SURFACE's alpha after the
    alpha law -- one at every pixel an opaque pass draws. The driver's
    pass handed them the colour chain's own fourth component, so an
    image with an alpha channel on Base Color (colour and Alpha from one
    image: the ordinary cut-out) drew 0.8 off the CPU's frame under
    these Force Models, since the node had an emitter (and the Diffuse
    BSDF's did the same)."""
    dif = P55._diffuse('d')
    dif['inputs'][0]['link'] = ['cut', 0]
    for model in ('DS_DECAL', 'DECAL_ALPHA', 'N64_BLENDRGBA'):
        _agrees(f'{model}: an image with an alpha on Base Color',
                _lone(_principled(Base_Color=['cut', 0]), _SOFT),
                force_model=model)
        _agrees(f'{model}: ... the cut-out it was made for',
                (_cutout(_SOFT), _CLIP), force_model=model)
        _agrees(f'{model}: ... with the maps, a Normal Map and a glow',
                (_lone(_principled(Base_Color=['cut', 0], Alpha=['cut', 1],
                                   Metallic=['mtex', 0],
                                   Roughness=['rtex', 0],
                                   Normal=['nmap', 0], Emission_Strength=0.5,
                                   Emission_Color=(0.9, 0.5, 0.1, 1.0)),
                       _SOFT, _MTEX, _RTEX, _normal_map(), _NTEX), _CLIP),
                force_model=model)
        _agrees(f'{model}: an image with an alpha on a Diffuse BSDF\'s '
                f'Color', _tree(dif, _SOFT), force_model=model)


def _master_at(opacity, nid='m'):
    """A master shader at a constant Opacity."""
    node = P55._master(nid)
    for sk in node['inputs']:
        if sk['name'] == 'Opacity':
            sk['default'] = opacity
    return _tree(node)


def test_c2_screen_door_at_the_corner_rates():
    """Found by a sweep of random Principled materials under random
    settings, once a constant Alpha rode Screen Door on the driver, and
    older than this round (master shaders drew both):

    * the pass applied the global Alpha Threshold at every rate. The
      CPU's corner road never does: its alpha is the albedo pass's, which
      shade_batch returns before the line that applies the cutoff. So a
      material below the threshold keeps its stippled pixels at Shading
      Rate Vertex and Face on the CPU, and lost them all on the driver --
      1.0 apart on every kept pixel;
    * the decal combines read the surface's alpha after the alpha law,
      and under Screen Door the law ends in the keep-or-drop compare:
      the stipple bit. The pass handed them the colour chain's alpha, so
      a dropped pixel's colour (it stays in the frame, under alpha 0)
      came out 0.8 to 0.9 off."""
    looks = (('a Principled BSDF at Alpha 0.2',
              (_lone(_principled(Alpha=0.2)), _BLEND)),
             ('... with an image on Base Color',
              (_lone(_principled(Base_Color=['tex', 0], Alpha=0.2),
                     _COLOUR), _BLEND)),
             ('a Halcyon Shader at Opacity 0.2', _master_at(0.2)))
    for rate in ('VERTEX', 'FACE'):
        for label, graph in looks:
            free = _agrees(f'{label} under Screen Door, Shading Rate '
                           f'{rate.title()}', graph, transparency='STIPPLE',
                           shading_rate=rate)
            cut = _agrees(f'... and under an Alpha Threshold of 0.5',
                          graph, transparency='STIPPLE', shading_rate=rate,
                          alpha_threshold=0.5)
            d = float(np.abs(cut - free).max())
            check('... which the corner road does not apply: the same '
                  'frame, its stippled pixels kept', d <= TOL, f'{d:.2e}')
    for label, graph in looks:
        free = _agrees(f'{label} under Screen Door at the pixel rate',
                       graph, transparency='STIPPLE')
        cut = _agrees('... and under an Alpha Threshold of 0.5', graph,
                      transparency='STIPPLE', alpha_threshold=0.5)
        _moves('... which the pixel road does apply (nothing of it is '
               'kept)', free, cut)
    for model in ('DS_DECAL', 'DECAL_ALPHA', 'N64_BLENDRGBA'):
        for label, graph in (
                ('a Principled BSDF at Alpha 0.5',
                 (_lone(_principled(Alpha=0.5)), _BLEND)),
                ('... with an image on Base Color',
                 (_lone(_principled(Base_Color=['tex', 0], Alpha=0.5),
                        _COLOUR), _BLEND)),
                ('a Halcyon Shader at Opacity 0.5', _master_at(0.5))):
            _agrees(f'{model} under Screen Door: {label} (the combine '
                    f'reads the stipple bit)', graph,
                    transparency='STIPPLE', force_model=model)
        _agrees(f'{model} under the N64 noise screen: a Principled BSDF '
                f'at Alpha 0.5', (_lone(_principled(Alpha=0.5)), _BLEND),
                transparency='STIPPLE', stipple_pattern='N64_NOISE',
                force_model=model)
        _agrees(f'{model} under the N64 noise screen: an OPAQUE Principled '
                f'BSDF (the screen drops one pixel in 256 of it)',
                _lone(_principled(Base_Color=['tex', 0]), _COLOUR),
                transparency='STIPPLE', stipple_pattern='N64_NOISE',
                force_model=model)


# ----------------------------------------------------------- (R) real time


def _arms(label, graphs, **kw):
    """A viewport refine of `graphs` (material index -> graph, or (graph,
    Material fields)) arms the real-time road, and its moving frame is
    the standard road's -- test_r255_principled's (R), for these looks."""
    from . import test_r255_realtime as T
    from ..gpu import device
    from ..gpu import realtime as RTM
    st = T._settings(**kw)
    sc = T._scene(st)
    _images(sc)
    _wear(sc, graphs)
    keep = RTM.SLOW_FRAME_MS
    RTM.SLOW_FRAME_MS = 1e12          # the "hardware" here is NumPy
    try:
        with fakedevice.installed():
            kit, why, out, ref_a = T._armed(sc, st)
            check(f'{label}: the refine shaded on the driver',
                  R.LAST_GPU_VERDICT.get('engaged') is True,
                  str(R.LAST_GPU_VERDICT.get('why'))[:150])
            if not check(f'{label}: the refine arms the real-time road',
                         kit is not None, str(why)[:200]):
                return
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            ref_b, _r, _f = T._frame(sc, st, T.CAM_B)
            share = RTM._differ_share(got, ref_b) if ok else 1.0
            check(f'{label}: its moving frame is the standard road\'s at '
                  f'that camera', ok and share <= RTM.TRIAL_SHARE,
                  f'{share * 100.0:.2f}% of pixels differ'
                  if ok else str(info)[:200])
            check(f'{label}: ... a different picture from the refine',
                  float(np.abs(ref_a[:, :, :3] - ref_b[:, :, :3]).max())
                  > 0.03)
            kit.release()
    finally:
        RTM.SLOW_FRAME_MS = keep


def test_r1_a_normal_mapped_scene_navigates_in_real_time():
    _arms('Normal Maps and a Bump',
          {0: _lone(_principled(base=(0.6, 0.6, 0.55, 1.0),
                                Normal=['nmap', 0]), _normal_map(), _NTEX),
           1: _lone(_principled(Base_Color=['tex', 0], Normal=['nmap', 0]),
                    _normal_map(), _NTEX, _COLOUR),
           2: _lone(_principled(base=(0.2, 0.4, 0.8, 1.0),
                                Normal=['bump', 0]), _bump(), _HTEX)})


def _on_drafts(label, graphs, expect, **kw):
    """A viewport refine of `graphs` shades on the driver and the
    real-time road still declines the frame, by name."""
    from . import test_r255_realtime as T
    from ..gpu import realtime as RTM
    st = T._settings(**kw)
    sc = T._scene(st)
    _images(sc)
    _wear(sc, graphs)
    with fakedevice.installed():
        kit, why, _out, _ref = T._armed(sc, st)
        check(f'{label}: the refine shaded on the driver',
              R.LAST_GPU_VERDICT.get('engaged') is True,
              str(R.LAST_GPU_VERDICT.get('why'))[:150])
        check(f'{label}: the real-time road declines the frame by name',
              kit is None and expect in str(why), str(why)[:200])
        check(f'{label}: ... and the panel says it',
              expect in RTM.status(st), RTM.status(st)[:200])
        if kit is not None:
            kit.release()


def test_r2_materials_with_an_alpha_and_the_real_time_road():
    scene = {0: _lone(_principled(base=(0.6, 0.6, 0.55, 1.0))),
             1: (_cutout(_SOFT), _CLIP),
             2: (_cutout(Base_Color=(0.2, 0.4, 0.8, 1.0)), _CLIP)}
    # Transparency: None draws every surface solid, an alpha or not
    _arms('materials with an Alpha, Transparency: None', scene,
          transparency='NONE')
    # R257: the line R256 pinned here -- cut-outs under Transparency:
    # Sorted declined as `see-through surfaces` -- for the day the
    # real-time road learned the alpha test. It has (gpu/realtime.py's
    # cut-out pass; tests/test_r257_cutouts is its suite): the holes
    # _promote_clip cuts on the CPU are cut by the hardware's own
    # fragment stage, and the frame arms
    _arms('alpha cut-outs under Transparency: Sorted', scene)
    _arms('alpha cut-outs under Transparency: A-Buffer', scene,
          transparency='ABUFFER')
    # a BLENDED alpha is layers, sorted and composited on the CPU: that
    # frame still navigates on drafts, and the line names the material
    blended = dict(scene)
    blended[1] = (_cutout(_SOFT), _BLEND)
    _on_drafts('a blended alpha under Transparency: Sorted', blended,
               'see-through surfaces (P1)')


def test_r3_a_scene_of_ordinary_materials_navigates_in_real_time():
    _arms('Base Color, Metallic, Roughness and Normal maps',
          {0: _lone(_principled(base=(0.6, 0.6, 0.55, 1.0),
                                Roughness=['rtex', 0]), _RTEX),
           1: _lone(_principled(Base_Color=['tex', 0], Metallic=['mtex', 0],
                                Roughness=['rtex', 0], Normal=['nmap', 0]),
                    _COLOUR, _MTEX, _RTEX, _normal_map(), _NTEX),
           2: _lone(_principled(Base_Color=['tex', 0], Metallic=0.5,
                                Specular_IOR_Level=['stex', 0]),
                    _COLOUR, _STEX)})


def test_r4_a_glowing_scene_navigates_in_real_time():
    _arms('Emission beside the maps',
          {0: _lone(_glow(0.3, base=(0.6, 0.6, 0.55, 1.0))),
           1: _lone(_glow(1.5, ['tex', 0]), _COLOUR),
           2: _pbr(Emission_Strength=0.8,
                   Emission_Color=(0.9, 0.5, 0.1, 1.0))})


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R256: a Principled BSDF\'s maps on the driver')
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
    print(f'all {len(tests)} R256 Principled tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
