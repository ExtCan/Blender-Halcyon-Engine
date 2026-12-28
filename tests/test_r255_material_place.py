"""R255: what is kept per material is read by the material's PLACE.

A scene's materials are a list, and a triangle names its material by a
number in mesh.mat_index: the material's place in that list. Everything
the engine keeps per material is kept under the place -- the scatter tree
of Blender Internal subsurface scattering (core/render._sss_prepare), the
frame of an Anime Shader's SDF face shadow (nodeeval.face_frame), the GPU
device's pass. The CPU light loop read the first two by another number,
the `index` the Material carries, and the exporter never set it: every
material that came out of Blender carried the dataclass's 0. So in Blender

    * a scattering material in the first slot lit EVERY material of the
      scene through its scatter tree (the accumulated diffuse of each was
      replaced by the tree's sample at its own points);
    * a scattering material in any other slot found no tree and did not
      scatter: the frame was, bit for bit, the frame with the panel off;
    * the SDF face shadow of an Anime Shader turned with the object that
      wears the first material, not with the head;

and the GPU device, which reads all three by place, drew another picture
of the same scene. Nothing here saw it, because every scene the suite
builds by hand numbers its materials by hand. (Found by the tests of the
corner light's verdict, core/render.corner_light_eye; confirmed in
Blender 5.1.2 on an F12 before it was changed:
docs-dev/r255/material-place.md.)

Two changes, and each test below fails without the one it names:

    the exporter    numbers every material it hands over, once, where
                    the list becomes the scene's (export.export_scene)
    the light loop  reads the tree and the frame by the place the batch
                    is shaded at (ShadeJob.shade_batch's `mi`, handed by
                    ShadeJob.shade and by bake_lightmap), as the GPU
                    road does -- so a list whose numbers are off, or
                    left at 0 the way 1.92 exported them, shades right

    (a) a scene exported through the Blender stand-in: every material
        numbered by its place, live, from the mesh cache, through the
        retry of a renamed slot and for a material met after the mesh
        loop; a material worn by several objects stands once
    (b) that scene on the CPU: the scattering material scatters wherever
        it stands, nothing else is lit through its tree, and the order
        the materials are met in changes no pixel
    (c) the same of a scene built by hand whose numbers are wrong (all 0,
        reversed) and whose list is permuted
    (d) the SDF face shadow turns with the object that wears it
    (e) the CPU's frame is the GPU device's (the strict front-end and
        its simulator)
    (f) a lightmap bake, the Material Override, and a caller that holds
        the material and no place

    python -m halcyon.tests.test_r255_material_place
"""
import contextlib
import io
import sys
import traceback
import types

import numpy as np

from . import utf8_console
from .scenebuild import demo_scene, look_at_matrix
from .test_render import (_anime80_rows, _cel_rows, _sk, _wnode,
                          base_settings)
from ..core import nodeeval as NE
from ..core import raster as CR
from ..core import render as R
from ..core.scene import Camera, Light, Material
from ..core.settings import RenderSettings
from ..gpu import shade as GSH

FAILS = []
f32 = np.float32
W, H = 96, 72

SSS = dict(sss_enable=True, sss_scale=0.5, sss_radius=[0.4, 0.2, 0.1],
           sss_color=[0.9, 0.5, 0.3], sss_ior=1.3, sss_error=0.05,
           sss_colfac=1.0, sss_texfac=0.0, sss_front=1.0, sss_back=1.0)


def check(name, ok, detail=''):
    print(('  ok   ' if ok else '  FAIL ') + name
          + (f'  {detail}' if detail else ''))
    if not ok:
        FAILS.append(name)


@contextlib.contextmanager
def _quiet():
    """The engine's console lines (the depth report of every frame) are
    not what these tests are about."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _render(sc, st):
    with _quiet():
        return np.asarray(R.render(sc, st))


def _places(sc, w=W, h=H):
    """(covered, the place of the material at every covered pixel, -1
    elsewhere) by the frame's own rasteriser."""
    _view, _proj, vp, _eye = R.camera_matrices(sc.camera, w, h)
    g = CR.GBuffer(w, h)
    CR.rasterize(sc.mesh.verts, sc.mesh.tris, vp, w, h, gbuf=g)
    cov = g.tri >= 0
    return cov, np.where(cov, sc.mesh.mat_index[np.maximum(g.tri, 0)], -1)


# ------------------------------------------- graphs built by hand (the core)


def _bi_graph(sss=False, color=(0.8, 0.3, 0.2, 1.0)):
    def skp(name, kind, default, ident, link=None):
        return {'name': name, 'identifier': ident, 'type': kind,
                'default': default, 'link': link}
    props = {'diff_shader': 'LAMBERT', 'spec_shader': 'COOKTORR',
             'shadeless': False}
    if sss:
        props.update(SSS)
    return {'output': 'out', 'nodes': {
        'bi': {'id': 'bi', 'bl_idname': 'HALCYON_BIMaterialNode',
               'props': props,
               'inputs': [skp('Color', 'RGBA', list(color), 'Diffuse Color'),
                          skp('Intensity', 'VALUE', 0.8, 'Diffuse Level'),
                          skp('Spec', 'VALUE', 0.4, 'Specular Level'),
                          skp('Hardness', 'VALUE', 50.0, 'Glossiness'),
                          skp('Alpha', 'VALUE', 1.0, 'Opacity')],
               'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
        'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial',
                'props': {},
                'inputs': [skp('Surface', 'SHADER', None, 'Surface',
                               ['bi', 0])],
                'outputs': []}}}


_GRADIENT_INS = (('Vector', 'VECTOR', [0, 0, 0]), ('Scale', 'VALUE', 1.0),
                 ('Center', 'VECTOR', [0.5, 0.5, 0.0]),
                 ('Rotation', 'VALUE', 0.0),
                 ('Color 1', 'RGBA', [0.1, 0.1, 0.1, 1]),
                 ('Color 2', 'RGBA', [1, 1, 1, 1]))
_GRADIENT_PROPS = {'shape': 'LINEAR', 'repeat': 'NONE', 'easing': 'NONE'}
_ANIME_PROPS = {'compat': 'GENERIC', 'tones': 'TWO'}


def _anime_rows():
    return list(_anime80_rows()) + list(_cel_rows()) \
        + [('Face Shadow (SDF)', 'RGBA', [0, 0, 0, 1])]


def _face_graph():
    """An Anime Shader whose Face Shadow (SDF) is linked: a gradient
    across the UV (test_render's own face rig), no highlight."""
    ins = [_sk(nm, t, 0.0 if nm == 'Specular Level' else d,
               ['g', 0] if nm == 'Face Shadow (SDF)' else None)
           for nm, t, d in _anime_rows()]
    return {'output': 'out', 'nodes': {
        'a': _wnode('a', 'HALCYON_AnimeShaderNode', dict(_ANIME_PROPS), ins,
                    [{'name': 'Surface', 'type': 'SHADER'}]),
        'g': _wnode('g', 'HALCYON_GradientNode', dict(_GRADIENT_PROPS),
                    [_sk(nm, t, d, None) for nm, t, d in _GRADIENT_INS],
                    [{'name': 'Color', 'type': 'RGBA'},
                     {'name': 'Fac', 'type': 'VALUE'}]),
        'out': _wnode('out', 'ShaderNodeOutputMaterial', {},
                      [_sk('Surface', 'SHADER', None, ['a', 0])], [])}}


def _half_turn(location=(0.0, 0.0, 0.0)):
    """An object turned half a turn about Z: its own forward, -Y, points
    to the world's +Y."""
    m = np.eye(4, dtype=f32)
    m[0, 0] = m[1, 1] = -1.0
    m[:3, 3] = location
    return m


def _renumber(sc, how):
    """Write `how(place)` over every material's index, in place."""
    for i, m in enumerate(sc.materials):
        m.index = int(how(i))
    return sc


TRUE = lambda i: i                                          # noqa: E731
ZERO = lambda i: 0                                          # noqa: E731
BACK = lambda i: 2 - i                                      # noqa: E731


def _permuted(sc, perm):
    """The same scene with its material list reordered: perm[new place]
    is the old place, and the mesh's numbers follow."""
    old = list(sc.materials)
    sc.materials = [old[p] for p in perm]
    inv = np.argsort(np.asarray(perm))
    sc.mesh.mat_index = inv[sc.mesh.mat_index].astype(np.int32)
    return sc


def _wax_scene(wax_at, sss=True, how=TRUE, perm=None):
    """The demo scene (Floor 0, Ball 1, Box 2) with a BI material node at
    `wax_at`, scattering or not."""
    st = base_settings(W, H)
    sc = demo_scene(st, with_texture=False)
    sc.materials[wax_at] = Material(name='Wax', graph=_bi_graph(sss))
    if perm is not None:
        _permuted(sc, perm)
    return _renumber(sc, how), st


def _face_scene(how=TRUE, turned=True, theta=0.6):
    """The demo scene with the SDF face on the Ball (place 1), the Ball
    turned half a turn (or not), one key lamp at `theta` about Z."""
    st = base_settings(W, H)
    st.transparency = 'NONE'
    sc = demo_scene(st, with_texture=False)
    sc.lights = [Light(type='SUN', name='K', color=(1, 1, 1), energy=3.0,
                       direction=(-float(np.sin(theta)),
                                  float(np.cos(theta)), 0.0),
                       shadow='NONE')]
    sc.materials[1] = Material(name='Face', graph=_face_graph())
    if turned:
        sc.objects[1].matrix_world = _half_turn(sc.objects[1].location)
    return _renumber(sc, how), st


class _Spy:
    """Which places nodeeval.face_frame is asked for while it stands."""

    def __enter__(self):
        self.asked = []
        self._orig = NE.face_frame

        def face_frame(scene, mat_index, fwd_axis, up_axis):
            self.asked.append(int(mat_index))
            return self._orig(scene, mat_index, fwd_axis, up_axis)
        NE.face_frame = face_frame
        return self

    def __exit__(self, *exc):
        NE.face_frame = self._orig
        return False


# ------------------------------------------------- the Blender stand-in


def _fb():
    from . import fakeblender as FB
    props, _eng = FB.install()
    from .. import export as EX
    return FB, props, EX


def _fake_mat(name, nodes, link):
    """A Blender material around a node tree (fakeblender's own shape)."""
    FB, _props, _EX = _fb()
    out = FB.FakeNode('Material Output', 'ShaderNodeOutputMaterial',
                      target='ALL')
    out.inputs = [FB.FakeSocket('Surface', 'SHADER', None),
                  FB.FakeSocket('Displacement', 'VECTOR', (0.0, 0.0, 0.0))]
    tree = FB.FakeTree(list(nodes) + [out])
    tree.link(link, 'Surface', out, 'Surface')
    return types.SimpleNamespace(
        name=name, name_full=name, use_nodes=True, node_tree=tree,
        diffuse_color=(0.8, 0.8, 0.8, 1.0), metallic=0.0, roughness=0.4,
        specular_intensity=0.5, blend_method='OPAQUE', halcyon=None)


def _fake_bi(name, sss=False, color=(0.8, 0.3, 0.2, 1.0)):
    """The Halcyon BI Material node as Blender holds it: the panel on the
    node, BI's labels on the sockets over the master's identifiers."""
    FB, _props, _EX = _fb()
    panel = dict(diff_shader='LAMBERT', spec_shader='COOKTORR',
                 shadeless=False, sss_enable=False)
    if sss:
        panel.update(SSS)
    bi = FB.FakeNode('BI Material', 'HALCYON_BIMaterialNode', **panel)
    for label, ident, kind, default in (
            ('Color', 'Diffuse Color', 'RGBA', color),
            ('Intensity', 'Diffuse Level', 'VALUE', 0.8),
            ('Spec', 'Specular Level', 'VALUE', 0.4),
            ('Hardness', 'Glossiness', 'VALUE', 50.0),
            ('Alpha', 'Opacity', 'VALUE', 1.0)):
        s = FB.FakeSocket(label, kind, default)
        s.identifier = ident
        bi.inputs.append(s)
    bi.outputs = [FB.FakeSocket('Surface', 'SHADER', None)]
    return _fake_mat(name, [bi], bi)


def _fake_face(name):
    """An Anime Shader with a gradient linked to its Face Shadow (SDF)."""
    FB, _props, _EX = _fb()
    an = FB.FakeNode('Anime Shader', 'HALCYON_AnimeShaderNode',
                     face_forward='NEG_Y', face_up='POS_Z', **_ANIME_PROPS)
    an.inputs = [FB.FakeSocket(nm, t, 0.0 if nm == 'Specular Level' else d)
                 for nm, t, d in _anime_rows()]
    an.outputs = [FB.FakeSocket('Surface', 'SHADER', None)]
    gr = FB.FakeNode('Gradient', 'HALCYON_GradientNode', **_GRADIENT_PROPS)
    gr.inputs = [FB.FakeSocket(nm, t, d) for nm, t, d in _GRADIENT_INS]
    gr.outputs = [FB.FakeSocket('Color', 'RGBA', None),
                  FB.FakeSocket('Fac', 'VALUE', None)]
    mat = _fake_mat(name, [an, gr], an)
    mat.node_tree.link(gr, 'Color', an, 'Face Shadow (SDF)')
    return mat


def _at(x, y, z):
    m = np.eye(4, dtype=f32)
    m[:3, 3] = (x, y, z)
    return m


_UID = [25500]


def _obj(name, factory, matrix=None):
    """A mesh object with a session identity (what the mesh cache keys)."""
    FB, _props, _EX = _fb()
    _UID[0] += 1
    ob = FB.geometry_object(name, factory, matrix=matrix, kind='MESH')
    ob.data = types.SimpleNamespace(session_uid=_UID[0])
    ob.session_uid = _UID[0] + 100000
    return ob


def _two_slot_cube(first, second):
    """A cube with two slots whose triangles all wear the SECOND."""
    FB, _props, _EX = _fb()

    def make():
        me = FB.cube_mesh(size=1.6, materials=(first, second))
        for lt in me.loop_triangles:
            lt.material_index = 1
        return me
    return make


def _export(objs, **kw):
    """export_scene over `objs`. The instances can be walked any number
    of times, as Blender's can (the exporter walks them for the meshes,
    the lamps, the halos and the hair)."""
    FB, props, EX = _fb()
    warn = []
    dg = FB.depsgraph_of(props, objs)
    dg.object_instances = [
        types.SimpleNamespace(object=o, matrix_world=FB._Mat(o.matrix_world),
                              show_self=True, is_instance=False)
        for o in objs]
    with _quiet():
        sc = EX.export_scene(dg, RenderSettings(), warn, **kw)
    return sc, warn


def _bare_object(name, kind, **fields):
    """An object that is no mesh (a point cloud, a Curves object), with
    what the exporter reads of any object."""
    return types.SimpleNamespace(
        name=name, type=kind, color=(1, 1, 1, 1), pass_index=0,
        visible_camera=True, visible_shadow=True, is_holdout=False,
        matrix_world=np.eye(4, dtype=f32), halcyon=None, **fields)


def _points(rows):
    """A point attribute as bpy hands it: .data of items with .vector."""
    FB, _props, _EX = _fb()
    return types.SimpleNamespace(data=FB._Data(
        [types.SimpleNamespace(vector=tuple(float(v) for v in r))
         for r in rows]))


def _worn(sc):
    """{object name: the names of the materials its triangles wear}."""
    out = {}
    for oi, ob in enumerate(sc.objects):
        sel = sc.mesh.obj_index == oi
        out[ob.name] = sorted({sc.materials[int(m)].name
                               for m in np.unique(sc.mesh.mat_index[sel])})
    return out


def _numbered(sc):
    return [int(m.index) for m in sc.materials] \
        == list(range(len(sc.materials)))


def _stage(sc):
    """The demo scene's camera and lamps on an exported scene: the
    stand-in's depsgraph carries neither, and neither is what is asked."""
    ref = demo_scene(base_settings(W, H), with_texture=False)
    sc.camera = Camera(matrix_world=look_at_matrix((5.2, -6.4, 3.6),
                                                   (0.0, -0.2, 0.9)),
                       lens=42.0, sensor=36.0, clip_start=0.1,
                       clip_end=200.0)
    sc.lights = ref.lights
    return sc


def _exported_wax(order, sss=True, face=False):
    """Three objects out of the stand-in, met in `order`: 'Ground' (a
    Halcyon Shader), 'Wax' (the BI node, scattering or not) and 'Box'
    (a BI node that does not scatter; with `face`, the SDF face on an
    object turned half a turn)."""
    FB, _props, _EX = _fb()
    floor = FB.halcyon_material('Floor', model='LAMBERT',
                                diffuse=(0.55, 0.55, 0.6, 1.0))
    wax = _fake_bi('Wax', sss)
    box = _fake_face('Face') if face else \
        _fake_bi('Box', False, (0.2, 0.45, 0.85, 1.0))
    objs = {
        'Ground': _obj('Ground', lambda: FB.grid_mesh(
            size=11.0, divisions=4, materials=(floor,))),
        'Wax': _obj('Wax', lambda: FB.cube_mesh(size=1.6, materials=(wax,)),
                    _at(-1.3, 0.2, 0.8)),
        'Box': _obj('Box', lambda: FB.cube_mesh(size=1.8, materials=(box,)),
                    _half_turn((1.4, -0.4, 0.9)) if face
                    else _at(1.4, -0.4, 0.9)),
    }
    sc, warn = _export([objs[n] for n in order])
    return _stage(sc), warn


# -------------------------------------------------------------- the tests


def test_a_the_exporter_numbers_what_it_exports():
    """export_scene: a material's index is its place, whichever of the
    exporter's doors it came in by."""
    FB, props, EX = _fb()
    import bpy as _fake_bpy

    floor = FB.halcyon_material('Floor', model='LAMBERT')
    wax = _fake_bi('Wax', True)
    face = _fake_face('Face')

    def scene_objects():
        return [
            _obj('Ground', lambda: FB.grid_mesh(size=8.0, divisions=2,
                                                materials=(floor,))),
            # two slots, the first of them the Ground's own material
            _obj('Candle', _two_slot_cube(floor, wax), _at(-1.0, 0.0, 0.8)),
            _obj('Head', lambda: FB.cube_mesh(materials=(face,)),
                 _half_turn((1.0, 0.0, 1.0))),
            # no slot at all: the exporter's Default
            _obj('Bare', lambda: FB.cube_mesh(materials=()),
                 _at(0.0, 2.0, 1.0)),
            # ... and the Ground's material a third time
            _obj('Step', lambda: FB.cube_mesh(materials=(floor,)),
                 _at(0.0, -2.0, 0.2)),
        ]

    want_worn = {'Ground': ['Floor'], 'Candle': ['Wax'], 'Head': ['Face'],
                 'Bare': ['Default'], 'Step': ['Floor']}
    objs = scene_objects()
    was = (EX._CACHE_ARMED, EX._DIRTY_ALL, _fake_bpy.data.materials)
    EX._MESH_CACHE.clear()
    EX._DIRTY_DATA.clear()
    EX._CACHE_ARMED = False
    try:
        # ---- live
        sc, warn = _export(objs)
        names = [m.name for m in sc.materials]
        check('a live export: the materials stand in the order they are '
              'first met, each once however many objects wear it',
              names == ['Floor', 'Wax', 'Face', 'Default'], str(names))
        check('... and every one carries its place as its index',
              _numbered(sc), str([(m.name, m.index) for m in sc.materials]))
        check("... which is the number its triangles carry (each object's "
              'triangles name the material it wears)',
              _worn(sc) == want_worn, f'{_worn(sc)} {warn}')
        check('the scattering material and the SDF face are not first: '
              'this is the scene the old lookup got wrong',
              bool(R.bi_sss_params(sc.materials[1]))
              and sc.materials[1].index == 1 and sc.materials[2].index == 2)

        # ---- the same objects met in another order
        sc_r, _w = _export(list(reversed(objs)))
        names_r = [m.name for m in sc_r.materials]
        check('met in the opposite order the list is another, numbered '
              'by ITS places, and every object still wears its own',
              names_r == ['Floor', 'Default', 'Face', 'Wax']
              and _numbered(sc_r) and _worn(sc_r) == want_worn,
              f'{names_r} {[m.index for m in sc_r.materials]} {_worn(sc_r)}')

        # ---- from the mesh cache (a slot name resolved in bpy.data)
        EX._MESH_CACHE.clear()
        EX._CACHE_ARMED = True
        EX._DIRTY_ALL = False
        _fake_bpy.data.materials = [floor, wax, face]
        sc1, _w = _export(objs)
        sc2, _w = _export(objs)
        check('served from the mesh cache (five objects, none exported '
              'again), every material is numbered by its place',
              EX.EXPORT_SPLIT['cached'] == 5
              and EX.EXPORT_SPLIT['meshes'] == 0 and _numbered(sc2)
              and [m.name for m in sc2.materials] == names
              and _worn(sc2) == want_worn, str(EX.EXPORT_SPLIT))
        check('... and they are new Material objects, as every export '
              'makes them (a number is never carried over from a frame '
              'before)',
              all(a is not b for a, b in zip(sc1.materials, sc2.materials)))
        sc3, _w = _export([objs[2], objs[1], objs[0], objs[4], objs[3]])
        names3 = [m.name for m in sc3.materials]
        check('the cached meshes met in another order: the places are '
              "this export's, and each object's numbers are rebuilt to "
              'them',
              names3 == ['Face', 'Floor', 'Wax', 'Default']
              and EX.EXPORT_SPLIT['cached'] == 5 and _numbered(sc3)
              and _worn(sc3) == want_worn,
              f'{names3} {[m.index for m in sc3.materials]} {_worn(sc3)}')

        # ---- the retry: a cached slot name that names nothing any more
        _fake_bpy.data.materials = [floor]          # Wax and Face are gone
        sc4, _w = _export(objs)
        names4 = [m.name for m in sc4.materials]
        check('where a cached slot name no longer names a material, the '
              'object is exported live after the loop and its materials '
              'are appended then: behind the others, numbered by the '
              'places they land in, and the object wears them',
              EX.EXPORT_SPLIT['meshes'] == 2
              and EX.EXPORT_SPLIT['cached'] == 3
              and names4 == ['Floor', 'Default', 'Wax', 'Face']
              and _numbered(sc4) and _worn(sc4) == want_worn,
              f'{names4} {[m.index for m in sc4.materials]} {_worn(sc4)}')

        # ---- the materials met after every mesh: a particle system's
        #      halo, a point cloud's halo, a hair strand's clone
        EX._CACHE_ARMED = False
        EX._MESH_CACHE.clear()

        def halo(name):
            m = FB.halcyon_material(name)
            m.halcyon = FB.live(props.HalcyonMaterialSettings, halo=True)
            return m
        dust, glow = halo('Dust'), halo('Glow')
        objs5 = scene_objects()
        emitter = objs5[4]                                   # the Step
        emitter.material_slots = [types.SimpleNamespace(material=floor),
                                  types.SimpleNamespace(material=dust)]
        emitter.particle_systems = [types.SimpleNamespace(
            name='Motes', settings=types.SimpleNamespace(material=2),
            particles=[types.SimpleNamespace(
                alive_state='ALIVE', location=(0.0, -2.0, 1.0 + 0.1 * i),
                size=1.0) for i in range(3)])]
        cloud = _bare_object(
            'Sparks', 'POINTCLOUD',
            material_slots=[types.SimpleNamespace(material=glow)],
            data=types.SimpleNamespace(attributes={'position': _points(
                [[0.0, 0.0, 2.0], [0.5, 0.0, 2.0]])}))
        # two strands of four points each, wearing the Candle's own Wax
        strand = [[0.0, 0.0, 0.2 * k] for k in range(4)]
        fur = _bare_object(
            'Fur', 'CURVES',
            material_slots=[types.SimpleNamespace(material=wax)],
            data=types.SimpleNamespace(
                curves=[None, None],
                attributes={'position': _points(
                    strand + [[0.3, 0.0, z] for _x, _y, z in strand])}))
        sc5, w5 = _export(objs5 + [cloud, fur])
        names5 = [m.name for m in sc5.materials]
        halos = {sc5.materials[int(h['mat'])].name: int(h['mat'])
                 for h in (sc5.halos or [])}
        check('three materials are met after every mesh -- the halo of a '
              'particle system, the halo of a point cloud, the strand '
              "clone of a Curves object's material -- and each is "
              'numbered by the place it lands in',
              names5 == names + ['Dust', 'Glow', 'Wax.strand']
              and _numbered(sc5),
              f'{[(m.name, m.index) for m in sc5.materials]} {w5}')
        check('... the place its halo group names',
              halos == {'Dust': 4, 'Glow': 5}, str(halos))
        hair = sc5.mesh.obj_index == len(sc5.objects) - 1
        check("... and the place the strand's ribbons carry (the clone "
              'is a material of its own beside the one it was made from, '
              'which keeps place 1)',
              sc5.objects[-1].name == 'Fur' and int(hair.sum()) > 0
              and set(np.unique(sc5.mesh.mat_index[hair]).tolist()) == {6}
              and sc5.materials[6].strand and not sc5.materials[1].strand
              and sc5.materials[1].name == 'Wax',
              f'{sc5.objects[-1].name} {int(hair.sum())} triangles '
              f'{np.unique(sc5.mesh.mat_index[hair]).tolist()}')

        # ---- nothing at all
        sc6, _w = _export([])
        check('a scene with no object is handed one default material, '
              'in place 0',
              len(sc6.materials) == 1 and sc6.materials[0].index == 0)
    finally:
        EX._CACHE_ARMED, EX._DIRTY_ALL, _fake_bpy.data.materials = was
        EX._MESH_CACHE.clear()
        EX._DIRTY_DATA.clear()


def test_b_an_exported_scene_scatters_by_its_own_tree():
    """The scene as the exporter leaves it, on the CPU: the three
    statements of the defect, each turned round."""
    orders = {'first': ('Wax', 'Ground', 'Box'),
              'middle': ('Ground', 'Wax', 'Box'),
              'last': ('Ground', 'Box', 'Wax')}
    frames, off = {}, {}
    for label, order in orders.items():
        sc, warn = _exported_wax(order)
        st = base_settings(W, H)
        place = [m.name for m in sc.materials].index('Wax')
        check(f'the scattering material met {label}: the exporter puts it '
              f'in place {place} and says so',
              sc.materials[place].index == place
              and place == order.index('Wax') and _numbered(sc), str(warn))
        frames[label] = _render(sc, st)
        sc_off, _w = _exported_wax(order, sss=False)
        off[label] = _render(sc_off, st)
        cov, where = _places(sc)
        d = np.abs(frames[label] - off[label]).max(2)
        mine = where == place
        check(f'... {label}: it scatters -- every pixel of it is another '
              'than with the panel off',
              int(mine.sum()) > 200 and bool(np.all(d[mine] > 0.0)),
              f'{int((d[mine] > 0).sum())} of {int(mine.sum())}')
        check(f'... {label}: and nothing else is lit through its tree -- '
              'every other pixel is the frame with the panel off, bit for '
              'bit', bool(np.all(d[~mine] == 0.0)),
              f'{int((d[~mine] > 0).sum())} pixels, up to '
              f'{float(d[~mine].max()):.4f}')
        # the numbers 1.92 exported: the light loop does not lean on them
        _renumber(sc, ZERO)
        check(f'... {label}: with every index at 0, as 1.92 exported '
              'them, the frame is the same frame',
              np.array_equal(_render(sc, st), frames[label]))
    check('the order the materials are met in changes no pixel (one '
          'scene, three orders)',
          np.array_equal(frames['first'], frames['middle'])
          and np.array_equal(frames['first'], frames['last']),
          f"{float(np.abs(frames['first'] - frames['last']).max()):.4f}")
    check('... nor with the panel off (the control: the order alone '
          'never did)',
          np.array_equal(off['first'], off['last']))


def test_c_the_light_loop_reads_the_tree_by_place():
    """A scene built by hand, numbered wrongly on purpose."""
    for wax_at in (0, 1, 2):
        sc, st = _wax_scene(wax_at)
        true = _render(sc, st)
        zero = _render(*_wax_scene(wax_at, how=ZERO))
        back = _render(*_wax_scene(wax_at, how=BACK))
        plain = _render(*_wax_scene(wax_at, sss=False))
        check(f'the scattering material in place {wax_at}: the frame with '
              'every index at 0, and with the indices reversed, is the '
              'frame with each numbered by its place',
              np.array_equal(zero, true) and np.array_equal(back, true),
              f'{float(np.abs(zero - true).max()):.4f} '
              f'{float(np.abs(back - true).max()):.4f}')
        _cov, where = _places(sc)
        d = np.abs(zero - plain).max(2)
        mine = where == wax_at
        check(f'... place {wax_at}, every index at 0: it scatters at '
              'every pixel of its own and at no other',
              bool(np.all(d[mine] > 0.0)) and bool(np.all(d[~mine] == 0.0)),
              f'{int((d[mine] > 0).sum())} of {int(mine.sum())} its own, '
              f'{int((d[~mine] > 0).sum())} others')
        job = _job(sc, st)
        with _quiet():
            R._sss_prepare(sc, st, job, job.view, W, H)
        check(f'... and the tree is filed under place {wax_at} alone',
              sorted(job.sss_trees) == [wax_at], str(sorted(job.sss_trees)))
    base = _render(*_wax_scene(1))
    for perm in ([1, 0, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0], [0, 2, 1]):
        a = _render(*_wax_scene(1, perm=perm))
        z = _render(*_wax_scene(1, perm=perm, how=ZERO))
        check(f'the material list reordered {perm} (and the mesh with '
              'it): the same frame, numbered by place or all 0',
              np.array_equal(a, base) and np.array_equal(z, base),
              f'{float(np.abs(a - base).max()):.4f} '
              f'{float(np.abs(z - base).max()):.4f}')
    # two that scatter: each its own
    def two(how):
        sc, st = _wax_scene(0, how=how)
        sc.materials[2] = Material(name='Wax2', index=how(2), graph=_bi_graph(
            dict(SSS, sss_color=[0.3, 0.9, 0.4]) and True,
            (0.2, 0.7, 0.3, 1.0)))
        return sc, st
    t2, z2 = _render(*two(TRUE)), _render(*two(ZERO))
    check('two scattering materials (places 0 and 2), every index at 0: '
          'each reads its own tree', np.array_equal(t2, z2),
          f'{float(np.abs(t2 - z2).max()):.4f}')

    # ONE Material object in two places (the Ball's and the Box's): no
    # number it carries can be right in both, and the place is
    def shared(same):
        sc, st = _wax_scene(1)
        sc.materials[2] = sc.materials[1] if same else \
            Material(name='Wax', index=2, graph=_bi_graph(True))
        return sc, st
    sc_s, st_s = shared(True)
    one, apart = _render(sc_s, st_s), _render(*shared(False))
    job = _job(sc_s, st_s)
    with _quiet():
        R._sss_prepare(sc_s, st_s, job, job.view, W, H)
    check('one Material object standing in two places: a tree is filed '
          'under each, and each place is lit through its own -- the frame '
          'of two materials that are equal and not the same object',
          sorted(job.sss_trees) == [1, 2] and np.array_equal(one, apart),
          f'{sorted(job.sss_trees)} {float(np.abs(one - apart).max()):.4f}')


def _job(sc, st, w=W, h=H):
    view, _proj, _vp, eye = R.camera_matrices(sc.camera, w, h)
    with _quiet():
        tex = R.prepare_textures(sc, st)
    return R.ShadeJob(sc, st, tex, None, view, eye, w, h)


def test_d_the_face_shadow_turns_with_the_object_that_wears_it():
    sc, st = _face_scene()
    with _Spy() as spy:
        true = _render(sc, st)
    check('the SDF face on the Ball (place 1): the light loop asks for '
          'the frame of place 1', set(spy.asked) == {1}, str(set(spy.asked)))
    with _Spy() as spy0:
        zero = _render(*_face_scene(how=ZERO))
    check('... with every index at 0 it asks for place 1 all the same, '
          'and the frame is the same frame',
          set(spy0.asked) == {1} and np.array_equal(zero, true),
          f'{set(spy0.asked)} {float(np.abs(zero - true).max()):.4f}')
    unturned = _render(*_face_scene(turned=False))
    _cov, where = _places(sc)
    d = np.abs(true - unturned).max(2)
    check('the scene can tell: the Ball turned half a turn is another '
          'picture than the Ball as the Floor stands (the frame of place '
          '0, which the old lookup handed every material)',
          int((d[where == 1] > 1e-3).sum()) > 50
          and bool(np.all(d[where != 1] == 0.0)),
          f'{int((d[where == 1] > 1e-3).sum())} of '
          f'{int((where == 1).sum())} pixels of the Ball')
    fr1 = NE.face_frame(sc, 1, 'NEG_Y', 'POS_Z')
    fr0 = NE.face_frame(sc, 0, 'NEG_Y', 'POS_Z')
    check("the frame of place 1 is the turned Ball's (forward +Y), the "
          "frame of place 0 the Floor's (forward -Y)",
          fr1 is not None and fr0 is not None
          and np.allclose(fr1[0], (0.0, 1.0, 0.0), atol=1e-6)
          and np.allclose(fr0[0], (0.0, -1.0, 0.0), atol=1e-6),
          f'{fr1 and fr1[0]} {fr0 and fr0[0]}')

    # ---- one face Material object on the Ball (turned) and the Box (not)
    def two_heads(same):
        sc2, st2 = _face_scene()
        sc2.materials[2] = sc2.materials[1] if same else \
            Material(name='Face', index=2, graph=_face_graph())
        return sc2, st2
    with _Spy() as spy2:
        one = _render(*two_heads(True))
    check('one face Material object worn by two objects that are turned '
          'differently, in two places: the light loop asks for the frame '
          'of each place, and the frame is that of two materials that are '
          'equal and not the same object',
          set(spy2.asked) == {1, 2}
          and np.array_equal(one, _render(*two_heads(False))),
          str(set(spy2.asked)))

    # ---- out of the exporter: the head is the THIRD material
    sc_x, warn = _exported_wax(('Ground', 'Wax', 'Box'), sss=False,
                               face=True)
    sc_x.lights = sc.lights
    st_x = base_settings(W, H)
    st_x.transparency = 'NONE'
    with _Spy() as spy_x:
        _render(sc_x, st_x)
    fr = NE.face_frame(sc_x, 2, 'NEG_Y', 'POS_Z')
    check('an exported scene whose face material is the third: it is '
          'numbered 2, the light loop asks for the frame of place 2, and '
          "that frame is the turned head's",
          [m.name for m in sc_x.materials] == ['Floor', 'Wax', 'Face']
          and sc_x.materials[2].index == 2 and set(spy_x.asked) == {2}
          and fr is not None
          and np.allclose(fr[0], (0.0, 1.0, 0.0), atol=1e-6),
          f'{[(m.name, m.index) for m in sc_x.materials]} '
          f'{set(spy_x.asked)} {warn}')


def _twin(label, sc, st, tol, prepare=False, expect=()):
    """The frame on the CPU against the GPU device's (the strict GLSL
    front-end, simulated), over the covered pixels."""
    cpu = _render(sc, st)[..., :3]
    view, _proj, vp, eye = R.camera_matrices(sc.camera, W, H)
    g = CR.GBuffer(W, H)
    CR.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g)
    with _quiet():
        job = R.ShadeJob(sc, st, R.prepare_textures(sc, st), None, view,
                         eye, W, H)
        if prepare:
            R._sss_prepare(sc, st, job, view, W, H)
        GSH._PLAN_CACHE.clear()
        passes, why, atl = GSH.plan_frame(job, g)
    check(f'{label}: the frame plans onto the GPU', passes is not None,
          str(why))
    if passes is None:
        return None, None
    with _quiet():
        sim, _hit = GSH.simulate(job, g, passes, atl)
    cov = g.tri >= 0
    err = float(np.abs(np.asarray(sim)[cov][:, :3] - cpu[cov]).max())
    check(f"{label}: the GPU device's frame is the CPU's", err < tol,
          f'max {err:.2e}')
    src = {int(mi): glsl for mi, _n, glsl, _b in passes}
    for mi, word in expect:
        check(f'{label}: the pass of place {mi} reads {word}',
              word in src.get(mi, ''))
    return job, passes


def test_e_the_gpu_device_draws_the_same_frame():
    """The GPU device always read by place (gpu/shade.plan_frame keeps a
    scatter tree's texture under '__sss_tree_<place>__' and bakes the
    face frame of the place). With the numbers 1.92 exported the two
    devices drew different frames of one scene; they agree now."""
    for wax_at in (0, 2):
        sc, st = _wax_scene(wax_at, how=ZERO)
        job, passes = _twin(f'scattering in place {wax_at}, every index at '
                            '0', sc, st, 1e-4, prepare=True,
                            expect=((wax_at, 'hal_sss_sample'),))
        if job is None:
            continue
        keys = sorted(k for k in job.textures
                      if str(k).startswith('__sss_tree_'))
        check(f'... the one tree texture is the one of place {wax_at}',
              keys == [f'__sss_tree_{wax_at}__'], str(keys))
        others = [int(mi) for mi, _n, glsl, _b in passes
                  if int(mi) != wax_at and 'hal_sss_sample(' in glsl
                  and 'hal_sss_tree' in glsl.split('void main')[-1]]
        check('... and no other pass gathers from it', not others,
              str(others))
    sc, st = _face_scene(how=ZERO, theta=0.9)
    _twin('the SDF face on a turned Ball in place 1, every index at 0',
          sc, st, 6e-3, expect=((1, 'hal_facesdf'),))
    sc_x, _w = _exported_wax(('Ground', 'Box', 'Wax'))
    _twin('the exported scene, scattering in the last place', sc_x,
          base_settings(W, H), 1e-4, prepare=True,
          expect=((2, 'hal_sss_sample'),))


def test_f_bakes_overrides_and_a_caller_without_a_place():
    # ---- the lightmap bake hands the place it batches by
    sc, st = _face_scene(how=ZERO)
    with _Spy() as spy, _quiet():
        img, why = R.bake_lightmap(sc, st, obj_index=1, size=32)
    check('a lightmap bake of the Ball (the SDF face, every index at 0) '
          'asks for the frame of place 1',
          img is not None and set(spy.asked) == {1},
          f'{why} {set(spy.asked)}')
    sc_t, st_t = _face_scene(how=TRUE)
    with _quiet():
        img_t, _why = R.bake_lightmap(sc_t, st_t, obj_index=1, size=32)
    check('... and bakes what it bakes with each numbered by its place',
          img is not None and img_t is not None
          and np.array_equal(img, img_t))

    sc2, st2 = _face_scene()
    sc2.materials[2] = sc2.materials[1]        # one object, places 1 and 2
    with _Spy() as spy2, _quiet():
        img2, why2 = R.bake_lightmap(sc2, st2, obj_index=2, size=32)
    check('... a bake of the Box, which wears the SAME Material object in '
          'place 2, asks for the frame of place 2 (the Box is not turned; '
          'the first place that object stands at is the turned Ball)',
          img2 is not None and set(spy2.asked) == {2},
          f'{why2} {set(spy2.asked)}')

    # ---- the Material Override numbers by place
    sc, st = _wax_scene(1, how=BACK)
    st.material_override = 'CLAY'
    over = R._apply_material_override(sc, st)
    check('the Material Override hands each plain material its place, '
          'whatever number the material it stands for carried',
          [m.index for m in over.materials] == [0, 1, 2]
          and [m.index for m in sc.materials] == [2, 1, 0]
          and [m.name for m in over.materials]
          == [m.name for m in sc.materials])

    # ---- shade_batch asked with the material alone
    sc, st = _wax_scene(2, how=ZERO)
    job = _job(sc, st)
    with _quiet():
        R._sss_prepare(sc, st, job, job.view, W, H)
    tris = np.nonzero(sc.mesh.mat_index == 2)[0][:24].astype(np.int64)
    bary = np.full((tris.size, 3), 1.0 / 3.0, f32)
    px = np.arange(tris.size, dtype=np.int64)
    py = np.zeros(tris.size, np.int64)

    def lit(**kw):
        ctx = job.context(tris, bary, px, py, np.ones(tris.size, bool),
                          None, 0, True)
        return job.shade_batch(ctx, sc.materials[2], **kw)
    with _quiet():
        handed, found = lit(mi=2), lit()
        wrong = lit(mi=0)
    check('shade_batch handed a material and no place finds the place '
          'the material stands at: the same light as handed place 2',
          np.array_equal(handed, found))
    check('... which is its scatter tree (handed place 0, where no tree '
          'is filed, the points are lit without one)',
          not np.array_equal(handed, wrong),
          f'{float(np.abs(handed - wrong).max()):.4f}')
    whole = _render(sc, st)
    check('... and what the frame itself draws there (ShadeJob.shade '
          'hands the place)',
          np.array_equal(whole, _render(*_wax_scene(2, how=TRUE))))


def main():
    utf8_console()
    FAILS.clear()
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        print(t.__name__)
        try:
            t()
        except Exception:                                       # noqa: BLE001
            traceback.print_exc()
            FAILS.append(f'{t.__name__} raised')
    print()
    if FAILS:
        print(f'{len(FAILS)} failure(s): ' + ', '.join(FAILS))
        return 1
    print('all R255 material-place checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
