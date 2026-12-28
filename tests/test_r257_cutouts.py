"""R257: a frame with alpha cut-outs arms Real-Time Navigation.

Since R256 a cut-out (Alpha Mode: Clip) shades on the driver at F12 and
at rest. While the view moved, the real-time road (gpu/realtime.py)
still declined the frame by name -- `see-through surfaces (...): their
layers are sorted on the CPU` -- because the holes are decided by an
alpha-tested raster on the CPU (core/render._promote_clip) and the
hardware G-buffer draw it replays had no alpha test. It has one now:
ONE pass over the punch-through triangles, after the opaque ones and
under their depth buffer, in ascending triangle id, whose fragment stage
evaluates the alpha of the triangle's own material and discards what
the clip stage would not have kept.

Every frame here is drawn twice: by the standard road (the CPU's fill
rules and the CPU's clip stage) and by the kit under another camera,
on the suite's fake device -- which hands core/raster the hardware's own
inputs, runs the cut-out fragment stage's own GLSL through Halcyon's
front-end for every fragment the rasteriser offers, and holds the depth
that stage writes to the clip stage's limit on every draw. NOTHING here
has run on a driver. Every test in sections A, C, D and E fails on the
tree before this round (the frame is declined, or the function is not
there).

    (A) the frame        a scene of cut-out materials -- a Principled
                         BSDF and a Halcyon Shader, an image's alpha and
                         a constant one, the material's Clip Threshold
                         and the global Alpha Threshold -- arms under
                         Transparency Sorted and A-Buffer, and its moving
                         frame is the standard road's at another camera,
                         the same bits; so do filtered images, painted
                         layers, patterns, a wire mesh, the frame's own
                         raster dials, two cut-outs on one plane, and a
                         frame with no opaque surface at all
    (B) the alpha test   fragment for fragment, the hardware's verdict is
                         the clip stage's own; the depth it writes is the
                         stage's tolerant limit, and the fake holds it to
                         that; a constant alpha is decided once, by the
                         stage's statements
    (C) what stays       blended layers are declined by name, and so is a
                         cut-out a geometry pass cannot test, or more
                         cut-outs than one pass binds textures for
    (D) the door         a second pass into the same depth buffer, a pass
                         that is its clear, and a driver that refuses the
                         cut-out program
    (E) the viewport     a moving view over cut-outs is a slice of the
                         hardware's, not a draft
    (F) neutrality       a frame without cut-outs is recorded, named and
                         drawn as it was

    python -m halcyon.tests.test_r257_cutouts
"""
import contextlib
import re
import sys
import traceback
import types

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_principled as P55
from . import test_r255_realtime as T
from . import test_r256_principled as P
from .scenebuild import _mesh_concat, cube, plane, sphere
from ..core import raster
from ..core import render as R
from ..core.scene import Material, ObjectInfo, principled_shaded_alpha
from ..gpu import device
from ..gpu import gbuffer as GB
from ..gpu import material as GM
from ..gpu import realtime as RTM
from ..gpu import shade as GS
from ..shaders.compiler import try_compile

FAILS = []
W, H = T.W, T.H


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ scenes

#: the Material fields the exporter writes for a cut-out
_CLIP = {'alpha_mode': 'CLIP', 'alpha_clip': 0.5, 'has_alpha': True,
         'alpha_why': 'its alpha socket is linked'}
_BLEND = {'alpha_mode': 'BLEND', 'has_alpha': True,
          'alpha_why': 'its alpha socket is linked'}


def _master(image=P._CUT, opacity=('cut', 1), colour=True, **sockets):
    """A Halcyon Shader whose Opacity is an image's alpha (a link), or a
    number; its Diffuse Color the image's colour unless told otherwise.
    `sockets` sets others (underscores for spaces; a list links)."""
    node = P55._master('m', (0.9, 0.8, 0.3, 1.0))
    extra = [image] if (colour or isinstance(opacity, (tuple, list))) else []
    for s in node['inputs']:
        if s['name'] == 'Opacity':
            if isinstance(opacity, (tuple, list)):
                s['link'] = list(opacity)
            else:
                s['default'] = float(opacity)
        if s['name'] == 'Diffuse Color' and colour:
            s['link'] = ['cut', 0]
        key = s['name'].replace(' ', '_')
        if key in sockets:
            v = sockets[key]
            if isinstance(v, list):
                s['link'] = v
            else:
                s['default'] = v
    return P._tree(node, *extra)


def _quad(centre, half, mat, obj):
    """A horizontal card, two triangles."""
    cx, cy, cz = centre
    v = np.array([[cx - half, cy - half, cz], [cx + half, cy - half, cz],
                  [cx + half, cy + half, cz], [cx - half, cy + half, cz]],
                 np.float32)
    n = np.tile(np.array([[0.0, 0.0, 1.0]], np.float32), (4, 1))
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    return (v, n, uv, np.array([[0, 1, 2], [0, 2, 3]], np.int32), mat, obj)


_GARDEN = ('Floor', 'Leaves', 'Crate', 'Bead', 'Block', 'Card', 'Ghost',
           'Plain')


def _garden(st, card_z=0.0, **over):
    """The scene this round is about, eight materials on eight objects:

      0 Floor   opaque (the demo scene's own textured floor)
      1 Leaves  a ball: a Principled BSDF, an image whose alpha takes
                every value on Alpha, Clip Threshold 0.5
      2 Crate   a box: a Halcyon Shader, an image's 0-or-1 alpha on
                Opacity, Clip Threshold 0.5
      3 Bead    a ball: a Principled BSDF at a constant Alpha 0.7 --
                there, whole
      4 Block   a box: a Halcyon Shader at a constant Opacity 0.8 --
                there, whole
      5 Card    a card lying exactly ON the floor (the same plane): a
                Principled BSDF, the 0-or-1 image -- the tolerant limit
                decides it
      6 Ghost   a ball: a Principled BSDF at a constant Alpha 0.3 --
                absent
      7 Plain   a box: a material without a node tree at Opacity 0.6,
                Alpha Mode Clip -- there, whole

    `over` replaces a material: index -> (graph or None, fields);
    `card_z` lifts or sinks the card."""
    sc = T._scene(st)
    P._images(sc)
    mesh = _mesh_concat([
        plane(z=0.0, size=11.0, mat=0, obj=0),
        sphere(centre=(-1.3, 0.2, 1.0), radius=1.0, mat=1, obj=1),
        cube(centre=(1.4, -0.4, 0.9), size=1.8, mat=2, obj=2),
        sphere(centre=(0.3, -2.2, 0.6), radius=0.6, mat=3, obj=3),
        cube(centre=(-2.6, -1.8, 0.5), size=1.0, mat=4, obj=4),
        _quad((0.4, -3.6, float(card_z)), 0.9, 5, 5),
        sphere(centre=(2.9, -2.6, 0.5), radius=0.5, mat=6, obj=6),
        cube(centre=(-0.4, 2.2, 0.6), size=1.2, mat=7, obj=7)])
    mesh.smooth = np.isin(mesh.mat_index, (1, 3, 6))
    sc.mesh = mesh
    sc.objects = [ObjectInfo(name=n, index=i, location=(0, 0, 0),
                             matrix_world=np.eye(4, dtype=np.float32))
                  for i, n in enumerate(_GARDEN)]
    looks = {
        1: (P._cutout(P._SOFT), _CLIP),
        2: (_master(), _CLIP),
        3: (P._lone(P._principled(Alpha=0.7, base=(0.2, 0.7, 0.3, 1.0))),
            _CLIP),
        4: (P._master_at(0.8), {'opacity': 0.8, 'alpha_mode': 'CLIP',
                                'alpha_clip': 0.5}),
        5: (P._cutout(P._CUT), _CLIP),
        6: (P._lone(P._principled(Alpha=0.3)), _CLIP),
        7: (None, {'opacity': 0.6, 'alpha_mode': 'CLIP', 'alpha_clip': 0.5,
                   'diffuse': (0.8, 0.6, 0.1)}),
    }
    looks.update({int(k): v for k, v in over.items()})
    mats = [sc.materials[0]]
    for i in range(1, len(_GARDEN)):
        graph, fields = looks[i]
        m = Material(name=_GARDEN[i], index=i, graph=graph)
        for k, v in fields.items():
            setattr(m, k, v)
        mats.append(m)
    sc.materials = mats
    return sc


def _demo(st, graphs):
    """The demo scene (floor, ball, box) in `graphs`: material index ->
    graph, or (graph, Material fields) -- test_r256_principled's own."""
    sc = T._scene(st)
    P._images(sc)
    P._wear(sc, graphs)
    return sc


@contextlib.contextmanager
def _slow_ok():
    """The "hardware" here is NumPy: the slow-frame valve stays shut."""
    keep = RTM.SLOW_FRAME_MS
    RTM.SLOW_FRAME_MS = 1e12
    try:
        yield
    finally:
        RTM.SLOW_FRAME_MS = keep


def _cpu_ids(rec):
    for _tex, kind, payload in rec.notes.values():
        if kind == 'ids' and payload is not None:
            return payload
    return None


def _moving(label, build, expect_cuts=None, band=0, **kw):
    """A viewport refine of the scene `build(settings)` makes arms the
    real-time road, and its moving frame is the standard road's at
    another camera: THE SAME BITS, on a hardware G-buffer that holds the
    clip stage's triangle on every pixel.

    `band` is how many pixels of that frame the depth the stage itself
    writes may give to another triangle than the clip stage's limit does
    (float32 rounding at the last tolerated z step: RTM.CUT_BAND); None
    reports the number without holding it.

    Returns (facts, moving frame, device, hardware ids, scene, program)
    or None -- facts: (material, tested per fragment?, triangles) of
    each material in the cut-out pass."""
    try:
        st = T._settings(**kw)
        sc = build(st)
        with _slow_ok(), fakedevice.installed() as dev:
            kit, why, out, ref_a = T._armed(sc, st)
            check(f'{label}: the refine shaded on the driver',
                  R.LAST_GPU_VERDICT.get('engaged') is True,
                  str(R.LAST_GPU_VERDICT.get('why'))[:160])
            if not check(f'{label}: the refine arms the real-time road',
                         kit is not None, str(why)[:200]):
                return None
            cut = kit.cut
            facts = [] if cut is None else [
                (m[1], bool(m[2]), int(m[3])) for m in cut.materials]
            if expect_cuts is not None:
                check(f'{label}: ... with every cut-out that has a surface '
                      'in its cut-out pass, in material order',
                      [f[0] for f in facts] == list(expect_cuts), str(facts))
            n0 = len(dev.mesh['draws'])
            b0 = len(dev.mesh.get('band', ()))
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out, read_ids=True)
            got = device.read_target(out) if ok else None
            drawn = dev.mesh['draws'][n0:]
            edge = dev.mesh.get('band', [])[b0:]
            ref_b, rec_b, _f = T._frame(sc, st, T.CAM_B, record=True)
            share = RTM._differ_share(got, ref_b) if ok else 1.0
            check(f'{label}: its moving frame is the standard road\'s at '
                  'that camera, the same bits',
                  ok and np.array_equal(got[:, :, :3], ref_b[:, :, :3]),
                  f'{share * 100.0:.2f}% of pixels differ'
                  if ok else str(info)[:300])
            if ok:
                ish, gap = RTM._ids_share(info['ids'], _cpu_ids(rec_b))
                check(f'{label}: ... on the G-buffer the clip stage leaves '
                      'there, the same triangle and the same barycentrics '
                      'on every pixel',
                      ish == 0.0 and gap == 0.0,
                      f'{int(round(ish * W * H))} px differ, barycentric '
                      f'gap {gap:.1e}')
            check(f'{label}: ... a different picture from the refine',
                  float(np.abs(ref_a[:, :, :3] - ref_b[:, :, :3]).max())
                  > 0.03)
            check(f'{label}: ... opaque', ok and bool(
                (got[:, :, 3] == 1.0).all()))
            if cut is not None:
                check(f'{label}: one ids pass, then ONE cut-out pass on top '
                      'of it, never culled, in ascending triangle id',
                      len(drawn) == 2 and drawn[0][0] == 'HAL_RT_IDS'
                      and drawn[1] == (cut.program[0], int(cut.tris.size),
                                       'NONE')
                      and bool((np.diff(cut.tris) > 0).all()), str(drawn))
                if band is not None:
                    check(f'{label}: ... and the depth the stage writes '
                          'gives ' + ('every pixel' if not band else
                                      f'all but at most {band} pixels')
                          + ' to the triangle the clip stage\'s limit does',
                          len(edge) == 1 and edge[0] <= band, str(edge))
                else:
                    print(f'       ({edge} pixels of it are a float32 '
                          'rounding of the depth the stage writes)')
            res = (facts, got, dev, info.get('ids') if ok else None, sc,
                   None if cut is None else cut.program)
            kit.release()
            return res
    except Exception:                                           # noqa: BLE001
        check(f'{label}: runs', False, traceback.format_exc())
        return None


def _declined(label, build, expect, also=(), absent=(), **kw):
    """A viewport refine of `build(settings)` shades on the driver and
    the real-time road still declines the frame, by name."""
    try:
        st = T._settings(**kw)
        sc = build(st)
        with fakedevice.installed() as dev:
            kit, why, _out, _ref = T._armed(sc, st)
            check(f'{label}: the refine shaded on the driver',
                  R.LAST_GPU_VERDICT.get('engaged') is True,
                  str(R.LAST_GPU_VERDICT.get('why'))[:160])
            check(f'{label}: declined, by name',
                  kit is None and expect in str(why)
                  and all(a in str(why) for a in also)
                  and not any(a in str(why) for a in absent),
                  str(why)[:200])
            check(f'{label}: the panel says it',
                  RTM.LAST['status'] == 'refused'
                  and RTM.status(st).startswith(
                      'this frame navigates on drafts (')
                  and expect in RTM.status(st), RTM.status(st)[:160])
            check(f'{label}: no geometry was sent to the driver',
                  dev.mesh['draws'] == [] and dev.mesh['batches'] == 0)
            check(f'{label}: the road itself stays open',
                  RTM._session()['dead'] is None and RTM.enabled(st))
            if kit is not None:
                kit.release()
    except Exception:                                           # noqa: BLE001
        check(f'{label}: runs', False, traceback.format_exc())


# ------------------------------------------------------------ (A) the frame


def test_a1_a_scene_of_cut_outs_arms_under_sorted_and_a_buffer():
    """The brief's scene: a Principled BSDF and a Halcyon Shader, an
    image's alpha and a constant one, under both Transparency modes that
    have a punch-through stage."""
    for mode, label in (('SORTED', 'Transparency: Sorted'),
                        ('ABUFFER', 'Transparency: A-Buffer')):
        res = _moving(label, _garden,
                      expect_cuts=('Leaves', 'Crate', 'Bead', 'Block',
                                   'Card', 'Plain'),
                      transparency=mode)
        if res is None:
            continue
        facts, got, _dev, ids, sc, prog = res
        tested = {f[0]: f[1] for f in facts}
        frag = prog[2]
        check(f'{label}: an image\'s alpha is tested per fragment, a '
              'constant one that passes is drawn whole',
              tested == {'Leaves': True, 'Crate': True, 'Card': True,
                         'Bead': False, 'Block': False, 'Plain': False}
              and prog[0].startswith(RTM.CUT_NAME + '_'), str(tested))
        arms = re.findall(r'abs\(hal_mat - ([0-9.]+)\) < 0\.5', frag)
        check(f'{label}: the pass reads the triangle\'s material and takes '
              'that material\'s test: an arm for each tested one, none for '
              'the ones drawn whole',
              arms == ['1.0', '2.0', '5.0']
              and 'hal_tri_data(hal_tri).x' in frag, str(arms))
        law = 'float hal_pw = max(1.0 - hal_pa, 0.0);'
        cuts = [m.start() for m in re.finditer(r'abs\(hal_mat - ', frag)]
        cuts.append(len(frag))
        check(f'{label}: the Principled BSDF\'s arms test the value the '
              'shading law will, the Halcyon Shader\'s the socket\'s',
              len(cuts) == 4
              and [law in frag[cuts[i]:cuts[i + 1]] for i in range(3)]
              == [True, False, True])
        # the holes are in the picture: the same frame with every
        # surface solid is another picture
        st2 = T._settings(transparency='NONE')
        with fakedevice.installed():
            solid, _r, _f = T._frame(_garden(st2), st2, T.CAM_B)
        check(f'{label}: the holes are in the moving frame (Transparency: '
              'None is another picture)',
              float(np.abs(got[:, :, :3] - solid[:, :, :3]).max()) > 0.03
              and RTM._differ_share(got, solid) > 0.01,
              f'{RTM._differ_share(got, solid) * 100.0:.1f}% of pixels')
        tri = np.round(ids[:, :, 3]).astype(np.int64)
        mi = np.where(tri >= 0, sc.mesh.mat_index[np.clip(tri, 0, None)], -1)
        seen = {int(m): int((mi == m).sum()) for m in np.unique(mi)}
        check(f'{label}: every cut-out with a surface is in the hardware '
              'G-buffer, the absent one is not',
              all(seen.get(m, 0) > 20 for m in (1, 2, 3, 4, 5, 7))
              and 6 not in seen, str(seen))
        on_floor = (mi == 5)
        check(f'{label}: the card lying ON the floor is promoted where its '
              'alpha passes, and the floor shows through its holes',
              int(on_floor.sum()) > 40 and bool((mi == 0).sum() > 400),
              f'{int(on_floor.sum())} px of the card')


def test_a2_the_two_thresholds():
    """The material's Clip Threshold and the global Alpha Threshold, as
    the clip stage applies them: the global one first (below it the
    alpha is zero), then the material's own."""
    base = _moving('Clip Threshold 0.5 (the yardstick)', _garden,
                   transparency='SORTED')
    for thr in (0.2, 0.8):
        res = _moving(
            f'Clip Threshold {thr} on the Principled BSDF and the Halcyon '
            'Shader',
            lambda st, t=thr: _garden(
                st, **{'1': (P._cutout(P._SOFT), dict(_CLIP, alpha_clip=t)),
                       '2': (_master(P._SOFT), dict(_CLIP, alpha_clip=t))}),
            transparency='SORTED')
        if res is not None and base is not None:
            check(f'... and a threshold of {thr} cuts other holes than 0.5',
                  float(np.abs(res[1][:, :, :3] - base[1][:, :, :3]).max())
                  > 0.03)
    for mode in ('SORTED', 'ABUFFER'):
        res = _moving(
            f'Alpha Threshold 0.75 over Clip Thresholds of 0.5 ({mode})',
            _garden, expect_cuts=('Leaves', 'Crate', 'Block', 'Card'),
            transparency=mode, alpha_threshold=0.75)
        if res is not None and base is not None:
            check('... the global threshold takes the surfaces under it '
                  'whole (Alpha 0.7, Opacity 0.6) and thins the leaves',
                  float(np.abs(res[1][:, :, :3] - base[1][:, :, :3]).max())
                  > 0.03)
    _moving('Alpha Threshold 0.3 under a Clip Threshold of 0.6 (the '
            'material\'s own decides)',
            lambda st: _garden(
                st, **{'1': (P._cutout(P._SOFT), dict(_CLIP, alpha_clip=0.6)),
                       '2': (_master(P._SOFT), dict(_CLIP, alpha_clip=0.6))}),
            transparency='SORTED', alpha_threshold=0.3)


def test_a3_the_alphas_a_cut_out_is_made_of():
    """Each on the demo scene's ball and box, floor opaque."""
    floor = P._lone(P._principled(base=(0.6, 0.6, 0.55, 1.0)))
    looks = (
        ('test_r256_principled\'s own scene (two Principled cut-outs)',
         {0: floor, 1: (P._cutout(P._SOFT), _CLIP),
          2: (P._cutout(Base_Color=(0.2, 0.4, 0.8, 1.0)), _CLIP)}, {}),
        ('a filtered image (Linear) on both nodes',
         {1: (P._lone(P._principled(Alpha=['cut', 1], Base_Color=['cut', 0]),
                      P._image('cut', 'r256_soft', 'Linear')), _CLIP),
          2: (_master(P._image('cut', 'r256_soft', 'Linear')), _CLIP)},
         {'tex_filter': 'BILINEAR'}),
        ('the N64\'s three-point filter',
         {1: (P._cutout(P._SOFT), _CLIP), 2: (_master(P._SOFT), _CLIP)},
         {'tex_filter': 'N64_3POINT'}),
        ('a painted layer\'s alpha (the Color Attribute node)',
         {1: (P._lone(P._principled(Alpha=['vc', 1]), P._PAINT), _CLIP),
          2: (_with(_master(P._CUT, opacity=('vc', 1), colour=False),
                    P._PAINT), _CLIP)}, {}),
        ('a chain of Math nodes over the image (a binary alpha on a Blend '
         'material rides the same road, unasked)',
         {1: (P._lone(P._principled(Alpha=['math', 0]),
                      P._math('GREATER_THAN', ['cut', 1], 0.35), P._SOFT),
              _BLEND),
          2: (_with(_master(P._SOFT, opacity=('math', 0)),
                    P._math('MULTIPLY', ['cut', 1], 1.4)), _CLIP)}, {}),
    )
    for label, graphs, kw in looks:
        if 'painted' in label:
            with P._painted():
                _moving(label, lambda st, g=graphs: _demo(st, g),
                        transparency='SORTED', **kw)
        else:
            _moving(label, lambda st, g=graphs: _demo(st, g),
                    transparency='SORTED', **kw)


def _with(graph, *nodes):
    """`graph` with more nodes in it."""
    for n in nodes:
        graph['nodes'][n['id']] = n
    return graph


def test_a4_the_frames_dials():
    """The raster's own dials reach the cut-out pass as they reach the
    ids pass: the same vertex stage, the same depth steps."""
    for label, kw, band in (
            ('backface culling (the cut-outs are never culled, as in the '
             'clip stage)', {'backface_cull': True}, 0),
            ('a 16-bit z-buffer', {'depth_precision': 16}, 0),
            ('a 32-bit z-buffer', {'depth_precision': 32}, 0),
            # the snapped card and the snapped floor are no longer one
            # plane: where the card falls behind by the last tolerated z
            # step, the stage's float32 depth may round the other way
            ('vertex snap', {'vertex_snap': True, 'vertex_snap_grid': 2.0},
             4),
            ('the Direct3D pixel centre', {'pixel_center': 'INTEGER_D3D'},
             0),
            ('fog', {'fog': True}, 0),
            ('vertex-rate shading (the corner light is the CPU\'s, the '
             'holes the hardware\'s)', {'shading_rate': 'VERTEX'}, 0),
            ('face-rate shading', {'shading_rate': 'FACE'}, 0),
            ('ray-traced shadows', {'shadow_default': 'RAY'}, 0),
            ('ordered dither at 15 bits', {'dither': 'BAYER4',
                                           'color_depth': '15'}, 0)):
        res = _moving(label, _garden, transparency='SORTED', band=band, **kw)
        if res is not None and 'culling' in label:
            drawn = res[2].mesh['draws']
            check('... while the opaque triangles are',
                  any(d[0] == 'HAL_RT_IDS' and d[2] == 'BACK'
                      for d in drawn), str(drawn[-3:]))


def test_a5_generated_and_object_coordinates():
    """A procedural cut-out: the chain reads Generated coordinates, which
    the pass takes from the per-object tables the frame passes bake."""
    def texco(out):
        return {'id': 'tc', 'bl_idname': 'ShaderNodeTexCoord', 'props': {},
                'inputs': [],
                'outputs': [{'name': n, 'type': 'VECTOR'} for n in (
                    'Generated', 'Normal', 'UV', 'Object', 'Camera',
                    'Window', 'Reflection')]}

    def sep(link):
        return {'id': 'sep', 'bl_idname': 'ShaderNodeSeparateXYZ',
                'props': {},
                'inputs': [P._sk('Vector', 'VECTOR', [0, 0, 0], link)],
                'outputs': [{'name': n, 'type': 'VALUE'}
                            for n in ('X', 'Y', 'Z')]}

    for label, out in (('Generated', 0), ('Object', 3), ('UV', 2)):
        graphs = {
            1: (P._lone(P._principled(Alpha=['math', 0]),
                        P._math('GREATER_THAN', ['sep', 2 if out != 2 else 1],
                                0.5 if out != 3 else 1.1),
                        sep(['tc', out]), texco(out)), _CLIP),
            2: (_with(_master(P._CUT, opacity=('math', 0), colour=False),
                      P._math('GREATER_THAN', ['sep', 0],
                              0.4 if out != 3 else 1.3),
                      sep(['tc', out]), texco(out)), _CLIP)}
        _moving(f'{label} coordinates behind the alpha',
                lambda st, g=graphs: _demo(st, g), transparency='SORTED')


def _node(idname, ins, outs, props=None):
    return {'id': 't', 'bl_idname': idname, 'props': props or {},
            'inputs': ins,
            'outputs': [{'name': n, 'type': k} for n, k in outs]}


def _pattern(name):
    """A Halcyon pattern node from the table its class is built from
    (nodes/pattern_nodes.SPECS): (node, the index of its last number
    output, or of its colour)."""
    from .test_render import _pattern_specs
    kinds = {'NodeSocketFloat': 'VALUE', 'NodeSocketColor': 'RGBA',
             'NodeSocketVector': 'VECTOR'}
    for cls, _label, _cat, _doc, sockets, props, outputs in _pattern_specs():
        if cls != name:
            continue
        ins = [P._sk(sn, kinds[k], (list(d) if isinstance(d, tuple) else d)
                     if d is not None else [0, 0, 0])
               for k, sn, d in sockets]
        node = {'id': 't', 'bl_idname': f'HALCYON_{cls}Node',
                'props': {k: v[1] for k, v in props.items()}, 'inputs': ins,
                'outputs': [{'name': n, 'type': kinds[k]}
                            for k, n in outputs]}
        idx = max([i for i, (k, _n) in enumerate(outputs)
                   if k == 'NodeSocketFloat'] or [0])
        return node, idx
    raise KeyError(name)


_GEO_OUTS = [('Position', 'VECTOR'), ('Normal', 'VECTOR'),
             ('Tangent', 'VECTOR'), ('True Normal', 'VECTOR'),
             ('Incoming', 'VECTOR'), ('Parametric', 'VECTOR'),
             ('Backfacing', 'VALUE'), ('Pointiness', 'VALUE'),
             ('Random Per Island', 'VALUE')]


def _behind_alpha(node, idx, thr=0.5):
    """The demo scene's ball as a cut-out whose Alpha is Greater Than
    (output `idx` of `node`, `thr`)."""
    return {1: (P._lone(P._principled(Alpha=['math', 0]),
                        P._math('GREATER_THAN', ['t', idx], thr), node),
                _CLIP)}


def test_a6_procedural_alphas_and_what_a_fragment_knows():
    """A cut-out need not be an image: a pattern over Generated
    coordinates, a per-object value, a wire mesh. (Swept wider for the
    write-up -- every pattern node the engine has: docs-dev/r257.)"""
    for name in ('Marble', 'Cells', 'FurTufts', 'Brick', 'Noise', 'Weave'):
        node, idx = _pattern(name)
        _moving(f'the {name} pattern behind the alpha',
                lambda st, g=_behind_alpha(node, idx): _demo(st, g),
                transparency='SORTED')
    sk = P._sk
    _moving('Blender\'s Checker behind the alpha',
            lambda st: _demo(st, _behind_alpha(_node(
                'ShaderNodeTexChecker',
                [sk('Vector', 'VECTOR', [0, 0, 0]),
                 sk('Color1', 'RGBA', [.9, .9, .9, 1]),
                 sk('Color2', 'RGBA', [.1, .1, .1, 1]),
                 sk('Scale', 'VALUE', 5.0)],
                [('Color', 'RGBA'), ('Fac', 'VALUE')]), 1)),
            transparency='SORTED')
    _moving('a value per object (the triangle\'s own texel)',
            lambda st: _demo(st, _behind_alpha(_node(
                'HALCYON_RandomPerObjectNode', [],
                [('Value', 'VALUE'), ('Color', 'RGBA')]), 0)),
            transparency='SORTED')
    res = _moving('a wire mesh: the Wireframe node in world units (the '
                  'triangle and its barycentrics)',
                  lambda st: _demo(st, _behind_alpha(_node(
                      'ShaderNodeWireframe', [sk('Size', 'VALUE', 0.05)],
                      [('Fac', 'VALUE')], {'use_pixel_size': False}), 0)),
                  transparency='SORTED')
    if res is not None:
        tri = np.round(res[3][:, :, 3]).astype(np.int64)
        kept = int(((tri >= 0) & (res[4].mesh.mat_index[
            np.clip(tri, 0, None)] == 1)).sum())
        check('... and the wires are there, with the floor between them',
              40 < kept < 500, f'{kept} px of the ball')
    # what a fragment of a geometry pass does not know, by name
    for label, node, idx, expect in (
            ('a pattern that moves with the clock (Plasma)',
             _pattern('Plasma')[0], _pattern('Plasma')[1],
             'a per-frame value (hal_time)'),
            ('the view direction (Layer Weight)',
             _node('ShaderNodeLayerWeight',
                   [sk('Blend', 'VALUE', .5), sk('Normal', 'VECTOR',
                                                 [0, 0, 0])],
                   [('Fresnel', 'VALUE'), ('Facing', 'VALUE')]), 1,
             'the view direction (hal_V)'),
            ('Backfacing (a plane test against the eye)',
             _node('ShaderNodeNewGeometry', [], _GEO_OUTS), 6,
             "the eye's position (hal_eye)"),
            ('Random Per Island (a per-triangle table of the frame plan)',
             _node('ShaderNodeNewGeometry', [], _GEO_OUTS), 8,
             'the per-triangle table'),
            ('the Wireframe node in pixels (the corners\' screen '
             'positions)',
             _node('ShaderNodeWireframe', [sk('Size', 'VALUE', 1.5)],
                   [('Fac', 'VALUE')], {'use_pixel_size': True}), 0,
             "the corners' screen positions")):
        _declined(label, lambda st, g=_behind_alpha(node, idx): _demo(st, g),
                  "cut-out 'P1'", also=(expect,), transparency='SORTED')


def _cards(st, looks, apart=0.0, order=((2, 1), (1, 2))):
    """A floor and two overlapping horizontal cards a hand above it,
    `apart` between their planes. `order` is (material, object) of the
    first card's triangles and of the second's: by default the EARLIER
    triangles wear the HIGHER material index. `looks`: material index ->
    (graph, Material fields)."""
    sc = T._scene(st)
    P._images(sc)
    mesh = _mesh_concat([
        plane(z=0.0, size=11.0, mat=0, obj=0),
        _quad((0.0, -2.5, 0.8), 1.0, *order[0]),
        _quad((1.2, -2.1, 0.8 + apart), 1.0, *order[1])])
    mesh.smooth = np.zeros(len(mesh.tris), bool)
    sc.mesh = mesh
    sc.objects = [ObjectInfo(name=n, index=i, location=(0, 0, 0),
                             matrix_world=np.eye(4, dtype=np.float32))
                  for i, n in enumerate(('Floor', 'First', 'Second'))]
    mats = [sc.materials[0]]
    for i in (1, 2):
        graph, fields = looks[i]
        m = Material(name=f'M{i}', index=i, graph=graph)
        for k, v in fields.items():
            setattr(m, k, v)
        mats.append(m)
    sc.materials = mats
    return sc


#: two constant cut-outs, drawn whole (a Principled BSDF and a Halcyon
#: Shader), and two whose alpha is an image's
_WHOLE = {1: (P._lone(P._principled(Alpha=0.7, base=(0.2, 0.7, 0.3, 1.0))),
              _CLIP),
          2: (P._master_at(0.8), {'opacity': 0.8, 'alpha_mode': 'CLIP',
                                  'alpha_clip': 0.5})}
_HOLED = {1: (P._cutout(P._SOFT), _CLIP), 2: (_master(), _CLIP)}


def test_a7_two_cut_outs_at_one_depth_go_to_the_lowest_triangle():
    """core/raster's tie rule: of two fragments at ONE depth the lowest
    triangle id stays -- whatever materials the two wear. Decals on one
    plane tie at any z bits, and at 16 bits so do two layers inside one
    z step. The hardware keeps the first drawn of equals, so the rule is
    the batch's order: one pass over every cut-out triangle in ascending
    id (a pass a material would hand these pixels to the lower MATERIAL
    index -- the cards below wear them against the triangle order)."""
    for bits in (16, 24):
        for what, looks in (('drawn whole', _WHOLE),
                            ('tested per fragment', _HOLED)):
            label = (f'two cards on one plane, {what}, {bits} z bits')
            res = _moving(label, lambda st, g=looks: _cards(st, g),
                          transparency='SORTED', depth_precision=bits)
            if res is None:
                continue
            facts, _got, _dev, ids, sc, _prog = res
            tri = np.round(ids[:, :, 3]).astype(np.int64)
            mi = np.where(tri >= 0,
                          sc.mesh.mat_index[np.clip(tri, 0, None)], -1)
            seen = {int(m): int((mi == m).sum()) for m in (1, 2)}
            check(f'{label}: both materials are in the pass and in the '
                  'picture', [f[0] for f in facts] == ['M1', 'M2']
                  and min(seen.values()) > 30, str(seen))
    # the materials' triangles interleave: card, card, and the first
    # material again on a third object
    def three(st):
        sc = _cards(st, _HOLED)
        more = _quad((-1.2, -2.0, 0.8), 1.0, 2, 3)
        sc.mesh = _mesh_concat([
            plane(z=0.0, size=11.0, mat=0, obj=0),
            _quad((0.0, -2.5, 0.8), 1.0, 2, 1),
            _quad((1.2, -2.1, 0.8), 1.0, 1, 2), more])
        sc.mesh.smooth = np.zeros(len(sc.mesh.tris), bool)
        sc.objects.append(ObjectInfo(name='Third', index=3,
                                     location=(0, 0, 0),
                                     matrix_world=np.eye(4, dtype=np.float32)))
        return sc

    res = _moving('three cards on one plane, the two materials\' triangles '
                  'interleaved', three, transparency='SORTED')
    if res is not None:
        mats = np.asarray(res[4].mesh.mat_index)
        check('... (the yardstick: material 2, then 1, then 2 again in '
              'triangle order)', mats.tolist()[-6:] == [2, 2, 1, 1, 2, 2],
              str(mats.tolist()[-6:]))
    # 16 bits: two cut-out layers a hair apart share a z step
    res = _moving('two cards 3 mm apart at 16 z bits (inside one z step: '
                  'the same tie)',
                  lambda st: _cards(st, _WHOLE, apart=0.003),
                  transparency='SORTED', depth_precision=16)
    # at 32 bits nothing rounds the depth: where two cards share a plane
    # the nearer is float32 noise -- the CPU's here, a card's own there
    _moving('two cards on one plane at 32 z bits (no z step: the order is '
            'rounding, and the fake stands on the CPU\'s)',
            lambda st: _cards(st, _WHOLE), band=None, transparency='SORTED',
            depth_precision=32)


def test_a8_a_frame_with_no_opaque_surface():
    """Every surface a cut-out: the opaque pass has no triangle. It is
    then its clear and nothing else -- no batch is asked of the driver
    for no vertices -- and the cut-out pass draws on top of the clear."""
    graphs = {0: (P._cutout(P._CUT), _CLIP), 1: (P._cutout(P._SOFT), _CLIP),
              2: (_master(), _CLIP)}
    res = _moving('all three materials of the demo scene are cut-outs',
                  lambda st: _demo(st, graphs), transparency='SORTED')
    if res is None:
        return
    facts, _got, dev, ids, sc, _prog = res
    check('... the ids pass drew no triangle (its clear alone), the '
          'cut-out pass all of them',
          dev.mesh['draws'][-2][:2] == ('HAL_RT_IDS', 0)
          and dev.mesh['draws'][-1][1] == len(sc.mesh.tris)
          and len(facts) == 3, str(dev.mesh['draws'][-2:]))
    check('... one batch was built for the frame, not two',
          dev.mesh['batches'] == 1, str(dev.mesh['batches']))
    tri = np.round(ids[:, :, 3]).astype(np.int64)
    check('... and the sky shows through the floor\'s holes',
          0.02 < float(np.mean(tri < 0)) < 0.98,
          f'{float(np.mean(tri < 0)) * 100.0:.0f}% of the frame is empty')


# -------------------------------------------------------- (B) the alpha test


@contextlib.contextmanager
def _clip_stage_spy():
    """Every answer core/render._promote_clip's alpha test gives while a
    frame renders: (triangle ids, barycentrics, kept) per call, the
    clip stage's own closure asked by the CPU rasteriser."""
    seen = []
    real = raster.rasterize

    def spy(*a, **kw):
        test = kw.get('frag_test')
        if test is not None:
            def answered(tri_ids, px, py, bary, front, _t=test):
                keep = _t(tri_ids, px, py, bary, front)
                seen.append((np.array(tri_ids, np.int64),
                             np.array(bary, np.float32),
                             np.array(keep, bool)))
                return keep
            kw = dict(kw, frag_test=answered)
        return real(*a, **kw)

    raster.rasterize = spy
    try:
        yield seen
    finally:
        raster.rasterize = real


def _verdicts(label, build, least=200, **kw):
    """Fragment for fragment: what the clip stage kept at CAM_B, against
    what the hardware's fragment stage keeps of the same fragments."""
    try:
        st = T._settings(**kw)
        sc = build(st)
        with _slow_ok(), fakedevice.installed():
            kit, why, _out, _ref = T._armed(sc, st)
            if not check(f'{label}: arms', kit is not None, str(why)[:200]):
                return
            R._CLIP_CACHE.clear()
            with _clip_stage_spy() as seen:
                T._frame(sc, st, T.CAM_B)
            if not check(f'{label}: the clip stage tested fragments',
                         len(seen) > 0):
                kit.release()
                return
            tri = np.concatenate([s[0] for s in seen])
            bary = np.concatenate([s[1] for s in seen])
            kept = np.concatenate([s[2] for s in seen])
            mats = np.asarray(sc.mesh.mat_index)[tri]
            cut = kit.cut
            _n, _v, frag, spec = cut.program
            drawn = sorted(m[0] for m in cut.materials)
            sel = np.isin(mats, drawn)
            uni = {'hal_m0': (1.0, 0.0, 0.0, 0.0),
                   'hal_m1': (0.0, 1.0, 0.0, 0.0),
                   'hal_m2': (0.0, 0.0, 1.0, 0.0),
                   'hal_m3': (0.0, 0.0, 0.0, 1.0),
                   'hal_view': (float(W), float(H), 0.0, 0.0),
                   'hal_yflip': 1.0, 'hal_zq': 0.0}
            uni.update(cut.uniforms)
            # the ONE program, handed every fragment of every material
            # the pass draws: it finds each fragment's own test itself
            hw, _c, _d = RTM.run_cut_fragment(
                frag, spec, tri[sel], bary[sel], uni,
                {k: v.pixels for k, v in cut.samplers.items()})
            total = int(sel.sum())
            wrong = int((hw != kept[sel]).sum())
            both = int((hw & kept[sel]).sum())
            each = {m[1]: (int((mats[sel] == m[0]).sum()),
                           int((hw != kept[sel])[mats[sel] == m[0]].sum()))
                    for m in cut.materials}
            rest = ~sel
            check(f'{label}: the hardware\'s verdict is the clip stage\'s, '
                  'fragment for fragment',
                  total >= least and wrong == 0,
                  f'{wrong} of {total} fragments differ ({both} kept by '
                  'both)')
            check(f'{label}: ... both kept some and dropped some',
                  0 < both < total, f'{both} of {total}')
            check(f'{label}: ... every material of the pass among them',
                  all(n > 0 and w == 0 for n, w in each.values()), str(each))
            check(f'{label}: ... and a material that is not in the pass has '
                  'no fragment the stage kept',
                  not bool(kept[rest].any()),
                  f'{int(kept[rest].sum())} kept without a pass')
            kit.release()
    except Exception:                                           # noqa: BLE001
        check(f'{label}: runs', False, traceback.format_exc())


def test_b1_fragment_for_fragment_the_verdict_is_the_clip_stages():
    _verdicts('the scene of section A', _garden, transparency='SORTED')
    _verdicts('... under an Alpha Threshold of 0.75', _garden,
              transparency='SORTED', alpha_threshold=0.75)
    _verdicts('... at Clip Thresholds of 0.2 and 0.8',
              lambda st: _garden(
                  st, **{'1': (P._cutout(P._SOFT), dict(_CLIP, alpha_clip=0.2)),
                         '2': (_master(P._SOFT), dict(_CLIP, alpha_clip=0.8))}),
              transparency='SORTED')
    _verdicts('... filtered (Linear)',
              lambda st: _garden(
                  st, **{'1': (P._lone(P._principled(
                      Alpha=['cut', 1], Base_Color=['cut', 0]),
                      P._image('cut', 'r256_soft', 'Linear')), _CLIP),
                      '2': (_master(P._image('cut', 'r256_soft', 'Linear')),
                            _CLIP)}),
              transparency='SORTED', tex_filter='BILINEAR')


def test_b2_an_alpha_at_the_threshold_is_the_shading_laws():
    """R256 found that a Principled BSDF's alpha reaches the shading law
    as 1 - (1 - a), which is not a in float32 below one half: an alpha
    EQUAL to the Clip Threshold is kept by `a >= t` and zeroed by the
    law. The clip stage tests the law's value since; so does the pass --
    in its fragment stage for a linked alpha, on the one float for a
    constant."""
    a = np.float32(np.linspace(0.0, 1.0, 20001))
    law = principled_shaded_alpha(a)
    check('the law\'s value is not the socket\'s for many of the alphas '
          'below one half, and is it from there up (the yardstick)',
          float(np.mean(law[a < 0.5] != a[a < 0.5])) > 0.2
          and np.array_equal(law[a >= 0.5], a[a >= 0.5]),
          f'{float(np.mean(law[a < 0.5] != a[a < 0.5])) * 100.0:.0f}% of '
          'them')
    for thr in (0.2, 0.4, 0.5, 0.7):
        for at in (0.0, 0.3):
            ok = True
            for principled in (False, True):
                parts = {'blocks': [], 'samplers': [],
                         'statements': '    float hal_cut = hal_alpha_in;\n'}
                _n, _v, frag, spec, _t = RTM.cut_program(
                    [(0, parts, principled, at, thr)])
                spec = dict(spec, floats=spec['floats'] + ['hal_alpha_in'])
                prog, err = try_compile(RTM.cut_fragment_source(frag, spec),
                                        'GLSL')
                if prog is None:
                    check(f'the test compiles ({thr}, {at})', False, str(err))
                    ok = False
                    continue
                vals = np.concatenate([a, np.float32([thr, at, np.nan,
                                                      -1.0, 2.0])])
                n = vals.size
                u = {'hal_alpha_in': vals,
                     'hal_tid': np.zeros(n, np.float32),
                     'hal_b': np.tile(np.float32([[1, 0, 0]]), (n, 1)),
                     'hal_zw': np.tile(np.float32([[0, 1]]), (n, 1)),
                     'hal_yflip': np.ones(n, np.float32),
                     'hal_zq': np.zeros(n, np.float32)}
                for k in ('hal_m0', 'hal_m1', 'hal_m2', 'hal_m3',
                          'hal_view'):
                    u[k] = np.zeros((n, 4), np.float32)
                _outs, disc = prog.run(u, {}, n)
                hw = ~np.asarray(disc, bool).reshape(n)
                # core/render._promote_clip's statements, on the array
                c = vals.copy()
                if principled:
                    c = principled_shaded_alpha(c)
                if at > 0.0:
                    c = np.where(c >= at, c, 0.0)
                want = c >= np.float32(max(thr, 1e-6))
                const = np.array([RTM.cut_keeps_constant(
                    float(v), principled, at, thr) for v in vals[-5:]])
                ok = ok and np.array_equal(hw, want) \
                    and np.array_equal(const, want[-5:])
            check(f'Clip Threshold {thr}, Alpha Threshold {at}: the '
                  'fragment stage and the constant rule give the clip '
                  'stage\'s verdict on 20,006 alphas, both nodes', ok)
    check('Alpha 0.2 at Clip Threshold 0.2 on a Principled BSDF is not '
          'there, on a Halcyon Shader it is (R256\'s corner)',
          RTM.cut_keeps_constant(0.2, True, 0.0, 0.2) is False
          and RTM.cut_keeps_constant(0.2, False, 0.0, 0.2) is True)


def _depths(frag_ids, frag_cut, z, w, bits):
    """(the depth the ids pass writes, the depth a cut-out pass writes)
    for fragments at ndc z, through the front-end."""
    n = z.size
    u = {'hal_zw': np.stack([z * w, w], 1).astype(np.float32),
         'hal_b': np.tile(np.float32([[0.25, 0.25, 0.5]]), (n, 1)),
         'hal_tid': np.zeros(n, np.float32),
         'hal_zq': np.full(n, RTM.zq_steps(bits), np.float32)}
    out = []
    for frag in (frag_ids, frag_cut):
        src = ('uniform vec2 hal_zw;\nuniform vec3 hal_b;\n'
               'uniform float hal_tid;\nuniform float hal_zq;\n'
               'out vec4 Color;\n'
               + frag.replace('void main()\n{', 'void main()\n{\n'
                              '    float gl_FragDepth;', 1)
               .rstrip().rstrip('}')
               + '    Color = vec4(gl_FragDepth, 0.0, 0.0, 1.0);\n}\n')
        prog, err = try_compile(src, 'GLSL')
        if prog is None:
            raise AssertionError(err)
        outs, _d = prog.run(u, {}, n)
        out.append(np.asarray(outs['Color'], np.float32).reshape(n, 4)[:, 0])
    return out


def test_b3_the_depth_a_cut_out_writes_is_the_tolerant_limit():
    """The clip stage keeps a cut-out fragment at depth z over an opaque
    one at D where z < abuf_depth_limit(D), and between two cut-outs the
    nearer. The hardware has one LESS test: the cut-out writes its depth
    moved nearer by the tolerance.

    Both stages round a depth to the frame's z steps with the ids pass's
    own statements (test_r255_realtime's l2 holds those to
    core/raster.quantize_depth); the depths compared here are the ones
    those statements wrote, so what is measured is the offset alone."""
    _n, _v, frag_ids, _s = RTM.mesh_program(False, False)
    _n, _v, frag_cut, _s, _t = RTM.cut_program()
    rng = np.random.default_rng(257)
    n = 6000
    rel = float(raster.ABUF_DEPTH_TOL_REL)
    ab = float(raster.ABUF_DEPTH_TOL_ABS)
    for bits in (32, 24, 16):
        # opaque depths over the range, most of them where a perspective
        # frame keeps its surfaces (near ndc 1); the vertex stage keeps
        # every depth inside [-1, 1]
        d0 = np.where(rng.random(n) < 0.7,
                      0.9999 - rng.random(n) * 0.06,
                      rng.random(n) * 1.9 - 0.95).astype(np.float32)
        w = (rng.random(n) * 9.0 + 0.5).astype(np.float32)
        tol = np.abs(d0) * rel + ab
        # candidates from three tolerances (or three z steps, where a
        # step is the wider) in front of the surface to three behind it
        step = 2.0 / RTM.zq_steps(bits) if bits < 32 else 0.0
        z1 = (d0 + (rng.random(n) * 6.0 - 3.0)
              * np.maximum(tol, step)).astype(np.float32)
        try:
            g_o, f_on = _depths(frag_ids, frag_cut, d0, w, bits)
            g_c, f_c = _depths(frag_ids, frag_cut, z1, w, bits)
        except Exception:                                       # noqa: BLE001
            check(f'{bits} bits: the stages compile and run', False,
                  traceback.format_exc())
            continue
        # the ndc depth each fragment stands at, as its stage rounded it
        # (the ids pass writes d / 2, d = z / 2 + 1 / 2)
        zo = (g_o * np.float32(4.0) - np.float32(1.0)).astype(np.float32)
        zc = (g_c * np.float32(4.0) - np.float32(1.0)).astype(np.float32)
        lim = raster.abuf_depth_limit(zo)
        want = zc < lim
        hw = f_c < g_o
        # the limit is float32 arithmetic on a value near one: where a
        # fragment sits within a few steps of it either answer is the
        # limit's own rounding (RTM.CUT_BAND: the width the fake holds
        # every cut-out draw to)
        edge = np.abs(zc.astype(np.float64) - lim.astype(np.float64)) \
            <= RTM.CUT_BAND
        off = hw != want
        check(f'{bits} bits: nearer than the limit is kept, behind it is '
              'not -- the clip stage\'s answer wherever the fragment is not '
              f'within {RTM.CUT_BAND:g} of the limit itself',
              not bool((off & ~edge).any()) and int(want.sum()) > n // 5
              and int((~want).sum()) > n // 5,
              f'{int((off & ~edge).sum())} wrong; {int(off.sum())} of '
              f'{int(edge.sum())} at the limit go the other way')
        # the modelled contact: a cut-out ON the opaque surface
        check(f'{bits} bits: a cut-out lying ON an opaque surface is kept '
              '(the contact the tolerance is for)',
              bool((f_on < g_o).all()))
        behind = np.minimum(d0 + 4.0 * tol + step, 1.0).astype(np.float32)
        far = behind >= d0 + 3.0 * tol + step
        _x, f_far = _depths(frag_ids, frag_cut, behind, w, bits)
        check(f'{bits} bits: ... four tolerances behind it is not',
              int(far.sum()) > n // 2
              and not bool((f_far[far] < g_o[far]).any()))
        # between two cut-outs the offsets cancel: the order is the
        # surfaces' own, inside the half of the buffer the pass uses
        zs = np.sort(np.clip(z1, -1.0, 1.0))
        _x, f_s = _depths(frag_ids, frag_cut, zs, np.ones(n, np.float32),
                          bits)
        check(f'{bits} bits: between two cut-outs the nearer stays nearer',
              bool((np.diff(f_s) >= 0.0).all())
              and float(f_s.max()) <= 0.5 and float(f_s.min()) >= 0.0,
              f'{float(f_s.min()):.3g}..{float(f_s.max()):.9g}, '
              f'{int((np.diff(f_s) < 0.0).sum())} out of order')
    r, a = RTM.cut_limit()
    check('the limit is core/raster\'s two constants, halved with the range',
          r == float(np.float32(raster.ABUF_DEPTH_TOL_REL) * np.float32(0.5))
          and a == float(np.float32(raster.ABUF_DEPTH_TOL_ABS)
                         * np.float32(0.5))
          and RTM._glf(r) in frag_cut and RTM._glf(a) in frag_cut,
          f'{RTM._glf(r)}, {RTM._glf(a)}')


def test_b4_the_program_passes_the_drivers_interface_rules():
    st = T._settings(transparency='SORTED')
    sc = _garden(st)
    with _slow_ok(), fakedevice.installed() as dev:
        kit, why, _out, _ref = T._armed(sc, st)
        if not check('the scene arms', kit is not None, str(why)[:200]):
            return
        cut = kit.cut
        whole = RTM.cut_program()
        for label, (name, vert, frag, spec), binds in (
                ('the garden\'s pass', cut.program, cut),
                ('a pass of constants', whole[:4], None)):
            sh, err = device.compile_mesh(name, vert, frag, spec)
            check(f'{label}: every name used is declared or the text\'s '
                  'own, and every declared one is read',
                  sh is not None and RTM.cut_refusal(name, vert, frag,
                                                     spec) is None, str(err))
            check(f'{label}: no declarations in the text (CreateInfo writes '
                  'them)',
                  not re.search(r'^\s*(uniform|in|out|layout)\b',
                                vert + frag, re.M))
            pcs = sum(4 * {'floats': 1, 'vec2': 2, 'vec3': 3, 'vec4': 4}[k]
                      * len(spec.get(k, ()))
                      for k in ('floats', 'vec2', 'vec3', 'vec4'))
            check(f'{label}: its push constants fit the 128 bytes every '
                  'backend guarantees', pcs <= 128, f'{pcs} bytes')
            check(f'{label}: the vertex stage is the ids pass\'s own, the '
                  'depth declared written, discard only where a test is, '
                  'and the name says which',
                  vert == RTM.mesh_program(False, False)[1]
                  and spec['depth_write'] == 'ANY'
                  and 'gl_FragDepth' in frag
                  and ('discard' in frag) == (binds is not None)
                  and (name == RTM.CUT_NAME) == (binds is None)
                  and name.startswith(RTM.CUT_NAME), name)
            prog, err = try_compile(RTM.cut_fragment_source(frag, spec),
                                    'GLSL')
            check(f'{label}: Halcyon\'s front-end compiles the stage',
                  prog is not None, str(err))
            if binds is None:
                continue
            check(f'{label}: it binds what it reads and nothing else',
                  sorted(binds.samplers) == sorted(spec['samplers'])
                  and sorted(binds.uniforms) == sorted(
                      set(spec['floats']) - {'hal_yflip', 'hal_zq'}),
                  f'{sorted(binds.samplers)} / {sorted(binds.uniforms)}')
        name, vert, frag, spec = cut.program
        mkey = tuple(GS._mesh_key(sc.mesh))
        check('the pass reads the attribute atlas, the triangle texel and '
              'the images the frame passes uploaded (the same cached '
              'textures)',
              cut.samplers.get('hal_gb_attrs') is dev.cache[
                  ('gb_attrs',) + mkey]
              and cut.samplers.get('hal_gb_tris') is dev.cache[
                  ('gb_tris',) + mkey])
        check('two materials that sample one image through one filter '
              'share a sampler: three tested materials, two images',
              sorted(cut.textures.values()) == ['r256_cut', 'r256_soft']
              and sorted(cut.textures) == ['hal_cut_tex0', 'hal_cut_tex1']
              and len(re.findall(r'^\w+ hal_sample_hal_cut_tex0\(', frag,
                                 re.M)) == 1
              and frag.count('hal_sample_hal_cut_tex1(') >= 3
              and len(cut.tested) == 3, str(cut.textures))
        check('... and a function two materials call is in the text once',
              not device.duplicate_definitions(frag),
              str(device.duplicate_definitions(frag)))
        bad = frag.replace('float hal_cut =', 'float hal_cut = hal_V.x +', 1)
        why = RTM.cut_refusal(name, vert, bad, spec)
        check('a stage that reads a name nothing declares is refused '
              'before the driver, by the name and what it is',
              why is not None and 'the view direction (hal_V)' in why,
              str(why))
        sh, err = device.compile_mesh(name + '_X', vert, bad, spec)
        check('... and the fake\'s driver rule refuses it too',
              sh is None and 'hal_V' in str(err), str(err))
        why = RTM.cut_refusal(name, vert, frag + '\n' + frag[frag.index(
            'vec4 hal_fetch_attr'):frag.index('// Interpolate')], spec)
        check('a stage that defines a function twice is refused before '
              'the driver', why is not None and 'more than once' in why,
              str(why))
        check('more samplers than the driver binds: refused by the count',
              'binds 4 textures in one pass, the driver 1' in str(
                  RTM.cut_refusal(name, vert, frag, spec, max_samplers=1)))
        kit.release()
    check('the attribute functions are slices of the text every deferred '
          'pass compiles, without its declarations',
          GB.ATTR_FNS in GB.GLSL and GB.TRI_FNS in GB.GLSL
          and 'uniform' not in GB.ATTR_FNS + GB.TRI_FNS
          and 'hal_interp4' in GB.ATTR_FNS and 'hal_tri_data' in GB.TRI_FNS)
    check('the triangle texel\'s first channel is the material index the '
          'pass selects by (gbuffer.pack_tri_data)',
          np.array_equal(GB.pack_tri_data(sc.mesh)[0].reshape(-1, 4)[
              :len(sc.mesh.tris), 0], np.asarray(sc.mesh.mat_index,
                                                 np.float32)))


def test_b6_the_fake_holds_the_depth_the_stage_writes_on_every_draw():
    """The fake resolves the cut-out pass on the CPU's depth rules, as it
    resolves the ids pass -- and runs the hardware's own order beside
    it, on the depth the stage's text writes (RTM.simulate_cut_pass). A
    stage that writes another depth than the tolerant limit asks for is
    refused in the frame that shows it, not only in the sweep above."""
    real = RTM._CUT_TAIL
    line = '    d = d - (abs(d * 2.0 - 1.0) * LIMIT_REL + LIMIT_ABS);\n'
    if not check('the offset is one statement of the stage\'s tail (the '
                 'yardstick)', real.count(line) == 1):
        return
    # a card sunk 5 mm under the floor is behind it by more than the
    # tolerance: it stays under, on both roads
    res = _moving('a cut-out card 5 mm UNDER the floor',
                  lambda st: _garden(st, card_z=-0.005),
                  transparency='SORTED')
    if res is not None:
        tri = np.round(res[3][:, :, 3]).astype(np.int64)
        mi = np.where(tri >= 0, res[4].mesh.mat_index[np.clip(tri, 0, None)],
                      -1)
        check('... is in the pass and not in the picture',
              'Card' in [f[0] for f in res[0]] and not bool((mi == 5).any()),
              f'{int((mi == 5).sum())} px')
    st0 = T._settings()
    for what, tail, build, expect in (
            ('a stage with no offset (a cut-out ON a surface would lose '
             'to it)', real.replace(line, ''), _garden,
             'dropped by its own depth'),
            ('the offset the wrong way', real.replace('d = d - (abs(',
                                                       'd = d + (abs('),
             _garden, 'dropped by its own depth'),
            ('an offset of a thousand tolerances (the card under the floor '
             'would show through it)',
             real.replace('LIMIT_REL + LIMIT_ABS',
                          '(LIMIT_REL + LIMIT_ABS) * 1000.0'),
             lambda st: _garden(st, card_z=-0.005),
             'kept by its own depth')):
        with _slow_ok(), fakedevice.installed():
            kit0, why0, _o, _r = T._armed(T._scene(st0), st0)
            if kit0 is not None:
                kit0.release()
            RTM._CUT_TAIL = tail
            try:
                st = T._settings(transparency='SORTED')
                kit, why, _out, _ref = T._armed(build(st), st)
            finally:
                RTM._CUT_TAIL = real
            check(f'{what}: the fake refuses the draw and the trial the '
                  'kit, by what the depth did',
                  kit0 is not None and kit is None
                  and 'the cut-out pass failed' in str(why)
                  and 'the depth the stage writes' in str(why)
                  and expect in str(why), str(why)[:320])
            if kit is not None:
                kit.release()


def test_b5_the_chain_reads_the_plans_own_constants():
    """material.assemble_cutout is handed gpu/shade.chain_consts, written
    beside plan_frame's `consts`. Key for key they are that dict's."""
    st = T._settings(transparency='SORTED', tex_filter='BILINEAR',
                     tex_mipmap=True, seed=7)
    sc = _garden(st)
    got = {}
    real = GM.assemble_frame

    def spy(graph, mat_id, model_index, bake, lights, consts, *a, **kw):
        got.setdefault('consts', dict(consts))
        return real(graph, mat_id, model_index, bake, lights, consts, *a,
                    **kw)

    GS._PLAN_CACHE.clear()
    GM.assemble_frame = spy
    try:
        with fakedevice.installed():
            _ref, rec, _f = T._frame(sc, st, T.CAM_A, record=True)
            mine = GS.chain_consts(rec.meta['shade']['job'])
    finally:
        GM.assemble_frame = real
        GS._PLAN_CACHE.clear()
    plan = got.get('consts')
    if not check('a frame plan was assembled', plan is not None):
        return

    def same(a, b):
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return a == b and type(a) is type(b)

    off = [k for k in mine if k not in plan or not same(mine[k], plan[k])]
    check('every key of chain_consts is in the plan\'s consts with the '
          'same value', not off and len(mine) >= 24, str(off))
    check('... the texture dials material._tex_opts reads among them',
          all(k in mine for k in GM._OPT_KEYS))


# ------------------------------------------------------- (C) what stays


def test_c1_blended_layers_are_declined_by_name():
    floor = P._lone(P._principled(base=(0.6, 0.6, 0.55, 1.0)))
    line = 'see-through surfaces'
    tail = 'their layers are sorted on the CPU'
    for mode in ('SORTED', 'ABUFFER'):
        _declined(f'a blended alpha on a Principled BSDF ({mode})',
                  lambda st: _demo(st, {0: floor,
                                        1: (P._cutout(P._SOFT), _BLEND)}),
                  line, also=('(P1)', tail), transparency=mode)
    _declined('a constant Opacity below one (glass)',
              lambda st: _demo(st, {1: (P._master_at(0.5),
                                        {'opacity': 0.5})}),
              line, also=('(P1)', tail), transparency='SORTED')
    _declined('a blended image on a Halcyon Shader\'s Opacity',
              lambda st: _demo(st, {2: (_master(P._SOFT), _BLEND)}),
              line, also=('(P2)', tail), transparency='SORTED')
    # the line names what is on the blend road, not what the stage took
    _declined('cut-outs beside ONE blended material: the blended one is '
              'named, the cut-outs are not',
              lambda st: _garden(st, **{'3': (P._lone(P._principled(
                  Alpha=0.5)), _BLEND)}),
              line, also=('(Bead)', tail),
              absent=('Leaves', 'Crate', 'Card', 'Block', 'Plain'),
              transparency='SORTED')
    _declined('Alpha Mode Clip+Blend (its lower half is a layer)',
              lambda st: _garden(st, **{'1': (P._cutout(P._SOFT), dict(
                  _CLIP, alpha_mode='CLIP_BLEND'))}),
              line, also=('(Leaves)', tail), transparency='SORTED')
    _declined('a Clip material whose alpha cannot be lifted out (Edge '
              'Opacity): it stays a layer',
              lambda st: _garden(st, **{'2': (_edge(), _CLIP)}),
              line, also=('(Crate)', tail), transparency='SORTED')
    # affine texturing: the stage itself leaves every cut-out on the
    # blend road (its layers shade from screen-linear coordinates the
    # promoted pass does not carry), so they are layers here too
    _declined('cut-outs under affine texturing (the stage keeps them as '
              'layers)', _garden, line, also=('(Bead, Block, Card, ...)',
                                              tail),
              transparency='SORTED', tex_perspective=False)


def _edge():
    """A Halcyon Shader with an Edge Opacity that is not one: clip_socket
    refuses to lift its alpha (the silhouette is shaped after it)."""
    g = _master()
    g['nodes']['m']['inputs'].append(P._sk('Edge Opacity', 'VALUE', 0.5))
    return g


def test_c2_a_cut_out_a_geometry_pass_cannot_test_is_declined_by_name():
    _declined('cut-outs under Painter\'s algorithm',
              _garden, "cut-outs under Painter's algorithm",
              transparency='SORTED', depth_sort='PAINTERS')
    _declined('an image the clip stage filters by its screen footprint '
              '(Trilinear)',
              _garden, "cut-out 'Leaves'", also=('TRILINEAR footprint',),
              transparency='SORTED', tex_filter='TRILINEAR',
              tex_mipmap=True)
    _declined('a vector output wired into a Halcyon Shader\'s Opacity (the '
              'CPU reads its mean, a cast its luminance)',
              lambda st: _garden(st, **{'2': (_with(
                  _master(P._CUT, opacity=('sepv', 0), colour=False),
                  {'id': 'sepv', 'bl_idname': 'ShaderNodeVectorMath',
                   'props': {'operation': 'ADD'},
                   'inputs': [P._sk('Vector', 'VECTOR', [0.9, 0.2, 0.4]),
                              P._sk('Vector', 'VECTOR', [0.0, 0.0, 0.0])],
                   'outputs': [{'name': 'Vector', 'type': 'VECTOR'},
                               {'name': 'Value', 'type': 'VALUE'}]}),
                  _CLIP)}),
              "cut-out 'Crate'", also=('a Halcyon Shader with a vector '
                                       'output wired into Opacity',),
              transparency='SORTED')


def test_c4_more_cut_outs_than_one_pass_binds_textures_for():
    """The materials of a frame share ONE cut-out program, so their
    images share its samplers -- sixteen a pass on the drivers Blender
    runs on, the attribute atlas and the triangle texel among them. Past
    that the frame is declined by name: it navigates on drafts, as
    before this round."""
    real = GS.chain_consts

    def few(job, n=3):
        c = real(job)
        c['max_samplers'] = n
        return c

    GS.chain_consts = few
    try:
        # each material alone fits three (the atlas and its image); the
        # pass needs four: the atlas, the triangle texel, two images
        _declined('a driver that binds three textures a pass',
                  _garden, 'the cut-out pass of 6 materials binds 4 '
                  'textures in one pass, the driver 3',
                  absent=("cut-out '",), transparency='SORTED')
        GS.chain_consts = lambda job: few(job, 1)
        _declined('a driver that binds one (a single material\'s test '
                  'does not fit: the material is named)',
                  _garden, "cut-out 'Leaves': its alpha test binds 2 "
                  'textures in one pass, the driver 1',
                  transparency='SORTED')
    finally:
        GS.chain_consts = real
    st = T._settings(transparency='SORTED')
    with fakedevice.installed():
        _ref, rec, _f = T._frame(_garden(st), st, T.CAM_A, record=True)
        n = real(rec.meta['shade']['job'])['max_samplers']
    check('the limit asked of the pass is the one the frame passes are '
          'planned under (the yardstick)', int(n) >= 8, str(n))


def _refusal_of(graph, node_id, sock, consts=None, textures=None, **kw):
    st = T._settings(transparency='SORTED', **kw)
    sc = _garden(st)
    with fakedevice.installed():
        _ref, rec, _f = T._frame(sc, st, T.CAM_A, record=True)
        job = rec.meta['shade']['job']
        c = GS.chain_consts(job)
        c.update(consts or {})
        parts, why = GM.assemble_cutout(
            graph, graph['nodes'][node_id], sock, c,
            textures=job.textures if textures is None else textures)
    return parts, why


def test_c3_the_assemblers_fences_each_by_name():
    """What material.assemble_cutout refuses, asked directly: a chain a
    pass without a screen has no source for."""
    def texco():
        return {'id': 'tc', 'bl_idname': 'ShaderNodeTexCoord', 'props': {},
                'inputs': [],
                'outputs': [{'name': n, 'type': 'VECTOR'} for n in (
                    'Generated', 'Normal', 'UV', 'Object', 'Camera',
                    'Window', 'Reflection')]}

    win = P._lone(P._principled(Alpha=['cut', 1]),
                  dict(P._image('cut', 'r256_cut'),
                       inputs=[P._sk('Vector', 'VECTOR', [0, 0, 0],
                                     ['tc', 5])]), texco())
    parts, why = _refusal_of(win, 'p', 'Alpha')
    check('Window coordinates behind the alpha: the screen position',
          parts is None and 'screen position' in str(why), str(why))
    parts, why = _refusal_of(P._cutout(P._image('cut', 'no_such_image')),
                             'p', 'Alpha')
    check('an image that was never prepared',
          parts is None and 'not among the prepared textures' in str(why),
          str(why))
    odd = P._lone(P._principled(Alpha=['odd', 0]),
                  {'id': 'odd', 'bl_idname': 'ShaderNodeNoSuchThing',
                   'props': {}, 'inputs': [],
                   'outputs': [{'name': 'Value', 'type': 'VALUE'}]})
    parts, why = _refusal_of(odd, 'p', 'Alpha')
    check('a node without an emitter, in the Emitter\'s own words',
          parts is None and 'no GLSL emitter for ShaderNodeNoSuchThing'
          in str(why), str(why))
    bump = P._lone(P._principled(Alpha=['sep', 2]), P._bump(), P._HTEX,
                   {'id': 'sep', 'bl_idname': 'ShaderNodeSeparateXYZ',
                    'props': {},
                    'inputs': [P._sk('Vector', 'VECTOR', [0, 0, 0],
                                     ['bump', 0])],
                    'outputs': [{'name': n, 'type': 'VALUE'}
                                for n in ('X', 'Y', 'Z')]})
    parts, why = _refusal_of(bump, 'p', 'Alpha')
    check('a Bump behind the alpha (its height is a screen pre-pass)',
          parts is None and ('Bump' in str(why) or 'screen' in str(why)),
          str(why))
    parts, why = _refusal_of(P._cutout(P._SOFT), 'p', 'Alpha',
                             tex_filter='TRILINEAR', tex_mipmap=True)
    check('a Trilinear image: the footprint',
          parts is None and 'TRILINEAR footprint' in str(why), str(why))
    lin = P._lone(P._principled(Alpha=['cut', 1]),
                  dict(P._image('cut', 'r256_cut'),
                       inputs=[P._sk('Vector', 'VECTOR', [0, 0, 0],
                                     ['tc', 2])]), texco())
    parts, why = _refusal_of(lin, 'p', 'Alpha', tex_filter='TRILINEAR',
                             tex_mipmap=True)
    check('... but a Trilinear image behind a LINKED Vector samples the '
          'top level on the CPU too, and is carried',
          parts is not None and 'hal_sample_hal_tex0' in parts['statements'],
          str(why))
    em_tags = GM.Emitter
    class _Coded(GM.Emitter):
        def __init__(self, graph):
            super().__init__(graph)
            self.code_tags = {'code': 'c0'}
    GM.Emitter = _Coded
    try:
        parts, why = _refusal_of(P._cutout(P._SOFT), 'p', 'Alpha')
    finally:
        GM.Emitter = em_tags
    check('a chain a coded shader took part in', parts is None
          and 'a coded shader in its alpha chain' in str(why), str(why))
    parts, why = _refusal_of(P._cutout(P._SOFT), 'p', 'Alpha')
    check('the plain case: the statements end in the socket\'s value, '
          'unclamped, and name the image',
          parts is not None
          and parts['statements'].rstrip().endswith(';')
          and re.search(r'float hal_cut = _v\d+;\s*$', parts['statements'])
          and 'clamp' not in parts['statements']
          and [(n, k) for n, k, _text in parts['samplers']]
          == [('hal_tex0', 'r256_soft')]
          and 'hal_sample_hal_tex0' in parts['samplers'][0][2],
          str(why))


# ------------------------------------------------------------ (D) the door


def _recorded_job_and_mark(sc, st):
    """(the shading job, the clip mark) of a recorded refine at CAM_A."""
    _ref, rec, _f = T._frame(sc, st, T.CAM_A, record=True)
    return rec.meta['shade']['job'], rec.meta['clip']


def test_d1_a_driver_that_refuses_the_program_ends_nothing_else():
    st = T._settings(transparency='SORTED')
    sc = _garden(st)
    with _slow_ok(), fakedevice.installed() as dev:
        dev.mesh_refuse = lambda name: (
            'Shader Compile Error' if name.startswith(RTM.CUT_NAME + '_')
            else None)
        kit, why, _out, _ref = T._armed(sc, st)
        check('a driver that refuses the cut-out program: the frame is '
              'declined, by the tested materials and the driver\'s words',
              kit is None
              and 'the cut-out pass (Leaves, Crate, Card)' in str(why)
              and 'the driver refused its program' in str(why)
              and 'Shader Compile Error' in str(why), str(why)[:200])
        check('... the road is not dead for the session (the ids pass '
              'compiled)',
              RTM._session()['dead'] is None and RTM.enabled(st))
        kit2, why2, _o2, _r2 = T._armed(sc, st)
        check('... and the next refine of the scene is declined the same '
              'way',
              kit2 is None and 'the driver refused its program'
              in str(why2), str(why2)[:160])
        st3 = T._settings()
        sc3 = T._scene(st3)
        kit3, why3, _o3, _r3 = T._armed(sc3, st3)
        check('a frame without cut-outs still arms', kit3 is not None,
              str(why3)[:160])
        if kit3 is not None:
            kit3.release()
        name, vert, frag, spec = RTM._cut_plans(
            *_recorded_job_and_mark(sc, st)).program
    # the REAL device layer remembers a mesh program a driver refused (R193:
    # a source the driver refused is never handed to it twice)
    asked = []
    real_miss = device._compile_mesh_miss
    saved_failed = dict(device._STATE['failed'])

    def miss(key, nm, v, f, sp):
        asked.append(nm)
        return None, f'{nm}: CreateInfo failed: Shader Compile Error'

    device._compile_mesh_miss = miss
    try:
        first = device.compile_mesh(name, vert, frag, spec)
        again = device.compile_mesh(name, vert, frag, spec)
    finally:
        device._compile_mesh_miss = real_miss
        device._STATE['failed'].clear()
        device._STATE['failed'].update(saved_failed)
    check('the real device layer hands a refused cut-out program to the '
          'driver once, and answers from memory after',
          first[0] is None and again == first and asked == [name],
          f'{asked}')
    # ---- a cut-out pass that compiles and then fails when it is DRAWN
    with _slow_ok(), fakedevice.installed() as dev:
        st0 = T._settings()
        kit0, why0, _o, _r = T._armed(T._scene(st0), st0)
        if kit0 is not None:
            kit0.release()
        real = RTM.simulate_cut_pass

        def lost(*a, **kw):
            raise RuntimeError('the driver lost the pipeline')

        RTM.simulate_cut_pass = lost
        try:
            kit, why, _out, _ref = T._armed(sc, st)
        finally:
            RTM.simulate_cut_pass = real
        check('a cut-out pass that fails when it is drawn: the trial '
              'refuses the kit and says which pass',
              kit0 is not None and kit is None
              and 'the cut-out pass failed' in str(why)
              and 'lost the pipeline' in str(why), str(why)[:200])
        check('... a verdict on this frame structure: the ids pass drew, '
              'the road stays open',
              RTM._session()['dead'] is None and RTM.enabled(st)
              and len(RTM._session()['refused']) == 1)
        kit3, why3, _o3, _r3 = T._armed(T._scene(st0), st0)
        check('... and an opaque frame arms after it', kit3 is not None,
              str(why3)[:160])
        if kit3 is not None:
            kit3.release()
    # the real device layer remembers a refused mesh program by its key
    with fakedevice.installed() as dev:
        dev.mesh_refuse = 'no geometry shaders today'
        kit, why, _out, _ref = T._armed(_garden(st), st)
        check('a driver that refuses the ids pass itself is still the '
              'session\'s verdict (R255\'s rule, unchanged)',
              kit is None and RTM._session()['dead'] is not None,
              str(why)[:160])


def test_d2_a_wrong_cut_out_is_caught_by_the_trial():
    """The first kit of every frame structure is tried at the refine's
    own camera: the hardware G-buffer against the CPU's. A driver whose
    alpha test does not cut (every fragment kept) fails it."""
    st0 = T._settings()
    with _slow_ok(), fakedevice.installed():
        kit0, why0, _o, _r = T._armed(T._scene(st0), st0)
        if not check('an opaque frame arms first (the session learns its '
                     'orientation)', kit0 is not None, str(why0)):
            return
        kit0.release()
        real = RTM.run_cut_fragment

        whole = RTM.cut_program()

        def never_discards(fragment, spec, tri_ids, bary, uniforms,
                           textures, zndc=None):
            # (the depth every fragment would write: the pass of
            # constants has the same tail and no test)
            _kept, _color, depth = real(whole[2], whole[3], tri_ids, bary,
                                        uniforms, {}, zndc=zndc)
            n = int(np.asarray(tri_ids).shape[0])
            color = np.empty((n, 4), np.float32)
            color[:, 0] = bary[:, 0]
            color[:, 1] = bary[:, 1]
            color[:, 2] = 1.0 - bary[:, 0] - bary[:, 1]
            color[:, 3] = tri_ids
            return np.ones(n, bool), color, depth

        RTM.run_cut_fragment = never_discards
        try:
            st = T._settings(transparency='SORTED')
            kit, why, _out, _ref = T._armed(_garden(st), st)
        finally:
            RTM.run_cut_fragment = real
        check('a driver whose alpha test keeps everything: the trial '
              'refuses the kit, with the share of pixels',
              kit is None and 'the hardware G-buffer differs' in str(why),
              str(why)[:200])
        check('... for this frame structure, not for the session',
              RTM._session()['dead'] is None
              and len(RTM._session()['refused']) == 1)
        st = T._settings(transparency='SORTED')
        kit, why, _out, _ref = T._armed(_garden(st), st)
        check('... and the structure is refused from memory afterwards',
              kit is None and 'the hardware G-buffer differs' in str(why))


def test_d3_the_doors_real_bodies_with_a_pass_on_top():
    """device._draw_mesh_impl under state 'keep' and without a batch,
    and device.mesh_batch under programs that change with every edit,
    against the stand-in `gpu` module test_r255_realtime wrote from
    Blender's own source (it takes only what Blender takes)."""
    log = []
    mods, stt, Offscreen = T._strict_gpu(log)
    absent = object()
    saved_mods = {k: sys.modules.get(k, absent) for k in mods}
    saved_probe = {k: device._STATE.get(k, absent)
                   for k in ('checked', 'available', 'reason')}
    saved_batches = device._STATE.get('mesh_batches', absent)
    saved_mesh = dict(device.LAST_MESH)
    grave = len(device._SCREEN_GRAVE)
    keys, shaders = [], []
    try:
        st = T._settings(transparency='SORTED')
        sc = _garden(st)
        with _slow_ok(), fakedevice.installed():
            kit, why, _out, _ref = T._armed(sc, st)
            progs = {}
            if kit is not None:
                # the garden's pass, and the pass of constants
                progs = {kit.cut.program[0]: kit.cut.program,
                         RTM.CUT_NAME: RTM.cut_program()[:4]}
                kit.release()
        if not check('the scene arms on the fake (its programs are the '
                     'ones asked of Blender below)', bool(progs), str(why)):
            return
        sys.modules.update(mods)
        device._STATE.update(checked=True, available=True,
                             reason='a stand-in driver')
        device._STATE['mesh_batches'] = {}
        pos = np.arange(18, dtype=np.float32).reshape(6, 3)
        tc = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]],
                      np.float32)
        for name, (_n, vert, frag, spec) in sorted(progs.items()):
            key = ('mesh', name + '_D3', hash(vert), hash(frag))
            keys.append(key)
            shader, err = device._compile_mesh_miss(key, name, vert, frag,
                                                    spec)
            if not check(f'{name}: Blender takes every CreateInfo call the '
                         'door makes', shader is not None, str(err)):
                continue
            shaders.append(shader)
            info = shader.info
            want_pc = ([('FLOAT', n) for n in spec['floats']]
                       + [('VEC4', n) for n in spec['vec4']])
            check(f'{name}: every push constant and sampler declared once, '
                  'the depth declared written',
                  sorted(info.constants) == sorted(want_pc)
                  and [n for _s, n in info.samplers]
                  == list(spec['samplers']) and info.depth == 'ANY',
                  str(info.constants))
            batch = device.mesh_batch(shader, ('d3', name),
                                      lambda: {'pos': pos, 'hal_tc': tc})
            uni = {n: (1.0, 2.0, 3.0, 4.0) for n in spec['vec4']}
            uni.update({n: 1.0 for n in spec['floats']})
            samplers = {n: object() for n in spec['samplers']}
            target = types.SimpleNamespace(offscreen=Offscreen())
            stt.update(depth_test='NONE', depth_mask=False, cull='NONE',
                       front_cw=False, blend='ALPHA', scissor=True)
            del log[:]
            device._draw_mesh_impl(shader, batch, uni, samplers, target,
                                   {'cull': 'NONE', 'front_cw': True,
                                    'keep': True})
            clears = [e for e in log if e[0] == 'clear']
            draws = [e for e in log if e[0] == 'draw']
            check(f'{name}: a pass on top clears NOTHING -- the colour and '
                  'the depth of the pass before it stand',
                  clears == [] and len(draws) == 1, str([e[0] for e in log]))
            if len(draws) != 1:
                continue
            at = draws[0][1]
            check(f'{name}: drawn under LESS with the mask open, unculled, '
                  'no blending, on the bound target',
                  at['depth_test'] == 'LESS' and at['depth_mask'] is True
                  and at['cull'] == 'NONE' and at['blend'] == 'NONE'
                  and at['scissor'] is False
                  and at['bound'] is target.offscreen)
            given = sorted(e[1] for e in log if e[0] == 'uniform')
            check(f'{name}: every push constant set, every sampler bound',
                  given == sorted(spec['vec4'] + spec['floats'])
                  and sorted(e[1] for e in log if e[0] == 'sampler')
                  == sorted(spec['samplers']), str(given))
            check(f'{name}: and the state is put back for the full-screen '
                  'passes that follow',
                  stt['depth_test'] == 'NONE' and stt['cull'] == 'NONE'
                  and stt['front_cw'] is False and stt['depth_mask'] is False
                  and stt['bound'] is None)
        # ---- a clear still clears (R255's body, unchanged)
        if shaders:
            name, (_n, vert, frag, spec) = sorted(progs.items())[0]
            shader = shaders[0]
            batch = device.mesh_batch(shader, ('d3', name), lambda: 1 / 0)
            uni = {n: (1.0, 2.0, 3.0, 4.0) for n in spec['vec4']}
            uni.update({n: 1.0 for n in spec['floats']})
            del log[:]
            device._draw_mesh_impl(
                shader, batch, uni, {n: object() for n in spec['samplers']},
                types.SimpleNamespace(offscreen=Offscreen()),
                {'cull': 'BACK', 'clear': (0.0, 0.0, 0.0, -1.0)})
            clears = [e for e in log if e[0] == 'clear']
            check('without `keep` the pass clears colour and depth first, '
                  'as before',
                  len(clears) == 1 and clears[0][1] == (0.0, 0.0, 0.0, -1.0)
                  and clears[0][2] == 1.0)
        # ---- a pass with no batch is its clear (a frame with no opaque
        # triangle): nothing is bound, nothing is drawn, the state is
        # put back
        if shaders:
            stt.update(depth_test='NONE', depth_mask=False, cull='NONE',
                       front_cw=False, blend='ALPHA', scissor=True)
            del log[:]
            before = device.LAST_MESH.get('draws', 0)
            device._draw_mesh_impl(
                shaders[0], None, {'hal_yflip': 1.0}, {},
                types.SimpleNamespace(offscreen=Offscreen()),
                {'cull': 'BACK', 'clear': (0.0, 0.0, 0.0, -1.0)})
            kinds = [e[0] for e in log]
            check('a pass without a batch clears colour and depth and '
                  'draws nothing: no program bound, no constant set',
                  kinds.count('clear') == 1 and 'draw' not in kinds
                  and 'uniform' not in kinds and 'sampler' not in kinds
                  and 'bind_shader' not in kinds, str(kinds))
            check('... the state put back, the pass counted',
                  stt['depth_test'] == 'NONE' and stt['cull'] == 'NONE'
                  and stt['depth_mask'] is False and stt['bound'] is None
                  and device.LAST_MESH.get('draws', 0) == before + 1)
        # ---- a cut-out program is another text after every edit of a
        # threshold or a chain: the batch cache must not pile them up
        if shaders:
            ids_shader = shaders[0]
            held = device._STATE['mesh_batches'] = {}

            def arrays():
                return {'pos': np.zeros((3, 3), np.float32),
                        'hal_tc': np.zeros((3, 2), np.float32)}

            first = device.mesh_batch(ids_shader, ('ids', 'A'), arrays)
            g0 = len(device._SCREEN_GRAVE)
            name, (_n, vert, frag, spec) = sorted(progs.items())[0]
            most = 0
            for i in range(12):
                key = ('mesh', f'{name}_E{i}', hash(vert), hash(frag), i)
                keys.append(key)
                edited, err = device._compile_mesh_miss(
                    key, f'{name}_E{i}', vert, frag, spec)
                shaders.append(edited)
                # a re-arm: the ids batch (a hit), then the cut-out
                # batch under the program the edit made
                again = device.mesh_batch(ids_shader, ('ids', 'A'),
                                          lambda: 1 / 0)
                device.mesh_batch(edited, ('cut', 'A'), arrays)
                most = max(most, len(held))
                if again is not first:
                    first = None
            check('twelve edits of a cut-out program on one mesh: at most '
                  '%d batches are ever held, the ids batch among them (it '
                  'is used every time), the rest parked'
                  % device.MESH_BATCH_MAX,
                  most == device.MESH_BATCH_MAX and first is not None
                  and len(device._SCREEN_GRAVE) - g0
                  >= 12 + 1 - device.MESH_BATCH_MAX, f'{most} held')
    finally:
        for k, v in saved_mods.items():
            if v is absent:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k, v in saved_probe.items():
            if v is absent:
                device._STATE.pop(k, None)
            else:
                device._STATE[k] = v
        if saved_batches is absent:
            device._STATE.pop('mesh_batches', None)
        else:
            device._STATE['mesh_batches'] = saved_batches
        for key in keys:
            device._STATE['shaders'].pop(key, None)
        for sh in shaders:
            device._STRIPPED.pop(id(sh), None)
        del device._SCREEN_GRAVE[grave:]
        device.LAST_MESH.clear()
        device.LAST_MESH.update(saved_mesh)


def test_d4_the_fake_keeps_the_drivers_rules_for_a_pass_on_top():
    st = T._settings(transparency='SORTED')
    sc = _garden(st)
    with _slow_ok(), fakedevice.installed() as dev:
        kit, why, out, _ref = T._armed(sc, st)
        if not check('the scene arms', kit is not None, str(why)[:200]):
            return
        cut = kit.cut
        uni = {'hal_m0': (1.0, 0.0, 0.0, 0.0), 'hal_m1': (0.0, 1.0, 0.0, 0.0),
               'hal_m2': (0.0, 0.0, 1.0, 0.0), 'hal_m3': (0.0, 0.0, 0.0, 1.0),
               'hal_view': (float(W), float(H), 0.0, 0.0), 'hal_yflip': 1.0,
               'hal_zq': 0.0}
        uni.update(cut.uniforms)
        fresh = device.Target(W, H)
        said = ''
        try:
            device.draw_mesh(cut.shader, cut.batch, uni, cut.samplers, fresh,
                             {'cull': 'NONE', 'keep': True})
        except AssertionError as exc:
            said = str(exc)
        check('a pass on top of a target no mesh pass drew is refused',
              'no mesh pass has just drawn' in said, said)
        said = ''
        try:
            device.draw_mesh(cut.shader, cut.batch, uni, {}, kit.ids,
                             {'cull': 'NONE', 'keep': True})
        except AssertionError as exc:
            said = str(exc)
        check('a cut-out drawn without its textures is refused by the '
              'sampler\'s name', 'unbound' in said, said)
        ok, _info = kit.draw(None, out)
        ids_tex = device.target_texture(kit.ids)
        device.draw_many([(kit.present, {}, {'source': ids_tex}, fresh,
                           'NONE', False, None)])
        said = ''
        try:
            device.draw_mesh(cut.shader, cut.batch, uni, cut.samplers, fresh,
                             {'cull': 'NONE', 'keep': True})
        except AssertionError as exc:
            said = str(exc)
        check('... and so is one on a target a full-screen pass has drawn '
              'over since', ok and 'no mesh pass has just drawn' in said,
              said)
        check('the frame asked for two batches: the opaque triangles, '
              'and every cut-out triangle in ONE',
              dev.mesh['batches'] == 2, str(dev.mesh['batches']))
        shuffled = types.SimpleNamespace(
            shader=cut.shader, count=cut.batch.count,
            content={k: np.concatenate([v[3:], v[:3]])
                     for k, v in cut.batch.content.items()})
        ok, _info = kit.draw(None, out)
        said = ''
        try:
            device.draw_mesh(cut.shader, shuffled, uni, cut.samplers,
                             kit.ids, {'cull': 'NONE', 'keep': True})
        except AssertionError as exc:
            said = str(exc)
        check('a cut-out batch that is not in ascending triangle id is '
              'refused (the tie rule is its order)',
              ok and 'ascending triangle id' in said, said)
        kit.release()


# --------------------------------------------------------- (E) the viewport


def _session(build, **kw):
    """test_r255_realtime._session for a scene of this file's: a viewport
    that drew a draft and came to rest on CAM_A."""
    st = T._settings(**kw)
    sc = build(st)
    now = [100.0]
    vp = T._VP(clock=lambda: now[0])
    eng = T._Eng()
    vp.set_scene(sc, st)
    vp.want(T._vcam(sc, T.CAM_A), W, H)
    vp.kick(eng)
    T._wait(vp)
    now[0] += 1.0
    vp.kick(eng)
    T._wait(vp)
    return vp, eng, sc, st, now


def test_e1_a_moving_view_over_cut_outs_is_a_slice_of_the_hardwares():
    for mode in ('SORTED', 'ABUFFER'):
        with _slow_ok(), fakedevice.installed() as dev:
            vp, eng, sc, st, now = _session(_garden, transparency=mode)
            kit = vp._rt_kit
            if not check(f'{mode}: a refine at rest arms the viewport',
                         kit is not None and vp.last_engaged == 'GPU'
                         and RTM.LAST['status'] == 'armed', str(RTM.LAST)):
                T._wait(vp)
                continue
            check(f'{mode}: ... with its cut-out pass, and the panel '
                  'says on',
                  kit.cut is not None and len(kit.cut.materials) == 6
                  and RTM.LAST['cutouts'] == 6
                  and RTM.status(st).startswith('on'), RTM.status(st))
            r = T._move(vp, eng, sc, T.CAM_B)
            check(f'{mode}: a moved view schedules a slice, not a draft',
                  r is False and len(vp.slices) == 1 and not vp.busy)
            n0 = len(dev.mesh['draws'])
            ok = vp._rt_step(vp.slices.pop())
            check(f'{mode}: the slice draws the frame on the hardware, the '
                  'cut-out pass after the ids pass',
                  ok is True and vp._rt_show
                  and vp.last_engaged == 'GPU (real-time)'
                  and [d[0] for d in dev.mesh['draws'][n0:]]
                  == ['HAL_RT_IDS', kit.cut.program[0]])
            T._move(vp, eng, sc, T.CAM_C)
            ok = vp._rt_step(vp.slices.pop())
            got_c = np.array(vp.texture(None).pixels)
            now[0] += 1.0
            r = vp.kick(eng)
            T._wait(vp)
            check(f'{mode}: at rest the standard refine replaces the '
                  'picture, and the moving frame WAS that refine, the same '
                  'bits',
                  r is True and not vp._rt_show
                  and np.array_equal(got_c[:, :, :3], vp.frame[:, :, :3]),
                  f'{RTM._differ_share(got_c, vp.frame) * 100.0:.2f}% of '
                  'pixels differ')
            check(f'{mode}: the kit survives the rest, one audit down',
                  vp._rt_kit is kit and kit.audits_left == RTM.AUDITS - 1)
            T._wait(vp)


# ------------------------------------------------------- (F) neutrality


def test_f1_a_frame_without_cut_outs_is_what_it_was():
    for label, kw in (('the default look', {}),
                      ('Transparency: Sorted, nothing see-through',
                       {'transparency': 'SORTED'}),
                      ('Transparency: None over materials with an alpha',
                       {'transparency': 'NONE'})):
        st = T._settings(**kw)
        sc = _garden(st) if kw.get('transparency') == 'NONE' else T._scene(st)
        with _slow_ok(), fakedevice.installed() as dev:
            ref, rec, facts = T._frame(sc, st, T.CAM_A, record=True)
            check(f'{label}: the record carries no clip mark (the stage '
                  'did not run)', 'clip' not in rec.meta)
            out = device.Target(W, H)
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
            if not check(f'{label}: arms', kit is not None, str(why)[:160]):
                continue
            check(f'{label}: no cut-out pass, the structure named as '
                  'before (five parts), one ids draw a frame',
                  kit.cut is None and len(kit.sig) == 5
                  and all(d[0] == 'HAL_RT_IDS' for d in dev.mesh['draws'])
                  and 'band' not in dev.mesh and RTM.LAST['cutouts'] == 0,
                  str(dev.mesh['draws'][-2:]))
            ok, _i = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            ref_b, _r, _f = T._frame(sc, st, T.CAM_B)
            check(f'{label}: its moving frame is the frame at rest there, '
                  'the same bits',
                  ok and np.array_equal(got[:, :, :3], ref_b[:, :, :3]))
            kit.release()


def test_f2_the_clip_mark_says_what_the_stage_did():
    st = T._settings(transparency='SORTED')
    sc = _garden(st, **{'3': (P._lone(P._principled(Alpha=0.5)), _BLEND)})
    with fakedevice.installed():
        R._CLIP_CACHE.clear()
        _ref, rec, _f = T._frame(sc, st, T.CAM_A, record=True)
        cl = rec.meta.get('clip')
        ra = rec.meta.get('raster')
    if not check('a recorded frame with see-through surfaces carries the '
                 'clip mark', cl is not None):
        return
    tris = np.asarray(cl['tris'])
    mats = np.asarray(sc.mesh.mat_index)
    check('... the triangles the stage rasterised with its alpha test, '
          'and the plan of each material',
          sorted(cl['plans']) == [1, 2, 4, 5, 6, 7]
          and set(np.unique(mats[tris]).tolist()) == {1, 2, 4, 5, 7}
          and tris.size + int(cl['blend']) == int(ra['see_through'])
          and [cl['plans'][m][0] for m in (1, 2, 7)]
          == ['node', 'node', 'const'],
          f"{sorted(cl['plans'])}, {tris.size} + {cl['blend']} of "
          f"{ra['see_through']}")
    check('... what stayed on the blend road, by name, and the global '
          'threshold the test applies first',
          cl['blend'] == int((mats == 3).sum())
          and cl['blend_names'] == ('Bead',)
          and cl['alpha_threshold'] == 0.0, str(cl['blend_names']))
    # the mark is built only while a frame is being recorded: an F12
    # render, or a frame at rest nobody arms from, pays nothing for it
    built = []
    real = R._clip_mark

    def counted(*a, **kw):
        built.append(1)
        return real(*a, **kw)

    R._clip_mark = counted
    try:
        with fakedevice.installed():
            R._CLIP_CACHE.clear()
            T._frame(sc, st, T.CAM_A)
            plain = len(built)
            R._CLIP_CACHE.clear()
            T._frame(sc, st, T.CAM_A, record=True)
            recorded = len(built) - plain
    finally:
        R._clip_mark = real
    check('a frame nobody records builds no mark, a recorded one builds '
          'one', plain == 0 and recorded == 1, f'{plain}, {recorded}')


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R257: a frame with alpha cut-outs arms Real-Time Navigation')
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
    print(f'all {len(tests)} R257 cut-out tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
