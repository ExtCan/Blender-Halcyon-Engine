"""R254: a file made before this round renders the frame it rendered.

Two units moved with the light round -- an Area lamp's Power and the
visible beam -- and light_units.py is what keeps an older file on the
ones it was lit with. The second review found the doors that sort did
not cover; each test here is one door, and each fails on the tree this
package forked from:

    (a) a file whose only Volumetric is a Sun's never drew a beam, and
        is not rescaled (a Sun's Volumetric is the Light Shafts alone)
    (b) a beam lamp LINKED from a library counts; a linked Area lamp's
        Volumetric is divided at every load, once, while a local scene
        carries the mark
    (c) the scenes whose beams were kept carry a stored mark
        (`beam_lamp_shafts`), and the lamps with a beam go on throwing
        their Light Shafts there, an Area lamp's at the value its
        slider held (core/render.shaft_sources)
    (d) Append of an older Scene keeps its beams before the next save
        stamps it; an appended beam lamp joins a kept file's unit, or
        is named on the console
    (e) the add-on enabled over an open older file, then undo, redo,
        undo, save: the kept values come back with every restored
        state, and a scene made after the sort is never rescaled
    (f) a sort that is still pending runs before save_pre stamps
    (g) the lamps inside a linked collection or scene (indirect
        datablocks no import item names) get their units at link time
    (h) a file made new: nothing above is written, the one-effect rule
        stands, and the mark is drawn only where it is stored

    python -m halcyon.tests.test_r254_old_files
"""
import contextlib
import io
import math
import os
import sys
import traceback
import types

import numpy as np

from . import utf8_console
from .test_r254_native import _Group, _blend, _bpy
from .test_render import base_settings
from .scenebuild import demo_scene
from ..core import post as PO
from ..core import render as R
from ..core.scene import Light
from ..core.settings import RenderSettings

FAILS = []
f32 = np.float32
W, H = 96, 72


def check(name, ok, detail=''):
    print(('  ok   ' if ok else '  FAIL ') + name
          + (f'  {detail}' if detail else ''))
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------ stubs

_UID = [20000]
_L_NAMES = ('area_power', 'decay_end', 'volumetric', 'shadow')
_S_NAMES = ('light_units_version', 'beam_lamp_shafts', 'spot_cones',
            'spot_cone_density', 'max_lights')


def _uid():
    _UID[0] += 1
    return _UID[0]


class _Lamp(types.SimpleNamespace):
    """A lamp datablock that takes custom properties, as an ID does."""

    def __getitem__(self, key):
        return self.__dict__.setdefault('_props', {})[key]

    def __setitem__(self, key, value):
        self.__dict__.setdefault('_props', {})[key] = value


def _lamp(name, kind, library=None, **stored):
    return _Lamp(
        name=name, type=kind, library=library, session_uid=_uid(),
        halcyon=_Group(_L_NAMES, **stored))


def _ob(lamp):
    return types.SimpleNamespace(name=lamp.name, type='LIGHT', data=lamp,
                                 library=None)


def _scene(name, lamps=(), engine='HALCYON_RENDER', library=None, **stored):
    return types.SimpleNamespace(
        name=name, library=library, session_uid=_uid(),
        render=types.SimpleNamespace(engine=engine),
        objects=[_ob(la) for la in lamps],
        halcyon=_Group(_S_NAMES, **stored))


def _data(scenes, lights, filepath=''):
    return types.SimpleNamespace(scenes=list(scenes), lights=list(lights),
                                 filepath=filepath)


def _lib(path):
    return types.SimpleNamespace(filepath=path, library=None)


def _item(idb, path, id_type, action=''):
    return types.SimpleNamespace(
        id=idb, id_type=id_type, append_action=action,
        source_libraries=[types.SimpleNamespace(filepath=path)],
        source_library=None)


def _stored(group, name):
    return group.is_property_set(name)


def _said(fn):
    """Run fn, return what it printed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    out = buf.getvalue()
    sys.stdout.write(out)
    return out


class _Session:
    """bpy.data, bpy.context and the handler lists swapped for a test,
    and put back."""

    NAMES = ('load_post', 'blend_import_post', 'undo_post', 'redo_post',
             'save_pre', 'render_init', 'depsgraph_update_post')

    def __enter__(self):
        self.bpy = _bpy()
        from .. import light_units as LU
        self.LU = LU
        hooks = self.bpy.app.handlers
        self.had_init = hasattr(hooks, 'render_init')
        if not self.had_init:
            hooks.render_init = []
        self.saved = {n: list(getattr(hooks, n)) for n in self.NAMES}
        self.data, self.ctx = self.bpy.data, self.bpy.context
        LU.unregister()
        LU._forget()
        return self

    def enable(self):
        """The add-on comes up before any file is open."""
        self.bpy.data = _data([], [])
        self.LU.register()

    def __exit__(self, *exc):
        self.LU.unregister()
        self.LU._forget()
        hooks = self.bpy.app.handlers
        for n, lst in self.saved.items():
            getattr(hooks, n)[:] = lst
        if not self.had_init:
            del hooks.render_init
        self.bpy.data, self.bpy.context = self.data, self.ctx
        return False


def _marks():
    """Stand-in .blend files on disk: (never sorted, sorted and kept,
    sorted without the mark, no sign of Halcyon)."""
    from .. import light_units as LU
    eng, stamp = LU.ENGINE.encode(), b'light_units_version'
    return (_blend([eng]), _blend([eng, stamp, LU.MARK.encode()]),
            _blend([eng, stamp]), _blend([b'BLENDER_EEVEE']))


GAIN = 64.0 * math.pi ** 2


# ------------------------------------------------- (a) a Sun is no beam


def test_a_a_sun_never_drew_a_beam():
    """NEUT-5: a Sun's Volumetric is its Light Shafts. A file whose only
    Volumetric is a Sun's is left on the new unit."""
    _bpy()
    from .. import light_units as LU
    check("the kinds that draw a beam are the render's own list",
          tuple(LU.BEAM_KINDS) == tuple(R._VOLUME_KINDS))
    sun = _lamp('Sun', 'SUN', volumetric=0.4)
    spot = _lamp('Key', 'SPOT')
    sc = _scene('Scene', [sun, spot], spot_cones=True,
                spot_cone_density=1.0)
    out = _said(lambda: LU.sort_file(_data([sc], [sun, spot])))
    check('an older file with the switch on whose only Volumetric is a '
          "Sun's keeps Beam Density 1",
          float(sc.halcyon.spot_cone_density) == 1.0,
          f'{float(sc.halcyon.spot_cone_density):.3f}')
    check('...is stamped, carries no mark, and the console announces no '
          'kept beams',
          sc.halcyon.light_units_version == LU.UNITS_VERSION
          and not LU.beams_kept(sc) and 'Beam Density' not in out)
    # the first beam the user adds there is on the new unit
    sc2 = _scene('Hemi', spot_cones=True, spot_cone_density=1.0)
    hemi = _lamp('Sky', 'SUN', volumetric=1.0)
    LU.sort_file(_data([sc2], [hemi, _lamp('P', 'POINT'),
                               _lamp('A', 'AREA', decay_end=25.0)]))
    check('...with a Point and an Area lamp without a Volumetric beside '
          'it too', float(sc2.halcyon.spot_cone_density) == 1.0)
    for kind in ('SPOT', 'POINT', 'AREA'):
        sc3 = _scene('S', spot_cones=True, spot_cone_density=1.0)
        la = _lamp('L', kind, volumetric=0.5, decay_end=25.0)
        LU.sort_file(_data([sc3], [la, _lamp('Sun', 'SUN', volumetric=1.0)]))
        check(f'a {kind.title()} lamp with a Volumetric is a beam lamp: '
              'the file is rescaled',
              abs(float(sc3.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9)


# ------------------------------------------------------ (b) linked lamps


def test_b_linked_beam_lamps():
    """NEUT-2: a beam lamp linked from a library draws its beam like a
    local one. A linked Area lamp's Volumetric is written at every
    load, as its 'BI' is."""
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy
        p_old, p_kept, p_sorted, p_eev = _marks()
        try:
            # ---- a linked Spot
            key = _lamp('Key', 'SPOT', library=_lib(p_old), volumetric=0.02)
            shot = _scene('Shot', [key], spot_cones=True,
                          spot_cone_density=1.0)
            LU.sort_file(_data([shot], [key]))
            check('a shot file whose beam lamp is linked has its Beam '
                  'Density multiplied by 64 pi^2',
                  abs(float(shot.halcyon.spot_cone_density) / GAIN - 1.0)
                  < 1e-9, f'{float(shot.halcyon.spot_cone_density):.3f}')
            check("...the linked lamp's Volumetric is not touched, the "
                  'scene carries the mark',
                  float(key.halcyon.volumetric) == 0.02
                  and LU.beams_kept(shot)
                  and shot.halcyon.beam_lamp_shafts is True)

            # ---- a linked Area lamp, opened twice
            def panel(path=p_old, **kw):
                kw.setdefault('volumetric', 3.0)
                kw.setdefault('decay_end', 10.0)
                return _lamp('Panel', 'AREA', library=_lib(path), **kw)
            lamp = panel()
            shot = _scene('Shot', [lamp], spot_cones=True,
                          spot_cone_density=8.0)
            s.enable()
            bpy.data = _data([shot], [lamp])
            fakebpy.file_load('shot_area.blend')
            d1 = float(shot.halcyon.spot_cone_density)
            v1 = float(lamp.halcyon.volumetric)
            check('first open: Beam Density x 64 pi^2 and the linked Area '
                  "lamp's Volumetric over 2 Distance^2 (3 / 200)",
                  abs(d1 / (8.0 * GAIN) - 1.0) < 1e-9
                  and abs(v1 / 0.015 - 1.0) < 1e-9
                  and lamp.halcyon.area_power == 'BI',
                  f'density {d1:.2f}, Volumetric {v1:.6g}')
            LU.sort_file(bpy.data)
            LU.sort_linked(bpy.data)
            fakebpy.fire('undo_post', None)
            check('...and no later sort of the session divides it again',
                  float(lamp.halcyon.volumetric) == v1
                  and lamp[LU.DIVIDED_KEY] == v1)
            LU.unregister()
            LU._DIVIDED.clear()
            LU.register()
            check('...nor does the add-on disabled and enabled again, or '
                  'updated (the lamp itself says what it was left with)',
                  float(lamp.halcyon.volumetric) == v1)
            # the save stored the scene; the lamp is read from its
            # library again at the next load
            fakebpy.fire('save_pre', None)
            again = panel()
            bpy.data = _data([shot], [again])
            fakebpy.file_load('shot_area.blend')
            check('second open (the scene is stamped now): the Density is '
                  'not rescaled again, the lamp read from its library is '
                  'divided again, once',
                  float(shot.halcyon.spot_cone_density) == d1
                  and float(again.halcyon.volumetric) == v1
                  and again.halcyon.area_power == 'BI',
                  f'{float(again.halcyon.volumetric):.6g}')
            # Library.reload(): the same datablock, its values read again
            again.halcyon.volumetric = 3.0
            fakebpy.fire('blend_import_post', types.SimpleNamespace(
                process_stage='DONE', import_items=[]))
            check('a library reload hands the lamp back undivided: the '
                  'sweep after the import divides it again',
                  float(again.halcyon.volumetric) == v1)
            # the user switched the kept shafts off: still a kept scene
            shot.halcyon.beam_lamp_shafts = False
            third = panel()
            bpy.data = _data([shot], [third])
            fakebpy.file_load('shot_area.blend')
            check('with the kept shafts switched OFF the scene is still a '
                  'kept scene (the mark is stored): the linked lamp is '
                  'divided all the same',
                  LU.beams_kept(shot)
                  and float(third.halcyon.volumetric) == v1)

            # ---- which library still holds the old unit's dial
            def opened(path, **kw):
                la = panel(path, **kw)
                bpy.data = _data([shot], [la])
                fakebpy.file_load('x.blend')
                return float(la.halcyon.volumetric)
            check('a library that was sorted and kept beams of its own '
                  'divided the dial itself: left alone',
                  opened(p_kept, area_power='BI') == 3.0)
            check('a sorted library that never drew a beam holds the dial '
                  'an older lamp always had (Blender Internal units): '
                  'divided', opened(p_sorted, area_power='BI') == v1)
            check('...but a lamp in watts there was made since: left alone',
                  opened(p_sorted, area_power='WATTS') == 3.0)
            check('a library that cannot be read decides nothing',
                  opened('/nowhere/gone.blend', area_power='BI') == 3.0)
            # the Distance an Area lamp's beam reads
            from .. import export as EX
            watts = _lamp('W', 'AREA', area_power='WATTS', decay_end=25.0)
            check('a lamp in watts is divided by the Distance its beam '
                  'reads (the fixed sqrt 2 of the export, not the dial)',
                  LU._beam_distance(watts) == EX.AREA_WATTS_DISTANCE
                  and LU._beam_distance(panel(area_power='BI')) == 10.0)
            bare = types.SimpleNamespace(
                name='NoUid', type='AREA', library=_lib(p_old),
                halcyon=_Group(_L_NAMES, volumetric=3.0, decay_end=10.0))
            bpy.data = _data([shot], [bare])
            LU.sort_linked(bpy.data)
            LU.sort_linked(bpy.data)
            check('...and a linked lamp is divided once whatever names it',
                  float(bare.halcyon.volumetric) == v1)
            # a file without a kept scene
            plain = _scene('New', spot_cones=True, spot_cone_density=1.0,
                           light_units_version=LU.UNITS_VERSION)
            la = panel()
            bpy.data = _data([plain], [la])
            fakebpy.file_load('new.blend')
            check('in a file with no kept scene a linked older Area lamp '
                  'keeps its Volumetric (and its Blender Internal units)',
                  float(la.halcyon.volumetric) == 3.0
                  and la.halcyon.area_power == 'BI'
                  and float(plain.halcyon.spot_cone_density) == 1.0)
        finally:
            for p in (p_old, p_kept, p_sorted, p_eev):
                os.remove(p)


# ----------------------------------------------- (c) the kept Light Shafts


def _stage(lights):
    st = base_settings(W, H)
    sc = demo_scene(st)
    sc.lights = list(lights)
    return sc, st


def _beam_lights():
    spot = Light(type='SPOT', name='Key', position=(-3.0, -2.5, 4.5),
                 direction=(0.5, 0.4, -0.75), energy=600.0,
                 spot_size=0.7, volumetric=1.0, shadow='NONE')
    point = Light(type='POINT', name='Bulb', position=(2.5, -2.0, 2.5),
                  energy=300.0, volumetric=0.5, shadow='NONE')
    area = Light(type='AREA', name='Panel', position=(0.0, -1.0, 4.0),
                 direction=(0.0, 0.0, -1.0), energy=2.0, volumetric=0.015,
                 shadow='NONE')
    area.decay_end = 10.0
    # its vanishing point lies ahead of the demo camera
    sun = Light(type='SUN', name='Sun', direction=(0.6, -0.7, -0.3),
                energy=2.0, volumetric=0.4, shadow='NONE')
    return [spot, point, area, sun]


def test_c_kept_scenes_keep_their_shafts():
    """NEUT-3: the old frame had the beam AND the beam lamp's shafts.
    keep_beams marks the scenes it rescales; shaft_sources honours the
    mark."""
    _bpy()
    from .. import light_units as LU
    from .. import properties as PR
    # ---- the property
    import dataclasses
    fld = {f.name: f for f in dataclasses.fields(RenderSettings)}
    check('RenderSettings carries beam_lamp_shafts, off by default',
          'beam_lamp_shafts' in fld
          and fld['beam_lamp_shafts'].default is False
          and RenderSettings().beam_lamp_shafts is False)
    check('...with a label and a tooltip of 40+ characters, built into '
          'the Scene settings as a Bool',
          len(PR.DESCRIPTIONS.get('beam_lamp_shafts', '')) >= 40
          and PR.LABELS.get('beam_lamp_shafts') == 'Shafts From Beam Lamps'
          and 'beam_lamp_shafts' in PR._build()
          and LU.MARK == 'beam_lamp_shafts')
    from ..presets.library import PRESERVED, reset_settings
    st = RenderSettings()
    st.beam_lamp_shafts, st.spot_cone_density = True, 631.0
    reset_settings(st)
    check('a preset\'s reset returns it with Beam Density (neither is '
          'preserved: the scene is on the new unit then)',
          'beam_lamp_shafts' not in PRESERVED
          and 'spot_cone_density' not in PRESERVED
          and st.beam_lamp_shafts is False and st.spot_cone_density == 1.0)

    # ---- the sort stores it
    spot = _lamp('Spot', 'SPOT', volumetric=1.0)
    area = _lamp('Panel', 'AREA', volumetric=3.0, decay_end=10.0)
    on = _scene('Stage', [spot, area], spot_cones=True,
                spot_cone_density=0.02)
    off = _scene('NoCones', [area], spot_cone_density=2.0)
    out = _said(lambda: LU.sort_file(_data([on, off], [spot, area])))
    check('the scene whose beams were kept carries the mark, stored and '
          'on', _stored(on.halcyon, 'beam_lamp_shafts')
          and on.halcyon.beam_lamp_shafts is True and LU.beams_kept(on))
    check('...and so does the scene of the same file that has the switch '
          'off: it reads the same divided Area dials (its Density is '
          'left alone)',
          LU.beams_kept(off) and float(off.halcyon.spot_cone_density) == 2.0
          and abs(float(area.halcyon.volumetric) / 0.015 - 1.0) < 1e-9)
    check('the console line says what was kept, the shafts included',
          'Beam Density rescaled' in out and 'Light Shafts' in out
          and 'Shafts From Beam Lamps' in out and out.count('[Halcyon]') == 1)
    for hs, want in ((_Group(_S_NAMES), False),
                     (_Group(_S_NAMES, beam_lamp_shafts=True), True),
                     (_Group(_S_NAMES, beam_lamp_shafts=False), True)):
        check(f'beams_kept reads that the mark is STORED (stored '
              f'{_stored(hs, "beam_lamp_shafts")}, value '
              f'{bool(hs.beam_lamp_shafts)})',
              LU.beams_kept(types.SimpleNamespace(halcyon=hs)) is want)
    check('...and its value where a group cannot say what is stored',
          LU.beams_kept(types.SimpleNamespace(halcyon=types.SimpleNamespace(
              beam_lamp_shafts=True))) is True
          and LU.beams_kept(types.SimpleNamespace(
              halcyon=types.SimpleNamespace())) is False)

    # ---- the render honours it
    sc, st = _stage(_beam_lights())
    vp = R.camera_matrices(sc.camera, W, H)[2]

    def sources(cones, kept):
        st.spot_cones, st.beam_lamp_shafts = cones, kept
        got = R.shaft_sources(sc, st, vp)
        return [round(v, 9) for _xy, v in got]
    every = sources(False, False)
    check('switch off: every lamp with a Volumetric throws shafts at its '
          "slider's value (as before)",
          every == [1.0, 0.5, 0.015, 0.4], str(every))
    check('switch on, no mark: only the Sun (one lamp, one effect)',
          sources(True, False) == [0.4], str(sources(True, False)))
    kept = sources(True, True)
    check('switch on, marked: the Spot and the Point lamp throw the '
          'shafts they threw, the Area lamp at the value its slider held '
          '(0.015 x 2 x 10^2 = 3), the Sun unchanged',
          kept == [1.0, 0.5, 3.0, 0.4], str(kept))
    check('...and the Area lamp reads the same with the switch off (the '
          'dial was divided either way)',
          sources(False, True) == [1.0, 0.5, 3.0, 0.4])
    # the dial comes back as the float it was
    check('3.0 at the factory Distance 25 comes back 3.0 exactly (the '
          'plain product gives 3.0000002)',
          R._kept_area_dial(float(f32(3.0 / 1250.0)), 25.0) == 3.0
          and float(f32(float(f32(3.0 / 1250.0)) * 1250.0)) != 3.0)
    rng = np.random.default_rng(254)
    miss = 0
    for v0 in np.round(rng.uniform(0.001, 4.0, 400), 3).astype(f32):
        for d in (25.0, 10.0, float(f32(rng.uniform(0.5, 100.0)))):
            q = float(f32(float(v0) / (2.0 * d * d)))
            miss += f32(R._kept_area_dial(q, d)) != v0
    check('every typed dial (three decimals, any Distance) is recovered '
          'exactly', miss == 0, f'{miss} of 1200')
    worst = 0
    for v0, d in zip(rng.uniform(0.001, 4.0, 2000).astype(f32),
                     rng.uniform(0.5, 200.0, 2000).astype(f32)):
        q = float(f32(float(v0) / (2.0 * float(d) ** 2)))
        got = f32(R._kept_area_dial(q, float(d)))
        worst = max(worst, abs(int(got.view(np.int32))
                               - int(v0.view(np.int32))))
    check('a dragged dial is at most one float step away', worst <= 1,
          f'{worst} step(s)')

    # ---- the frame
    def frame(kept):
        sc, st = _stage(_beam_lights()[:1])
        st.spot_cones, st.spot_cone_density = True, 0.02 * GAIN
        st.beam_lamp_shafts = kept
        st.shaft_threshold, st.shaft_length = 0.4, 0.4
        img = R.render(sc, st)
        rgb = PO.process(img[:, :, :3], st, frame=1, seed=st.seed,
                         depth=getattr(sc, 'last_depth', None),
                         shaft_sources=getattr(sc, 'last_shafts', None))
        return img, rgb, list(sc.last_shafts or ())
    lin0, rgb0, src0 = frame(False)
    lin1, rgb1, src1 = frame(True)
    check('a Spot at Volumetric 1 with the Density trimmed (the file that '
          'moved by 255 codes): the mark changes nothing before post',
          np.array_equal(lin0, lin1) and src0 == [] and len(src1) == 1
          and src1[0][1] == 1.0)
    codes = float(np.abs(rgb1.astype(np.float64) - rgb0).max()) * 255.0
    check('...and puts the lamp\'s shafts back into the frame after post',
          codes > 8.0, f'{codes:.1f} codes')
    # ---- the roads: one list for all of them
    from . import fakedevice
    from ..core import lights as LI
    from ..gpu import shade as GSH

    def road(device):
        sc, st = _stage(_beam_lights())
        st.spot_cones, st.beam_lamp_shafts = True, True
        st.render_device = device
        LI.clear_shadow_cache()
        R._GBUF_CACHE.clear()
        GSH._PLAN_CACHE.clear()
        if device == 'GPU':
            with fakedevice.installed():
                img = np.asarray(R.render(sc, st))
        else:
            img = np.asarray(R.render(sc, st))
        return (img[..., :3].astype(np.float64), list(sc.last_shafts or ()),
                bool(getattr(st, '_frame_gpu_shaded', False)))
    c_img, c_src, _hit = road('CPU')
    g_img, g_src, g_hit = road('GPU')
    check('the GPU road hands post the same kept shaft sources as the CPU '
          'road (four lamps, the Area lamp at 3)',
          c_src == g_src and [round(v, 9) for _xy, v in c_src]
          == [1.0, 0.5, 3.0, 0.4], f'GPU shaded: {g_hit}')
    d = float(np.abs(c_img - g_img).max())
    check('...under the frame it draws within the deferred bar', d < 6e-3,
          f'max |CPU - GPU| {d:.2e}')
    from ..core import parallel as PAR
    import inspect
    check('the worker pool and the viewport read the same function',
          'shaft_sources' in inspect.getsource(PAR))


# ------------------------------------------------------------- (d) append


def test_d_append_of_an_older_scene_or_lamp():
    """NEUT-4: an older Scene that is appended keeps its beams, and is
    stamped as sorted; a lone beam lamp is named."""
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy
        p_old, p_kept, p_sorted, p_eev = _marks()
        try:
            here = _scene('Scene', spot_cones=True, spot_cone_density=1.0,
                          light_units_version=LU.UNITS_VERSION)
            key = _lamp('Key', 'SPOT', volumetric=0.02)
            got = _scene('Scene.001', [key], spot_cones=True,
                         spot_cone_density=1.0)
            s.enable()
            bpy.data = _data([here, got], [key])
            ctx = types.SimpleNamespace(process_stage='DONE', import_items=[
                _item(got, p_old, 'SCENE'), _item(_ob(key), p_old, 'OBJECT'),
                _item(key, p_old, 'LIGHT')])
            out = _said(lambda: fakebpy.fire('blend_import_post', ctx))
            check('an appended older Scene has its Beam Density multiplied '
                  'by 64 pi^2, carries the mark and the stamp',
                  abs(float(got.halcyon.spot_cone_density) / GAIN - 1.0)
                  < 1e-9 and LU.beams_kept(got)
                  and got.halcyon.light_units_version == LU.UNITS_VERSION,
                  f'{float(got.halcyon.spot_cone_density):.3f}')
            check('...the scene that was there is not touched, the console '
                  'says what was kept, once',
                  float(here.halcyon.spot_cone_density) == 1.0
                  and not LU.beams_kept(here)
                  and out.count('Beam Density rescaled') == 1
                  and 'Scene.001' in out)
            fakebpy.fire('save_pre', None)
            check('the save that follows stamps nothing new onto it',
                  abs(float(got.halcyon.spot_cone_density) / GAIN - 1.0)
                  < 1e-9)
            # an Area beam
            panel = _lamp('Panel', 'AREA', volumetric=3.0, decay_end=10.0)
            got2 = _scene('Scene.002', [panel], spot_cones=True,
                          spot_cone_density=8.0)
            bpy.data = _data([here, got2], [panel])
            LU._forget()
            fakebpy.fire('blend_import_post', types.SimpleNamespace(
                process_stage='DONE', import_items=[
                    _item(got2, p_old, 'SCENE'),
                    _item(panel, p_old, 'LIGHT')]))
            check("an appended older Scene with an Area beam: its lamp's "
                  'Volumetric over 2 Distance^2, on Blender Internal units',
                  abs(float(panel.halcyon.volumetric) / 0.015 - 1.0) < 1e-9
                  and abs(float(got2.halcyon.spot_cone_density)
                          / (8.0 * GAIN) - 1.0) < 1e-9
                  and panel.halcyon.area_power == 'BI')
            # the same scene appended a second time: Blender reuses the
            # lamp it made local the first time
            got3 = _scene('Scene.003', [panel], spot_cones=True,
                          spot_cone_density=8.0)
            bpy.data.scenes.append(got3)
            fakebpy.fire('blend_import_post', types.SimpleNamespace(
                process_stage='DONE', import_items=[
                    _item(got3, p_old, 'SCENE'),
                    _item(panel, p_old, 'LIGHT', 'REUSE_LOCAL')]))
            check('...appended again, the lamp Blender reused is not '
                  'divided twice',
                  abs(float(panel.halcyon.volumetric) / 0.015 - 1.0) < 1e-9
                  and LU.beams_kept(got3))
            # scenes that are not older Halcyon scenes
            for path, why in ((p_kept, 'a sorted file'),
                              (p_sorted, 'a sorted file without the mark')):
                sc = _scene('S', [key], spot_cones=True,
                            spot_cone_density=2.0)
                bpy.data = _data([here, sc], [key])
                LU.sort_import([_item(sc, path, 'SCENE')])
                check(f'a Scene from {why} is left as it arrives',
                      float(sc.halcyon.spot_cone_density) == 2.0
                      and not LU.beams_kept(sc))
            sun = _lamp('Sun', 'SUN', volumetric=0.5)
            sc = _scene('Sunny', [sun], spot_cones=True,
                        spot_cone_density=1.0)
            bpy.data = _data([here, sc], [sun])
            LU.sort_import([_item(sc, p_old, 'SCENE'),
                            _item(sun, p_old, 'LIGHT')])
            check("an appended older Scene whose only Volumetric is a Sun's "
                  'is stamped and not rescaled',
                  float(sc.halcyon.spot_cone_density) == 1.0
                  and sc.halcyon.light_units_version == LU.UNITS_VERSION
                  and not LU.beams_kept(sc))
            # an older scene that never drew a beam, into a kept file
            kept_sc = _scene('Kept', spot_cones=True,
                             spot_cone_density=GAIN, beam_lamp_shafts=True,
                             light_units_version=LU.UNITS_VERSION)
            shaft = _lamp('ShaftsOnly', 'AREA', volumetric=2.0,
                          decay_end=5.0)
            quiet = _scene('Quiet', [shaft], spot_cone_density=1.0)
            bpy.data = _data([kept_sc, quiet], [shaft])
            LU.sort_import([_item(quiet, p_old, 'SCENE'),
                            _item(shaft, p_old, 'LIGHT')])
            check('an appended older Scene with the switch off keeps its '
                  "Area lamp's dial (the shafts it threw read it), also "
                  'in a file that has a kept scene',
                  float(shaft.halcyon.volumetric) == 2.0
                  and not LU.beams_kept(quiet)
                  and quiet.halcyon.light_units_version == LU.UNITS_VERSION)
            linked = _scene('Linked', [key], library=_lib(p_old),
                            spot_cones=True, spot_cone_density=1.0)
            LU.sort_import([_item(linked, p_old, 'SCENE')])
            check('a LINKED scene is not written to (nothing on it can be '
                  'saved from here)',
                  float(linked.halcyon.spot_cone_density) == 1.0
                  and not _stored(linked.halcyon, 'light_units_version'))

            # ---- a lone beam lamp
            bpy.data = _data([here], [key])
            LU._forget()
            out = _said(lambda: LU.sort_import([
                _item(_ob(key), p_old, 'OBJECT'),
                _item(key, p_old, 'LIGHT')]))
            check('an older beam lamp appended into a file with no kept '
                  'scene is named on the console with the factor its beam '
                  'lost, once (its dial cannot carry 631.65)',
                  out.count('[Halcyon]') == 1 and 'Key' in out
                  and '631.65' in out
                  and float(key.halcyon.volumetric) == 0.02, out.strip()[:90])
            out = _said(lambda: LU.sort_import([_item(key, p_old, 'LIGHT')]))
            check('...and not a second time', out == '')
            fresh = _lamp('Fresh', 'SPOT', volumetric=1.0)
            out = _said(lambda: LU.sort_import([
                _item(fresh, p_kept, 'LIGHT'),
                _item(_lamp('NoBeam', 'SPOT'), p_old, 'LIGHT'),
                _item(_lamp('Sun', 'SUN', volumetric=1.0), p_old, 'LIGHT')]))
            check('a beam lamp from a sorted file, a lamp without a '
                  'Volumetric and a Sun say nothing', out == '')
            kept_sc = _scene('Kept', spot_cones=True,
                             spot_cone_density=GAIN, beam_lamp_shafts=True,
                             light_units_version=LU.UNITS_VERSION)
            late = _lamp('Late', 'AREA', volumetric=2.0, decay_end=5.0)
            spot2 = _lamp('Spot2', 'SPOT', volumetric=0.03)
            bpy.data = _data([kept_sc], [late, spot2])
            out = _said(lambda: LU.sort_import([
                _item(late, p_old, 'LIGHT'), _item(spot2, p_old, 'LIGHT')]))
            check('appended into a file that HAS a kept scene, an older '
                  "Area lamp's Volumetric is divided for it (2 / 50) and a "
                  "Spot's is left; nothing to announce",
                  abs(float(late.halcyon.volumetric) / 0.04 - 1.0) < 1e-9
                  and float(spot2.halcyon.volumetric) == 0.03
                  and 'appended from' not in out)
            # Ctrl+C / Ctrl+V goes through a partial .blend with no
            # scene: no stamp, and no sign of Halcyon either
            clip = _blend([])
            try:
                pasted = _lamp('Late.001', 'AREA', volumetric=0.04,
                               decay_end=5.0, area_power='BI')
                bpy.data = _data([kept_sc], [late, pasted])
                out = _said(lambda: LU.sort_import([
                    _item(pasted, clip, 'LIGHT')]))
                check('an Area beam lamp copied and pasted inside a kept '
                      'file was divided already: the paste does not '
                      'divide it again',
                      float(pasted.halcyon.volumetric) == 0.04 and out == '')
                made = _lamp('Made.001', 'SPOT', volumetric=1.0)
                bpy.data = _data([here], [made])
                out = _said(lambda: LU.sort_import([
                    _item(made, clip, 'LIGHT')]))
                check('...and a beam lamp pasted in a new file is not '
                      'announced as an older one', out == '')
                bpy.data = _data([kept_sc], [pasted])
                pasted.library = _lib(clip)
                LU.sort_linked(bpy.data)
                check('...nor is a lamp linked from a file with no sign '
                      'of Halcyon divided',
                      float(pasted.halcyon.volumetric) == 0.04)
            finally:
                os.remove(clip)
        finally:
            for p in (p_old, p_kept, p_sorted, p_eev):
                os.remove(p)


# ------------------------------------------- (e) late enable, undo, redo


def _restore(scene, lamps, **stored):
    """What a memfile undo does to the stubs: the scene and the lamps
    are back at the given stored values."""
    object.__setattr__(scene.halcyon, '_stored', dict(stored))
    for la, vals in lamps:
        object.__setattr__(la.halcyon, '_stored', dict(vals))


def test_e_late_enable_then_undo_redo_save():
    """NEUT-1: the add-on enabled over an open older file writes outside
    the undo stack. An undo restores the state from before; the kept
    values come back with it, and the save stores them."""
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy
        spot = _lamp('Key', 'SPOT', volumetric=0.02)
        area = _lamp('Panel', 'AREA', volumetric=3.0, decay_end=10.0)
        sc = _scene('Scene', [spot, area], spot_cones=True,
                    spot_cone_density=8.0)
        before = dict(spot_cones=True, spot_cone_density=8.0)
        lamps0 = [(spot, dict(volumetric=0.02)),
                  (area, dict(volumetric=3.0, decay_end=10.0))]
        bpy.data = _data([sc], [spot, area])
        lines = []
        lines.append(_said(LU.register))

        def state():
            return (float(sc.halcyon.spot_cone_density),
                    float(area.halcyon.volumetric),
                    int(sc.halcyon.light_units_version),
                    LU.beams_kept(sc), area.halcyon.area_power)
        want = state()
        check('enabled over the open older file: sorted at once',
              abs(want[0] / (8.0 * GAIN) - 1.0) < 1e-9
              and abs(want[1] / 0.015 - 1.0) < 1e-9
              and want[2:] == (LU.UNITS_VERSION, True, 'BI'), str(want))
        after = dict(sc.halcyon._stored)
        lamps1 = [(la, dict(la.halcyon._stored)) for la in (spot, area)]
        for step in ('undo 1', 'undo 2'):
            if step == 'undo 2':
                # the add-on disabled and enabled again in between: the
                # scenes of the late sort are still remembered
                LU.unregister()
                lines.append(_said(LU.register))
            _restore(sc, lamps0, **before)
            lines.append(_said(lambda: fakebpy.fire('undo_post', None)))
            check(f'{step} restores the state from before the sort: Beam '
                  'Density, the Area dial, the mark, the stamp and the '
                  "'BI' are written again, once",
                  state() == want, str(state()))
            if step == 'undo 1':
                _restore(sc, lamps1, **after)
                lines.append(_said(lambda: fakebpy.fire('redo_post', None)))
                check('redo brings the sorted state back: nothing is '
                      'written twice', state() == want, str(state()))
        fakebpy.fire('save_pre', None)
        check('the save that follows stores the kept values (it stamped '
              'Beam Density 8 before)', state() == want)
        told = ''.join(lines)
        check('the console was told once, whatever was undone',
              told.count('Beam Density rescaled') == 1
              and told.count('keep their Blender Internal') == 1,
              f"{told.count('[Halcyon]')} line(s)")

        # a scene made AFTER the late sort, then an undo that hands the
        # old scene back unsorted: only the old one is sorted again
        new_spot = _lamp('NewSpot', 'SPOT', volumetric=1.0)
        new_sc = _scene('Scene.001', [new_spot], spot_cones=True,
                        spot_cone_density=1.0)
        bpy.data.scenes.append(new_sc)
        bpy.data.lights.append(new_spot)
        _restore(sc, lamps0, **before)
        fakebpy.fire('undo_post', None)
        check('a scene made after the late sort is not one of its scenes: '
              'an undo that sorts the old scene again leaves it on the '
              'new unit',
              state() == want
              and float(new_sc.halcyon.spot_cone_density) == 1.0
              and not LU.beams_kept(new_sc))

        # ---- the normal session: load_post sorted the file
        LU.unregister()
        s.enable()
        spot = _lamp('Key', 'SPOT', volumetric=0.02)
        old = _scene('Scene', [spot], spot_cones=True, spot_cone_density=1.0)
        bpy.data = _data([old], [spot])
        fakebpy.file_load('spot.blend')
        check('File > Open: the sort is part of the undo stack\'s first '
              'state, so no scene is remembered for undo',
              abs(float(old.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9
              and not LU._LATE_SCENES)
        new_sc = _scene('Scene.001', [new_spot], spot_cones=True,
                        spot_cone_density=1.0)
        bpy.data.scenes.append(new_sc)
        bpy.data.scenes.remove(old)
        fakebpy.fire('undo_post', None)
        fakebpy.fire('redo_post', None)
        check('...and a new scene with a beam on the new unit (the old '
              'scene deleted) is never rescaled by an undo',
              float(new_sc.halcyon.spot_cone_density) == 1.0
              and not LU.beams_kept(new_sc)
              and not _stored(new_sc.halcyon, 'light_units_version'))
        fakebpy.fire('save_pre', None)
        check('the save stamps it as it stands',
              new_sc.halcyon.light_units_version == LU.UNITS_VERSION
              and float(new_sc.halcyon.spot_cone_density) == 1.0
              and not LU.beams_kept(new_sc))


# ------------------------------------------ (f) a pending sort and a save


def test_f_a_pending_sort_runs_before_the_save_stamps():
    """save_pre stamps every scene; a sort that still waits for its
    timer would find the file closed to it."""
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy
        eng = LU.ENGINE.encode()
        on_disk = _blend([eng, b'SCScene\x00', b'LAKey\x00'])
        try:
            key = _lamp('Key', 'SPOT', volumetric=0.02)
            made = _lamp('MadeMeanwhile', 'SPOT', volumetric=1.0)
            old = _scene('Scene', [key], spot_cones=True,
                         spot_cone_density=1.0)
            new = _scene('Scene.001', [made], spot_cones=True,
                         spot_cone_density=1.0)
            waiting = _data([old, new], [key, made], filepath=on_disk)
            bpy.data = types.SimpleNamespace()        # the stub
            bpy.context = types.SimpleNamespace()     # no road behind it
            LU.register()
            check('with no road to the data the sort is left pending',
                  LU._PENDING[0] is True
                  and float(old.halcyon.spot_cone_density) == 1.0)
            bpy.data = waiting
            fakebpy.fire('save_pre', None)
            check('a save before the timer runs the sort first: the scene '
                  'the file on disk holds keeps its beams',
                  LU._PENDING[0] is False
                  and abs(float(old.halcyon.spot_cone_density) / GAIN - 1.0)
                  < 1e-9 and LU.beams_kept(old),
                  f'{float(old.halcyon.spot_cone_density):.3f}')
            check('...a scene made in the meantime is new: stamped by the '
                  'save, not rescaled',
                  float(new.halcyon.spot_cone_density) == 1.0
                  and new.halcyon.light_units_version == LU.UNITS_VERSION
                  and not LU.beams_kept(new))
            check('file_holds reads a Scene datablock\'s name from the file '
                  '(code, name, terminator)',
                  LU.file_holds(on_disk, b'SC', 'Scene') is True
                  and LU.file_holds(on_disk, b'SC', 'Scen') is False
                  and LU.file_holds(on_disk, b'LA', 'Key') is True
                  and LU.file_holds('/nowhere/x.blend', b'SC', 'S') is None)
            # both scenes handed back as they were before the sort
            for sc in (old, new):
                object.__setattr__(sc.halcyon, '_stored', dict(
                    spot_cones=True, spot_cone_density=1.0))
            fakebpy.fire('undo_post', None)
            check('an undo that restores it unsorted sorts it again, and '
                  'only it (the file on disk still decides)',
                  abs(float(old.halcyon.spot_cone_density) / GAIN - 1.0)
                  < 1e-9 and float(new.halcyon.spot_cone_density) == 1.0)
            bpy.app.timers.pump()
        finally:
            os.remove(on_disk)


# ------------------------------------------- (g) a linked collection


def test_g_lamps_inside_a_linked_collection():
    """L1: bpy.data.libraries.load(link=True) of a collection or a
    scene hands the handler ONE item; the lamps behind it are indirect
    datablocks, and were left in watts until the file was reopened."""
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy
        p_old, p_kept, p_sorted, p_eev = _marks()
        try:
            soft = _lamp('Soft', 'AREA', library=_lib(p_old))
            rim = _lamp('Rim', 'AREA', library=_lib(p_old))
            newer = _lamp('Newer', 'AREA', library=_lib(p_sorted))
            eevee = _lamp('Eevee', 'AREA', library=_lib(p_eev))
            here = _scene('Scene', light_units_version=LU.UNITS_VERSION)
            s.enable()
            bpy.data = _data([here], [soft, rim, newer, eevee])
            coll = types.SimpleNamespace(name='Stage', library=_lib(p_old))
            out = _said(lambda: fakebpy.fire(
                'blend_import_post', types.SimpleNamespace(
                    process_stage='DONE',
                    import_items=[_item(coll, p_old, 'COLLECTION')])))
            check('a linked Collection is the only import item, and the '
                  'Area lamps inside it are on Blender Internal units at '
                  'link time',
                  soft.halcyon.area_power == 'BI'
                  and rim.halcyon.area_power == 'BI'
                  and _stored(soft.halcyon, 'area_power'))
            check('...judged by their library: a sorted library\'s lamp and '
                  'one from a file never used with Halcyon stay in watts',
                  not _stored(newer.halcyon, 'area_power')
                  and not _stored(eevee.halcyon, 'area_power'))
            check('...and named on the console, once',
                  out.count('[Halcyon]') == 1 and 'Rim, Soft' in out)
            out = _said(lambda: fakebpy.fire(
                'blend_import_post', types.SimpleNamespace(
                    process_stage='DONE', import_items=[])))
            check('a later import says nothing about them again', out == '')
            # the same through a linked Scene
            deep = _lamp('Deep', 'AREA', library=_lib(p_old))
            bpy.data.lights.append(deep)
            lsc = _scene('Lib', [deep], library=_lib(p_old))
            fakebpy.fire('blend_import_post', types.SimpleNamespace(
                process_stage='DONE',
                import_items=[_item(lsc, p_old, 'SCENE')]))
            check('libraries.load(link=True) of a Scene: its lamp too',
                  deep.halcyon.area_power == 'BI')
            early = _lamp('Early', 'AREA', library=_lib(p_old))
            bpy.data.lights.append(early)
            fakebpy.fire('blend_import_post', types.SimpleNamespace(
                process_stage='INIT', import_items=[]))
            check('nothing is swept before the import is done',
                  not _stored(early.halcyon, 'area_power'))
        finally:
            for p in (p_old, p_kept, p_sorted, p_eev):
                os.remove(p)


# ------------------------------------------------- (h) a file made new


def test_h_a_new_file_is_untouched():
    """The one-effect rule stands for every scene made since, and none
    of the doors writes onto one."""
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy
        spot = _lamp('Key', 'SPOT', volumetric=1.0)
        area = _lamp('Panel', 'AREA', volumetric=0.5, decay_end=25.0,
                     area_power='WATTS')
        saved = _scene('Saved', [spot, area], spot_cones=True,
                       spot_cone_density=1.5,
                       light_units_version=LU.UNITS_VERSION)
        made = _scene('MadeNow', [spot], spot_cones=True,
                      spot_cone_density=2.0)
        s.enable()
        bpy.data = _data([saved, made], [spot, area])
        out = _said(lambda: fakebpy.file_load('new.blend'))
        fakebpy.fire('undo_post', None)
        fakebpy.fire('redo_post', None)
        fakebpy.fire('blend_import_post', types.SimpleNamespace(
            process_stage='DONE', import_items=[]))
        fakebpy.fire('save_pre', None)
        check('a file saved since the round: no Density is rescaled, no '
              'dial divided, no mark stored, nothing printed -- through '
              'load, undo, redo, an import and a save',
              float(saved.halcyon.spot_cone_density) == 1.5
              and float(made.halcyon.spot_cone_density) == 2.0
              and float(area.halcyon.volumetric) == 0.5
              and float(spot.halcyon.volumetric) == 1.0
              and not _stored(saved.halcyon, 'beam_lamp_shafts')
              and not _stored(made.halcyon, 'beam_lamp_shafts')
              and area.halcyon.area_power == 'WATTS' and out == '')
        check('...and the save stamped the scene made in the session',
              made.halcyon.light_units_version == LU.UNITS_VERSION)
    # the render: the rule of spot-beam 3, lamp by lamp
    sc, st = _stage(_beam_lights())
    vp = R.camera_matrices(sc.camera, W, H)[2]
    for cones in (False, True):
        st.spot_cones = cones
        got = [v for _xy, v in R.shaft_sources(sc, st, vp)]
        want = [float(lt.volumetric) for lt in sc.lights
                if not (cones and str(lt.type) in R._VOLUME_KINDS)]
        check(f'default settings, Volumetric Lights {"on" if cones else "off"}'
              ': the shaft sources are the one-effect rule\'s', got == want,
              str(got))
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, 'ui.py'), encoding='utf8') as fh:
        ui = fh.read()
    row = ui.find("col.prop(hs, 'beam_lamp_shafts')")
    check('the panel draws the mark in ONE place, beside the Volumetric '
          'Lights dials, and only for a scene that carries it',
          ui.count("'beam_lamp_shafts'") == 1 and row > 0
          and 'light_units.beams_kept(context.scene)' in ui[row - 120:row]
          and ui.rfind('\nclass ', 0, row)
          == ui.rfind('\nclass HALCYON_PT_spot_cones(', 0, row))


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
    print('all R254 old-file checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
