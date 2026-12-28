"""R254: a file made before this round renders the frame it rendered.

Two units moved with the light round -- an Area lamp's Power and the
visible beam -- and light_units.py is what keeps an older file on the
ones it was lit with. The second review found the doors that sort did
not cover; each test here is one door, and each fails on the tree this
package forked from:

    (a) a scene whose only Volumetric is a Sun's never drew a beam, and
        is not rescaled (a Sun's Volumetric is the Light Shafts alone)
        -- each scene judged by the lamps IT shows, whatever road leads
        to them (a collection instance, a Geometry Nodes tree)
    (b) a beam lamp LINKED from a library counts; a linked Area lamp's
        Volumetric is divided at every load, once, while a local scene
        carries the mark
    (c) the scenes whose beams were kept carry a stored mark
        (`beam_lamp_shafts`), and the lamps with a beam go on throwing
        their Light Shafts there; an Area lamp whose Volumetric was
        divided notes the value its slider held and throws its shafts
        at that (light_units.shaft_strength -> Light.shaft_strength ->
        core/render.shaft_sources), a lamp added since at its slider's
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
    (i) the console lines are about datablocks, not names: a file opened
        while the add-on was disabled is told its own
    (j) a Beam Density the rescale would carry past the dial's range is
        cut there, and the console says by how much
    (k) R255 (field): a scene saved before 1.92 that shows Halcyon keeps
        the Generated Space its procedural textures were placed under
        (WORLD), once, at every door a scene comes in by; a stamped
        scene, a scene with no sign of Halcyon, a scene made in the
        session and a scene whose Generated Space somebody set keep
        theirs
    (l) R255 (field): the user's castle: a Brick on Generated over a
        long turned box renders the pre-1.92 picture after the load of
        an unstamped Halcyon scene and the 1.92 picture for a stamped one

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


class _Id(types.SimpleNamespace):
    """A datablock: one object, usable as a key (as a bpy ID is)."""
    __hash__ = object.__hash__


class _Lamp(_Id):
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
    return _Id(name=lamp.name, type='LIGHT', data=lamp, library=None)


def _instance(name, lamps):
    """An empty that instances a collection holding the lamps."""
    coll = _Id(name=name, all_objects=[_ob(la) for la in lamps])
    return _Id(name=name + 'Inst', type='EMPTY', data=None, library=None,
               instance_type='COLLECTION', instance_collection=coll)


def _scene(name, lamps=(), engine='HALCYON_RENDER', library=None,
           objects=(), **stored):
    return _Id(
        name=name, library=library, session_uid=_uid(),
        render=types.SimpleNamespace(engine=engine),
        objects=[_ob(la) for la in lamps] + list(objects),
        halcyon=_Group(_S_NAMES, **stored))


def _data(scenes, lights, filepath=''):
    return types.SimpleNamespace(scenes=list(scenes), lights=list(lights),
                                 filepath=filepath)


def _user_map(data, extra=()):
    """Blender's bpy.data.user_map for the stubs: {datablock: the set of
    datablocks that use it}, read from what the stubs model (a lamp by
    its objects, an object by the scene or the collection that holds
    it, a collection by the object that instances it) plus `extra`
    (used, user) pairs for a road they do not model."""
    def build():
        users = {}

        def use(used, user):
            users.setdefault(used, set()).add(user)

        def walk(objects, holder):
            for ob in objects:
                use(ob, holder)
                if getattr(ob, 'data', None) is not None:
                    use(ob.data, ob)
                coll = getattr(ob, 'instance_collection', None)
                if coll is not None:
                    use(coll, ob)
                    walk(coll.all_objects, coll)
        for sc in data.scenes:
            walk(sc.objects, sc)
        for used, user in extra:
            use(used, user)
        return users
    data.user_map = build
    return data


class _F32Group(_Group):
    """A light-settings group that stores Volumetric as Blender does: a
    float32, clamped to the property's hard range."""

    def __init__(self, names, hard_max, **stored):
        _Group.__init__(self, names)
        object.__setattr__(self, '_hard_max', hard_max)
        for k, v in stored.items():
            setattr(self, k, v)

    def __setattr__(self, name, value):
        if name == 'volumetric':
            value = float(np.float32(min(max(float(value), 0.0),
                                         self._hard_max)))
        self._stored[name] = value


def _lib(path):
    return types.SimpleNamespace(filepath=path, library=None)


def _item(idb, path, id_type, action=''):
    return types.SimpleNamespace(
        id=idb, id_type=id_type, append_action=action,
        source_libraries=[types.SimpleNamespace(filepath=path)],
        source_library=None)


def _stored(group, name):
    return group.is_property_set(name)


def _noted(lamp):
    """The note a divided lamp carries (what its dial was left with,
    what it held), or None."""
    from .. import light_units as LU
    try:
        left, held = lamp[LU.DIVIDED_KEY]
        return float(left), float(held)
    except Exception:                                           # noqa: BLE001
        return None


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
    """NEUT-5: a Sun's Volumetric is its Light Shafts. A scene whose only
    Volumetric is a Sun's is left on the new unit -- judged by the
    lamps it shows itself, not by its file's."""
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
    hemi = _lamp('Sky', 'SUN', volumetric=1.0)
    rest = [_lamp('P', 'POINT'), _lamp('A', 'AREA', decay_end=25.0)]
    sc2 = _scene('Hemi', [hemi] + rest, spot_cones=True,
                 spot_cone_density=1.0)
    LU.sort_file(_data([sc2], [hemi] + rest))
    check('...with a Point and an Area lamp without a Volumetric beside '
          'it too', float(sc2.halcyon.spot_cone_density) == 1.0)
    for kind in ('SPOT', 'POINT', 'AREA'):
        la = _lamp('L', kind, volumetric=0.5, decay_end=25.0)
        sun = _lamp('Sun', 'SUN', volumetric=1.0)
        sc3 = _scene('S', [la, sun], spot_cones=True, spot_cone_density=1.0)
        LU.sort_file(_data([sc3], [la, sun]))
        check(f'a {kind.title()} lamp with a Volumetric is a beam lamp: '
              'the scene that shows it is rescaled',
              abs(float(sc3.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9)

    # ---- each scene by the lamps IT shows (three scenes, one file)
    def three():
        key = _lamp('Key', 'SPOT', volumetric=0.02)
        b_only = _lamp('BOnly', 'AREA', volumetric=2.0, decay_end=6.0)
        c_sun = _lamp('CSun', 'SUN', volumetric=0.4)
        c_spot = _lamp('CSpot', 'SPOT')
        a = _scene('A', [key], spot_cones=True, spot_cone_density=1.0)
        b = _scene('B', [b_only], spot_cone_density=1.0)
        c = _scene('C', [c_sun, c_spot], spot_cones=True,
                   spot_cone_density=1.0)
        return a, b, c, b_only, _data([a, b, c],
                                      [key, b_only, c_sun, c_spot])
    for road in ('the scenes themselves', "Blender's user map"):
        a, b, c, b_only, data = three()
        if road != 'the scenes themselves':
            _user_map(data)
        out = _said(lambda: LU.sort_file(data))
        check(f'three scenes of one older file ({road}): the one that '
              'drew a spot beam is rescaled and marked',
              abs(float(a.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9
              and LU.beams_kept(a))
        check('...the one with the switch on whose only Volumetric is a '
              "Sun's never drew a beam: Beam Density 1, no mark (its "
              'first beam is on the new unit)',
              float(c.halcyon.spot_cone_density) == 1.0
              and not LU.beams_kept(c)
              and c.halcyon.light_units_version == LU.UNITS_VERSION,
              f'{float(c.halcyon.spot_cone_density):.3f}')
        check('...the one with the switch off is left as it is, and its '
              'own Area lamp goes on throwing the shafts its slider held',
              float(b.halcyon.spot_cone_density) == 1.0
              and not LU.beams_kept(b)
              and abs(float(b_only.halcyon.volumetric) * 72.0 / 2.0 - 1.0)
              < 1e-9 and LU.shaft_strength(b_only) == 2.0)
        check('...and the console names the rescaled scene alone',
              out.count('Beam Density rescaled') == 1
              and 'in A:' in out, out.strip()[:60])

    # ---- the roads from a scene to its lamps
    key = _lamp('IKey', 'SPOT', volumetric=0.02)
    inst = _scene('Inst', objects=[_instance('Lamps', [key])],
                  spot_cones=True, spot_cone_density=1.0)
    LU.sort_file(_data([inst], [key]))
    check('a beam lamp in a collection the scene shows through a '
          'collection INSTANCE draws its beam there: rescaled',
          abs(float(inst.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9
          and LU.beams_kept(inst),
          f'{float(inst.halcyon.spot_cone_density):.3f}')
    key = _lamp('Deep', 'POINT', volumetric=0.01)
    outer = _instance('Outer', [])
    outer.instance_collection.all_objects.append(_instance('Inner', [key]))
    nested = _scene('Nested', objects=[outer], spot_cones=True,
                    spot_cone_density=1.0)
    LU.sort_file(_data([nested], [key]))
    check('...an instance inside an instance too',
          abs(float(nested.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9)
    key = _lamp('SetKey', 'SPOT', volumetric=0.02)
    back = _scene('Set', [key], spot_cone_density=1.0)
    front = _scene('Front', spot_cones=True, spot_cone_density=1.0)
    front.background_set = back
    LU.sort_file(_data([front, back], [key]))
    check('...and a lamp of its background set',
          abs(float(front.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9
          and float(back.halcyon.spot_cone_density) == 1.0)
    # a road only the file's user map knows: a Geometry Nodes tree on a
    # mesh of the scene instances the collection that holds the lamp
    key = _lamp('ByNodes', 'SPOT', volumetric=0.02)
    lamp_ob = _ob(key)
    coll = _Id(name='ByNodes', all_objects=[lamp_ob])
    tree = _Id(name='NG')
    host = _Id(name='Host', type='MESH', data=None, library=None)
    nodes = _scene('Nodes', objects=[host], spot_cones=True,
                   spot_cone_density=1.0)
    other = _scene('Other', [_lamp('S', 'SUN', volumetric=0.5)],
                   spot_cones=True, spot_cone_density=1.0)
    data = _user_map(_data([nodes, other], [key]), extra=[
        (key, lamp_ob), (lamp_ob, coll), (coll, tree), (tree, host)])
    LU.sort_file(data)
    check('a lamp a Geometry Nodes tree instances into the scene is '
          'found through the file\'s user map: rescaled, and the scene '
          'beside it is not',
          abs(float(nodes.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9
          and float(other.halcyon.spot_cone_density) == 1.0,
          f'{float(nodes.halcyon.spot_cone_density):.3f}')
    key = _lamp('Key', 'SPOT', volumetric=0.02)
    mute = types.SimpleNamespace(
        name='Mute', library=None, session_uid=_uid(),
        render=types.SimpleNamespace(engine='HALCYON_RENDER'),
        halcyon=_Group(_S_NAMES, spot_cones=True, spot_cone_density=1.0))
    LU.sort_file(_data([mute], [key]))
    check('a scene that cannot say what it shows is judged by the whole '
          'file (the mistake is on the side of keeping a beam)',
          abs(float(mute.halcyon.spot_cone_density) / GAIN - 1.0) < 1e-9)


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
            check('...and no later sort of the session divides it again; '
                  'the lamp notes what it was left with and what it held',
                  float(lamp.halcyon.volumetric) == v1
                  and _noted(lamp) == (v1, 3.0))
            check('...its Light Shafts keep the value its slider held',
                  LU.shaft_strength(lamp) == 3.0)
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


def _beam_lights(kept=True):
    """A Spot, a Point, an Area lamp and a Sun, all with a Volumetric.
    `kept`: the Area lamp is one an older file's sort divided (3 at
    Distance 10 -> 0.015) and carries the strength its shafts keep, as
    the export hands it over; otherwise a lamp of a file made since."""
    spot = Light(type='SPOT', name='Key', position=(-3.0, -2.5, 4.5),
                 direction=(0.5, 0.4, -0.75), energy=600.0,
                 spot_size=0.7, volumetric=1.0, shadow='NONE')
    point = Light(type='POINT', name='Bulb', position=(2.5, -2.0, 2.5),
                  energy=300.0, volumetric=0.5, shadow='NONE')
    area = Light(type='AREA', name='Panel', position=(0.0, -1.0, 4.0),
                 direction=(0.0, 0.0, -1.0), energy=2.0, volumetric=0.015,
                 shadow='NONE')
    area.decay_end = 10.0
    if kept:
        area.shaft_strength = 3.0
    # its vanishing point lies ahead of the demo camera
    sun = Light(type='SUN', name='Sun', direction=(0.6, -0.7, -0.3),
                energy=2.0, volumetric=0.4, shadow='NONE')
    return [spot, point, area, sun]


def _added_area(volumetric=0.5, distance=25.0):
    """An Area lamp the user adds to a kept scene after its sort: no
    note, so no strength of its own."""
    lt = Light(type='AREA', name='Fresh', position=(1.0, -1.5, 3.5),
               direction=(0.0, 0.0, -1.0), energy=2.0,
               volumetric=volumetric, shadow='NONE')
    lt.decay_end = distance
    return lt


def test_c_kept_scenes_keep_their_shafts():
    """NEUT-3: the old frame had the beam AND the beam lamp's shafts.
    keep_beams marks the scenes it rescales and each divided Area lamp
    notes what its slider held; shaft_sources honours both."""
    _bpy()
    from .. import light_units as LU
    from .. import properties as PR
    from .. import export as EX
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
    lf = {f.name: f for f in dataclasses.fields(Light)}
    check('a Light carries the strength its shafts keep, None by default '
          '(the shafts read Volumetric)',
          'shaft_strength' in lf and lf['shaft_strength'].default is None)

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
    check('...the scene of the same file that has the switch off is left '
          'as it was: no mark, its Density untouched',
          not LU.beams_kept(off)
          and float(off.halcyon.spot_cone_density) == 2.0
          and off.halcyon.light_units_version == LU.UNITS_VERSION)
    check('the Area lamp they share is divided (3 / 200) and notes what '
          'it was left with and what it held',
          abs(float(area.halcyon.volumetric) / 0.015 - 1.0) < 1e-9
          and _noted(area) == (float(area.halcyon.volumetric), 3.0))
    check('...so its Light Shafts keep the value its slider held, in the '
          'scene with the switch off too; the Spot carries no note',
          LU.shaft_strength(area) == 3.0
          and LU.shaft_strength(spot) is None)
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

    # ---- the note
    area.halcyon.volumetric = 0.03
    check('the slider of a divided lamp moved: its shafts move in '
          'proportion (twice the dial, twice the shafts)',
          abs((LU.shaft_strength(area) or 0.0) / 6.0 - 1.0) < 1e-12)
    area.halcyon.volumetric = 0.0
    check('...and stop at zero', LU.shaft_strength(area) == 0.0)
    area.halcyon.volumetric = 0.015
    LU._divide(area)
    area.halcyon.volumetric = 0.03
    LU._divide(area)
    check('a lamp that carries the note is never divided again, where '
          'the sort left its dial or after the user moved it',
          float(area.halcyon.volumetric) == 0.03)
    rng = np.random.default_rng(254)
    miss = n = 0
    for v0, d in zip(
            np.concatenate([np.round(rng.uniform(0.001, 4.0, 600), 3),
                            rng.uniform(0.001, 4.0, 1400)]).astype(f32),
            rng.uniform(0.3, 200.0, 2000).astype(f32)):
        la = _Lamp(name='Any', type='AREA', library=None, session_uid=_uid(),
                   halcyon=_F32Group(_L_NAMES, 1.0e6, area_power='BI',
                                     decay_end=float(d),
                                     volumetric=float(v0)))
        LU._divide(la)
        n += 1
        miss += LU.shaft_strength(la) != float(v0)
    check('every dial, typed or dragged, at any Distance comes back as '
          'the float it was (the note holds it; the product of the '
          'divided dial and 2 Distance^2 misses one in eight)',
          miss == 0 and n == 2000, f'{miss} of {n}')

    # ---- a short Distance: the quotient is above the slider's 4
    ann = PR.HalcyonLightSettings.__annotations__['volumetric'].kw
    check("the lamp's Volumetric slides to 4 and stores far more (the "
          'quotient of a lamp at a short Distance must be stored whole)',
          ann.get('soft_max') == 4.0 and ann.get('max', 0.0) >= 1.0e5
          and ann.get('min') == 0.0, str({k: ann.get(k) for k in (
              'min', 'soft_max', 'max')}))
    near = _Lamp(name='Near', type='AREA', library=None, session_uid=_uid(),
                 halcyon=_F32Group(_L_NAMES, float(ann.get('max', 4.0)),
                                   decay_end=0.5, volumetric=3.0))
    sc = _scene('Small', [near], spot_cones=True, spot_cone_density=0.5)
    out = _said(lambda: LU.sort_file(_data([sc], [near])))
    check('an Area beam at Distance 0.5: Volumetric 3 / (2 x 0.25) = 6 is '
          'stored whole, its shafts keep 3, nothing is cut short',
          float(near.halcyon.volumetric) == 6.0
          and LU.shaft_strength(near) == 3.0 and 'stops at' not in out,
          f'{float(near.halcyon.volumetric):g}')
    cut = _Lamp(name='Cut', type='AREA', library=None, session_uid=_uid(),
                halcyon=_F32Group(_L_NAMES, 4.0, decay_end=0.5,
                                  volumetric=3.0))
    sc = _scene('Cut', [cut], spot_cones=True, spot_cone_density=0.5)
    out = _said(lambda: LU.sort_file(_data([sc], [cut])))
    check('where a dial does stop short of the quotient the shafts still '
          'keep what the slider held, and the console says what the beam '
          'lost, once',
          float(cut.halcyon.volumetric) == 4.0
          and LU.shaft_strength(cut) == 3.0
          and out.count('stops at 4') == 1 and 'Cut' in out
          and '0.667' in out, out.strip()[-150:])

    # ---- the export carries it
    from .test_r254_native import NATIVE, _hs, _matrix

    def exported(lamp_note, **hs):
        data = _Lamp(name='Panel', type='AREA', library=None,
                     session_uid=_uid(), halcyon=_hs(**hs), **NATIVE)
        if lamp_note is not None:
            data[LU.DIVIDED_KEY] = lamp_note
        return EX.export_light(types.SimpleNamespace(name='Panel',
                                                     data=data), _matrix())
    lt = exported((0.015, 3.0), volumetric=0.015, decay_end=10.0)
    check('export_light hands the render the strength a divided lamp\'s '
          'shafts keep, beside the Volumetric its beam reads',
          getattr(lt, 'shaft_strength', None) == 3.0
          and float(lt.volumetric) == 0.015)
    lt = exported(None, volumetric=0.5)
    check('...and nothing for a lamp without the note (a lamp added to '
          'the file since, every lamp of a new file)',
          getattr(lt, 'shaft_strength', 0.0) is None
          and float(lt.volumetric) == 0.5)
    plain = EX.export_light(types.SimpleNamespace(
        name='L', data=types.SimpleNamespace(
            type='SPOT', halcyon=_hs(volumetric=1.0), **NATIVE)), _matrix())
    check('...nor for a lamp that takes no custom property at all',
          getattr(plain, 'shaft_strength', 0.0) is None)

    # ---- the render honours it
    sc, st = _stage(_beam_lights() + [_added_area()])
    vp = R.camera_matrices(sc.camera, W, H)[2]

    def sources(cones, kept):
        st.spot_cones, st.beam_lamp_shafts = cones, kept
        got = R.shaft_sources(sc, st, vp)
        return [round(v, 9) for _xy, v in got]
    every = sources(False, False)
    check('switch off: every lamp with a Volumetric throws shafts -- the '
          'divided Area lamp at the value its slider held (3), a lamp '
          'added since at its slider\'s (0.5)',
          every == [1.0, 0.5, 3.0, 0.4, 0.5], str(every))
    check('switch on, no mark: only the Sun (one lamp, one effect)',
          sources(True, False) == [0.4], str(sources(True, False)))
    kept = sources(True, True)
    check('switch on, marked: the Spot and the Point lamp throw the '
          'shafts they threw, the divided Area lamp at 3, the Sun '
          'unchanged -- and an Area lamp added to the kept scene after '
          'its sort at its slider\'s 0.5, not at 0.5 x 2 Distance^2',
          kept == [1.0, 0.5, 3.0, 0.4, 0.5], str(kept))
    sc.lights[-1] = _added_area(0.5, math.sqrt(2.0))
    check('...in watts (the export\'s Distance) as on Blender Internal '
          'units', sources(True, True) == [1.0, 0.5, 3.0, 0.4, 0.5]
          and sources(False, True) == [1.0, 0.5, 3.0, 0.4, 0.5])
    zero = _beam_lights()
    zero[2].shaft_strength = 0.0
    sc.lights = zero
    check('a divided lamp whose shafts were dragged to nothing throws '
          'none', sources(True, True) == [1.0, 0.5, 0.4])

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
        sc, st = _stage(_beam_lights() + [_added_area()])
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
          'road (five lamps, the divided Area lamp at 3, the added one '
          'at 0.5)',
          c_src == g_src and [round(v, 9) for _xy, v in c_src]
          == [1.0, 0.5, 3.0, 0.4, 0.5], f'GPU shaded: {g_hit}')
    d = float(np.abs(c_img - g_img).max())
    check('...under the frame it draws within the deferred bar', d < 6e-3,
          f'max |CPU - GPU| {d:.2e}')


def test_c2_kept_shafts_survive_the_worker_pool():
    """The pooled road returns pixels only; the parent computes the
    shaft sources. A kept scene's must be the in-process ones."""
    from ..core import lights as LI
    from ..core import parallel as P
    st = base_settings(320, 240)
    sc = demo_scene(st)
    sc.lights = _beam_lights() + [_added_area()]
    st.spot_cones, st.beam_lamp_shafts = True, True
    LI.clear_shadow_cache()
    ref = np.asarray(R.render(sc, st))
    want = list(sc.last_shafts or ())
    sc.last_shafts = None
    try:
        img, err = P.render_parallel(sc, st, workers=2,
                                     scene_key='r254-old-files')
    finally:
        P.shutdown()
    if img is None:
        print(f'  note the worker pool is unavailable here ({err}): the '
              'pooled shaft sources were not exercised')
        return
    check('the pooled frame of a kept scene is the in-process frame '
          'before post', np.array_equal(np.asarray(img), ref))
    got = list(getattr(sc, 'last_shafts', None) or ())
    check('...and the pool hands post the kept shaft sources the '
          'in-process render computes (the divided Area lamp at 3, the '
          'added one at 0.5)',
          got == want and [round(v, 9) for _xy, v in got]
          == [1.0, 0.5, 3.0, 0.4, 0.5],
          str([round(v, 6) for _xy, v in got]))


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
                  and LU.beams_kept(got3)
                  and LU.shaft_strength(panel) == 3.0)
            # the beam lamp sits in a collection the scene only INSTANCES
            for road in ('the scene itself', "Blender's user map"):
                ikey = _lamp('IKey', 'SPOT', volumetric=0.02)
                slab = _lamp('ISlab', 'AREA', volumetric=2.5, decay_end=7.0)
                inst = _scene('Scene.004',
                              objects=[_instance('Lamps', [ikey, slab])],
                              spot_cones=True, spot_cone_density=1.0)
                bpy.data = _data([here, inst], [ikey, slab])
                if road != 'the scene itself':
                    _user_map(bpy.data)
                LU._forget()
                out = _said(lambda: fakebpy.fire(
                    'blend_import_post', types.SimpleNamespace(
                        process_stage='DONE', import_items=[
                            _item(inst, p_old, 'SCENE'),
                            _item(ikey, p_old, 'LIGHT'),
                            _item(slab, p_old, 'LIGHT')])))
                check('an appended older Scene whose beam lamps sit in a '
                      f'collection it shows through an instance ({road}): '
                      'Beam Density x 64 pi^2, the mark, the stamp',
                      abs(float(inst.halcyon.spot_cone_density) / GAIN - 1.0)
                      < 1e-9 and LU.beams_kept(inst)
                      and inst.halcyon.light_units_version
                      == LU.UNITS_VERSION,
                      f'{float(inst.halcyon.spot_cone_density):.3f}')
                check('...its Area lamp goes with it (divided, the shafts '
                      'keep 2.5) and the lamps are not announced as lone '
                      'ones',
                      abs(float(slab.halcyon.volumetric) * 98.0 / 2.5 - 1.0)
                      < 1e-9 and LU.shaft_strength(slab) == 2.5
                      and 'appended from' not in out
                      and out.count('Beam Density rescaled') == 1)
            # three scenes of one older file in ONE import
            # (bpy.data.libraries.load): each by the lamps it shows
            key3 = _lamp('Key3', 'SPOT', volumetric=0.02)
            sun3 = _lamp('Sun3', 'SUN', volumetric=0.4)
            a3 = _scene('A', [key3], spot_cones=True, spot_cone_density=1.0)
            c3 = _scene('C', [sun3, _lamp('CSpot', 'SPOT')],
                        spot_cones=True, spot_cone_density=1.0)
            bpy.data = _data([here, a3, c3], [key3, sun3])
            LU.sort_import([_item(a3, p_old, 'SCENE'),
                            _item(c3, p_old, 'SCENE'),
                            _item(key3, p_old, 'LIGHT'),
                            _item(sun3, p_old, 'LIGHT')])
            check('two older Scenes in one import: the one that drew a '
                  'beam is rescaled, the one whose only Volumetric is a '
                  "Sun's is stamped at Beam Density 1 without the mark",
                  abs(float(a3.halcyon.spot_cone_density) / GAIN - 1.0)
                  < 1e-9 and LU.beams_kept(a3)
                  and float(c3.halcyon.spot_cone_density) == 1.0
                  and not LU.beams_kept(c3)
                  and c3.halcyon.light_units_version == LU.UNITS_VERSION)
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
    are back at the given stored values, and each lamp at the custom
    properties it carried then (a third entry; none by default)."""
    object.__setattr__(scene.halcyon, '_stored', dict(stored))
    for la, vals, *props in lamps:
        object.__setattr__(la.halcyon, '_stored', dict(vals))
        la.__dict__['_props'] = dict(props[0]) if props else {}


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
                    LU.beams_kept(sc), area.halcyon.area_power,
                    LU.shaft_strength(area))
        want = state()
        check('enabled over the open older file: sorted at once',
              abs(want[0] / (8.0 * GAIN) - 1.0) < 1e-9
              and abs(want[1] / 0.015 - 1.0) < 1e-9
              and want[2:] == (LU.UNITS_VERSION, True, 'BI', 3.0),
              str(want))
        after = dict(sc.halcyon._stored)
        lamps1 = [(la, dict(la.halcyon._stored),
                   dict(la.__dict__.get('_props', {})))
                  for la in (spot, area)]
        for step in ('undo 1', 'undo 2'):
            if step == 'undo 2':
                # the add-on disabled and enabled again in between: the
                # scenes of the late sort are still remembered
                LU.unregister()
                lines.append(_said(LU.register))
            _restore(sc, lamps0, **before)
            lines.append(_said(lambda: fakebpy.fire('undo_post', None)))
            check(f'{step} restores the state from before the sort: Beam '
                  'Density, the Area dial and its note, the mark, the '
                  "stamp and the 'BI' are written again, once",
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
    sc, st = _stage(_beam_lights(kept=False))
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


# ------------------------------------- (i) the console, file after file


def test_i_the_console_is_told_about_datablocks_not_names():
    """What the console was told is remembered per datablock (its
    session_uid), so it cannot swallow the lines of another file: no
    load_post runs while the add-on is disabled, and the scenes and
    lamps of the file opened then carry the same names."""
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy

        def older():
            panel = _lamp('Panel', 'AREA', volumetric=3.0, decay_end=10.0)
            sc = _scene('Scene', [panel], spot_cones=True,
                        spot_cone_density=8.0)
            return sc, panel, _data([sc], [panel])
        s.enable()
        sc_a, _panel, bpy.data = older()
        out = _said(lambda: fakebpy.file_load('a.blend'))
        check('file A is opened: the beam line and the Area lamp line',
              out.count('Beam Density rescaled') == 1
              and out.count('keep their Blender Internal') == 1)
        out = _said(lambda: (fakebpy.fire('undo_post', None),
                             LU._report(['Panel'])))
        check('...and nothing about the same lamp a second time',
              out == '' and sc_a.halcyon.light_units_version
              == LU.UNITS_VERSION, out.strip()[:60])
        # the add-on is disabled, file B is opened (no handler runs),
        # the add-on is enabled over it
        LU.unregister()
        sc_b, panel_b, bpy.data = older()
        out = _said(LU.register)
        check('file B, opened while the add-on was disabled and sorted '
              'when it is enabled, is rescaled',
              abs(float(sc_b.halcyon.spot_cone_density) / (8.0 * GAIN) - 1.0)
              < 1e-9 and panel_b.halcyon.area_power == 'BI')
        check('...and is told so: its scene and its lamp have the names '
              'file A\'s had, and are other datablocks',
              out.count('Beam Density rescaled') == 1
              and out.count('keep their Blender Internal') == 1,
              f"{out.count('[Halcyon]')} line(s)")
        # a lone appended lamp, by datablock too
        p_old = _blend([LU.ENGINE.encode()])
        try:
            here = _scene('New', spot_cones=True, spot_cone_density=1.0,
                          light_units_version=LU.UNITS_VERSION)
            first = _lamp('Key', 'SPOT', volumetric=0.02)
            bpy.data = _data([here], [first])
            one = _said(lambda: LU.sort_import([_item(first, p_old, 'LIGHT')]))
            again = _said(lambda: LU.sort_import(
                [_item(first, p_old, 'LIGHT')]))
            second = _lamp('Key', 'SPOT', volumetric=0.02)
            two = _said(lambda: LU.sort_import(
                [_item(second, p_old, 'LIGHT')]))
            check('a lone appended beam lamp is named once; another lamp '
                  'of the same name is named too',
                  one.count('[Halcyon]') == 1 and again == ''
                  and two.count('[Halcyon]') == 1)
        finally:
            os.remove(p_old)


def test_j_a_beam_density_past_the_range_is_said():
    """Beam Density went to a million before the round and stops at
    100000 now: an older value above 158.3 cannot take the whole 631.65.
    The scene is rescaled as far as the dial goes and the console names
    it and the factor its beams lost, instead of saying they were kept
    and drawing them dimmer."""
    _bpy()
    from .. import light_units as LU
    LU._forget()
    key = _lamp('Key', 'SPOT', volumetric=0.5)
    far = _scene('Far', [key], spot_cones=True, spot_cone_density=200.0)
    near = _scene('Near', [key], spot_cones=True, spot_cone_density=150.0)
    out = _said(lambda: LU.sort_file(_data([far, near], [key])))
    check('an older Beam Density of 200 is rescaled as far as the dial '
          'goes, 150 whole',
          float(far.halcyon.spot_cone_density) == LU.BEAM_DENSITY_MAX
          and abs(float(near.halcyon.spot_cone_density) / (150.0 * GAIN)
                  - 1.0) < 1e-9 and LU.beams_kept(far),
          f'{float(far.halcyon.spot_cone_density):.6g}')
    line = [ln for ln in out.splitlines() if 'stops at' in ln]
    lost = LU.BEAM_DENSITY_MAX / (200.0 * GAIN)
    check('...and the console names the scene that was cut, what its '
          'Beam Density should read and the factor its beams lost; the '
          'scene that fits is not named',
          len(line) == 1 and line[0].startswith('[Halcyon] Far:')
          and f'{200.0 * GAIN:.6g}' in line[0] and f'{lost:.3g}' in line[0]
          and 'Near' not in line[0],
          (line[0][:70] if line else 'no line'))
    LU._forget()

    # ---- keys go on writing the old unit: the sort says so
    def curve(path):
        return types.SimpleNamespace(data_path=path)

    def layered(path):
        bag = types.SimpleNamespace(fcurves=[curve(path)])
        strip = types.SimpleNamespace(channelbags=[bag])
        return types.SimpleNamespace(action=types.SimpleNamespace(
            layers=[types.SimpleNamespace(strips=[strip])]), drivers=[])
    slab = _lamp('Slab', 'AREA', volumetric=3.0, decay_end=10.0)
    slab.animation_data = layered('halcyon.volumetric')
    still = _lamp('Still', 'AREA', volumetric=3.0, decay_end=10.0)
    still.animation_data = layered('energy')
    keyed = _scene('Keyed', [slab, still], spot_cones=True,
                   spot_cone_density=8.0)
    keyed.animation_data = types.SimpleNamespace(
        action=None, drivers=[curve('halcyon.spot_cone_density')])
    out = _said(lambda: LU.sort_file(_data([keyed], [slab, still])))
    lines = [ln for ln in out.splitlines() if 'is animated' in ln]
    check('an Area lamp whose Volumetric is keyed is divided and named: '
          'its keys still hold the old unit, with the divisor (2 x 10^2); '
          'a lamp animated on another dial is not named',
          abs(float(slab.halcyon.volumetric) * 200.0 / 3.0 - 1.0) < 1e-9
          and sum(ln.startswith('[Halcyon] Slab:') and ' 200 ' in ln
                  for ln in lines) == 1
          and not any('Still' in ln for ln in lines),
          f'{len(lines)} line(s)')
    check('...and a scene whose Beam Density is driven is named with '
          'the factor its keys need',
          sum(ln.startswith('[Halcyon] Keyed:') and '631.65' in ln
              for ln in lines) == 1 and len(lines) == 2)
    LU._forget()


# ------------------------------- (k) Generated Space of an older scene

#: R255 (field): the scene settings the Generated Space rows need: the
#: group of the other rows and the setting itself, at its RNA default
_G_NAMES = _S_NAMES + ('generated_space',)
WORLD_LINE = ('was saved before 1.92: Generated Space is set to World '
              'box, the rule its procedural textures were placed under '
              '(Render > Textures > Generated Space)')


def _gscene(name, lamps=(), engine='HALCYON_RENDER', library=None,
            objects=(), **stored):
    """_scene with a Generated Space (OBJECT, the default, unless
    stored)."""
    sc = _scene(name, lamps, engine=engine, library=library,
                objects=objects)
    sc.halcyon = _Group(_G_NAMES, **stored)
    object.__getattribute__(sc.halcyon, '_defaults')['generated_space'] = \
        'OBJECT'
    return sc


def _world(sc):
    """True when the scene stores Generated Space = WORLD."""
    return _stored(sc.halcyon, 'generated_space') \
        and sc.halcyon.generated_space == 'WORLD'


def _object(sc):
    """True when nothing was stored: the scene reads OBJECT."""
    return not _stored(sc.halcyon, 'generated_space') \
        and sc.halcyon.generated_space == 'OBJECT'


def _lines(out, name):
    return sum(ln == f"[Halcyon] '{name}' " + WORLD_LINE
               for ln in out.splitlines())


def test_k_an_older_scene_keeps_the_world_box():
    """R255 (field): 1.92.0 moved Generated onto the mesh's own box and
    a file saved before it reads that default: the castle's bricks came
    out as streaks. Every door that sorts an older scene gives one that
    shows Halcyon Generated Space = WORLD, once, before the stamp."""
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy
        s.enable()

        # ---- File > Open, Revert, Recover, the startup file: load_post
        for door, path in (('File > Open', 'castle.blend'),
                           ('File > Revert', 'castle.blend'),
                           ('File > Recover', 'castle.blend@'),
                           ('the startup file', '')):
            castle = _gscene('Castle')
            lit = _lamp('Torch', 'POINT', shadow='RAYTRACE')
            cyc = _gscene('Cycles', [lit], engine='CYCLES')
            plain = _gscene('Eevee', engine='BLENDER_EEVEE')
            done = _gscene('Saved', light_units_version=LU.UNITS_VERSION)
            bpy.data = _data([castle, cyc, plain], [lit])
            out = _said(lambda: fakebpy.file_load(path))
            check(f'{door}: an unstamped Halcyon scene takes Generated '
                  'Space = WORLD before its stamp, and the console says '
                  'so in one line',
                  _world(castle) and _lines(out, 'Castle') == 1
                  and castle.halcyon.light_units_version
                  == LU.UNITS_VERSION, out.strip()[:120])
            check(f'{door}: a Cycles scene that shows a lamp whose '
                  'Halcyon dials moved takes it too; an EEVEE scene with '
                  'no sign of Halcyon keeps OBJECT and is not named',
                  _world(cyc) and _lines(out, 'Cycles') == 1
                  and _object(plain) and "'Eevee'" not in out)
            # a stamped file is never touched
            bpy.data = _data([done], [])
            out = _said(lambda: fakebpy.file_load(path))
            check(f'{door}: the same scene stamped keeps OBJECT and '
                  'nothing is said, where the unstamped one took WORLD',
                  _object(done) and out == '' and _world(castle))
            # R255 (field): a file with one stamped scene was saved by a
            # version that stamps; the rule is skipped for the whole
            # file, as the beam sort is (sort_file's own_sorted gate)
            done = _gscene('Saved', light_units_version=LU.UNITS_VERSION)
            later = _gscene('Later')
            bpy.data = _data([done, later], [])
            out = _said(lambda: fakebpy.file_load(path))
            check(f'{door}: a mixed file (one stamped scene, one '
                  'unstamped Halcyon scene) is a sorted file: both keep '
                  'OBJECT and nothing is said',
                  _object(done) and _object(later) and out == ''
                  and later.halcyon.light_units_version
                  == LU.UNITS_VERSION, repr(out[:120]))

        # ---- somebody set it
        mine = _gscene('Mine', generated_space='OBJECT')
        theirs = _gscene('Theirs', generated_space='WORLD')
        unset = _gscene('Unset')
        bpy.data = _data([mine, theirs, unset], [])
        out = _said(lambda: fakebpy.file_load('set.blend'))
        check('a scene whose Generated Space somebody stored keeps it '
              '(OBJECT stays OBJECT) and is not named; the one beside it '
              'that stores none takes WORLD',
              mine.halcyon.generated_space == 'OBJECT'
              and theirs.halcyon.generated_space == 'WORLD'
              and _world(unset) and _lines(out, 'Unset') == 1
              and _lines(out, 'Mine') == 0 and _lines(out, 'Theirs') == 0)

        # ---- R255 (field): a linked lamp's dials were moved in its own
        # file; a Cycles scene that shows only such a lamp placed its
        # textures under Blender's rule
        la = _lamp('LibTorch', 'POINT', library=_lib('/nowhere/lib.blend'),
                   shadow='RAYTRACE')
        cyc = _gscene('CyclesLinkedLamp', [la], engine='CYCLES')
        bpy.data = _data([cyc], [la])
        out = _said(lambda: fakebpy.file_load('linkedlamp.blend'))
        check('an unstamped Cycles scene that shows only a LINKED lamp '
              'whose Halcyon dials moved keeps OBJECT and is not named',
              _object(cyc) and _lines(out, 'CyclesLinkedLamp') == 0,
              repr(out[:120]))

        # ---- the lamps' switch is the lamps' alone
        for only in (False, True):
            had = LU.HALCYON_FILES_ONLY
            LU.HALCYON_FILES_ONLY = only
            try:
                plain = _gscene('Eevee', engine='BLENDER_EEVEE')
                hal = _gscene('Hal')
                bpy.data = _data([plain, hal], [])
                fakebpy.file_load('switch.blend')
            finally:
                LU.HALCYON_FILES_ONLY = had
            check(f'HALCYON_FILES_ONLY = {only}: an EEVEE scene keeps '
                  'OBJECT and a Halcyon scene takes WORLD either way',
                  _object(plain) and _world(hal))

        # ---- a scene made in the session after the load, undo, save
        castle = _gscene('Castle')
        bpy.data = _data([castle], [])
        out = _said(lambda: fakebpy.file_load('castle.blend'))
        made = _gscene('Made')
        bpy.data.scenes.append(made)
        out += _said(lambda: (fakebpy.fire('undo_post', None),
                              fakebpy.fire('redo_post', None),
                              fakebpy.fire('save_pre', None)))
        check('a scene made in the session keeps OBJECT through undo, redo '
              'and the save that stamps it; the old scene was named once',
              _object(made) and made.halcyon.light_units_version
              == LU.UNITS_VERSION and _world(castle)
              and _lines(out, 'Castle') == 1 and "'Made'" not in out)

        # ---- the add-on enabled over the open file, then undo
        LU.unregister()
        castle = _gscene('Castle')
        bpy.data = _data([castle], [])
        out = _said(LU.register)
        check('enabled over an open older file: WORLD at once',
              _world(castle) and _lines(out, 'Castle') == 1)
        _restore(castle, [])
        out = _said(lambda: fakebpy.fire('undo_post', None))
        check('...an undo that hands the scene back unsorted gives it WORLD '
              'again, and says nothing a second time',
              _world(castle) and out == '')

        # ---- the pending form: the file on disk decides
        LU.unregister()
        LU._forget()
        on_disk = _blend([LU.ENGINE.encode(), b'SCCastle\x00'])
        try:
            castle = _gscene('Castle')
            meanwhile = _gscene('Meanwhile')
            bpy.data = types.SimpleNamespace()
            ctx = bpy.context
            bpy.context = types.SimpleNamespace()
            try:
                LU.register()
                bpy.data = _data([castle, meanwhile], [], filepath=on_disk)
                fakebpy.fire('save_pre', None)
            finally:
                bpy.context = ctx
            check('a pending sort (run by the save): the scene the file on '
                  'disk holds takes WORLD, a scene made meanwhile keeps '
                  'OBJECT',
                  _world(castle) and _object(meanwhile)
                  and meanwhile.halcyon.light_units_version
                  == LU.UNITS_VERSION)
        finally:
            os.remove(on_disk)
        bpy.app.timers.pump()
        # R255 (field): the pending form judges a scene by the lamps the
        # file on disk holds; a lamp made meanwhile, dials moved or not,
        # is new and says nothing of how the scene's textures were placed
        LU.unregister()
        LU._forget()
        on_disk = _blend([b'CYCLES', b'SCCyc\x00'])
        try:
            cyc = _gscene('Cyc', engine='CYCLES')
            bpy.data = types.SimpleNamespace()
            ctx = bpy.context
            bpy.context = types.SimpleNamespace()
            try:
                LU.register()
                new = _lamp('NewTorch', 'POINT', shadow='RAYTRACE')
                cyc.objects.append(types.SimpleNamespace(
                    name='NewTorch', type='LIGHT', data=new, library=None))
                bpy.data = _data([cyc], [new], filepath=on_disk)
                out = _said(lambda: fakebpy.fire('save_pre', None))
            finally:
                bpy.context = ctx
            check('a pending sort: a Cycles scene on disk that shows a lamp '
                  'made meanwhile with a moved Halcyon dial keeps OBJECT '
                  'and is not named (the lamp is not in the file on disk)',
                  _object(cyc) and _lines(out, 'Cyc') == 0
                  and cyc.halcyon.light_units_version == LU.UNITS_VERSION,
                  repr(out[:120]))
        finally:
            os.remove(on_disk)
        bpy.app.timers.pump()

        # ---- Append, Link, paste: blend_import_post
        LU.unregister()
        s.enable()
        p_old, p_kept, p_sorted, p_eev = _marks()
        clip = _blend([])
        try:
            here = _gscene('Here', light_units_version=LU.UNITS_VERSION)
            got = _gscene('Castle.001')
            eev = _gscene('Eevee.001', engine='BLENDER_EEVEE')
            new = _gscene('Newer.001')
            bpy.data = _data([here, got, eev, new], [])
            out = _said(lambda: fakebpy.fire(
                'blend_import_post', types.SimpleNamespace(
                    process_stage='DONE', import_items=[
                        _item(got, p_old, 'SCENE'),
                        _item(eev, p_eev, 'SCENE'),
                        _item(new, p_sorted, 'SCENE')])))
            check('Append of an older Halcyon Scene: WORLD, the stamp, one '
                  'line; the scene that was there is left',
                  _world(got) and _lines(out, 'Castle.001') == 1
                  and got.halcyon.light_units_version == LU.UNITS_VERSION
                  and _object(here))
            check('...in the same import, an EEVEE scene from a file with '
                  'no sign of Halcyon and a scene from a sorted file keep '
                  'OBJECT',
                  _object(eev) and _object(new) and _world(got)
                  and _lines(out, 'Eevee.001') == 0)
            linked = _gscene('Linked', library=_lib(p_old))
            got2 = _gscene('Castle.002')
            bpy.data = _data([here, linked, got2], [])
            fakebpy.fire('blend_import_post', types.SimpleNamespace(
                process_stage='DONE',
                import_items=[_item(linked, p_old, 'SCENE'),
                              _item(got2, p_old, 'SCENE')]))
            check('Link of an older Scene: nothing is written onto it '
                  '(nothing on it can be saved from here), where the one '
                  'appended beside it took WORLD',
                  _object(linked) and _world(got2))
            dialled = _lamp('Torch.001', 'POINT', shadow='RAYTRACE')
            bpy.data = _data([here], [dialled])
            out = _said(lambda: fakebpy.fire(
                'blend_import_post', types.SimpleNamespace(
                    process_stage='DONE', import_items=[
                        _item(_ob(dialled), clip, 'OBJECT'),
                        _item(dialled, clip, 'LIGHT')])))
            pasted = _object(here) and WORLD_LINE not in out
            # the same lamp in an older Cycles scene that is appended
            cyc = _gscene('Cycles.001', [dialled], engine='CYCLES')
            bpy.data = _data([here, cyc], [dialled])
            LU.sort_import([_item(cyc, p_old, 'SCENE')])
            check('paste (a partial .blend with no scene) of a lamp whose '
                  'Halcyon dials moved: the scenes of the file keep '
                  'theirs; an older Cycles scene appended with that lamp '
                  'in it takes WORLD', pasted and _world(cyc))
            # R255 (field): an Area lamp appended from an older Halcyon
            # file is given 'BI' before the scene is judged; that stored
            # unit is the sort's own writing, not a dial somebody moved
            area = _lamp('Panel', 'AREA')
            eev = _gscene('EeveeFromHal', [area], engine='BLENDER_EEVEE')
            bpy.data = _data([here, eev], [area])
            out = _said(lambda: fakebpy.fire(
                'blend_import_post', types.SimpleNamespace(
                    process_stage='DONE', import_items=[
                        _item(eev, p_old, 'SCENE'),
                        _item(area, p_old, 'LIGHT')])))
            check('Append of an older EEVEE scene with its Area lamp from a '
                  'Halcyon file: the lamp keeps BI and the scene keeps '
                  'OBJECT, not named (the unit the sort just stored is no '
                  'sign of Halcyon)',
                  area.halcyon.area_power == 'BI' and _object(eev)
                  and _lines(out, 'EeveeFromHal') == 0, repr(out[:160]))
        finally:
            for p in (p_old, p_kept, p_sorted, p_eev, clip):
                os.remove(p)

        # ---- R255 (field): a render preset leaves it alone
        from .. import ui
        from ..presets.library import (PRESERVED, PRESETS, apply_preset,
                                       reset_settings)
        castle = _gscene('Castle')
        bpy.data = _data([castle], [])
        _said(lambda: fakebpy.file_load('castle.blend'))
        moved = []
        for key in ('DEFAULT', 'PSX'):
            op = types.SimpleNamespace(preset=key, reset=True,
                                       report=lambda *a: None)
            render = types.SimpleNamespace(
                pixel_aspect_x=1.0, pixel_aspect_y=1.0, resolution_x=320,
                resolution_y=240, resolution_percentage=100,
                film_transparent=False)
            ctx = types.SimpleNamespace(scene=types.SimpleNamespace(
                halcyon=castle.halcyon, render=render), screen=None)
            r = ui.HALCYON_OT_apply_preset.execute(op, ctx)
            if r != {'FINISHED'} or not _world(castle):
                moved.append(f'{key}: {r} {castle.halcyon.generated_space}')
        out = _said(lambda: fakebpy.fire('save_pre', None))
        again = _gscene('Castle')
        object.__setattr__(again.halcyon, '_stored', dict(
            object.__getattribute__(castle.halcyon, '_stored')))
        bpy.data = _data([again], [])
        out += _said(lambda: fakebpy.file_load('castle.blend'))
        check('a migrated scene keeps WORLD through Apply Preset with Reset '
              'First (Default, PSX), the save and the next load, and '
              'nothing more is said',
              not moved and _world(castle) and _world(again) and out == '',
              '; '.join(moved) or repr(out[:120]))
        st = RenderSettings()
        st.generated_space = 'WORLD'
        reset_settings(st)
        left = [k for k in sorted(PRESETS)
                if apply_preset(_ws(), k).generated_space != 'WORLD']
        check('...and through the bpy-free reset_settings() and every '
              'preset applied with its reset; no preset sets it',
              st.generated_space == 'WORLD' and not left
              and 'generated_space' in PRESERVED
              and not [k for k, p in PRESETS.items()
                       if 'generated_space' in p['settings']],
              f'{st.generated_space} {left[:4]}')


def _ws():
    st = RenderSettings()
    st.generated_space = 'WORLD'
    return st


# ------------------------------------------- (l) the castle's bricks


def _brick_box(st):
    """The demo card with its Box stretched long and turned (2.6 x 0.5
    x 1, 0.6 rad about Z, about its centre) under a Brick on Texture
    Coordinate > Generated: the castle wall of the field report."""
    from .test_render import _sk, _wnode
    from ..core.scene import Material
    sc = demo_scene(st, with_texture=False)
    c = np.array([1.4, -0.4, 0.9], f32)
    a = 0.6
    rot = np.array([[math.cos(a), -math.sin(a), 0.0],
                    [math.sin(a), math.cos(a), 0.0],
                    [0.0, 0.0, 1.0]], np.float64)
    lin = rot @ np.diag([1.3, 0.25, 0.5])
    mw = np.eye(4, dtype=np.float64)
    mw[:3, :3] = lin
    mw[:3, 3] = c - lin @ c
    mw = mw.astype(f32)
    mesh = sc.mesh
    vert_obj = np.zeros(mesh.verts.shape[0], np.int32)
    vert_obj[mesh.tris.reshape(-1)] = np.repeat(mesh.obj_index, 3)
    sel = vert_obj == 2
    V = mesh.verts.copy()
    V[sel] = (V[sel] @ mw[:3, :3].T + mw[:3, 3]).astype(f32)
    mesh.verts = V
    nm = np.linalg.inv(mw[:3, :3]).T

    def unit(v):
        ln = np.linalg.norm(v, axis=1, keepdims=True)
        return (v / np.where(ln < 1e-12, 1.0, ln)).astype(f32)
    N = mesh.normals.copy()
    N[sel] = unit(N[sel] @ nm.T)
    mesh.normals = N
    tsel = mesh.obj_index == 2
    T = mesh.tris[tsel]
    fn = mesh.face_normals.copy()
    fn[tsel] = unit(np.cross(V[T[:, 1]] - V[T[:, 0]],
                             V[T[:, 2]] - V[T[:, 0]]))
    mesh.face_normals = fn
    sc.objects[2].matrix_world = mw
    sc.materials[2] = Material(name='Bricks', index=2, graph={
        'output': 'out', 'nodes': {
            'tc': _wnode('tc', 'ShaderNodeTexCoord', {}, [],
                         [{'name': n, 'type': 'VECTOR'} for n in
                          ('Generated', 'Normal', 'UV', 'Object', 'Camera',
                           'Window', 'Reflection')]),
            'brick': _wnode('brick', 'HALCYON_BrickNode', {},
                            [_sk('Vector', 'VECTOR', [0, 0, 0], ['tc', 0]),
                             _sk('Scale', 'VALUE', 3.0),
                             _sk('Width', 'VALUE', 0.25),
                             _sk('Height', 'VALUE', 0.125),
                             _sk('Mortar', 'VALUE', 0.05),
                             _sk('Offset', 'VALUE', 0.5),
                             _sk('Bevel', 'VALUE', 0.08),
                             _sk('Variation', 'VALUE', 0.25),
                             _sk('Brick Color', 'RGBA',
                                 [0.55, 0.24, 0.17, 1.0]),
                             _sk('Mortar Color', 'RGBA',
                                 [0.78, 0.76, 0.72, 1.0])],
                            [{'name': 'Color', 'type': 'RGBA'},
                             {'name': 'Fac', 'type': 'VALUE'},
                             {'name': 'Brick ID', 'type': 'VALUE'}]),
            'b': _wnode('b', 'ShaderNodeBsdfDiffuse', {},
                        [_sk('Color', 'RGBA', [.8, .8, .8, 1],
                             ['brick', 0]),
                         _sk('Roughness', 'VALUE', 0.0),
                         _sk('Normal', 'VECTOR', [0, 0, 0])],
                        [{'name': 'BSDF', 'type': 'SHADER'}]),
            'out': _wnode('out', 'ShaderNodeOutputMaterial', {},
                          [_sk('Surface', 'SHADER', None, ['b', 0]),
                           _sk('Displacement', 'VECTOR', [0, 0, 0])],
                          [])}})
    return sc


def test_l_the_castle_bricks_render_as_they_did():
    """R255 (field): the end of the road. The Generated Space the sort
    leaves on the scene is the one the frame is drawn with."""
    def frame(space):
        st = base_settings(W, H)
        st.shadows = False
        st.generated_space = space
        return np.asarray(R.render(_brick_box(st), st), np.float32)
    old, new = frame('WORLD'), frame('OBJECT')
    box = np.abs(old - new).max(axis=-1) > 1e-3
    check('the rig: the long turned box draws other bricks under the '
          'pre-1.92 rule than under 1.92\'s (else the rows below prove '
          'nothing)', int(box.sum()) > 200, f'{int(box.sum())} px differ')
    with _Session() as s:
        LU, bpy = s.LU, s.bpy
        from . import fakebpy
        from .. import properties as PR
        s.enable()
        got, same, far = [], [], []
        for stored, pic in (({}, old), ({'light_units_version': 1}, new)):
            sc = _gscene('Castle', **stored)
            bpy.data = _data([sc], [])
            _said(lambda: fakebpy.file_load('castle.blend'))
            # the road the render takes: the scene's settings group
            # copied into the renderer's settings
            space = PR.HalcyonSettings.to_settings(sc.halcyon) \
                .generated_space
            img = frame(space)
            got.append(space)
            same.append(np.array_equal(img, pic))
            far.append(float(np.abs(img - pic).max()))
        check('loaded unstamped, a Halcyon scene draws the castle with '
              'Generated Space WORLD, bitwise the pre-1.92 picture; '
              'loaded stamped, with OBJECT, bitwise the 1.92 picture',
              got == ['WORLD', 'OBJECT'] and all(same),
              f'{got}, max |d| = {far}')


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
