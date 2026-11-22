"""R254 panels: no row of the two lamp panels is drawn live while it is
dead, and every note and tooltip says what the code does.

The second review of the light round (lens "panels") and a census of the
real UI found rows of Light and Halcyon Light that were drawn active in
states where no render reads them, with no word in the panel:

    (a) the size dial and Softness under ONE Sample -- mapped as well as
        traced (the note was a traced lamp's alone), with the two
        shipped presets that land there in one click
    (b) Samples on a traced lamp of size 0; Bias under a Midpoint map
    (c) the Area lamp's "Gives N W in Blender's watts" under object scale
    (d) a hemi's Angle and Cast Shadow; a Screen Spotlight's falloff,
        cone, shadow, projection and caustics rows (and its one live
        distance, which had no row); an Only Shadow lamp's flare, beam
        and highlight rows; everything an Ambient Only lamp does not read
    (e) the Shadows menu and Cast Shadow under a veto that makes them moot
    (f) a lamp the Light Limit left unlit in the last render
    (g) the tooltips: the wrong panel's name, 'soft, fast' shadow maps,
        the dials that need Samples above 1
    (h) the greying is TRUE: for each rule a pair of frames through the
        exporter and the CPU road (and the GLSL twin for the mapped
        ones) that does not move, beside a control pair that does
    (i) neutrality: at the factory state the two panels draw the rows
        they drew, and no property but its tooltip text changed

Panels and tooltips only: no file under core/ or gpu/ and no exporter
line is touched, so no picture changes.

    python -m halcyon.tests.test_r254_panels
"""
import hashlib
import sys
import traceback
import types

import numpy as np

from . import utf8_console
from .test_r254_native import (NATIVE, _cpu, _export, _gpu, _hs, _matrix,
                               _scene, _settings)
from ..core import lights as LI
from ..core import render as R

FAILS = []
NAT, HAL = 'HALCYON_PT_light_native', 'HALCYON_PT_light'
#: a control pair "moves" above this (a greyed pair must be the same
#: array: the two bars are far apart on purpose)
LIVE = 5e-4


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ------------------------------------------------------------------ helpers


def _ui():
    """(ui, properties) under the bpy stub the panel tests draw with."""
    from . import fakebpy
    stub = fakebpy.install()
    stub.types.UIList = type('UIList', (stub.types.Panel,), {})
    stub.types.AddonPreferences = type('AddonPreferences',
                                       (stub.types.Panel,), {})
    from .. import properties as PR
    from .. import ui as UI
    return UI, PR


class _Lay:
    """A recording layout that knows how a row is DRAWN: `active` is the
    row's own flag and every layout's above it (how Blender greys a
    button), `alert` any layout's above it."""

    def __init__(self, rec, parent=None):
        self.rec, self.parent = rec, parent
        self.active = True
        self.enabled = True
        self.alert = False
        self.use_property_split = False
        self.scale_y = 1.0

    def _live(self):
        n, ok = self, True
        while n is not None:
            ok = ok and bool(n.active) and bool(n.enabled)
            n = n.parent
        return ok

    def _red(self):
        n = self
        while n is not None:
            if n.alert:
                return True
            n = n.parent
        return False

    def prop(self, data, name, **kw):
        self.rec.append(('prop', name, kw.get('text'), self._live(),
                         self._red()))

    def column(self, **kw):
        return _Lay(self.rec, self)
    row = column
    box = column

    def separator(self, **kw):
        pass

    def label(self, **kw):
        self.rec.append(('label', '', str(kw.get('text', '')), self._live(),
                         self._red()))

    def template_ID(self, data, name, **kw):
        self.rec.append(('prop', name, None, self._live(), self._red()))

    def operator(self, idn, **kw):
        self.rec.append(('op', idn, kw.get('text'), self._live(),
                         self._red()))
        return types.SimpleNamespace(scope=None)


class _Rec(list):
    """What one draw recorded, with the questions the checks ask."""

    def act(self, name):
        """How the row of property `name` is drawn: True active, False
        greyed, None not drawn."""
        hit = [r[3] for r in self if r[0] == 'prop' and r[1] == name]
        return hit[0] if hit else None

    def labels(self):
        return [r[2] for r in self if r[0] == 'label']

    def says(self, *parts):
        return any(all(p in t for p in parts) for t in self.labels())

    def red(self, *parts):
        return any(r[0] == 'label' and r[4] and all(p in r[2] for p in parts)
                   for r in self)

    def ops(self):
        return [r[1] for r in self if r[0] == 'op']


def _defaults(cls):
    ns = types.SimpleNamespace()
    for k, a in cls.__annotations__.items():
        kw = getattr(a, 'kw', None) or getattr(a, 'keywords', None) or {}
        d = kw.get('default')
        setattr(ns, k, tuple(d) if isinstance(d, (tuple, list)) else d)
    return ns


def _lamp(kind='POINT', hs=None, **native):
    """A fake Blender lamp carrying every native default, sized."""
    props = dict(NATIVE, shadow_soft_size=0.25, angle=0.05, size=0.5,
                 size_y=0.5)
    props.update(native)
    return types.SimpleNamespace(type=kind, halcyon=hs or _lhs(), **props)


def _lhs(**kw):
    """The lamp's Halcyon settings at the panel's defaults."""
    kw.setdefault('area_power', 'WATTS')
    return _hs(**kw)


def _render_hs(**kw):
    _UI, PR = _ui()
    shs = _defaults(PR.HalcyonSettings)
    for k, v in kw.items():
        setattr(shs, k, v)
    return shs


def _draw(panel, light, shs='factory', ob=None, scene_kw=None):
    """One panel drawn for `light` under the render settings `shs` (the
    factory ones by default, None = no scene in reach)."""
    UI, _PR = _ui()
    if shs == 'factory':
        shs = _render_hs()
    scene = None if shs is None else types.SimpleNamespace(
        halcyon=shs, camera=None, **(scene_kw or {}))
    rec = _Rec()
    ctx = types.SimpleNamespace(scene=scene, light=light, object=ob,
                                engine='HALCYON_RENDER')
    getattr(UI, panel).draw(types.SimpleNamespace(layout=_Lay(rec)), ctx)
    return rec


def _both(light, shs='factory', ob=None):
    return _draw(NAT, light, shs, ob), _draw(HAL, light, shs, ob)


# ------------------------------------- (a) one Sample: size and Softness


def test_a_one_sample_says_so_under_shadow_maps_too():
    """panels-1. Under Shadow Maps one Sample is the hard single-tap
    lookup for every lamp (core/softmap.lookup_shape), as one traced ray
    is: the size dial and the Softness move no pixel. The note existed
    for a traced lamp only, and a test pinned its absence on a mapped
    one."""
    UI, _PR = _ui()
    for label, shs, lhs in (
            ("the render's Samples 1", _render_hs(shadow_samples=1), _lhs()),
            ("the lamp's own Samples 1", _render_hs(), _lhs(
                shadow_samples=1))):
        nat, hal = _both(_lamp('POINT', lhs), shs)
        check(f'Shadow Maps, {label}: Halcyon Light says mapped shadows '
              'are hard and what does not soften them',
              hal.says('Samples is 1', 'mapped shadows are hard')
              and hal.says('Softness', 'size'), str(hal.labels()))
        check(f'...Softness is greyed there (one tap has nothing to blur) '
              'and Samples, the way out, stays live',
              hal.act('shadow_softness') is False
              and hal.act('shadow_samples') is True)
        check(f'...and the Light panel greys Radius with the reason under '
              'it (it drew live and moved no pixel)',
              nat.act('shadow_soft_size') is False
              and nat.says('Samples is 1', 'Radius is not read'),
              str(nat.labels()))
    nat, hal = _both(_lamp('POINT'), _render_hs())
    check('at Samples 4 nothing is greyed and nothing is said',
          nat.act('shadow_soft_size') is True
          and hal.act('shadow_softness') is True
          and not hal.says('Samples is 1') and not nat.says('not read'),
          str(nat.labels() + hal.labels()))
    nat, hal = _both(_lamp('SUN'), _render_hs(shadow_samples=1))
    check("a Sun's row names its own dial: Angle",
          nat.act('angle') is False and nat.says('Angle is not read'))
    # the traced note stays what it was for a Point, Spot or Sun
    nat, hal = _both(_lamp('SPOT'), _render_hs(shadow_default='RAY',
                                              shadow_samples=1))
    check('Ray Traced, Samples 1: the traced note is the one it was, and '
          'the Light panel greys Radius now',
          hal.says('Samples is 1: traced shadows are hard, size is ignored')
          and nat.act('shadow_soft_size') is False
          and hal.act('shadow_softness') is False)
    # an Area lamp's Size shapes the lit field at any Samples: "size is
    # ignored" was false there
    for method in ('RAY', 'MAP'):
        nat, hal = _both(_lamp('AREA'), _render_hs(shadow_default=method,
                                                  shadow_samples=1))
        check(f'an Area lamp at Samples 1 ({method}): the note no longer '
              'says its size is ignored, and Size stays live in the Light '
              'panel (it shapes the lit field)',
              hal.says('Samples is 1') and not hal.says('size is ignored')
              and hal.says('soften') and nat.act('size') is True
              and not nat.says('not read'), str(hal.labels()))
    # a projected image and Normalize off read the size at any Samples
    img = types.SimpleNamespace(name='slide')
    nat, _h = _both(_lamp('POINT', _lhs(cookie=img)),
                    _render_hs(shadow_samples=1))
    check('with a projected image the size softens the projection: Radius '
          'is live at Samples 1', nat.act('shadow_soft_size') is True
          and not nat.says('not read'))
    nat, _h = _both(_lamp('SUN', normalize=False),
                    _render_hs(shadow_samples=1))
    check('with Normalize off the Power grows with the size: Angle is live '
          'at Samples 1', nat.act('angle') is True)
    # one click: the two shipped presets on Shadow Maps + Samples 1
    from ..presets.library import PRESETS, apply_preset
    hard = sorted(k for k, v in PRESETS.items()
                  if v['settings'].get('shadow_default') == 'MAP'
                  and v['settings'].get('shadow_samples') == 1)
    check('two presets set Shadow Maps with one Sample',
          hard == ['TRUESPACE_2', 'WAVEFRONT'], str(hard))
    for key in hard:
        shs = _render_hs()
        apply_preset(shs, key, reset=False)
        nat, hal = _both(_lamp('POINT'), shs)
        check(f'after the preset {PRESETS[key]["label"]!r} a sized lamp '
              'says why its Radius does nothing',
              hal.says('Samples is 1', 'mapped') and nat.says('Samples is 1')
              and nat.act('shadow_soft_size') is False)
    check('light_samples is the renderer\'s rule (own when set, else the '
          'render\'s)',
          UI.light_samples(_lhs(shadow_samples=0), _render_hs(
              shadow_samples=7)) == 7
          and UI.light_samples(_lhs(shadow_samples=3), _render_hs(
              shadow_samples=7)) == 3
          and LI.shadow_sample_count(
              types.SimpleNamespace(shadow_samples=3),
              types.SimpleNamespace(shadow_samples=7)) == 3)


# ----------------------------- (b) Samples at size 0, Bias under Midpoint


def test_b_samples_at_size_zero_and_bias_under_midpoint():
    """Two rows the census found live and dead with no note: a traced
    lamp of size 0 sends one ray whatever Samples says (what Add > Light
    makes in this Blender: Radius 0), and a Midpoint map runs with a
    Bias of zero."""
    for kind, size0, dial in (('POINT', dict(shadow_soft_size=0.0), 'Radius'),
                              ('SUN', dict(angle=0.0), 'Angle'),
                              ('AREA', dict(size=0.0), 'Size')):
        _n, hal = _both(_lamp(kind, **size0), _render_hs(
            shadow_default='RAY'))
        check(f'a traced {kind} of size 0: Samples is greyed and a note '
              f'names the dial ({dial} is 0)',
              hal.act('shadow_samples') is False
              and hal.says(dial + ' is 0', 'traced shadows are hard')
              and hal.says('Samples is not read'), str(hal.labels()))
        _n, hal = _both(_lamp(kind), _render_hs(shadow_default='RAY'))
        check(f'...sized, it is live and nothing is said',
              hal.act('shadow_samples') is True
              and not hal.says('is 0'))
        _n, hal = _both(_lamp(kind, **size0), _render_hs())
        check(f'...and under Shadow Maps Samples stays live at size 0 (the '
              'taps of the Softness blur)',
              hal.act('shadow_samples') is True and not hal.says('is 0'))
    rect = _lamp('AREA', size=0.0, size_y=0.6, shape='RECTANGLE')
    _n, hal = _both(rect, _render_hs(shadow_default='RAY'))
    check('a Rectangle with one side left is still a sized lamp',
          hal.act('shadow_samples') is True)
    for label, shs, lhs, grey in (
            ('the render on Midpoint', _render_hs(
                shadow_map_depth='MIDPOINT'), _lhs(), True),
            ("the lamp's own Midpoint", _render_hs(), _lhs(
                shadow_map_depth='MIDPOINT'), True),
            ("the lamp's own Classic under a Midpoint render", _render_hs(
                shadow_map_depth='MIDPOINT'), _lhs(
                    shadow_map_depth='CLASSIC'), False),
            ('Classic everywhere', _render_hs(), _lhs(), False)):
        _n, hal = _both(_lamp('SPOT', lhs), shs)
        check(f'Bias under {label}: '
              + ('greyed, with a note' if grey else 'live, no note'),
              (hal.act('shadow_bias') is (not grey))
              and hal.says('Midpoint map', 'Bias') is grey
              and hal.act('shadow_map_size') is True
              and hal.act('shadow_map_depth') is True, str(hal.labels()))


def test_b2_dead_halves_of_pairs():
    """Rows that are read only beside another dial, found live and dead
    by the census: Near Attenuation Start at End 0, the Distance of
    Blender Internal's slider law with both sliders at 0, Normalize on a
    Sun of Angle 0, and the two colours a Specular Only lamp's diffuse
    would have carried."""
    _n, hal = _both(_lamp('POINT'))
    check('Near Attenuation Start is greyed while End is 0',
          hal.act('decay_near_start') is False
          and hal.act('decay_near_end') is True)
    _n, hal = _both(_lamp('POINT', _lhs(decay_near_end=4.0)))
    check('...and live once End is above 0',
          hal.act('decay_near_start') is True)
    _n, hal = _both(_lamp('SPOT', _lhs(decay='BI_SLIDERS')))
    check('Lin/Quad Sliders with both sliders at 0: Distance is greyed, a '
          'note says the law is flat',
          hal.act('decay_end') is False and hal.act('decay_ld1') is True
          and hal.says('Both sliders are 0'), str(hal.labels()))
    for kw in (dict(decay_ld1=0.5), dict(decay_ld2=0.5),
               dict(bi_sphere=True)):
        _n, hal = _both(_lamp('SPOT', _lhs(decay='BI_SLIDERS', **kw)))
        check(f'...with {kw} the Distance is read: live, no note',
              hal.act('decay_end') is True
              and not hal.says('Both sliders are 0'))
    _n, hal = _both(_lamp('SPOT', _lhs(decay='BI_LINEAR')))
    check('...and the other Blender Internal laws always read it',
          hal.act('decay_end') is True)
    nat, _h = _both(_lamp('SUN', angle=0.0))
    check('a Sun of Angle 0: Normalize is greyed (no disc to divide by) '
          'with its note', nat.act('normalize') is False
          and nat.says('Angle is 0', 'Normalize'), str(nat.labels()))
    nat, _h = _both(_lamp('SUN'))
    check('...sized, it is live; and a Point of Radius 0 keeps it live '
          '(Blender gives that lamp an area of 4)',
          nat.act('normalize') is True and not nat.says('Normalize')
          and _both(_lamp('POINT', shadow_soft_size=0.0))[0].act(
              'normalize') is True)
    _n, hal = _both(_lamp('POINT', _lhs(specular_only=True)))
    check('Specular Only: the Shadow Colour is greyed (it is given back '
          'to the diffuse) and a note says so',
          hal.act('shadow_color') is False
          and hal.act('shadow_density') is True
          and hal.says('Specular Only', 'Shadow Colour is not read'),
          str(hal.labels()))
    _n, hal = _both(_lamp('SUN', _lhs(specular_only=True, hemi=True)))
    check('...on a hemi the Ground Colour',
          hal.act('hemi_ground') is False
          and hal.says('Specular Only', 'Ground Colour is not read'))
    _n, hal = _both(_lamp('SUN', _lhs(hemi=True)))
    check('...a plain hemi reads it', hal.act('hemi_ground') is True)
    # an Only Shadow lamp with nothing left of it
    for label, la, shs, word in (
            ('on a hemi', _lamp('SUN', _lhs(only_shadow=True, hemi=True)),
             'factory', 'no shadow'),
            ('with its Shadows on None',
             _lamp('POINT', _lhs(only_shadow=True, shadow='NONE')),
             'factory', 'no shadow'),
            ('under a render without shadows',
             _lamp('POINT', _lhs(only_shadow=True)),
             _render_hs(shadows=False), 'no shadow'),
            ('with Specular Only',
             _lamp('POINT', _lhs(only_shadow=True, specular_only=True)),
             'factory', 'no diffuse')):
        _n, hal = _both(la, shs)
        check(f'Only Shadow {label}: a red row says the lamp does nothing',
              hal.red('Only Shadow', word, 'this lamp does nothing'),
              str(hal.labels()))
    _n, hal = _both(_lamp('POINT', _lhs(only_shadow=True)))
    check('...a working Only Shadow lamp draws no such row',
          not hal.says('does nothing'))


# ----------------------------------- (c) the Area lamp's watts under scale


def _ob(light, scale=(1.0, 1.0, 1.0), name='Lamp'):
    return types.SimpleNamespace(data=light, name=name,
                                 matrix_world=_matrix(scale))


def test_c_area_watts_follow_the_object_scale():
    """panels-3. A Blender Internal Area lamp keeps 2.79's gain under
    object scale (the exporter multiplies its energy by scale_x *
    scale_y), so what it gives in Blender's watts is Power x Distance^2
    / 2 x |scale_x| x |scale_y|. The note printed the unscaled number at
    any scale."""
    UI, _PR = _ui()
    lhs = _lhs(area_power='BI', decay_end=3.0)
    la = _lamp('AREA', lhs, energy=12.0)
    check('unscaled, the note is the one it was',
          UI.area_watts_label(la, lhs, _ob(la))
          == "Gives 54 W in Blender's watts")
    text = UI.area_watts_label(la, lhs, _ob(la, (2.0, 3.0, 1.0)))
    check('an object scaled 2 x 3 gives six times the number',
          '324 W' in text and text.startswith('Gives 324 W'), text)
    check('...scale Z does not enter, and a mirrored lamp counts by size',
          '324 W' in UI.area_watts_label(la, lhs, _ob(la, (2.0, 3.0, 7.0)))
          and '324 W' in UI.area_watts_label(la, lhs,
                                             _ob(la, (-2.0, 3.0, 1.0))))
    check('without an object (a pinned datablock) the number is the '
          'unscaled lamp\'s and the line says so',
          UI.area_watts_label(la, lhs)
          == "Gives 54 W in Blender's watts at object scale 1")
    g = _lhs(area_power='BI', decay_end=3.0, area_gamma=0.5)
    text = UI.area_watts_label(la, g, _ob(la, (2.0, 2.0, 1.0)))
    check('off Gamma 1 the guide carries the scale to the power ONE (what '
          'the lamp gives once Gamma is set to 1)',
          text.startswith("About 216 W in Blender's watts at Gamma 1"), text)
    rec = _draw(NAT, la, ob=_ob(la, (2.0, 3.0, 1.0)))
    check('the Light panel draws the scaled number for the lamp\'s object',
          rec.says('324 W') and not rec.says('54 W in'), str(rec.labels()))
    other = types.SimpleNamespace(data=object(), name='Cube',
                                  matrix_world=_matrix((5.0, 5.0, 1.0)))
    rec = _draw(NAT, la, ob=other)
    check('...and never another object\'s scale (a pinned lamp)',
          rec.says('54 W', 'at object scale 1'), str(rec.labels()))
    # the number is TRUE: a lamp in watts at the note's number is the
    # Blender Internal lamp, on the frame
    for scale in ((1.0, 1.0, 1.0), (2.0, 3.0, 1.0), (0.5, 0.5, 1.0)):
        bi = _export('AREA', scale=scale, hs=_hs(
            area_power='BI', decay_end=3.0, shadow='NONE'), energy=12.0,
            size=0.5)
        n = float(UI.area_watts_label(la, lhs, _ob(la, scale))
                  .split(' W')[0].split()[-1])
        wt = _export('AREA', scale=scale, hs=_hs(
            area_power='WATTS', shadow='NONE'), energy=n, size=0.5)
        a, b = _cpu([bi]), _cpu([wt])
        d = float(np.abs(a - b).max())
        check(f'object scale {scale[:2]}: a lamp in watts at the note\'s '
              f'{n:g} W is the Blender Internal lamp',
              d < 2e-6 * max(float(a.max()), 1e-9) and float(a.max()) > 0.05,
              f'max |d| {d:.2e} of a frame peaking at {float(a.max()):.3f}')
        if scale != (1.0, 1.0, 1.0):
            old = _export('AREA', scale=scale, hs=_hs(
                area_power='WATTS', shadow='NONE'), energy=54.0, size=0.5)
            d0 = float(np.abs(a - _cpu([old])).max())
            check('...and the unscaled 54 W the note used to print is not',
                  d0 > 0.02, f'max |d| {d0:.3f}')


# ------------------------------- (d) rows the lamp's state leaves unread


def _acts(rec, names):
    return {n: rec.act(n) for n in names}


def test_d_rows_grey_where_the_lamp_does_not_read_them():
    """panels-4 and the census: a hemi, a Screen Spotlight, an Only
    Shadow lamp and an Ambient Only lamp each read a few of their dials;
    the others were drawn live."""
    img = types.SimpleNamespace(name='slide')
    # ---- a hemi
    nat, hal = _both(_lamp('SUN', _lhs(hemi=True)))
    check('a hemi: Angle and Cast Shadow are greyed in the Light panel, '
          'each with the reason under it',
          nat.act('angle') is False and nat.act('use_shadow') is False
          and nat.says('hemi', 'Angle is not read')
          and nat.says('A hemi light casts no shadows'), str(nat.labels()))
    check('...and Halcyon Light greys the Shadows menu with its note',
          hal.act('shadow') is False and hal.act('shadow_density') is False
          and hal.says('A hemi light casts no shadows'))
    nat, _h = _both(_lamp('SUN', _lhs(hemi=True, cookie=img)))
    check('a hemi with a projected image reads its Angle (the blur)',
          nat.act('angle') is True)
    nat, _h = _both(_lamp('SUN', _lhs(hemi=True), normalize=False))
    check('a hemi with Normalize off reads its Angle (the Power)',
          nat.act('angle') is True)
    nat, _h = _both(_lamp('SUN'))
    check('a plain Sun draws both live', nat.act('angle') is True
          and nat.act('use_shadow') is True and not nat.says('not read'))
    # ---- a Screen Spotlight
    nat, hal = _both(_lamp('SPOT', _lhs(screen_spot=True, cookie=img,
                                        decay='CUSTOM', bi_sphere=True)))
    dead = ('specular_color', 'decay', 'decay_start', 'bi_sphere',
            'decay_near_start', 'decay_near_end', 'spot_law', 'hotspot',
            'spot_square', 'shadow', 'shadow_map_size', 'shadow_bias',
            'shadow_softness', 'shadow_samples', 'shadow_density',
            'shadow_color', 'cookie', 'cookie_strength', 'diffuse_only',
            'only_shadow', 'caustics')
    got = _acts(hal, dead)
    check('a Screen Spotlight: the falloff, cone, shadow, projection, '
          'caustics, Specular Colour, Diffuse Only and Only Shadow rows '
          'are greyed', all(v is False for v in got.values()),
          str({k: v for k, v in got.items() if v is not False}))
    live = ('light_style', 'specular_only', 'negative', 'ambient_only',
            'volumetric', 'flare', 'exclude_collection', 'screen_spot')
    got = _acts(hal, live)
    check('...the rows it reads stay live',
          all(v is True for v in got.values()), str(got))
    rows = [r for r in hal if r[0] == 'prop' and r[1] == 'decay_end']
    check('...and its one distance, Falloff End, has ONE row, live, under '
          'the checkbox (it had none unless the falloff law drew one)',
          len(rows) == 1 and rows[0][3] is True
          and 'Falloff End' in str(rows[0][2]), str(rows))
    check('...with the notes: the cone dials, the shadows, and what the '
          'ellipse does not read',
          hal.says('Screen Spotlight', 'not read')
          and hal.says('A Screen Spotlight casts no shadows')
          and hal.says('no falloff, cone, shadow, projection'),
          str(hal.labels()))
    check('...and in the Light panel Radius and Cast Shadow are greyed, '
          'the Angle (the ellipse) live',
          nat.act('shadow_soft_size') is False
          and nat.act('use_shadow') is False and nat.act('spot_size') is True
          and nat.says('Screen Spotlight: Radius is not read')
          and nat.says('A Screen Spotlight casts no shadows'),
          str(nat.labels()))
    _n, hal = _both(_lamp('SPOT', _lhs(decay='CUSTOM')))
    rows = [r for r in hal if r[0] == 'prop' and r[1] == 'decay_end']
    check('a plain spot draws Falloff End where the law reads it, once',
          len(rows) == 1 and rows[0][3] is True
          and hal.act('spot_law') is True and hal.act('caustics') is True)
    # ---- Only Shadow
    lhs = _lhs(only_shadow=True, volumetric=1.5, flare=1.5)
    nat, hal = _both(_lamp('SPOT', lhs), _render_hs(spot_cones=True))
    dead = ('specular_color', 'diffuse_only', 'volumetric',
            'volumetric_occlusion', 'flare', 'flare_scale', 'flare_streaks',
            'flare_rings', 'flare_ghosts')
    got = _acts(hal, dead)
    check('an Only Shadow lamp: Lens Flare and Volumetric with their '
          'sub-rows, Specular Colour and Diffuse Only are greyed',
          all(v is False for v in got.values()),
          str({k: v for k, v in got.items() if v is not False}))
    live = ('caustics', 'specular_only', 'negative', 'only_shadow',
            'shadow', 'shadow_density', 'shadow_color', 'decay',
            'spot_law', 'cookie', 'exclude_collection', 'light_style')
    got = _acts(hal, live)
    check('...Caustics stays LIVE (the web shapes the diffuse the lamp '
          'takes away inside its shadow), and so do the shadow, falloff, '
          'cone, projection and linking rows',
          all(v is True for v in got.values()), str(got))
    check('...a note under the checkbox says what the lamp does not draw, '
          'and the flare\'s live status lines are gone with the flare',
          hal.says('Lights nothing', 'flare')
          and not hal.says('Anchor') and not hal.says('Draws where'),
          str(hal.labels()))
    check('...the size dial and Cast Shadow stay live (the shadow is the '
          'lamp)', nat.act('shadow_soft_size') is True
          and nat.act('use_shadow') is True)
    _n, hal = _both(_lamp('SPOT', _lhs(only_shadow=True, screen_spot=True,
                                       flare=1.0)))
    check('Only Shadow is not read on a Screen Spotlight: its flare row '
          'stays live there', hal.act('flare') is True
          and hal.act('only_shadow') is False)
    # ---- Ambient Only
    for kind in ('POINT', 'SUN', 'SPOT', 'AREA'):
        nat, hal = _both(_lamp(kind, _lhs(ambient_only=True), energy=0.3))
        read = {'light_style', 'ambient_only', 'energy'}
        bad = sorted({r[1] for r in hal if r[0] == 'prop' and r[3]
                      and r[1] not in read})
        check(f'an Ambient Only {kind}: Halcyon Light draws live only what '
              'the pool reads (the Light Style, the Ambient Level, the '
              'checkbox)', not bad and hal.act('light_style') is True
              and hal.act('energy') is True, str(bad))
        read = {'type', 'use_temperature', 'color', 'energy', 'exposure',
                'normalize', 'show_cone'}
        bad = sorted({r[1] for r in nat if r[0] == 'prop' and r[3]
                      and r[1] not in read})
        check(f'...and the Light panel only the colour and the Power',
              not bad and nat.act('energy') is True
              and nat.act('use_shadow') is False, str(bad))
        check('...with the reasons: no shadows, the size not read',
              nat.says('An Ambient Only light casts no shadows')
              and nat.says('Ambient Only', 'is not read')
              and hal.says('No direct light, shadow, beam or flare'))
    nat, _h = _both(_lamp('POINT', _lhs(ambient_only=True), energy=0.05,
                          normalize=False))
    check('an Ambient Only lamp with Normalize off reads its Radius (the '
          'level is the exported Power)',
          nat.act('shadow_soft_size') is True)
    # ---- a projected image takes the place of Caustics
    for kind in ('SPOT', 'SUN'):
        _n, hal = _both(_lamp(kind, _lhs(cookie=img, caustics=1.5)))
        check(f'{kind} with a projected image: Caustics is greyed and a '
              'note says the image takes its place',
              hal.act('caustics') is False
              and hal.act('caustics_scale') is False
              and hal.says('projected image', 'Caustics'))
    # ---- Beam Occlusion without a beam; Specular Colour without a lobe
    _n, hal = _both(_lamp('POINT', _lhs(volumetric=1.5)))
    check('Volumetric Lights off: Beam Occlusion is greyed above the row '
          'that says there is no beam',
          hal.act('volumetric_occlusion') is False and hal.says('No beam')
          and hal.act('volumetric') is True)
    _n, hal = _both(_lamp('POINT', _lhs(volumetric=1.5)),
                    _render_hs(spot_cones=True))
    check('...on, it is live', hal.act('volumetric_occlusion') is True)
    _n, hal = _both(_lamp('POINT', _lhs(diffuse_only=True)))
    check('Diffuse Only: Specular Colour is greyed (no highlight to tint)',
          hal.act('specular_color') is False)


# ------------------------------ (e) the Shadows menu and Cast Shadow


def test_e_shadow_menu_and_cast_shadow_grey_under_a_veto():
    """The lamp's Shadows menu and Blender's Cast Shadow were drawn live
    in every state in which neither decides anything."""
    UI, _PR = _ui()
    cases = (
        ('the Shadows master off', dict(shadows=False), {}, {},
         'Shadows are switched off for the render'),
        ("the render's Shadow Method on None", dict(shadow_default='NONE'),
         {}, {}, "The render's Shadow Method is None"),
        ('a traced render with Ray Shadows off',
         dict(shadow_default='RAY', ray_shadows=False), {}, {},
         'Ray Shadows is off'),
    )
    for label, skw, lkw, nkw, why in cases:
        nat, hal = _both(_lamp('POINT', _lhs(**lkw), **nkw),
                         _render_hs(**skw))
        check(f'{label}: the Shadows menu and Cast Shadow are greyed, and '
              'each panel says why',
              hal.act('shadow') is False and nat.act('use_shadow') is False
              and hal.says(why) and nat.says(why),
              str(nat.labels() + hal.labels()))
    nat, hal = _both(_lamp('POINT', _lhs(shadow='NONE')))
    check("the lamp's own menu on None: the menu stays live (it is the "
          'way back), Cast Shadow greys and names the menu',
          hal.act('shadow') is True and nat.act('use_shadow') is False
          and nat.says('Shadows is None for this light'))
    nat, hal = _both(_lamp('POINT', use_shadow=False))
    check('Cast Shadow off: the box stays live (it is the way back), the '
          'menu greys under its note',
          nat.act('use_shadow') is True and hal.act('shadow') is False
          and hal.says('Cast Shadow is off'))
    nat, hal = _both(_lamp('POINT', _lhs(shadow='RAY')))
    check('a menu the render overrides is still read for None: live, with '
          'the override note and the Per Light button',
          hal.act('shadow') is True and hal.says('only read under Per Light')
          and 'halcyon.shadows_per_light' in hal.ops()
          and nat.act('use_shadow') is True)
    nat, hal = _both(_lamp('POINT', _lhs(shadow='RAY')),
                     _render_hs(shadow_default='PER_LIGHT',
                                ray_shadows=False))
    check('Per Light, a traced lamp with Ray Shadows off: the menu is the '
          'way out and stays live',
          hal.act('shadow') is True and hal.red('Ray Shadows is off'))
    nat, hal = _both(_lamp('POINT'))
    check('at the factory state both are live and nothing is said',
          hal.act('shadow') is True and nat.act('use_shadow') is True
          and not nat.says('casts') and not nat.says('not read'))
    # the method that runs, and its two new vetoes
    spot = types.SimpleNamespace(type='SPOT', use_shadow=True)
    sh = types.SimpleNamespace(shadows=True, shadow_default='MAP')
    check('light_shadow_method: a Screen Spotlight and an Ambient Only '
          'lamp run no shadow method; `cast` stands in for the checkbox',
          UI.light_shadow_method(spot, types.SimpleNamespace(
              shadow='MAP', screen_spot=True), sh) == 'NONE'
          and UI.light_shadow_method(spot, types.SimpleNamespace(
              shadow='MAP', ambient_only=True), sh) == 'NONE'
          and UI.light_shadow_method(types.SimpleNamespace(
              type='POINT', use_shadow=False), types.SimpleNamespace(
                  shadow='MAP'), sh) == 'NONE'
          and UI.light_shadow_method(types.SimpleNamespace(
              type='POINT', use_shadow=False), types.SimpleNamespace(
                  shadow='MAP'), sh, cast=True) == 'MAP')
    for kind, hs in (('SPOT', _hs(screen_spot=True)),
                     ('POINT', _hs(ambient_only=True)),
                     ('SUN', _hs(hemi=True))):
        lt = _export(kind, hs=hs)
        st = _settings(shadow_default='MAP')
        check(f'...as the renderer has it: an exported {kind} in that state '
              'casts no surface shadow',
              LI.is_ambient_lamp(lt) or getattr(lt, 'screen_spot', False)
              or not LI.casts_shadow(lt, st))


# ---------------------------------------- (f) a lamp the Light Limit left out


def test_f_a_lamp_the_light_limit_left_out_says_so():
    """The Lighting panel names the lamps a render dropped; on the lamp
    itself every row then moved no pixel and nothing said why."""
    UI, _PR = _ui()
    la = _lamp('POINT')
    ob = _ob(la, name='Key')
    shs = _render_hs(max_lights=1)
    saved = dict(LI.LAST_LIMIT_REPORT)
    try:
        LI.LAST_LIMIT_REPORT.clear()
        LI.LAST_LIMIT_REPORT.update(unlit=['Key', 'Rim'], total=3,
                                    max_lights=1,
                                    mode=shs.light_limit_mode)
        nat, hal = _both(la, shs, ob)
        check('a lamp the last render\'s Light Limit left unlit says so in '
              'red at the top of both panels',
              nat.red('this lamp was NOT LIT') and hal.red('NOT LIT')
              and nat.says('Light Limit of 1', 'Render > Lighting')
              and nat[1][0] == 'label' and hal[0][0] == 'label',
              str(nat.labels()[:2]))
        check('...its rows stay live: its Power, falloff and place decide '
              'whether the limit keeps it',
              nat.act('energy') is True and hal.act('decay') is True)
        nat, hal = _both(la, shs, _ob(la, name='Fill'))
        check('a lamp that render lit says nothing',
              not nat.says('NOT LIT') and not hal.says('NOT LIT'))
        nat, hal = _both(la, _render_hs(max_lights=4), ob)
        check('once the limit is changed the report is no longer this '
              'state\'s: no note', not nat.says('NOT LIT'))
        nat, hal = _both(la, shs, None)
        check('a pinned datablock has no object to look up: no note',
              not nat.says('NOT LIT'))
        # a report stamped with the scene it was made for
        LI.LAST_LIMIT_REPORT['scene'] = 7
        UI2 = UI
        rec = _Rec()
        ctx = types.SimpleNamespace(
            scene=types.SimpleNamespace(halcyon=shs, camera=None,
                                        session_uid=8),
            light=la, object=ob, engine='HALCYON_RENDER')
        UI2.HALCYON_PT_light.draw(types.SimpleNamespace(layout=_Lay(rec)),
                                  ctx)
        ctx.scene.session_uid = 7
        rec7 = _Rec()
        UI2.HALCYON_PT_light.draw(types.SimpleNamespace(layout=_Lay(rec7)),
                                  ctx)
        check('a report stamped for another scene draws no note, one '
              'stamped for this scene does',
              not rec.says('NOT LIT') and rec7.says('NOT LIT'))
        LI.LAST_LIMIT_REPORT.clear()
        nat, hal = _both(la, shs, ob)
        check('with every lamp lit there is no note',
              not nat.says('NOT LIT') and not hal.says('NOT LIT'))
    finally:
        LI.LAST_LIMIT_REPORT.clear()
        LI.LAST_LIMIT_REPORT.update(saved)


# --------------------------------------------------------- (g) the tooltips


def _tip(group, name):
    _UI, PR = _ui()
    return str(getattr(PR, group).__annotations__[name].kw.get(
        'description') or '')


def test_g_tooltips_say_what_the_code_does():
    """panels-5 and the tooltip truths of the round."""
    _UI, PR = _ui()
    t = _tip('HalcyonSettings', 'light_falloff_default')
    check('Light Falloff Default sends the user to Halcyon Light, the panel '
          'that draws the distance dials (it named the Light panel)',
          'its Halcyon Light panel' in ' '.join(t.split())
          and 'which its Light panel' not in t, t[-90:])
    t = _tip('HalcyonSettings', 'shadow_default')
    check('Shadow Method no longer calls shadow maps "soft, fast": it says '
          'when a map is baked again, and that size softens both methods '
          'above one Sample',
          'soft, fast' not in t and 'baked again' in t
          and 'Samples is above 1' in t and 'Per Light' in t, t[:200])
    t = _tip('HalcyonSettings', 'shadow_map_size')
    check('Map Size says what the bake\'s time follows on a heavy mesh',
          'triangle count' in t, t)
    for group, label in (('HalcyonSettings', "the render's"),
                         ('HalcyonLightSettings', "the lamp's")):
        check(f'{label} Bias says a Midpoint map does not read it',
              'Midpoint' in _tip(group, 'shadow_bias'))
    check("the lamp's Softness says it needs Samples above 1, as the "
          "render's does",
          'Samples above 1' in _tip('HalcyonLightSettings',
                                    'shadow_softness')
          and 'Samples above 1' in _tip('HalcyonSettings',
                                        'shadow_softness'))
    check("the lamp's Samples says a traced shadow reads it from a sized "
          'light only',
          'sized' in _tip('HalcyonLightSettings', 'shadow_samples'))
    check('Beam Occlusion says it needs the beam drawn',
          'Volumetric Lights' in _tip('HalcyonLightSettings',
                                      'volumetric_occlusion'))
    t = _tip('HalcyonLightSettings', 'screen_spot')
    check('Screen Spotlight names the Light Limit (it said "Max Lights", '
          'a label the panel no longer carries) and where its Falloff End '
          'is drawn',
          'Light Limit' in t and 'Max Lights' not in t
          and 'under this box' in t, t[-200:])
    check('Power Units says what object scale does under each unit',
          'scale' in _tip('HalcyonLightSettings', 'area_power'))
    check('Light Limit says a dropped lamp says so in its own panels',
          'own panels' in _tip('HalcyonSettings', 'max_lights'))
    items = PR.HalcyonLightSettings.__annotations__['shadow'].kw['items']
    check("every item of the lamp's Shadows menu carries a tooltip of 12+ "
          'characters (None, Shadow Map and Ray Traced had none)',
          all(len(str(it[2])) >= 12 for it in items),
          str([(it[0], len(str(it[2]))) for it in items]))
    check('...and the items themselves are the four they were, in order',
          [(it[0], it[1]) for it in items] == [
              ('NONE', 'None'), ('MAP', 'Shadow Map'), ('RAY', 'Ray Traced'),
              ('PLANAR', 'Planar Polygons (Model 1 / Blinn)')])
    touched = {
        'HalcyonSettings': ('light_falloff_default', 'shadow_default',
                            'shadow_map_size', 'shadow_bias', 'max_lights'),
        'HalcyonLightSettings': ('shadow', 'shadow_bias', 'screen_spot',
                                 'area_power', 'volumetric_occlusion',
                                 'shadow_softness', 'shadow_samples'),
    }
    thin = [f'{g}.{n}' for g, names in touched.items() for n in names
            if len(_tip(g, n)) < 40]
    check('every tooltip this package rewrote is 40+ characters',
          not thin, ', '.join(thin))
    # nothing but the text changed: defaults and ranges as they were
    was = {
        ('HalcyonSettings', 'light_falloff_default'): 'INVERSE_SQUARE',
        ('HalcyonSettings', 'shadow_default'): 'MAP',
        ('HalcyonSettings', 'shadow_map_size'): 512,
        ('HalcyonSettings', 'max_lights'): 8,
        ('HalcyonLightSettings', 'shadow'): 'MAP',
        ('HalcyonLightSettings', 'shadow_bias'): 0.0,
        ('HalcyonLightSettings', 'screen_spot'): False,
        ('HalcyonLightSettings', 'area_power'): 'WATTS',
        ('HalcyonLightSettings', 'volumetric_occlusion'): False,
        ('HalcyonLightSettings', 'shadow_softness'): 1.0,
        ('HalcyonLightSettings', 'shadow_samples'): 0,
    }
    moved = {k: getattr(PR, k[0]).__annotations__[k[1]].kw.get('default')
             for k in was}
    check('...and each keeps the default it had',
          all(moved[k] == v for k, v in was.items()),
          str({k: (v, moved[k]) for k, v in was.items() if moved[k] != v}))


# ------------------------------------------------ (h) the greying is true


def _frame(lights, st=None, shiny=False, ambient=0.0):
    """The shared floor-and-box scene on the CPU road. `shiny` gives its
    materials a Phong highlight (they are Lambert: no lamp's specular
    row could show), `ambient` lets them take the ambient pool."""
    st = st or _settings()
    LI.clear_shadow_cache()
    R._GBUF_CACHE.clear()
    sc = _scene(lights, st)
    for m in sc.materials:
        m.ambient_level = ambient
        if shiny:
            m.model = 'PHONG'
            m.specular_level = 1.0
            m.glossiness = 8.0
    return np.asarray(R.render(sc, st))[..., :3].astype(np.float64)


def _pair(label, a, b, dead, st=None, gpu=False, **kw):
    """Two lamps one dial apart: `dead` says the dial is one the panel
    greys, so the two frames must be the same array on the CPU road (and
    on the GLSL twin when asked); else they must differ."""
    fa, fb = _frame([a], st, **kw), _frame([b], st, **kw)
    d = float(np.abs(fa - fb).max())
    lit = float(fa.max())
    if dead:
        check(f'{label}: the CPU frame does not move',
              np.array_equal(fa, fb) and lit > 0.02,
              f'max |d| {d:.3g}, frame peak {lit:.3f}')
    else:
        check(f'{label}: the CPU frame moves', d > LIVE, f'max |d| {d:.4f}')
    if gpu:
        ga, gb = _gpu([a], st), _gpu([b], st)
        if ga is None or gb is None:
            check(f'{label}: the deferred pass plans and simulates', False)
            return
        dg = float(np.abs(ga - gb).max())
        if dead:
            check(f'{label}: nor does the GLSL twin\'s',
                  np.array_equal(ga, gb), f'max |d| {dg:.3g}')
        else:
            check(f'{label}: and so does the GLSL twin\'s', dg > LIVE,
                  f'max |d| {dg:.4f}')


def test_h_what_the_panel_greys_moves_no_pixel():
    """Each greying rule against the renderer, through the exporter: the
    dial the panel greys leaves the frame bitwise where it was, and the
    same dial in the state the panel draws it live moves the frame."""
    def spot(hs=None, **over):
        return _export('SPOT', hs=hs or _hs(), energy=3000.0, **over)

    def st(**kw):
        return _settings(shadow_default='MAP', **kw)

    # one Sample: the size and the Softness
    _pair('Shadow Maps, Samples 1, Radius 0 -> 0.8 (greyed)',
          spot(shadow_soft_size=0.0), spot(shadow_soft_size=0.8), True,
          st(shadow_samples=1), gpu=True)
    _pair('Shadow Maps, Samples 4, Radius 0 -> 0.8 (live)',
          spot(shadow_soft_size=0.0), spot(shadow_soft_size=0.8), False,
          st(shadow_samples=4), gpu=True)
    _pair('Shadow Maps, Samples 1, Softness 1 -> 8 (greyed)',
          spot(_hs(shadow_softness=1.0)), spot(_hs(shadow_softness=8.0)),
          True, st(shadow_samples=1), gpu=True)
    _pair('Shadow Maps, Samples 4, Softness 1 -> 8 (live)',
          spot(_hs(shadow_softness=1.0)), spot(_hs(shadow_softness=8.0)),
          False, st(shadow_samples=4))
    _pair("the lamp's own Samples 1 under a render at 4, Radius (greyed)",
          spot(_hs(shadow_samples=1), shadow_soft_size=0.0),
          spot(_hs(shadow_samples=1), shadow_soft_size=0.8), True,
          st(shadow_samples=4))
    # a Midpoint map and the Bias
    _pair('a Midpoint map, Bias 0.001 -> 2.5 (greyed)',
          spot(_hs(shadow_bias=0.001)), spot(_hs(shadow_bias=2.5)), True,
          st(shadow_map_depth='MIDPOINT'), gpu=True)
    _pair('a Classic map, Bias 0.001 -> 2.5 (live)',
          spot(_hs(shadow_bias=0.001)), spot(_hs(shadow_bias=2.5)), False,
          st(), gpu=True)
    # a traced lamp of size 0 and Samples
    ray = _settings(shadow_default='RAY')
    _pair('Ray Traced, Radius 0, Samples 1 -> 16 (greyed)',
          spot(_hs(shadow_samples=1), shadow_soft_size=0.0),
          spot(_hs(shadow_samples=16), shadow_soft_size=0.0), True, ray)
    _pair('Ray Traced, Radius 0.8, Samples 1 -> 16 (live)',
          spot(_hs(shadow_samples=1), shadow_soft_size=0.8),
          spot(_hs(shadow_samples=16), shadow_soft_size=0.8), False, ray)
    _pair('Ray Traced, Samples 1, Radius 0 -> 0.8 (greyed)',
          spot(shadow_soft_size=0.0), spot(shadow_soft_size=0.8), True,
          _settings(shadow_default='RAY', shadow_samples=1))
    # a hemi's Angle and Cast Shadow

    def hemi(**over):
        return _export('SUN', hs=_hs(hemi=True), energy=2.0, **over)
    _pair("a hemi's Angle 0 -> 0.5 (greyed)", hemi(angle=0.0),
          hemi(angle=0.5), True, st(), gpu=True)
    _pair("a hemi's Cast Shadow (greyed)", hemi(use_shadow=True),
          hemi(use_shadow=False), True, st())
    _pair("a hemi's Angle with Normalize off (live)",
          hemi(angle=0.1, normalize=False), hemi(angle=0.5, normalize=False),
          False, st())
    # a Screen Spotlight

    def screen(hs_kw=None, **over):
        kw = dict(screen_spot=True, decay_end=6.0)
        kw.update(hs_kw or {})
        return _export('SPOT', hs=_hs(**kw), energy=40.0, **over)
    for label, a, b in (
            ('the falloff law', screen(), screen(dict(decay='NONE'))),
            ('Sphere', screen(), screen(dict(bi_sphere=True))),
            ('the Cone Law', screen(), screen(dict(spot_law='GL11'))),
            ('the Shadows menu', screen(), screen(dict(shadow='NONE'))),
            ('Density', screen(), screen(dict(shadow_density=0.2))),
            ('Cast Shadow', screen(), screen(use_shadow=False)),
            ('Radius', screen(shadow_soft_size=0.0),
             screen(shadow_soft_size=1.0)),
            ('Only Shadow', screen(), screen(dict(only_shadow=True))),
            ('Diffuse Only', screen(), screen(dict(diffuse_only=True))),
            ('Caustics', screen(), screen(dict(caustics=1.5))),
            ('Specular Colour', screen(),
             screen(dict(specular_color=(1.0, 0.1, 0.1))))):
        _pair(f'a Screen Spotlight, {label} (greyed)', a, b, True, st(),
              shiny=True)
    _pair('a Screen Spotlight, its Falloff End 6 -> 12 (the live row)',
          screen(), screen(dict(decay_end=12.0)), False, st())
    _pair('a Screen Spotlight, Specular Only (live: the lobe is diffuse)',
          screen(), screen(dict(specular_only=True)), False, st())
    # an Only Shadow lamp

    def only(hs_kw=None, **over):
        kw = dict(only_shadow=True)
        kw.update(hs_kw or {})
        return _export('SPOT', hs=_hs(**kw), energy=600.0, **over)
    fill = _export('SUN', hs=_hs(shadow='NONE'), energy=1.5,
                   matrix=_matrix(pos=(0.5, -0.5, 6.0), aim=(0.0, 0.0, 0.0)))

    def duo(label, a, b, dead, s, **kw):
        fa, fb = _frame([fill, a], s, **kw), _frame([fill, b], s, **kw)
        d = float(np.abs(fa - fb).max())
        check(f'{label}: the CPU frame ' + ('does not move' if dead
                                            else 'moves'),
              np.array_equal(fa, fb) if dead else d > LIVE,
              f'max |d| {d:.4g}')
    cones = st(spot_cones=True)
    duo('an Only Shadow lamp, Volumetric 0 -> 2 with beams drawn (greyed)',
        only(), only(dict(volumetric=2.0)), True, cones)
    duo('...Lens Flare 0 -> 2 (greyed)', only(), only(dict(flare=2.0)),
        True, st())
    duo('...Diffuse Only (greyed)', only(), only(dict(diffuse_only=True)),
        True, st(), shiny=True)
    duo('...Specular Colour (greyed)', only(),
        only(dict(specular_color=(1.0, 0.1, 0.1))), True, st(), shiny=True)
    duo('...Caustics 0 -> 1.5 (LIVE: left active)', only(),
        only(dict(caustics=1.5)), False, st())
    duo('...the lamp itself (control: its shadow is in the frame)', only(),
        only(dict(shadow='NONE')), False, st())
    lit = _export('SPOT', hs=_hs(), energy=600.0)
    duo('a lit lamp, Volumetric 0 -> 2 with beams drawn (control: live)',
        lit, _export('SPOT', hs=_hs(volumetric=2.0), energy=600.0), False,
        cones)
    # Beam Occlusion without a beam
    duo('Volumetric Lights off, Beam Occlusion (greyed)',
        _export('SPOT', hs=_hs(volumetric=2.0), energy=600.0),
        _export('SPOT', hs=_hs(volumetric=2.0, volumetric_occlusion=True),
                energy=600.0), True, st())
    # an Ambient Only lamp

    def amb(hs_kw=None, **over):
        kw = dict(ambient_only=True)
        kw.update(hs_kw or {})
        over.setdefault('energy', 0.3)
        return _export('SPOT', hs=_hs(**kw), **over)

    def pool(label, a, b, dead):
        # (the shared scene's materials take no ambient: these do)
        fa = _frame([a], st(), ambient=1.0)
        fb = _frame([b], st(), ambient=1.0)
        d = float(np.abs(fa - fb).max())
        check(f'{label}: the CPU frame ' + ('does not move' if dead
                                            else 'moves'),
              (np.array_equal(fa, fb) and float(fa.max()) > 0.02) if dead
              else d > LIVE,
              f'max |d| {d:.4g}, frame peak {float(fa.max()):.3f}')
    for label, a, b in (
            ('Radius', amb(shadow_soft_size=0.0), amb(shadow_soft_size=1.0)),
            ('the Spot Angle', amb(spot_size=0.4), amb(spot_size=1.2)),
            ('the falloff law', amb(), amb(dict(decay='NONE'))),
            ('the Shadows menu', amb(), amb(dict(shadow='NONE'))),
            ('Negative', amb(), amb(dict(negative=True))),
            ('Only Shadow', amb(), amb(dict(only_shadow=True))),
            ('Specular Only', amb(), amb(dict(specular_only=True))),
            ('Lens Flare', amb(), amb(dict(flare=2.0))),
            ('Caustics', amb(), amb(dict(caustics=1.5)))):
        pool(f'an Ambient Only lamp, {label} (greyed)', a, b, True)
    pool('an Ambient Only lamp, its Power 0.3 -> 0.6 (live)', amb(),
         amb(energy=0.6), False)
    pool('an Ambient Only lamp with Normalize off, Radius (live: the '
         'level is the exported Power)',
         amb(shadow_soft_size=0.1, normalize=False, energy=0.05),
         amb(shadow_soft_size=0.3, normalize=False, energy=0.05), False)
    # the dead halves of pairs

    def point(hs=None, **over):
        over.setdefault('energy', 1500.0)
        return _export('POINT', hs=hs or _hs(), **over)
    _pair('Near Attenuation Start 0 -> 3 at End 0 (greyed)', point(),
          point(_hs(decay_near_start=3.0)), True, st())
    _pair('Near Attenuation Start 0 -> 3 at End 6 (live)',
          point(_hs(decay_near_end=6.0)),
          point(_hs(decay_near_start=3.0, decay_near_end=6.0)), False, st())
    _pair('Lin/Quad Sliders at 0 and 0, Distance 5 -> 60 (greyed)',
          point(_hs(decay='BI_SLIDERS', decay_end=5.0)),
          point(_hs(decay='BI_SLIDERS', decay_end=60.0)), True, st())
    _pair('Lin/Quad Sliders with Lin 0.5, Distance 5 -> 60 (live)',
          point(_hs(decay='BI_SLIDERS', decay_end=5.0, decay_ld1=0.5)),
          point(_hs(decay='BI_SLIDERS', decay_end=60.0, decay_ld1=0.5)),
          False, st())
    _pair('a Sun of Angle 0, Normalize on -> off (greyed)',
          _export('SUN', hs=_hs(), energy=2.0, angle=0.0),
          _export('SUN', hs=_hs(), energy=2.0, angle=0.0, normalize=False),
          True, st())
    _pair('a Sun of Angle 0.3, Normalize on -> off (live)',
          _export('SUN', hs=_hs(), energy=2.0, angle=0.3),
          _export('SUN', hs=_hs(), energy=2.0, angle=0.3, normalize=False),
          False, st())
    _pair('Specular Only, the Shadow Colour (greyed)',
          spot(_hs(specular_only=True)),
          spot(_hs(specular_only=True, shadow_color=(0.7, 0.1, 0.1))),
          True, st(), shiny=True)
    _pair('a plain lamp, the Shadow Colour (control: live)', spot(),
          spot(_hs(shadow_color=(0.7, 0.1, 0.1))), False, st())
    _pair('Specular Only, the lamp\'s shadow itself (control: live -- its '
          'shadow rows stay active)',
          spot(_hs(specular_only=True)),
          spot(_hs(specular_only=True, shadow='NONE')), False, st(),
          shiny=True)
    # (two rows the census scene cannot show on a Specular Only lamp --
    # its highlight crosses no shadow edge and misses the linked box --
    # and that stay live because they ARE read)
    _pair('Specular Only, Bias 0.001 -> 2.5 on a Classic map (control: '
          'live)', spot(_hs(specular_only=True, shadow_bias=0.001)),
          spot(_hs(specular_only=True, shadow_bias=2.5)), False, st(),
          shiny=True)
    linked = spot(_hs(specular_only=True))
    linked.exclude_objects = (0,)               # the floor, by its index
    _pair('Specular Only, Light Linking away from the floor (control: '
          'live)', spot(_hs(specular_only=True)), linked, False, st(),
          shiny=True)
    for label, hs_kw in (('with its Shadows on None', dict(shadow='NONE')),
                         ('with Specular Only', dict(specular_only=True))):
        fa = _frame([fill, only(hs_kw)], st())
        fb = _frame([fill], st())
        check(f'an Only Shadow lamp {label} does nothing: the frame is the '
              'frame without it', np.array_equal(fa, fb),
              f'max |d| {float(np.abs(fa - fb).max()):.3g}')
    fa = _frame([fill, _export('SUN', hs=_hs(only_shadow=True, hemi=True),
                               energy=2.0)], st())
    check('...and so does an Only Shadow hemi',
          np.array_equal(fa, _frame([fill], st())))
    # Specular Colour under Diffuse Only
    _pair('Diffuse Only, Specular Colour (greyed)',
          spot(_hs(diffuse_only=True)),
          spot(_hs(diffuse_only=True, specular_color=(1.0, 0.1, 0.1))),
          True, st(), shiny=True)
    _pair('a plain lamp, Specular Colour (control: live)', spot(),
          spot(_hs(specular_color=(1.0, 0.1, 0.1))), False, st(), shiny=True)


# ------------------------------------------------------- (i) neutrality

#: the two panels at states this package does not touch, as drawn on the
#: tree it forked from (31aa3f1): sha256 of the recorded rows -- kind,
#: property or operator, text, active, alert, in order
FACTORY = {
    'POINT factory': 'd5a684349493b764',
    'SUN factory': 'c850aeb6314704ef',
    'SPOT factory': 'ac4e1a4f0ea5fd0b',
    'AREA factory': 'c36990a808d6e5c7',
    'POINT no scene': 'd5a684349493b764',
    'SPOT traced, sized': 'fb01f6d71ea1dd73',
    'POINT Per Light, its own Ray Traced': 'cb3c42cf07620db5',
    'AREA Blender Internal units, unscaled object': '3dac0c3283d441eb',
}


def _state(key):
    if key.endswith('factory'):
        la = _lamp(key.split()[0])
        return la, 'factory', None
    if key == 'POINT no scene':
        return _lamp('POINT'), None, None
    if key == 'SPOT traced, sized':
        return _lamp('SPOT'), _render_hs(shadow_default='RAY'), None
    if key == 'POINT Per Light, its own Ray Traced':
        return (_lamp('POINT', _lhs(shadow='RAY')),
                _render_hs(shadow_default='PER_LIGHT'), None)
    la = _lamp('AREA', _lhs(area_power='BI', decay_end=3.0), energy=12.0)
    return la, 'factory', _ob(la)


def test_i_neutral_where_nothing_was_wrong():
    """At the states that were right the two panels draw what they drew:
    the same rows and notes, in the same order, as live as they were."""
    near = []
    for key, want in FACTORY.items():
        la, shs, ob = _state(key)
        rows = list(_draw(NAT, la, shs, ob)) + list(_draw(HAL, la, shs, ob))
        # the ONE row of these states that greys on purpose: Near
        # Attenuation Start while End is 0 (nothing reads a Start then)
        near += [r[3] for r in rows if r[1] == 'decay_near_start']
        rows = [r[:3] + (True,) + r[4:] if r[1] == 'decay_near_start' else r
                for r in rows]
        got = hashlib.sha256(repr(rows).encode()).hexdigest()[:16]
        check(f'{key}: the two panels draw the rows they drew',
              got == want, f'{got} ({len(rows)} rows)' if got != want else '')
    check('...but for Near Attenuation Start, greyed while End is 0 (it '
          'was the one row of a new lamp that moved no pixel)',
          near and not any(near), str(near))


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
    print('all R254 panel checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
