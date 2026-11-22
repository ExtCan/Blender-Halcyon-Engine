"""Light units: what an older file keeps when it meets this version.

Two units moved in R254, and this module is the one place that decides
what a file from before keeps. Everything here follows from one promise:
a file that rendered before the update renders the same after it.

AREA LAMP POWER. An Area lamp's Power used to mean one thing under
Halcyon: Blender Internal's energy, normalised at the lamp's Distance
dial, D^2 / 2 times Blender's watts (312 at the factory Distance 25). A
lamp added in Blender 5 arrives in watts, so a new Area lamp whited out
the frame. Every Area lamp carries `halcyon.area_power` now: 'WATTS'
(the RNA default, what a NEW lamp gets) or 'BI' (the old law, bitwise).
A lamp saved before the option existed has no value stored, and would
read the default and render 312 times darker: wherever an Area lamp
ARRIVES without a stored value, it is judged by the file it was last
saved in, and 'BI' is written onto it when that file is an older
Halcyon file.

    the file it was saved in ...                    the lamp gets
    carries the stamp (saved since R254)            nothing: watts
    no stamp, a scene renders with Halcyon          'BI'
    no stamp, the lamp's own Halcyon dials moved    'BI'
    no stamp, no sign of Halcyon (EEVEE, Cycles)    nothing: watts

THE VISIBLE BEAM. The old composite multiplied the marched scatter by
energy / pi; a Spot or Point lamp's beam is energy / (64 pi^3) now
(core/cones.beam_gain), 64 pi^2 = 631.65 times less, and an Area lamp's
reads its Distance on top of that (2 D^2). And one Volumetric slider
used to feed two effects at once, the beam and the Light Shafts; a lamp
whose beam is drawn throws no shafts now (core/render.shaft_sources).
An older scene that DREW beams (Render > Lighting > Volumetric Lights
on, and a Spot, Point or Area lamp with a Volumetric above zero) keeps
all of it (`keep_beams`):

    its Beam Density                    x 631.65
    each Area lamp's Volumetric         / (2 Distance^2)
    `scene.halcyon.beam_lamp_shafts`    stored, on: the beam lamps go on
                                        throwing their shafts, an Area
                                        lamp's at the value its slider
                                        held (render._kept_area_dial)

A Sun or a hemi draws no beam, so a file whose only Volumetric is a
Sun's never drew one and is left on the new unit, where the slider's
0..4 is the working range.

THE STATE. Three facts, all stored in the file:

* the stamp, `scene.halcyon.light_units_version`: this scene has been
  sorted. Written onto every local scene when a file is loaded, when
  the add-on is enabled over an open file, and before every save.
* a lamp's stored `area_power`: its units have been decided.
* the mark, `scene.halcyon.beam_lamp_shafts`: this scene is one of an
  older file whose beams were kept. Its VALUE is the render's switch
  (the user may turn the kept shafts off); that it is STORED at all,
  on or off, is what the sort reads (`beams_kept`): lamps that join
  such a file from an older Halcyon file are put on its beam unit.

A scene that is unstamped is either older than the stamp or was made
in this session; the doors below are the places where the two can be
told apart, and each sorts exactly the scenes and lamps that came in
through it, once.

* File > Open, Revert, Recover, the startup file: `load_post`. The
  loaded scenes say what the file is. The undo stack is initialised
  after load_post, so the written values are part of its first state.
* Linked lamps (`lamp.library` set): judged at every load and at link
  time by THEIR library file, whose scenes were not loaded: its bytes
  are searched for the stamp's name and for the engine's name (through
  zstd or gzip when the file is compressed). A linked datablock cannot
  be saved from here, so its values are written again at each load:
  'BI', and -- while a local scene carries the mark -- an Area lamp's
  Volumetric over 2 Distance^2 (the value a lamp was left with is
  remembered on the lamp itself, so a second sort in one session
  cannot divide it twice -- nor can the add-on being disabled and
  enabled again -- and a library reload, which reads the lamp again,
  is divided again).
  A linked beam lamp counts when the file is asked whether it drew
  beams.
* File > Append and Link, drag and drop, the asset browser,
  `bpy.data.libraries.load`: `blend_import_post`, the same search of
  the source file. The import items are sorted first: Area lamps get
  their units; an appended SCENE that arrives unstamped from an
  unsorted file is an older scene and keeps its beams like an opened
  one (with its own lamps), then takes the stamp; a beam lamp
  appended from an older Halcyon file takes the unit of the file it
  joins when that file has a kept scene, and is named on the console
  when it has none (no dial of the lamp can carry 631.65: the slider
  stops at 4). A source with no stamp and no sign of Halcyon decides
  nothing here: the copy buffer is one, and a lamp pasted inside a
  kept file was divided already. Then every linked
  lamp is swept as at a load: the lamps inside a linked collection or
  scene are indirect datablocks and no import item names them. A
  classic (2.79) source is the append watch's: its lamps get 'BI' with
  the rest of their Blender Internal values.
* The add-on enabled, or updated, over an open file: `register` sorts
  the file at once -- every Area lamp and every scene that exists at
  that moment is from before, saved or not. Blender swaps `bpy.data`
  for a stub while an add-on registers; the real one is read through
  the restricted context (`bpy.context._real_data`, what its own
  `window_manager` property reads). Where a build offers no such road
  the sort is left pending for a zero-delay timer, `render_init` or
  `save_pre`, and then only touches the lamps and scenes the file on
  disk holds (what a script made after enabling the add-on is new).
* Undo and redo. A sort at load time is part of the undo stack's first
  state; the late sort above is not, so an undo can restore the state
  from before it: unstamped scenes, the old Beam Density, undivided
  Area dials. The scenes the late sort found unsorted are remembered
  by session_uid, and `undo_post` / `redo_post` sort again when one of
  THEM is unstamped once more -- such a state is from before the
  add-on came up, so the sort is exact on it. A scene made after the
  sort is not one of them and is never rescaled. Every lamp this
  session set to 'BI' is remembered the same way and written again
  where a restored state dropped it.
* A lamp created by a script or an operator has no stored value: watts,
  the RNA default. It is made to SAY so as soon as it shows up in a
  viewport depsgraph update (`depsgraph_update_post`: every lamp that
  came from a file has been sorted by then, so a lamp still without a
  value was made, or switched to Area, in this session) and again by
  `save_pre`, which stores the value each local Area lamp is using.
  That matters wherever a lamp travels without its scene: Ctrl+C /
  Ctrl+V goes through a partial .blend with no scene and no stamp, and
  so does `bpy.data.libraries.write`.
* `save_pre` stamps every local scene: by then each door has sorted
  what came through it, so what is still unstamped was made here.

Not covered: a compressed library when Blender's zstandard module is
missing (the lamp's own dials decide alone); a lamp made while the
add-on was disabled in an unstamped Halcyon file (it is sorted with the
old ones); "Reset to Default Value" on a migrated lamp's Power Units
followed by an undo in the same session (the 'BI' comes back; choosing
an item from the menu is never overridden); a library override of a
linked lamp follows its own stored value like any local lamp; a lamp a
background script creates, moves a Halcyon dial on, writes out with
`libraries.write` and appends elsewhere without a save or a viewport
update in between (it arrives looking like an older Halcyon lamp); a
LINKED scene (its Beam Density cannot be stored from here); an
animated Beam Density (the F-curve writes the dial again); a preset
applied with its reset over a kept scene (Beam Density and the mark
return to their defaults together: the scene is on the new unit, its
Area lamps' divided dials stay); a kept scene's Area beam lamp linked
from a library that was since re-saved, had drawn beams itself and
then lost its own mark to such a reset (read as undivided); an Area
beam lamp that joins a kept file from a lamp library saved under
another engine with no stamp (no sign of Halcyon in its bytes: its
Volumetric is left as it is); a scene a script writes out with
`libraries.write` before any save and appends elsewhere (it arrives
unstamped, like an older scene).
"""

import os

import bpy

def persistent(fn):
    """bpy.app.handlers.persistent where it exists (a handler without
    the mark is dropped by the very file load it answers), identity
    elsewhere."""
    try:
        return bpy.app.handlers.persistent(fn)
    except Exception:                                           # noqa: BLE001
        return fn

ENGINE = 'HALCYON_RENDER'

#: the value `scene.halcyon.light_units_version` carries once a file's
#: Area lamps have been sorted
UNITS_VERSION = 1

#: True: only a file that shows Halcyon use keeps its unsorted Area
#: lamps on Blender Internal units; a file authored for EEVEE or Cycles
#: opens in watts, as its lamps were made. False stamps 'BI' onto every
#: unsorted Area lamp of every older file, whatever it was rendered with
HALCYON_FILES_ONLY = True

#: R254: the visible beam's unit changed with the same round. The old
#: composite multiplied the marched scatter by energy / pi; a spot or
#: point lamp's beam is energy / (64 pi^3) now (core/cones.beam_gain),
#: 64 pi^2 = 631.65 times less, and an Area lamp's follows its Distance
#: (energy * D^2 / (32 pi^3)). keep_beams puts both back for the scenes
#: of an older Halcyon file that draw beams
BEAM_UNIT_GAIN = 64.0 * 3.141592653589793 ** 2
#: the render's Beam Density tops out here (properties.RANGES)
BEAM_DENSITY_MAX = 100000.0
#: the lamp kinds that draw a beam (core/render._VOLUME_KINDS): a Sun
#: or a hemi has none, its Volumetric is the Light Shafts alone
BEAM_KINDS = ('SPOT', 'POINT', 'AREA')
#: the Scene property keep_beams stores on the scenes of an older file
#: that drew beams (the render reads its value in shaft_sources)
MARK = 'beam_lamp_shafts'
#: the Distance an Area lamp in watts is normalised at (export.py
#: AREA_WATTS_DISTANCE): what its beam reads instead of the dial
_WATTS_DISTANCE = 2.0 ** 0.5

#: bytes whose presence in a .blend says what it is: the engine's name
#: sits in a scene's RenderData, the stamp's name in the property itself
_MARK_ENGINE = ENGINE.encode('ascii')
_MARK_STAMP = b'light_units_version'
_MARK_KEPT = MARK.encode('ascii')

#: session_uids of the lamps this session set to 'BI' (undo, redo)
_KEPT_BI = set()

#: (path, mtime, size) -> (halcyon, sorted) of library files searched
_MARKS = {}

#: True while the open file still waits for its sort (the add-on was
#: enabled over it and bpy.data was not readable during register)
_PENDING = [False]

#: session_uid -> how often storing a new lamp's units was tried (a
#: write that is refused is not retried forever)
_TRIED = {}

#: session_uids of the scenes a LATE sort (the add-on enabled over an
#: open file) found unsorted: the only scenes an undo can hand back
#: unsorted that are old, not new
_LATE_SCENES = set()
#: True when that late sort was the pending form (the file on disk
#: decides what is old)
_LATE_ON_DISK = [False]

#: the custom property a LINKED Area lamp carries once its Volumetric
#: was divided for a kept scene: the value it was left with. It lives
#: on the lamp because that is exactly how long it is true -- a linked
#: datablock is never saved from here and is read from its library
#: again at a load or a reload (the property is gone, the dial is the
#: library's), while it outlives an undo and this add-on being disabled
#: or updated, as the divided dial does
DIVIDED_KEY = 'halcyon_beam_divided'
#: the same memory by session_uid, where a lamp takes no custom property
_DIVIDED = {}

#: what the console has been told since the last load (each line once)
_SAID = set()


# ------------------------------------------------------------ inspection


def is_stored(hs, name='area_power'):
    """True when the property has a value of its own in the file (the
    user chose it, or a sort wrote it); None when that cannot be asked
    (a stub without is_property_set)."""
    try:
        return bool(hs.is_property_set(name))
    except Exception:                                           # noqa: BLE001
        return None


def group_touched(group, skip=()):
    """True when any property of a Halcyon settings group has a stored
    value -- someone moved a Halcyon dial on that datablock."""
    try:
        props = group.bl_rna.properties
    except Exception:                                           # noqa: BLE001
        return False
    for p in props:
        name = p.identifier
        if name == 'rna_type' or name in skip:
            continue
        try:
            if group.is_property_set(name):
                return True
        except Exception:                                       # noqa: BLE001
            continue
    return False


def _local(idb):
    return getattr(idb, 'library', None) is None


def _uid(idb):
    uid = getattr(idb, 'session_uid', None)
    try:
        return None if uid is None else int(uid)
    except Exception:                                           # noqa: BLE001
        return None


def _stamped(scene):
    """True when a scene carries the stamp."""
    hs = getattr(scene, 'halcyon', None)
    try:
        return int(getattr(hs, 'light_units_version', 0) or 0) \
            >= UNITS_VERSION
    except Exception:                                           # noqa: BLE001
        return False


def beams_kept(scene):
    """True when a scene carries the mark of an older scene whose beams
    were kept: `beam_lamp_shafts` has a STORED value. On or off does not
    matter here -- the value is the render's switch for the kept Light
    Shafts, and switching those off does not put the scene's Beam
    Density back on the new unit."""
    hs = getattr(scene, 'halcyon', None)
    if hs is None:
        return False
    stored = is_stored(hs, MARK)
    if stored is None:
        return bool(getattr(hs, MARK, False))
    return stored


def file_keeps_beams(data):
    """True when a local scene carries the mark."""
    return any(_local(sc) and beams_kept(sc)
               for sc in getattr(data, 'scenes', ()))


def file_is_sorted(data):
    """True when a local scene carries the stamp."""
    return any(_local(sc) and _stamped(sc)
               for sc in getattr(data, 'scenes', ()))


def file_shows_halcyon(data):
    """True when the open file was worked on with Halcyon: a local scene
    renders with it, or carries a moved Halcyon render setting."""
    for sc in getattr(data, 'scenes', ()):
        if not _local(sc):
            continue
        if getattr(getattr(sc, 'render', None), 'engine', '') == ENGINE:
            return True
        hs = getattr(sc, 'halcyon', None)
        if hs is not None and group_touched(
                hs, skip=('light_units_version',)):
            return True
    return False


def _search(chunks, marks):
    """Which of `marks` occur in a stream of byte chunks (an overlap is
    carried across chunk borders)."""
    found = [False] * len(marks)
    keep = max(len(m) for m in marks) - 1
    tail = b''
    for chunk in chunks:
        buf = tail + chunk
        for i, m in enumerate(marks):
            if not found[i] and m in buf:
                found[i] = True
        if all(found):
            break
        tail = buf[-keep:] if keep > 0 else b''
    return found


def _chunks(fh, size=1 << 22):
    while True:
        b = fh.read(size)
        if not b:
            return
        yield b


def file_has(path, marks):
    """Which of the byte strings `marks` a .blend on disk contains, as a
    tuple of bools, or None when the file cannot be read. Plain, zstd
    (Blender 3.0+) and gzip (older) files; cached per (path, mtime,
    size, marks)."""
    marks = tuple(marks)
    try:
        st = os.stat(path)
        key = (path, st.st_mtime, st.st_size, marks)
    except OSError:
        return None
    hit = _MARKS.get(key)
    if hit is not None:
        return hit
    try:
        with open(path, 'rb') as fh:
            head = fh.read(4)
            fh.seek(0)
            if head[:2] == b'\x1f\x8b':
                import gzip
                with gzip.open(fh, 'rb') as gz:
                    found = _search(_chunks(gz), marks)
            elif head == b'\x28\xb5\x2f\xfd':
                import zstandard
                with zstandard.ZstdDecompressor().stream_reader(
                        fh, read_across_frames=True) as zr:
                    found = _search(_chunks(zr), marks)
            else:
                found = _search(_chunks(fh), marks)
    except Exception:                                           # noqa: BLE001
        return None
    out = tuple(bool(f) for f in found)
    if len(_MARKS) > 64:
        _MARKS.clear()
    _MARKS[key] = out
    return out


def file_marks(path):
    """(shows Halcyon, is sorted) for a .blend on disk, read from its
    bytes, or None when the file cannot be read."""
    return file_has(path, (_MARK_ENGINE, _MARK_STAMP))


def file_holds(path, code, name):
    """True when the .blend on disk holds a datablock of this kind and
    name (its ID name as the file stores it: the two-letter code, the
    name, a terminator); None when the file cannot be read."""
    try:
        mark = bytes(code) + str(name).encode('utf-8') + b'\x00'
    except Exception:                                           # noqa: BLE001
        return None
    hit = file_has(path, (mark,))
    return None if hit is None else hit[0]


def file_holds_lamp(path, name):
    """file_holds for a Light datablock."""
    return file_holds(path, b'LA', name)


def _abspath(fp, library=None):
    """A .blend path as the disk knows it. bpy.path.abspath reads
    bpy.data.filepath for a path relative to the open file ('//...'),
    and Blender swaps bpy.data for a stub while an add-on registers:
    there the open file's own path is taken from the real data."""
    try:
        return bpy.path.abspath(fp, library=library)
    except Exception:                                           # noqa: BLE001
        pass
    try:
        fp = str(fp or '')
        if not fp.startswith('//'):
            return fp
        if library is not None:
            base = _abspath(getattr(library, 'filepath', '') or '',
                            getattr(library, 'library', None))
        else:
            base = str(getattr(_data_now(), 'filepath', '') or '')
        return os.path.normpath(os.path.join(os.path.dirname(base), fp[2:]))
    except Exception:                                           # noqa: BLE001
        return fp


def keeps_bi(light, shows_halcyon, is_sorted):
    """The rule: does an Area lamp WITHOUT a stored value, last saved in
    a file that (shows Halcyon, is sorted), keep Blender Internal units?
    `is_sorted` None means the file could not be read: the lamp's own
    dials decide alone."""
    if is_sorted:
        return False
    if not HALCYON_FILES_ONLY and is_sorted is not None:
        return True
    if shows_halcyon:
        return True
    return group_touched(getattr(light, 'halcyon', None),
                         skip=('area_power',))


def _keep(light):
    """Write 'BI' onto one lamp and remember it for undo."""
    try:
        light.halcyon.area_power = 'BI'
    except Exception:                                           # noqa: BLE001
        return False
    uid = getattr(light, 'session_uid', None)
    if uid is not None:
        _KEPT_BI.add(int(uid))
    return True


def _unsorted_area(light):
    """An Area lamp whose units nobody has stored yet."""
    if getattr(light, 'type', '') != 'AREA':
        return False
    hs = getattr(light, 'halcyon', None)
    if hs is None or not hasattr(hs, 'area_power'):
        return False
    return is_stored(hs) is False


# ------------------------------------------------------------- the sorts


def _say(key, text):
    """Print a console line once between two loads."""
    if key in _SAID:
        return
    _SAID.add(key)
    print(text)


def stamp_scenes(data):
    for sc in getattr(data, 'scenes', ()):
        if not _local(sc):
            continue
        hs = getattr(sc, 'halcyon', None)
        try:
            if hs is not None and int(hs.light_units_version) \
                    < UNITS_VERSION:
                hs.light_units_version = UNITS_VERSION
        except Exception:                                       # noqa: BLE001
            pass


def _old_scenes(data, on_disk=None, only=None):
    """The local scenes a sort has still to judge: the unstamped ones.
    `on_disk` (the pending form) keeps those the file at that path
    holds, `only` those whose session_uid is in the set."""
    out = []
    for sc in getattr(data, 'scenes', ()):
        if not _local(sc) or getattr(sc, 'halcyon', None) is None \
                or _stamped(sc):
            continue
        if only is not None and _uid(sc) not in only:
            continue
        if on_disk is not None and not (on_disk and file_holds(
                on_disk, b'SC', getattr(sc, 'name', ''))):
            continue
        out.append(sc)
    return out


def _beam_lamp(light):
    """A lamp that draws a beam where beams are drawn: a Spot, Point or
    Area lamp with a Volumetric above zero."""
    if getattr(light, 'type', '') not in BEAM_KINDS:
        return False
    try:
        return float(getattr(light.halcyon, 'volumetric', 0.0) or 0.0) > 0.0
    except Exception:                                           # noqa: BLE001
        return False


def _beam_distance(light):
    """The Distance an Area lamp's beam reads: the panel's dial on
    Blender Internal units, the fixed one in watts (as exported)."""
    hs = light.halcyon
    if str(getattr(hs, 'area_power', 'BI') or 'BI') == 'WATTS':
        return _WATTS_DISTANCE
    return max(float(hs.decay_end), 1e-6)


def _divided_key(light):
    key = _uid(light)
    return ('object', id(light)) if key is None else key


def _was_divided(light):
    """The Volumetric a linked lamp was left with by _divide, or None."""
    try:
        return float(light[DIVIDED_KEY])
    except Exception:                                           # noqa: BLE001
        return _DIVIDED.get(_divided_key(light))


def _divide(light):
    """An Area lamp's Volumetric over 2 Distance^2: its beam reads
    Distance now, and the kept Beam Density carries the rest. True when
    the dial was written. A linked lamp is read from its library again
    at every load and reload, so the value it was left with is
    remembered on the lamp (DIVIDED_KEY): while it still holds that
    value it is not divided again."""
    try:
        hs = light.halcyon
        cur = float(hs.volumetric)
        linked = not _local(light)
        if linked and _was_divided(light) == cur:
            return False
        d = _beam_distance(light)
        hs.volumetric = cur / (2.0 * d * d)
        if linked:
            left = float(hs.volumetric)
            try:
                light[DIVIDED_KEY] = left
            except Exception:                                   # noqa: BLE001
                _DIVIDED[_divided_key(light)] = left
        return True
    except Exception:                                           # noqa: BLE001
        return False


def keep_beams(data, scenes=None, lamps=None, divide=None):
    """The beams of an older Halcyon file keep their brightness, and
    its beam lamps their Light Shafts.

    Returns the names of the scenes whose Beam Density was rescaled.
    `scenes` are the older scenes being sorted (default: the unstamped
    local scenes of `data`), `lamps` the lamps they may draw beams from
    (default: every lamp of `data`, linked ones included -- a linked
    beam lamp draws its beam like a local one).

    Nothing is touched unless one of those scenes draws beams (Render >
    Lighting > Volumetric Lights is on) and one of those lamps is a
    Spot, Point or Area lamp with a Volumetric above zero. A Sun or a
    hemi has no beam: a file that never drew one is left on the new
    unit, where the Volumetric slider's 0..4 is the working range.

    Then, for the scenes that draw beams, Beam Density is multiplied by
    BEAM_UNIT_GAIN, which is exact for every spot and point lamp. An
    Area lamp's beam reads its Distance now -- 2 D^2 on top of that --
    so the Volumetric of each LOCAL Area lamp in `divide` (default:
    `lamps`) is divided by it (these lamps are on Blender Internal
    units in such a file, where Distance is the dial the panel shows;
    the linked ones are sort_linked's, at every load). And every one of
    `scenes` takes the mark: the lamps are shared by the whole file, so
    a scene that has the switch off reads the divided dials too, and
    its Area lamps' Light Shafts need the value put back
    (core/render.shaft_sources)."""
    if scenes is None:
        scenes = _old_scenes(data)
    pool = getattr(data, 'lights', ()) if lamps is None else lamps
    beam = [la for la in pool if _beam_lamp(la)]
    if not beam:
        return []
    kept = []
    for sc in scenes:
        hs = getattr(sc, 'halcyon', None)
        try:
            if hs is None or not getattr(hs, 'spot_cones', False):
                continue
            hs.spot_cone_density = min(
                float(hs.spot_cone_density) * BEAM_UNIT_GAIN,
                BEAM_DENSITY_MAX)
            kept.append(str(getattr(sc, 'name', '')))
        except Exception:                                       # noqa: BLE001
            pass
    if not kept:
        return []
    for sc in scenes:
        try:
            setattr(sc.halcyon, MARK, True)
        except Exception:                                       # noqa: BLE001
            pass
    for la in (beam if divide is None else divide):
        if getattr(la, 'type', '') == 'AREA' and _local(la) \
                and _beam_lamp(la):
            _divide(la)
    return kept


def _report_beams(kept):
    if kept:
        names = sorted(kept)
        _say(('beams',) + tuple(names),
             f'[Halcyon] Beam Density rescaled by {BEAM_UNIT_GAIN:.2f} '
             'in ' + ', '.join(names[:12])
             + ('...' if len(names) > 12 else '')
             + ': the visible beam is on the lamp\'s own radiance '
             'scale now, and this file\'s beams keep their brightness. '
             'Its Spot, Point and Area lamps keep their Light Shafts '
             'beside the beam too (an Area lamp\'s Volumetric was '
             'divided by 2 Distance^2); Render > Lighting > Volumetric '
             'Lights > Shafts From Beam Lamps switches those off')


def _older_marks(path):
    """file_marks, or None for no path."""
    return file_marks(path) if path else None


def _older_file(path):
    """True when the .blend at `path` is an older Halcyon file: it
    shows Halcyon and carries no stamp."""
    marks = _older_marks(path)
    return marks is not None and bool(marks[0]) and not marks[1]


def _library_path(light):
    lib = getattr(light, 'library', None)
    return _abspath(getattr(lib, 'filepath', '') or '',
                    getattr(lib, 'library', None))


def _old_dial(light, path):
    """Does an Area lamp that comes from the .blend at `path` still
    carry the Volumetric of the old beam unit? An older Halcyon file
    (it shows Halcyon and was never sorted): yes. A sorted file divided
    its Area lamps' dials when it kept beams of its own, and stores the
    mark then: no. A sorted file without the mark never drew a beam, so
    a lamp on Blender Internal units in it is an older lamp with the
    dial it always had. A file with no stamp and no sign of Halcyon
    says nothing: the copy buffer is one (it holds no scene), and a
    lamp pasted inside a kept file was divided already."""
    marks = _older_marks(path)
    if marks is None:
        return False
    if not marks[1]:
        return bool(marks[0])
    kept = file_has(path, (_MARK_KEPT,))
    if kept is None or kept[0]:
        return False
    hs = getattr(light, 'halcyon', None)
    return bool(is_stored(hs)) \
        and str(getattr(hs, 'area_power', '') or '') == 'BI'


def sort_linked(data=None, units=True):
    """The linked half of a sort, run at every load and after every
    append or link: the lamps that come from a library are judged by
    THEIR file. Returns the names kept on Blender Internal units.

    An Area lamp without stored units keeps 'BI' when its library is an
    older Halcyon file. While a local scene carries the mark, an Area
    beam lamp whose library still holds the old unit's Volumetric has
    it divided by 2 Distance^2, as keep_beams divides the local ones."""
    data = bpy.data if data is None else data
    kept = []
    beams = file_keeps_beams(data)
    for la in getattr(data, 'lights', ()):
        if _local(la):
            continue
        if units and _unsorted_area(la):
            marks = file_marks(_library_path(la))
            halcyon, is_sorted = marks if marks is not None \
                else (False, None)
            if keeps_bi(la, halcyon, is_sorted) and _keep(la):
                kept.append(la.name)
        if beams and getattr(la, 'type', '') == 'AREA' and _beam_lamp(la) \
                and _old_dial(la, _library_path(la)):
            _divide(la)
    return kept


def sort_file(data=None, on_disk_only=False, scenes=None):
    """The load-time sort of the open file. Returns the names of the
    lamps kept on Blender Internal units.

    `on_disk_only` is the pending form (the add-on enabled over an open
    file on a build whose data could not be read at register): time has
    passed since, so a local lamp or scene is sorted only when the file
    on disk holds it -- anything else was made after the add-on came up
    and is new. `scenes` (session_uids) narrows the scenes whose beams
    are judged: the undo-time sort passes the ones the late sort
    found."""
    data = bpy.data if data is None else data
    kept = []
    own_sorted = file_is_sorted(data)
    own_halcyon = file_shows_halcyon(data)
    own_path = str(getattr(data, 'filepath', '') or '')
    for la in getattr(data, 'lights', ()):
        if not (_local(la) and _unsorted_area(la)):
            continue
        if on_disk_only and not (own_path and file_holds_lamp(
                own_path, la.name)):
            continue
        if keeps_bi(la, own_halcyon, own_sorted) and _keep(la):
            kept.append(la.name)
    kept += sort_linked(data)
    if own_halcyon and not own_sorted:
        # the beam's unit moved in the same round: an older Halcyon
        # file's beams keep their brightness (before the stamp below,
        # which is what makes this run once)
        lamps = None
        if on_disk_only:
            lamps = [la for la in getattr(data, 'lights', ())
                     if not _local(la) or (own_path and file_holds_lamp(
                         own_path, la.name))]
        _report_beams(keep_beams(
            data, _old_scenes(data, own_path if on_disk_only else None,
                              scenes), lamps))
        # the linked Area beam lamps of the scenes just marked
        sort_linked(data, units=False)
    stamp_scenes(data)
    return kept


def _item_path(item):
    libs = getattr(item, 'source_libraries', None)
    if libs is not None:
        try:
            for lib in libs:
                fp = getattr(lib, 'filepath', '') or ''
                if fp:
                    return fp
        except TypeError:
            pass
    lib = getattr(item, 'source_library', None)
    if lib is not None:
        return getattr(lib, 'filepath', '') or ''
    return ''


def _scene_lamps(scene):
    """The lamp datablocks a scene's objects use."""
    out = {}
    try:
        for ob in scene.objects:
            if getattr(ob, 'type', '') == 'LIGHT':
                la = getattr(ob, 'data', None)
                if la is not None:
                    out[id(la)] = la
    except Exception:                                           # noqa: BLE001
        pass
    return list(out.values())


def sort_import(items, data=None):
    """The append / link sort: what the import items brought, each
    judged by its source file. Returns the names of the Area lamps kept
    on 'BI'.

    * An Area lamp without stored units: 'BI' from an older Halcyon
      file.
    * A local SCENE that arrives unstamped from a file that was never
      sorted is an older scene: its beams are kept as an opened file's
      are (keep_beams over the scenes that arrived, with the lamps
      their objects use), and it takes the stamp -- before the next
      save would stamp it as it stands.
    * An appended beam lamp from such a file. A lamp of an older scene
      that arrived goes with that scene: its Area dial is divided when
      the scene's beams were kept. Any other lamp goes with the file it
      joins: where that has a kept scene, an Area lamp's Volumetric is
      divided for it like the ones that were there; where it has none,
      the lamp is named on the console with the factor its beam lost.
      An item Blender reused from an earlier append is not a new
      arrival."""
    data = bpy.data if data is None else data
    kept = []
    seen = set()
    scenes = []
    arrived = []
    for item in items or ():
        idb = getattr(item, 'id', None)
        if idb is None:
            continue
        fp = _item_path(item)
        path = _abspath(fp) if fp else ''
        if getattr(item, 'id_type', '') == 'SCENE':
            marks = file_marks(path) if path else None
            if _local(idb) and getattr(idb, 'halcyon', None) is not None \
                    and not _stamped(idb) \
                    and (marks is None or not marks[1]):
                scenes.append(idb)
            continue
        la = idb
        if getattr(item, 'id_type', '') == 'OBJECT' or (
                getattr(idb, 'type', '') == 'LIGHT'
                and hasattr(idb, 'data')):
            la = getattr(idb, 'data', None)
        if la is None or id(la) in seen:
            continue
        seen.add(id(la))
        if _unsorted_area(la):
            marks = file_marks(path) if path else None
            halcyon, is_sorted = marks if marks is not None \
                else (False, None)
            if keeps_bi(la, halcyon, is_sorted) and _keep(la):
                kept.append(la.name)
        if _local(la) and _beam_lamp(la) and str(getattr(
                item, 'append_action', '') or '') != 'REUSE_LOCAL':
            arrived.append((la, path))
    own = {}
    beams = []
    if scenes:
        for sc in scenes:
            for la in _scene_lamps(sc):
                own[id(la)] = la
        beams = keep_beams(data, scenes, list(own.values()), divide=())
        _report_beams(beams)
        for sc in scenes:
            try:
                sc.halcyon.light_units_version = UNITS_VERSION
            except Exception:                                   # noqa: BLE001
                pass
    if arrived:
        joins = file_keeps_beams(data)
        lone = []
        for la, path in arrived:
            # a lamp of an older scene that arrived goes with that
            # scene (divided when its beams were kept, left when it
            # never drew one); any other lamp with the file it joins
            with_scene = id(la) in own
            if beams if with_scene else joins:
                if getattr(la, 'type', '') == 'AREA' and _old_dial(la, path):
                    _divide(la)
            elif not with_scene and _older_file(path):
                lone.append(la.name)
        if lone:
            lone.sort()
            _say(('lone',) + tuple(lone),
                 '[Halcyon] ' + ', '.join(lone[:12])
                 + ('...' if len(lone) > 12 else '')
                 + ': appended from a file made before the visible '
                 'beam\'s unit changed. The same Volumetric drew a '
                 f'beam {BEAM_UNIT_GAIN:.2f} times as bright there '
                 f'(an Area lamp\'s {BEAM_UNIT_GAIN:.2f} / (2 Distance^2) '
                 'times): multiply Render > Lighting > Volumetric '
                 'Lights > Beam Density by that to see the beam it had')
    return kept


# -------------------------------------------------------------- handlers


def _readable(data):
    return hasattr(data, 'lights') and hasattr(data, 'scenes')


def _data_ready():
    """False while Blender restricts bpy.data (an add-on registering)."""
    return _readable(getattr(bpy, 'data', None))


def _data_now():
    """The open file's data, also while an add-on registers: bpy.data,
    or the real one behind Blender's restricted context. None when
    neither can be read."""
    data = getattr(bpy, 'data', None)
    if _readable(data):
        return data
    data = getattr(getattr(bpy, 'context', None), '_real_data', None)
    return data if _readable(data) else None


def _report(kept):
    """Name the lamps kept on Blender Internal units, each once between
    two loads (a linked lamp is kept again by every later sweep)."""
    new = sorted(n for n in set(kept) if ('bi', n) not in _SAID)
    if new:
        _SAID.update(('bi', n) for n in new)
        print(f'[Halcyon] {len(new)} Area lamp(s) from before Power Units '
              'keep their Blender Internal power units: '
              + ', '.join(new[:12])
              + ('...' if len(new) > 12 else ''))


def _forget():
    """Drop what was remembered about the file that was open."""
    _PENDING[0] = False
    _KEPT_BI.clear()
    _TRIED.clear()
    _LATE_SCENES.clear()
    _LATE_ON_DISK[0] = False
    _DIVIDED.clear()
    _SAID.clear()


@persistent
def _on_load(*_args):
    """load_post: sort the file that just opened."""
    try:
        _forget()
        _report(sort_file())
    except Exception:                                           # noqa: BLE001
        import traceback
        traceback.print_exc()


def _late_sort(data, on_disk_only=False):
    """The sort of a file that was open before the add-on came up. Its
    writes are outside the undo stack, so the scenes it finds unsorted
    are remembered: an undo that hands one of them back unstamped has
    restored the state from before this sort (_on_undo)."""
    own_path = str(getattr(data, 'filepath', '') or '')
    for sc in _old_scenes(data, own_path if on_disk_only else None):
        uid = _uid(sc)
        if uid is not None:
            _LATE_SCENES.add(uid)
    _LATE_ON_DISK[0] = bool(on_disk_only)
    _report(sort_file(data, on_disk_only=on_disk_only))


@persistent
def _sort_pending(*_args):
    """The sort of a file that was already open when the add-on was
    enabled: from the timer register leaves, from render_init or from
    save_pre. Runs once; returns None, which also ends the timer."""
    try:
        if _PENDING[0] and _data_ready():
            _PENDING[0] = False
            _late_sort(bpy.data, on_disk_only=True)
    except Exception:                                           # noqa: BLE001
        import traceback
        traceback.print_exc()
    return None


@persistent
def _on_import(*args):
    """blend_import_post: sort what an append or a link brought -- the
    import items, then every linked lamp (the lamps inside a linked
    collection or scene are indirect datablocks no item names)."""
    try:
        ctx = args[0] if args else None
        if ctx is None:
            return
        stage = getattr(ctx, 'process_stage', 'DONE')
        if stage not in (None, '', 'DONE'):
            return
        kept = sort_import(getattr(ctx, 'import_items', None))
        if _data_ready():
            kept += sort_linked()
        _report(kept)
    except Exception:                                           # noqa: BLE001
        import traceback
        traceback.print_exc()


@persistent
def _on_undo(*_args):
    """undo_post / redo_post: what this session wrote outside the undo
    stack is written again where a restored state dropped it. A scene
    the late sort found unsorted that is unstamped once more means the
    state is from before the add-on came up: it is sorted again (Beam
    Density, the Area dials, the mark, the stamp), which is exact on
    such a state. Then every 'BI' this session wrote."""
    try:
        _TRIED.clear()
        if _LATE_SCENES and any(
                _local(sc) and _uid(sc) in _LATE_SCENES and not _stamped(sc)
                for sc in bpy.data.scenes):
            _report(sort_file(on_disk_only=_LATE_ON_DISK[0],
                              scenes=_LATE_SCENES))
        if not _KEPT_BI:
            return
        for la in bpy.data.lights:
            uid = getattr(la, 'session_uid', None)
            if uid is not None and int(uid) in _KEPT_BI \
                    and _unsorted_area(la):
                la.halcyon.area_power = 'BI'
    except Exception:                                           # noqa: BLE001
        pass


@persistent
def _on_depsgraph(scene=None, depsgraph=None):
    """depsgraph_update_post: a local Area lamp that turns up in a
    viewport update without a stored value was made (or switched to
    Area) in this session, so it stores the units it is using. Lamps
    only: the render's own depsgraph, a running render and a pending
    sort are left alone, and a refused write is tried three times."""
    try:
        if _PENDING[0] or depsgraph is None:
            return
        if getattr(depsgraph, 'mode', 'VIEWPORT') != 'VIEWPORT':
            return
        if not depsgraph.id_type_updated('LIGHT'):
            return
        try:
            if bpy.app.is_job_running('RENDER'):
                return
        except Exception:                                       # noqa: BLE001
            pass
        for u in depsgraph.updates:
            la = getattr(u.id, 'original', u.id)
            if not (_local(la) and _unsorted_area(la)):
                continue
            uid = int(getattr(la, 'session_uid', 0) or 0)
            if _TRIED.get(uid, 0) >= 3:
                continue
            _TRIED[uid] = _TRIED.get(uid, 0) + 1
            try:
                # a lamp this session sorted onto the old law that an
                # undo brought back without its value keeps that law,
                # whichever of this handler and undo_post runs first
                la.halcyon.area_power = 'BI' if uid in _KEPT_BI \
                    else la.halcyon.area_power
            except Exception:                                   # noqa: BLE001
                continue
    except Exception:                                           # noqa: BLE001
        pass


@persistent
def _on_save(*_args):
    """save_pre: the file being written says what its lamps are -- each
    local Area lamp stores the units it is using, every scene the
    stamp. A sort that is still pending runs first: the stamp would
    close the file to it."""
    try:
        if _PENDING[0]:
            _sort_pending()
        for la in bpy.data.lights:
            try:
                if _local(la) and _unsorted_area(la):
                    la.halcyon.area_power = la.halcyon.area_power
            except Exception:                                   # noqa: BLE001
                continue
        stamp_scenes(bpy.data)
    except Exception:                                           # noqa: BLE001
        pass


_HOOKS = (('load_post', _on_load), ('blend_import_post', _on_import),
          ('undo_post', _on_undo), ('redo_post', _on_undo),
          ('save_pre', _on_save), ('render_init', _sort_pending),
          ('depsgraph_update_post', _on_depsgraph))


def register():
    h = getattr(getattr(bpy, 'app', None), 'handlers', None)
    for name, fn in _HOOKS:
        lst = getattr(h, name, None)
        if isinstance(lst, list) and fn not in lst:
            lst.append(fn)
    # the already-open file too: the lamps and scenes that exist now
    # are from before (the add-on enabled or updated mid-session; at
    # start-up the file is not loaded yet and its load_post follows)
    data = _data_now()
    if data is not None:
        try:
            _late_sort(data)
        except Exception:                                       # noqa: BLE001
            pass
        return
    _PENDING[0] = True
    try:
        bpy.app.timers.register(_sort_pending, first_interval=0.0)
    except Exception:                                           # noqa: BLE001
        pass


def unregister():
    h = getattr(getattr(bpy, 'app', None), 'handlers', None)
    for name, fn in _HOOKS:
        lst = getattr(h, name, None)
        if isinstance(lst, list):
            while fn in lst:
                lst.remove(fn)
    try:
        if bpy.app.timers.is_registered(_sort_pending):
            bpy.app.timers.unregister(_sort_pending)
    except Exception:                                           # noqa: BLE001
        pass
    # what was remembered about the open file stays true while it is
    # open: the add-on enabled again in the same session finds its late
    # scenes and the lamps it kept (a load forgets them)
    _PENDING[0] = False
    _TRIED.clear()
    _MARKS.clear()
