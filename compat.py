"""Thin shims over the parts of the Blender API that have moved recently.

Written so that a rename in a future 5.x point release degrades to a warning
rather than a stack trace at registration time.
"""

import threading

import bpy

VERSION = bpy.app.version


def at_least(*ver):
    return VERSION >= tuple(ver)


# ------------------------------------------------------------------- meshes


def loop_triangles(mesh):
    """Ensure and return the triangulated loops.

    `calc_loop_triangles` went away in 4.1 and the cache is built on access
    now, so its absence is expected. Anything else it may raise -- a mesh that
    is temporary, or read-only, or owned by the depsgraph rather than by us --
    is equally not fatal, because the property below is what we actually want.
    """
    try:
        mesh.calc_loop_triangles()
    except Exception:                                           # noqa: BLE001
        pass
    return mesh.loop_triangles


def ensure_normals(mesh):
    """Split (corner) normals, across the 4.1 API break.

    `calc_normals_split` was removed in 4.1; `corner_normals` is the modern
    accessor and is computed automatically.
    """
    for name in ('calc_normals_split', 'calc_normals'):
        fn = getattr(mesh, name, None)
        if fn is not None:
            try:
                fn()
            except Exception:                                   # noqa: BLE001
                pass
    return getattr(mesh, 'corner_normals', None)


def corner_normal_array(mesh, count):
    import numpy as np
    cn = getattr(mesh, 'corner_normals', None)
    out = np.zeros(count * 3, dtype=np.float32)
    if cn is not None and len(cn):
        try:
            cn.foreach_get('vector', out)
            return out.reshape(-1, 3)
        except Exception:                                       # noqa: BLE001
            pass
    loops = mesh.loops
    try:
        loops.foreach_get('normal', out)
        return out.reshape(-1, 3)
    except Exception:                                           # noqa: BLE001
        return None


def uv_layers(mesh):
    return getattr(mesh, 'uv_layers', None) or []


def color_layers(mesh):
    """Colour attributes, whatever they are called in this build."""
    for attr in ('color_attributes', 'vertex_colors'):
        layers = getattr(mesh, attr, None)
        if layers:
            return layers
    return []


def _edge_attr_bools(mesh, name, count):
    """A boolean edge attribute by name, or None. 4.x moved several
    edge flags (freestyle marks above all) into generic attributes."""
    import numpy as np
    try:
        attrs = getattr(mesh, 'attributes', None)
        a = attrs.get(name) if attrs is not None else None
        if a is None or getattr(a, 'domain', '') != 'EDGE':
            return None
        out = np.zeros(count, bool)
        a.data.foreach_get('value', out)
        return out
    except Exception:                                           # noqa: BLE001
        return None


def edge_ink_arrays(mesh):
    """R220: the artist's marked edges, as (indices (E,2) int32,
    flags (E,) uint8) -- or None when nothing is marked.

    Flag bits: 1 = UV seam, 2 = marked sharp, 4 = creased (> 0),
    8 = Freestyle edge mark. Each source is read down whichever road
    this Blender offers -- edge booleans, or the attribute the flag
    moved into -- and a mesh with no marks costs one boolean sweep and
    returns None, so unmarked scenes pay nothing.
    """
    import numpy as np
    edges = getattr(mesh, 'edges', None)
    n = len(edges) if edges is not None else 0
    if not n:
        return None
    flags = np.zeros(n, np.uint8)
    try:
        b = np.zeros(n, bool)
        edges.foreach_get('use_seam', b)
        flags |= b.astype(np.uint8) * 1
    except Exception:                                           # noqa: BLE001
        pass
    try:
        b = np.zeros(n, bool)
        edges.foreach_get('use_edge_sharp', b)
        flags |= b.astype(np.uint8) * 2
    except Exception:                                           # noqa: BLE001
        pass
    crease = None
    try:
        attrs = getattr(mesh, 'attributes', None)
        a = attrs.get('crease_edge') if attrs is not None else None
        if a is not None and getattr(a, 'domain', '') == 'EDGE':
            crease = np.zeros(n, np.float32)
            a.data.foreach_get('value', crease)
    except Exception:                                           # noqa: BLE001
        crease = None
    if crease is None:
        try:
            cl = getattr(mesh, 'edge_creases', None)
            if cl:
                crease = np.zeros(n, np.float32)
                cl[0].data.foreach_get('value', crease)
        except Exception:                                       # noqa: BLE001
            crease = None
    if crease is not None:
        flags |= (crease > 1e-6).astype(np.uint8) * 4
    fs = _edge_attr_bools(mesh, 'freestyle_edge', n)
    if fs is None:
        try:
            b = np.zeros(n, bool)
            edges.foreach_get('use_freestyle_mark', b)
            fs = b
        except Exception:                                       # noqa: BLE001
            fs = None
    if fs is not None:
        flags |= fs.astype(np.uint8) * 8
    if not flags.any():
        return None
    idx = np.empty(n * 2, np.int32)
    edges.foreach_get('vertices', idx)
    keep = flags != 0
    return idx.reshape(-1, 2)[keep], flags[keep]


# ------------------------------------------------------------------ objects


# object types that carry surfaces we can turn into triangles
GEOMETRY_TYPES = frozenset({'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'})

# object types that plainly have geometry in them but that we cannot convert.
# Naming them is the difference between "unsupported, and here is what it was"
# and an object that silently is not in the picture.
UNCONVERTIBLE_TYPES = frozenset({'GPENCIL', 'GREASEPENCIL', 'CURVES',
                                 'POINTCLOUD', 'VOLUME'})

# types that convert by *building* a mesh rather than by handing over one the
# depsgraph already made. These are the ones the lifetime rules below exist
# for: a mesh object gives back geometry that outlives the call, whereas a
# text, curve, surface or metaball gives back a temporary that the next
# `to_mesh()` on the same object -- or any `to_mesh_clear()` -- destroys.
ALLOCATING_TYPES = frozenset({'CURVE', 'SURFACE', 'FONT', 'META'})


def uses_nodes(datablock):
    """`use_nodes` without the 6.0 deprecation flood.

    Blender 5.2 deprecates Material.use_nodes and World.use_nodes ahead of
    their 6.0 removal, and warns on EVERY read -- ten materials times every
    export made the console unreadable and buried real errors. The
    semantics still matter in 5.x (a legacy material with the toggle off
    renders from its flat settings), so the value is read, with only the
    deprecation warning suppressed. When the attribute finally goes,
    absent means True -- which is exactly what its removal will mean.
    """
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        return bool(getattr(datablock, 'use_nodes', True))


def link_name(ob):
    """The name light linking matches an object by: Blender's name_full
    of the ORIGINAL datablock ('Rock [props.blend]' for an object linked
    from a library, the plain name for a local one), so a library object
    does not answer for a local object that shares its name (R254)."""
    try:
        orig = getattr(ob, 'original', None) or ob
        return str(getattr(orig, 'name_full', None) or orig.name)
    except Exception:                                           # noqa: BLE001
        return str(getattr(ob, 'name', '') or '')


def instancer_name(inst):
    """The link name of the object that generated a depsgraph instance:
    the empty of a collection instance, the object carrying a
    geometry-nodes or particle instancer, the parent of a vertex / face
    instance -- for a nested instance the outermost one, the object that
    stands in the scene. '' for a real object (R254: light linking
    resolves a linked instancer to everything it instances)."""
    try:
        if not getattr(inst, 'is_instance', False):
            return ''
        par = getattr(inst, 'parent', None)
        return link_name(par) if par is not None else ''
    except Exception:                                           # noqa: BLE001
        return ''


#: R254: instancer_name() of the item evaluated_meshes yielded LAST (''
#: for a real object). The generator writes it just before each yield
#: and its one caller (export.export_scene) reads it while it stands on
#: that item; nothing else may iterate the generator in between.
LAST_INSTANCER = ['']


def enable_nodes(datablock):
    """Turn node mode on where the attribute still exists, silently.

    In 6.0 the attribute disappears because nodes become the only mode --
    at which point this is correctly a no-op.
    """
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        if hasattr(datablock, 'use_nodes') and not datablock.use_nodes:
            datablock.use_nodes = True


#: object type -> the SpaceView3D switch of the viewport's Object Types
#: Visibility popover that hides it
_VIEW_TYPE_SWITCH = {
    'MESH': 'show_object_viewport_mesh', 'CURVE': 'show_object_viewport_curve',
    'SURFACE': 'show_object_viewport_surf', 'META': 'show_object_viewport_meta',
    'FONT': 'show_object_viewport_font',
    'CURVES': 'show_object_viewport_curves',
    'POINTCLOUD': 'show_object_viewport_pointcloud',
    'VOLUME': 'show_object_viewport_volume',
    'GREASEPENCIL': 'show_object_viewport_grease_pencil',
    'GPENCIL': 'show_object_viewport_grease_pencil',
    'ARMATURE': 'show_object_viewport_armature',
    'LATTICE': 'show_object_viewport_lattice',
    'EMPTY': 'show_object_viewport_empty',
    'LIGHT': 'show_object_viewport_light',
    'LIGHT_PROBE': 'show_object_viewport_light_probe',
    'CAMERA': 'show_object_viewport_camera',
    'SPEAKER': 'show_object_viewport_speaker'}


def view_type_shown(space, kind):
    """The viewport's own switch for objects of type `kind` (True when
    the space has none)."""
    name = _VIEW_TYPE_SWITCH.get(str(kind))
    return True if name is None else bool(getattr(space, name, True))


def view_type_switches(space):
    """Every such switch of `space`, for a fingerprint."""
    return tuple(bool(getattr(space, name, True))
                 for name in sorted(set(_VIEW_TYPE_SWITCH.values())))


def in_view(inst, space):
    """False when the viewport `space` (a SpaceView3D) does not show this
    depsgraph instance; True with no space.

    R254: a viewport depsgraph instance's show_self stays True when the
    object's collection is hidden with the outliner's eye, when Local
    View leaves the object out, when a local collection or the viewport's
    object-type filter hides it. What changes is the per-viewport test
    Blender's own engines make (BKE_object_is_visible_in_viewport, here
    Object.visible_in_viewport_get).

    An INSTANCE follows its instancer, not its source: Blender hands its
    engines a copy of the instanced object that carries the instancer's
    visibility, so a library collection kept in the scene with its eye
    closed still shows through the Empty that instances it. Python sees
    the source's own answer on `inst.object` (measured in 5.2.2: False for
    such an instance), so the instancer (`inst.parent`) is asked instead,
    and the viewport's type switch is read for the instanced object's own
    type. An instancer hidden only by the switch of ITS type (Empties
    filtered out) still shows its instances, as in Blender. An object that
    cannot answer is shown."""
    if space is None:
        return True
    try:
        ob = inst.object
        if not getattr(inst, 'is_instance', False):
            return bool(ob.visible_in_viewport_get(space))
        if not view_type_shown(space, getattr(ob, 'type', '')):
            return False
        parent = getattr(inst, 'parent', None)
        if parent is None or parent.visible_in_viewport_get(space):
            return True
        return not view_type_shown(space, getattr(parent, 'type', ''))
    except Exception:                                           # noqa: BLE001
        return True


def evaluated_meshes(depsgraph, skip=None, space=None):
    """Yield (object, evaluated mesh, matrix, is_temporary), one at a time.

    `space`: the rendered viewport's SpaceView3D, or None (in_view).

    `skip(original, matrix)` -> True short-circuits an object BEFORE its
    depsgraph evaluation: the caller gets (original, None, matrix,
    False) and serves the geometry from its own cache (R171's export
    cache). The whole point is skipping `evaluated_get` + `to_mesh` --
    the measured cost of an unchanged 171-object export.

    THREE Blender rules govern this, and breaking any of them is a hard
    crash rather than an exception:

    * The instance iterator must not be live while `to_mesh()` runs, because
      converting allocates depsgraph-owned data and can invalidate it under
      us. So the instance list is snapshotted first.
    * NOTHING reached through a DepsgraphObjectInstance may outlive the
      iteration step -- not even the EVALUATED Object it points at. The
      old snapshot kept those evaluated pointers and called `to_mesh()`
      on them afterwards; the first conversion that allocates (a curve,
      a text) can reallocate evaluated storage and dangle the pointers
      held for every LATER item. It survived for months because a
      dangling pointer usually still reads intact memory -- until a
      render worker and a shadow-map pool churned the allocator hard
      enough to recycle the block, which is why the field crash landed
      only "while the renderer is actually running". The faulthandler
      log named this exact line. The snapshot therefore keeps each
      instance's ORIGINAL object -- a stable, bmain-owned ID -- and
      re-resolves the evaluated object through `evaluated_get()` at use
      time, so every `to_mesh()` runs on a pointer the CURRENT
      depsgraph just handed out.
    * A mesh from `to_mesh()` belongs to the object, not to the caller. The
      next `to_mesh()` on that same object frees it, and so does
      `to_mesh_clear()`. Converting every object up front and reading them
      afterwards -- which is what a `list()` around this generator does --
      therefore reads freed memory the moment one object appears twice, which
      is exactly what an instanced text or curve is.

    So each mesh is freed here, on the way to the next object, and the caller
    must consume this lazily and must not free anything itself. A mesh object
    survived the old ordering by luck: it hands back geometry the depsgraph
    already owns, so nothing was ever actually freed. Text, curves, surfaces
    and metaballs are the ones that allocate, and they are the ones it broke.

    R254: who generated the item (instancer_name: the empty of a
    collection instance, a geometry-nodes or particle instancer; '' for
    a real object) is left in LAST_INSTANCER[0] before each yield, for
    light linking by instancer.
    """
    try:
        instances = []
        for i in depsgraph.object_instances:
            ob = i.object
            if ob is None or not i.show_self:
                continue
            if ob.type not in GEOMETRY_TYPES:
                continue
            if not in_view(i, space):
                continue
            # .original is the bmain-owned datablock: the ONE reference
            # that stays valid after this iteration step ends
            orig = getattr(ob, 'original', None) or ob
            # R254: who instances it, as a plain string (nothing reached
            # through the instance outlives this step)
            instances.append((orig, i.matrix_world.copy(),
                              instancer_name(i)))
    except Exception:                                           # noqa: BLE001
        return
    live = None
    try:
        for orig, matrix_world, par in instances:
            if live is not None:
                free_mesh(live)
                live = None
            if skip is not None:
                try:
                    if skip(orig, matrix_world):
                        LAST_INSTANCER[0] = par
                        yield orig, None, matrix_world, False
                        continue
                except Exception:                               # noqa: BLE001
                    pass
            try:
                getter = getattr(orig, 'evaluated_get', None)
                ev = getter(depsgraph) if getter is not None else orig
                me = ev.to_mesh()
            except Exception:                                   # noqa: BLE001
                continue
            if me is None:
                continue
            live = ev
            LAST_INSTANCER[0] = par
            yield ev, me, matrix_world, True
    finally:
        # runs on exhaustion, on an early break, and on close()
        if live is not None:
            free_mesh(live)


def unconvertible(depsgraph, space=None):
    """Names and types of visible objects we had to leave out."""
    out = []
    try:
        seen = set()
        for i in depsgraph.object_instances:
            ob = i.object
            if ob is None or not i.show_self:
                continue
            if not in_view(i, space):
                continue
            if ob.type in UNCONVERTIBLE_TYPES and ob.name not in seen:
                seen.add(ob.name)
                out.append((ob.name, ob.type))
    except Exception:                                           # noqa: BLE001
        pass
    return out


def free_mesh(ob):
    try:
        ob.to_mesh_clear()
    except Exception:                                           # noqa: BLE001
        pass


# ------------------------------------------------------------------ images


_PIXEL_CACHE = {}
_PIXEL_ORDER = []                # least recently used first
_PIXEL_LIMIT = 24                # images kept whatever their size ...
#: R255 (review): ... and as many more as fit in this many bytes. The
#: cache was a 24-entry queue that a hit did not touch, so a scene of 25
#: images or more had every one of them evicted before its next read:
#: EVERY export read every image out of Blender again and handed the
#: texture cache downstream (which keys on the array) a new array, so
#: every edit and every animation frame also prepared every texture
#: again. Forty 1024-pixel images are 640 MB of float pixels; a retro
#: scene's hundred 256-pixel ones are 100 MB.
#: R255 (second review): the budget never costs the scene in hand an
#: image. It was enforced at every insert, on the least recently read
#: image -- and an export reads its images in the same order every
#: time, so that image was always the one it was about to ask for next:
#: a scene one image past the budget (49 images of 1024 pixels; 13 of
#: 2048 among 25) read every image again on every export, the very
#: thing the cache is for, while holding 768 MB of them. Now nothing
#: leaves during an export, and the bound is applied where the next one
#: begins (image_export_begins): what the export that just ended read
#: stays, whatever its size -- the exported scene holds those very
#: arrays, so dropping them would free nothing -- and of the rest the
#: least recently read leave until the whole fits the budget.
#: R255 (third review): "the export that just ended" is not always the
#: scene in hand's (a material thumbnail is an export too), so the
#: reason is a rule of its own now -- an array a live scene still holds
#: stays, however many exports ago it was read -- and the window is two
#: exports, not one (_pixel_trim)
_PIXEL_BYTES = 768 << 20
#: how many exports back a read spares an image from the bound
_PIXEL_SPARED = 2
#: R255 (second review): cache key -> the export that read it last, and
#: the export in hand (a count of image_export_begins calls)
_PIXEL_READ = {}
_PIXEL_EXPORT = [0]
#: R255 (second review): one export at a time edits the three tables
#: above. Exports overlap by design (the viewport's on the main thread,
#: an F12's and a thumbnail's on their job threads); the lock is round
#: the bookkeeping only, never round the read out of Blender
_PIXEL_LOCK = threading.Lock()
#: what the bookkeeping has already said it could not do (once each)
_PIXEL_SAID = set()


def clear_image_cache():
    with _PIXEL_LOCK:
        _PIXEL_CACHE.clear()
        _PIXEL_ORDER.clear()
        _PIXEL_READ.clear()


def image_export_begins():
    """An export of a scene starts here (export.export_scene calls it
    before its first image): the bound of the pixel cache is applied
    between exports, never during one -- see _PIXEL_BYTES."""
    with _PIXEL_LOCK:
        _PIXEL_EXPORT[0] += 1
        _pixel_trim()


def _pixel_trim():
    """(under _PIXEL_LOCK) Drop the least recently read images that
    neither of the last two exports read and that nobody else holds,
    until what is held fits _PIXEL_BYTES or no more than _PIXEL_LIMIT
    images are left.

    R255 (third review). "Never costs the scene in hand an image" was
    true of one scene exported back to back, and of nothing else: every
    export counts as "the export that just ended", a material
    thumbnail's among them, so after a thumbnail the viewport's own
    images -- read one export earlier -- were open to the bound. A
    scene of 49 images of 1024 pixels (784 MB against 768) read two of
    them out of Blender again after every thumbnail: two new arrays,
    and two textures prepared again downstream. Two rules now, the
    second review's reason and a wider window:

    - the reason given for sparing an export's images was that its
      scene holds those very arrays, so that dropping them frees
      nothing. That is asked of the arrays themselves: one that somebody
      outside this cache still holds -- a viewport's scene, however
      many exports ago it was read and whatever came between -- stays.
      The texture cache's own textures are not somebody
      (render.texture_cache_refs has the why);
    - an export whose scene nobody keeps (an F12, a script's) has no
      holder to ask, so what the last TWO exports read stays: one other
      export between two of a scene costs it nothing.

    What neither rule spares is bound as before; where the interpreter
    cannot count references the second rule stands alone."""
    if len(_PIXEL_ORDER) <= _PIXEL_LIMIT:
        return
    held = sum(int(getattr(v, 'nbytes', 0)) for v in _PIXEL_CACHE.values())
    if held <= _PIXEL_BYTES:
        return
    recent = _PIXEL_EXPORT[0] - _PIXEL_SPARED
    held_elsewhere = _pixel_holders()
    for k in list(_PIXEL_ORDER):
        if len(_PIXEL_ORDER) <= _PIXEL_LIMIT or held <= _PIXEL_BYTES:
            break
        if _PIXEL_READ.get(k, 0) >= recent or held_elsewhere(k):
            continue
        gone = _PIXEL_CACHE.pop(k, None)
        _PIXEL_ORDER.remove(k)
        _PIXEL_READ.pop(k, None)
        held -= int(getattr(gone, 'nbytes', 0))


def _pixel_holders():
    """(under _PIXEL_LOCK) A function that says whether anybody but this
    cache holds the array cached under a key. It answers False where
    that cannot be told (no reference count on this interpreter, no
    answer from the texture cache): the bound then is what it was."""
    try:
        from .core import mathx
        from .core import render
        textures = render.texture_cache_refs()
    except Exception:                                           # noqa: BLE001
        return lambda _key: False

    def held_elsewhere(key):
        array = _PIXEL_CACHE.get(key)
        if array is None:
            return False
        # beside this one name for it: the cache's own entry, what the
        # texture cache's own textures hold -- and anybody else
        n = mathx.refs_beside_the_callers(array)
        return n is not None and n - 1 - textures.get(id(array), 0) > 0
    return held_elsewhere


def _file_stamp(image):
    """(st_mtime_ns, st_size) of the file an unpacked FILE image reads,
    or None (packed, generated, a path that is not one file).

    R254: the stamp is what moves when the file is rewritten on disk and
    Reload is pressed; nothing else on the Image does. Nanoseconds and
    the size, so a rewrite within the same second is seen."""
    try:
        if str(getattr(image, 'source', '')) != 'FILE' or \
                getattr(image, 'packed_file', None) is not None:
            return None
        raw = getattr(image, 'filepath_raw', '') or ''
        if not raw:
            return None
        import os
        path = bpy.path.abspath(raw, library=getattr(image, 'library', None))
        st = os.stat(path)
        return (int(st.st_mtime_ns), int(st.st_size))
    except Exception:                                           # noqa: BLE001
        return None


def _packed_stamp(image):
    """('packed', the size in bytes of each of the image's packed files)
    for an image that holds its file inside the .blend, else None.

    R255 (third review). What moves when a packed image is painted and
    saved: Blender packs the edited buffer again, and the new file is
    another length (a PNG of other pixels compresses to other bytes).
    Two attribute reads an image, never the bytes -- `packed_file.data`
    would copy the whole file on every export. It is what the file
    stamp is to a file on disk, and as blind where that is: a save that
    leaves every packed size where it was (an uncompressed format)
    looks unchanged. Asked for defensively: a packed file that tells no
    size is a size of None, and a stand-in image has none of this."""
    try:
        one = getattr(image, 'packed_file', None)
        if one is None:
            return None
        files = [getattr(f, 'packed_file', None)
                 for f in (getattr(image, 'packed_files', None) or ())]
        sizes = []
        for f in (files or [one]):
            size = getattr(f, 'size', None)
            sizes.append(None if size is None else int(size))
        return ('packed',) + tuple(sizes)
    except Exception:                                           # noqa: BLE001
        return ('packed',)


def _pixel_made_of(image, src):
    """What decides an image's pixels besides its file, for the cache
    key: the alpha mode, and for a Generated image its recipe.

    R255 (second review). Changing a Generated image's type or colour
    makes Blender free the buffer and build it again; nothing was
    painted, so the image is not dirty, and it has no file whose stamp
    could move. The alpha mode decides how a file's alpha is read into
    the float buffer (straight, premultiplied, channel packed, none) and
    moves no other field either. While the cache was a queue of 24, a
    scene of 25 images or more read the truth on every export all the
    same; the cache that keeps them served the first read for the rest
    of the session. Every attribute is asked for defensively: a stand-in
    image has none of them.

    R255 (third review): and for a PACKED image, what its packed file
    gives without the pixels being read (_packed_stamp). Such an image
    has no file stamp, so painted and saved between two exports -- no
    export saw it dirty -- it kept every field of the key and was
    served as first read (0.25 where the image held 0.75, at any number
    of images). An image that is not packed is keyed as it was."""
    alpha = str(getattr(image, 'alpha_mode', '') or '')
    packed = _packed_stamp(image)
    if packed is not None:
        alpha = (alpha, packed)
    if src != 'GENERATED':
        return alpha
    color = getattr(image, 'generated_color', None)
    try:
        color = None if color is None else tuple(float(c) for c in color)
    except Exception:                                           # noqa: BLE001
        color = None
    return (alpha, str(getattr(image, 'generated_type', '') or ''), color,
            bool(getattr(image, 'use_generated_float', False)))


def _pixel_forget(name, keep=None):
    """(under _PIXEL_LOCK) Drop every cached generation of the image
    `name` but `keep`."""
    for k in [k for k in _PIXEL_CACHE if k[0] == name and k != keep]:
        _PIXEL_CACHE.pop(k, None)
        _PIXEL_READ.pop(k, None)
        if k in _PIXEL_ORDER:
            _PIXEL_ORDER.remove(k)


def _pixel_read(key):
    """(under _PIXEL_LOCK) The entry under `key` was read: it is the
    youngest of the order, and the export in hand's."""
    try:
        _PIXEL_ORDER.remove(key)
    except ValueError:
        pass
    _PIXEL_ORDER.append(key)
    _PIXEL_READ[key] = _PIXEL_EXPORT[0]


def _pixel_cached(key, read=True, only=None):
    """The cached array under `key`, or None. A `read` marks it as read
    by the export in hand; with `only`, nothing is answered or marked
    unless the cache still holds that very array."""
    with _PIXEL_LOCK:
        hit = _PIXEL_CACHE.get(key)
        if hit is None or (only is not None and hit is not only):
            return None
        if read:
            _pixel_read(key)
        return hit


def _pixel_store(key, out, dirty):
    """File an array just read under `key` and return the array to hand
    over: `out`, or for a CLEAN image the one another export filed under
    this very key while this one was reading -- one array for both, so
    that the texture cache downstream prepares one texture."""
    with _PIXEL_LOCK:
        if not dirty:
            have = _PIXEL_CACHE.get(key)
            if have is not None:
                _pixel_read(key)
                return have
        _pixel_forget(key[0])
        _PIXEL_CACHE[key] = out
        _pixel_read(key)
        return out


def image_pixels(image):
    """(H,W,4) float32, bottom row first (Blender's own layout).

    Pulling pixels out of Blender copies the whole buffer through the Python
    API, which for a large texture is tens of megabytes per call. Doing that for
    every image on every frame of an animation is pure waste, since the pixels
    almost never change -- so the result is cached, keyed on everything that
    would alter it.

    R254: 'everything' was the name, size, source, path, the dirty flag and
    the colour space, and none of those moves when a file is rewritten and
    reloaded, or when an image that is already dirty is painted again -- a
    projector's gobo, or any texture, stayed as first read until Blender was
    restarted. Now a clean image is keyed on its file's stamp as well
    (_file_stamp), and a DIRTY image is read every time: Blender says
    nothing when its pixels change (a pixel write fires no depsgraph update),
    so reading them is the only way to know. When the fresh read equals the
    cached copy the cached ARRAY is returned, so the caches downstream that
    key on its identity stay warm; one generation per image is kept.

    R255 (second review): the key also holds what makes a Generated image
    and the alpha mode (_pixel_made_of). The cache's tables are edited
    under _PIXEL_LOCK and the image is read outside it. And the read and
    the bookkeeping fail apart: one `except` round both turned a failure
    of the bookkeeping (two overlapping exports, "dictionary changed size
    during iteration") into None, and the exporter leaves an image
    without pixels out of the scene -- a material drawn untextured and
    nothing said. Pixels that were read are returned, cached or not.
    """
    import numpy as np
    if image is None:
        return None
    key = None
    dirty = False
    try:
        src = getattr(image, 'source', 'FILE')
        if src not in ('SEQUENCE', 'MOVIE'):        # these change per frame
            dirty = bool(getattr(image, 'is_dirty', False))
            key = (image.name_full, tuple(image.size), src,
                   getattr(image, 'filepath_raw', ''),
                   'dirty' if dirty else _file_stamp(image),
                   getattr(image, 'colorspace_settings', None)
                   and image.colorspace_settings.name,
                   _pixel_made_of(image, src))
            if not dirty:
                # R255 (review): a read keeps the image from being the
                # next one out
                hit = _pixel_cached(key)
                if hit is not None:
                    return hit
    except Exception:                                           # noqa: BLE001
        key = None
        dirty = False
    # foreach_get on an image with no pixel buffer reads from a null pointer
    if not getattr(image, 'has_data', True):
        try:
            image.update()
        except Exception:                                       # noqa: BLE001
            return None
        if not getattr(image, 'has_data', False):
            return None
    try:
        w, h = image.size
        if w == 0 or h == 0:
            return None
        buf = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(buf)
        out = buf.reshape(h, w, 4)
    except Exception:                                           # noqa: BLE001
        return None
    if key is None:
        return out
    try:
        if dirty:
            prev = _pixel_cached(key, read=False)
            if prev is not None and prev.shape == out.shape and \
                    np.array_equal(prev, out):
                _pixel_cached(key, only=prev)       # (read again, unchanged)
                return prev
        return _pixel_store(key, out, dirty)
    except Exception as exc:                                    # noqa: BLE001
        # the pixels were read: they are the image, cached or not
        said = type(exc).__name__
        if said not in _PIXEL_SAID:
            _PIXEL_SAID.add(said)
            print(f'[Halcyon] image cache: its bookkeeping failed ({said}: '
                  f'{exc}); the pixels just read are used all the same, '
                  'uncached (said once)')
        return out


# ------------------------------------------------------------- node add menu


def register_node_menu(draw_fn):
    """4.0+ removed nodeitems_utils; draw into the Add menu directly.

    R242: PREPENDED, so Halcyon is the first entry of the Add menu
    rather than the last (the field's ask); a Blender build without
    prepend on the menu class falls back to append."""
    import bpy as _bpy
    for menu_name in ('NODE_MT_add', 'NODE_MT_category_shader_output'):
        menu = getattr(_bpy.types, menu_name, None)
        if menu is not None:
            if hasattr(menu, 'prepend'):
                menu.prepend(draw_fn)
            else:
                menu.append(draw_fn)
            return menu_name
    return None


def unregister_node_menu(draw_fn, menu_name):
    import bpy as _bpy
    menu = getattr(_bpy.types, menu_name or '', None)
    if menu is not None:
        try:
            menu.remove(draw_fn)
        except Exception:                                       # noqa: BLE001
            pass


# ------------------------------------------------------------------- curves


def sample_curve(mapping, index, samples=256):
    """Bake a CurveMapping channel into a LUT."""
    import numpy as np
    try:
        mapping.update()
    except Exception:                                           # noqa: BLE001
        pass
    xs = np.linspace(0.0, 1.0, samples)
    curve = mapping.curves[index]
    out = np.empty(samples, np.float32)
    for i, x in enumerate(xs):
        try:
            out[i] = mapping.evaluate(curve, float(x))
        except Exception:                                       # noqa: BLE001
            try:
                out[i] = curve.evaluate(float(x))
            except Exception:                                   # noqa: BLE001
                out[i] = x
    return out


def sample_ramp(ramp, samples=256):
    import numpy as np
    out = np.empty((samples, 4), np.float32)
    for i in range(samples):
        out[i] = ramp.evaluate(i / (samples - 1))
    return out
