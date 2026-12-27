"""Deferred shading of the CPU's G-buffer, on the GPU.

The route the capability table has pointed at all along: shading is about 71%
of a frame and rasterising about 9%, so the win is moving *shading* -- and the
CPU's G-buffer already holds everything shading needs. This module packs it
into textures, assembles one full-screen shader per material with every frame
constant baked in, and draws -- the same upload/draw mechanism the post stages
have proven on real hardware.

The honesty rules, same as every GPU stage:

* Qualification is explicit. A frame runs here only when everything it needs
  is inside what the shaders reproduce -- and when it is not, the frame stays
  on the CPU and the *reason* is a string somebody can read, not a silent
  wrong picture.
* The surface constants are not re-derived. Each material is probed through
  the renderer's own `closure_to_surface` on fragments taken from the actual
  frame, so what gets baked is what the CPU would have used, by construction.
* The whole thing is verifiable without a GPU: `simulate` runs the same
  sources through Halcyon's own GLSL front-end. The only part that needs a
  driver is the driver.
"""

import numpy as np

#: how many fragments to probe per material when checking its surface is
#: constant across the frame. Spread over the frame, so a texture feeding
#: roughness has to be constant everywhere to slip through, not just flat
#: across one triangle.
PROBE_FRAGMENTS = 16

#: surface fields that must be inert for the frame shader to be the whole
#: story: each is a term light_surface or shade_batch applies that the GLSL
#: does not carry. (name, inert value)
#: surface fields that must be inert UNLESS the settings make them so on the
#: CPU too. Transparency NONE forces alpha to 1.0 after everything -- the
#: era's no-alpha-unit behaviour -- so opacity and edge opacity are inert
#: there by construction and shade freely. Any other mode still refuses.
INERT_FIELDS = (('edge_opacity', 1.0), ('opacity', 1.0))

#: master-shader extras the frame shader carries when their coefficients are
#: constant: (scalar fields...), (colour fields...). Rim and fresnel are the
#: era's silhouette cheats and sheen is the velvet lobe -- all three are on
#: nearly every converted material, so refusing them refused real scenes.
EXTRA_SCALARS = ('fresnel', 'fresnel_power', 'rim', 'rim_power',
                 'sheen', 'sheen_roughness', 'matcap_blend', 'backface_mix',
                 # R251 lighting: the period finish dials (F006, F019-F021)
                 'fog_burn', 'fog_bias', 'fog_bank', 'brilliance', 'crand',
                 'pov_metallic',
                 'fresnel_blend', 'rim_blend', 'matcap_mode',
                 'reflect', 'refraction', 'edge_opacity',
                 # the BI panel round's CPU-consumed ray constants
                 'ray_ior', 'bi_ray_filter', 'bi_mir_fresnel',
                 'bi_mir_blend', 'use_mist',
                 # R211 punch-through: >= 0 is the CLIP threshold; the
                 # layer/stipple chains emit the CPU's hard 0/1 law
                 'alpha_clip')
EXTRA_COLORS = ('anime_shine_color2',
                # R243: the Max Multi-Layer's second highlight colour, the
                # Max Translucent's colour
                'specular2', 'translucent_color',
                'fresnel_color', 'rim_color', 'sheen_color', 'matcap',
                'backface_color', 'reflect_color',
                # the anime tone colours (R218)
                'anime_shadow1', 'anime_shadow2',
                # the cartoon paint tones (R228)
                'cartoon_shadow', 'cartoon_hl_color',
                # the 80s anime additions (R229)
                'anime_shine_color', 'anime_air_color',
                # R238: the cel's key, in its own frame
                'cel_dir')

#: models the GLSL dispatch reproduces at pixel rate. GOURAUD and FLAT are
#: shading rates (the corner-light road carries them); WIREFRAME and
#: CONSTANT are shadeless -- light_surface returns early, so the pass
#: emits diffuse x level + emission and no lighting support at all
#: (apply_wireframe carves the wires on the readback either way).
from ..core import shading as _SHM
from ..core import reyes as REYES        # R251 C119 (MAT-B)
from ..core.mathx import content_digest as _content_digest
from ..core.mathx import held_digest as _held_digest
# R251 (LIGHT-B2): SEGA_MODEL2 / SEGA_MODEL3 are their rates (FACE /
# VERTEX, render.RATE_FOR_MODEL): the corner road is the machine on
# both devices and a PIXEL-rate request refuses here by name
UNSUPPORTED_MODELS = frozenset({'GOURAUD', 'FLAT'}) | _SHM.UNSUPPORTED_MODELS
SHADELESS_MODELS = frozenset({'WIREFRAME', 'CONSTANT'})

#: a colour, value or vector output wired straight into a SHADER socket
#: (the Material Output's Surface, a Mix / Add Shader input, a Max
#: blend's sub-material). The CPU reads Blender's implicit conversion,
#: an Emission of it (nodeeval.link_closure); the emitter casts that very
#: link into the pass's ONE colour chain. Alone -- a closure of emission
#: lobes and nothing else -- the chain IS the emission and rides its
#: slot (the emission slot routing, _probe_material). Beside a diffuse or
#: a glossy lobe one chain cannot be both: the pass qualified and drew
#: the colour as the albedo, 1.69 off the CPU on the demo ball, before
#: this refused BY NAME -- on the lobe's PRESENCE, never a sampled
#: weight: the wiring is the fact
IMPLICIT_EMISSION_REFUSAL = (
    'a colour, value or vector output is wired straight into a shader '
    'socket beside another kind of lobe: the link is an Emission of it '
    '(Blender\'s implicit conversion, the picture the CPU shades), and '
    'the frame pass emits ONE colour chain, which cannot feed the '
    'emission term and the diffuse term at once -- this material shades '
    'on the CPU exactly (alone, the link rides the emission slot on the '
    'driver; so does a Halcyon Shader with the chain in its Diffuse '
    'Color or Self-Illumination)')


def emission_route_refusal(idname):
    """An emission-only closure that reaches the Surface through a
    shader node the emission slot routing has not been proven on
    (material.EMISSION_ROUTE_NODES), by that node's name."""
    return (f'an emission-only closure reaches the Surface through '
            f'{idname}, whose chain is not the emission the CPU sums '
            f'(Emission, Mix Shader, Add Shader and Reroute are) -- this '
            f'material shades on the CPU exactly')


def _plot_ss(st):
    from ..core import combine as _CBS
    return int(_CBS.plot_ss(st))


def _model_index(model):
    from ..core.shading import MODEL_ITEMS
    if isinstance(model, str) and model.startswith('BI_MATRIX_'):
        # the BI material node: 100 + diffuse*10 + spec, decoded by the
        # GLSL dispatch's matrix branch
        try:
            return 100 + int(model[10]) * 10 + int(model[12])
        except (ValueError, IndexError):
            return None
    for i, item in enumerate(MODEL_ITEMS):
        if item[0] == model:
            return i
    return None


def _constant(arr, tol=1e-5):
    a = np.asarray(arr, np.float32)
    if a.size == 0:
        return True, 0.0
    spread = float(np.ptp(a, axis=0).max()) if a.ndim > 1 else float(np.ptp(a))
    return spread <= tol, spread


def _cel_field_of(job, gbuf):
    """R238: the frame's cel field -- the render's own lazy builder when
    the job carries one, else computed here from the job's camera (a
    job built by hand, as the parity harness does), None when no
    material reads it."""
    lazy = getattr(job, 'cel_lazy', None)
    if lazy is not None:
        return lazy()
    from ..core import celfield as CF
    if not CF.field_on(job.scene, job.settings):
        return None
    from ..core.render import camera_matrices
    view, proj, vp, _eye = camera_matrices(job.scene.camera, job.width,
                                           job.height)
    field = CF.compute(job.scene, job.scene.mesh, gbuf, view, proj, vp,
                       getattr(job.scene, 'camera', None), job.settings)
    job.cel_lazy = lambda f=field: f
    return field


def _cel_atlas_entry(field):
    """R238: the cel field as an upload-cached texture entry: .r the
    screen shadow, .g the depth rim, keyed on the field's own bytes
    (a frame's field is per-frame data, like the lamps' values)."""
    import zlib
    ss = np.asarray(field['ss'], np.float32)
    rim = np.asarray(field['rim'], np.float32)
    key = ('celfield', int(ss.shape[1]), int(ss.shape[0]),
           int(zlib.adler32(ss.tobytes())), int(zlib.adler32(rim.tobytes())))

    def _build(_ss=ss, _rim=rim):
        img = np.zeros(_ss.shape + (4,), np.float32)
        img[..., 0] = _ss
        img[..., 1] = _rim
        img[..., 3] = 1.0
        return img

    return key, _build


def _cam_uniforms(job):
    """R238: the camera's (right, up, back) axes as frame uniforms --
    a key fixed to the camera composes its direction on them in the
    shader, so an orbit changes three uniforms and re-plans nothing."""
    from ..core.celfield import camera_axes
    r, u, b = camera_axes(getattr(job.scene, 'camera', None))
    return {'hal_cam_right': tuple(float(v) for v in r),
            'hal_cam_up': tuple(float(v) for v in u),
            'hal_cam_back': tuple(float(v) for v in b)}


def _lobe_vote(job, mat):
    """The material's own lobe vote (ShadeJob.lobe_rank) for a
    closure_to_surface call made here: the probe and the normal
    pre-passes are batches too, and what they bake or bend must be what
    every batch of the frame shades with."""
    fn = getattr(job, 'lobe_rank', None)
    if fn is None or mat is None:
        return None
    return lambda: fn(mat)


#: R255 (third reading): how many points the surface that hides nothing is
#: read at (_unhidden_surface), and the values each thing that can vary
#: runs through there. Both ends of every range a socket is clipped to,
#: values on either side of every threshold a node tests, and some past 1
#: and below 0 for the sockets that are floored or capped there -- every
#: one a float32 that halves and quarters exactly, so a blend of equal
#: numbers by them is that number
UNHIDDEN_POINTS = 64
UNHIDDEN_VALUES = (0.0, 1.0, 0.5, 0.25, 0.75, 0.125, 0.875, 0.0625,
                   0.375, 0.625, 0.9375, 1.5, 2.0, 3.0, -0.5, 8.0)


_STAND_INS = {}


def _stand_in(tag, kind, n=UNHIDDEN_POINTS):
    """`n` values for ONE thing that can vary across the surface, named
    by `tag`: UNHIDDEN_VALUES in an order of its own (seeded by the name,
    so the same thing is the same values in every process), a column per
    channel -- one for a VALUE, three for a VECTOR, four for anything
    else, each in its own order. Two things that vary are never the same
    values at the same points, and one thing is one array for every
    socket it feeds. (Made once per name and handed out as a copy: an
    evaluator may write into what it is given.)"""
    cols = {'VALUE': 1, 'INT': 1, 'BOOLEAN': 1, 'VECTOR': 3}.get(kind, 4)
    key = (str(tag), cols, int(n))
    out = _STAND_INS.get(key)
    if out is None:
        import zlib
        rng = np.random.default_rng(zlib.crc32(key[0].encode('utf-8')))
        base = np.resize(np.asarray(UNHIDDEN_VALUES, np.float32), n)
        out = np.stack([rng.permutation(base) for _ in range(cols)], axis=1)
        out = out[:, 0].copy() if cols == 1 else out
        if len(_STAND_INS) >= 4096:
            _STAND_INS.clear()
        _STAND_INS[key] = out
    return out.copy()


_UNHIDDEN_FRAME = {}


def _unhidden_context(st, paint, clock=(0.0, 1), other=()):
    """The shading points _unhidden_surface reads at: no surface at all,
    only what a shader node itself may read of one. The mesh's colour
    layer in values that hide nothing where the mesh has one (`paint`),
    the white a mesh without a layer reads where it has none; and the
    normal and the facing a Max Top/Bottom and a Max Double Sided weigh
    their sides by, at both ends and between, in every combination.
    `clock` is the frame's own (time, frame): what a clock node hands on
    is one value for the surface, and the one this frame shades with.
    `other` names what is read at OTHER values than usual: '__paint'
    (another colour at every point), '__frame' (every normal and every
    facing turned round)."""
    from ..core.nodeeval import ShadeContext
    n = UNHIDDEN_POINTS
    ctx = ShadeContext(n)
    ctx.settings = st
    ctx.time, ctx.frame = clock
    frame = _UNHIDDEN_FRAME.get(n)
    if frame is None:
        rng = np.random.default_rng(1993)
        nrm = rng.standard_normal((n, 3))
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        # straight up and straight down on half of them: a Top/Bottom's
        # Position is held against 0.5 + 0.5 z, and both sides must show
        # wherever it stands between 0 and 1
        nrm[0::4] = (0.0, 0.0, 1.0)
        nrm[1::4] = (0.0, 0.0, -1.0)
        side = np.where(rng.permutation(n) % 2 == 0, 1.0, -1.0)
        frame = _UNHIDDEN_FRAME[n] = (nrm, side)
    nrm, side = frame
    if '__frame' in other:
        nrm, side = -nrm, -side
    ctx.N = nrm.astype(np.float32)
    ctx.Ng = ctx.N.copy()
    # (a face is toward the eye when its normal points against I)
    ctx.I = (-nrm * side[:, None]).astype(np.float32)
    ctx.has_vcol = bool(paint)
    if paint:
        ctx.vcol = _stand_in('the colour layer' + (
            '\x00again' if '__paint' in other else ''), 'RGBA')
    return ctx


def _unhidden_surface(graph, mat, st, textures, feeds, has_vcol, other=(),
                      clock=(0.0, 1)):
    """The surface the CPU would shade for `graph` where NOTHING is
    hidden: closure_to_surface of the graph's own closure, read at
    UNHIDDEN_POINTS points at which every feed of its shader nodes
    (material.varying_feeds), the mesh's colour layer and the frame a
    Max Top/Bottom and a Max Double Sided weigh by all run through values
    of their own. Returns (surf, why): `why` names an evaluator that
    could not take them.

    Nothing upstream of a feed is evaluated: the feed's own output is
    answered for (the evaluator's cache is filled in before it is
    asked), so no image is sampled and no procedural runs. What IS run
    is each shader node's own evaluator and the CPU's own collapse of
    the closure -- the two functions that say which field a socket
    lands in, under the node's own properties, for every node type at
    once. No table restates them.

    `other` names the things read at OTHER values than in the plain
    reading, in another order: feeds by their source, '__paint' (the
    colour layer), '__frame' (the normal and the facing); None is all
    of the feeds. Two readings that differ in one thing say whether
    that thing moves a field, whatever else does; two that differ in
    every feed catch the node that takes ONE number from a socket for
    the whole batch (a cel key's Light Azimuth is its first fragment's,
    a Max control its mean): one value at every point of either
    reading, and another in each."""
    from ..core.nodeeval import GraphEvaluator, SHADER
    from ..core.render import closure_to_surface
    every = other is None
    other = () if every else other
    ctx = _unhidden_context(st, has_vcol, clock, other)
    ev = GraphEvaluator(graph, ctx, textures,
                        getattr(mat, 'programs', None))
    for key in dict.fromkeys(f[0] for f in feeds):
        outs = (ev.nodes.get(key[0]) or {}).get('outputs') or ()
        kind = str(outs[key[1]].get('type', 'RGBA')) \
            if 0 <= key[1] < len(outs) else 'RGBA'
        tag = f'{key[0]}\x00{key[1]}'
        if every or key in other:
            # (halved and moved by a 64th: no value of the plain reading)
            v = _stand_in(tag + '\x00again', kind) * np.float32(0.5) \
                + np.float32(0.015625)
        else:
            v = _stand_in(tag, kind)
        ev.cache[key] = v
    cl = ev.input(ev.nodes.get((graph or {}).get('output')) or {},
                  'Surface', SHADER)
    if ev.unsupported:
        return None, ', '.join(sorted(ev.unsupported))
    surf, _model, _nrm = closure_to_surface(cl, ctx, st, mat, None)
    return surf, None


def _one_value(field):
    """Whether a surface field read by _unhidden_surface is ONE value:
    the probe's own bar (_constant's 1e-5), taken against the size of
    the number -- a glossiness of 245 blended from two equal ones by
    weights that total one is 245 to float32's last bits, not to
    1e-5."""
    a = np.asarray(field, np.float32)
    if a.size == 0:
        return True
    spread = float(np.ptp(a, axis=0).max()) if a.ndim > 1 \
        else float(np.ptp(a))
    return spread <= 1e-5 * max(1.0, float(np.abs(a).max()))


def _same_field(a, b):
    """Whether two readings of one surface field are the same at every
    point, to _one_value's bar."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != b.shape:
        return False
    if a.size == 0:
        return True
    bar = 1e-5 * max(1.0, float(np.abs(a).max()), float(np.abs(b).max()))
    return bool(np.all(np.abs(a - b) <= bar))


def _moves(readings, name):
    """Whether field `name` is NOT one value over two readings of the
    surface that hides nothing: it differs between two points of one, or
    between the two."""
    a, b = (getattr(surf, name, None) for surf in readings)
    if a is None or b is None:
        return False
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if not (_one_value(a) and _one_value(b)):
        return True
    return a.size > 0 and b.size > 0 and a.shape[1:] == b.shape[1:] and \
        not _one_value(np.concatenate([a[:1], b[:1]]))


def _first_moved(readings, names):
    """The first of `names` that _moves over two readings, or None: every
    field of both laid side by side and compared once (a material has
    over a hundred baked fields, and a frame may probe forty materials).
    Column by column, so a colour moves when one of its channels does."""
    blocks = []
    spans = []
    for surf in readings:
        cols = []
        at = 0
        spans = []
        for name in names:
            a = getattr(surf, name, None)
            if a is None:
                spans.append(None)
                continue
            a = np.asarray(a, np.float32)
            if a.ndim == 0 or a.shape[0] != surf.n:
                return next((nm for nm in names if _moves(readings, nm)),
                            None)      # (no field is, today: the long way)
            a = a.reshape(a.shape[0], -1)
            cols.append(a)
            spans.append((at, at + a.shape[1]))
            at += a.shape[1]
        if not cols:
            return None
        blocks.append(np.concatenate(cols, axis=1))
    a, b = blocks
    if a.shape != b.shape or not a.size:
        return next((nm for nm in names if _moves(readings, nm)), None)
    bar = np.float32(1e-5) * np.maximum(
        np.float32(1.0), np.maximum(np.abs(a).max(axis=0),
                                    np.abs(b).max(axis=0)))
    # (written so that a NaN moves)
    still = (np.ptp(a, axis=0) <= bar) & (np.ptp(b, axis=0) <= bar) \
        & (np.abs(a[0] - b[0]) <= bar)
    if bool(still.all()):
        return None
    for name, span in zip(names, spans):
        if span is not None and not bool(still[span[0]:span[1]].all()):
            return name
    return None


def _corner_reads(st, mat):
    """The baked fields a VERTEX- or FACE-rate pass reads: all of them.

    Such a pass lights nothing (material.assemble_frame: "NO lighting is
    emitted at all"). The CPU lights the corners of every triangle with
    the surface it evaluates THERE -- every socket at the corner's own
    value, by the renderer's own code (render.vertex_light_corners) --
    and the pass interpolates that light over the colour chain, exactly
    as render._shade_interpolated multiplies it by the albedo pass. What
    is left per PIXEL on the CPU is that pass's alpha (shade_batch, the
    ALBEDO branch): the Opacity, through the alpha law. So of the
    hundred-odd numbers the probe bakes, a corner-rate pass is handed
    one:

    * under Screen Door it emits the keep / drop from the baked Opacity
      (material._stipple_alpha_lines);
    * under Sorted and A-Buffer it writes alpha 1.0, which the probe
      allows because its sample read an Opacity of 1.0 (INERT_FIELDS)
      -- unless the punch-through z-pass has resolved the alpha before
      shading (scene.clip_road), where no Opacity reaches the pass;
    * under Transparency None the alpha is 1.0 on both devices.

    Edge Opacity is not among them: the albedo pass returns before the
    silhouette blend, so no corner-rate picture holds it on either
    device. Measured with the rule out, a second view on the first
    view's plan (96 x 72, Mix Shader at 0.5 of two Halcyon Shaders, one
    socket of one by a mask the first view does not show): Specular
    Level, Self-Illumination and Edge Opacity 0.0000 from the CPU's
    frame at the Vertex and the Face rate and under the PlayStation
    combine; Opacity 1.000 on 88 pixels under Screen Door and 0.500 on
    176 under Sorted and A-Buffer."""
    if str(getattr(st, 'transparency', 'SORTED')) == 'NONE':
        return ()
    if str(getattr(st, 'transparency', 'SORTED')) != 'STIPPLE' \
            and mat is not None:
        from ..core.scene import clip_road
        if clip_road(mat)[0] is not None:
            return ()
    return ('opacity',)


def _baked_names(perpix, route_slot, corner=None):
    """The surface fields the frame pass holds as ONE value for a
    material, in the order _probe_material checks them: its three lists
    and the ambient level, less what the pass computes per pixel (the
    master's granted sockets, the routed chain) -- and the diffuse
    colour under a routed chain, which is then a constant too.

    `corner` is None for a pixel-rate pass. For a vertex- or face-rate
    pass it is _corner_reads: the only baked fields such a pass is
    handed (the rest of the surface is in the corner light, which the
    CPU computes from the tree itself, corner by corner)."""
    from .material import BAKE_FIELDS
    if corner is not None:
        names = [name for name in corner if name not in perpix]
    else:
        names = [name for name in BAKE_FIELDS if name not in perpix]
        names += [name for name in ('specular', 'emission') + EXTRA_COLORS
                  if name not in perpix and name != route_slot]
        names += list(EXTRA_SCALARS) + ['ambient']
    if route_slot in ('specular', 'emission'):
        names.append('diffuse')
    return names


def _socket_block(graph, values, mat, st, textures, has_vcol, perpix,
                  route_slot, clock=(0.0, 1), corner=None):
    """(why, plain): `why` is None when no field the frame pass bakes is
    fed, through a shader node of `graph`, by something that can vary
    across the surface -- else the node, the socket and the field.
    `plain` is whether the tree says the base colour is ONE colour.
    `corner` is None for a pixel-rate pass and _corner_reads for a
    vertex- or face-rate one, which is handed that much of the bake and
    no more. R255 (third reading).

    The pass carries ONE colour chain and bakes every other field as one
    number per material, from sixteen probed fragments. lobe_route_block
    reads from the TREE what a blend's weights do to those numbers. What
    a shader node's OWN socket does to them was still left to the
    sample: a Diffuse BSDF's Roughness, a Specular BSDF's Specular
    colour, and every socket of a master shader inside a blend, where no
    per-pixel chain is emitted for it (material.per_pixel_fields grants
    them to a master that feeds the Surface alone). Where the sixteen
    fragments saw one value the frame engaged with it, and the plan --
    which holds no camera -- served every later view:

    * a Specular BSDF whose Specular colour is a mask, planned from the
      side the mask does not show: 1.705 from the CPU's frame on 56
      pixels of the Ball's highlight from the other side;
    * Mix Shader at 0.5 of two Halcyon Shaders, one with a mask on its
      Specular Level: 0.82 on 46 pixels from the second view, and right
      alone only where the sample met the mask.

    Read from the tree: a socket can vary when it is linked to anything
    but a chain that reads nothing of the surface -- a Value or an RGB
    node, a clock, arithmetic over them (material._can_vary, the idiom
    of _held_constant). Which FIELD it lands in is not restated here -- it
    is asked of the two functions that decide it, each node's own
    evaluator and closure_to_surface, on a surface where nothing is
    hidden (_unhidden_surface). So a socket its node does not read
    under its properties (a BI Material's Alpha with the transparency
    panel off, an Anime Shader's Game Texture in Generic mode) refuses
    nothing; a field the pass computes per pixel (`perpix`, the routed
    chain, the colour) refuses nothing; and what the pass bakes and a
    socket can move refuses by name, whatever the sixteen fragments
    held. The mesh's colour layer is read the same way (a BI Material's
    Vertex Color Light inside a blend), and so is the base colour where
    it feeds another field (a Max Standard material's glow under a
    percentage Self-Illumination, its ambient level with the lock off).

    Runs last in _probe_material: what the sample does show keeps the
    words it had."""
    from .material import (SHADER_COMPOSITORS, SHADER_NODE_LABELS,
                           varying_feeds)
    feeds, blends = varying_feeds(graph, values)
    if not (feeds or blends or has_vcol):
        return None, True             # one shader node, nothing linked
    tail = ' -- this material shades on the CPU exactly'

    def called(node):
        idname = str(node.get('bl_idname', '?'))
        return SHADER_NODE_LABELS.get(idname) or \
            SHADER_COMPOSITORS.get(idname, (idname,))[0]

    def read(other=()):
        surf, bad = _unhidden_surface(graph, mat, st, textures, feeds,
                                      has_vcol, other=other, clock=clock)
        if surf is None:
            raise ValueError(bad)
        return surf

    names = _baked_names(perpix, route_slot, corner)
    try:
        # everything at its own values, then every feed at others (with
        # no feed there is no other reading to take)
        plain_reading = read()
        pair = (plain_reading, read(None) if feeds else plain_reading)
    except Exception as exc:                                    # noqa: BLE001
        if not names:
            # (a corner-rate pass that is handed no baked field has
            # nothing the tree could have said against it; the base
            # colour is not called flat on a tree nobody could read)
            return None, False
        bad = str(exc) if isinstance(exc, ValueError) \
            else f'{type(exc).__name__}: {exc}'
        return (f'what its shader nodes are linked to could not be read '
                f'from the node tree ({bad[:160]}): the frame pass bakes '
                f'one value per field from sixteen probed fragments, '
                f'which cannot answer for the rest of the surface'
                + tail), False
    plain = not _moves(pair, 'diffuse')
    field = _first_moved(pair, names) if names else None
    if field is None:
        return None, plain
    bakes = (f'the frame pass bakes {field} as one value for the '
             f'material')

    def moved_by(what):
        """Whether `field` is another value anywhere once `what` alone
        is read at other values."""
        try:
            return not _same_field(getattr(plain_reading, field),
                                   getattr(read((what,)), field))
        except Exception:                                       # noqa: BLE001
            return False

    # which one: each thing that can vary, changed alone
    for key in dict.fromkeys(f[0] for f in feeds):
        if not moved_by(key):
            continue
        _k, node, sock = next(f for f in feeds if f[0] == key)
        src = str((graph.get('nodes', {}).get(key[0]) or {})
                  .get('bl_idname', '?'))
        name = sock.get('name') or sock.get('identifier')
        hint = ''
        if not blends:
            # one of Blender's own nodes alone: the converter moves this
            # socket's link to a Halcyon Shader socket (its own table),
            # and that node alone carries it per pixel
            from ..core.convert import SOURCES as _moved
            if any(name in aliases for _to, aliases in
                   _moved.get(str(node.get('bl_idname', '')), ())):
                hint = (' (Convert to Halcyon Shader carries the socket '
                        'per pixel)')
        return (f"{called(node)}'s {name} is linked to {src}, which can "
                f'vary across the surface, and ' + bakes + tail + hint), \
            plain
    if has_vcol and moved_by('__paint'):
        return ("the mesh's colour layer, which a shader node of this "
                'material reads, can vary across the surface, and '
                + bakes + tail), plain
    if not blends:
        # (one shader node, nothing of it linked, no colour layer read:
        # what is left is the frame the surface was read in)
        return (f'a shader node of this material moves {field} across the '
                f'surface with the normal or the side it is seen from, '
                f'and ' + bakes + tail), plain
    # (what is left is the weights of a blend over sides that differ:
    # lobe_route_block names that first wherever it is asked first)
    return (f'the weights of its blend move {field} across the surface, '
            f'and ' + bakes + tail), plain


#: R255 (third reading): what _socket_block answered, by all it reads
_SOCKET_VERDICTS = {}
SOCKET_VERDICTS_MAX = 512


def _socket_verdict(graph, values, mat, st, textures, has_vcol, perpix,
                    route_slot, clock, corner=None):
    """_socket_block, asked once per material for as long as nothing it
    reads has changed: the material (its tree by content, its own
    constants -- _mat_sig), whether the mesh has a colour layer, what
    the pass carries per pixel, the routed chain, what a corner-rate
    pass is handed of the bake; and the clock, for a tree that holds a
    node which reads it. A scene with ONE animated material plans again
    at every frame (_scene_time_dependent), and the forty materials
    that read no clock are the same answer in each. A tree that could
    not be read is asked again every time."""
    clocked = False
    for nd in ((graph or {}).get('nodes') or {}).values():
        bid = str((nd or {}).get('bl_idname', ''))
        if bid in _TIME_NODES or (bid in _TIME_NODES_ANIMATE and (
                (nd.get('props') or {}).get('animate', True))):
            clocked = True
            break
    key = (_mat_sig(mat), bool(has_vcol), tuple(sorted(perpix)), route_slot,
           (float(clock[0]), float(clock[1])) if clocked else None,
           None if corner is None else tuple(corner))
    hit = _SOCKET_VERDICTS.get(key)
    if hit is None:
        hit = _socket_block(graph, values, mat, st, textures, has_vcol,
                            perpix, route_slot, clock=clock, corner=corner)
        if hit[0] is not None and 'could not be read from the node ' \
                'tree' in hit[0]:
            return hit
        if len(_SOCKET_VERDICTS) >= SOCKET_VERDICTS_MAX:
            _SOCKET_VERDICTS.clear()
        _SOCKET_VERDICTS[key] = hit
    return hit


def _probe_material(job, gbuf, mi, py, px, frags=None, layer=False,
                    secondary=False):
    """Run the CPU's own closure path on real fragments of material `mi`.

    Returns (bake, model, why). `bake` holds every constant assemble_frame
    needs, harvested from the same code that would have shaded the frame.

    `frags=(tri_idx, bary)` probes explicit surface samples instead of
    frame pixels -- how a material with no pixel on screen is probed when
    a reflection ray could still hit it. The constancy rule holds the
    same way: sixteen samples spread over the material's own triangles.
    `layer=True` probes for a TRANSPARENT-LAYER pass: the alpha fields
    are the point there, so the inertness rule does not apply.
    `secondary=True` probes for a SECONDARY (hit) pass: every consumer of
    a hit colour reads rgb only, so the alpha fields cannot reach the
    picture and are inert by construction -- without this, a see-through
    material anywhere in the mesh refused the whole ray plan under
    Sorted/A-Buffer ('visible only in reflections' + the alpha message).
    """
    from ..core.render import closure_to_surface, RATE_FOR_MODEL
    from ..core.nodeeval import GraphEvaluator

    st = job.settings
    mat = job.scene.materials[mi] if mi < len(job.scene.materials) else None

    if frags is not None:
        tri_idx, bary = frags
        ctx = job.context(tri_idx, bary, None, None,
                          np.ones(tri_idx.size, bool), None, 0, True)
    else:
        tri_idx = gbuf.tri[py, px]
        bary = gbuf.bary[py, px]
        ctx = job.context(tri_idx, bary, px, py,
                          np.ones(px.size, bool), None, 0, True)
    cl = None
    route_slot = None
    values = None                 # the evaluator's output cache, for a graph
    if mat is not None and mat.graph:
        ev = GraphEvaluator(mat.graph, ctx, job.textures, mat.programs)
        cl, disp = ev.evaluate_surface()
        values = ev.cache
        if ev.unsupported:
            return None, None, ('nodes the evaluator itself does not know: '
                                + ', '.join(sorted(ev.unsupported)))
        if ev.cache.get('__discard') is not None:
            return None, None, 'the material discards fragments'
        if disp is not None and st.displacement_scale > 0.0:
            return None, None, 'displacement moves the shading normal'
        # the frame pass emits ONE per-pixel colour chain and feeds it to
        # the DIFFUSE term; on a MASTER graph that is exactly the Diffuse
        # Color socket, but a raw BSDF graph's colour belongs to its own
        # lobe. A raw GLOSSY, GLASS or EMISSION lobe's colour would land
        # in the wrong slot and shade a DIFFERENT picture -- the worst
        # outcome there is. Found by the sim the round the Metallic and
        # Specular BSDF nodes arrived: raw glossy graphs had shaded wrong
        # on the driver since the emitters existed, unseen because no
        # matrix row ever carried one. Refuse BY NAME; the pictures stay
        # the CPU's own until the specular slot routing is ported.
        from .material import emission_route_block, master_node
        _items = getattr(cl, 'items', None) or ()
        if not _items:
            # R255 (review): an EMPTY closure under a linked Surface is
            # compound materials with nothing wired into them. The CPU
            # shades the material's fallback surface; the emitters hand
            # the pass a black chain (1.9 apart on every pixel). The
            # route rule names it; a Surface with no link at all is not
            # its business and stays as it was
            from .material import lobe_route_block as _empty_block
            _blk = _empty_block(mat.graph, ev.cache, 'diffuse')
            if _blk is not None:
                return None, None, _blk
        if _items and all(_k == 'EMISSION' for _k, _w, _p in _items):
            # THE EMISSION SLOT ROUTING: every lobe of the closure is an
            # EMISSION -- a colour wired straight into Surface (the
            # implicit one), an Emission node, a Mix / Add Shader of
            # those. No lobe then feeds the diffuse or the specular
            # slot: closure_to_surface hands back CONSTANTS there
            # (whatever it decides for a surface with no diffuse and no
            # glossy lobe -- the bake below reads it, never restates it)
            # and puts the weighted sum of colour x strength in
            # surf.emission -- which is exactly the ONE chain the
            # emitter writes for those nodes. So the pass adds the chain
            # where light_surface adds surf.emission and bakes the flat
            # diffuse. STRUCTURAL on purpose (every lobe, whatever
            # its weight): a diffuse lobe a Fac mask zeroes at the
            # sixteen probed fragments is still a diffuse lobe elsewhere
            _stop = emission_route_block(mat.graph, ev.cache)
            if _stop is not None:
                return None, None, emission_route_refusal(_stop)
            route_slot = 'emission'
        elif any(_p.get('implicit') for _k, _w, _p in _items):
            # a non-closure wired into a shader socket BESIDE another
            # kind of lobe: the CPU's implicit Emission, the emitter's
            # albedo -- by name, before the raw-lobe rule below could
            # word it as a node the graph does not hold (and whatever a
            # sampled weight reads)
            return None, None, IMPLICIT_EMISSION_REFUSAL
        elif getattr(cl, 'items', None) and \
                master_node(mat.graph) is None:
            # HALCYON lobes stay allowed: their colour IS the diffuse
            # chain (e_halcyon_shader emits exactly that, and a Mix
            # Shader of masters blends those chains), and every other
            # parameter bakes from the closure -- which now carries the
            # WEIGHTED blend. The probe's own constancy rule still routes
            # any mix whose baked fields vary per pixel.
            kinds = {k for k, w, _p in cl.items
                     if bool(np.any(np.asarray(w) > 1e-6))}
            offside = sorted(kinds - {'DIFFUSE', 'TRANSPARENT',
                                      'HALCYON'})
            if offside == ['GLOSSY']:
                # THE SPECULAR SLOT ROUTING (queued since the node
                # shelf round): a lone GLOSSY lobe's colour chain IS
                # the specular colour -- closure_to_surface puts it in
                # surf.specular -- so the pass routes the emitted chain
                # to s.specular and bakes the CPU's own flat diffuse:
                # with no DIFFUSE lobe that is the no-diffuse surface
                # (white at level 0, ambient 0 -- closure_to_surface's
                # per-pixel rule, read here through the probe; it was
                # the material's fallback colour, fully lit).
                # With a DIFFUSE lobe alongside (the Specular BSDF's
                # spec/gloss pair), the emitted chain is the DIFFUSE
                # lobe's own colour and stays in its slot; the glossy
                # side's colour must then bake, which the specular
                # constancy rule below enforces by name.
                route_slot = 'diffuse' if 'DIFFUSE' in kinds \
                    else 'specular'
            elif offside:
                return None, None, (
                    'a raw ' + '/'.join(offside) + ' lobe rides the '
                    'specular or emission slot, and the frame pass emits '
                    'only the diffuse chain -- this material shades on '
                    'the CPU exactly (Convert to Halcyon Shader puts it '
                    'on the driver)')
            # R255: ...and the ONE chain must be that slot's colour. For
            # a single shader node it is; under a blend of shader nodes
            # (a Mix or an Add Shader, the Max compound materials) with
            # one of Blender's own BSDF nodes among its leaves it is only
            # when the blend weighs to one and every such leaf is the
            # slot's lobe at full weight (material.lobe_route_block: a
            # Mix of a Glossy and a Diffuse BSDF had shaded the average
            # of their colours on the driver, 0.45 from the CPU's frame)
            from .material import lobe_route_block
            _blk = lobe_route_block(
                mat.graph, ev.cache,
                'specular' if route_slot == 'specular' else 'diffuse')
            if _blk is not None:
                return None, None, _blk
    if mat is not None and getattr(mat, 'shadeless', False):
        return None, None, 'shadeless materials take the early CPU path'
    from ..core.render import bi_sss_params
    _sssp = bi_sss_params(mat) if mat is not None else None
    if _sssp is not None and getattr(st, 'sss', True):
        # the octree gather HAS a GLSL twin (hal_sss_sample: the tree
        # as a data texture, stackless hit/miss traversal in the C's
        # own visit order -- measured at float32 exactness against the
        # CPU tree). The pass needs the pre-pass tree; without one the
        # frame refuses by name rather than silently skipping the
        # scatter.
        entry = (getattr(job, 'sss_trees', None) or {}).get(int(mi))
        if entry is None:
            return None, None, ('uses Blender Internal subsurface '
                                'scattering but the pre-pass tree is '
                                'missing; the material shades on the '
                                'CPU')

    if mat is not None and getattr(mat, 'graph', None):
        # R255 (second review): a plan is valid for ONE vote (_vote_sig).
        # Where the vote can follow the view and cannot be read, the CPU
        # votes batch by batch, and nothing a plan bakes can follow that
        from .material import lobe_vote_gate
        if lobe_vote_gate(mat.graph) and \
                getattr(job, 'lobe_rank', lambda _m: None)(mat) is None:
            return None, None, (
                'the lobe vote of this material could not be read over '
                'its surface: the CPU then votes batch by batch, which '
                'no frame plan can follow -- this material shades on '
                'the CPU exactly')
    surf, model, nrm = closure_to_surface(cl, ctx, st, mat,
                                          _lobe_vote(job, mat))
    if nrm is not None:
        # a bent normal qualifies exactly when the frame shader will bend
        # it identically: the master node's Normal chain, which the
        # assembler emits. Any other source of one still shades on the CPU.
        from .material import master_faceted, master_normal_linked
        _g = getattr(mat, 'graph', None) if mat is not None else None
        # R242: Max's Faceted bends it to the stored face normal, which
        # the assembler substitutes (hal_triaux) exactly as the CPU does
        if not master_normal_linked(_g) and not master_faceted(_g):
            return None, None, ('the graph bends the shading normal outside '
                                "the master shader's Normal socket")
    from ..core import combine as _CBR
    rate = str(_CBR.rate_for_model(model, st, mat)
               or RATE_FOR_MODEL.get(model, st.shading_rate))
    # R255 (second review): the CPU dispatches a material's shading RATE
    # and its corner COMBINE by render.material_model -- the FIRST master
    # shader of the tree, read without evaluating it -- and this probe by
    # the model the closure votes, its HEAVIEST lobe. For one master they
    # are one node. In a blend whose heavier master is not the first, and
    # whose two models are of another rate (Gouraud or Flat against a
    # per-pixel model) or another combine (two Console Emulation Shader
    # types), the pass was planned as the other machine: a Phong Halcyon
    # Shader mixed 0.8 toward a Gouraud one shaded per vertex where the
    # CPU shades per pixel (0.77 apart on the whole object), a DS Decal
    # node mixed toward a PS1 one drew the PS1's combine (0.62). Older
    # than this round for master shaders; the Principled emitter brought
    # a Console node mixed with Blender's own BSDF into it
    from ..core.render import material_model as _cpu_model
    _dispatched = _cpu_model(mat, st) if mat is not None else None
    if _dispatched is not None and _dispatched != model:
        _d_rate = str(_CBR.rate_for_model(_dispatched, st, mat)
                      or RATE_FOR_MODEL.get(_dispatched, st.shading_rate))

        def _combine_of(m):
            return m if (m in _CBR.RECOMBINE_MODELS
                         or m in _CBR.PC_TEXOP_MODELS) else None
        if _d_rate != rate or (rate != 'PIXEL' and _combine_of(_dispatched)
                               != _combine_of(model)):
            return None, None, (
                f'the material is dispatched as {_dispatched} (its first '
                f'master shader) and its heaviest lobe votes {model}: '
                'another shading rate or combine than the frame pass '
                'would bake -- this material shades on the CPU exactly')
    if str(getattr(st, 'transparency', '')) == 'STIPPLE' \
            and np.any(np.asarray(surf.alpha_steps) > 0.5) \
            and np.any(np.asarray(surf.opacity) < 1.0 - 1e-6):
        # (second review) the Model 3 node's alpha levels step the
        # Opacity BEFORE the Screen Door compare on the CPU's corner
        # road (render.shade_batch, the ALBEDO branch); nothing on this
        # side reads them. Kept on some pixels by one device and dropped
        # by the other until now, on 1.92 too
        return None, None, (
            "the material's alpha levels step its Opacity before the "
            'Screen Door compare, and the frame pass does not carry them '
            '-- this material shades on the CPU exactly')
    if rate == 'PIXEL' and np.any(surf.light_limit > 0.5):
        # R252: the machine's light limit is the corner road's rule (the
        # CPU lights the first N lamps); a pixel-rate pass emits every
        # lamp, so it refuses by name
        return None, None, ("the material's console light limit is a "
                            'per-vertex rule; at the pixel rate the frame '
                            'shades on the CPU, by name')
    if rate not in ('PIXEL', 'VERTEX', 'FACE'):
        return None, None, f'unknown shading rate {rate}'
    if rate != 'PIXEL' and (layer or secondary):
        which = 'hit' if secondary else 'transparent-layer'
        return None, None, (f'{model or "the material"} shades at {rate} '
                            f'rate, and a {which} pass lights per pixel '
                            f'-- the light loop has no {model} formula')
    if (layer or secondary) and REYES.rate_of(st) > 0.0:
        # R251 C119 (MAT-B): only the camera G-buffer carries the
        # barycentrics the snap reads
        return None, None, REYES.REFUSE_PASS
    if rate == 'PIXEL':
        if model in SHADELESS_MODELS:
            idx = 0            # never dispatched: the pass emits no lights
        elif model in UNSUPPORTED_MODELS:
            return None, None, \
                f'the {model} model shades outside the light loop'
        else:
            idx = _model_index(model)
            if idx is None:
                return None, None, f'unknown model {model}'
    else:
        # a vertex- or face-rate pass never LIGHTS in GLSL: the CPU
        # computes the corner lighting -- shadows, rays, env, the
        # model's own formula -- and the pass interpolates it, so the
        # model needs no GLSL dispatch entry at all
        idx = 0

    if mat is not None and \
            str(getattr(mat, 'blend_mode', 'INHERIT')) == 'ENV_HOLE':
        # R251 C126 (Blender 2.4x Env): the hole needs the world
        # evaluator per COVERED pixel, which only the CPU sky road
        # provides today (gpu/sky.py draws uncovered pixels only; the
        # env-reflection road applies the world on the CPU over the
        # readback). cpu_only, by name -- lifted the day the sky pass
        # draws through holes (a coverage-mask edit in gpu/sky.py)
        return None, None, (f"material '{getattr(mat, 'name', mi)}' is "
                            'an Env hole (the world along the view ray, '
                            'alpha 0); the frame shades on the CPU')
    stipple_mode = str(getattr(st, 'transparency', 'SORTED')) == 'STIPPLE'
    for name, inert in INERT_FIELDS:
        if layer or secondary:
            # a transparent-layer pass EMITS the alpha chain (these
            # fields are its whole point), and a secondary pass's alpha
            # is coverage only (hit composites read rgb) -- not a leak
            # either way
            continue
        if str(getattr(st, 'transparency', 'SORTED')) == 'NONE':
            # alpha is forced to 1.0 after everything on the CPU, so these
            # fields cannot reach the picture; the GPU writes 1.0 too
            continue
        if name == 'opacity' and mat is not None:
            from ..core.scene import clip_road
            if clip_road(mat)[0] is not None:
                # R211/R213 punch-through: this material's visibility
                # is resolved in the z-pass BEFORE shading and the law
                # forces alpha to 1 at every promoted pixel, so the
                # opacity chain cannot reach the picture through the
                # frame pass -- it is inert here by construction
                continue
        if stipple_mode and name == 'opacity':
            # Screen Door: opacity feeds the ordered threshold, not a
            # blend -- the frame pass emits the CPU's own chain (clamp,
            # hard cutoff, then keep-or-drop against the very threshold
            # map the CPU tiles). A CONSTANT opacity bakes; the
            # constancy loop below still refuses a varying one unless
            # the graph computes it per pixel, which stays refused here
            continue
        field = getattr(surf, name, None)
        if field is None:
            continue
        if float(np.abs(np.asarray(field) - inert).max()) > 1e-4:
            return None, None, f'the material uses {name}, which needs the ' \
                               f'alpha compositing the deferred target ' \
                               f'does not do (Transparency NONE shades it)'
    # (R213: Opacity is a per-pixel socket now -- a linked chain is
    # emitted and both devices threshold the same per-pixel alpha; an
    # opacity varying WITHOUT a granted chain still refuses through the
    # BAKE_FIELDS constancy rule below)

    bake = {'__rate': rate, '__model': model}
    if rate != 'PIXEL':
        # R251 (MAT-A): the period items' CPU gates (a linked DS Toon
        # Size, the Super FX palette / gamma gates) refuse the pass by
        # name with the CPU's own text; the DS table rides the bake
        from ..core import combine as _CB
        try:
            _tab = _CB.probe_gate(model, mat, st)
        except _CB.Refusal as _r:
            return None, None, f'{model}: {_r}'
        if _tab is not None:
            bake['__ds_table'] = tuple(float(v) for v in _tab)
    if rate == 'PIXEL' and model in SHADELESS_MODELS:
        bake['__shadeless'] = True
    if rate == 'PIXEL' and np.any(surf.fixed_shade > 0.5):
        # R252: fixed shading at the pixel rate IS the shadeless pass
        # (diffuse x level + emission, light_surface's early return);
        # the RenderWare prelight never reaches here (rate-fixed VERTEX)
        if not np.all(surf.fixed_shade > 0.5):
            return None, None, ('fixed shading varies across the frame; '
                                'the frame shades on the CPU')
        bake['__shadeless'] = True
    # R252: the Console node's combine-stage options (the texture op,
    # the Saturn half, the luma ramp, the PCX base, the plot's dither)
    # ride the bake for gpu/combine.recombine_lines
    bake['__console'] = _CBR.console_opts(mat) if mat is not None else {}
    if mat is not None and \
            str(getattr(mat, 'alpha_mode', 'BLEND')) == 'CLIP_BLEND':
        # R251 C031: the layer emit keeps the sub-threshold alpha
        bake['__clip_blend'] = True
    from .material import BAKE_FIELDS, per_pixel_fields
    # fields a linked master-node socket will compute per pixel are exempt
    # from the constancy rule -- varying is their whole point, and the
    # assembler emits the same chain the evaluator just ran
    perpix = set(per_pixel_fields(getattr(mat, 'graph', None)
                                  if mat is not None else None))
    for name in BAKE_FIELDS:
        if name == 'opacity' and name in perpix and stipple_mode:
            # R213 scope: the layer road takes the per-pixel Opacity
            # chain (compositing is continuous; an ulp is an ulp), but
            # Screen Door thresholds it against the ordered map -- a
            # keep/drop CLIFF where a driver's last-bit rounding flips
            # whole pixels. Cliffs refuse by name here.
            return None, None, ('a per-pixel Opacity under Screen Door '
                                'is a keep/drop cliff; the frame shades '
                                'on the CPU, by name')
        if name in perpix:
            continue
        ok, spread = _constant(getattr(surf, name))
        if not ok:
            return None, None, f'{name} varies across the frame ' \
                               f'(spread {spread:.4g}); only the base ' \
                               f'colour may vary per pixel'
        arr = np.asarray(getattr(surf, name))
        bake[name] = float(arr.reshape(arr.shape[0], -1)[0, 0])
    for name in ('specular', 'emission') + EXTRA_COLORS:
        if name in perpix:
            continue
        if name == route_slot:
            # the routed chain IS the specular colour (or the emission):
            # the pass emits it per pixel, so its variation is the whole
            # point
            continue
        field = getattr(surf, name, None)
        if field is None:
            continue
        ok, spread = _constant(field)
        if not ok:
            return None, None, f'{name} varies across the frame'
        bake[name] = tuple(float(v) for v in np.asarray(field)[0])
    for name in EXTRA_SCALARS:
        field = getattr(surf, name, None)
        if field is None:
            continue
        ok, spread = _constant(field)
        if not ok:
            return None, None, f'{name} varies across the frame; only the '                                f'base colour may vary per pixel'
        arr = np.asarray(field)
        bake[name] = float(arr.reshape(-1)[0])
    ok, _spread = _constant(surf.ambient)
    if not ok:
        return None, None, 'ambient level varies across the frame'
    bake['ambient'] = float(np.asarray(surf.ambient)[0])
    if mat is not None and not mat.graph:
        bake['diffuse'] = tuple(float(v) for v in np.asarray(surf.diffuse)[0])
    elif mat is None:
        bake['diffuse'] = tuple(float(v) for v in np.asarray(surf.diffuse)[0])
    # when the base colour happens to be flat -- graph or not -- remember
    # it: the refraction blend (rgb*(1-k) + hit*k*diffuse) needs the
    # PRIMARY pixel's diffuse as a constant, and a flat one qualifies a
    # material the general rule could not
    ok_d, _sd = _constant(surf.diffuse)
    if ok_d and surf.diffuse.shape[0]:
        bake['diffuse_flat'] = tuple(float(v)
                                     for v in np.asarray(surf.diffuse)[0])
    if route_slot in ('specular', 'emission'):
        # the specular / emission slot routing: the emitted chain becomes
        # s.specular (or the emission term), so s.diffuse must carry the
        # CPU's own untouched flat value as a constant -- and it must BE
        # flat, or the pass cannot represent the surface
        if not ok_d:
            _which = 'a glossy' if route_slot == 'specular' \
                else 'an emission'
            return None, None, (f'{_which}-routed graph varies its '
                                'diffuse per pixel; the material '
                                'shades on the CPU')
        bake['diffuse'] = tuple(float(v)
                                for v in np.asarray(surf.diffuse)[0])
        bake['__slot'] = route_slot
    if _sssp is not None and getattr(st, 'sss', True):
        # the assembler binds the tree texture and emits the diffuse
        # replacement (shade_lamp_loop's block); texfac shapes the col
        bake['__sss'] = {'texfac': float(_sssp.get('texfac', 0.0)),
                         'key': f'__sss_tree_{int(mi)}__'}
    # R164: the terminator fix and the object-colour modulation
    from ..core.render import bi_node_props as _bnp
    _bip = _bnp(mat) if mat is not None else None
    if _bip:
        if _bip.get('raybias') and st.shadows and \
                any(getattr(l, 'shadow', 'NONE') == 'RAY'
                    or str(getattr(st, 'shadow_default', '')) == 'RAY'
                    for l in job.lights):
            # R167: the RAYBIAS terminator fix HAS its GLSL twin now --
            # the per-face smooth proxy reads the stored face normal
            # from hal_triaux, the object's Auto Smooth threshold rides
            # a per-tri hal_sres texel, and the curve is the sbias
            # branch's, guarded like the CPU's _pcurve. (This refusal
            # was the field's 8:48 frame: THREE materials in
            # a 2013-era file carry MA_RAYBIAS, and the whole frame's
            # shading fell back to the CPU for a correction the GPU can
            # run exactly.) Secondary passes still refuse in the
            # assembler: ray hits carry no G-buffer triangle id to
            # fetch the texels by.
            if getattr(job.scene.mesh, 'face_normals', None) is None:
                return None, None, ('Ray Bias terminator correction '
                                    'needs stored face normals this '
                                    'mesh does not carry; the material '
                                    'shades on the CPU')
            bake['__raybias'] = True
        if _bip.get('use_obcolor'):
            _sss_done = _sssp is not None and (
                (getattr(job, 'sss_trees', None) or {}).get(int(mi))
                is not None or not getattr(st, 'sss', True))
            if not _sss_done:
                if any(nd.get('props', {}).get('use_transparency')
                       for nd in (mat.graph or {}).get('nodes',
                                                       {}).values()
                       if nd.get('bl_idname')
                       == 'HALCYON_BIMaterialNode'):
                    return None, None, ('Object Color with '
                                        'transparency modulates the '
                                        'alpha per object; the '
                                        'material shades on the CPU')
                colored = [
                    (i, tuple(np.clip(np.asarray(
                        getattr(o, 'color', (1, 1, 1, 1)),
                        np.float32)[:3], 0.0, None)))
                    for i, o in enumerate(
                        getattr(job.scene, 'objects', ()) or ())
                    if tuple(np.round(np.asarray(
                        getattr(o, 'color', (1, 1, 1, 1)),
                        np.float32)[:3], 6)) != (1.0, 1.0, 1.0)]
                if len(colored) > 24:
                    return None, None, (f'Object Color with '
                                        f'{len(colored)} coloured '
                                        'objects exceeds the ladder; '
                                        'the material shades on the '
                                        'CPU')
                if colored:
                    bake['__obcolor'] = colored
    if values is not None:
        # R255 (third reading): ...and what the sixteen fragments cannot
        # say. Every check above read the fields off the probed sample;
        # a field a shader node's own socket can move is one value THERE
        # and another where the sample did not look, or where the next
        # view of this plan does. Read from the tree (_socket_block,
        # through _socket_verdict), last, so what the sample does show
        # keeps the words it had
        _mesh = getattr(job.scene, 'mesh', None)
        _blk, _plain = _socket_verdict(
            mat.graph, values, mat, st, job.textures,
            getattr(_mesh, 'colors', None) is not None, perpix, route_slot,
            (getattr(job.scene, 'time', 0.0),
             getattr(job.scene, 'frame', 1)),
            # (a vertex- or face-rate pass is handed its alpha's Opacity
            # and nothing else of the bake: the corners carry the rest)
            corner=None if rate == 'PIXEL' else _corner_reads(st, mat))
        if _blk is not None:
            return None, None, _blk
        if not _plain:
            # the flat base colour the refraction blend is handed (above)
            # is the sample's word too: a colour the tree says can vary
            # is not flat because sixteen fragments agreed on it
            bake.pop('diffuse_flat', None)
    return bake, idx, None


def _env_world(job):
    """(spec, why) for the environment-reflection term's world.

    The spec mirrors `world_color`'s own branch order for the plain NODES
    path: env texture, then the two-colour blend, then the solid colour.
    Anything richer -- an active sky mode, a world node graph, the ground
    plane -- returns a reason instead, and a reflective material under it
    shades on the CPU. A missing world reflects black on the CPU, which is
    the same as emitting nothing.
    """
    world = getattr(job.scene, 'world', None)
    if world is None:
        return None, None                     # env is zeros: emit nothing
    mode = str(getattr(world, 'mode', 'NODES'))
    if mode in ('SOLID', 'GRADIENT', 'BANDS'):
        # the simple sky modes are closed-form arithmetic on the ray's z --
        # exactly `sky.solid/gradient/bands`, portable to the shader with
        # every constant baked. Rotation is a no-op here (it spins x and y,
        # these read only z), strength multiplies at the end as evaluate()
        # does, and the ground PLANE (a traced surface) still refuses.
        if getattr(world, 'ground_plane', False):
            return None, 'the ground plane is not in the deferred pass yet'
        strength = float(getattr(world, 'strength', 1.0))
        if mode == 'SOLID':
            return ('SKY_SOLID',
                    tuple(float(c) * strength
                          for c in getattr(world, 'color', (0, 0, 0)))), None
        spec = {
            'horizon': tuple(float(v) for v in world.horizon),
            'zenith': tuple(float(v) for v in world.zenith),
            'ground': tuple(float(v) for v in
                            getattr(world, 'ground_color', (0, 0, 0))),
            'height': float(getattr(world, 'horizon_height', 0.0)),
            'falloff': max(float(getattr(world, 'gradient_falloff', 1.0)),
                           0.01),
            'blend': str(getattr(world, 'blend_mode', 'LINEAR')),
            'show_ground': bool(getattr(world, 'show_ground', False)),
            'strength': strength,
        }
        if mode == 'BANDS':
            spec['steps'] = max(int(getattr(world, 'band_count', 8)), 1)
            spec['soft'] = float(np.clip(getattr(world, 'band_softness',
                                                 0.0), 0.0, 1.0))
        return ('SKY_BANDS' if mode == 'BANDS' else 'SKY_GRAD', spec), None
    if mode in ('STARFIELD', 'BRYCE', 'PHYSICAL', 'HDRI', 'PAINTED',
                'CUBEMAP'):          # R253: the skybox is an environment
        # rich skies take the CPU-composite path: the env term is the
        # LAST rgb term the CPU adds (fog frames refuse), and every
        # pixel it applies to is CPU-known -- so the renderer evaluates
        # its own world along the reflected rays and the composite adds
        # it after readback. Exact for ANY world, by construction.
        return ('CPU',), None
    if getattr(world, 'graph', None):
        return ('CPU',), None
    if getattr(world, 'ground_plane', False):
        return ('CPU',), None
    env_img = getattr(world, 'env_image', None)
    if env_img is not None:
        key = getattr(env_img, 'name', None)
        tex = (job.textures or {}).get(key) or \
            (job.textures or {}).get('world_env')
        if tex is None:
            return ('CPU',), None
        tkey = key if key in (job.textures or {}) else 'world_env'
        kind = 'MIRRORBALL' if str(getattr(world, 'env_mapping', '')) == \
            'MIRRORBALL' else 'EQUIRECT'
        return (kind, tkey), None
    if getattr(world, 'sky_blend', False):
        return ('BLEND', tuple(float(v) for v in world.horizon),
                tuple(float(v) for v in world.zenith)), None
    return ('SOLID', tuple(float(v)
                           for v in getattr(world, 'color', (0, 0, 0)))), None


def _sample_pass(job):
    """The index of the pass this frame is inside an averaging road (an
    accumulation or lens pass, a motion-blur slice; 0 outside one), as
    the float the hal_spass scalar carries. The soft-ray pattern adds it
    to its salt on both roads (core/lights.soft_ray_salt), so the passes
    of one frame trace different rays through ONE plan."""
    return float(int(getattr(job.settings, '_sample_pass', 0) or 0))


def _shadow_meta(light, st, bvh=None, want_atlas=True):
    """(meta, atlas, why) for one light's shadow term.

    (None, None, None) means the light casts no shadow and needs no code --
    which must mean the CPU also treats it as fully lit, or the frame does
    not qualify. The meta carries everything `_shadow_function` emits and
    everything `material.pack_light_texels` packs for it; for a mapped
    light the atlas is the depth data, one cell per cube face, as
    (key, build, stamp) -- `want_atlas=False` skips it (the plan
    signature reads structure only and must not digest a map). A ray
    light needs no atlas of its own -- the BVH textures are shared and the
    caller packs them once for the frame.
    """
    from ..core.lights import CubeShadow, ShadowMap

    if not getattr(st, 'shadows', True) or \
            getattr(light, 'shadow', 'MAP') == 'NONE':
        return None, None, None
    if getattr(light, 'type', '') == 'HEMI':
        # BI never shadowed hemi lamps and the CPU's visibility()
        # returns unconditional ones for them -- a tap here referenced
        # variables the HEMI branch never declares (latent compile
        # break, found by the R164 phongcorr test)
        return None, None, None
    mode = light.shadow if st.shadow_default == 'PER_LIGHT' else \
        st.shadow_default
    # R251 C052: PLANAR before the ray fallback, the CPU's `visibility`
    # gate exactly (the polygon is a readback edit, not a lighting term)
    if mode in ('NONE', 'PLANAR'):
        return None, None, None
    sm = getattr(light, 'shadow_map', None)
    # the CPU's gate exactly: ray_shadows is the master switch for traced
    # shadows, RAY mode included (see lights.shadow)
    if getattr(st, 'ray_shadows', True) and (
            mode == 'RAY' or (sm is None and bvh is not None)):
        # R208: the caster mask (Material.cast_shadow and friends) is a
        # BVH cast filter on the CPU; the GLSL any-hit has no filter,
        # so a frame with excluded casters routes its ray shadows to
        # the CPU by name rather than shadowing with the wrong casters
        if getattr(st, '_shadow_cast_tri', None) is not None:
            return None, None, ('a material or object opts out of '
                                'shadow casting; ray shadows honour '
                                'the caster mask on the CPU')
        # exactly `visibility`'s RAY branch, decided per light
        if bvh is None:
            # the CPU only builds a BVH for shadow_default RAY (or the ray
            # features the plan has already refused), and without one the
            # RAY branch returns fully lit. Mirror that: no shadow term.
            return None, None, None
        kind = str(getattr(light, 'type', 'POINT')).upper()
        area = None
        if kind == 'AREA':
            asz = getattr(light, 'area_size', (0.0, 0.0))
            hx, hy = float(asz[0]) * 0.5, float(asz[1]) * 0.5
            soft_on = hx > 0.0 or hy > 0.0
            if soft_on:
                ax = np.asarray(getattr(light, 'area_x', (1, 0, 0)),
                                np.float32)
                ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
                ay = np.asarray(getattr(light, 'area_y', (0, 1, 0)),
                                np.float32)
                ay = ay / max(float(np.linalg.norm(ay)), 1e-9)
                area = {'pos': tuple(float(v) for v in light.position),
                        'ax': tuple(float(v) for v in ax),
                        'ay': tuple(float(v) for v in ay),
                        'hx': hx, 'hy': hy,
                        'disk': str(getattr(light, 'area_shape', 'SQUARE'))
                        in ('DISK', 'ELLIPSE')}
        else:
            soft_on = float(getattr(light, 'radius', 0.0)) > 0.0
        from ..core.lights import shadow_sample_count as _ssc
        samples = _ssc(light, st) if soft_on else 1
        # soft ray shadows travel now: the jitter is a pure function of
        # (pixel, sample, light, seed) through the pattern hash and the
        # shared unit-circle table, so both devices draw the SAME rays.
        # SUN carries its size as an ANGLE and AREA as its rectangle --
        # the same per-kind meaning visibility() gives them on the CPU
        meta = {'ray': True,
                'bias': max(float(getattr(st, 'ray_bias', 1e-3)), 1e-4),
                'radius': float(getattr(light, 'radius', 0.0)),
                'kind': kind, 'area': area,
                'samples': int(samples),
                # the lamp's Density lightens a traced shadow as it
                # lightens a mapped one (the CPU's RAY branch)
                'density': float(getattr(light, 'shadow_density', 1.0))}
        return meta, None, None
    if sm is None:
        # the CPU treats a missing map as lit (the ray fallback above
        # already had its chance)
        return None, None, None
    if isinstance(sm, CubeShadow):
        faces_sm = list(sm.faces)
        grid = (3, 2)
        origin = sm.origin
    elif isinstance(sm, ShadowMap):
        faces_sm = [sm]
        grid = (1, 1)
        origin = sm.origin
    else:
        return None, None, f'unknown shadow map type {type(sm).__name__}'
    first = faces_sm[0]
    size = int(first.size)
    # R251 C117: Woo's MIDPOINT map -- the texels are the halfway point
    # between the two nearest casters, and the compare carries no bias
    # and no normal offset (the CPU's `visibility` rule, one resolve)
    from ..core.lights import midpoint_map as _midpoint_map
    from ..core.lights import shadow_sample_count as _shadow_sample_count
    mid = bool(_midpoint_map(light, st))

    # the atlas: this lamp's depth texels, one cell per face, ONE channel
    # (the pack uploads as R32F). Its identity is split in two. The KEY
    # is the layout -- size, grid, depth rule -- and stays the same while
    # the plan does; the STAMP is an exact digest of every depth texel
    # (`map_digest`), so the device replaces its one resident atlas when
    # a texel changed and never keeps an old one. The key used to carry
    # the sum of every 23rd row: a caster sliding along the rows, or a
    # small one between the sampled rows, kept the key, and the device
    # drew the shadow where the caster used to be
    key = ('shadow', size, grid, 'MID' if mid else 'CLS')
    stamp = tuple(map_digest(f) for f in faces_sm) if want_atlas else None
    # a SIZED lamp (Radius, a Sun's Angle, an Area's Size) measures its
    # penumbra per fragment (gpu/softmap.py, the twin of core/softmap.py).
    # The depth texels are the same either way; the one thing the sized
    # lookup reads beside them is the map's nearest depth, a VALUE that
    # rides the lamp's texels like everything else the lookup reads
    from ..core import softmap as _softmap
    # the user's Softness in texels (the lamp's own dial multiplies the
    # render's); the lamp's size is no part of it. Above one texel it
    # sends a lamp of size 0 through the sized lookup too, with no lamp
    # term (`softmap.zero_shape`, the CPU's own rule)
    soft = max(float(getattr(light, 'shadow_softness', 1.0))
               * float(st.shadow_softness), 0.0)
    shape = _softmap.lookup_shape(light, _shadow_sample_count(light, st),
                                  soft)

    # a lamp on the per-receiver lookup carries its map's REACH PYRAMID
    # under its depth cells: one block per face, on the faces' own grid
    # (`softmap.map_pyramid`, laid out by `softmap.pyr_layout`). The
    # rows are derived from the depth texels alone, so the digests above
    # still identify every texel of the band; that the rows EXIST is
    # layout, and the key says so
    pyr_rows = 0
    if shape is not None:
        key = key + ('PYR',)
        pyr_rows = int(_softmap.pyr_layout(size)['h']) * grid[1]

    def build(_faces=faces_sm, _size=size, _grid=grid,
              _pyr=sm if shape is not None else None):
        rows = _size * _grid[1]
        lay = _softmap.pyr_layout(_size) if _pyr is not None else None
        atlas = np.zeros((rows + (lay['h'] * _grid[1] if lay else 0),
                          _size * _grid[0]), np.float32)
        for fi, f in enumerate(_faces):
            cy, cx = (fi // _grid[0]) * _size, (fi % _grid[0]) * _size
            atlas[cy:cy + _size, cx:cx + _size] = f.depth
        if lay is not None:
            for fi, blk in enumerate(_softmap.map_pyramid(_pyr)):
                py = rows + (fi // _grid[0]) * lay['h']
                px = (fi % _grid[0]) * lay['w']
                atlas[py:py + lay['h'], px:px + lay['w']] = blk
        return atlas

    bias = float(getattr(light, 'shadow_bias', 0.0) or st.shadow_bias)
    if mid:
        bias = 0.0
    # the CPU's own rule for a scene smaller than a unit
    bias = _softmap.scene_bias(sm, bias)
    meta = {
        'faces': [{'vp': np.asarray(f.vp, np.float32)} for f in faces_sm],
        'size': size, 'near': float(first.near), 'far': float(first.far),
        'persp': bool(first.persp), 'extent': float(first.extent),
        'origin': tuple(float(v) for v in origin), 'grid': grid,
        'bias': bias, 'softness': soft,
        'density': float(getattr(light, 'shadow_density', 1.0)),
        'midpoint': mid,
        # the lamp's own Samples (0 = the render's): the tap unroll
        'samples': int(_shadow_sample_count(light, st)),
    }
    if shape is not None:
        meta['soft'] = {'shape': shape,
                        'axes': [_softmap.face_axes(f) for f in faces_sm],
                        'd_min': float(_softmap.map_d_min(sm))}
        # the rows its reach pyramid adds to the lamp's band of the pack
        meta['pyr_rows'] = pyr_rows
    return meta, ((key, build, stamp) if want_atlas else None), None


def map_digest(face):
    """An exact content digest of one baked map's depth texels, computed
    once per BAKED map and parked on it (`ShadowMap.digest`): a map the
    CPU's cache serves again keeps it, and a re-baked map with the same
    texels gets the same one. One pass over the bytes against a bake
    that costs far more."""
    d = getattr(face, 'digest', None)
    if d is None:
        d = (int(face.size), _content_digest(face.depth))
        try:
            face.digest = d
        except AttributeError:
            pass
    return d


def _shadow_struct(meta, why=None):
    """What of one lamp's shadow meta is STRUCTURE: everything that
    changes the emitted source, and none of the values (they ride
    hal_lights, `material.pack_light_texels`). This is the plan
    signature's whole view of a lamp's shadow, so a moved lamp, a
    dragged size, Softness, Bias or Density and a moved caster all hit
    the cached plan."""
    if why is not None:
        return ('refused', str(why))
    if meta is None:
        return None
    if meta.get('ray'):
        from ..core.lights import sun_soft_law
        area = meta.get('area')
        soft_ray = int(meta.get('samples', 1)) > 1
        return ('ray', str(meta.get('kind')), int(meta.get('samples', 1)),
                sun_soft_law(meta['radius'])[0]
                if soft_ray and str(meta.get('kind')) == 'SUN' else None,
                None if area is None else bool(area['disk']),
                float(meta.get('density', 1.0)) != 1.0)
    soft = meta.get('soft')
    return ('map', len(meta['faces']), int(meta['size']),
            bool(meta['persp']), tuple(meta['grid']),
            bool(meta.get('midpoint')), int(meta.get('samples', 1)),
            None if soft is None else str(soft['shape']['kind']))


def _shadow_pack(shadows, parts):
    """The ONE combined atlas of every mapped lamp, stacked by rows:
    assigns each lamp's row offset (`meta['voff']`) and returns the
    hal_shadowpack entry (key, build, stamp), or None without a mapped
    lamp. `parts` is [(light index, (key, build, stamp))].

    Eight per-light samplers put the field's heavier materials AT the
    16-sampler fragment cliff (12 material samplers + the G-buffer's
    three), and the real driver rejected the compile: 'the driver
    rejected <material>: HAL_MAT_1: CreateInfo failed'. Packing costs
    one added row offset per light and frees seven sampler slots on an
    eight-light scene.

    The key is the pack's LAYOUT and the stamp its content (every map's
    digest): `device.upload_cached` keeps one resident pack per layout
    and replaces it when a map changed (the R251 C015 stamp rule). The
    plan build and the plan-cache hit both come through here, so a hit
    always carries the CURRENT maps. The pack is one channel of float32
    (the device uploads a 2D array as R32F): a quarter of the bytes the
    RGBA pack held, three channels of which were zeros."""
    if not parts:
        return None
    voff = 0
    keys, stamps, packs = [], [], []
    for i, (akey, abuild, astamp) in parts:
        m = shadows[i]
        # the lamp's band: its depth cells, then the rows of its reach
        # pyramid when it takes the per-receiver lookup
        ph = int(m['size']) * int(m['grid'][1]) + int(m.get('pyr_rows', 0))
        pw = int(m['size']) * int(m['grid'][0])
        m['voff'] = voff
        keys.append(akey)
        stamps.append(astamp)
        packs.append((voff, ph, pw, abuild))
        voff += ph
    total_h = voff
    total_w = max(pw for _v, _h, pw, _b in packs)

    def build_pack(_packs=tuple(packs), _th=total_h, _tw=total_w):
        out = np.zeros((_th, _tw), np.float32)
        for v, ph, pw, b in _packs:
            out[v:v + ph, :pw] = b()[:, :pw]
        return out

    return (('shadowpack',) + tuple(keys), build_pack, tuple(stamps))


def _light_sig(l):
    """One light's contribution to the plan signature.

    R169: the light's tweakable VALUES -- position, direction, colour,
    energy, spot cone, decay distances, the Negative sign -- ride the
    hal_lights texture now and are deliberately ABSENT here, so a lamp
    edit is a plan-cache HIT plus a texel re-upload instead of the
    recompile storm the field measured at 45 seconds per viewport
    refine. What stays is STRUCTURE: everything that changes the
    emitted source. One exception keeps its values: a cookie light
    bakes its projection axes from the direction.

    R254: a lamp's SHADOW values left too. A MAP-shadowed light used to
    bake its light-space matrices, Bias, Softness and Density into the
    shadow function, a traced one its Radius (a Sun's Angle, an Area's
    rectangle), and every lamp its Shadow Colour into the light block:
    nudging a mapped lamp, or one tick of any of those sliders,
    recompiled every material pass where a traced lamp's move compiled
    nothing. They ride hal_lights now (texels 12-15 and the tail,
    `material.pack_light_texels`); what stays here is whether each
    block EXISTS, and `_plan_sig` adds the shadow's own structure
    (`_shadow_struct`). With SHADOW_TEXELS off the values bake as they
    did and the plan signature carries the packed bytes instead.
    """
    import numpy as np
    t = lambda v: tuple(round(float(x), 6) for x in v)
    spotsi = float(np.cos(float(getattr(l, 'spot_size', 0.0)) * 0.5))
    # R254: whether a blend band EXISTS is structure, and the band is
    # Blend's or the Hotspot's (a hotspot dragged onto the cone edge
    # closes it: the hard-edge block)
    if float(getattr(l, 'hotspot', 0.0) or 0.0) > 0.0:
        from ..core.lights import spot_blend_band
        spotbl = spot_blend_band(l, spotsi)
    else:
        spotbl = (1.0 - spotsi) * float(getattr(l, 'spot_blend', 0.0))
    baked_map = getattr(l, 'shadow_map', None) is not None
    cookie = getattr(l, 'cookie', None)
    sig = (l.type,
           getattr(l, 'decay', 'DEFAULT'),
           # attenuation STRUCTURE: which factors exist (their widths
           # and distances are texels)
           float(getattr(l, 'decay_start', 0.0)) > 0.0,
           float(getattr(l, 'decay_ld1', 0.0) or 0.0) > 0.0,
           float(getattr(l, 'decay_ld2', 0.0) or 0.0) > 0.0,
           bool(getattr(l, 'bi_sphere', False)),
           spotbl != 0.0,
           getattr(l, 'shadow', 'MAP'),
           # per-lobe gates emit different blocks (and were MISSING
           # from the old signature -- a latent stale-plan bug, fixed
           # in passing)
           bool(getattr(l, 'affect_diffuse', True)),
           bool(getattr(l, 'affect_specular', True)),
           bool(getattr(l, 'specular_only', False)),
           bool(getattr(l, 'diffuse_only', False)),
           # R251 LIGHT-B1: the only-shadow block (F014), the cone law
           # and whether its exponent is nonzero (F012), the screen
           # spot (F015) each emit a different block -- structure
           bool(getattr(l, 'only_shadow', False)),
           str(getattr(l, 'spot_law', 'BLENDER') or 'BLENDER'),
           float(getattr(l, 'spot_exponent', 0.0) or 0.0) != 0.0,
           bool(getattr(l, 'screen_spot', False)),
           # light linking bakes a per-light object ladder into the
           # pass source (R78: a bake the plan reads MUST be in the
           # signature)
           tuple(sorted(getattr(l, 'exclude_objects', ()) or ())),
           str(getattr(l, 'exclude_mode', 'EXCLUDE')),
           # whether the lamp HAS a size is structure (the soft-ray
           # unroll, the sized map lookup); the size is a texel
           float(getattr(l, 'radius', 0.0) or 0.0) > 0.0,
           # a traced shadow emits its Density term only off 1.0 (the
           # value is a texel; a mapped shadow always carries the term)
           float(getattr(l, 'shadow_density', 1.0)) != 1.0,
           # the lamp's own Samples override sizes that unroll (0 =
           # the render's, which the plan signature already carries)
           int(getattr(l, 'shadow_samples', 0) or 0),
           # the Shadow Colour's term exists only off black (a texel)
           max(tuple(getattr(l, 'shadow_color', (0.0, 0.0, 0.0))
                     or (0.0, 0.0, 0.0))) > 0.0,
           # R253 light options: the four STRUCTURE bits -- a Square
           # cone, a non-white specular tint, a non-black hemi ground
           # and a live Near Attenuation pair each emit a block; their
           # VALUES (the tint, the ground, the distances, the frame)
           # are texels 8-11 and never appear here. The light style's
           # gain is folded into the energy texel (no bit at all)
           bool(getattr(l, 'spot_square', False)),
           tuple(float(v) for v in (getattr(l, 'specular_color',
                                            (1.0, 1.0, 1.0))
                                    or (1.0, 1.0, 1.0))) != (1.0, 1.0, 1.0),
           max(tuple(getattr(l, 'hemi_ground', (0.0, 0.0, 0.0))
                     or (0.0, 0.0, 0.0))) > 0.0,
           float(getattr(l, 'decay_near_end', 0.0) or 0.0)
           > float(getattr(l, 'decay_near_start', 0.0) or 0.0))
    from ..core import lights as _LIs
    _squeezed = _LIs.spot_scale_on(l)
    if _squeezed:
        # R254: an elliptical cone emits its own block (structure); the
        # squeeze itself is texels 10.w / 11.w. Appended only when it
        # is on, so every round lamp keeps the signature it had
        sig += ('spot_scale',)
    if str(getattr(l, 'type', '')).upper() == 'AREA':
        # the rectangle -- centre, axes, half-sizes -- rides texels
        # (14, 15 and the tail) for the soft-ray twin and the form
        # factor alike. Structure: whether it has a size at all, the
        # shape (a rectangle's four corners or a round shape's
        # polygon), and whether the form factor's Gamma pow exists
        asz = tuple(getattr(l, 'area_size', (0.0, 0.0)) or (0.0, 0.0))
        sig += ('area',
                max(float(v) for v in asz[:2]) > 0.0 if asz else False,
                str(getattr(l, 'area_shape', 'SQUARE')),
                abs(float(getattr(l, 'area_gamma', 1.0) or 1.0) - 1.0)
                > 1e-9)
    if baked_map:
        # the light-space matrices, clip planes, Bias, Softness and
        # Density ride the tail texels: a moved lamp re-uploads its
        # atlas and its texels and re-plans nothing
        sig += ('map',
                # R251 C117: the per-lamp Map Depth override changes
                # the emitted offset line
                str(getattr(l, 'shadow_map_depth', 'INHERIT')))
    if cookie is not None:
        # a projected texture bakes its frame, strength and size into
        # the pass, and its pixels ride the upload cache: swap or edit
        # the image and the plan must rebuild. R219: the roll axes are
        # baked literals too (rolling a lamp about its beam kept the
        # direction and served a stale frame -- fixed in passing), and
        # the extension/filter choices change the emitted lookup
        sig += ('cookie',
                t(getattr(l, 'direction', (0, 0, -1))),
                t(getattr(l, 'frame_x', None) or (0.0,)),
                t(getattr(l, 'frame_y', None) or (0.0,)),
                round(float(getattr(l, 'cookie_strength', 1.0)), 6),
                round(float(getattr(l, 'cookie_scale', 10.0)), 6),
                str(getattr(l, 'cookie_extend', 'AUTO') or 'AUTO'),
                str(getattr(l, 'cookie_filter', 'BILINEAR')
                    or 'BILINEAR'),
                _cookie_sig(l),
                # R254: a SPOT's lookup bakes 2 tan(spot_size / 2) as a
                # literal and its atlas carries the size blur over it;
                # without a baked map (ray-traced shadows, shadows off)
                # the Spot Size was in no part of the signature and a
                # narrowed cone kept the old projection scale
                round(float(getattr(l, 'spot_size', 0.0)), 6)
                if str(getattr(l, 'type', '')).upper() == 'SPOT' else 0.0,
                # an AREA lamp's lookup bakes its two sides as the
                # image's extent (they left the 'area' group above,
                # where a texel carries them for the rectangle itself)
                t(getattr(l, 'area_size', (0.0, 0.0)) or (0.0, 0.0))
                if str(getattr(l, 'type', '')).upper() == 'AREA' else (),
                # the projected image is blurred by the lamp's SOURCE
                # size (LI.cookie_blur_uv) and the prepared pixels are
                # held by the plan: the size stays a value here for a
                # cookie lamp (a re-plan with the same sources: a new
                # image upload, no compile)
                round(float(getattr(l, 'radius', 0.0) or 0.0), 6),
                # R253 (G): the uv transform is baked as literals into
                # the lookup function (the cookie road's convention)
                t(getattr(l, 'cookie_offset', (0.0, 0.0)) or (0.0, 0.0)),
                t(getattr(l, 'cookie_tile', (1.0, 1.0)) or (1.0, 1.0)),
                round(float(getattr(l, 'cookie_rotation', 0.0) or 0.0), 6))
        if _squeezed:
            # R254: a squeezed Spot bakes its slide axes with the
            # squeeze folded in (cookie_spot_axes) -- a baked value
            sig += (t(l.spot_scale),)
    return sig


def _cookie_sig(l):
    """R254: the cookie image's part of the plan signature -- its size
    and a fingerprint of EVERY texel (LI.cookie_fingerprint, taken
    fresh on each plan). It was the sum of every 7th texel: a flipped
    64 px slide or a painted detail between the samples was a plan-cache
    hit and the device kept the old image."""
    px = getattr(getattr(l, 'cookie', None), 'pixels',
                 getattr(l, 'cookie', None))
    try:
        from ..core.lights import cookie_fingerprint
        shape = np.shape(px)
        return (shape[1], shape[0], cookie_fingerprint(l, fresh=True))
    except Exception:                                           # noqa: BLE001
        return None


def _mat_sig(m):
    if m is None:
        return None
    t = lambda v: tuple(round(float(x), 6) for x in v)
    graph = getattr(m, 'graph', None)
    return (m.name, getattr(m, 'model', None), t(m.diffuse), t(m.specular),
            round(float(m.diffuse_level), 6), round(float(m.specular_level), 6),
            round(float(m.glossiness), 6), round(float(m.roughness), 6),
            round(float(m.ambient_level), 6), round(float(m.opacity), 6),
            round(float(getattr(m, 'reflect_level', 0.0)), 6),
            round(float(getattr(m, 'emission_level', 0.0)), 6),
            round(float(getattr(m, 'ior', 1.45)), 6),
            # R251 (transparency pack): the per-material blend equation
            # and the alpha road are plan gates (Env hole, Clip+Blend)
            str(getattr(m, 'blend_mode', 'INHERIT')),
            str(getattr(m, 'alpha_mode', 'BLEND')),
            hash(repr(graph)) if graph else None)


#: R216: node types whose output moves with the CLOCK. A material
#: carrying one bakes probed constants (a rim colour fed by an
#: Oscillator, a matcap crossfaded by Frame Blend) that are only right
#: for the frame that probed them -- so the plan signature gains the
#: frame for such scenes, values re-probe, and the SOURCES stay
#: byte-identical (they carry texels, not literals): fresh values,
#: zero recompiles. The field's report: "fresnel/rimlight/matcap
#: colors don't update every frame".
_TIME_NODES = frozenset({
    'HALCYON_TimerNode', 'HALCYON_OscillatorNode', 'HALCYON_CounterNode',
    'HALCYON_PulseNode', 'HALCYON_WobbleNode', 'HALCYON_FrameBlendNode',
    'HALCYON_OnFrameNode', 'HALCYON_ColorCycleNode',
    'HALCYON_FlipbookNode', 'HALCYON_StepTimeNode', 'HALCYON_WaveNode',
    'HALCYON_ScrollNode'})
#: these honour an 'animate' prop (default on)
_TIME_NODES_ANIMATE = frozenset({
    'HALCYON_StaticNode', 'HALCYON_WaterNode', 'HALCYON_CausticsNode',
    'HALCYON_PlasmaNode', 'HALCYON_RipplesNode', 'HALCYON_UVWaveNode',
    'HALCYON_RippleWarpNode', 'HALCYON_WaveWarpNode',
    'HALCYON_OrbitNode', 'HALCYON_SpinNode',
    # R251 C099 (MAT-B): Shimmer re-randomises per frame (its prop is
    # named `animate` so this check reads it as it stands)
    'HALCYON_ImagineRoughnessNode'})


def _scene_time_dependent(scene):
    for m in (getattr(scene, 'materials', ()) or ()):
        g = getattr(m, 'graph', None)
        if not g:
            continue
        for nd in (g.get('nodes', {}) or {}).values():
            bid = nd.get('bl_idname', '')
            if bid in _TIME_NODES:
                return True
            if bid in _TIME_NODES_ANIMATE and \
                    (nd.get('props') or {}).get('animate', True):
                return True
    return False


def _vote_sig(job):
    """What each material's lobe vote NAMES from this frame's view, for the
    materials where that can change with the view (material.lobe_vote_gate:
    two or more master shaders under a weight per pixel); None for every
    other material, whose vote is not read. R255 (second review).

    closure_to_surface names what it cannot blend between master lobes --
    the model, the python extras, the normal's carrier, Faceted -- by the
    HEAVIEST lobe of a vote over the material's own surface, and
    ShadeJob.lobe_rank reads that vote through the job's context, the eye
    included. Under a Max Double Sided or a factor that reads the view it
    is one answer per material PER VIEW, and the plan, which holds no
    camera, served the first view's to every later one: Max Double Sided
    (Phong, Toon) on the demo Box, planned from straight above and seen
    from the diagonal, 1.449 from the CPU's frame on 942 pixels, with each
    view right alone. So the camera stays out of the signature and its
    answer to the vote goes in: the ORDER of the master lobes by weight
    (heaviest first, ties in closure order as the CPU's max() takes them)
    and whether a plain glossy side outvotes them. A view that votes
    otherwise is another plan, probed again; the real-time road's moving
    frame asks with hit_only and hands such a view back by name.

    A vote that cannot be read (lobe_rank answers None and has said why)
    is the word 'unread': the CPU then votes batch by batch, which no
    plan can follow, and _probe_material refuses that material by name."""
    from .material import lobe_vote_gate
    out = []
    for m in (getattr(job.scene, 'materials', None) or ()):
        if not lobe_vote_gate(getattr(m, 'graph', None)):
            out.append(None)
            continue
        rank = job.lobe_rank(m)
        if not rank:
            out.append('unread')
            continue
        w = rank['masters']
        out.append((tuple(sorted(range(len(w)), key=lambda i: -w[i])),
                    bool(rank['spec'] > rank['hw'])))
    return tuple(out)


def _plan_sig(job, mkey):
    """Everything the plan depends on, cheap enough to compute per frame.

    The camera is deliberately absent: the sources no longer contain it, and
    the whole point of caching the plan is that an orbit re-plans nothing.
    (What the camera decides for a material's lobe VOTE is in: _vote_sig.)
    """
    st = job.settings
    scene = job.scene
    st_sig = tuple(getattr(st, n, None) for n in (
        'raytrace', 'ambient_occlusion', 'fog', 'shadows', 'shadow_default',
        'force_model', 'shading_rate', 'two_sided_lighting',
        # a GATE the plan reads MUST be in this signature, or a cache hit
        # walks straight past the refusal: the affine gate shipped outside
        # it, the field matrix ran 'texture NEAREST' first (same signature
        # once tex_perspective is invisible), and the affine row reused
        # the cached valid plan -- 0.835 over 1355 px, twice
        'tex_perspective',
        # the filter trio bakes into the mip samplers (R78's lesson: a
        # gate or bake the plan reads MUST be in this signature)
        'tex_aniso', 'tex_mip_bias', 'tex_mipmap',
        # R251 texture pack: the prep-time CONTENT laws (belt and braces
        # beside tex_sig's strided sum) and every sample-time dial that
        # sample_opts reads (gates of the emission site and of the aniso
        # rule on both roads)
        'tex_format', 'tex_tmem_format', 'tex_compress', 'tex_frac_bits',
        'tex_clamp_mode', 'tex_colorkey', 'tex_colorkey_range',
        'tex_mip_select', 'tex_lod_sharpen', 'tex_lod_source', 'tex_lod_k',
        'tex_lod_l',
        # R253: the Generated-coordinate road is a BAKE the plan reads
        # (the object-space line or the legacy world line); a moved
        # object re-plans through obgen_sig below (the baked frame, the
        # R253 review) and through _mesh_key's position digest
        'generated_space',
        # R251 material pack (MAT-B): the REYES snap is a gate AND a
        # bake (C119), and the keys the pack found missing -- the AA
        # pair (the internal size the grid is sized for), the palette
        # trio the Palette node bakes and the display pair the
        # specular-in-gamma road reads
        'shading_rate_area', 'aa_mode', 'aa_samples',
        'palette_mode', 'palette_size', 'palette_colors', 'gamma',
        'color_management',
        'transparency', 'env_reflection',
        # the Screen Door threshold map bakes from the pattern (R78: a
        # bake the plan reads MUST be in this signature)
        'stipple_pattern',
        'specular_in_gamma', 'clamp_specular', 'light_clamp',
        # R254: the render's Bias and Softness are VALUES (hal_lights
        # carries each lamp's resolved pair); which lookup a Softness
        # selects is structure and sits in shadow_sig below
        'light_falloff_default', 'shadow_samples',
        'tex_filter', 'max_lights', 'light_limit_mode',
        'global_ambient', 'global_ambient_level', 'default_model',
        'displacement_scale', 'normal_source', 'ray_shadows', 'ray_bias',
        'ray_reflection', 'ray_refraction', 'ray_depth',
        'ao_samples', 'ao_distance', 'ao_intensity', 'seed',
        # the radiosity gather bakes ALL of these (and its albedo table
        # follows the materials, which _mat_sig already fingerprints);
        # the blur pair GATES the plan (R78: a gate the plan reads must
        # be in the signature)
        'radiosity', 'radiosity_samples', 'radiosity_distance',
        'radiosity_intensity', 'radiosity_spacing', 'reflection_blur',
        'reflection_blur_samples',
        # the transparent-layer alpha chain bakes this cutoff
        'alpha_threshold',
        # R251 C117: the map depth changes the emitted offset line (a
        # bake the plan reads MUST be in this signature)
        'shadow_map_depth',
        # R251 (lighting): the fog block's STRUCTURE -- which hal_fog
        # branches a pass emits -- and the hal_fogtab sampler gate
        # (specular_viewer AXIS reads the same texture, F011)
        'fog_mode', 'fog_vertex', 'fog_height', 'fog_table', 'fog_dither',
        'fog_depth', 'specular_viewer',
        # R251 (LIGHT-B2 F020): crand's hash folds the frame in
        # (structure: the hal_frame uniform)
        'crand_per_frame',
        # R251 (MAT-A C049): the Super FX plot's supersample bake and
        # its palette / gamma GATES (a gate the plan reads MUST be here)
        'aa_mode', 'aa_samples', 'palette_mode', 'palette_size',
        'palette_colors', 'gamma', 'color_management')) + (
        int(getattr(st, 'fog_bands', 0) or 0) >= 2,
        # the module switch IS a gate the plan reads (B2)
        bool(FOG_ON_GPU))
    # R251 LIGHT-B1 (F015): whether the fog reads the screen-spot lobe
    st_sig = st_sig + (float(getattr(st, 'fog_spot', 0.0) or 0.0) > 0.0,)
    # R251 LIGHT-A2 (F004 / F005 / F008 / F006 / F010): the wave-2 fog
    # STRUCTURE -- which hal_fog branches a pass emits (core/fog.structure)
    st_sig = st_sig + (
        bool(getattr(st, 'fog_range_adjust', False)),
        bool(getattr(st, 'fog_face', False)),
        str(getattr(st, 'fog_color_source', 'FIXED')),
        float(getattr(st, 'fog_bank1_end', 0.0) or 0.0)
        > float(getattr(st, 'fog_bank1_start', 0.0) or 0.0),
        float(getattr(st, 'fog_turbulence', 0.0) or 0.0) > 0.0)
    # R253: the light-component passes GATE the plan (the refusal below
    # reads them): a gate the plan reads MUST be in this signature, or a
    # plan cached with them off walks past the refusal once they flip
    st_sig = st_sig + tuple(bool(getattr(st, n, False)) for n in (
        'pass_diffuse', 'pass_specular', 'pass_ambient', 'pass_emission',
        'pass_shadow', 'pass_ao', 'pass_color', 'pass_lights',
        'pass_mist', 'pass_environment', 'pass_beauty'))
    world = getattr(scene, 'world', None)
    world_sig = None
    if world is not None:
        world_sig = (tuple(getattr(world, 'ambient', (0, 0, 0))),
                     float(getattr(world, 'ambient_level', 0.0)),
                     # exposure bakes linfac/logfac into every pass
                     float(getattr(world, 'exposure', 0.0) or 0.0),
                     float(getattr(world, 'exposure_range', 1.0)
                           or 1.0),
                     # the environment-reflection term reads these; a sky
                     # edit must re-plan the reflective materials
                     str(getattr(world, 'mode', 'NODES')),
                     bool(getattr(world, 'sky_blend', False)),
                     tuple(getattr(world, 'color', (0, 0, 0))),
                     tuple(getattr(world, 'horizon', (0, 0, 0))),
                     tuple(getattr(world, 'zenith', (0, 0, 0))),
                     getattr(getattr(world, 'env_image', None), 'name', None),
                     str(getattr(world, 'env_mapping', '')),
                     bool(getattr(world, 'ground_plane', False)),
                     bool(getattr(world, 'graph', None)),
                     # the simple sky modes bake these into the env term
                     tuple(getattr(world, 'ground_color', (0, 0, 0))),
                     round(float(getattr(world, 'horizon_height', 0.0)), 6),
                     round(float(getattr(world, 'gradient_falloff', 1.0)), 6),
                     str(getattr(world, 'blend_mode', 'LINEAR')),
                     bool(getattr(world, 'show_ground', False)),
                     int(getattr(world, 'band_count', 8)),
                     round(float(getattr(world, 'band_softness', 0.0)), 6),
                     round(float(getattr(world, 'strength', 1.0)), 6))
    # R254: each lamp's shadow as STRUCTURE only (`_shadow_struct`): the
    # method, the map's size / grid / projection / depth rule, the tap
    # unroll, which lookup. The depth CONTENT is not here -- it used to
    # be, as the sum of every 23rd row, blind to a caster sliding along
    # the rows -- because a plan-cache hit rebuilds the hal_shadowpack
    # entry from the current maps under an exact content stamp
    # (`_shadow_pack`): a changed map can neither be missed nor cost a
    # re-plan
    _bvh = getattr(job, 'bvh', None)

    def _lamp_shadow(l):
        try:
            meta, _a, why = _shadow_meta(l, st, _bvh, want_atlas=False)
        except Exception as exc:                                # noqa: BLE001
            return ('error', str(exc))
        return _shadow_struct(meta, why)
    shadow_sig = tuple(_lamp_shadow(l) for l in scene.lights)
    if not SHADOW_TEXELS:
        # the literal road (the suite's A/B): every shadow value is
        # baked, so every one of them is in the signature -- as the very
        # bytes the texel road would upload
        shadow_sig = shadow_sig + (_shadow_value_bytes(job),)
    obcol_sig = tuple(
        tuple(np.round(np.asarray(getattr(o, 'color', (1, 1, 1, 1)),
                                  np.float32), 5))
        for o in (getattr(scene, 'objects', ()) or ()))
    # R253 (review): the per-object inverse rows and the Generated box
    # are BAKED into the pass as literals (hal_obj_rN, hal_lgen_lo /
    # span); a change that keeps the mesh key (a Texture Space edit, a
    # matrix handed without moving a vertex -- and, until the key's
    # position digest, any translation whose components cancel) must
    # re-plan, or the cache serves stale bits
    try:
        _g_lo, _g_span = job.object_generated_frame()
        obgen_sig = (np.asarray(_g_lo, np.float32).tobytes(),
                     np.asarray(_g_span, np.float32).tobytes(),
                     np.asarray(job.object_matrices(), np.float32).tobytes())
    except Exception:                                           # noqa: BLE001
        obgen_sig = None
    obcol_sig = obcol_sig + (obgen_sig,)
    # R216: image CONTENT joins the signature (a strided sum per image)
    # -- an image sequence advancing, or a repainted texture, must
    # re-plan so the mip atlases re-upload; a name alone hid both
    tex_sig = ()
    try:
        tex_sig = tuple(sorted(
            (str(k), float(np.asarray(v.pixels)[::173, ::173].sum()))
            for k, v in (getattr(job, 'textures', {}) or {}).items()
            if getattr(v, 'pixels', None) is not None))
    except Exception:                                           # noqa: BLE001
        tex_sig = ()
    clock = (int(getattr(scene, 'frame', 0)),
             round(float(getattr(scene, 'time', 0.0)), 6)) \
        if _scene_time_dependent(scene) else None
    return (mkey, st_sig, world_sig, shadow_sig, obcol_sig, tex_sig,
            clock,
            # whether a BVH exists decides the RAY branch (lit vs traced),
            # and its content is the mesh's, which mkey already fingerprints
            getattr(job, 'bvh', None) is not None,
            # the camera's POSITION stays out (an orbit re-plans nothing),
            # but its TYPE gates the backface override, so it is in
            str(getattr(getattr(scene, 'camera', None), 'type', 'PERSP')),
            # coded shaders may bake the frame size (vScreenUV/iResolution)
            (int(job.width), int(job.height)),
            tuple(_light_sig(l) for l in scene.lights),
            # R169: WHICH lights the max_lights cap selects (and their
            # order) is structure -- selection ranks by energy, and the
            # values left the per-light signatures, so the chosen SET
            # must be fingerprinted on its own or an energy tweak that
            # flips the cap's choice would reuse a plan indexed for
            # different lamps
            _selection_sig(scene, st),
            # R254: whether the ambient pool rides the hal_lights row
            # (and its value where a pass still bakes it)
            _ambient_sig(scene, st),
            tuple(_mat_sig(m) for m in scene.materials),
            # R255 (second review): what the lobe vote names from THIS
            # view, for the materials whose vote can follow the camera
            _vote_sig(job),
            tuple(sorted(job.textures or {})))


def _ambient_sig(scene, st):
    """How the plan carries the ambient lamps' share of the ambient pool.

    None for a scene without an ambient lamp (lights.is_ambient_lamp):
    its pool is the settings' Global Ambient and the world's ambient,
    both in the signature already, and the passes bake it as literals
    exactly as they did. With an ambient lamp the pool is a VALUE: the
    passes read the ambient tail of the hal_lights row (STRUCTURE, the
    one flag here), so a Power or colour edit of that lamp, or a step of
    its light style, is a cache hit plus the row's re-upload -- never a
    new plan, and never the stale ambient a hit used to draw (the pool
    was a literal no signature entry stood for). The radiosity gather is
    the one place that still bakes the pool (its sky term, in two
    functions of the pre-pass and the material pass): under Radiosity
    the pool's value joins the signature and an edit re-plans."""
    from .material import scene_ambient_lamps
    if not scene_ambient_lamps(scene):
        return None
    if not bool(getattr(st, 'radiosity', False)):
        return ('ambient tail',)
    from ..core import lights as LI
    try:
        return ('ambient tail',) + tuple(
            round(float(v), 6) for v in LI.ambient_light(scene, st))
    except Exception:                                           # noqa: BLE001
        return ('ambient tail', None)


def _selection_sig(scene, st):
    """The Light Limit's survivors as scene indices.

    R254: the selection comes back in scene order (LI.select_lights),
    so the SET printed here is also the ORDER the plan's light loop and
    the cache-hit texel repack run in. The old rank order was not in
    this signature: a Power edit that swapped two kept lamps of
    different kinds was a cache hit whose repack filled a spot's texels
    into a point lamp's block. Brightest does not read the camera, so
    an orbit still re-plans nothing; under Nearest (distance from the
    camera) a move that changes the kept set is a new plan, and only
    for a scene with more lamps than the limit."""
    from ..core import lights as LI
    try:
        sel = LI.frame_lights(scene, st)
        ids = {id(l) for l in sel}
        return tuple(i for i, l in enumerate(scene.lights)
                     if id(l) in ids)
    except Exception:                                           # noqa: BLE001
        return tuple(range(len(scene.lights or ())))


#: the last few plans, keyed by scene signature. A plan re-probes materials
#: through the CPU's closure path and assembles ~500-line sources; a held
#: still scene was paying that every frame, and it measured 4.4 ms of a
#: 14.3 ms warm frame at 480x360.
#: R174: material-value texels on/off (the test suite A/Bs this; there is
#: no user option -- the values are the same float32 bits either way)
MATERIAL_TEXELS = True


def _sampler_limit():
    """The driver's fragment-sampler limit, through the device layer."""
    from . import device
    return device.max_fragment_samplers()


def _pool_tag(tag, src, spec):
    """One shader NAME per distinct (source, interface) -- the pool.

    device.compile_dynamic caches on (name, hash(source)); with material
    values lifted into texels, same-structure materials produce
    byte-identical sources, and giving them the same NAME makes the
    whole pool one compile. The interface is hashed in defensively --
    equal sources imply equal declared uniforms, but a hash is cheaper
    than the proof staying true forever.

    R183: the digest is a STABLE hash, not Python's session-salted
    hash(). The salted name meant the same shader arrived under a NEW
    name every Blender session -- and the field paid the driver's full
    compile (~20 s) and pipeline build (~14 s) twice running for
    byte-identical sources. Whatever a driver or Blender keys its disk
    caches on, a name that never changes can only help -- and it makes
    console lines comparable across sessions."""
    import hashlib
    h = hashlib.blake2b(digest_size=8)
    h.update(src.encode('utf-8', 'replace'))
    for part in tuple(spec.get('samplers', ())) + ('|',) + \
            tuple(spec.get('floats', ())):
        h.update(str(part).encode('utf-8', 'replace'))
    return f'{tag}_P{h.hexdigest()}'


def _texel_key(arr):
    """R253 (review): a baked table as a part of its atlas's
    cached-upload key: its shape and a digest of every texel, so two
    tables share a key only when they are the same texels. A summary of
    the values (a sum, a sample) is the same for different tables, and
    the device hands back the texture it already holds for a key it has
    seen."""
    import hashlib
    a = np.ascontiguousarray(arr, np.float32)
    return (a.shape, hashlib.blake2b(a.tobytes(), digest_size=8).digest())


_PLAN_CACHE = {}

#: R254: how many plans the cache holds, least recently used out first.
#: It used to empty itself past four entries: every nudge of a mapped
#: lamp was a new plan, so a drag threw away the draft's and the
#: refine's plans (different frame sizes, and different map sizes once
#: drafts bake smaller maps) every fifth tick. A lamp edit is no longer
#: a plan at all, and the two plans a viewport alternates between are
#: always the two most recently used
PLAN_CACHE_MAX = 8

#: plan-cache lookups since the module loaded (the counters the tests
#: and the edit-cost tables read): a hit reuses every source
PLAN_STATS = {'hit': 0, 'miss': 0}

#: R254: a lamp's shadow VALUES ride hal_lights (on) or bake into the
#: shadow functions as literals (off: the suite's A/B -- there is no
#: user option, the float32 values are the same either way)
SHADOW_TEXELS = True


def _plan_store(sig, passes, atlases):
    """Park a built plan. The cached copy keeps the pack's KEY only: its
    build closure holds the lamps' depth maps (a 2048 cube is 100 MB),
    every hit rebuilds the entry from the current maps anyway, and a
    plan that outlived its maps must not keep them alive."""
    kept = atlases
    if 'hal_shadowpack' in atlases:
        kept = dict(atlases)
        kept['hal_shadowpack'] = (atlases['hal_shadowpack'][0], None, None)
    _PLAN_CACHE.pop(sig, None)
    while len(_PLAN_CACHE) >= PLAN_CACHE_MAX:
        try:
            _PLAN_CACHE.pop(next(iter(_PLAN_CACHE)), None)
        except (StopIteration, RuntimeError):
            break                 # another thread emptied or resized it
    _PLAN_CACHE[sig] = (passes, None, kept)


class RedTexture:
    """The simulator's stand-in for an R32F texture: ONE float32 channel,
    (H, W). `texelFetch` on it returns (r, 0, 0, 1), what a driver hands
    a sampler2D bound to a one-channel image -- so a shader reading .g
    of one sees zero here as it would on the device."""

    __slots__ = ('pixels', 'width', 'height')

    def __init__(self, arr):
        a = np.ascontiguousarray(np.asarray(arr, np.float32))
        self.pixels = a
        self.height, self.width = a.shape


def sim_texture(arr):
    """One uploaded array as the simulator samples it, by the device's
    own rule (`gpu/device.upload`): a 2D (H, W) array is an R32F
    texture, anything else RGBA32F."""
    from ..core.texture import Texture
    a = np.asarray(arr)
    if a.ndim == 2:
        return RedTexture(a)
    return Texture(a, colorspace='Non-Color', filt='NEAREST', wrap='EXTEND')


def _shadow_value_bytes(job):
    """Every lamp's packed values, tail included, as bytes: the literal
    road's part of the plan signature (SHADOW_TEXELS off)."""
    from ..core import lights as LI
    from .material import pack_light_texels
    lights = LI.frame_lights(job.scene, job.settings)
    metas = [_shadow_meta(l, job.settings, getattr(job, 'bvh', None),
                          want_atlas=False)[0] for l in lights]
    return pack_light_texels(lights, job, shadows=metas).tobytes()


def _pack_dstab(job, rows):
    """R251 (LIGHT-B2 F018): the DS shininess tables as a data texture
    -- row = material index, 128 texels of T[i] in .r (float32 integers
    0..255), the CPU's own SH.ds_shininess_table per Glossiness."""
    n = max([len(job.scene.materials)] + [int(mi) + 1 for mi, _g in rows])
    arr = np.zeros((n, 128, 4), np.float32)
    for mi, gloss in rows:
        arr[int(mi), :, 0] = _SHM.ds_shininess_table(float(gloss))
    return arr


def plan_frame(job, gbuf, use_cache=True, hit_only=False):
    """Decide whether this frame can shade on the GPU, and build its passes.

    R255: `hit_only` answers from the plan cache or not at all -- (None,
    why, None) on a miss, nothing planned. The real-time viewport's
    motion frames run on the main thread, where a re-plan (seconds on a
    heavy file) must never start; a miss sends them back to the worker.

    Returns (passes, why, shadow_atlases). `passes` is a list of
    (mat_id, name, source, binds) -- one full-screen pass per material
    present in the frame -- or None with the first disqualifying reason.
    The reasons are the interface: they are what the console says instead of
    rendering the wrong picture.

    Plans are cached on a content signature of everything they read -- mesh,
    materials, lights, shadow maps, the relevant settings -- so an animation
    re-plans only what changed. The one trade this makes: the constancy
    probes (is roughness flat across the frame?) run on the first frame of a
    scene state rather than on every frame. A surface parameter that is
    constant on frame one and varying on frame two without anything else
    changing would slip through -- and would also have slipped past frame
    one's sixteen probe points. (R255 review: that is true of time and NOT
    of a camera, which the signature leaves out on purpose: a view that
    hides one side of a masked blend probes constant, and every later view
    was served that bake. What a view can hide is therefore read from the
    tree, not from the sample -- material.lobe_route_block; a single
    node's own linked socket is still the sample's.)
    """
    from ..core import lights as LI
    from .material import assemble_frame

    sig = None
    present_now = _present_materials(job.scene.mesh, gbuf)
    if use_cache:
        try:
            sig = _plan_sig(job, _mesh_key(job.scene.mesh))
        except Exception:                                       # noqa: BLE001
            sig = None
        hit = _PLAN_CACHE.get(sig) if sig is not None else None
        if hit is not None and hit[0] is not None and \
                not present_now.issubset({int(p[0]) for p in hit[0]}):
            # R248: THE UNSHADED-BLACK MATERIAL. A plan holds one pass
            # per material, and it used to hold passes only for the
            # materials on screen when it was built -- while its
            # signature, by design, holds no camera. An orbit that
            # brought a material into view for the first time hit the
            # cached plan, found no pass for it, and the pass loop left
            # its pixels at the cleared target's zero: pure black, no
            # shading, no refusal -- "in refined but not in orbit, or
            # vice versa" because drafts and refines are different
            # sizes with different plans, each built from whatever was
            # visible at ITS first frame. A plan now covers every
            # material the mesh carries (below), and a hit that still
            # lacks one on screen re-plans instead of serving it
            hit = None
        h_lts = h_metas = h_pack = None
        if hit is not None and hit[2] and ('hal_lights' in hit[2]
                                           or 'hal_shadowpack' in hit[2]):
            # R254: the SHADOW entries of a hit are per-frame data. The
            # metas are rebuilt from the current lamps and maps (their
            # structure is the cached plan's, by the signature) and the
            # pack entry carries the current maps under their content
            # stamp
            from ..core import lights as _LI2
            h_lts = _LI2.frame_lights(job.scene, job.settings)
            h_metas, _parts = [], []
            for _i, _l in enumerate(h_lts):
                _m, _a, _w = _shadow_meta(_l, job.settings,
                                          getattr(job, 'bvh', None))
                h_metas.append(_m)
                if _a is not None:
                    _parts.append((_i, _a))
            h_pack = _shadow_pack(h_metas, _parts)
            if ('hal_shadowpack' in hit[2]) != (h_pack is not None):
                # the plan and the frame disagree on whether a map
                # exists (the signature rules it out): plan afresh
                hit = None
        if hit is not None:
            PLAN_STATS['hit'] += 1
            # least recently USED is what the cap evicts
            _PLAN_CACHE.pop(sig, None)
            _PLAN_CACHE[sig] = hit
            h_passes, h_why, h_atlases = hit
            if h_lts is not None and 'hal_lights' in h_atlases:
                # R169: the light VALUES are per-frame data, not part
                # of the plan -- a cache hit reuses every source and
                # every other atlas, but the hal_lights texture repacks
                # from the CURRENT lamps (this is the whole point: a
                # lamp edit lands here, as a hit plus one tiny upload,
                # instead of a 25-shader recompile storm). R254: the
                # lamps' shadow values ride the same repack
                from .material import pack_light_texels as _plt
                _arr = _plt(h_lts, job,
                            shadows=h_metas if SHADOW_TEXELS else None)
                h_atlases = dict(h_atlases)
                h_atlases['hal_lights'] = (('lights', _arr.tobytes()),
                                           lambda a=_arr: a)
                hit = (h_passes, h_why, h_atlases)
                _PLAN_CACHE[sig] = hit
            if h_atlases and 'hal_fogtab' in h_atlases:
                # R251: the fog values are per-frame data too (the view
                # row rides them): a hit repacks from THIS frame
                from ..core.fog import pack_fog_texels as _pft2
                _fa = _pft2(job)
                h_atlases = dict(h_atlases)
                h_atlases['hal_fogtab'] = (('fogtab', _fa.tobytes()),
                                           lambda a=_fa: a)
                hit = (h_passes, h_why, h_atlases)
                _PLAN_CACHE[sig] = hit
            if h_atlases and 'hal_backdrop' in h_atlases:
                # R251 LIGHT-A2 (F008): the backdrop follows the camera
                from ..core.fog import backdrop_atlas as _bda2
                h_atlases = dict(h_atlases)
                h_atlases['hal_backdrop'] = _bda2(job)
                hit = (h_passes, h_why, h_atlases)
                _PLAN_CACHE[sig] = hit
            if h_atlases and 'hal_stipple' in h_atlases and \
                    len(h_atlases['hal_stipple']) == 3:
                # R251 C015: the N64 noise map is per-frame data (the
                # frame and seed are its stamp, never in the plan
                # signature -- a re-plan per frame is the cost this
                # idiom avoids): a hit repacks it for THIS frame and
                # the stamped upload replaces the one resident texture
                _fs = (int(getattr(job.scene, 'frame', 1) or 1),
                       int(getattr(job.settings, 'seed', 0) or 0))
                if h_atlases['hal_stipple'][2] != _fs:
                    h_atlases = dict(h_atlases)
                    h_atlases['hal_stipple'] = _stipple_atlas_entry(
                        'N64_NOISE', job)
                    hit = (h_passes, h_why, h_atlases)
                    _PLAN_CACHE[sig] = hit
            if h_atlases and 'hal_celfield' in h_atlases:
                # R238: the cel field is per-frame data too (the camera
                # and the frame's own G-buffer shape it): a hit
                # recomputes it from THIS frame and re-uploads
                _cf = _cel_field_of(job, gbuf)
                if _cf is not None:
                    h_atlases = dict(h_atlases)
                    h_atlases['hal_celfield'] = _cel_atlas_entry(_cf)
                    hit = (h_passes, h_why, h_atlases)
                    _PLAN_CACHE[sig] = hit
            if h_pack is not None:
                # handed to THIS frame only: the cache keeps no entry
                # that holds a map (`_plan_store`)
                h_atlases = dict(h_atlases)
                h_atlases['hal_shadowpack'] = h_pack
                hit = (h_passes, h_why, h_atlases)
            return hit
        if hit_only:
            return None, 'no cached plan covers this frame', None
        PLAN_STATS['miss'] += 1
    elif hit_only:
        return None, 'the plan cache is off', None

    st = job.settings
    scene = job.scene

    # ambient occlusion travels: hash-driven hemisphere rays through the
    # shared traversal, sampling identical to the CPU's by construction.
    # Without a BVH the CPU's AO term is silently skipped -- mirror that.
    ao_on = bool(getattr(st, 'ambient_occlusion', False)) and \
        getattr(job, 'bvh', None) is not None
    # the radiosity gather travels the same way: closest-hit rays, a
    # baked per-material albedo table, the gather's own hash salt. It
    # supersedes plain AO exactly as light_surface does.
    rad_on = bool(getattr(st, 'radiosity', False)) and \
        getattr(job, 'bvh', None) is not None
    if rad_on:
        ao_on = False
    # blurry reflections no longer refuse: the sweeps run the cone --
    # every reflective spawn (primary and recursive) expands to the
    # CPU's own K jittered directions (same BLUR_SALT streams, same
    # tangent frame, same below-surface fold) and the K traced lane
    # values AVERAGE before the composite, exactly
    # _blurred_reflection's mean. reflection_blur and its sample count
    # are in the plan signature (R78).
    # ray tracing at ANY depth: the CPU's recursion is a tree -- at depth
    # d < D a hit's own reflective/refractive materials spawn the next
    # rays (and no env term), at d == D the hit shades with the
    # environment, exactly the depth-exhausted branch. The deferred pass
    # walks the same tree branch by branch, compositing backward.
    ray_on = bool(getattr(st, 'raytrace', False))
    ray_depth = max(int(getattr(st, 'ray_depth', 1)), 1) if ray_on else 1
    # fog no longer refuses: it is separable, and the readback takes the
    # CPU's own apply_fog (see _fog_readback) -- same modes, same vertex
    # quantisation, same height layer, same order, by construction
    # affine texture mapping no longer refuses the SHADING: the frame
    # passes re-interpolate uv from hal_gb_idslin, the rasteriser's OWN
    # screen-linear barycentrics packed as a second ids texture -- the
    # CPU's attributes() picks bary_lin for uv exactly when
    # tex_perspective is off, and only for uv (P, N and colour stay
    # perspective-correct; ray HITS have no screen-linear bary on
    # either device and keep true barycentrics). The matrix once
    # measured the ungated version at 0.835 over 1355 px -- the warp
    # was missing; now the warp rides the CPU's own numbers. The
    # RASTER of an affine frame still runs on the CPU (craster does
    # not carry bary_lin yet), which render.py prints by name.
    affine = not getattr(st, 'tex_perspective', True)
    # R251 C119 (MAT-B): under affine mapping the uv rides a second
    # grid (hal_gb_idslin) the snap does not cover -- refuse by name
    if affine and REYES.rate_of(st) > 0.0:
        return None, REYES.REFUSE_AFFINE, {}
    # WIREFRAME and CONSTANT left the refusal list with the shadeless
    # emit: the pass writes diffuse x level (+ emission) and
    # apply_wireframe carves the wires on the readback, the CPU's own
    # separable stage -- the fog doctrine again. GOURAUD/FLAT left it
    # earlier when their rates were ported to the corner-light road.
    if str(getattr(st, 'shading_rate', 'PIXEL')) not in ('PIXEL', 'VERTEX',
                                                         'FACE'):
        return None, f'the scene shading rate is {st.shading_rate}', {}
    # R253: the BI light split (Diffuse, Spec, Ambient, Emit, Shadow, AO,
    # Color, LightNN) reads light_surface's own per-lobe accumulators;
    # the GLSL loop sums every lamp into one colour and keeps no per-lobe
    # sums, so a frame asking for any of them shades on the CPU BY NAME
    # (both devices then draw the same bits). A GLSL twin is MRT, one
    # target per lobe -- capability.FEATURES['light_passes'] names it
    from ..core.render import light_pass_names as _lpn
    _lp = _lpn(st)
    if _lp:
        return None, (f"light-component passes ({', '.join(_lp)}) "
                      'accumulate on the CPU: the GLSL loop keeps no '
                      'per-lobe sums'), {}
    if str(getattr(st, 'normal_source', 'AUTO')) == 'FACE' and \
            getattr(scene.mesh, 'face_normals', None) is None:
        # FACE left the refusal list with the hal_triaux texture: the
        # STORED face normals ride a per-tri texel (the CPU's own
        # normalized values, same bits), fetched AFTER the graph ran
        # against the interpolated normal -- the CPU's exact order.
        # Only a mesh with no stored face normals still refuses: there
        # ctx.Ng falls back to the interpolated normal per FRAGMENT,
        # which no per-tri texel can carry.
        return None, 'Normal Source FACE needs stored face normals ' \
                     'this mesh does not carry', {}

    from .material import link_runs as _link_runs
    lights = LI.frame_lights(scene, st)
    for l in lights:
        if l.type not in ('SUN', 'HEMI', 'POINT', 'SPOT', 'AREA'):
            return None, f'{l.type} lights are not in the GLSL light loop', {}
        if len(_link_runs(getattr(l, 'exclude_objects', ()) or ())) > 64:
            # linking emits a per-light object ladder against td.y (an
            # exact integer float) -- the same isin() decision the CPU
            # takes, no texture, no cliff. A pathological list is the
            # one honest refusal left. R254: the ladder is one term per
            # RUN of consecutive indices (material.link_ladder), so the
            # refusal counts runs -- three hundred instances side by
            # side are one term, sixty-five scattered objects refuse
            return None, ('light linking with more than 64 separate '
                          'runs of linked objects shades on the CPU'), {}

    # shadow maps: the same maps the CPU just baked, packed for the GPU
    shadows, atlases = [], {}
    shadow_parts = []
    for i, l in enumerate(lights):
        meta, atlas, why = _shadow_meta(l, st, getattr(job, 'bvh', None))
        if why is not None:
            return None, f"light '{getattr(l, 'name', i)}': {why}", {}
        shadows.append(meta)
        if atlas is not None:
            shadow_parts.append((i, atlas))
    # ONE combined atlas for every mapped light, stacked by rows
    # (`_shadow_pack`: the row offsets, the layout key, the content stamp)
    _pack_entry = _shadow_pack(shadows, shadow_parts)
    if _pack_entry is not None:
        atlases['hal_shadowpack'] = _pack_entry
    # R254: where each lamp's shadow values sit in hal_lights past the
    # per-lamp texels (the Area faces, the mapped lamps' blocks). The
    # emitters read through it; with SHADOW_TEXELS off it is absent and
    # they bake the same float32 values as literals
    light_tail = None
    if SHADOW_TEXELS:
        from .material import light_tail_layout
        from .material import scene_ambient_lamps as _amb_lamps
        # (the ambient tail, when the scene has one, sits first: the
        # packer lays the row out with the same flag)
        light_tail = light_tail_layout(
            lights, shadows,
            ambient=bool(st is not None and _amb_lamps(scene)))

    # projected light textures (gobos): the image rides along per light,
    # in the same cached-upload idiom, and the light loop samples it with
    # the CPU's own bilinear texel arithmetic written out in GLSL
    cookies = {}
    for i, l in enumerate(lights):
        ck = getattr(l, 'cookie', None)
        if ck is None:
            continue
        # R219: the PREPARED pixels -- source-size blur already baked in
        # by the shared road the CPU sampler reads, so both devices
        # sample identical texels; and every lamp kind projects now
        px = LI.cookie_pixels(l)
        if px is None:
            continue
        if px.ndim == 2:
            px = px[:, :, None]
        if px.shape[2] < 4:
            px = np.concatenate(
                [px] + [px[:, :, :1]] * (3 - px.shape[2])
                + [np.ones(px.shape[:2] + (1,), np.float32)], axis=2) \
                if px.shape[2] == 1 else np.concatenate(
                    [px, np.ones(px.shape[:2] + (1,), np.float32)], axis=2)
        # R254: the upload is keyed on the preparation's own key (every
        # source texel's fingerprint, the blur, the extension) -- the
        # sum of every 7th prepared texel served a stale texture.
        # R255 (second review): ... and still did for a lamp object that
        # cannot hold that key (a scene class of somebody's own that
        # takes no attribute: the exporter's Light always can), where
        # the sum was what remained: 2,882 of 4,800 px drawn from the
        # slide before a repaint. Such a lamp can remember nothing, so
        # its prepared texels are digested whole on every plan
        _prep = getattr(l, '_cookie_prep', None)
        ckey = ('cookie', str(getattr(l, 'name', i)), px.shape[1],
                px.shape[0]) + (tuple(_prep[0]) if isinstance(_prep, tuple)
                                else (_content_digest(px),))
        atlases[f'hal_cookie{i}'] = (ckey, (lambda p=px: p))
        s_ax, u_ax, f_ax = LI.cookie_frame(l)
        if l.type == 'SPOT' and LI.spot_scale_on(l):
            # R254: the elliptical cone squeezes its slide too -- the
            # CPU lookup's own axes (cookie_factor), baked as literals
            s_ax, u_ax = LI.cookie_spot_axes(l, s_ax, u_ax)
        try:
            a_sx, a_sy = (float(v) for v in
                          getattr(l, 'area_size', (1.0, 1.0))[:2])
        except Exception:                                       # noqa: BLE001
            a_sx = a_sy = 1.0
        cookies[i] = {
            'kind': l.type,
            'side': tuple(float(v) for v in s_ax),
            'up': tuple(float(v) for v in u_ax),
            'fwd': tuple(float(v) for v in f_ax),
            'tanh': float(max(np.tan(float(getattr(l, 'spot_size', 1.2))
                                     * 0.5), 1e-6)),
            'scale': float(max(getattr(l, 'cookie_scale', 10.0), 1e-6)),
            'strength': float(np.clip(getattr(l, 'cookie_strength', 1.0),
                                      0.0, 1.0)),
            'w': int(px.shape[1]), 'h': int(px.shape[0]),
            'extend': LI.cookie_extend(l),
            'filter': LI.cookie_filter(l),
            'sx': max(a_sx, 1e-6), 'sy': max(a_sy, 1e-6),
            # R253 (G): the Offset / Tiling / Angle transform's six
            # constants, or None at the identity (no statement emitted)
            'xform': (tuple(float(v) for v in LI.cookie_xform_consts(l))
                      if LI.cookie_xform_on(l) else None),
        }

    # R221: the anime Shadow Ramps -- bake (idempotent, cache-keyed) and
    # pack every ramped material's LUT into one atlas, offsets by scene
    # material index order. The lamp loop samples the SAME texels the
    # CPU's _anime_ramp_sample reads, so the devices cannot disagree.
    anime_ramps = {}
    ramp_luts = []
    from ..core.nodeeval import bake_anime_ramp
    for mi_, m in enumerate(getattr(job.scene, 'materials', ()) or ()):
        g = getattr(m, 'graph', None)
        if not g or 'HALCYON_AnimeShaderNode' not in str(
                g.get('nodes', {})):
            continue
        try:
            # R253 (review): over the material's own programs, as the
            # CPU bakes it (the table's key holds them: one baked without
            # is not served here, and this call bakes no zeros of its own)
            spec = bake_anime_ramp(g, job.textures, job.settings,
                                   getattr(m, 'programs', None))
        except Exception:                                       # noqa: BLE001
            spec = None
        if spec is None:
            continue
        lut = spec['lut']
        anime_ramps[mi_] = {'v0': sum(l.shape[0] for l in ramp_luts),
                            'w': int(lut.shape[1]),
                            'h': int(lut.shape[0])}
        ramp_luts.append(lut)
    if ramp_luts:
        # R253 (review): keyed on the texels themselves (`_texel_key`).
        # The key was a rounded SUM over a sample of each table, and the
        # device's cached upload answers a key it has seen with the
        # texture it holds: a ramp edited to another of the same sum
        # (its red and blue swapped, in an RGB node or a Coded Shader's
        # source) re-planned, re-baked, and drew the old ramp
        rkey = ('animeramp', len(ramp_luts),
                tuple(_texel_key(l) for l in ramp_luts))

        def build_ramps(_ls=tuple(ramp_luts)):
            stack = np.concatenate(_ls, axis=0)
            return np.concatenate(
                [stack, np.ones(stack.shape[:2] + (1,), np.float32)],
                axis=2)

        atlases['hal_animeramp'] = (rkey, build_ramps)

    # R239: the SDF face maps -- bake (idempotent, cache-keyed) and
    # pack every face material's LUT into one atlas; the face's frame
    # (from the first object wearing the material) bakes as literals,
    # exactly the values render.face_frame hands the CPU lamp loop
    anime_faces = {}
    face_luts = []
    from ..core.nodeeval import bake_face_sdf, face_frame
    for mi_, m in enumerate(getattr(job.scene, 'materials', ()) or ()):
        g = getattr(m, 'graph', None)
        if not g or 'HALCYON_AnimeShaderNode' not in str(
                g.get('nodes', {})):
            continue
        try:
            fsp = bake_face_sdf(g, job.textures, job.settings,
                                getattr(m, 'programs', None))
        except Exception:                                       # noqa: BLE001
            fsp = None
        if fsp is None:
            continue
        nd_f = next((nd for nd in g.get('nodes', {}).values()
                     if nd.get('bl_idname') == 'HALCYON_AnimeShaderNode'),
                    {})
        p_f = nd_f.get('props', {})
        fr = face_frame(job.scene, mi_,
                        str(p_f.get('face_forward', 'NEG_Y')),
                        str(p_f.get('face_up', 'POS_Z')))
        if fr is None:
            continue
        lut_f = fsp['lut']
        anime_faces[mi_] = {
            'v0': sum(l.shape[0] for l in face_luts),
            'w': int(lut_f.shape[1]), 'h': int(lut_f.shape[0]),
            'fwd': tuple(float(v) for v in fr[0]),
            'up': tuple(float(v) for v in fr[1]),
            'right': tuple(float(v) for v in fr[2])}
        face_luts.append(lut_f)
    if face_luts:
        fkey = ('facesdf', len(face_luts),
                # R253 (review): the texels themselves, as the ramp
                # atlas above
                tuple(_texel_key(l) for l in face_luts),
                tuple(sorted((k, sp['fwd'], sp['up'])
                             for k, sp in anime_faces.items())))

        def build_faces(_ls=tuple(face_luts)):
            stack = np.concatenate(_ls, axis=0)
            img = np.zeros(stack.shape + (4,), np.float32)
            img[..., 0] = stack
            img[..., 3] = 1.0
            return img

        atlases['hal_facesdf'] = (fkey, build_faces)

    # ray shadows: the BVH rides along as two textures shared by every ray
    # light, in the same cached-upload idiom as the map atlases, with the
    # texture sides baked into the traversal as literals (the plan signature
    # fingerprints the mesh, so a changed BVH re-plans anyway)
    bvh_sides = None
    if ao_on or rad_on or any(m is not None and m.get('ray')
                              for m in shadows):
        from .rtrace import bvh_atlas_entries
        entries, bvh_sides = bvh_atlas_entries(job.bvh)
        atlases.update(entries)

    # the unit-circle table: 256 cos/sin pairs shared by every soft-shadow
    # and AO sample, as a texture so every device reads the SAME float32
    # values -- a driver's own sin/cos round differently, and an occlusion
    # ray is a cliff
    soft_any = any(m is not None and m.get('ray')
                   and int(m.get('samples', 1)) > 1 for m in shadows)
    if ao_on or rad_on or soft_any:
        from ..core.patterns import CIRCLE256

        def _build_circle():
            img = np.zeros((1, 256, 4), np.float32)
            img[0, :, 0] = CIRCLE256[:, 0]
            img[0, :, 1] = CIRCLE256[:, 1]
            return img

        atlases['hal_circle'] = (('circle256', 1), _build_circle)

    # R238: the cel field (the cel materials' screen shadow and depth
    # rim), computed on the CPU from this frame's G-buffer -- the
    # material passes read it per pixel as hal_celfield. The scene's
    # key lamp (lines.key_light: the first non-ambient) carries the
    # screen shadow under Scene Lamps
    _cel_field = _cel_field_of(job, gbuf)
    if _cel_field is not None:
        atlases['hal_celfield'] = _cel_atlas_entry(_cel_field)
    from ..core.lines import key_light as _key_light
    _klight = _key_light(scene)
    _cel_key_index = next((i for i, l in enumerate(lights)
                           if l is _klight), -1)

    covered = gbuf.tri >= 0
    if covered.any():
        mat_ids = np.unique(
            scene.mesh.mat_index[gbuf.tri[covered]]
            if scene.mesh.mat_index is not None else np.zeros(1, np.int32))
    else:
        # nothing OPAQUE to shade is a success for the deferred pass --
        # but a frame can be ALL transparency (every visible material
        # see-through, the whole picture in the A-buffer: the field's
        # 26.5-second frame was exactly this), and its LAYER plan must
        # still build. Empty mat_ids skips the opaque loop; the layer
        # loop below probes each see-through material over its own
        # triangles, no G-buffer pixels required. The old early return
        # here skipped the layer planning entirely, and the refusal
        # came out as the unnamed default.
        mat_ids = np.zeros(0, np.int64)

    from ..core import render as _CR
    from .material import ambient_tail_base as _ambient_tail_base
    from .material import scene_ambient_lamps as _scene_ambient_lamps
    _amb_eng, _amb_wrld = LI.ambient_light_split(scene, st)
    consts = {
        'ambient_color': tuple(float(v) for v in LI.ambient_light(scene, st)),
        # the split the BI material node's flat-ambient rule needs:
        # engine Global Ambient stays diffuse-tinted, only the WORLD
        # part flat-adds (see light_surface's BI branch)
        'ambient_engine': tuple(float(v) for v in _amb_eng),
        'ambient_world': tuple(float(v) for v in _amb_wrld),
        # R254: with an ambient lamp in the scene the three triples are
        # read from the ambient tail of the hal_lights row instead (the
        # texel index after the last light's block; None = the literals
        # above). In the plan signature: _ambient_sig
        'ambient_tail': (_ambient_tail_base(len(lights))
                         if _scene_ambient_lamps(scene) else None),
        'two_sided': bool(getattr(st, 'two_sided_lighting', True)),
        'specular_in_gamma': bool(getattr(st, 'specular_in_gamma', True)),
        'clamp_specular': bool(getattr(st, 'clamp_specular', True)),
        'light_clamp': float(getattr(st, 'light_clamp', 0.0)),
        'falloff_default': str(getattr(st, 'light_falloff_default',
                                       'INVERSE_SQUARE')),
        # lamp names claimed by materials' EXCLUSIVE light groups,
        # collected by render.collect_exclusive_lights at render entry
        'exclusive_lights': tuple(sorted(
            getattr(scene, 'exclusive_lights', None) or ())),
        'shadow_samples': int(getattr(st, 'shadow_samples', 4)),
        # R254: the hal_lights tail (None = the shadow values bake)
        'light_tail': light_tail,
        # the per-lamp shadow MODE resolution the CPU runs (smode =
        # light.shadow under PER_LIGHT, the override otherwise): the
        # RAYBIAS terminator branch fires only for smode == 'RAY'
        # lamps, exactly light_surface's gate. Already in the plan
        # signature's settings fingerprint.
        'shadow_default': str(getattr(st, 'shadow_default', 'PER_LIGHT')),
        'tex_filter': str(getattr(st, 'tex_filter', 'NEAREST')),
        'tex_aniso': int(getattr(st, 'tex_aniso', 1) or 1),
        'tex_mip_bias': float(getattr(st, 'tex_mip_bias', 0.0) or 0.0),
        # R251 texture pack: the sample-time dials material._tex_opts
        # hands to core.texture.sample_opts (one function, both devices)
        'tex_mipmap': bool(getattr(st, 'tex_mipmap', False)),
        'tex_frac_bits': str(getattr(st, 'tex_frac_bits', 'FLOAT')),
        'tex_clamp_mode': str(getattr(st, 'tex_clamp_mode', 'EDGE')),
        'tex_colorkey': bool(getattr(st, 'tex_colorkey', False)),
        'tex_colorkey_range': int(getattr(st, 'tex_colorkey_range', 0)),
        'tex_mip_select': str(getattr(st, 'tex_mip_select', 'FILTER')),
        'tex_lod_sharpen': bool(getattr(st, 'tex_lod_sharpen', False)),
        'tex_lod_source': str(getattr(st, 'tex_lod_source', 'DERIVATIVE')),
        'tex_lod_k': float(getattr(st, 'tex_lod_k', 0.0)),
        'tex_lod_l': int(getattr(st, 'tex_lod_l', 0)),
        # per-object bounds for Generated coordinates: derived from the mesh,
        # which the plan signature already fingerprints
        'obj_bounds': job.object_bounds(),
        # R243: the per-object inverse matrices, for Object coordinates
        # (the Texture Coordinate node's Object output, Max's Object XYZ)
        'obj_inv': job.object_matrices(),
        # R253: the OBJECT-space box Generated coordinates span (the
        # mesh's texture space) and which road the bake takes; the
        # setting is in _plan_sig (a bake the plan reads MUST be)
        'obj_gen': job.object_generated_frame(),
        'generated_space': str(getattr(st, 'generated_space', 'OBJECT')),
        # the frame size, for coded shaders reading vScreenUV/iResolution
        'resolution': (float(job.width), float(job.height)),
        # R238: the cel field rides this frame; the scene's key lamp
        'cel_field': _cel_field is not None,
        'cel_key_index': int(_cel_key_index),
        # the world->camera transform, baked into SSS passes: the
        # scatter tree lives in camera space, where shi->co lived
        'view_rows': tuple(
            float(v) for v in
            np.asarray(job.view, np.float32)[:3, :4].ravel()),
        # BI's world Exposure (wrld_exposure_correct): active when
        # exp != 0 or range != 1; the assembler bakes linfac/logfac
        'world_exposure': (
            (float(getattr(scene.world, 'exposure', 0.0) or 0.0),
             float(getattr(scene.world, 'exposure_range', 1.0) or 1.0))
            if getattr(scene, 'world', None) is not None
            and (float(getattr(scene.world, 'exposure', 0.0) or 0.0)
                 != 0.0
                 or float(getattr(scene.world, 'exposure_range', 1.0)
                          or 1.0) != 1.0)
            else None),
        # the camera TYPE (already in the plan signature): the emitters'
        # perspective-only answers -- Geometry's Backfacing plane test --
        # gate on it, exactly as the backface override does
        'camera': str(getattr(scene.camera, 'type', 'PERSP')).upper(),
        # Normal Source FACE: every pass overrides the shading normal
        # with the STORED face normal from the hal_triaux texture --
        # the CPU's own normalize(mesh.face_normals), fetched per tri,
        # AFTER the graph ran against the interpolated one (the CPU's
        # exact order). normal_source is in the plan signature.
        'normal_face':
            str(getattr(st, 'normal_source', 'AUTO')).upper() == 'FACE',
        # affine texture mode: frame passes re-interpolate uv from the
        # hal_gb_idslin texture (the rasteriser's own screen-linear
        # barycentrics). tex_perspective is in the plan signature.
        'affine': affine,
        # Screen Door stipple: the frame pass emits the CPU's own alpha
        # chain and keeps-or-drops against the hal_stipple threshold
        # texture (the CPU's threshold_map, uploaded verbatim).
        # transparency and stipple_pattern are in the plan signature.
        'stipple': ({'pattern': str(getattr(st, 'stipple_pattern', 'NONE'))
                     if str(getattr(st, 'stipple_pattern', 'NONE'))
                     != 'NONE' else 'BAYER4'}
                    if str(getattr(st, 'transparency', 'NONE')) == 'STIPPLE'
                    else None),
        # light linking: per-light object ladders against td.y --
        # light_surface's isin() mask, unrolled. In _light_sig.
        'light_links': {
            i: {'objects': tuple(sorted(l.exclude_objects)),
                'mode': str(getattr(l, 'exclude_mode', 'EXCLUDE'))}
            for i, l in enumerate(lights)
            if getattr(l, 'exclude_objects', None)},
        # for vertex-rate passes: the corner-light texture indexes by
        # original triangle id, so its side bakes from the mesh's count
        # (the plan signature fingerprints the mesh already)
        'tri_count': int(scene.mesh.tris.shape[0])
        if getattr(scene.mesh, 'tris', None) is not None else 0,
        # the mesh's named UV layers, for the UV Map node's resolution
        'uv_names': tuple(getattr(scene.mesh, 'uv_names', None) or ()),
        'color_name': str(getattr(scene.mesh, 'color_name', None) or ''),
        'has_vcol': getattr(scene.mesh, 'colors', None) is not None,
        # the BVH texture sides, baked into the traversal source when any
        # light shadows by ray; None otherwise
        'bvh_sides': bvh_sides,
        # deterministic sampling: the seed every hash stream mixes in, and
        # the AO spec when the frame occludes ambient light
        'seed': int(getattr(st, 'seed', 0) or 0),
        # R251 LIGHT-B1 (F011): PIXEL | AXIS -- the fixed camera-axis
        # viewer reads hal_fogtab texel 227 (section 0's map)
        'specular_viewer': str(getattr(st, 'specular_viewer', 'PIXEL')),
        # R251 (LIGHT-B2 F020): crand folds the frame number into its
        # hash (structure: the pass declares hal_frame; in st_sig)
        'crand_per_frame': bool(getattr(st, 'crand_per_frame', False)),
        # R251 (MAT-A C049): the output-pixel pitch of the Super FX plot
        'plot_ss': _plot_ss(st),
        # R251 (MAT-A C049): the output-pixel pitch of the Super FX plot
        'plot_ss': _plot_ss(st),
        # R251 C119 (MAT-B): the REYES snap's padded-square side, None
        # at rate 0 (the snap function is emitted only when set)
        'reyes': REYES.consts_for(st, scene),
        # the transparent-layer alpha chain's hard cutoff
        'alpha_threshold': float(getattr(st, 'alpha_threshold', 0.0)),
        # R251 (lighting): fog STRUCTURE for hal_fog (core/fog.structure,
        # plus the camera type for the z-fog branch) and the ONE rule
        # for the hal_fogtab sampler (lighting.md section 0, A9)
        'fog': _fog_structure(st, scene),
        'fogtab': _fogtab_needed(st, scene),
        # R174: material VALUES ride the hal_mats texture (assemble_frame
        # marks them, lifts them, and hands the row back in
        # info['mat_values']). Same-structure materials share one
        # compiled shader; a slider drag re-uploads a texel row. The
        # module flag exists for the A/B in the test suite.
        '__mark_values': MATERIAL_TEXELS,
        # R181: the pass guard checks against the DRIVER'S sampler
        # limit, not the spec floor (a session constant; 16 headless)
        'max_samplers': _sampler_limit(),
        'ao': {
            'samples': max(int(getattr(st, 'ao_samples', 8)), 1),
            'distance': float(getattr(st, 'ao_distance', 1.0)),
            'intensity': float(getattr(st, 'ao_intensity', 1.0)),
            'bias': max(float(getattr(st, 'ray_bias', 1e-3)), 1e-4),
        } if ao_on else None,
        # the one-bounce gather: samples/distance/intensity, the scene's
        # ambient colour for sky rays, and the flat-albedo table BOTH
        # devices bleed from (the CPU builds it; the shader bakes it)
        'radiosity': None if not rad_on else {
            'samples': max(int(getattr(st, 'radiosity_samples', 8)), 1),
            'distance': max(float(getattr(st, 'radiosity_distance', 3.0)),
                            1e-4),
            'intensity': float(getattr(st, 'radiosity_intensity', 1.0)),
            'bias': max(float(getattr(st, 'ray_bias', 1e-3)), 1e-4),
            'salt': _CR.RADIOSITY_SALT,
            'ambient': tuple(float(v)
                             for v in LI.ambient_light(scene, st)),
            'albedo': tuple(tuple(float(c) for c in row)
                            for row in _CR.radiosity_albedos(scene)),
            # the interpolated mode: gather every Nth pixel into a grid
            # PRE-PASS, blend in the material passes -- the CPU field's
            # exact twin (same sources, same identities, same rays)
            'spacing': max(int(getattr(st, 'radiosity_spacing', 1) or 1),
                           1),
            'grid': ((int(job.width) + max(int(getattr(
                st, 'radiosity_spacing', 1) or 1), 1) - 1)
                // max(int(getattr(st, 'radiosity_spacing', 1) or 1), 1),
                (int(job.height) + max(int(getattr(
                    st, 'radiosity_spacing', 1) or 1), 1) - 1)
                // max(int(getattr(st, 'radiosity_spacing', 1) or 1), 1)),
        },
        # projected light textures: per-light frame/size/strength for the
        # loop's GLSL, keyed by light index (empty dict = none in the frame)
        'cookies': cookies,
        # R221: packed anime Shadow Ramp offsets, keyed by material index
        'anime_ramps': anime_ramps,
        'anime_faces': anime_faces,
    }

    from .material import per_pixel_fields

    def _mat_name(mi):
        return scene.materials[mi].name if mi < len(scene.materials) \
            else f'material {mi}'

    def _env_for(bake):
        """The env spec for one material, or (None, why) when it refuses."""
        if float(bake.get('reflect', 0.0)) > 1e-4 and \
                getattr(st, 'env_reflection', True):
            return _env_world(job)
        return None, None

    def _one_material(mi, bake, model_idx, secondary=False, mid=False,
                      layer=False):
        """(entry, why): assemble one material's pass from its probe.

        `mid` builds the INTERMEDIATE-depth secondary variant: a hit
        that will spawn deeper rays shades with NO environment term (the
        traced child replaces it), exactly the CPU's d < D branch.
        `layer` builds the TRANSPARENT-LAYER variant: real alpha out."""
        mat = scene.materials[mi] if mi < len(scene.materials) else None
        graph = getattr(mat, 'graph', None) if mat is not None else None
        vrate = str(bake.get('__rate', 'PIXEL'))
        if vrate != 'PIXEL' and (secondary or layer):
            # the on-screen loop reuses the PRIMARY probe's bake for its
            # secondary entry, so the probe's own hit refusal never ran
            # for it -- gate here too, or a Gouraud material would get a
            # hit pass that interpolates camera-surface corner light
            # while the CPU lights every hit with the model's formula
            which = 'hit' if secondary else 'transparent-layer'
            return None, (f"'{_mat_name(mi)}' shades at {vrate} rate, "
                          f'and a {which} pass lights per pixel -- the '
                          'light loop has no formula for it')
        if (secondary or layer) and consts.get('reyes'):
            # R251 C119 (MAT-B): the on-screen loop reuses the primary
            # probe's bake, so the probe's refusal never ran -- gate here
            return None, f"'{_mat_name(mi)}': {REYES.REFUSE_PASS}"
        # under ray tracing the CPU never takes the env branch at depth 0
        # (the traced bounce replaces it); the depth-exhausted SECONDARY
        # shade is exactly where the env branch lives -- so only the
        # passes that will EMIT the env term get to refuse over the world.
        # A vertex-rate pass emits no env term at all: the CPU's corner
        # lighting already added it (by the renderer's own code, so ANY
        # world qualifies -- Bryce lab included), and the pass multiplies
        # the whole lit result by albedo exactly as the CPU does.
        env_spec = None
        if vrate == 'PIXEL' and ((secondary and not mid) or not ray_on):
            env_spec, env_why = _env_for(bake)
            if env_why is not None:
                return None, f"'{_mat_name(mi)}' reflects the world: " \
                             f'{env_why}'
            if env_spec is not None and env_spec[0] == 'CPU':
                if layer:
                    # the CPU-composite env adds at G-buffer pixels; a
                    # layer's fragments are not those. Narrow and named.
                    return None, f"'{_mat_name(mi)}': a rich world " \
                                 'behind transparent layers stays on ' \
                                 'the CPU'
                # a world richer than the baked GLSL paths: the pass
                # emits NO env term, and the composite adds the
                # renderer's own -- record this material's constants
                sc_env = (float(bake['reflect'])
                          * np.asarray(bake.get('specular', (1, 1, 1)),
                                       np.float32)
                          * np.asarray(bake.get('reflect_color',
                                                (1, 1, 1)), np.float32))
                cpu_env['hit' if secondary else 'primary'][mi] = \
                    tuple(float(x) for x in sc_env)
                env_spec = None
        # R251 (lighting, B17): fog stays on the CPU, BY NAME, for the
        # materials whose composites land AFTER the readback -- traced
        # reflections / refractions and a CPU-evaluated env term (the
        # CPU fogs base + r*hit; in-shader fog would give fog(base) +
        # r*hit) -- and while the module switch is off. Decided HERE,
        # before the source exists; the tail reads consts['fog_cpu'],
        # assemble_frame echoes it as info['fog_cpu'], _fog_readback
        # fogs exactly those ids. Printed once per plan (a cache hit
        # never re-enters this function). A material with Use Mist off
        # is fogged by neither road and carries no reason.
        fog_cpu = None
        if bool(getattr(st, 'fog', False)) and vrate == 'PIXEL' \
                and not secondary and not layer \
                and float(bake.get('use_mist', 1.0)) >= 0.5:
            if not FOG_ON_GPU:
                fog_cpu = 'the module switch is off'
            elif ((ray_on and job.bvh is not None
                   and ((getattr(st, 'ray_reflection', True)
                         and float(bake.get('reflect', 0.0)) > 1e-4)
                        or (getattr(st, 'ray_refraction', True)
                            and float(bake.get('opacity', 1.0))
                            < 0.999)))
                  or mi in cpu_env['primary']):
                fog_cpu = ('traced/env composites land after the '
                           'readback; fog stays on the CPU')
            if fog_cpu:
                print(f"[Halcyon GPU] fog on the CPU for "
                      f"'{_mat_name(mi)}': {fog_cpu}")
        c = dict(consts)
        c['env'] = env_spec
        c['fog_cpu'] = fog_cpu
        src, info = assemble_frame(graph, mi, model_idx, bake, lights,
                                   c, shadows, textures=job.textures,
                                   programs=getattr(mat, 'programs', None)
                                   if mat is not None else None,
                                   secondary=secondary, layer=layer,
                                   vertex_rate=(vrate if vrate != 'PIXEL'
                                                else None))
        if src is None:
            kind = ' (as a reflection)' if secondary else \
                (' (as a transparent layer)' if layer else '')
            return None, f"'{_mat_name(mi)}'{kind}: {info}"
        return (mi, getattr(mat, 'name', f'mat{mi}') if mat else f'mat{mi}',
                src, info), None

    def _ray_gate(mi, bake, graph):
        """Why one material keeps a ray-traced frame off the GPU, or None."""
        # a master Normal chain no longer refuses: _ray_context evaluates
        # the bend with the CPU's own closure code for the ray pixels
        refracts = float(bake.get('opacity', 1.0)) < 0.999 and \
            getattr(st, 'ray_refraction', True) and job.bvh is not None
        if refracts:
            if 'ior' in per_pixel_fields(graph):
                return f"'{_mat_name(mi)}' refracts through a per-pixel " \
                       'IOR on the CPU'
            if 'diffuse_flat' not in bake:
                return f"'{_mat_name(mi)}' tints its refraction by a " \
                       'base colour that varies per pixel'
            if abs(float(bake.get('bi_transp_fresnel', 0.0))) > 0.0:
                # fresnel alpha makes the refraction lerp view-dependent
                return f"'{_mat_name(mi)}' refracts through a Fresnel " \
                       'alpha on the CPU'
        if float(bake.get('reflect', 0.0)) > 1e-4:
            if 'specular' in per_pixel_fields(graph):
                return f"'{_mat_name(mi)}' scales its reflection by a " \
                       'per-pixel Specular Color on the CPU'
            if abs(float(bake.get('bi_mir_fresnel', 0.0))) > 0.0 and \
                    ray_depth >= 2:
                # the composite applies the view factor at the PRIMARY
                # surface; a bounce chain needs it at every hit
                return f"'{_mat_name(mi)}' mirrors through Fresnel at " \
                       f'ray depth {int(ray_depth)} on the CPU (the ' \
                       'view factor composes per bounce)'
        return None

    def _collect_ray_terms(mi, bake):
        """The material's ray constants, exactly _add_raytraced's.

        One writer for all three loops -- the on-screen materials, the
        mesh-wide secondary loop, and the transparent-layer loop -- so a
        material's reflect scale and refraction lerp are the same
        numbers whichever surface a ray leaves from.
        """
        if not ray_on or job.bvh is None:
            return
        if getattr(st, 'ray_reflection', True) and \
                float(bake.get('reflect', 0.0)) > 1e-4:
            reflective[mi] = (
                float(bake['reflect'])
                * np.asarray(bake.get('specular', (1.0, 1.0, 1.0)),
                             np.float32)
                * np.asarray(bake.get('reflect_color', (1.0, 1.0, 1.0)),
                             np.float32))
            if abs(float(bake.get('bi_mir_fresnel', 0.0))) > 0.0:
                # Mirror > Fresnel: view-dependent, applied per pixel at
                # the composite (the CPU applies it to surf.reflect
                # before _add_raytraced -- same maths, same place in
                # the chain)
                mir_fres[mi] = (float(bake['bi_mir_fresnel']),
                                float(bake.get('bi_mir_blend', 1.25)))
        if getattr(st, 'ray_refraction', True) and \
                float(bake.get('opacity', 1.0)) < 0.999:
            op = min(max(float(bake['opacity']), 0.0), 1.0)
            # BI's Filter: 0 passes light untinted, 1 tints by the base
            # colour -- exactly _add_raytraced's lerp toward white
            f = min(max(float(bake.get('bi_ray_filter', 1.0)), 0.0), 1.0)
            dif = tuple(1.0 + f * (float(v) - 1.0)
                        for v in bake['diffuse_flat'])
            refractive[mi] = {
                'k': (1.0 - op)
                * min(max(float(bake.get('refraction', 1.0)), 0.0), 1.0),
                'diffuse': dif,
                'ior': max(float(bake.get('ray_ior',
                                          bake.get('ior', 1.45))), 1e-3),
            }

    passes = []
    secondary = []
    secondary_mid = []
    reflective = {}
    refractive = {}
    mir_fres = {}
    cpu_env = {'primary': {}, 'hit': {}}
    any_screen = False
    rng = np.random.default_rng(19)
    py, px = np.nonzero(covered)
    # R248: a pass for EVERY material the mesh carries, not only those
    # on screen this frame -- the plan's signature holds no camera, so
    # a plan must serve any view. A material on screen is probed on its
    # own fragments exactly as before (a refusal there refuses the
    # frame, by name, as before); a material off screen is probed over
    # its own triangles -- the road the ray plan already walks for
    # materials 'visible only in reflections' -- and one that cannot be
    # probed there is left UNPLANNED, named: it never costs the frame
    # its GPU, and the first frame that shows it re-plans with it on
    # screen (the cache-hit rule above). The draw side compiles and
    # draws only the passes on screen, so an off-screen pass costs the
    # plan a probe and a source, never a driver compile.
    m_of = scene.mesh.mat_index[gbuf.tri[py, px]] \
        if scene.mesh.mat_index is not None else np.zeros(py.size, np.int32)
    all_ids = np.unique(scene.mesh.mat_index) \
        if scene.mesh.mat_index is not None else np.zeros(1, np.int32)
    unplanned = {}
    for mi in all_ids:
        mi = int(mi)
        on_screen = mi in present_now
        mine = np.nonzero(m_of == mi)[0] if on_screen else np.zeros(0, np.int64)
        if on_screen and mine.size == 0:
            continue
        if on_screen:
            pick = mine if mine.size <= PROBE_FRAGMENTS else \
                mine[rng.choice(mine.size, PROBE_FRAGMENTS, replace=False)]
            bake, model_idx, why = _probe_material(job, gbuf, mi,
                                                   py[pick], px[pick])
        else:
            tri_pool = np.nonzero(scene.mesh.mat_index == mi)[0]
            if tri_pool.size == 0:
                continue
            pick_t = tri_pool if tri_pool.size <= PROBE_FRAGMENTS else \
                tri_pool[rng.choice(tri_pool.size, PROBE_FRAGMENTS,
                                    replace=False)]
            frag_bary = np.full((pick_t.size, 3), 1.0 / 3.0, np.float32)
            try:
                bake, model_idx, why = _probe_material(
                    job, gbuf, mi, None, None,
                    frags=(pick_t.astype(np.int32), frag_bary))
            except Exception as exc:                            # noqa: BLE001
                bake, model_idx = None, None
                why = f'probing it off-screen failed ({exc})'
        refuse = None
        if bake is None:
            refuse = f"'{_mat_name(mi)}': {why}"
        # the BI panel round's honest CPU-only flags
        elif float(bake.get('cast_only', 0.0)) > 0.5:
            refuse = f"'{_mat_name(mi)}' is Cast Only: peeling the " \
                     'camera surface shades on the CPU'
        elif float(bake.get('shadows_only', 0.0)) > 0.5:
            refuse = f"'{_mat_name(mi)}' is Shadows Only: the " \
                     'shadow catcher shades on the CPU'
        # R251: 'opts out of mist' no longer refuses -- the fog block
        # honours the bake (a Use-Mist-off pass emits no hal_fog call)
        elif float(bake.get('backface_mix', 0.0)) > 1e-4 and \
                str(getattr(scene.camera, 'type', 'PERSP')).upper() != \
                'PERSP':
            # the shader decides backfacing with a plane-side test against
            # the eye, which is the rasteriser's answer only in perspective
            refuse = f"'{_mat_name(mi)}': the backface override " \
                     'under an orthographic camera is not in the ' \
                     'deferred pass yet'
        mat = scene.materials[mi] if mi < len(scene.materials) else None
        graph = getattr(mat, 'graph', None) if mat is not None else None
        if refuse is None and ray_on:
            refuse = _ray_gate(mi, bake, graph)
        entry = entry2 = entry3 = None
        if refuse is None:
            entry, why = _one_material(mi, bake, model_idx)
            if entry is None:
                refuse = why
        if refuse is None and ray_on:
            entry2, why2 = _one_material(mi, bake, model_idx,
                                         secondary=True)
            if entry2 is None:
                refuse = why2
            elif ray_depth >= 2:
                entry3, why3 = _one_material(mi, bake, model_idx,
                                             secondary=True, mid=True)
                if entry3 is None:
                    refuse = why3
        if refuse is not None:
            if on_screen:
                return None, refuse, {}
            # off screen: the frame keeps its GPU; the material is
            # named, and re-probed on its own fragments the first
            # frame it appears
            unplanned[mi] = str(refuse)
            continue
        passes.append(entry)
        any_screen = any_screen or bool(entry[3].get('uses_screen'))
        # exactly _add_raytraced's k and tint, per material: the gate
        # above already held every constant this needs
        _collect_ray_terms(mi, bake)
        if ray_on:
            secondary.append(entry2)
            any_screen = any_screen or bool(entry2[3].get('uses_screen'))
            if ray_depth >= 2:
                secondary_mid.append(entry3)

    # transparent LAYERS: under SORTED/ABUFFER the A-buffer's fragments
    # shade per layer through the same machinery, with the REAL alpha
    # chain emitted. Under RAY TRACING the layers spawn the same
    # recursion the opaque frame does: their materials pass the ray gate
    # and their ray constants join the plan, so this runs BEFORE the ray
    # plan assembles -- the sweeps then run per layer over a virtual
    # surface in the executors. Best-effort throughout: a layer refusal
    # keeps the transparent shading on the CPU, named, without costing
    # the opaque plan.
    lwhy = None
    lpasses = []
    layer_bakes = []
    if affine and str(getattr(st, 'transparency', 'NONE')) in (
            'SORTED', 'ABUFFER'):
        # the per-layer ids textures pack perspective barycentrics; an
        # affine layer would need its own screen-linear set per rank.
        # Until that carry exists the transparent stage shades on the
        # CPU, named -- the opaque frame keeps its GPU passes.
        lwhy = ('affine texture mapping: the layer ids textures carry '
                'no screen-linear barycentrics yet')
    elif str(getattr(st, 'transparency', 'NONE')) in ('SORTED', 'ABUFFER'):
        all_mats_l = np.unique(scene.mesh.mat_index) \
            if scene.mesh.mat_index is not None else np.zeros(1, np.int32)
        m_all = scene.mesh.mat_index[gbuf.tri[py, px]] \
            if scene.mesh.mat_index is not None \
            else np.zeros(py.size, np.int32)
        mats_l = scene.materials or []
        for mi in all_mats_l:
            mi = int(mi)
            # only a see-through material can rasterise into the
            # A-buffer -- `_split_by_alpha`'s own predicate -- so an
            # opaque material whose layer variant would refuse (a Bump
            # pre-pass, say) cannot cost the frame its GPU layers
            m_l = mats_l[mi] if 0 <= mi < len(mats_l) else None
            if m_l is not None:
                # R251: the ONE predicate `_split_by_alpha` uses
                # (core/scene.py `material_see_through`: opacity, the
                # export's alpha evidence, a per-material Blend Mode, the
                # PS2 Clip+Blend; an Env hole is opaque), so the layer
                # plan and the split can never disagree
                from ..core.scene import material_see_through
                if material_see_through(m_l) is None:
                    continue
            if m_l is not None and \
                    str(getattr(m_l, 'alpha_mode', 'BLEND')) == 'CLIP_BLEND':
                # R251 C031 (PS2 AFAIL): the opaque half is decided on
                # the CPU by _promote_clip, and the composite drops a
                # layer fragment whose alpha passes the threshold. A
                # layer pass would decide `hal_alpha >= threshold` per
                # fragment in the driver's own chain arithmetic (held to
                # 6e-3, not 0): within an ulp of the threshold one device
                # promotes where the other still blends -- the keep/drop
                # cliff class. A baked CONSTANT passes the threshold
                # identically on both devices and keeps its layer pass.
                from .material import per_pixel_fields as _ppf
                if getattr(m_l, 'has_alpha', False) or \
                        'opacity' in _ppf(getattr(m_l, 'graph', None)):
                    lwhy = (f"'{_mat_name(mi)}' is Clip+Blend with a "
                            'per-pixel alpha: the blend half\'s '
                            'keep/drop against the Clip Threshold is '
                            'a cliff between devices; the layers '
                            'shade on the CPU, by name')
                    break
            if m_l is not None:
                # R211/R213 punch-through: a material on the clip road
                # (Alpha Mode Clip, or a Blend chain that provably
                # yields only 0/1) never reaches the A-buffer -- its
                # pixels resolve in the z-pass and shade with the
                # OPAQUE frame -- so a layer pass for it would compile
                # for nothing. One that could NOT lift its alpha out
                # (refused, by name, in the render log) still blends:
                # keep its layer pass.
                from ..core.scene import clip_road
                if clip_road(m_l)[0] is not None and \
                        str(getattr(m_l, 'alpha_mode', 'BLEND')) != 'CLIP_BLEND':
                    # (R251 C031: a Clip+Blend material's layer pass IS
                    # its blend half -- never skipped)
                    continue
            mine_l = np.nonzero(m_all == mi)[0]
            try:
                if mine_l.size:
                    pick_l = mine_l if mine_l.size <= PROBE_FRAGMENTS \
                        else mine_l[rng.choice(mine_l.size,
                                               PROBE_FRAGMENTS,
                                               replace=False)]
                    bake, model_idx, why = _probe_material(
                        job, gbuf, mi, py[pick_l], px[pick_l],
                        layer=True)
                else:
                    tri_pool = np.nonzero(
                        scene.mesh.mat_index == mi)[0] \
                        if scene.mesh.mat_index is not None \
                        else np.arange(1)
                    pick_t = tri_pool \
                        if tri_pool.size <= PROBE_FRAGMENTS else \
                        tri_pool[rng.choice(tri_pool.size,
                                            PROBE_FRAGMENTS,
                                            replace=False)]
                    fb = np.full((pick_t.size, 3), 1.0 / 3.0,
                                 np.float32)
                    bake, model_idx, why = _probe_material(
                        job, gbuf, mi, None, None,
                        frags=(pick_t.astype(np.int32), fb),
                        layer=True)
            except Exception as exc:                            # noqa: BLE001
                bake, model_idx = None, None
                why = f'probing failed ({exc})'
            if bake is None:
                lwhy = f"'{_mat_name(mi)}' (as a transparent " \
                       f'layer): {why}'
                break
            if ray_on:
                # the same constants-must-hold gate the opaque loop
                # runs: a layer fragment's rays lerp and scale by
                # per-material constants
                gate = _ray_gate(mi, bake, getattr(m_l, 'graph', None)
                                 if m_l is not None else None)
                if gate is not None:
                    lwhy = gate
                    break
            entry, whyL = _one_material(mi, bake, model_idx,
                                        layer=True)
            if entry is None:
                lwhy = whyL
                break
            lpasses.append(entry)
            layer_bakes.append((mi, bake))
    if lwhy is None and lpasses:
        atlases['__layers'] = lpasses
        # the layers' own ray terms open and join the ray plan below:
        # an all-glass frame has NO opaque material to open it
        for mi_l, bake_l in layer_bakes:
            _collect_ray_terms(mi_l, bake_l)
    elif lwhy is not None:
        atlases['__layers_why'] = lwhy

    if rad_on and consts['radiosity']['spacing'] > 1:
        # the interpolated gather's grid pre-pass: one source, both
        # executors -- the driver draws it into a grid-sized target,
        # the simulator runs it over grid lanes, and every material
        # pass binds the result as hal_radfield
        from .material import radiosity_field_pass
        atlases['__radfield'] = radiosity_field_pass(
            consts['radiosity'], consts, bvh_sides or {})

    rplan = None
    if ray_on and (reflective or refractive):
        # a secondary ray can hit a material with no pixel on screen, so
        # every material the MESH carries needs a secondary pass -- probed
        # over its own triangles, since the frame has none of its fragments
        seen = {p[0] for p in secondary}
        all_mats = np.unique(scene.mesh.mat_index) \
            if scene.mesh.mat_index is not None else np.zeros(1, np.int32)
        for mi in all_mats:
            mi = int(mi)
            if mi in seen:
                continue
            tri_pool = np.nonzero(scene.mesh.mat_index == mi)[0] \
                if scene.mesh.mat_index is not None else np.arange(1)
            pick_t = tri_pool if tri_pool.size <= PROBE_FRAGMENTS else \
                tri_pool[rng.choice(tri_pool.size, PROBE_FRAGMENTS,
                                    replace=False)]
            # FULL three-component barycentrics: gbuf.bary is (H,W,3) and
            # raster.fetch requires (N,3) -- the field found the 2-wide
            # version with a broadcast crash on the first scene that had a
            # material visible only in reflections
            frag_bary = np.full((pick_t.size, 3), 1.0 / 3.0, np.float32)
            try:
                bake, model_idx, why = _probe_material(
                    job, gbuf, mi, None, None,
                    frags=(pick_t.astype(np.int32), frag_bary),
                    secondary=True)
            except Exception as exc:                            # noqa: BLE001
                bake, model_idx = None, None
                why = f'probing it off-screen failed ({exc})'
            if bake is None:
                return None, f"'{_mat_name(mi)}' (visible only in " \
                             f'reflections): {why}', {}
            gate = _ray_gate(mi, bake, getattr(
                scene.materials[mi], 'graph', None)
                if mi < len(scene.materials) else None)
            if gate is not None:
                return None, gate, {}
            # a hidden material's constants matter at depth >= 2: a ray
            # can hit it, and ITS hits spawn the next level with ITS
            # reflect scale and refraction lerp
            _collect_ray_terms(mi, bake)
            entry2, why2 = _one_material(mi, bake, model_idx,
                                         secondary=True)
            if entry2 is None:
                return None, why2, {}
            secondary.append(entry2)
            any_screen = any_screen or bool(entry2[3].get('uses_screen'))
            if ray_depth >= 2:
                entry3, why3 = _one_material(mi, bake, model_idx,
                                             secondary=True, mid=True)
                if entry3 is None:
                    return None, why3, {}
                secondary_mid.append(entry3)
        if any_screen:
            # ctx.px is None for hit points on the CPU: screen-space
            # inputs have no honest value there, on either device
            return None, 'screen-space shader inputs shade reflection ' \
                         'hits on the CPU (a hit point has no screen ' \
                         'position)', {}
        # R167: a Ray Bias material's hit pass is a STUB (the
        # correction has no triangle id on hits). Stubs may EXIST --
        # the planner builds hit passes whenever ray tracing is on --
        # but the moment something reflective or refractive would
        # actually run one, the whole plan refuses by name, exactly
        # the pre-twin behaviour for mirrored scenes.
        for p in list(secondary) + list(secondary_mid):
            if (p[3] or {}).get('raybias_secondary_stub'):
                return None, (f"'{p[1]}' (as a reflection): Ray Bias "
                              'terminator correction has no triangle '
                              'id on ray hits; the material shades on '
                              'the CPU'), {}
        rplan = {'secondary': secondary,
                 'secondary_mid': secondary_mid,
                 'depth': int(ray_depth),
                 'scale': {mi: tuple(float(x) for x in sc)
                           for mi, sc in reflective.items()},
                 'reflective': sorted(reflective),
                 'refract': refractive,
                 'refractive': sorted(refractive),
                 'mir_fres': dict(mir_fres),
                 'bias': float(getattr(st, 'ray_bias', 1e-3))}
        atlases['__reflect'] = rplan

    if cpu_env['primary'] or cpu_env['hit']:
        atlases['__env'] = cpu_env

    # the per-triangle auxiliary texture: STORED face normals (the CPU's
    # own normalize(mesh.face_normals), same bits) and the per-tri
    # random (_hash1 of the tri index, the CPU's own sin-fract values
    # baked rather than recomputed by a driver that decorrelates).
    # Packed once, served by name to Normal Source FACE, the Geometry
    # node's True Normal, and Random Per Island.
    def _pass_binds():
        for _mid, _nm, _src, b in passes:
            yield b
        for _mid, _nm, _src, b in (atlases.get('__layers') or ()):
            yield b
        rp = atlases.get('__reflect') or {}
        for lst in (rp.get('secondary') or (), rp.get('secondary_mid')
                    or ()):
            for _mid, _nm, _src, b in lst:
                yield b
    if any('hal_triaux' in (b.get('samplers') or ())
           for b in _pass_binds()):
        from . import gbuffer as GB
        mesh = scene.mesh
        if getattr(mesh, 'face_normals', None) is None:
            return None, 'the per-tri texture needs stored face ' \
                         'normals this mesh does not carry', {}
        akey = ('triaux',) + _mesh_key(mesh)
        atlases['hal_triaux'] = (akey,
                                 lambda m=mesh: GB.pack_tri_aux(m)[0])

    if any('hal_sres' in (b.get('samplers') or ())
           for b in _pass_binds()):
        # R167: each triangle's object Auto Smooth threshold, for the
        # RAYBIAS terminator twin -- per-tri because the object count
        # is unbounded (the field file carries 109), where a uniform
        # ladder like obcolor's would cap out. Values join the cache
        # key: Auto Smooth edits must repack without a mesh edit.
        from . import gbuffer as GB2
        mesh2 = scene.mesh
        sres_obj = np.array(
            [float(getattr(o, 'smoothresh', 0.0) or 0.0)
             for o in (getattr(scene, 'objects', None) or ())],
            np.float32)
        if sres_obj.size == 0:
            sres_obj = np.zeros(1, np.float32)
        oidx = np.clip(np.asarray(
            getattr(mesh2, 'obj_index', None)
            if getattr(mesh2, 'obj_index', None) is not None
            else np.zeros(mesh2.tris.shape[0], np.int64),
            np.int64), 0, sres_obj.size - 1)
        per_tri = sres_obj[oidx]
        akey = ('sres', per_tri.tobytes()) + _mesh_key(scene.mesh)
        atlases['hal_sres'] = (akey,
                               lambda v=per_tri: GB2.pack_tri_scalar(v))

    if any('hal_lights' in (b.get('samplers') or ())
           for b in _pass_binds()):
        # R169: the per-light VALUE texture. The cache key carries the
        # packed bytes, so a lamp edit re-uploads this one tiny texture
        # -- and nothing else: the pass sources no longer contain the
        # values, so the plan above was a cache HIT.
        from .material import pack_light_texels
        _lt_arr = pack_light_texels(
            lights, job, shadows=shadows if SHADOW_TEXELS else None)
        atlases['hal_lights'] = (('lights', _lt_arr.tobytes()),
                                 lambda a=_lt_arr: a)
    if consts.get('fogtab'):
        # R251: the fog VALUE texture (core/fog.pack_fog_texels): like
        # hal_lights, per-frame data keyed by its bytes and repacked on
        # a plan-cache hit (a slider drag re-uploads 8 KB, never recompiles)
        from ..core.fog import pack_fog_texels as _pft
        _ft_arr = _pft(job)
        atlases['hal_fogtab'] = (('fogtab', _ft_arr.tobytes()),
                                 lambda a=_ft_arr: a)
    if consts.get('fogtab') and \
            (consts.get('fog') or {}).get('source') == 'BACKDROP':
        # R251 LIGHT-A2 (F008): the CPU's own backdrop at every pixel,
        # uploaded as the fog target (keyed by a crc of its bytes, not
        # the bytes themselves); repacked on a plan-cache hit below
        from ..core.fog import backdrop_atlas as _bda
        atlases['hal_backdrop'] = _bda(job, announce=True)

    # R174: the per-MATERIAL value texture. Every pass that lifted values
    # gets a row (hal_mrow rides its binds as 'mat_row'); the walk order
    # here is the pass construction order, deterministic per plan, and
    # the same binds objects live in the cached plan -- a HIT returns
    # rows and texture together, values already proven unchanged by the
    # signature.
    _mat_rows = []
    for b in _pass_binds():
        mv = b.get('mat_values')
        if mv:
            b['mat_row'] = len(_mat_rows)
            _mat_rows.append(mv)
    if _mat_rows:
        _mw = max(len(r) for r in _mat_rows)
        _ma = np.zeros((len(_mat_rows), _mw, 4), np.float32)
        for _ri, _row in enumerate(_mat_rows):
            _ma[_ri, :len(_row), 0] = np.asarray(_row, np.float32)
        atlases['hal_mats'] = (('mats', _ma.tobytes()),
                               lambda a=_ma: a)

    _ds_rows = sorted({tuple(b['dstab']) for b in _pass_binds()
                       if b.get('dstab')})
    if _ds_rows:
        # R251 (LIGHT-B2 F018): the DS materials' shininess tables --
        # the key carries the (material, Glossiness) pairs; Glossiness
        # is in _mat_sig, so a change re-plans and repacks
        _da = _pack_dstab(job, _ds_rows)
        atlases['hal_dstab'] = (('dstab', _da.tobytes()), lambda a=_da: a)
    if any('hal_circle' in (b.get('samplers') or ())
           for b in _pass_binds()) and 'hal_circle' not in atlases:
        # R251 (LIGHT-B2 F020, B13): a crand material appends the
        # sampling primitives (SAMPLING_GLSL declares hal_circle) with
        # no soft shadow, AO or radiosity in the frame -- the table is
        # registered here, after the bakes exist
        from ..core.patterns import CIRCLE256 as _C256

        def _build_circle_r251():
            img = np.zeros((1, 256, 4), np.float32)
            img[0, :, 0] = _C256[:, 0]
            img[0, :, 1] = _C256[:, 1]
            return img
        atlases['hal_circle'] = (('circle256', 1), _build_circle_r251)
    if any('hal_recip256' in (b.get('samplers') or ())
           for b in _pass_binds()) and 'hal_recip256' not in atlases:
        # R251 C088 (TEX-2): the CPU's own float32 reciprocals 1/1..1/256
        # as a 1-row texture -- both roads multiply by the SAME table,
        # never divide (the summed-area box)
        from ..core.texture import RECIP256 as _R256

        def _build_recip():
            img = np.zeros((1, 256, 4), np.float32)
            img[0, :, 0] = _R256
            return img
        atlases['hal_recip256'] = (('recip256', 1), _build_recip)
    if any('hal_stipple' in (b.get('samplers') or ())
           for b in _pass_binds()):
        # the CPU's own 64x64 threshold map, uploaded verbatim: both
        # devices compare the SAME baked opacity against the SAME
        # threshold values, so the keep-or-drop decision is identical
        pat = (consts.get('stipple') or {}).get('pattern', 'BAYER4')
        atlases['hal_stipple'] = _stipple_atlas_entry(pat, job)

    if unplanned:
        atlases['__unplanned'] = unplanned
    if sig is not None:
        _plan_store(sig, passes, atlases)
    return passes, None, atlases


def _stipple_atlas_entry(pat, job):
    """The hal_stipple atlas entry for pattern `pat`: the CPU's own
    threshold map, uploaded verbatim so both devices compare the SAME
    baked opacity against the SAME threshold values.

    R251 C015 (N64 RDP dither_alpha_en): for N64_NOISE the map is the
    CPU's FULL-FRAME 8-bit random (core/dither.noise_threshold_map),
    packed FOUR pixel columns per RGBA32F texel (pixel x in texel
    x >> 2, channel x & 3: 3.7 MB at 720p, the CPU array's own size)
    under a key STABLE across frames, ('stipple', 'N64_NOISE', H, W),
    with the frame and seed carried as the upload STAMP (a 3-tuple
    entry): one noise texture lives at a time, replaced through the
    graveyard when the stamp moves, and a re-plan of the same frame
    uploads nothing. The ordered kinds keep the 64x64 tile in .r and
    the 2-tuple entry; a kind with no map (an error-diffusion kind,
    '' for a stored number no item carries) bakes Bayer 4x4 by name,
    exactly shade_batch's fallback."""
    p = str(pat)
    if p == 'N64_NOISE':
        H, W = int(job.height), int(job.width)
        frame = int(getattr(job.scene, 'frame', 1) or 1)
        seed = int(getattr(job.settings, 'seed', 0) or 0)

        def _build_noise(h=H, w=W, f=frame, s=seed):
            from ..core.dither import threshold_map
            tm = np.asarray(threshold_map('N64_NOISE', h, w, frame=f,
                                          seed=s), np.float32)
            pad = (-w) % 4
            if pad:
                tm = np.pad(tm, ((0, 0), (0, pad)), mode='edge')
            return np.ascontiguousarray(tm.reshape(h, -1, 4))
        return (('stipple', 'N64_NOISE', H, W), _build_noise,
                (frame, seed))

    def _build_stipple(p=p):
        from ..core.dither import ORDERED, threshold_map
        if ORDERED.get(str(p)) is None:
            # R251: the CPU's own by-name fallback (shade_batch):
            # an error-diffusion kind, or '' for a stored number
            # no item carries, bakes Bayer 4x4 on both devices
            print(f'[Halcyon] transparency: stipple pattern '
                  f'{p!r} is not an ordered map; Bayer 4x4 '
                  'used (an error-diffusion kind, or a scene '
                  'saved before 1.90.0 with Screen Door at None, '
                  'reads back as this)')
            p = 'BAYER4'
        tm = threshold_map(p, 64, 64)
        out = np.zeros((64, 64, 4), np.float32)
        out[:, :, 0] = np.asarray(tm, np.float32)
        return out
    return (('stipple', p), _build_stipple)


def _material_name(job, mi):
    mats = getattr(job.scene, 'materials', None) or []
    return getattr(mats[mi], 'name', None) or f'material {mi}' \
        if 0 <= int(mi) < len(mats) else f'material {mi}'


def _present_materials(mesh, gbuf):
    """The material ids with at least one pixel in this frame's G-buffer."""
    try:
        covered = gbuf.tri >= 0
        if not covered.any() or getattr(mesh, 'mat_index', None) is None:
            return set()
        return set(int(m) for m in np.unique(mesh.mat_index[gbuf.tri[covered]]))
    except Exception:                                           # noqa: BLE001
        return set()


def _textures(job, gbuf):
    """The three packed G-buffer textures and their sizes."""
    from . import gbuffer as GB
    ids = GB.pack_ids(gbuf)
    attrs, side = GB.pack_attributes(job.scene.mesh, respect_smooth=True)
    tris, tside = GB.pack_tri_data(job.scene.mesh)
    return ids, attrs, side, tris, tside


def _pack_vscreen(job):
    """Per-corner screen positions for the Wireframe node's Pixel Size.

    (sx, sy, w) per triangle corner from the job's OWN sgrad cache --
    the same projection the mip footprints and wire_fields ride -- so
    the shader's world-per-pixel arithmetic runs on the CPU's exact
    numbers. CAMERA-DEPENDENT: packed per frame like the ids texture
    and the footprint field, never through the plan's atlas cache (an
    orbit must not serve stale screen positions -- the R78 lesson wears
    many costumes).
    """
    mesh = job.scene.mesh
    if getattr(job, '_sgrad_cache', None) is None:
        # the same lazy ensure wire_fields itself uses
        job.uv_screen_gradients(np.zeros(1, np.int32),
                                np.full((1, 3), 1.0 / 3.0, np.float32),
                                np.zeros((1, 2), np.float32))
    sx, sy, w = job._sgrad_cache
    tris = np.asarray(mesh.tris, np.int32)
    n = tris.shape[0] * 3
    side = int(np.ceil(np.sqrt(max(n, 1))))
    out = np.zeros((side * side, 4), np.float32)
    idx = tris.reshape(-1)
    out[:n, 0] = np.asarray(sx, np.float32)[idx]
    out[:n, 1] = np.asarray(sy, np.float32)[idx]
    out[:n, 2] = np.asarray(w, np.float32)[idx]
    return out.reshape(side, side, 4)


def _gather_pass_textures(bind_dicts, job_textures, up):
    """Driver textures for every pass's samplers, keyed by (PASS, name).

    Sampler names are POSITIONAL per material shader ('hal_tex0',
    'hal_tex1'...), so the frame-wide by-name map this replaces handed
    every material the FIRST material's texture -- "materials are all
    using the same one when they should be different", said the field,
    exactly, on any scene with two image-textured materials. The
    compiler sim binds per pass by design and could never see it: the
    ONE divergence between sim and driver was the bug. Keying by
    (id(pass binds), sampler) makes the driver bind per pass too; the
    content-keyed upload cache underneath still deduplicates the actual
    uploads, so a shared image costs one GPU texture either way.

    R255 (second review): "content-keyed" was a sum of every 13th ROW of
    the texture -- 2 of the 16 rows of a pixel-art texture, 5 of 64 --
    so a stroke painted between the sampled rows (or one that kept
    their rounded sum) kept the key, and every GPU frame sampled the
    texels from before it while the CPU device showed the new ones (341
    of 4,800 px). Each of the three keys now ends in the exact digest
    of the prepared pixels, taken once per prepared texture and
    remembered on it (mathx.held_digest; the mip stack and the
    summed-area table are built from those pixels and from nothing
    else). The row sum stays where it stood, for the edit made in place.
    """
    out = {}
    for binds in bind_dicts:
        for sname, key in (binds.get('textures') or {}).items():
            if (id(binds), sname) in out:
                continue
            tx = job_textures[key]
            ik = ('img', key, tx.width, tx.height,
                  round(float(tx.pixels[::13].sum()), 3),
                  getattr(tx, 'prep', None),              # R251 A12.13
                  _held_digest(tx, tx.pixels))
            out[(id(binds), sname)] = up(ik, lambda _t=tx: _t.pixels)
        # mip atlases: the CPU's OWN build_mips output, packed as a
        # vertical stack -- the driver filters the very texels the CPU
        # filters
        for sname, key in (binds.get('textures_mip') or {}).items():
            if (id(binds), sname) in out:
                continue
            tx = job_textures[key]
            mk = ('mipatlas', key, tx.width, tx.height,
                  round(float(tx.pixels[::13].sum()), 3),
                  getattr(tx, 'prep', None),              # R251 A12.13
                  _held_digest(tx, tx.pixels))
            from .material import mip_atlas as _mip_atlas
            out[(id(binds), sname)] = up(mk, lambda _t=tx: _mip_atlas(_t)[0])
        # R251 C088 (TEX-2): the summed-area atlases, keyed like the mips
        for sname, key in (binds.get('textures_sat') or {}).items():
            if (id(binds), sname) in out:
                continue
            tx = job_textures[key]
            sk = ('satatlas', key, tx.width, tx.height,
                  round(float(tx.pixels[::13].sum()), 3),
                  getattr(tx, 'prep', None),
                  _held_digest(tx, tx.pixels))
            from .material import sat_atlas as _sat_atlas
            out[(id(binds), sname)] = up(sk, lambda _t=tx: _sat_atlas(_t))
    return out


def _mesh_key(mesh):
    """A cheap content fingerprint of the mesh's packable attributes.

    The attribute and triangle-data textures depend only on the mesh, and a
    mesh holds still for most of an animation -- but a fresh export makes
    fresh arrays, so identity is useless as a key. A strided sum is not: it
    costs microseconds and changes when the data does.

    The vertex POSITIONS carry an exact digest of every byte beside their
    sum (core/mathx.content_digest has the why): a sum cannot see a
    translation whose components cancel, nor an object between the
    stride's samples, and a moved object must miss every cache keyed
    here -- the CPU's G-buffer cache (core/render.py imports this very
    function), the plan, the 'triaux' / 'sres' / attribute uploads --
    whichever way it moved.
    """
    v = mesh.verts
    stride = max(1, v.shape[0] // 512)
    tris = np.asarray(mesh.tris)
    tstride = max(1, tris.shape[0] // 512)
    parts = [int(v.shape[0]), int(tris.shape[0]),
             round(float(v[::stride].sum()), 3),
             _content_digest(v),
             # ORDER-SENSITIVE triangle fingerprint (R170): a winding
             # flip permutes each triangle's indices and a plain sum
             # never notices -- the G-buffer cache served a culled
             # frame for its mirror, and the tri/attr upload caches
             # carried the same latent hole. Weighting the three
             # corners differently makes any reorder change the key.
             int((tris[::tstride].astype(np.int64)
                  * np.array([[1, 3, 7]], np.int64)).sum())]
    nrm = getattr(mesh, 'normals', None)
    if nrm is not None:
        parts.append(round(float(np.asarray(nrm)[::stride].sum()), 3))
    uvs = getattr(mesh, 'uvs', None)
    if uvs is not None:
        parts.append(round(float(np.asarray(uvs)[::stride].sum()), 3))
    uvs2 = getattr(mesh, 'uvs2', None)
    if uvs2 is not None:
        # the second UV set rides the attribute texture too: a changed
        # layer must miss the upload cache exactly like the first
        parts.append(round(float(np.asarray(uvs2)[::stride].sum()), 3))
    mats = getattr(mesh, 'mat_index', None)
    if mats is not None:
        parts.append(int(np.asarray(mats)[::stride].sum()))
    # R251 C012: the vertex-format tag (a fine lattice can move the
    # strided sums by less than the 3-decimal rounding)
    parts.append(getattr(mesh, '_quant_tag', None))
    # R254: every OTHER array the uploads keyed here pack, digested whole
    parts.append(_attr_digests(mesh))
    return tuple(parts)


#: the arrays the mesh-keyed uploads read besides the positions:
#: gbuffer.pack_attributes (tris, normals, uvs, uvs2, colors, and the face
#: normal of every flat triangle), pack_tri_data (mat_index, obj_index),
#: pack_tri_aux and ink.pack_tri_fn (face_normals)
_MESH_KEY_ARRAYS = ('tris', 'normals', 'uvs', 'uvs2', 'colors', 'mat_index',
                    'obj_index', 'face_normals', 'smooth')


def _attr_digests(mesh):
    """mathx.content_digest of each array in _MESH_KEY_ARRAYS (None where
    the mesh has none), memoised on the mesh.

    The strided sums above read about 512 elements of each array, so a
    change that lies between the samples left the key where it was: a
    24-vertex box among 53,000 vertices switched from flat to smooth kept
    its old normals on the device (245 px wrong against a cold frame), and
    the same box given another material kept the old triangle table, so
    the material pass left its pixels unshaded and the device refused
    every frame. Only the positions were digested exactly.

    A fresh export makes fresh arrays and pays one pass over them (about
    1 ms per 2 MB); the memo holds the arrays themselves and is reused
    only while each attribute IS the array it digested, so a lights-only
    export, a draft and a refine -- all the same MeshData -- pay nothing.
    An edit made IN PLACE keeps the memo: the sums in the key still catch
    it exactly as far as they always did, no further."""
    arrs = tuple(getattr(mesh, name, None) for name in _MESH_KEY_ARRAYS)
    memo = getattr(mesh, '_attr_digest_memo', None)
    if memo is not None and len(memo[0]) == len(arrs) and \
            all(a is b for a, b in zip(memo[0], arrs)):
        return memo[1]
    out = tuple(None if a is None else _content_digest(np.asarray(a))
                for a in arrs)
    try:
        mesh._attr_digest_memo = (arrs, out)
    except Exception:                                           # noqa: BLE001
        pass
    return out


#: where the last driver frame's milliseconds went, for the self-test
LAST_TIMINGS = {}

#: where the last transparent-layer frame's milliseconds went -- the
#: printed split that lets a field paste name the next perf target
LAST_LAYER_TIMINGS = {}

#: scissor the per-layer passes and readbacks to each depth layer's own
#: bounding box. Module-level so the self test can A/B it against the
#: proven full-frame path on the driver itself; the Debug toggle
#: (settings.gpu_scissor) is the field's switch. Both must be on for
#: regions to apply.
REGION_DRAWS = True

#: one row resets a fragment's ids texel: bary zeroed, triangle -1
_IDS_CLEAR = np.array([0.0, 0.0, 0.0, -1.0], np.float32)


def _mat_eval(job, gbuf, mi):
    """(py, px, ctx, ev): one material's frame pixels, context and
    evaluator -- built ONCE per frame, shared by every CPU slice.

    Three consumers used to each build their own: the height image, the
    reflection rays and the refraction rays -- for the water that meant
    three context builds and three runs of the noise chain per frame.
    The context and the evaluator are pure functions of (frame,
    material), so they live on the job now (one job is one frame),
    keyed by the G-buffer's identity. Sharing the EVALUATOR is the
    point: its per-node cache means the noise heights evaluate once and
    every later ask -- the bend, the pre-pass image -- is a lookup.
    `ev` is None for a material with no node graph.
    """
    import time as _time
    from ..core.nodeeval import GraphEvaluator
    cache = getattr(job, '_hal_mat_eval', None)
    if cache is None or cache.get('__gbuf') is not gbuf:
        cache = {'__gbuf': gbuf}
        job._hal_mat_eval = cache
    mi = int(mi)
    got = cache.get(mi)
    if got is not None:
        return got
    t0 = _time.perf_counter()
    mesh = job.scene.mesh
    covered = gbuf.tri >= 0
    m = np.where(covered, mesh.mat_index[gbuf.tri], -1) \
        if mesh.mat_index is not None else \
        np.where(covered, 0, -1)
    py, px = np.nonzero(m == mi)
    if py.size == 0:
        got = (py, px, None, None)
    else:
        ctx = job.context(gbuf.tri[py, px], gbuf.bary[py, px], px, py,
                          np.ones(py.size, bool), None, 0, True)
        mat = job.scene.materials[mi] \
            if mi < len(job.scene.materials) else None
        graph = getattr(mat, 'graph', None) if mat is not None else None
        ev = GraphEvaluator(graph, ctx, job.textures,
                            getattr(mat, 'programs', None)) \
            if graph else None
        got = (py, px, ctx, ev)
    cache[mi] = got
    _RAY_BUILD[0] += (_time.perf_counter() - t0) * 1000.0
    return got


def _cpu_height_image(job, gbuf, mat_id, node_id):
    """A Bump height chain, evaluated by the renderer itself, as an image.

    The pre-pass is only a picture of the height over the frame -- so a
    chain the GLSL emitter refuses (Blender's sin-fract Noise family above
    all) does not have to refuse the material: the CPU evaluator produces
    the image with its own float64 arithmetic, exactly, and the GPU takes
    its neighbour differences from that. (h, 0, 0, keep), zeros outside
    the material's pixels, exactly the GPU pre-pass's output shape. The
    evaluator comes from the frame's shared per-material cache, so when
    the ray sweeps already ran the chain (or will), the heights are
    computed once.

    An ADAPTIVE REFINE pass evaluates only the flagged pixels and their
    one-pixel surround. The bump emitter fetches this image at exactly
    three texels per shaded pixel -- the pixel and its +x / +y
    neighbours -- and a refine pass shades only inside its mask, so
    every fetched texel lies inside the mask grown by one. Every texel
    outside it is never read; computing it was the single biggest cost
    of the field's first fast adaptive frame (a full height evaluation
    per material, per pass: 1.5 seconds times three passes of a
    14-second frame). The values at the computed texels are the full
    image's values bit for bit, so the picture cannot move.

    R253 (review): one pixel of surround PER LEVEL. A height chain that
    holds another Bump (the deferred pass refuses one it could emit
    whole, but a chain it cannot emit comes here, Bump and all -- a
    Bump inside a node group above all) evaluates that Bump right here,
    differencing these very pixels: its gradient on the surround ring
    needs the heights one pixel further out, and with the one ring the
    fetched texels there were cut -- 1.27 off at 446 of a 160x120
    probe's 3840 flagged pixels. `nodeeval.bump_levels` says how many
    Bumps deep the node's height reads, and the mask grows by that many
    pixels more (the outermost rings are evaluated and never fetched).
    """
    from ..core.nodeeval import VALUE
    h, w = gbuf.tri.shape
    img = np.zeros((h, w, 4), np.float32)
    rm = getattr(job.settings, '_refine_mask', None)
    if rm is None:
        py, px, _ctx, ev = _mat_eval(job, gbuf, mat_id)
        if py.size == 0 or ev is None:
            return img
    else:
        from ..core.nodeeval import bump_levels
        mat_l = job.scene.materials[mat_id] \
            if mat_id < len(job.scene.materials) else None
        levels = bump_levels(getattr(mat_l, 'graph', None))
        rings = 1 + next((k for k, ids in enumerate(levels)
                          if node_id in ids), 0)
        grow = rm
        for _ring in range(rings):
            last, grow = grow, grow.copy()
            grow[1:] |= last[:-1]
            grow[:-1] |= last[1:]
            grow[:, 1:] |= last[:, :-1]
            grow[:, :-1] |= last[:, 1:]
        mesh = job.scene.mesh
        covered = gbuf.tri >= 0
        m = np.where(covered, mesh.mat_index[gbuf.tri], -1) \
            if mesh.mat_index is not None else \
            np.where(covered, 0, -1)
        py, px = np.nonzero((m == int(mat_id)) & grow)
        if py.size == 0:
            return img
        from ..core.nodeeval import GraphEvaluator
        ctx = job.context(gbuf.tri[py, px], gbuf.bary[py, px], px, py,
                          np.ones(py.size, bool), None, 0, True)
        mat0 = job.scene.materials[mat_id] \
            if mat_id < len(job.scene.materials) else None
        graph0 = getattr(mat0, 'graph', None) if mat0 is not None else None
        ev = GraphEvaluator(graph0, ctx, job.textures,
                            getattr(mat0, 'programs', None)) \
            if graph0 else None
        if ev is None:
            return img
    mat = job.scene.materials[mat_id] \
        if mat_id < len(job.scene.materials) else None
    graph = getattr(mat, 'graph', None) if mat is not None else None
    node = (graph or {}).get('nodes', {}).get(node_id)
    hval = np.asarray(ev.input(node, 'Height', VALUE),
                      np.float32).reshape(-1)
    img[py, px, 0] = hval
    img[py, px, 3] = 1.0
    return img


def _reflective_mask(job, gbuf, rplan):
    """Which pixels want a reflection ray: covered, and reflective."""
    mesh = job.scene.mesh
    covered = gbuf.tri >= 0
    if mesh.mat_index is None:
        want = 0 in rplan['reflective']
        return covered if want else np.zeros_like(covered)
    mat_pix = np.where(covered, mesh.mat_index[gbuf.tri], -1)
    return np.isin(mat_pix, np.asarray(rplan['reflective'], np.int64))


def _ray_context(job, gbuf, py, px):
    """(ctx, N): the ray pixels' context and the normal the rays bend off.

    N is `normalize(ctx.N)` AFTER the master Normal chain -- evaluated
    with the CPU's own closure code (`GraphEvaluator` through
    `closure_to_surface`, the same calls `shade_batch` makes) for exactly
    the materials that bend, so a normal-mapped water builds the same
    rays on either device, by construction. This is CPU work proportional
    to the RAY count, not the frame: the one slice of a ray-traced frame
    that still runs the evaluator, and the price of exactness until a
    bend pre-pass earns its way in with a zero of its own.
    """
    from ..core import mathx as M
    from ..core.nodeeval import GraphEvaluator
    from ..core.render import closure_to_surface
    from .material import master_normal_linked

    ctx = job.context(gbuf.tri[py, px], gbuf.bary[py, px], px, py,
                      np.ones(py.size, bool), None, 0, True)
    N = M.normalize(ctx.N)
    mesh = job.scene.mesh
    m = mesh.mat_index[gbuf.tri[py, px]] if mesh.mat_index is not None \
        else np.zeros(py.size, np.int32)
    for mi in np.unique(m):
        mat = job.scene.materials[int(mi)] \
            if int(mi) < len(job.scene.materials) else None
        graph = getattr(mat, 'graph', None) if mat is not None else None
        if not master_normal_linked(graph):
            continue
        sel = np.nonzero(m == mi)[0]
        sub = job.context(gbuf.tri[py[sel], px[sel]],
                          gbuf.bary[py[sel], px[sel]], px[sel], py[sel],
                          np.ones(sel.size, bool), None, 0, True)
        ev = GraphEvaluator(graph, sub, job.textures,
                            getattr(mat, 'programs', None))
        cl, _disp = ev.evaluate_surface()
        _surf, _model, nrm = closure_to_surface(cl, sub, job.settings, mat,
                                                _lobe_vote(job, mat))
        if nrm is not None:
            N[sel] = M.normalize(nrm)
    return ctx, N


#: milliseconds spent building ray blocks (context + bent normals) since
#: the last reset -- the sweep loop reads it into LAST_TIMINGS so the
#: self-test can show how much of 'sweeps' is CPU-side ray construction
_RAY_BUILD = [0.0]


def _ray_blocks(job, gbuf, mats):
    """(py, px, P, I, N) for the pixels of `mats`, cached per material.

    The expensive halves of ray building -- `job.context` over the ray
    pixels and the evaluator run that bends the normal -- are pure
    functions of (frame, material). The water REFLECTS and REFRACTS, so
    both sweeps used to pay them over the same pixels; now each material
    pays once per frame and every caller gathers from the cache. The
    cache lives on the job (one job is one frame) and is keyed by the
    G-buffer's identity, so a re-rasterised frame never reuses stale
    pixels. Values are EXACTLY `_ray_context`'s: the per-material blocks
    are the same per-pixel arithmetic the mixed selection ran, and every
    consumer scatters by (py, px), so block order cannot change a pixel.
    """
    import time as _time
    from ..core import mathx as M
    from ..core.render import closure_to_surface
    from .material import master_normal_linked
    cache = getattr(job, '_hal_ray_blocks', None)
    if cache is None or cache.get('__gbuf') is not gbuf:
        cache = {'__gbuf': gbuf}
        job._hal_ray_blocks = cache
    blocks = []
    for mi in mats:
        mi = int(mi)
        blk = cache.get(mi)
        if blk is None:
            py, px, ctx, ev = _mat_eval(job, gbuf, mi)
            if py.size == 0:
                blk = (py, px, None, None, None)
            else:
                t0 = _time.perf_counter()
                # exactly _ray_context's bend: the master Normal chain
                # through the CPU's own closure code where one exists,
                # normalize(ctx.N) otherwise -- run through the SHARED
                # evaluator, so its node cache (the noise heights above
                # all) serves the pre-pass image too
                N = M.normalize(ctx.N)
                mat = job.scene.materials[mi] \
                    if mi < len(job.scene.materials) else None
                graph = getattr(mat, 'graph', None) \
                    if mat is not None else None
                if ev is not None and master_normal_linked(graph):
                    cl, _disp = ev.evaluate_surface()
                    _surf, _model, nrm = closure_to_surface(
                        cl, ctx, job.settings, mat, _lobe_vote(job, mat))
                    if nrm is not None:
                        N = M.normalize(nrm)
                blk = (py, px, np.asarray(ctx.P), np.asarray(ctx.I), N)
                _RAY_BUILD[0] += (_time.perf_counter() - t0) * 1000.0
            cache[mi] = blk
        blocks.append(blk)
    blocks = [b for b in blocks if b[0].size]
    if not blocks:
        z = np.zeros(0, np.int64)
        return z, z, None, None, None
    return (np.concatenate([b[0] for b in blocks]),
            np.concatenate([b[1] for b in blocks]),
            np.concatenate([b[2] for b in blocks]),
            np.concatenate([b[3] for b in blocks]),
            np.concatenate([b[4] for b in blocks]))


def _reflection_rays(job, gbuf, rplan):
    """(py, px, org, dirs): exactly `_add_raytraced`'s ray construction.

    N is the SHADING normal -- bent by the master Normal chain where one
    exists, UNFLIPPED -- V looks at the camera, the origin steps off the
    surface by the RAW ray bias (no floor, unlike the shadow branch), and
    the directions mirror V about N.
    """
    from ..core import mathx as M
    py, px, P, I, N = _ray_blocks(job, gbuf, rplan['reflective'])
    if py.size == 0:
        return py, px, None, None, None
    V = -M.normalize(I)
    dirs = M.reflect(-V, N).astype(np.float32)
    org = (P + N * rplan['bias']).astype(np.float32)
    return py, px, org, dirs, N.astype(np.float32)


def _secondary_ids(h, w, py, px, tid, u, v):
    """The hit points as an ids texture, aligned with the primary pixels.

    trace() fetches with bary [1-u-v, u, v]; pack_ids stores (b0, b1, b2,
    tri), so b0 = 1-u-v, b1 = u, b2 = v. Missed and non-reflective pixels
    keep tri -1 -- uncovered, so no secondary pass writes there.
    """
    sec = np.zeros((h, w, 4), np.float32)
    sec[:, :, 3] = -1.0
    hit = tid >= 0
    if hit.any():
        sec[py[hit], px[hit], 0] = 1.0 - u[hit] - v[hit]
        sec[py[hit], px[hit], 1] = u[hit]
        sec[py[hit], px[hit], 2] = v[hit]
        sec[py[hit], px[hit], 3] = tid[hit].astype(np.float32)
    return sec, hit


def _composite_reflections(job, gbuf, rplan, out, py, px, dirs, hit,
                           sec_img):
    """rgb += hit_colour * reflect * specular * reflect_color, in place.

    Hits take the secondary pass's colour; misses take `world_color` for
    the ray direction -- computed with the renderer's own function, so ANY
    world is exact here, however rich. The scale is a per-material
    constant (per-pixel specular was refused at plan time).
    """
    from ..core.render import world_color
    add = np.zeros((py.size, 3), np.float32)
    if hit.any():
        add[hit] = sec_img[py[hit], px[hit], :3]
    miss = ~hit
    if miss.any():
        wc = world_color(job.scene, job.settings, dirs[miss], job.textures,
                         int(miss.sum()), eye=job.eye)
        add[miss] = np.asarray(wc, np.float32)[:, :3]
    mesh = job.scene.mesh
    m = mesh.mat_index[gbuf.tri[py, px]] if mesh.mat_index is not None \
        else np.zeros(py.size, np.int32)
    scale = np.zeros((py.size, 3), np.float32)
    for mi, sc in rplan['scale'].items():
        scale[m == mi] = np.asarray(sc, np.float32)
    fac = _mirror_fresnel_factors(job, gbuf, rplan, py, px, m)
    out[py, px] = out[py, px] + add * scale * fac[:, None]
    return out


def _mirror_fresnel_factors(job, gbuf, rplan, py, px, mat_px):
    """Per-pixel Mirror > Fresnel multipliers for the reflect composite.

    Ones where no fresnel-mirrored material sits. The normal is the
    SHADING normal through `_ray_context` -- the same bent N the CPU
    scales surf.reflect with -- so a normal-mapped fresnel mirror
    matches by construction. Depth >= 2 plans refuse fresnel mirrors
    outright (a bounce chain would need the factor at every hit), so
    this only ever runs against the primary surface."""
    mf = rplan.get('mir_fres') or {}
    fac = np.ones(py.size, np.float32)
    if not mf:
        return fac
    from ..core import mathx as M
    from ..core.shading import bi_fresnel_fac
    for mi, (fres, blend) in mf.items():
        sel = np.nonzero(mat_px == int(mi))[0]
        if sel.size == 0:
            continue
        ctx, N = _ray_context(job, gbuf, py[sel], px[sel])
        ndv = (N * (-M.normalize(ctx.I))).sum(1)
        f = bi_fresnel_fac(-ndv, np.full(sel.size, blend, np.float32),
                           np.full(sel.size, fres, np.float32))
        fac[sel] = np.clip(f, 0.0, 1.0)
    return fac


def _no_layer_plan_why(job, atlases, tri):
    """The reason there is no layer plan, NAMED -- never the bare default.

    '__layers_why' carries a planning refusal verbatim. With neither key
    present, the plan found no see-through material at all -- yet the
    caller holds fragments, so the transparent subset and the layer
    predicate disagree. Name the first fragment material and what the
    predicate read from it, so the field console says the mechanism."""
    why = (atlases or {}).get('__layers_why')
    if why is not None:
        return why
    mats = job.scene.materials or []
    mat_index = getattr(job.scene.mesh, 'mat_index', None)
    if mat_index is not None and mat_index.size and tri.size:
        mi = int(mat_index[int(tri[0])])
        m = mats[mi] if 0 <= mi < len(mats) else None
        name = getattr(m, 'name', f'mat{mi}') if m is not None else f'mat{mi}'
        return (f"the layer plan is empty, yet fragments arrived from "
                f"'{name}' (opacity "
                f"{float(getattr(m, 'opacity', 1.0)):.3f}, has_alpha "
                f'{bool(getattr(m, "has_alpha", False))}, blend_mode '
                f"{getattr(m, 'blend_mode', 'INHERIT')} read as opaque "
                'to the layer predicate)')
    return 'the layer plan is empty and no fragment names a material'


def _layer_coverage(job, lpasses, tri):
    """Why some A-buffer fragment has NO layer pass, or None.

    The plan probes the materials `_split_by_alpha`'s predicate says can
    rasterise transparent fragments. This is the check that the mirror
    held for the actual fragments -- a discrepancy refuses by name
    instead of shading those fragments to nothing."""
    mat_index = getattr(job.scene.mesh, 'mat_index', None)
    fmats = (np.unique(mat_index[np.clip(tri, 0, mat_index.size - 1)])
             if mat_index is not None and mat_index.size else
             np.zeros(1, np.int64))
    have = {int(e[0]) for e in lpasses}
    for m in fmats:
        if int(m) not in have:
            mats = job.scene.materials or []
            name = getattr(mats[int(m)], 'name', f'mat{int(m)}') \
                if 0 <= int(m) < len(mats) else f'mat{int(m)}'
            return f"'{name}' rasterised transparent fragments but has " \
                   'no layer pass'
    return None


def _fragment_ids(h, w, py, px, tri, bary):
    """One transparency layer as an ids texture: (b0, b1, b2, tri).

    Exactly `_secondary_ids`' shape, from A-buffer fragments instead of
    ray hits -- the layer's pixels carry their own triangle and REAL
    barycentrics, everything else stays uncovered (tri -1)."""
    sec = np.zeros((h, w, 4), np.float32)
    sec[:, :, 3] = -1.0
    sec[py, px, 0] = bary[:, 0]
    sec[py, px, 1] = bary[:, 1]
    sec[py, px, 2] = bary[:, 2]
    sec[py, px, 3] = tri.astype(np.float32)
    return sec


def _layer_gbuf(h, w, py, px, tri, bary):
    """One layer's fragments as a virtual G-buffer surface.

    The ray machinery reads exactly two things from a surface -- `.tri`
    and `.bary` (the context builder takes the pixels' coordinates
    alongside) -- so a rank's fragments scattered into a GBuffer make a
    PRIMARY surface the sweeps can spawn rays from, with the fragment
    pixel as the sampling identity, exactly the CPU's."""
    from ..core import raster as CR
    vg = CR.GBuffer(w, h)
    vg.tri[py, px] = tri
    vg.bary[py, px] = bary
    return vg


def shade_fragments_frame(job, gbuf, tri, bary, px, py, rank):
    """A-buffer fragments shaded by the driver, layer by layer.

    Each depth layer's fragments become an ids texture; every
    see-through material's LAYER pass (real alpha out) draws over it,
    the per-pixel-disjoint materials merge under the proven blend, and
    -- under ray tracing -- the layer's fragments then spawn the SAME
    recursion the opaque frame runs, through `_run_sweeps` over a
    virtual surface built from the rank's own triangles and
    barycentrics. The gather returns per-fragment RGBA in the caller's
    order: rgb from the composited image, alpha from the layer pass.
    Returns (col (N,4), why): why non-None means the caller shades on
    the CPU as before. `LAST_LAYER_TIMINGS` holds where the
    milliseconds went, for the printed split.
    """
    import time as _time

    from . import device
    from . import marshal as _marshal

    _marshal.acct_reset()
    _RAY_BUILD[0] = 0.0
    # DISJOINT buckets: a millisecond lands in exactly one, and
    # `other_ms` is the honest remainder (total minus every bucket) --
    # the field's 1.25.59 split hid ~1.8 s of worker-side NumPy
    # (rank scans, scatters, gathers, copies) in exactly that gap, and
    # a remainder nobody prints is a cost nobody attacks
    tm = {'plan_ms': 0.0, 'compile_ms': 0.0, 'upload_ms': 0.0,
          'upload_mb': 0.0, 'draw_ms': 0.0, 'read_ms': 0.0,
          'sweep_ms': 0.0, 'other_ms': 0.0, 'total_ms': 0.0, 'ranks': 0,
          'scissor_px': 0.0, 'frame_px': 0.0}
    LAST_LAYER_TIMINGS.clear()
    t_all = _time.perf_counter()

    ok, why = device.probe()
    if not ok:
        return None, why
    t0 = _time.perf_counter()
    passes, why, atlases = plan_frame(job, gbuf)
    tm['plan_ms'] = (_time.perf_counter() - t0) * 1000.0
    if passes is None:
        return None, why
    lpasses = (atlases or {}).get('__layers')
    if not lpasses:
        return None, _no_layer_plan_why(job, atlases, tri)
    why = _layer_coverage(job, lpasses, tri)
    if why is not None:
        return None, why
    rplan = (atlases or {}).get('__reflect')
    env_plan = (atlases or {}).get('__env')
    h, w = gbuf.tri.shape
    from . import gbuffer as GB
    mesh = job.scene.mesh
    mkey = _mesh_key(mesh)
    holder = {}

    def build_attrs():
        arr, sd = GB.pack_attributes(mesh, respect_smooth=True)
        holder['side'] = sd
        return arr

    def build_tris():
        arr, sd = GB.pack_tri_data(mesh)
        holder['tside'] = sd
        return arr

    sec_lists = []
    if rplan is not None:
        sec_lists = list(rplan.get('secondary') or ()) \
            + list(rplan.get('secondary_mid') or ())
    t0 = _time.perf_counter()
    try:
        tex_attrs = device.upload_cached(('gb_attrs',) + mkey, build_attrs)
        tex_tris = device.upload_cached(('gb_tris',) + mkey, build_tris)
        tex_shadows = {sname: device.upload_cached(entry[0], entry[1],
                                                   *entry[2:])
                       for sname, entry in atlases.items()
                       if not sname.startswith('__')}
        srcs_all = []
        for _mi, _n, _s, binds in list(lpasses) + sec_lists:
            srcs_all.append(binds)
            srcs_all.extend(p[2] for p in (binds.get('prepasses') or ()))
        tex_images = _gather_pass_textures(srcs_all, job.textures,
                                           device.upload_cached)
    except Exception as exc:                                    # noqa: BLE001
        return None, f'uploading the layer textures failed: {exc}'
    tm['upload_ms'] += (_time.perf_counter() - t0) * 1000.0
    side = holder.get('side', int(tex_attrs.width))
    tside = holder.get('tside', int(tex_tris.width))
    uni = {'hal_attr_side': float(side), 'hal_slot_count': 4.0,
           'hal_tri_side': float(tside),
           'hal_eye': tuple(float(v) for v in job.eye),
           **_cam_uniforms(job)}

    radfield = (atlases or {}).get('__radfield')
    if radfield is not None:
        # layer fragments read the interpolated field like frame pixels
        # do (a transparent surface is still a SCREEN pixel). The grid
        # pass draws over the OPAQUE frame's ids; the executor reads the
        # small grid back and re-uploads it as a plain texture, so no
        # target outlives this block -- pure transport, tiny (the grid).
        try:
            ids_f, _a2, _s2, _t2, _ts2 = _textures(job, gbuf)
            tex_ids_f = device.upload(ids_f)
            rsrc, rbinds = radfield
            rspec = {'samplers': list(rbinds.get('samplers', ())),
                     'floats': ['hal_attr_side', 'hal_slot_count',
                                'hal_tri_side'],
                     'vec3': ['hal_eye', 'hal_cam_right', 'hal_cam_up', 'hal_cam_back']}
            rshader, rerr = device.compile_dynamic('HAL_RADFIELD', rsrc,
                                                   rspec)
            if rshader is None:
                return None, f'the driver rejected the radiosity grid ' \
                             f'pass (layers): {rerr}'
            rbind = {'hal_gb_ids': tex_ids_f, 'hal_gb_attrs': tex_attrs,
                     'hal_gb_tris': tex_tris}
            for sname in rbinds.get('samplers', ()):
                if sname not in rbind:
                    if sname not in tex_shadows:
                        return None, f'the radiosity grid pass wants ' \
                                     f'{sname} but nothing was packed'
                    rbind[sname] = tex_shadows[sname]
            gw_r, gh_r = rbinds['size']
            rtgt = device.Target(int(gw_r), int(gh_r))
            try:
                grid = device.draw_fullscreen(rshader, uni, rbind, rtgt,
                                              read=True, blend='NONE',
                                              clear=True)
            finally:
                rtgt.free()
            tex_shadows['hal_radfield'] = device.upload(
                np.asarray(grid, np.float32))
        except Exception as exc:                                # noqa: BLE001
            return None, f'the radiosity grid pass failed (layers): {exc}'

    built = []
    prepass_built = {}          # (mat_id, uname) -> ('gpu', shader, pbinds)
    #                             or ('cpu', node_id)
    t_compile = _time.perf_counter()
    for mat_id, name, src, binds in lpasses:
        prepasses = binds.get('prepasses') or ()
        pre_unames = {p[0] for p in prepasses}
        spec = {'samplers': ['hal_gb_ids', 'hal_gb_attrs', 'hal_gb_tris']
                + list(binds.get('samplers', ())),
                'floats': ['hal_attr_side', 'hal_slot_count',
                           'hal_tri_side']
                + list(binds.get('frame_uniforms', ())),
                'vec3': ['hal_eye', 'hal_cam_right', 'hal_cam_up', 'hal_cam_back']}
        shader, err = device.compile_dynamic(
            _pool_tag('HAL_TMAT', src, spec), src, spec)
        if shader is None:
            return None, f"the driver rejected '{name}' (layer): {err}"
        bind = {'hal_gb_attrs': tex_attrs, 'hal_gb_tris': tex_tris}
        for sname in binds.get('samplers', ()):
            if sname in pre_unames:
                continue            # a height image, drawn PER RANK below
            if sname in tex_shadows:
                bind[sname] = tex_shadows[sname]
            elif (id(binds), sname) in tex_images:
                bind[sname] = tex_images[(id(binds), sname)]
            else:
                return None, f"'{name}' (layer) wants {sname} but " \
                             'nothing was packed for it'
        extra = {}
        for u in binds.get('frame_uniforms', ()):
            if u == 'hal_time':
                extra[u] = float(getattr(job.scene, 'time', 0.0))
            elif u == 'hal_frame':
                extra[u] = float(getattr(job.scene, 'frame', 0))
            elif u == 'hal_spass':
                extra[u] = _sample_pass(job)
            elif u == 'hal_mrow':
                extra[u] = float(binds.get('mat_row', 0))
        # the Bump height pre-passes: the same shaders the opaque frame
        # compiles (same names, same sources -- cache hits), drawn per
        # RANK below so the neighbour differences ride each layer's own
        # surface, exactly the CPU's per-rank gradient fields
        for uname, psrc, pbinds in prepasses:
            if pbinds.get('cpu'):
                prepass_built[(mat_id, uname)] = ('cpu', pbinds['node'],
                                                  None)
                continue
            pspec = {'samplers': ['hal_gb_ids', 'hal_gb_attrs',
                                  'hal_gb_tris']
                     + list(pbinds.get('samplers', ())),
                     'floats': ['hal_attr_side', 'hal_slot_count',
                                'hal_tri_side']
                     + list(pbinds.get('frame_uniforms', ())),
                     'vec3': ['hal_eye', 'hal_cam_right', 'hal_cam_up', 'hal_cam_back']}
            pshader, perr = device.compile_dynamic(
                f'HAL_BUMP_{mat_id}_{uname}', psrc, pspec)
            if pshader is None:
                return None, f"the driver rejected '{name}' height " \
                             f'pass: {perr}'
            pbind = {'hal_gb_attrs': tex_attrs, 'hal_gb_tris': tex_tris}
            for sname in pbinds.get('samplers', ()):
                if (id(pbinds), sname) in tex_images:
                    pbind[sname] = tex_images[(id(pbinds), sname)]
                elif sname in tex_shadows:
                    pbind[sname] = tex_shadows[sname]
                else:
                    return None, f"'{name}' height pass wants {sname} " \
                                 'but nothing was packed for it'
            prepass_built[(mat_id, uname)] = ('gpu', pshader, pbind)
        built.append((mat_id, name, shader, bind, extra, prepasses))

    # the secondary (hit) passes, compiled ONCE for every layer's sweeps
    # -- the same names and sources shade_frame compiles, so a frame that
    # already ray-traced its opaque half pays nothing here
    sec_draws = {'secondary': [], 'secondary_mid': []}
    if rplan is not None:
        for which2 in ('secondary', 'secondary_mid'):
            tag2 = 'HAL_RMAT' if which2 == 'secondary' else 'HAL_RMATM'
            for mat_id, name, src, binds in (rplan.get(which2) or ()):
                spec2 = {'samplers': ['hal_gb_ids', 'hal_gb_attrs',
                                      'hal_gb_tris']
                         + list(binds.get('samplers', ())),
                         'floats': ['hal_attr_side', 'hal_slot_count',
                                    'hal_tri_side']
                         + list(binds.get('frame_uniforms', ())),
                         'vec3': ['hal_eye', 'hal_cam_right', 'hal_cam_up', 'hal_cam_back']}
                shader, err = device.compile_dynamic(
                    _pool_tag(tag2, src, spec2), src, spec2)
                if shader is None:
                    return None, f"the driver rejected '{name}' " \
                                 f'(hit): {err}'
                bind = {'hal_gb_attrs': tex_attrs,
                        'hal_gb_tris': tex_tris}
                for sname in binds.get('samplers', ()):
                    if sname in tex_shadows:
                        bind[sname] = tex_shadows[sname]
                    elif (id(binds), sname) in tex_images:
                        bind[sname] = tex_images[(id(binds), sname)]
                    else:
                        return None, f"'{name}' (hit) wants {sname} " \
                                     'but nothing was packed for it'
                extra = {}
                for u in binds.get('frame_uniforms', ()):
                    if u == 'hal_time':
                        extra[u] = float(getattr(job.scene, 'time', 0.0))
                    elif u == 'hal_frame':
                        extra[u] = float(getattr(job.scene, 'frame', 0))
                    elif u == 'hal_spass':
                        extra[u] = _sample_pass(job)
                    elif u == 'hal_mrow':
                        extra[u] = float(binds.get('mat_row', 0))
                sec_draws[which2].append((name, shader, bind, extra))
    tm['compile_ms'] = (_time.perf_counter() - t_compile) * 1000.0

    out = np.zeros((tri.size, 4), np.float32)
    top = int(rank.max()) if rank.size else -1
    need_vg = rplan is not None or any(
        kind == 'cpu' for kind, _a, _b in prepass_built.values())
    # a frame 16 layers deep pays the per-rank loop 16 times, and its
    # DEEP ranks are sparse -- the field split showed ~2s of nothing
    # but fresh 50 MB buffers. One ids buffer and one virtual surface
    # live for the whole loop; each rank scatters its fragments in and
    # scatters them back out (a reset proportional to the RANK, not the
    # frame). The evaluator caches key on surface identity, so reusing
    # the object gets FRESH cache dicts per rank instead.
    ids = np.zeros((h, w, 4), np.float32)
    ids[:, :, 3] = -1.0
    vg = None
    if need_vg:
        from ..core import raster as CR
        vg = CR.GBuffer(w, h)
    # one stable sort instead of a full `rank == r` scan per layer: a
    # 16-deep frame paid sixteen passes over every fragment in the
    # frame just to FIND each layer. Stable argsort keeps equal ranks
    # in original order, so each slice is bit-identical to nonzero's
    # ascending indices -- the same pattern the compositor's own layer
    # loop has always used.
    rorder = np.argsort(rank, kind='stable')
    rbounds = np.searchsorted(rank[rorder], np.arange(top + 2))
    # targets live for the WHOLE loop: the 1.25.60 field frame allocated
    # and freed a ~50 MB offscreen per layer (plus one per sweep level
    # and one per height pre-pass) -- driver allocations at that size
    # are milliseconds each, sixteen layers deep. Every pass full-clears
    # before its first draw, so a reused target is semantically a fresh
    # one; every rank draws at least one pass (coverage guaranteed it),
    # so a read can never see a stale layer.
    pools = {'layer': None, 'sec': None, 'pre': {}}

    def _free_pools():
        if pools['layer'] is not None:
            pools['layer'].free()
        if pools['sec'] is not None:
            pools['sec'].free()
        for _tgt, _tex in pools['pre'].values():
            _tgt.free()
        pools['layer'] = pools['sec'] = None
        pools['pre'] = {}

    def _fail(msg):
        _free_pools()
        return None, msg

    # scissoring: a depth layer's passes and readbacks cost its own
    # bounding box, not the frame. Pure transport -- the same pixels
    # shade either way (the self test proves the two paths identical on
    # the driver) -- and the Debug toggle turns it off if a driver ever
    # disagrees about the newer region-read path.
    region_on = REGION_DRAWS and \
        bool(getattr(getattr(job, 'settings', None), 'gpu_scissor', True))
    # R253: the render region's box (core/render puts it on the job):
    # a rank's fragments OUTSIDE it never draw (their colour stays the
    # zero `out` starts at, and the composite's pixels outside the rect
    # are cut at the frame's exit), and the rank's scissor is its own
    # bbox AND the rect -- regardless of the Debug toggle, which keeps
    # governing the per-rank bbox alone
    _rr = getattr(job, 'region', None)
    if _rr is not None:
        _rr = tuple(int(v) for v in _rr)
    for r in range(top + 1):
        sel = rorder[rbounds[r]:rbounds[r + 1]]
        if sel.size == 0:
            continue
        if _rr is not None:
            _in = ((px[sel] >= _rr[0]) & (px[sel] < _rr[0] + _rr[2])
                   & (py[sel] >= _rr[1]) & (py[sel] < _rr[1] + _rr[3]))
            sel = sel[_in]
            if sel.size == 0:
                continue
        tm['ranks'] += 1
        spy, spx = py[sel], px[sel]
        ids[spy, spx, :3] = bary[sel]
        ids[spy, spx, 3] = tri[sel].astype(np.float32)
        if region_on or _rr is not None:
            x0 = int(spx.min())
            y0 = int(spy.min())
            region = (x0, y0, int(spx.max()) + 1 - x0,
                      int(spy.max()) + 1 - y0)
            if not region_on:
                # the Debug toggle is off: the rect itself is the box
                x0, y0 = _rr[0], _rr[1]
                region = _rr
            tm['scissor_px'] += float(region[2]) * float(region[3])
        else:
            x0 = y0 = 0
            region = None
            tm['scissor_px'] += float(w) * float(h)
        tm['frame_px'] += float(w) * float(h)
        # only the materials PRESENT in this rank draw: a pass with no
        # keep pixels writes nothing, so skipping it is bit-identical
        # -- and a deep, sparse rank usually holds one material, not
        # the whole scene's list
        rank_mats = set(
            int(m) for m in np.unique(mesh.mat_index[tri[sel]])) \
            if mesh.mat_index is not None else {0}
        t0 = _time.perf_counter()
        try:
            tex_ids = device.upload(ids)
        except Exception as exc:                                # noqa: BLE001
            return _fail(f'uploading layer {r} failed: {exc}')
        tm['upload_ms'] += (_time.perf_counter() - t0) * 1000.0
        tm['upload_mb'] += ids.nbytes / 1e6
        if vg is not None:
            vg.tri[spy, spx] = tri[sel]
            vg.bary[spy, spx] = bary[sel]
            # fresh per-rank evaluator caches: the caches key on the
            # surface OBJECT, and this object now holds a new rank
            job._hal_mat_eval = {'__gbuf': vg}
            job._hal_ray_blocks = {'__gbuf': vg}
        # the rank's height pre-passes: drawn over THIS layer's ids (or
        # CPU-evaluated over its virtual surface), so the neighbour
        # differences ride the rank's own coverage -- the same
        # definition the CPU's per-rank gradient fields use. Absent
        # materials' pre-passes skip with their materials.
        pre_tex = {}
        rd0 = tm['read_ms']
        t0 = _time.perf_counter()
        try:
            for key, entry in prepass_built.items():
                if key[0] not in rank_mats:
                    continue
                kind = entry[0]
                if kind == 'cpu':
                    himg = _cpu_height_image(job, vg, key[0], entry[1])
                    pre_tex[key] = device.upload(himg)
                else:
                    _kind, pshader, pbind = entry
                    pooled = pools['pre'].get(key)
                    if pooled is None:
                        tgt = device.Target(w, h)
                        pooled = (tgt, device.target_texture(tgt))
                        pools['pre'][key] = pooled
                    tgt, tex_handle = pooled
                    pb = dict(pbind)
                    pb['hal_gb_ids'] = tex_ids
                    device.draw_fullscreen(pshader, uni, pb, tgt,
                                           read=False, blend='NONE',
                                           clear=True, region=region)
                    pre_tex[key] = tex_handle
        except Exception as exc:                                # noqa: BLE001
            return _fail(f'layer {r} height pass failed: {exc}')
        if pools['layer'] is None:
            pools['layer'] = device.Target(w, h)
        target = pools['layer']
        try:
            # ALPHA_PREMULT -- the SAME blend every proven
            # multi-material one-target merge uses (the opaque frame,
            # the secondary sweeps). Materials are disjoint per pixel,
            # so out = src + dst*(1-src.a) IS the plain sum the
            # front-end's `acc += got` does: at a material's own
            # pixels dst is 0; everywhere else src is vec4(0) with
            # src.a 0, leaving dst intact. The first field run of
            # this path used ADDITIVE_PREMULT -- the engine's only
            # never-proven blend state -- and mismatched 1036 px;
            # never stand new driver state under a new feature when
            # a proven state computes the same thing.
            # R175: the rank's passes and its readback in ONE crossing.
            _rank_burst = []
            for mat_id, name, shader, bind, extra, prepasses in built:
                if mat_id not in rank_mats:
                    continue
                b = dict(bind)
                b['hal_gb_ids'] = tex_ids
                for uname, _ps, _pb in prepasses:
                    b[uname] = pre_tex[(mat_id, uname)]
                _rank_burst.append(
                    (shader, {**uni, **extra} if extra else uni, b,
                     target, 'ALPHA_PREMULT', not _rank_burst, region))
            # the fused burst counts under draw_ms (the outer window);
            # read_ms keeps only reads that still cross alone
            img = device.draw_many(_rank_burst, read=target,
                                   read_region=region)
        except Exception as exc:                                # noqa: BLE001
            return _fail(f'layer {r} draw failed: {exc}')
        tm['draw_ms'] += (_time.perf_counter() - t0) * 1000.0 \
            - (tm['read_ms'] - rd0)
        if rplan is not None:
            # the recursion, from THIS layer's surface: the rank's
            # fragments spawn the same tree the opaque frame does
            from . import rtrace as RT

            def draw_secondary(plist, sec_ids, level, hit_region=None,
                               _region=region, _x0=x0, _y0=y0):
                tu = _time.perf_counter()
                try:
                    tex_sec = device.upload(sec_ids)
                except Exception as exc:                        # noqa: BLE001
                    raise _SweepFail(f'uploading the layer level-{level} '
                                     f'ray buffer failed: {exc}')
                tm['upload_ms'] += (_time.perf_counter() - tu) * 1000.0
                tm['upload_mb'] += sec_ids.nbytes / 1e6
                drawn = sec_draws['secondary'] \
                    if plist is rplan['secondary'] \
                    else sec_draws['secondary_mid']
                if pools['sec'] is None:
                    pools['sec'] = device.Target(w, h)
                t2 = pools['sec']
                try:
                    # R175: the sweep's passes + readback, one crossing
                    _sec_burst = []
                    for i2, (nm2, sh2, bd2, ex2) in enumerate(drawn):
                        b2 = dict(bd2)
                        b2['hal_gb_ids'] = tex_sec
                        _sec_burst.append(
                            (sh2, {**uni, **ex2} if ex2 else uni, b2,
                             t2, 'ALPHA_PREMULT', i2 == 0, _region))
                    sec_r = device.draw_many(_sec_burst, read=t2,
                                             read_region=_region)
                except _SweepFail:
                    raise
                except Exception as exc:                        # noqa: BLE001
                    raise _SweepFail(f'the layer level-{level} ray '
                                     f'passes failed: {exc}')
                if _region is None:
                    return sec_r
                # the sweeps composite over full-frame arrays; outside
                # the rank's box no ray was spawned, so zeros there are
                # exactly what the full-frame read's cleared background
                # held
                sec_img = np.zeros((h, w, 4), np.float32)
                sec_img[_y0:_y0 + _region[3],
                        _x0:_x0 + _region[2]] = sec_r
                return sec_img

            def isect(org, dirs):
                got_h, why_r = RT.intersect_frame(job.bvh, org, dirs)
                if got_h is None:
                    raise _SweepFail(f'the layer ray trace failed: '
                                     f'{why_r}')
                return got_h

            if region is None:
                rgb = np.ascontiguousarray(img[:, :, :3], np.float32)
            else:
                # the sweeps work the full frame; the layer's colours
                # sit in its box and the rest never spawned a ray
                rgb = np.zeros((h, w, 3), np.float32)
                rgb[y0:y0 + region[3], x0:x0 + region[2]] = img[:, :, :3]
            # the sweep bucket must stay DISJOINT from uploads and
            # reads: draw_secondary uploads and reads inside this
            # window, and double-counted milliseconds would make the
            # printed remainder lie small
            up0, rr0 = tm['upload_ms'], tm['read_ms']
            t0 = _time.perf_counter()
            try:
                rgb = _run_sweeps(job, vg, rplan, rgb, draw_secondary,
                                  isect, env=env_plan)
            except _SweepFail as sf:
                return _fail(str(sf))
            except Exception as exc:                            # noqa: BLE001
                return _fail(f'the layer {r} sweeps failed: '
                             f'{type(exc).__name__}: {exc}')
            tm['sweep_ms'] += max(
                (_time.perf_counter() - t0) * 1000.0
                - (tm['upload_ms'] - up0) - (tm['read_ms'] - rr0), 0.0)
            out[sel, :3] = rgb[spy, spx]
            out[sel, 3] = img[spy - y0, spx - x0, 3]
        else:
            out[sel] = img[spy - y0, spx - x0, :4]
        # scatter back OUT: the reset costs the rank, not the frame
        ids[spy, spx] = _IDS_CLEAR
        if vg is not None:
            vg.tri[spy, spx] = -1
    _free_pools()
    if vg is not None:
        # the per-rank evaluator caches keyed on this vg object; leave
        # nothing dangling for whatever shades next on this job
        job._hal_mat_eval = {}
        job._hal_ray_blocks = {}
    tm['ray_build_ms'] = float(_RAY_BUILD[0])
    tm['total_ms'] = (_time.perf_counter() - t_all) * 1000.0
    tm['other_ms'] = max(
        tm['total_ms'] - tm['plan_ms'] - tm['compile_ms']
        - tm['upload_ms'] - tm['draw_ms'] - tm['read_ms']
        - tm['sweep_ms'], 0.0)
    tm.update(_marshal.acct())
    LAST_LAYER_TIMINGS.update(tm)
    if getattr(job.settings, 'fog', False):
        # the CPU fogs every layer fragment inside shade_batch; the
        # gathered driver colours take the same apply_fog on the way out
        # (vertex-rate materials never reach layer passes -- refused)
        from ..core.render import fog_for_points
        out[:, :3] = fog_for_points(job, tri, bary, out[:, :3])
    return out, None


def simulate_fragments(job, gbuf, tri, bary, px, py, rank):
    """The layer passes through the front-end: the headless proof.

    Same layers, same sources, same additive merge (a sum in NumPy),
    same gather -- returns (col (N,4), why)."""
    from ..core.texture import Texture
    from ..shaders.compiler import try_compile

    passes, why, atlases = plan_frame(job, gbuf)
    if passes is None:
        return None, why
    lpasses = (atlases or {}).get('__layers')
    if not lpasses:
        return None, _no_layer_plan_why(job, atlases, tri)
    why = _layer_coverage(job, lpasses, tri)
    if why is not None:
        return None, why
    h, w = gbuf.tri.shape
    _ids0, attrs, side, tris_t, tside = _textures(job, gbuf)
    yy, xx = np.mgrid[0:h, 0:w]
    uv = np.stack([(xx.ravel() + 0.5) / w, (yy.ravel() + 0.5) / h],
                  1).astype(np.float32)
    n = h * w
    base = {
        'hal_gb_attrs': Texture(attrs, colorspace='Non-Color',
                                filt='NEAREST', wrap='EXTEND'),
        'hal_gb_tris': Texture(tris_t, colorspace='Non-Color',
                               filt='NEAREST', wrap='EXTEND'),
    }
    for sname, entry in (atlases or {}).items():
        if sname.startswith('__'):
            continue
        _key, build = entry[0], entry[1]    # a stamped entry is a 3-tuple
        base[sname] = sim_texture(build())
    if (atlases or {}).get('__radfield') is not None:
        ids_f, _a2, _s2, _t2, _ts2 = _textures(job, gbuf)
        rtex, rwhy = _sim_radfield(atlases['__radfield'], job, ids_f,
                                   base, side, tside)
        if rtex is None:
            return None, rwhy
        base['hal_radfield'] = rtex
    rplan = (atlases or {}).get('__reflect')
    env_plan = (atlases or {}).get('__env')

    def uni_for(binds2, ids_arr):
        uni2 = dict(base)
        uni2['hal_gb_ids'] = Texture(ids_arr, colorspace='Non-Color',
                                     filt='NEAREST', wrap='EXTEND')
        for sname, key in (binds2.get('textures') or {}).items():
            uni2[sname] = Texture(job.textures[key].pixels,
                                  colorspace='Non-Color',
                                  filt='NEAREST', wrap='EXTEND')
        uni2['hal_attr_side'] = np.full(n, float(side), np.float32)
        uni2['hal_slot_count'] = np.full(n, 4.0, np.float32)
        uni2['hal_tri_side'] = np.full(n, float(tside), np.float32)
        uni2['hal_eye'] = np.tile(np.asarray(job.eye,
                                             np.float32)[None, :],
                                  (n, 1))
        for _cn, _cv in _cam_uniforms(job).items():
            uni2[_cn] = np.tile(np.asarray(_cv, np.float32)[None, :],
                                (n, 1))
        uni2['hal_time'] = np.full(n, float(getattr(job.scene, 'time',
                                                    0.0)), np.float32)
        uni2['hal_frame'] = np.full(n, float(getattr(job.scene,
                                                     'frame', 0)),
                                    np.float32)
        uni2['hal_spass'] = np.full(n, _sample_pass(job), np.float32)
        uni2['hal_mrow'] = np.full(n, float(binds2.get('mat_row', 0)),
                                   np.float32)
        uni2['vUV'] = uv
        return uni2

    progs = []
    pre_progs = {}              # (mat_id, uname) -> ('gpu', prog, pbinds)
    #                             or ('cpu', node_id, None)
    for mat_id, name, src, binds in lpasses:
        sim_src = src.replace('in vec2 vUV;', 'uniform vec2 vUV;')
        prog, err = try_compile(sim_src, 'GLSL')
        if prog is None:
            return None, f"'{name}' (layer) would not compile: {err}"
        for uname, psrc, pbinds in (binds.get('prepasses') or ()):
            if pbinds.get('cpu'):
                pre_progs[(mat_id, uname)] = ('cpu', pbinds['node'], None)
                continue
            pp = psrc.replace('in vec2 vUV;', 'uniform vec2 vUV;')
            pprog, perr = try_compile(pp, 'GLSL')
            if pprog is None:
                return None, f"'{name}' height pass would not " \
                             f'compile: {perr}'
            pre_progs[(mat_id, uname)] = ('gpu', pprog, pbinds)
        progs.append((mat_id, name, prog, binds))

    sec_progs = {'secondary': [], 'secondary_mid': []}
    if rplan is not None:
        for which2 in ('secondary', 'secondary_mid'):
            for mat_id, name, src, binds in (rplan.get(which2) or ()):
                pp = src.replace('in vec2 vUV;', 'uniform vec2 vUV;')
                prog, err = try_compile(pp, 'GLSL')
                if prog is None:
                    return None, f"'{name}' (hit) would not " \
                                 f'compile: {err}'
                sec_progs[which2].append((mat_id, name, prog, binds))

    out = np.zeros((tri.size, 4), np.float32)
    top = int(rank.max()) if rank.size else -1
    need_vg = rplan is not None or any(
        k == 'cpu' for k, _a, _b in pre_progs.values())
    for r in range(top + 1):
        sel = np.nonzero(rank == r)[0]
        if sel.size == 0:
            continue
        ids = _fragment_ids(h, w, py[sel], px[sel], tri[sel], bary[sel])
        vg = _layer_gbuf(h, w, py[sel], px[sel], tri[sel], bary[sel]) \
            if need_vg else None
        # the driver's own skip, mirrored: only the materials PRESENT
        # in this rank run (an absent material adds zeros -- skipping
        # is bit-identical)
        mesh_l = job.scene.mesh
        rank_mats = set(
            int(m) for m in np.unique(mesh_l.mat_index[tri[sel]])) \
            if mesh_l.mat_index is not None else {0}
        # the rank's height pre-pass images, over ITS OWN surface
        pre_imgs = {}
        for key, entry in pre_progs.items():
            if key[0] not in rank_mats:
                continue
            if entry[0] == 'cpu':
                pre_imgs[key] = _cpu_height_image(job, vg, key[0],
                                                  entry[1])
            else:
                _k, pprog, pbinds = entry
                pgot = pprog.run(uni_for(pbinds, ids), {}, n)[0]['Color']
                pre_imgs[key] = pgot.reshape(h, w, 4)
        acc = np.zeros((n, 4), np.float32)
        for mat_id, name, prog, binds in progs:
            if mat_id not in rank_mats:
                continue
            u = uni_for(binds, ids)
            for uname, _ps, _pb in (binds.get('prepasses') or ()):
                u[uname] = Texture(pre_imgs[(mat_id, uname)],
                                   colorspace='Non-Color',
                                   filt='NEAREST', wrap='EXTEND')
            got = prog.run(u, {}, n)[0]['Color']
            acc += got                       # additive: keeps are disjoint
        img = acc.reshape(h, w, 4)
        if rplan is not None:
            from .rtrace import simulate_intersect

            def draw_secondary(plist, sec_ids, _level, hit_region=None):
                plist_progs = sec_progs['secondary'] \
                    if plist is rplan['secondary'] \
                    else sec_progs['secondary_mid']
                acc3 = np.zeros((n, 3), np.float32)
                for _mi2, name2, prog2, binds2 in plist_progs:
                    got2 = prog2.run(uni_for(binds2, sec_ids), {},
                                     n)[0]['Color']
                    keep2 = got2[:, 3] > 0.5
                    acc3[keep2] = got2[keep2, :3]
                return acc3.reshape(h, w, 3)

            def isect(org, dirs):
                return simulate_intersect(job.bvh, org, dirs, 1e30)

            rgb = np.ascontiguousarray(img[:, :, :3], np.float32)
            try:
                rgb = _run_sweeps(job, vg, rplan, rgb, draw_secondary,
                                  isect, env=env_plan)
            except _SweepFail as sf:
                return None, str(sf)
            out[sel, :3] = rgb[py[sel], px[sel]]
            out[sel, 3] = img[py[sel], px[sel], 3]
        else:
            out[sel] = img[py[sel], px[sel], :4]
    if getattr(job.settings, 'fog', False):
        # the front-end mirror of the gather fog above
        from ..core.render import fog_for_points
        out[:, :3] = fog_for_points(job, tri, bary, out[:, :3])
    return out, None


def _refraction_rays(job, gbuf, rplan):
    """(py, px, org, dirs): the refraction half of `_add_raytraced`.

    Per-fragment eta chosen by which side of the surface the camera sees
    (dot(N, V) < 0 means exiting), GLSL refract with the total-internal-
    reflection fallback to a mirror bounce, and the origin stepped INTO
    the surface by the raw ray bias.
    """
    from ..core import mathx as M
    mesh = job.scene.mesh
    py, px, P, I, N = _ray_blocks(job, gbuf, rplan['refractive'])
    if py.size == 0:
        return py, px, None, None, None
    V = -M.normalize(I)
    m = mesh.mat_index[gbuf.tri[py, px]] if mesh.mat_index is not None \
        else np.zeros(py.size, np.int32)
    ior = np.ones(py.size, np.float32)
    for mi, spec in rplan['refract'].items():
        ior[m == mi] = spec['ior']
    eta = np.where(M.dot(N, V) < 0, ior, 1.0 / ior)
    T = M.refract(-V, N, eta)
    bad = (T * T).sum(1) < 1e-9
    T = np.where(bad[:, None], M.reflect(-V, N), T).astype(np.float32)
    org = (P - N * rplan['bias']).astype(np.float32)
    return py, px, org, T, None


class _SweepFail(Exception):
    """A sweep stage failed; the message is the caller-facing reason."""


def _hit_surface(job, tris, bary):
    """(P, I, N, m): a hit surface's shading frame, the CPU's own way.

    ctx.px is None at a hit, so the Bump node is a wire and only the
    Normal Map chain bends: the same normal the CPU's hit shading uses.
    I is P - eye (ctx.I always is), so V stays the camera direction.
    """
    from ..core import mathx as M
    from ..core.nodeeval import GraphEvaluator
    from ..core.render import closure_to_surface
    from .material import master_normal_linked

    tris = np.asarray(tris, np.int32)
    ctx = job.context(tris, bary, None, None,
                      np.ones(tris.size, bool), None, 0, True)
    N = M.normalize(ctx.N)
    mesh = job.scene.mesh
    m = mesh.mat_index[tris] if mesh.mat_index is not None \
        else np.zeros(tris.size, np.int32)
    for mi in np.unique(m):
        mat = job.scene.materials[int(mi)] \
            if int(mi) < len(job.scene.materials) else None
        graph = getattr(mat, 'graph', None) if mat is not None else None
        if not master_normal_linked(graph):
            continue
        sel = np.nonzero(m == mi)[0]
        sub = job.context(tris[sel], bary[sel], None, None,
                          np.ones(sel.size, bool), None, 0, True)
        ev = GraphEvaluator(graph, sub, job.textures,
                            getattr(mat, 'programs', None))
        cl, _disp = ev.evaluate_surface()
        _surf, _model, nrm = closure_to_surface(cl, sub, job.settings, mat,
                                                _lobe_vote(job, mat))
        if nrm is not None:
            N[sel] = M.normalize(nrm)
    return np.asarray(ctx.P), np.asarray(ctx.I), N, m


def _hit_rays(job, tris, bary, which, rplan):
    """(org, dirs, N): rays FROM hit surfaces -- the CPU's recursion step.

    Reflection steps OFF the surface, refraction INTO it, both by the
    raw bias, exactly `_add_raytraced` at a hit batch. N rides along
    for the blur cone's tangent frame.
    """
    from ..core import mathx as M
    P, I, N, m = _hit_surface(job, tris, bary)
    V = -M.normalize(I)
    if which == 'reflective':
        dirs = M.reflect(-V, N).astype(np.float32)
        org = (P + N * rplan['bias']).astype(np.float32)
        return org, dirs, N.astype(np.float32)
    ior = np.ones(np.asarray(tris).size, np.float32)
    for mi, spec in rplan['refract'].items():
        ior[m == mi] = spec['ior']
    eta = np.where(M.dot(N, V) < 0, ior, 1.0 / ior)
    T = M.refract(-V, N, eta)
    bad = (T * T).sum(1) < 1e-9
    dirs = np.where(bad[:, None], M.reflect(-V, N), T).astype(np.float32)
    org = (P - N * rplan['bias']).astype(np.float32)
    return org, dirs, N.astype(np.float32)


def _cone_jitter(R, N, px, py, k, seed, blur_deg):
    """Sample k of the blur cone: `_blurred_reflection`, ray for ray.

    The same deterministic streams (BLUR_SALT, the pixel identity that
    follows a ray through the whole recursion), the same tangent-disk
    construction, the same fold to the mirror direction for rays bent
    below the surface -- so the cone's rays are the CPU's own on either
    backend.
    """
    from ..core import mathx as M
    from ..core import patterns as PT
    from ..core.render import ShadeJob
    half = np.float32(np.tan(np.radians(max(blur_deg, 0.0)) * 0.5))
    t, b = M.orthonormal_basis(R)
    z = 2 * k + ShadeJob.BLUR_SALT + 7919 * seed
    sx = np.asarray(px, np.int64)
    sy = np.asarray(py, np.int64)
    u1 = PT.sample_u(sx, sy, z)
    ca, sa = PT.sample_circle(PT.sample_u(sx, sy, z + 1))
    r = np.sqrt(u1) * half
    d = M.normalize(R + t * (r * ca)[:, None] + b * (r * sa)[:, None])
    below = M.dot(d, N) <= 0.0
    return np.where(below[:, None], R, d).astype(np.float32)


def _apply_cpu_env_primary(job, gbuf, env_scales, out):
    """out[material px] += world(R) * scale: the renderer's OWN env term.

    For worlds richer than the baked GLSL paths -- the Bryce sky lab,
    STARFIELD, PHYSICAL, HDRI, a world node graph, the ground plane --
    the environment reflection is evaluated by `world_color` itself
    along the reflected rays and added AFTER readback. Exact for any
    world by construction: the CPU adds this term last (fog refuses),
    and the reflected rays use the same bent, unflipped normals the
    proven ray machinery uses.
    """
    from ..core import mathx as M
    from ..core.render import world_color
    if not env_scales:
        return out
    for mi, scale in env_scales.items():
        py, px, P, I, N = _ray_blocks(job, gbuf, [int(mi)])
        if py.size == 0:
            continue
        V = -M.normalize(I)
        R = M.reflect(-V, N).astype(np.float32)
        env = np.asarray(world_color(job.scene, job.settings, R,
                                     job.textures, int(py.size),
                                     eye=job.eye), np.float32)[:, :3]
        out[py, px] = out[py, px] + env * np.asarray(scale, np.float32)
    return out


def _apply_cpu_env_hits(job, rplan, env_scales, img, py, px, tid, u, v):
    """img[hit px] += world(R) * scale, at the recursion's final depth.

    The depth-exhausted hits are exactly where the CPU's env branch
    lives; their surfaces are readback-known, so the same CPU-composite
    trick covers them: reflect the camera direction about the hit's
    bent normal, ask the renderer's own world, scale by the HIT
    material's constants.
    """
    from ..core import mathx as M
    from ..core.render import world_color
    if not env_scales:
        return
    hit = tid >= 0
    if not hit.any():
        return
    mesh = job.scene.mesh
    m = mesh.mat_index[np.clip(tid, 0, None)] \
        if mesh.mat_index is not None else np.zeros(tid.size, np.int32)
    want = hit & np.isin(m, np.asarray(sorted(env_scales), np.int64))
    sel = np.nonzero(want)[0]
    if sel.size == 0:
        return
    bary = np.stack([1.0 - u[sel] - v[sel], u[sel], v[sel]],
                    axis=1).astype(np.float32)
    P, I, N, mh = _hit_surface(job, tid[sel], bary)
    V = -M.normalize(I)
    R = M.reflect(-V, N).astype(np.float32)
    env = np.asarray(world_color(job.scene, job.settings, R, job.textures,
                                 int(sel.size), eye=job.eye),
                     np.float32)[:, :3]
    scale = np.zeros((sel.size, 3), np.float32)
    for mi, sc in env_scales.items():
        scale[mh == int(mi)] = np.asarray(sc, np.float32)
    img[py[sel], px[sel]] = img[py[sel], px[sel]] + env * scale


def _child_reflect(job, rplan, img, py, px, dirs, child_hit, child_img,
                   mat_px):
    """img[hit px] += child colour * the HIT material's reflect scale.

    The recursion's backward composite: exactly `_add_raytraced`'s
    reflection add, with the constants of the material the PARENT ray
    hit, and `world_color` along the child rays where they missed.
    """
    from ..core.render import world_color
    add = np.zeros((py.size, 3), np.float32)
    hit = np.asarray(child_hit, bool)      # 1-D, aligned with these rays
    if hit.any():
        add[hit] = child_img[py[hit], px[hit], :3]
    miss = ~hit
    if miss.any():
        wc = world_color(job.scene, job.settings, dirs[miss], job.textures,
                         int(miss.sum()), eye=job.eye)
        add[miss] = np.asarray(wc, np.float32)[:, :3]
    _child_reflect_add(job, rplan, img, py, px, add, mat_px)


def _child_reflect_add(job, rplan, img, py, px, add, mat_px):
    """The reflect composite's scale-and-accumulate tail, add precomputed.

    The blur road lands here with the AVERAGE of K jittered lane values
    -- exactly `_blurred_reflection`'s mean -- and the single-ray road
    with one; the composite is identical either way.
    """
    scale = np.zeros((py.size, 3), np.float32)
    for mi, sc in rplan['scale'].items():
        scale[mat_px == mi] = np.asarray(sc, np.float32)
    img[py, px] = img[py, px] + add * scale


def _composite_reflections_add(job, gbuf, rplan, out, py, px, add):
    """The primary reflection composite's tail, lane values precomputed."""
    mesh = job.scene.mesh
    m = mesh.mat_index[gbuf.tri[py, px]] if mesh.mat_index is not None \
        else np.zeros(py.size, np.int32)
    scale = np.zeros((py.size, 3), np.float32)
    for mi, sc in rplan['scale'].items():
        scale[m == mi] = np.asarray(sc, np.float32)
    out[py, px] = out[py, px] + add * scale
    return out


def _child_refract(job, rplan, img, py, px, dirs, child_hit, child_img,
                   mat_px):
    """img[hit px] = img*(1-k) + child*k*diffuse, by the HIT material."""
    from ..core.render import world_color
    add = np.zeros((py.size, 3), np.float32)
    hit = np.asarray(child_hit, bool)      # 1-D, aligned with these rays
    if hit.any():
        add[hit] = child_img[py[hit], px[hit], :3]
    miss = ~hit
    if miss.any():
        wc = world_color(job.scene, job.settings, dirs[miss], job.textures,
                         int(miss.sum()), eye=job.eye)
        add[miss] = np.asarray(wc, np.float32)[:, :3]
    k = np.zeros((py.size, 1), np.float32)
    dif = np.ones((py.size, 3), np.float32)
    for mi, spec in rplan['refract'].items():
        sel = mat_px == mi
        k[sel] = np.float32(spec['k'])
        dif[sel] = np.asarray(spec['diffuse'], np.float32)
    img[py, px] = img[py, px] * (1.0 - k) + add * k * dif


def _field_uv(job, gbuf, st, cov):
    """R251 (TEX-2, A12.5): (tri, bary, uv) of the covered pixels with uv
    fetched by the CPU's OWN affine rule -- attributes() R:2286 reads uv
    from the screen-linear barycentrics exactly when tex_perspective is
    off, and context() hands THAT uv to uv_screen_gradients with the
    true barycentrics. The GPU's sampler already reads the affine uv
    (hal_gb_idslin); the fields were the odd ones out."""
    from ..core import raster as _raster
    mesh = job.scene.mesh
    tri = gbuf.tri[cov]
    bary = gbuf.bary[cov]
    ub = gbuf.bary_lin[cov] if (gbuf.bary_lin is not None
                                and not getattr(st, 'tex_perspective', True)) else bary
    uv = _raster.fetch(mesh.uvs, mesh.tris, tri, ub) \
        if mesh.uvs is not None \
        else np.zeros((tri.size, 2), np.float32)
    return tri, bary, uv


def _uvgrad_field(job, gbuf):
    """(H, W, 4) float32: the CPU's analytic UV screen derivatives.

    (du/dx, du/dy, dv/dx, dv/dy) at every covered pixel, zeros elsewhere
    -- computed by ShadeJob.uv_screen_gradients, the very function the
    CPU's own trilinear reads through the context. Same numbers, one
    upload, shared by every footprint-filtered sampler in the frame.
    R251 (TEX-2): built ONCE per job and G-buffer (fill_base runs per
    pass, A12.8) and fetching uv by the CPU's affine rule (A12.5).
    """
    cache = getattr(job, '_uvgrad_fields', None)
    if cache is None:
        cache = job._uvgrad_fields = {}
    hit = cache.get(id(gbuf))
    if hit is not None and hit[0] is gbuf:
        return hit[1]
    h, w = gbuf.tri.shape
    field = np.zeros((h, w, 4), np.float32)
    cov = gbuf.tri >= 0
    if cov.any():
        tri, bary, uv = _field_uv(job, gbuf, job.settings, cov)
        du, dv = job.uv_screen_gradients(tri, bary, uv)
        field[cov, 0] = du[:, 0]
        field[cov, 1] = du[:, 1]
        field[cov, 2] = dv[:, 0]
        field[cov, 3] = dv[:, 1]
    cache[id(gbuf)] = (gbuf, field)        # the G-buffer rides along: its id cannot be reused while cached
    return field


def _lod_field(job, gbuf, st, key):
    """(H, W, 4) float32, channel 0 = the CPU's own mip LOD at every covered
    pixel, zeros elsewhere: gs_lod16 over the view depth (key (0, 0), the
    PlayStation 2 road, C022), the per-triangle table (TRIANGLE, C079),
    or compute_lod on the analytic derivatives for a (w, h) texture (a
    Mip Level Select on the derivative road, C072). The same functions
    on the same attributes() output the CPU's sampler reads; one upload
    per distinct key per frame, like hal_uvgrad, and one BUILD per key
    per job (A12.8: fill_base runs per pass)."""
    from ..core import texture as TX
    cache = getattr(job, '_lod_fields', None)
    if cache is None:
        cache = job._lod_fields = {}
    hit = cache.get((id(gbuf), key))
    if hit is not None and hit[0] is gbuf:
        return hit[1]
    h, w = gbuf.tri.shape
    field = np.zeros((h, w, 4), np.float32)
    cov = gbuf.tri >= 0
    if cov.any():
        tri = gbuf.tri[cov]
        bary = gbuf.bary[cov]
        opts = TX.sample_opts(st)
        bias = float(getattr(st, 'tex_mip_bias', 0.0) or 0.0)
        if opts['lod_source'] == 'GS_Q':
            P = job.attributes(tri, bary, need={'P'})[0]                  # A0.5: P alone
            field[cov, 0] = TX.gs_lod16(job.view_depth(P), opts['lod_k16'], opts['lod_l'])
        elif opts['lod_source'] == 'TRIANGLE':
            field[cov, 0] = job.tri_lod(key[0], key[1], bias)[tri]         # C079
        else:
            tri, bary, uv = _field_uv(job, gbuf, st, cov)
            du, dv = job.uv_screen_gradients(tri, bary, uv)
            field[cov, 0] = TX.compute_lod(du, dv, key[0], key[1], bias)    # C072 on the derivative road
    cache[(id(gbuf), key)] = (gbuf, field)
    return field


#: R251: fog runs INSIDE the deferred material pass (`hal_fog`,
#: gpu/material.FOG_GLSL) -- bitwise the CPU's apply_fog in the simulator.
#: The module switch exists for the A/B in the test suite (the
#: MATERIAL_TEXELS precedent) and, unlike that precedent, it is IN the plan
#: signature: a gate the plan reads must be, or a cache hit walks straight
#: past the refusal. Off, every primary pass carries `fog_cpu` and the
#: 1.89.0 readback fog runs below.
FOG_ON_GPU = True


def _fog_structure(st, scene):
    """`consts['fog']`: the branches hal_fog emits (core/fog.structure)
    plus the camera type, which decides the z-fog form (F007)."""
    from ..core import fog as _FOG
    fs = _FOG.structure(st)
    if fs:
        fs['ortho'] = str(getattr(getattr(scene, 'camera', None), 'type',
                                  'PERSP')) == 'ORTHO'
        # R251 LIGHT-A2: the plan's fog notes, once per plan (the
        # ORTHO fallback of the GC range adjust, a table inert under
        # Ground Fog); the CPU road prints the same lines once
        for _note in _FOG.plan_notes(st, fs['ortho']):
            print(_note)
        # F015's fog half (LIGHT-A2): the lobe joins the target only when
        # a screen-spot lamp exists AND Spotlight Fog > 0 (both in the
        # signature: _light_sig's screen_spot, st_sig's fog_spot gate).
        # R254: a screen-spot lamp of the FRAME (LI.frame_lights) -- the
        # pass declares hal_spotfog from its own light loop, so a screen
        # spot the Light Limit dropped (or one that is Ambient Only) left
        # the fog reading an accumulator no pass declared, and the plan
        # failed to compile. The CPU's spot_fog_of reads the same list
        from ..core import lights as _LI
        fs['spot'] = _FOG.spot_on(st) and any(
            getattr(l, 'screen_spot', False)
            for l in _LI.frame_lights(scene, st))
    return fs


def _fogtab_needed(st, scene):
    """`consts['fogtab']`, lighting.md section 0's ONE rule: iff true,
    every pass declares, appends and binds the hal_fogtab sampler."""
    if bool(getattr(st, 'fog', False)):
        return True
    if str(getattr(st, 'specular_viewer', 'PIXEL')) == 'AXIS':
        return True
    # R251 LIGHT-B1 (F015): a screen-spot lamp reads the view row from
    # hal_fogtab texel 3 (integrator: LIGHT-B1's clause of the one rule)
    if any(getattr(l, 'screen_spot', False)
           for l in (getattr(scene, 'lights', ()) or ())):
        return True
    from ..core import shading as _SH
    axis = getattr(_SH, 'AXIS_MODELS', None)
    if axis:
        from ..core.render import material_model
        return any(material_model(m, st) in axis
                   for m in (getattr(scene, 'materials', ()) or ()))
    return False


def _fog_readback(job, gbuf, passes, out, hit):
    """The CPU's own fog over the deferred readback, for the materials the
    planner named `fog_cpu` -- and only those.

    R251: fog is in the material pass for every primary pixel-rate pass
    (`hal_fog`); this road remains for the materials whose composites land
    AFTER the readback (traced reflections and refractions, a CPU-evaluated
    environment term: the CPU fogs `base + r*hit`, so in-shader fog would
    give `fog(base) + r*hit`) and for the module switch. `_one_material`
    decides `binds['fog_cpu']` before the source exists and prints the
    reason once per plan; here the selection is by material id, exactly
    the 1.89.0 body over those ids, now handing the screen pixels to
    `fog_for_points` (the Voodoo dither reads them).

    Returns `out` by IDENTITY when nothing was fogged on the CPU (the
    tests assert structure, never wall-clock). Vertex-rate materials SKIP
    as before: shade_batch lit their corners with rate_mode LIGHT, which
    runs apply_fog at the corner, and the interpolated product already
    carries it.
    """
    st = job.settings
    if not getattr(st, 'fog', False) or not hit.any():
        return out
    cpu_ids = sorted({int(mat_id) for mat_id, _n, _s, binds in passes
                      if (binds or {}).get('fog_cpu')
                      and not (binds or {}).get('vlight')})
    if not cpu_ids:
        return out
    from ..core.render import fog_for_points
    py, px = np.nonzero(hit)
    tri = gbuf.tri[py, px]
    mesh = job.scene.mesh
    mi = mesh.mat_index[tri] if mesh.mat_index is not None \
        else np.zeros(tri.size, np.int32)
    sel = np.isin(mi, np.asarray(cpu_ids, np.int64))
    if not sel.any():
        return out
    pys, pxs = py[sel], px[sel]
    # R251 C119 (MAT-B): the CPU fogs at the cell corner's depth (its
    # ctx.depth derives from the snapped P), so the readback snaps with
    # the same grid object before fogging
    _fb = gbuf.bary[py, px][sel]
    _rg = REYES.grid_for(job)
    if _rg is not None:
        _fb = REYES.snap(_fb, tri[sel], _rg)
    # R251 LIGHT-A2 (F006): the fog_cpu materials' own dials, per
    # pixel from binds['fog_mat'] (burn, bias, bank), so the refusal
    # road honours them exactly as shade_batch's surf does
    from ..core.fog import readback_surf as _rbs
    surf_rb = _rbs(passes, mi[sel])
    out[pys, pxs] = fog_for_points(
        job, tri[sel], _fb, out[pys, pxs],
        px=pxs, py=pys, surf=surf_rb)
    return out


#: the reflect stage's sub-split, reset per frame by the callers that
#: publish LAST_TIMINGS: where the sweep seconds actually go -- the GPU
#: trace, the secondary draws+reads, the CPU sky along miss rays -- plus
#: how many levels ran, how many were all-miss skips, and the ray count
_SWEEP_STATS = {'trace_ms': 0.0, 'draw_ms': 0.0, 'env_ms': 0.0,
                'levels': 0, 'skips': 0, 'rays': 0}


def _reset_sweep_stats():
    _SWEEP_STATS.update(trace_ms=0.0, draw_ms=0.0, env_ms=0.0,
                        levels=0, skips=0, rays=0)


def _run_sweeps(job, gbuf, rplan, out, draw_secondary, intersect,
                env=None):
    """The ray recursion both backends share: `_add_raytraced`'s tree.

    At each level the hits shade through the secondary passes -- WITH
    the environment term at the final depth, WITHOUT it above (a traced
    child replaces it, exactly the CPU's `d < D` branch) -- then any hit
    on a reflective/refractive material spawns the next level, and the
    child's colours composite backward with the HIT material's
    constants. Depth 1 reduces to the flat sweep this generalises.
    `env` is the plan's CPU-composite env spec (atlases['__env']): its
    'hit' scales apply at the final depth, where the CPU's env branch
    lives, evaluated by the renderer's own `world_color`.

    `draw_secondary(pass_list, sec_ids, level)` returns the (H, W, 3)
    image of those passes over that ids texture; `intersect(org, dirs)`
    returns (tid, t, u, v). Either raises `_SweepFail` with the reason.
    """
    h, w = gbuf.tri.shape
    depth = max(int(rplan.get('depth', 1)), 1)
    mesh = job.scene.mesh
    env_hit = (env or {}).get('hit') or {}
    blur = float(getattr(job.settings, 'reflection_blur', 0.0))
    bsamples = max(int(getattr(job.settings, 'reflection_blur_samples',
                               1)), 1)
    bseed = int(getattr(job.settings, 'seed', 0) or 0)

    def lane_add(img, hitm, dirs, py, px):
        """Per-lane traced value: the hit's colour, or the sky along
        the ray -- exactly what `trace()` returns per ray."""
        import time as _time
        from ..core.render import world_color
        add = np.zeros((py.size, 3), np.float32)
        hitb = np.asarray(hitm, bool)
        if hitb.any():
            add[hitb] = img[py[hitb], px[hitb], :3]
        miss = ~hitb
        if miss.any():
            t0 = _time.perf_counter()
            wc = world_color(job.scene, job.settings, dirs[miss],
                             job.textures, int(miss.sum()), eye=job.eye)
            _SWEEP_STATS['env_ms'] += (_time.perf_counter() - t0) * 1000.0
            add[miss] = np.asarray(wc, np.float32)[:, :3]
        return add

    def traced_add(level, py, px, org, dirs, N):
        """One reflective spawn's lane values -- the cone when blur is on.

        `_blurred_reflection`, sweep edition: K jittered directions from
        the same deterministic streams, each traced through the SAME
        recursion (children blur again, exactly the CPU's tree), the K
        lane values averaged. No blur reduces to the single ray.
        """
        if blur <= 1e-3 or bsamples < 1 or N is None:
            img, hitm = shade_level(level, py, px, org, dirs)
            return lane_add(img, hitm, dirs, py, px)
        acc = np.zeros((py.size, 3), np.float32)
        for k in range(bsamples):
            d = _cone_jitter(dirs, N, px, py, k, bseed, blur)
            imgK, hitK = shade_level(level, py, px, org, d)
            acc += lane_add(imgK, hitK, d, py, px)
        return acc / np.float32(bsamples)

    def shade_level(level, py, px, org, dirs):
        import time as _time
        t0 = _time.perf_counter()
        tid, _t, u, v = intersect(org, dirs)
        _SWEEP_STATS['trace_ms'] += (_time.perf_counter() - t0) * 1000.0
        _SWEEP_STATS['levels'] += 1
        _SWEEP_STATS['rays'] += int(py.size)
        sec_ids, hitm = _secondary_ids(h, w, py, px, tid, u, v)
        plist = rplan['secondary'] if level >= depth \
            else rplan['secondary_mid']
        if not hitm.any():
            # every ray of this level missed: no secondary pass owns a
            # pixel, so the level image is exactly zero -- skip the
            # draws (a depth-8 sweep used to pay full-screen passes and
            # an 800 MB readback per level to paint nothing)
            _SWEEP_STATS['skips'] += 1
            img = np.zeros((h, w, 3), np.float32)
        else:
            hy, hx = py[hitm], px[hitm]
            hreg = (int(hx.min()), int(hy.min()),
                    int(hx.max() - hx.min() + 1),
                    int(hy.max() - hy.min() + 1))
            t0 = _time.perf_counter()
            img = draw_secondary(plist, sec_ids, level, hit_region=hreg)
            _SWEEP_STATS['draw_ms'] += (_time.perf_counter() - t0) * 1000.0
        # the CONTRACT, enforced where both backends meet: a level image
        # is (H, W, 3). The front-end adapter returned 3 channels and the
        # driver's read-back returned 4 -- readable by either composite,
        # but the child composites WRITE into the level image, and the
        # field found the 4-channel one with a broadcast crash the
        # headless path could never reach
        img = np.ascontiguousarray(np.asarray(img)[:, :, :3], np.float32)
        if level >= depth and env_hit:
            # the depth-exhausted env term, for worlds the GLSL cannot
            # bake: the renderer's own sky along the hits' reflections
            _apply_cpu_env_hits(job, rplan, env_hit, img, py, px,
                                tid, u, v)
        if level < depth:
            hit = tid >= 0
            m = mesh.mat_index[np.clip(tid, 0, None)] \
                if mesh.mat_index is not None \
                else np.zeros(tid.size, np.int32)
            for which in ('reflective', 'refractive'):
                mats = rplan.get(which) or ()
                if len(mats) == 0:
                    continue
                sel = np.nonzero(hit & np.isin(
                    m, np.asarray(mats, np.int64)))[0]
                if sel.size == 0:
                    continue
                bary2 = np.stack([1.0 - u[sel] - v[sel], u[sel], v[sel]],
                                 axis=1).astype(np.float32)
                org2, dirs2, N2 = _hit_rays(job, tid[sel], bary2, which,
                                            rplan)
                cpy, cpx = py[sel], px[sel]
                if which == 'reflective':
                    # the cone applies at EVERY reflective spawn, as the
                    # CPU's recursion does; the average composites with
                    # the hit material's constants exactly like one ray
                    add2 = traced_add(level + 1, cpy, cpx, org2, dirs2,
                                      N2)
                    _child_reflect_add(job, rplan, img, cpy, cpx, add2,
                                       m[sel])
                else:
                    child_img, child_hitm = shade_level(level + 1, cpy,
                                                        cpx, org2, dirs2)
                    _child_refract(job, rplan, img, cpy, cpx, dirs2,
                                   child_hitm, child_img, m[sel])
        if getattr(job.settings, 'fog', False):
            # the CPU fogs every hit inside its recursion (shade_batch at
            # the hit point runs apply_fog at the HIT's own view depth,
            # after the child composites) -- mirror it here, after the
            # children, before this level returns to its parent. Misses
            # take world colour and stay unfogged, exactly as trace()
            # leaves the sky. Secondary passes refuse vertex-rate
            # materials, so every hit here fogs at the pixel rate.
            selF = np.nonzero(tid >= 0)[0]
            if selF.size:
                from ..core.render import fog_for_points
                baryF = np.stack([1.0 - u[selF] - v[selF], u[selF],
                                  v[selF]], axis=1).astype(np.float32)
                img[py[selF], px[selF]] = fog_for_points(
                    job, tid[selF], baryF, img[py[selF], px[selF]])
        return img, hitm

    for which, rays_fn, composite_fn in SWEEPS:
        if not rplan.get(which):
            continue
        py, px, org, dirs, Nspawn = rays_fn(job, gbuf, rplan)
        if py.size == 0:
            continue
        if which == 'reflective':
            # the blur cone (when on) expands and averages here; a
            # sharp mirror reduces to one ray through the same road
            add1 = traced_add(1, py, px, org, dirs, Nspawn)
            out = _composite_reflections_add(job, gbuf, rplan, out,
                                             py, px, add1)
        else:
            img1, hitm1 = shade_level(1, py, px, org, dirs)
            out = composite_fn(job, gbuf, rplan, out, py, px, dirs,
                               hitm1, img1)
    return out


def _composite_refractions(job, gbuf, rplan, out, py, px, dirs, hit,
                           sec_img):
    """rgb = rgb*(1-k) + hit_colour*k*diffuse, in place.

    The LERP the CPU applies AFTER the reflection add -- k and the tint
    are per-material constants ((1-opacity)*refraction and the flat base
    colour, both held constant by the plan's gates). Misses fall to
    `world_color` along the transmitted ray, exactly as `trace()` does.
    """
    from ..core.render import world_color
    add = np.zeros((py.size, 3), np.float32)
    if hit.any():
        add[hit] = sec_img[py[hit], px[hit], :3]
    miss = ~hit
    if miss.any():
        wc = world_color(job.scene, job.settings, dirs[miss], job.textures,
                         int(miss.sum()), eye=job.eye)
        add[miss] = np.asarray(wc, np.float32)[:, :3]
    mesh = job.scene.mesh
    m = mesh.mat_index[gbuf.tri[py, px]] if mesh.mat_index is not None \
        else np.zeros(py.size, np.int32)
    k = np.zeros((py.size, 1), np.float32)
    dif = np.zeros((py.size, 3), np.float32)
    for mi, spec in rplan['refract'].items():
        sel = m == mi
        k[sel] = spec['k']
        dif[sel] = np.asarray(spec['diffuse'], np.float32)
    out[py, px] = out[py, px] * (1.0 - k) + add * k * dif
    return out


#: the two secondary-ray sweeps, in the CPU's application order:
#: reflections ADD first, then refractions LERP over the result
SWEEPS = (('reflective', _reflection_rays, _composite_reflections),
          ('refractive', _refraction_rays, _composite_refractions))


def _vlight_image(job, spec):
    """The corner-light texture for one vertex-rate pass, padded square.

    The VALUES are the CPU's own: `vertex_light_corners` runs the full
    lighting at the corners (rate_mode LIGHT), so the driver's picture
    stands on the same numbers the CPU picture stands on and the seam
    is the interpolation arithmetic alone.
    """
    from ..core.render import vertex_light_corners
    arr = vertex_light_corners(job, int(spec['mat']), str(spec['rate']),
                               job.settings)
    side = int(spec['side'])
    img = np.zeros((side * side, 4), np.float32)
    img[:arr.shape[0]] = arr
    return img.reshape(side, side, 4)


def _sim_radfield(radfield, job, ids_arr, tex_by_name, side, tside):
    """The grid pre-pass through the front-end, shared by both sims.

    Returns (Texture, None) or (None, why). `tex_by_name` supplies the
    packed attribute/tri/BVH/circle textures the pass samples; the ids
    come in as the FRAME's array (a layer sim runs over per-rank ids,
    but the gather reads the opaque frame).
    """
    from ..core.texture import Texture
    from ..shaders.compiler import try_compile
    rsrc, rbinds = radfield
    gw_r, gh_r = rbinds['size']
    rprog, rerr = try_compile(
        rsrc.replace('in vec2 vUV;', 'uniform vec2 vUV;'), 'GLSL')
    if rprog is None:
        return None, f'the radiosity grid pass would not compile: {rerr}'
    gyy, gxx = np.mgrid[0:gh_r, 0:gw_r]
    gn = int(gw_r) * int(gh_r)
    guv = np.stack([(gxx.ravel() + 0.5) / gw_r,
                    (gyy.ravel() + 0.5) / gh_r], 1).astype(np.float32)
    runi = {name: tex_by_name[name]
            for name in rbinds.get('samplers', ())
            if name in tex_by_name}
    runi['hal_gb_ids'] = Texture(ids_arr, colorspace='Non-Color',
                                 filt='NEAREST', wrap='EXTEND')
    runi['hal_attr_side'] = np.full(gn, float(side), np.float32)
    runi['hal_slot_count'] = np.full(gn, 4.0, np.float32)
    runi['hal_tri_side'] = np.full(gn, float(tside), np.float32)
    runi['hal_eye'] = np.tile(np.asarray(job.eye, np.float32)[None, :],
                              (gn, 1))
    for _cn, _cv in _cam_uniforms(job).items():
        runi[_cn] = np.tile(np.asarray(_cv, np.float32)[None, :], (gn, 1))
    runi['vUV'] = guv
    try:
        rout = rprog.run(runi, {}, gn)[0]['Color']
    except Exception as exc:                                    # noqa: BLE001
        return None, f'the radiosity grid pass failed in the ' \
                     f'front-end: {exc}'
    return Texture(np.asarray(rout, np.float32).reshape(int(gh_r),
                                                        int(gw_r), 4),
                   colorspace='Non-Color', filt='NEAREST',
                   wrap='EXTEND'), None


def simulate(job, gbuf, passes=None, atlases=None, region=None):
    """Run the frame passes through Halcyon's own GLSL front-end.

    This is the proof that does not need a GPU: the same sources the driver
    would compile, executed by the NumPy backend against the same packed
    textures -- shadow atlases included. Returns (image (H,W,3), covered
    mask) or (None, why).

    R253: `region=(x, y, w, h)` is the headless twin of shade_frame's
    scissor -- the uv grid covers only the box's pixels, every lane
    scatters into a zero frame, the sky lands inside the box only. The
    box's pixels equal the full simulation's bitwise (the same lanes
    see the same uniforms); outside is zero and `hit` False.
    """
    from ..core.texture import Texture
    from ..shaders.compiler import try_compile

    if passes is None:
        passes, why, atlases = plan_frame(job, gbuf)
        if passes is None:
            return None, why
    h, w = gbuf.tri.shape
    _rmask = None
    if region is not None:
        region = tuple(int(v) for v in region)
        if region[2] > 0 and region[3] > 0:
            _rmask = np.zeros((h, w), bool)
            _rmask[region[1]:region[1] + region[3],
                   region[0]:region[0] + region[2]] = True
        else:
            region = None
    # R248: the driver's own rule, mirrored -- a material on screen
    # without a pass refuses by name, and only the passes on screen run
    present = _present_materials(job.scene.mesh, gbuf)
    planned_ids = {int(p[0]) for p in passes}
    missing = sorted(present - planned_ids)
    if missing:
        unp = (atlases or {}).get('__unplanned') or {}
        return None, (f'{len(missing)} material(s) on screen have no GPU '
                      'pass: ' + '; '.join(
                          f"'{_material_name(job, mi)}'"
                          + (f' ({unp[mi]})' if mi in unp else
                             ' (no pass in the plan)')
                          for mi in missing[:4]))
    passes = [p for p in passes if int(p[0]) in present]
    ids, attrs, side, tris, tside = _textures(job, gbuf)
    if region is not None:
        yy, xx = np.mgrid[region[1]:region[1] + region[3],
                          region[0]:region[0] + region[2]]
    else:
        yy, xx = np.mgrid[0:h, 0:w]
    uv = np.stack([(xx.ravel() + 0.5) / w, (yy.ravel() + 0.5) / h],
                  1).astype(np.float32)
    n = int(uv.shape[0])
    # the lanes' frame addresses: every per-lane result scatters through
    # these into a (h*w) array, so the rest of the road (the reshape to
    # the frame, the sweeps, the fog readback) sees the full frame
    _lane_ix = (yy.ravel().astype(np.int64) * w + xx.ravel()) \
        if region is not None else None

    def _spread(arr):
        """(n, ...) per-lane -> (h*w, ...) frame-ordered, zeros outside."""
        if _lane_ix is None:
            return arr
        full = np.zeros((h * w,) + tuple(arr.shape[1:]), arr.dtype)
        full[_lane_ix] = arr
        return full
    tex = {
        'hal_gb_ids': Texture(ids, colorspace='Non-Color', filt='NEAREST',
                              wrap='EXTEND'),
        'hal_gb_attrs': Texture(attrs, colorspace='Non-Color', filt='NEAREST',
                                wrap='EXTEND'),
        'hal_gb_tris': Texture(tris, colorspace='Non-Color', filt='NEAREST',
                               wrap='EXTEND'),
    }
    for sname, entry in (atlases or {}).items():
        if sname.startswith('__'):
            continue               # plans and specs, not atlases
        _key, build = entry[0], entry[1]    # R251 C015: a stamped 3-tuple
        tex[sname] = sim_texture(build())

    if (atlases or {}).get('__radfield') is not None:
        # the interpolated gather's grid pre-pass, over grid lanes: the
        # simulator's twin of the driver's grid draw. Its output joins
        # `tex` by name, exactly as the driver's target joins the binds.
        rtex, rwhy = _sim_radfield(atlases['__radfield'], job, ids,
                                   tex, side, tside)
        if rtex is None:
            return None, rwhy
        tex['hal_radfield'] = rtex

    if not getattr(job.settings, 'tex_perspective', True):
        # affine: the rasteriser's own screen-linear barycentrics join
        # the sim's textures by name, exactly as the driver binds them
        from . import gbuffer as GB
        tex['hal_gb_idslin'] = Texture(GB.pack_ids_lin(gbuf),
                                       colorspace='Non-Color',
                                       filt='NEAREST', wrap='EXTEND')

    def fill_base(uni, ids_texture, binds):
        uni['hal_gb_ids'] = ids_texture
        if binds.get('vlight'):
            uni['hal_vlight'] = Texture(_vlight_image(job, binds['vlight']),
                                        colorspace='Non-Color',
                                        filt='NEAREST', wrap='EXTEND')
        for sname, key in (binds.get('textures') or {}).items():
            # the manual sampler fetches texel centres, so the binding's
            # own filter and wrap never fire; the arithmetic is in the
            # shader
            uni[sname] = Texture(job.textures[key].pixels,
                                 colorspace='Non-Color', filt='NEAREST',
                                 wrap='EXTEND')
        for sname, key in (binds.get('textures_mip') or {}).items():
            from .material import mip_atlas as _mip_atlas
            uni[sname] = Texture(_mip_atlas(job.textures[key])[0],
                                 colorspace='Non-Color', filt='NEAREST',
                                 wrap='EXTEND')
        # R251 (TEX-2): the summed-area atlases (C088) and the CPU-decided
        # LOD fields (C022 / C079 / C072), by name as the driver binds them
        for sname, key in (binds.get('textures_sat') or {}).items():
            from .material import sat_atlas as _sat_atlas
            uni[sname] = Texture(_sat_atlas(job.textures[key]),
                                 colorspace='Non-Color', filt='NEAREST',
                                 wrap='EXTEND')
        for uniform, key in (binds.get('textures_lod') or {}).items():
            uni[uniform] = Texture(_lod_field(job, gbuf, job.settings, key),
                                   colorspace='Non-Color', filt='NEAREST',
                                   wrap='EXTEND')
        if binds.get('needs_uvgrad'):
            uni['hal_uvgrad'] = Texture(_uvgrad_field(job, gbuf),
                                        colorspace='Non-Color',
                                        filt='NEAREST', wrap='EXTEND')
        if binds.get('needs_wirescreen'):
            uni['hal_vscreen'] = Texture(_pack_vscreen(job),
                                         colorspace='Non-Color',
                                         filt='NEAREST', wrap='EXTEND')
        if 'hal_reyes' in (binds.get('samplers') or ()):
            # R251 C119 (MAT-B): the per-triangle (n, inv_n) pair, the
            # CPU's own numbers, beside hal_vlight
            uni['hal_reyes'] = Texture(REYES.image(job),
                                       colorspace='Non-Color',
                                       filt='NEAREST', wrap='EXTEND')
        uni['hal_attr_side'] = np.full(n, float(side), np.float32)
        uni['hal_slot_count'] = np.full(n, 4.0, np.float32)
        uni['hal_tri_side'] = np.full(n, float(tside), np.float32)
        uni['hal_eye'] = np.tile(np.asarray(job.eye, np.float32)[None, :],
                                 (n, 1))
        for _cn, _cv in _cam_uniforms(job).items():
            uni[_cn] = np.tile(np.asarray(_cv, np.float32)[None, :], (n, 1))
        # per-frame scalars a coded shader may read; unused are inert
        uni['hal_time'] = np.full(n, float(getattr(job.scene, 'time', 0.0)),
                                  np.float32)
        uni['hal_frame'] = np.full(n, float(getattr(job.scene, 'frame', 0)),
                                   np.float32)
        # the averaging road's pass index (the soft-ray pattern's salt)
        uni['hal_spass'] = np.full(n, _sample_pass(job), np.float32)
        # R174: this pass's row in the hal_mats value texture
        uni['hal_mrow'] = np.full(n, float(binds.get('mat_row', 0)),
                                  np.float32)
        uni['vUV'] = uv
        return uni

    def run_passes(pass_list, ids_texture):
        got_out = np.zeros((h * w, 3), np.float32)
        got_hit = np.zeros(h * w, bool)
        got_stip = np.zeros(h * w, bool)
        for mat_id, name, src, binds in pass_list:
            sim_src = src.replace('in vec2 vUV;', 'uniform vec2 vUV;')
            prog, err = try_compile(sim_src, 'GLSL')
            if prog is None:
                return None, None, None, \
                    f"'{name}' would not compile: {err}"
            uni = fill_base(dict(tex), ids_texture, binds)
            # bump height pre-passes: render each chain over the same ids,
            # hand the image to the main pass as its neighbour texture --
            # or, for a chain the emitter refused, evaluate it with the
            # renderer's own CPU code and hand over that image instead
            for uname, psrc, pbinds in (binds.get('prepasses') or ()):
                if pbinds.get('cpu'):
                    himg = _cpu_height_image(job, gbuf, mat_id,
                                             pbinds['node'])
                    uni[uname] = Texture(himg, colorspace='Non-Color',
                                         filt='NEAREST', wrap='EXTEND')
                    continue
                pp = psrc.replace('in vec2 vUV;', 'uniform vec2 vUV;')
                pprog, perr = try_compile(pp, 'GLSL')
                if pprog is None:
                    return None, None, None, \
                        f"'{name}' height pass would not compile: {perr}"
                puni = fill_base(dict(tex), ids_texture, pbinds)
                pgot = _spread(pprog.run(puni, {}, n)[0]['Color'])
                uni[uname] = Texture(pgot.reshape(h, w, 4),
                                     colorspace='Non-Color', filt='NEAREST',
                                     wrap='EXTEND')
            got = _spread(prog.run(uni, {}, n)[0]['Color'])
            keep = got[:, 3] > 0.5
            np.copyto(got_out, got[:, :3], where=keep[:, None])
            got_hit |= keep
            got_stip |= got[:, 3] > 0.75
        return got_out, got_hit, got_stip, None

    out, hit, stip01, why = run_passes(passes, tex['hal_gb_ids'])
    if out is None:
        return None, why
    out = out.reshape(h, w, 3)
    hit = hit.reshape(h, w)
    # R248: the coverage law, mirrored from shade_frame (R253: inside the
    # box only, as the driver's own check looks)
    _cov = gbuf.tri >= 0
    if _rmask is not None:
        _cov = _cov & _rmask
    _mesh = job.scene.mesh
    if _mesh.mat_index is not None:
        _mpx = np.where(_cov, _mesh.mat_index[np.maximum(gbuf.tri, 0)], -1)
        _owed = _cov & np.isin(_mpx, list(planned_ids)) & ~hit
    else:
        _mpx = None
        _owed = _cov & ~hit
    if _owed.any():
        _names = [] if _mpx is None else [
            f"'{_material_name(job, int(mi))}'"
            for mi in np.unique(_mpx[_owed])[:4]]
        return None, (f'{int(_owed.sum())} covered pixel(s) came back '
                      'unshaded from the material passes '
                      f'({", ".join(_names) or "?"}); the frame shades on '
                      'the CPU')
    if str(getattr(job.settings, 'transparency', 'NONE')) == 'STIPPLE':
        # the encoded Screen Door bit, decoded exactly as the driver
        # path decodes its readback and carried the same way
        gbuf.gpu_alpha = stip01.reshape(h, w)

    env_plan = (atlases or {}).get('__env')
    out = _apply_cpu_env_primary(job, gbuf,
                                 (env_plan or {}).get('primary'), out)

    rplan = (atlases or {}).get('__reflect')
    if rplan is not None:
        from .rtrace import simulate_intersect

        def draw_secondary(plist, sec_ids, _level, hit_region=None):
            # the front-end shades the full frame; outside the hit box
            # every pass keeps zero, which is what the region read
            # returns on the driver -- the consumed pixels agree
            sec_out, _sec_hit, _sec_stip, why = run_passes(
                plist, Texture(sec_ids, colorspace='Non-Color',
                               filt='NEAREST', wrap='EXTEND'))
            if sec_out is None:
                raise _SweepFail(str(why))
            return sec_out.reshape(h, w, 3)

        def isect(org, dirs):
            return simulate_intersect(job.bvh, org, dirs, 1e30)

        try:
            out = _run_sweeps(job, gbuf, rplan, out, draw_secondary, isect,
                              env=env_plan)
        except _SweepFail as sf:
            return None, str(sf)
    out = _fog_readback(job, gbuf, passes, out, hit)
    # R250: the sky pass, mirrored -- the same source over the same ids,
    # its colour at the uncovered pixels (covered ones discard); the
    # verdict rides the G-buffer as the driver road's does
    _vp = getattr(job, 'vp', None)
    try:
        gbuf.gpu_sky = False
        gbuf.gpu_sky_why = ''
    except AttributeError:
        pass
    if _vp is not None:
        from . import sky as GSKY
        sky4, sky_why = GSKY.simulate(job.scene, gbuf, job.settings, _vp,
                                      job.eye, job.textures,
                                      ss=int(getattr(job, 'ss', 1) or 1))
        if sky4 is not None:
            unc = gbuf.tri < 0
            if _rmask is not None:
                unc = unc & _rmask       # R253: the sky draws inside the box
            out[unc] = sky4[unc][:, :3]
            try:
                gbuf.gpu_sky = True
                gbuf.sim_sky = sky4
            except AttributeError:
                pass
        else:
            try:
                gbuf.gpu_sky_why = str(sky_why)
            except AttributeError:
                pass
    if _rmask is not None:
        # R253: the sweeps and the environment composite work the full
        # frame (a reflective pixel anywhere spawns its ray, as the
        # driver road's do); the box is the contract, so the rest is cut
        # here exactly as the driver's readback leaves it
        out = np.where(_rmask[:, :, None], out, np.float32(0.0)).astype(
            np.float32)
        hit = hit & _rmask
    return out, hit


#: R255 (review): passes the last RECORDED frame drew for materials that
#: were not on screen (shade_frame reads it to know whether a refusal can
#: be theirs), and that frame's identity: the driver world and the plan's
#: pass sources
_HIDDEN_PASSES = [0]
_HIDDEN_KEY = [None]
#: ... and the plans whose hidden passes were refused, with the reason:
#: a recorded refine of one draws what is on screen straight away
#: instead of failing first at every rest
_HIDDEN_REFUSED = {}


def shade_frame(job, gbuf, region=None):
    """The driver path, and (R255 review) the one thing a RECORDED frame
    must not cost the frame at rest.

    A frame being recorded for the real-time viewport draws the pass of
    every planned material, on screen or not, and one such pass the
    driver will not take -- a compile error of one driver for one
    generated source, a height pre-pass that fails -- refused the whole
    frame: every refine at rest of that scene then shaded on the CPU,
    where the same view unrecorded keeps its GPU (R248 compiles and
    draws the passes ON SCREEN only). So a recorded frame that refuses
    while it carried hidden passes is drawn once more the unrecorded
    way; when that one draws, the frame is the GPU's as before and the
    record says what no kit may be built from (gpu/realtime._build
    refuses by this reason).

    R255 (second review). Only a DRIVER'S REFUSAL OF A PASS is a verdict
    on the plan, and only that is remembered. The first form remembered
    whatever the first attempt had said: a main thread held through the
    G-buffer upload (a save, an undo) came back as "uploading the
    G-buffer failed: ... the main thread did not pick the GPU burst up",
    the retry drew, and that sentence was stored against the plan as its
    hidden passes being refused -- every later rest of the scene with
    anything out of view built no kit, and blamed a material, until
    Blender restarted. Anything that is not the driver rejecting a pass
    marks this ONE record as drawn twice (no kit is built from two
    attempts' events) and is asked again at the next rest."""
    from . import device
    from . import marshal
    _HIDDEN_PASSES[0] = 0
    _HIDDEN_KEY[0] = None
    got, why = _shade_frame(job, gbuf, region)
    if got is None and _HIDDEN_PASSES[0] and device.recording():
        got2, why2 = _shade_frame(job, gbuf, region, record_all=False)
        if got2 is not None:
            text = str(why)
            if text.startswith('the driver rejected') \
                    and marshal.TIMEOUT_WORDS not in text:
                if _HIDDEN_KEY[0] is not None:
                    while len(_HIDDEN_REFUSED) >= 32:
                        _HIDDEN_REFUSED.pop(next(iter(_HIDDEN_REFUSED)))
                    _HIDDEN_REFUSED[_HIDDEN_KEY[0]] = text
                device.mark('hidden_refused', text)
            else:
                device.mark('redrawn', text)
            return got2, why2
    return got, why


def _shade_frame(job, gbuf, region=None, record_all=True):
    """The driver path: upload the G-buffer, draw each material's pass.

    Returns (image (H,W,3), covered mask) or (None, why). Every failure --
    no gpu module, a driver that rejects a shader, anything -- is a reason,
    and the caller shades on the CPU as it always has.

    R253: `region=(x, y, w, h)` (the render region's box in G-buffer
    pixels) scissors every material pass and the sky pass to that box
    and reads back only the box, scattered into a zero frame -- the
    per-rank scissor transport (gpu_scissor, 'pure transport: the same
    pixels shade either way') applied to the opaque frame. The pixels
    inside the box are bitwise the full frame's; outside, the frame
    holds the cleared target's zeros, `hit` is False and the unshaded-
    pixel refusal below looks only inside the box.
    """
    from . import device

    import time as _time
    ok, why = device.probe()
    if not ok:
        return None, why
    if region is not None:
        region = tuple(int(v) for v in region)
        if region[2] <= 0 or region[3] <= 0:
            region = None
    t_p = _time.perf_counter()
    passes, why, atlases = plan_frame(job, gbuf)
    t_plan = _time.perf_counter() - t_p
    if passes is None:
        return None, why
    h, w = gbuf.tri.shape
    if not passes:
        return np.zeros((h, w, 3), np.float32), np.zeros((h, w), bool)

    import time as _time
    from . import gbuffer as GB
    t_all = _time.perf_counter()
    _compile_before = device.compile_stats()
    t0 = _time.perf_counter()
    mesh = job.scene.mesh
    mkey = _mesh_key(mesh)
    # R248: only the passes ON SCREEN compile and draw -- a plan carries
    # a pass for every material the mesh has, and a pass with no pixel
    # writes nothing, so skipping it is bit-identical and saves a
    # driver compile per hidden material. A material on screen with NO
    # pass is the field's unshaded-black defect: it never draws black
    # again -- the frame refuses, by name, and shades on the CPU
    present = _present_materials(mesh, gbuf)
    planned_ids = {int(p[0]) for p in passes}
    missing = sorted(present - planned_ids)
    if missing:
        unp = atlases.get('__unplanned') or {}
        why = '; '.join(
            f"'{_material_name(job, mi)}'"
            + (f' ({unp[mi]})' if mi in unp else ' (no pass in the plan)')
            for mi in missing[:4])
        return None, (f'{len(missing)} material(s) on screen have no GPU '
                      f'pass: {why}')
    all_passes = passes
    passes = [p for p in passes if int(p[0]) in present]
    if device.recording() and record_all:
        # R255: a frame being RECORDED for the real-time viewport
        # (gpu/realtime.py) draws every planned pass. The record is
        # replayed under other cameras, and a material that is off
        # screen in this frame may fill the next one; a pass with no
        # pixel writes nothing, so the frame itself is bit-identical
        # (R248's own argument, read the other way)
        _hkey = (device._STATE.get('world', 0),
                 tuple(hash(p[2]) for p in all_passes))
        _known = _HIDDEN_REFUSED.get(_hkey) \
            if len(all_passes) > len(passes) else None
        if _known is not None:
            # (review) this plan's hidden passes were refused on this
            # driver before: the frame draws what is on screen, and the
            # record says what no kit may be built from
            device.mark('hidden_refused', _known)
        else:
            _HIDDEN_PASSES[0] = len(all_passes) - len(passes)
            _HIDDEN_KEY[0] = _hkey
            passes = list(all_passes)
    ids = GB.pack_ids(gbuf)                    # camera-dependent: every frame
    side_holder = {}

    def build_attrs():
        arr, sd = GB.pack_attributes(mesh, respect_smooth=True)
        side_holder['side'] = sd
        return arr

    def build_tris():
        arr, sd = GB.pack_tri_data(mesh)
        side_holder['tside'] = sd
        return arr

    rplan = atlases.get('__reflect')
    prepass_tex = {}               # (mat_id, sampler name) -> height texture
    try:
        tex_ids = device.upload(ids)
        device.note(tex_ids, 'ids', ids)
        # R249: the ink pass reads this frame's ids texture too (the
        # G-buffer holds it; a later drop is safe -- every draw that
        # reads it is followed by a readback that proves it executed)
        try:
            gbuf.gpu_ids_texture = tex_ids
        except AttributeError:
            pass
        tex_attrs = device.upload_cached(('gb_attrs',) + mkey, build_attrs)
        tex_tris = device.upload_cached(('gb_tris',) + mkey, build_tris)
        tex_shadows = {sname: device.upload_cached(entry[0], entry[1],
                                                   *entry[2:])
                       for sname, entry in atlases.items()
                       if not sname.startswith('__')}
        if not getattr(job.settings, 'tex_perspective', True):
            # affine texture mode: the rasteriser's own screen-linear
            # barycentrics, per frame like the ids texture itself, bound
            # by name to every pass and height pre-pass that wants them
            tex_shadows['hal_gb_idslin'] = device.upload(
                GB.pack_ids_lin(gbuf))
            device.note(tex_shadows['hal_gb_idslin'], 'idslin')
        all_binds = [b for _mi, _n2, _s2, b in
                     (passes + (rplan['secondary'] if rplan else []))]
        for b in list(all_binds):
            all_binds.extend(p[2] for p in (b.get('prepasses') or ()))
        if any(b.get('needs_wirescreen') for b in all_binds):
            # per-corner screen positions for the Wireframe node's
            # Pixel Size: camera-dependent, packed per frame like the
            # footprint field, bound by name through tex_shadows
            tex_shadows['hal_vscreen'] = device.upload(_pack_vscreen(job))
            device.note(tex_shadows['hal_vscreen'], 'vscreen')
        if any('hal_reyes' in (b.get('samplers') or ()) for b in all_binds):
            # R251 C119 (MAT-B): a VALUE (it depends on the camera, which
            # the plan signature excludes): uploaded per frame beside
            # hal_vlight, bound by name to every pass that declares it
            tex_shadows['hal_reyes'] = device.upload(REYES.image(job))
            device.note(tex_shadows['hal_reyes'], 'reyes')
        tex_images = _gather_pass_textures(all_binds, job.textures,
                                           device.upload_cached)
        # the footprint field: the CPU's analytic UV derivatives for every
        # covered pixel, one RGBA32F upload shared by every filtered
        # sampler (du/dx, du/dy, dv/dx, dv/dy)
        tex_uvgrad = None
        if any((b or {}).get('needs_uvgrad') for b in all_binds):
            tex_uvgrad = device.upload(_uvgrad_field(job, gbuf))
            device.note(tex_uvgrad, 'uvgrad')
        # R251 (TEX-2): the CPU-decided LOD fields (hal_lodq /
        # hal_lod_WxH), one upload per distinct key per frame
        tex_lod = {}
        for b in all_binds:
            for _un, _lk in ((b or {}).get('textures_lod') or {}).items():
                if _un not in tex_lod:
                    tex_lod[_un] = device.upload(
                        _lod_field(job, gbuf, job.settings, _lk))
                    device.note(tex_lod[_un], 'lod', _un)
        # vertex-rate passes: the CPU lights the corners (worker side --
        # cheap, that is the point of the rate) and the values cross as
        # one small texture per material. Fresh each frame: the corners
        # move with the lights, and caching them is a later economy
        vlight_tex = {}
        # R255: the record is told which texture is a material's corner
        # light and how it was made (the spec): the real-time kit makes
        # it again for every camera (gpu/realtime._settle_vlight says
        # why none is kept)
        for _vmi, _vn, _vs, binds in passes:
            spec = binds.get('vlight')
            if spec:
                vlight_tex[int(_vmi)] = device.upload(
                    _vlight_image(job, spec))
                device.note(vlight_tex[int(_vmi)], 'vlight',
                            (int(_vmi), _vn, spec))
    except Exception as exc:                                    # noqa: BLE001
        # R250: an unexpected exception here is a reason AND a traceback
        # (the field's 'object() takes no arguments' named nothing)
        import traceback as _tb
        print('[Halcyon GPU] the G-buffer upload raised: '
              + _tb.format_exc())
        return None, f'uploading the G-buffer failed: {exc}'
    # the packers only ran on a cache miss; on a hit the sides come from the
    # texture itself (attribute textures are square)
    side = side_holder.get('side', int(tex_attrs.width))
    tside = side_holder.get('tside', int(tex_tris.width))
    t_upload = _time.perf_counter() - t0

    # compile and gather bindings for every pass before anything draws
    def build_draws(pass_list, ids_tex, tag='HAL_MAT'):
        built = []
        for mat_id, name, src, binds in pass_list:
            samplers = binds.get('samplers', ())
            spec = {'samplers': ['hal_gb_ids', 'hal_gb_attrs', 'hal_gb_tris']
                    + list(samplers),
                    'floats': ['hal_attr_side', 'hal_slot_count',
                               'hal_tri_side']
                    + list(binds.get('frame_uniforms', ())),
                    'vec3': ['hal_eye', 'hal_cam_right', 'hal_cam_up', 'hal_cam_back']}
            shader, err = device.compile_dynamic(_pool_tag(tag, src, spec),
                                                 src, spec)
            if shader is None:
                return None, f"the driver rejected '{name}': {err}"
            bind = {'hal_gb_ids': ids_tex, 'hal_gb_attrs': tex_attrs,
                    'hal_gb_tris': tex_tris}
            for sname in samplers:
                if sname == 'hal_vlight' and int(mat_id) in vlight_tex:
                    bind[sname] = vlight_tex[int(mat_id)]
                elif sname == 'hal_uvgrad' and tex_uvgrad is not None:
                    bind[sname] = tex_uvgrad
                elif sname in tex_lod:
                    bind[sname] = tex_lod[sname]              # R251 TEX-2
                elif sname in tex_shadows:
                    bind[sname] = tex_shadows[sname]
                elif (id(binds), sname) in tex_images:
                    bind[sname] = tex_images[(id(binds), sname)]
                elif (mat_id, sname) in prepass_tex:
                    bind[sname] = prepass_tex[(mat_id, sname)]
                else:
                    return None, f"'{name}' wants {sname} but nothing " \
                                 f'was packed for it'
            # per-frame scalars only the passes that declare them may
            # receive -- the driver refuses unknown uniform names
            extra = {}
            for u in binds.get('frame_uniforms', ()):
                if u == 'hal_time':
                    extra[u] = float(getattr(job.scene, 'time', 0.0))
                elif u == 'hal_frame':
                    extra[u] = float(getattr(job.scene, 'frame', 0))
                elif u == 'hal_spass':
                    extra[u] = _sample_pass(job)
                elif u == 'hal_mrow':
                    extra[u] = float(binds.get('mat_row', 0))
            built.append((name, shader, bind, extra))
        return built, None

    uni = {'hal_attr_side': float(side), 'hal_slot_count': 4.0,
           'hal_tri_side': float(tside),
           'hal_eye': tuple(float(v) for v in job.eye),
           **_cam_uniforms(job)}

    # bump height pre-passes draw FIRST, each into its own target, so
    # build_draws can bind their colour textures into the main passes.
    # Fragment renders one, fragment samples it: no stage crossing.
    # R183: this block was UNATTRIBUTED -- it ran between the upload and
    # draw windows and its cost (a CPU height evaluation is seconds at a
    # supersampled resolution) landed in the composite residual as
    # 'other'. It owns its milliseconds now, cpu-vs-gpu counted.
    _t_pre = _time.perf_counter()
    _pre_n = _pre_cpu = 0
    _pre_whys = []
    prepass_targets = []
    for mat_id, name, _src, binds in passes:
        for uname, psrc, pbinds in (binds.get('prepasses') or ()):
            if pbinds.get('cpu'):
                # the emitter refused this height chain; the renderer's
                # own evaluator produces the image instead, exactly.
                # WHO and WHY are recorded for the split: the field's
                # composite cost is these passes, and naming the
                # refusing ingredient is what makes it fixable
                try:
                    _pre_n += 1
                    _pre_cpu += 1
                    _why = str(pbinds.get('why', '') or '')
                    _why = _why.replace(' evaluates on the CPU into the '
                                        'height pre-pass', '')
                    _pre_whys.append(f"'{name}': {_why}"[:90])
                    himg = _cpu_height_image(job, gbuf, mat_id,
                                             pbinds['node'])
                    prepass_tex[(mat_id, uname)] = device.upload(himg)
                    device.note(prepass_tex[(mat_id, uname)], 'cpu_height',
                                name)
                except Exception as exc:                        # noqa: BLE001
                    for t in prepass_targets:
                        t.free()
                    return None, f"'{name}' CPU height pass failed: {exc}"
                continue
            _pre_n += 1
            spec = {'samplers': ['hal_gb_ids', 'hal_gb_attrs',
                                 'hal_gb_tris']
                    + list(pbinds.get('samplers', ())),
                    'floats': ['hal_attr_side', 'hal_slot_count',
                               'hal_tri_side']
                    + list(pbinds.get('frame_uniforms', ())),
                    'vec3': ['hal_eye', 'hal_cam_right', 'hal_cam_up', 'hal_cam_back']}
            shader, err = device.compile_dynamic(
                f'HAL_BUMP_{mat_id}_{uname}', psrc, spec)
            if shader is None:
                return None, f"the driver rejected '{name}' height " \
                             f'pass: {err}'
            bind = {'hal_gb_ids': tex_ids, 'hal_gb_attrs': tex_attrs,
                    'hal_gb_tris': tex_tris}
            for sname in pbinds.get('samplers', ()):
                if (id(pbinds), sname) in tex_images:
                    bind[sname] = tex_images[(id(pbinds), sname)]
                elif sname in tex_shadows:
                    # the affine screen-linear ids, and any future
                    # by-name texture a height pre-pass reads
                    bind[sname] = tex_shadows[sname]
                else:
                    return None, f"'{name}' height pass wants {sname} " \
                                 'but nothing was packed for it'
            extra = {}
            for u in pbinds.get('frame_uniforms', ()):
                if u == 'hal_time':
                    extra[u] = float(getattr(job.scene, 'time', 0.0))
                elif u == 'hal_frame':
                    extra[u] = float(getattr(job.scene, 'frame', 0))
                elif u == 'hal_spass':
                    extra[u] = _sample_pass(job)
            tgt = device.Target(w, h)
            prepass_targets.append(tgt)
            try:
                device.draw_fullscreen(shader, {**uni, **extra} if extra
                                       else uni, bind, tgt, read=False,
                                       blend='NONE', clear=True)
            except Exception as exc:                            # noqa: BLE001
                for t in prepass_targets:
                    t.free()
                return None, f"'{name}' height pass failed: {exc}"
            prepass_tex[(mat_id, uname)] = device.target_texture(tgt)
    _pre_ms = (_time.perf_counter() - _t_pre) * 1000.0

    radfield = atlases.get('__radfield')
    if radfield is not None:
        # the interpolated gather's grid pre-pass: drawn ONCE at grid
        # resolution before any material pass, its texture bound to all
        # of them by name through tex_shadows -- the same by-name road
        # the shadow atlases ride
        rsrc, rbinds = radfield
        rspec = {'samplers': list(rbinds.get('samplers', ())),
                 'floats': ['hal_attr_side', 'hal_slot_count',
                            'hal_tri_side'],
                 'vec3': ['hal_eye', 'hal_cam_right', 'hal_cam_up', 'hal_cam_back']}
        rshader, rerr = device.compile_dynamic('HAL_RADFIELD', rsrc, rspec)
        if rshader is None:
            for t in prepass_targets:
                t.free()
            return None, f'the driver rejected the radiosity grid ' \
                         f'pass: {rerr}'
        rbind = {'hal_gb_ids': tex_ids, 'hal_gb_attrs': tex_attrs,
                 'hal_gb_tris': tex_tris}
        for sname in rbinds.get('samplers', ()):
            if sname in rbind:
                continue
            if sname in tex_shadows:
                rbind[sname] = tex_shadows[sname]
            else:
                for t in prepass_targets:
                    t.free()
                return None, f'the radiosity grid pass wants {sname} ' \
                             'but nothing was packed for it'
        gw_r, gh_r = rbinds['size']
        rtgt = device.Target(int(gw_r), int(gh_r))
        prepass_targets.append(rtgt)
        try:
            device.draw_fullscreen(rshader, uni, rbind, rtgt, read=False,
                                   blend='NONE', clear=True)
        except Exception as exc:                                # noqa: BLE001
            for t in prepass_targets:
                t.free()
            return None, f'the radiosity grid pass failed: {exc}'
        tex_shadows['hal_radfield'] = device.target_texture(rtgt)

    plan_draw, err = build_draws(passes, tex_ids)
    if plan_draw is None:
        for t in prepass_targets:
            t.free()
        return None, err

    # R250: the sky / background, drawn LAST in the same burst -- blend
    # NONE, covered pixels discard, so the material passes' texels stand
    # and every uncovered texel is the world's colour whatever a pass
    # left there. The readback is then the whole frame. Refusals name
    # themselves and the CPU draws the sky as it did before
    from . import sky as GSKY
    _sky_draw, _sky_plan, _sky_why = None, None, None
    _job_vp = getattr(job, 'vp', None)
    if _job_vp is not None:
        try:
            _sky_draw, _sky_plan = GSKY.prepare(
                job.scene, gbuf, job.settings, _job_vp, job.eye,
                job.textures, int(getattr(job, 'ss', 1) or 1), tex_ids)
            if _sky_draw is None:
                _sky_why = _sky_plan
                _sky_plan = None
        except Exception as exc:                                # noqa: BLE001
            _sky_draw, _sky_plan = None, None
            _sky_why = f'the sky pass failed to prepare: {exc}'
    else:
        _sky_why = 'the frame carries no view-projection for the sky pass'
    _sky_drawn = False

    t_draw = 0.0
    _burst_snap = {}
    _c_own = _c_env = 0.0
    target = device.Target(w, h)
    try:
        # every pass blends into the one target -- each material writes only
        # where its alpha is one, premultiplied blending leaves the rest
        # alone -- and the frame reads back once, however many materials.
        # Per-material readbacks plus a NumPy merge measured 5.9 ms of a
        # 14.3 ms warm frame; this is that line item, removed.
        t1 = _time.perf_counter()
        try:
            # R175: every pass and the readback in ONE marshal crossing
            # -- the same commands in the same order, none of the
            # per-pass queue sleeps (was ~14 ms of latency per pass)
            _draws = [(shader, {**uni, **extra} if extra else uni, bind,
                       target, 'ALPHA_PREMULT', i == 0, region)
                      for i, (name, shader, bind, extra)
                      in enumerate(plan_draw)]
            if _sky_draw is not None:
                _sk_sh, _sk_uni, _sk_bind = _sky_draw
                _draws.append((_sk_sh, _sk_uni, _sk_bind, target, 'NONE',
                               False, region))
            got = device.draw_many(_draws, read=target, read_region=region)
            if region is not None and got is not None:
                # R253: the box crossed the bus; the rest of the frame
                # is the cleared target's zeros, exactly as the sparse
                # ray sweep scatters its hit box
                _rx, _ry, _rw2, _rh2 = region
                _full = np.zeros((h, w, 4), np.float32)
                _full[_ry:_ry + _rh2, _rx:_rx + _rw2] = got
                got = _full
            _sky_drawn = _sky_draw is not None
            # snapshot NOW: the sweeps and layer ranks run their own
            # bursts before LAST_TIMINGS is written, and this pair must
            # describe the OPAQUE frame's burst
            _burst_snap = dict(device.LAST_BURST)
        except Exception as exc:                                # noqa: BLE001
            # a driver that objects to the blend path gets the readback
            # path, not a CPU frame: slower is better than absent
            print(f'[Halcyon GPU] blended compositing fell back to per-pass '
                  f'readback: {type(exc).__name__}: {exc}')
            got = None
        stip = str(getattr(job.settings, 'transparency', 'NONE')) == \
            'STIPPLE'
        if got is not None:
            t_draw = _time.perf_counter() - t1
            _tc0 = _time.perf_counter()
            # R250: `hit` means 'a material pass wrote this covered
            # pixel'. The sky draw writes alpha 1 at UNCOVERED pixels,
            # so the mask is taken over the G-buffer's coverage -- the
            # fog readback indexes triangles through it, and a sky pixel
            # (tri -1) must never reach that road
            _covered_px = gbuf.tri >= 0
            hit = (got[:, :, 3] > 0.5) & _covered_px
            # the colour planes are exactly what a mask would have
            # produced at covered pixels (the target was cleared to zero
            # and the blend leaves untouched pixels at zero); at
            # uncovered pixels they are the sky when it drew
            out = np.ascontiguousarray(got[:, :, :3], np.float32)
            if stip:
                # the encoded Screen Door bit (see the pass composite):
                # 0.9 = kept, 0.6 = dropped; decoded here and carried
                # out of band on the G-buffer for the frame's alpha
                gbuf.gpu_alpha = (got[:, :, 3] > 0.75) & _covered_px
            _c_own = (_time.perf_counter() - _tc0) * 1000.0
        else:
            out = np.zeros((h, w, 3), np.float32)
            hit = np.zeros((h, w), bool)
            _sky_drawn = False
            _sky_why = 'the blended burst fell back to per-pass readbacks'
            _covered_px = gbuf.tri >= 0
            if stip:
                gbuf.gpu_alpha = np.zeros((h, w), bool)
            if region is not None:
                _rx, _ry, _rw2, _rh2 = region
                _rmask = np.zeros((h, w), bool)
                _rmask[_ry:_ry + _rh2, _rx:_rx + _rw2] = True
                _covered_px = _covered_px & _rmask
            for name, shader, bind, extra in plan_draw:
                t1 = _time.perf_counter()
                try:
                    frame = device.draw_fullscreen(shader, {**uni, **extra}
                                                   if extra else uni, bind,
                                                   target, region=region)
                except Exception as exc:                        # noqa: BLE001
                    return None, f"drawing '{name}' failed: {exc}"
                t_draw += _time.perf_counter() - t1
                keep = (frame[:, :, 3] > 0.5) & _covered_px
                # masked copy instead of boolean fancy indexing: the same
                # pixels move, but no index lists are materialised -- at a
                # supersampled frame this was most of the composite bucket
                # (measured 3.7x at 7200^2, byte-identical)
                np.copyto(out, frame[:, :, :3], where=keep[:, :, None])
                hit |= keep
                if stip:
                    gbuf.gpu_alpha |= frame[:, :, 3] > 0.75
    finally:
        for t in prepass_targets:
            t.free()
        # R250: the frame stays on the GPU when nothing on the CPU will
        # touch its readback -- the sky drew (every pixel is the frame's),
        # no Screen Door (its alpha codes differ from the frame's alpha),
        # no fog, no CPU environment composite, no reflection sweep. The
        # target is then kept for the ink, the resolve and the post chain
        # (gpu/frame.py owns its lifetime); otherwise it is pooled as before
        _keep_target = bool(
            got is not None and _sky_drawn and not stip
            # R251: fog runs in the pass; only a fog_cpu material
            # (traced / env composite, or the module switch) edits it
            and not any((b or {}).get('fog_cpu')
                        for _fm, _fn, _fs, b in passes)
            and not (atlases.get('__env') or {}).get('primary')
            and atlases.get('__reflect') is None)
        if not _keep_target:
            target.free()

    def _fail(why):
        if _keep_target:
            target.free()
        return None, why

    # R248: every covered pixel whose material has a pass must have been
    # written (alpha one, or the Screen Door's encoded bit). A pixel
    # left at the cleared zero is the unshaded-black defect on the
    # driver's side -- a pass that compiled and wrote nothing -- and
    # the frame refuses by name rather than show it
    try:
        covered = gbuf.tri >= 0
        if region is not None:
            # R253: only the box was drawn; a pixel outside it is owed
            # nothing (the frame's exit cuts it)
            _rx, _ry, _rw2, _rh2 = region
            _rmask = np.zeros((h, w), bool)
            _rmask[_ry:_ry + _rh2, _rx:_rx + _rw2] = True
            covered = covered & _rmask
        if mesh.mat_index is not None:
            mat_px = np.where(covered, mesh.mat_index[np.maximum(gbuf.tri, 0)], -1)
            owed = covered & np.isin(mat_px, list(planned_ids)) & ~hit
        else:
            owed = covered & ~hit
        n_owed = int(owed.sum())
    except Exception:                                           # noqa: BLE001
        n_owed, owed, mat_px = 0, None, None
    if n_owed:
        names = []
        try:
            for mi in np.unique(mat_px[owed])[:4]:
                names.append(f"'{_material_name(job, int(mi))}'")
        except Exception:                                       # noqa: BLE001
            pass
        return _fail(f'{n_owed} covered pixel(s) came back unshaded from '
                     f'the material passes ({", ".join(names) or "?"}); '
                     'the frame shades on the CPU')

    # the CPU-composite environment term: for worlds richer than the
    # baked GLSL paths, the renderer's own world_color along the
    # reflected rays, added exactly where the CPU adds it (last)
    env_plan = atlases.get('__env')
    _tc1 = _time.perf_counter()
    try:
        out = _apply_cpu_env_primary(job, gbuf,
                                     (env_plan or {}).get('primary'), out)
    except Exception as exc:                                    # noqa: BLE001
        return _fail(f'the environment composite failed: {exc}')
    _c_env = (_time.perf_counter() - _tc1) * 1000.0

    # the traced bounces: rays off the reflective then refractive pixels,
    # closest hits shaded by the SAME materials through their secondary
    # passes, each blend composited exactly as _add_raytraced does it,
    # in _add_raytraced's order
    t_reflect = 0.0
    _RAY_BUILD[0] = 0.0
    _reset_sweep_stats()
    if rplan is not None:
        t1 = _time.perf_counter()
        from . import rtrace as RT

        def draw_secondary(plist, sec_ids, level, hit_region=None):
            try:
                tex_sec = device.upload(sec_ids)
            except Exception as exc:                            # noqa: BLE001
                raise _SweepFail(f'uploading the level-{level} ray '
                                 f'buffer failed: {exc}')
            tag = 'HAL_RMAT' if plist is rplan['secondary'] else 'HAL_RMATM'
            sec_draw, err = build_draws(plist, tex_sec, tag=tag)
            if sec_draw is None:
                raise _SweepFail(str(err))
            target2 = device.Target(w, h)
            try:
                # scissor to the hit box: a secondary pass can only own
                # hit pixels, and past level 1 the hits huddle in a
                # corner of a frame the pass used to cover whole.
                # R175: all sweeps and the readback in one crossing.
                _sparse = hit_region is not None and \
                    hit_region[2] * hit_region[3] < 0.5 * w * h
                sec_r = device.draw_many(
                    [(shader, {**uni, **extra} if extra else uni, bind,
                      target2, 'ALPHA_PREMULT', i2 == 0, hit_region)
                     for i2, (name, shader, bind, extra)
                     in enumerate(sec_draw)],
                    read=target2,
                    read_region=hit_region if _sparse else None)
                if _sparse:
                    # sparse hits: the box crossed the bus, not the
                    # frame -- the composite only ever looks at hit
                    # pixels, and the rest of a cleared target is zero
                    rx, ry, rw2, rh2 = hit_region
                    sec_img = np.zeros((h, w, 4), np.float32)
                    sec_img[ry:ry + rh2, rx:rx + rw2] = sec_r
                else:
                    sec_img = sec_r
            except _SweepFail:
                raise
            except Exception as exc:                            # noqa: BLE001
                raise _SweepFail(f'the level-{level} ray passes '
                                 f'failed: {exc}')
            finally:
                target2.free()
            return sec_img

        def isect(org, dirs):
            got_hits, why_r = RT.intersect_frame(job.bvh, org, dirs)
            if got_hits is None:
                raise _SweepFail(f'the ray trace failed: {why_r}')
            return got_hits

        try:
            out = _run_sweeps(job, gbuf, rplan, out, draw_secondary, isect,
                              env=env_plan)
        except _SweepFail as sf:
            return _fail(str(sf))
        except Exception as exc:                                # noqa: BLE001
            # shade_frame's contract is that EVERY failure is a reason
            # and the caller shades on the CPU -- the field's depth-2
            # section died whole because a ValueError escaped this loop
            # instead of becoming one
            return _fail(f'the ray sweeps failed: '
                         f'{type(exc).__name__}: {exc}')
        t_reflect = _time.perf_counter() - t1

    total = _time.perf_counter() - t_all
    # driver compilations that happened INSIDE this frame: the field's
    # 33.9s cold frame reported 'composite 19656 ms' -- which was the
    # driver compiling 25 material shaders in the untimed gap where
    # build_draws runs. Named now, and subtracted from composite so
    # that bucket means what it says.
    _cn1, _cms1 = device.compile_stats()
    compile_ms = max(_cms1 - _compile_before[1], 0.0)
    compile_n = max(_cn1 - _compile_before[0], 0)
    LAST_TIMINGS.clear()
    LAST_TIMINGS.update(
        plan_ms=t_plan * 1000.0,
        pack_upload_ms=t_upload * 1000.0,
        draw_read_ms=t_draw * 1000.0,
        # R175b: measured INSIDE the burst crossing -- submission vs
        # the readback wait (= the GPU actually executing). This pair
        # names whether a slow draw+read is main-thread overhead or
        # real driver work. Snapshotted at the opaque burst, before the
        # sweeps run bursts of their own.
        burst_draw_ms=float(_burst_snap.get('draw_ms', 0.0)),
        burst_read_ms=float(_burst_snap.get('read_ms', 0.0)),
        reflect_ms=t_reflect * 1000.0,
        ray_build_ms=_RAY_BUILD[0],
        compile_ms=compile_ms,
        compile_n=compile_n,
        composite_ms=max((total - t_upload - t_draw - t_reflect) * 1000.0
                         - compile_ms, 0.0),
        passes=len(passes),
        # the reflect sub-split: where those milliseconds went and how
        # much of the recursion was all-miss levels skipped outright
        reflect_trace_ms=_SWEEP_STATS['trace_ms'],
        reflect_draw_ms=_SWEEP_STATS['draw_ms'],
        reflect_env_ms=_SWEEP_STATS['env_ms'],
        reflect_levels=_SWEEP_STATS['levels'],
        reflect_skips=_SWEEP_STATS['skips'],
        reflect_rays=_SWEEP_STATS['rays'])
    # R182: the composite bucket is a RESIDUAL (total minus the named
    # stages), and the field's 16x-supersampled frame put 23 seconds in
    # it. Name the measured parts so the residual's own residual is the
    # suspect list, not the whole bucket.
    LAST_TIMINGS['c_own_ms'] = _c_own
    LAST_TIMINGS['c_env_ms'] = _c_env
    LAST_TIMINGS['prepass_ms'] = _pre_ms
    LAST_TIMINGS['prepass_n'] = _pre_n
    LAST_TIMINGS['prepass_cpu'] = _pre_cpu
    LAST_TIMINGS['prepass_whys'] = '; '.join(
        sorted(set(_pre_whys)))[:220]
    LAST_TIMINGS['c_other_ms'] = max(
        float(LAST_TIMINGS.get('composite_ms', 0.0)) - _c_own - _c_env
        - _pre_ms, 0.0)
    _tcf = _time.perf_counter()
    out = _fog_readback(job, gbuf, passes, out, hit)
    LAST_TIMINGS['c_fog_ms'] = (_time.perf_counter() - _tcf) * 1000.0
    # R250: the sky's verdict and the frame's residency, for render()
    # and the field test. gpu_frame_rgba is the readback itself when it
    # IS the frame (nothing on the CPU touched it): rgb whole, the sky
    # in the uncovered pixels; render() writes only the alpha plane
    if _sky_drawn and _sky_plan is not None:
        LAST_TIMINGS['sky'] = int(_sky_plan['mode'])
    else:
        LAST_TIMINGS['sky'] = -1
    LAST_TIMINGS['sky_why'] = '' if _sky_drawn else str(_sky_why or '')
    LAST_TIMINGS['resident'] = bool(_keep_target)
    try:
        gbuf.gpu_sky = bool(_sky_drawn)
        gbuf.gpu_sky_why = '' if _sky_drawn else str(_sky_why or '')
        if _keep_target:
            from .frame import Resident as _Resident
            gbuf.gpu_frame = _Resident(target, w, h, 'shade')
            gbuf.gpu_frame_rgba = got
        else:
            gbuf.gpu_frame = None
            gbuf.gpu_frame_rgba = None
    except AttributeError:
        if _keep_target:
            target.free()
    # R255: what the real-time viewport needs to replay this frame under
    # another camera -- nothing when no record is open
    device.mark('shade', {
        'job': job, 'width': int(w), 'height': int(h), 'region': region,
        'passes': passes, 'atlases': atlases, 'mesh_key': mkey,
        'sky_shader': _sky_draw[0] if (_sky_drawn and _sky_draw) else None,
        'sky_why': '' if _sky_drawn else str(_sky_why or ''),
        'resident': bool(_keep_target)})
    return out, hit
