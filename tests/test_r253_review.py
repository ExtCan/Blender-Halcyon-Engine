"""R253 review fixes: the adversarial re-read's confirmed findings, each
pinned where it bit.

(1) A singular object matrix (a zero scale on any axis) raised
    LinAlgError out of the whole frame on both Generated roads;
    `core/render.object_inverse` takes the pseudo-inverse and says so once.
(2) A console TYPE can pin the opacity below 1 with its socket hidden at
    1.0 (the Saturn mesh colour calculation): the alpha classifiers never
    saw it, so the half-transparent polygon stayed in the opaque pass.
    `core/console.pinned_alpha_reason` feeds both `material_see_through`
    and `export._alpha_reason`.
(3) The corner road's ALBEDO pass returned its raw fractional opacity:
    no punch-through clip, no Screen Door compare, no Transparency None.
    `ShadeJob._alpha_law` is the one law the pixel road already applied,
    now applied there too.
(4) The PC fixed-function Texture Op was drawn for every shading type
    and honoured by the separate-specular combine alone; D3DTSS_COLOROP
    is texture-stage state, so `core/combine.cb_pc_texop` and its GLSL
    twin run the other three types' product through the same 8-bit ops.
(5) The vertex-colour material sources (GX_SRC_VTX, the N64's unlit
    shade, Model 3's fixed shading, D3D's COLORVERTEX) replaced the
    TEXTURED albedo with the vertex colour; the hardware replaces the
    material colour and the texture still modulates -- a linked Diffuse
    Color is now multiplied, an unlinked one replaced, on both roads.
(6) Super FX and 3DO hide their specular sockets but left the hidden
    socket's 0.5 in the light loop; resolve() pins the level at 0.
(7) A 1.90 Model 2 / Model 3 master picked its specular setting by
    snapping Glossiness; the migrated node took the menu default (P4 /
    P16) and the highlight changed at file load. The migration snaps
    the old sockets the same way.
(8) The Model 2 / Model 3 specular menus had labels under 12 characters.
(9) The GPU plan signature omitted the baked per-object frame (the
    inverse rows, the Generated box): a translation keeps the mesh key,
    so the cache served stale literals. Fingerprinted now.
(10) A TRANSFORMED flat object divided the inverse chain's float32
    residual by the 1e-6 span clamp and read +/-0.5 of noise on its flat
    axis; `_gen_span` gives a flat axis of a transformed object the span
    1.0 (an identity object keeps the 1.91 bits).
(11) The Coded Shader's language / source update callbacks only flag the
    socket rebuild and a one-shot timer does it -- after Blender has
    pushed the edit's undo step, so the step holds needs_rebuild with the
    OLD sockets and memfile undo brings it back without the callback that
    arms the timer. Persistent undo_post / redo_post / load_post handlers
    (`_rearm_code_rebuilds`) schedule the rebuild on every landing; the
    Compile operator clears the flag in its own step.
(12) The Coded Shader's Auto Compile checkbox was drawn in the sidebar and
    read by nothing: unticked, the node still rebuilt on every road. It is
    retired, not wired -- no rebuild fires while typing (only a Language
    or Text change flags one) and the exporter compiles the live source
    whatever the sockets say, so "off" could only strand the OLD sockets
    under the NEW program. The Inline Source tooltip called the property
    the NAME of a Text datablock; it is the source itself.
(13) A colour, value or vector output wired straight into a SHADER socket
    (the Material Output's Surface, a Mix / Add Shader input) drew two
    pictures: the CPU coerced it to an EMPTY closure and shaded the
    material's fallback surface, the deferred pass cast the same link
    into its colour chain and drew it as the albedo -- qualified, 1.69
    apart. `core/nodeeval.link_closure` reads Blender's implicit
    conversion (an Emission of it, bitwise the explicit node) and
    `gpu/shade._probe_material` refuses that lobe BY NAME beside another
    kind of lobe (alone it is drawn: item 21).
(14) A Coded Shader with a Text assigned ran TWO shaders: the exporter
    compiled the Text for the program (the CPU's truth) and copied the
    raw inline `source_text` -- the starter shader `init` leaves there --
    into the graph, which is what the GPU emitter inlines. The deferred
    pass qualified and drew the starter. The editor and the exporter also
    disagreed about an EMPTY assigned Text. One rule now
    (`shaders/compiler.node_source` / `compile_node`): the assigned Text,
    whatever it holds, else the inline source -- compiled by the editor
    and the exporter through one call, shipped by the exporter as the
    graph's source, and the only source the emitter reads.
(15) Compiled Coded Shader programs were filed under the node's NAME in
    one dict handed down the node-group recursion, and names are unique
    per tree only: the material's "Coded Shader" and a group's "Coded
    Shader" (the default name, twice) left ONE program, and one of the two
    nodes ran the other's shader under its own sockets. The graph id is
    the node's PATH now (`export.node_id`: 'Group/Coded Shader'), written
    in one place for the node keys, the links and the programs; the Bump
    pre-pass fields, filed by the same id, stop crossing trees with it.
    The GPU emitter's mangling tag was the id with its punctuation
    flattened, which is many-to-one ('Coded Shader' / 'Coded_Shader'):
    `gpu/emit._code_tag` hands out one tag per node.
(16) A Coded Shader whose node NAME holds a letter outside ASCII never
    reached the GPU. The tag was the id with every non-WORD character
    flattened, and Python's `\\W` is Unicode-aware: the 'ñ' of 'Señal',
    a Cyrillic or a CJK name went into the pass's identifiers as written.
    The plan qualified; the device's pre-flight refused the text
    ("unexpected character 'ñ'") and the whole frame shaded on the CPU.
    `gpu/emit._code_spell` spells each such letter or digit as its code
    point ('Seu00F1al', 'u8272u5F69') -- not as one more '_', which makes
    names of underscores alone and the '__' GLSL reserves. `_code_tag`
    tells clashing tags apart as before, and a tag that was plain ASCII
    is the tag it was.
(17) The Coded Shader compiler resolved a name when a lane reached it: an
    identifier nothing declares compiled clean, the node's error box
    stayed empty, the exporter filed the program without a warning, and
    the node read zeros at shading time behind an evaluator error -- or
    shaded, when the name sat in a branch no lane took, and the text went
    to the driver as written. `shaders/names.py` resolves every name at
    compile time (identifiers, struct fields, swizzles), so the error is in
    the box on Compile, in the export's warnings, and no program exists to
    run or to inline.
(18) A Bump node INSIDE a node group had no gradient pre-pass. Both
    pre-pass sites (`core/render._bump_height_fields` for the opaque
    frame, the per-rank twin in `_shade_fragments_cpu` for the layers)
    walked the material's own tree, so a group's Bump -- 'Group/Bump'
    since (15) -- found no field and differenced its own shading batch:
    its gradients were cut at every batch boundary once the material
    outgrew one batch (16384 pixels), at every band edge, and mixed
    across the ranks of a see-through material.
    `core/nodeeval.bump_heights` walks every tree and evaluates a
    group-internal height chain in its group's context
    (`group_evaluator`, the binding `n_group` shades with); the field is
    filed under the node's path id.
(19) The raw text of a deferred material pass declared the shadow atlas
    sampler once per shadowed lamp: `_shadow_function` opened each
    `hal_shadow_vis<i>` with `uniform sampler2D hal_shadowpack;`, and
    under two mapped lamps (the demo scene) a strict front-end refuses
    the second as a redefinition. CreateInfo's text is stripped of every
    declaration, so only the legacy `GPUShader(vertex, fragment)`
    fallback handed a driver that text; Halcyon's front-end takes it, the
    pre-flight counts function bodies, and the strict gate planned
    shadows off. `gpu/material.assemble_frame` declares it once per pass
    (`SHADOWPACK_DECL`), ahead of the first function that fetches.
(20) Six more sources compiled clean and failed or went wrong when the
    program ran, none of them a name error: a struct constructor (the
    parser filed the struct among the builtin types, for every later
    compile too), the comma operator, a call with the wrong number of
    arguments, two vector widths that cannot be combined, a Shadertoy
    entry point (its parameters were never bound, its out parameter never
    an output) and a misspelled input (nothing was ever warned of, so the
    node's warning box could not show a line). The counts and the widths
    are compile errors with a line; the rest run as written.
(21) A master shader INSIDE a node group ignored its linked Bump Height:
    the surface drew with no bump at all. The socket is sugar that
    `core/nodeeval.desugar_master_bump` rewrites into a real Bump node at
    the top of every render, and the rewrite walked the material's own
    tree only; nothing else reads the socket. It enters every group now,
    to any depth, and puts the synthesized Bump into the tree its master
    sits in, under that tree's path (`nodeeval.synth_bump_id`:
    'Group/__bump_Halcyon'), so the node shades in the group's own
    evaluator, two instances of one group keep a Bump each, and the Bump
    pre-pass of (18) files its field like any other.
(22) The frame pass emits ONE colour chain, and a surface that is light
    alone -- a colour wired straight into Surface, an Emission node, a
    Mix / Add Shader of those -- refused the deferred plan by name. THE
    EMISSION SLOT ROUTING: when every lobe of the closure is an EMISSION
    the probe grants `bake['__slot'] = 'emission'`, the pass adds the
    chain where `light_surface` adds `surf.emission` and bakes the flat
    diffuse, and the simulator frame is the CPU frame. Structural (every
    lobe, whatever its weight), on the proven nodes only
    (`gpu/material.EMISSION_ROUTE_NODES`; a Max blend refuses by name),
    with a bare shader socket emitting no light. Found on the way: a
    ROUTED chain's alpha is not the texel alpha the decal combines read
    -- the specular route drew 0.48 off under them.
(23) A Coded Shader in a WORLD's node tree drew a black sky. The world
    export handed `serialize_tree` a dict literal for the programs and
    kept no reference to it, `core/scene.World` had no field for them and
    `core/render.world_color` built its evaluator over an empty dict:
    `n_halcyon_code` found no program and answered zeros, with no warning,
    on both devices (the GPU sky pass refuses every world graph but a lone
    Background by name, so its sky is the CPU's). The programs ride the
    World now (`programs`, beside `ground_programs`), under the graph ids
    `serialize_tree` writes, and the world evaluator is handed them; a
    node group in the world tree finds its own by path. The shader's
    inputs read the world evaluator's context, as every node there does.
(24) A Bump whose HEIGHT is fed by another Bump's normal was still cut.
    The pre-pass of (18) evaluated every height chain in one pass, before
    any of the material's fields existed, so the upstream Bump differenced
    the pre-pass chunk it was evaluated in and the downstream height was
    cut at every chunk boundary -- and at every band's last row, a
    region's edge, a GPU refine pass's flagged pixels, and across the
    ranks of a see-through material. `core/nodeeval.bump_levels` sorts
    the Bumps by what their heights read; the fields are built a level at
    a time, each with the levels before it in reach, and a band, a region
    and a refine pass keep one pixel of context per level.
(25) `closure_to_surface` decided a plain closure's diffuse, specular
    and roughness slots with `np.any(...)` over the BATCH: a pixel with
    no diffuse lobe kept the material's fallback diffuse fully lit when
    its chunk, pool band or render region held no diffuse pixel, and had
    none when one shared the batch -- a hard edge through the glow of a
    masked Mix Shader (Diffuse, Emission) wherever a batch boundary
    fell. Every slot is per pixel now, and a pixel with no diffuse
    weight has no diffuse response (level 0, no ambient share, a white
    albedo): Blender's answer for an Emission, a Glossy, a Glass or a
    Transparent alone.
(26) The same function's other batch reads, and the step (25) left. The
    ambient level carries the diffuse SHARE of the covered surface (a
    lobe at any weight kept the whole ambient term, so a Fac running up
    to 1 dropped it where it arrived). The MASTER branch's mix with
    plain lobes ran for the whole batch when any pixel carried one (a
    pure-master pixel's levels and Reflection were clipped at 1 beside a
    plain pixel) and is per pixel. And what cannot blend -- the model,
    the normal's carrier, the extras -- was named by the heaviest lobe
    over the BATCH: `ShadeJob.lobe_rank` casts that vote once per
    material, over the material's own surface.
(27) The three evaluators (23) left: a Coded Shader upstream of a VOLUME
    node, or feeding the Anime Shader's Shadow Ramp or Face Shadow (SDF),
    read zeros -- an empty container, two tables of zeros, no warning.
    `core/volume._sample_volume` and the two bakes
    (`core/nodeeval.bake_anime_ramp`, `bake_face_sdf`) each built their
    evaluator with no programs. The march hands its samples the container
    material's, and the bakes take the material's from all four callers.
    The bakes' tables are cached on the graph under a fingerprint that
    now holds the programs, and the device's two atlases are keyed on
    their texels (a rounded sum over a sample of a table kept the old
    texels under any edit of the same sum). A coded shader's inputs read
    the sample's context in a volume chain and the sweep in a bake, as
    every other node there does; its derivatives read zero in a volume,
    where a difference across the batch made a pixel's march depend on
    its band.
(28) A Gouraud or Flat master INSIDE a node group shaded per pixel. The
    shading rate is dispatched by the model a material names, and
    `core/render.material_model` read it off the nodes of the material's
    own tree: a grouped master left the material at its default while the
    evaluator's closure said Gouraud. The wire carve, the provoking
    vertex and the period combines read the same answer, and a Console
    node's Rate menu and combine options a second lookup with the same
    blind spot. `core/nodeeval.first_in_trees` asks the tree's own nodes
    as before and then the node groups its surface is fed from;
    `material_model`, `material_wire_size` and `console.console_node` ask
    through it.
"""
import io
import os
import sys
import traceback
import types
from contextlib import contextmanager, redirect_stdout

import numpy as np

from . import utf8_console
from .test_render import base_settings
from .scenebuild import demo_scene
from ..core import console as CON
from ..core import render as R
from ..core.scene import material_see_through
from .test_r252_console import _scene as console_scene, console_graph, _render as console_render
from .test_render import _sk
from .test_r251_material import _sim_vs_cpu, _job_for

FAILS = []
f32 = np.float32


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f'  {extra}' if extra and not ok else ''))
    if not ok:
        FAILS.append(name)


def _zero_scale_scene(space):
    st = base_settings(48, 36, shadows=False, generated_space=space)
    sc = demo_scene(st, with_texture=False)
    m = np.eye(4, dtype=f32)
    m[2, 2] = 0.0
    sc.objects[1].matrix_world = m
    return sc, st


def test_singular_matrix_renders():
    R._SINGULAR_SAID.clear()
    for space in ('OBJECT', 'WORLD'):
        sc, st = _zero_scale_scene(space)
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                img = R.render(sc, st)
            ok = bool(np.isfinite(img).all())
        except Exception as exc:                                # noqa: BLE001
            img, ok = None, False
            print(f'  raised {type(exc).__name__}: {exc}')
        check(f'a zero-scale object renders a finite frame under generated_space {space}', ok)
        if space == 'OBJECT':
            check('and says so once by name', "object 'Ball': its matrix is singular" in buf.getvalue())
    # the helper itself: identity in, identity out (bitwise), singular -> finite
    eye = np.eye(4, dtype=f32)
    check('object_inverse(identity) is the identity bit for bit', bool(np.array_equal(R.object_inverse(eye), eye)))
    m = np.diag([2.0, 1.0, 0.0, 1.0]).astype(f32)
    inv = R.object_inverse(m, types.SimpleNamespace(name='flat'))
    check('object_inverse of a zero-scale matrix is finite and inverts the live axes',
          bool(np.isfinite(inv).all()) and abs(float(inv[0, 0]) - 0.5) < 1e-6 and abs(float(inv[1, 1]) - 1.0) < 1e-6
          and abs(float(inv[2, 2])) < 1e-6)
    check('None is the identity', bool(np.array_equal(R.object_inverse(None), eye)))


def test_console_pinned_opacity_is_alpha_evidence():
    res = CON.resolve({'console': 'SATURN', 'sat_type': 'MESH'})
    check('resolve pins the Saturn mesh opacity at 0.5', res.get('opacity') == 0.5)
    g = console_graph({'console': 'SATURN', 'sat_type': 'MESH'})
    why = CON.pinned_alpha_reason(g)
    check('pinned_alpha_reason names the machine, the type and the value',
          why is not None and 'Saturn' in why and 'mesh' in why.lower() and '0.500' in why, str(why))
    check('and is None for the Gouraud type and for a non-console graph',
          CON.pinned_alpha_reason(console_graph({'console': 'SATURN', 'sat_type': 'GOURAUD'})) is None
          and CON.pinned_alpha_reason(None) is None and CON.pinned_alpha_reason({'nodes': {}}) is None)
    sc, st = console_scene({'console': 'SATURN', 'sat_type': 'MESH'})
    check('material_see_through reads the pin (the split and the layer plan agree)',
          material_see_through(sc.materials[1]) == why)
    # the exporter's classifier (bpy-free: a material record with the graph)
    try:
        from . import fakebpy as _fb
        _fb.install()
        from .. import export as EX
        m = types.SimpleNamespace(opacity=1.0, graph=g)
        check('export._alpha_reason reads the pin before the hidden sockets',
              EX._alpha_reason(None, m) == why, str(EX._alpha_reason(None, m)))
    except ImportError as exc:
        check('export is importable under fakebpy', False, str(exc))
    # the picture: under Sorted the mesh polygon now blends with what is behind
    st.transparency = 'SORTED'
    mesh = np.asarray(R.render(sc, st))
    sc2, st2 = console_scene({'console': 'SATURN', 'sat_type': 'GOURAUD'})
    st2.transparency = 'SORTED'
    gour = np.asarray(R.render(sc2, st2))
    d = np.abs(mesh[:, :, :3] - gour[:, :, :3]).max(axis=2)
    check('under Sorted the Saturn mesh Ball differs from the Gouraud Ball (it reached the transparent pass)',
          int((d > 1e-3).sum()) > 100, str(int((d > 1e-3).sum())))


def test_corner_road_alpha_law():
    # Screen Door: the corner road's alpha is the compare's 0 / 1, as the pixel road's
    sc, st = console_scene({'console': 'SATURN', 'sat_type': 'MESH'})
    st.transparency = 'STIPPLE'
    img = np.asarray(R.render(sc, st))
    vals = set(np.round(img[:, :, 3].ravel(), 3).tolist())
    check('Screen Door: the Saturn mesh frame alpha is the compare bit (0 or 1), never 0.5',
          vals <= {0.0, 1.0} and 0.0 in vals and 1.0 in vals, str(sorted(vals))[:60])
    # the pixel road's own rule on the same frame, for the record
    st.transparency = 'NONE'
    img = np.asarray(R.render(sc, st))
    check('Transparency None: the corner road writes alpha 1.0', bool(np.all(img[:, :, 3] == 1.0)))
    # an opaque corner material is bitwise unchanged by the law (default neutrality)
    for tr in ('NONE', 'STIPPLE', 'SORTED'):
        sc_a, st_a = console_scene({'console': 'SATURN', 'sat_type': 'GOURAUD'})
        st_a.transparency = tr
        a = np.asarray(R.render(sc_a, st_a))
        check(f'an opaque corner material under {tr} keeps alpha 1.0 everywhere it covers',
              bool(np.all(a[:, :, 3][a[:, :, 3] > 0] == 1.0)))
    # the law is one method, used by both roads -- since R255 through
    # the one alpha chain both of them run (ShadeJob._alpha_chain; it
    # was a call of the law in each road)
    import inspect
    src = inspect.getsource(R.ShadeJob)
    check('the pixel road and the ALBEDO pass call the same _alpha_law',
          'def _alpha_law' in src
          and inspect.getsource(R.ShadeJob._alpha_chain).count(
              'self._alpha_law(') == 1
          and inspect.getsource(R.ShadeJob.shade_batch).count(
              'self._alpha_chain(') == 2)


def _textured(props, **kw):
    """A console scene whose Ball and Box carry the checker texture in
    Diffuse Color (the linked-texture road)."""
    sc, st = console_scene(props, inputs=[_sk('Diffuse Color', 'RGBA', [0.85, 0.2, 0.15, 1.0], ['tex', 0])], **kw)
    for m in (sc.materials[1], sc.materials[2]):
        m.graph['nodes']['tex'] = {'id': 'tex', 'bl_idname': 'ShaderNodeTexImage',
                                   'props': {'image': 'checker', 'interpolation': 'Closest', 'extension': 'REPEAT'},
                                   'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0])],
                                   'outputs': [{'name': 'Color', 'type': 'RGBA'}, {'name': 'Alpha', 'type': 'VALUE'}]}
    return sc, st


def _dmax(a, b):
    return float(np.abs(np.asarray(a)[:, :, :3] - np.asarray(b)[:, :, :3]).max())


def _twin(sc, st):
    st.render_device = 'GPU'
    d, nbad, _img, _cpu, _passes, why = _sim_vs_cpu(sc, st)
    return d, nbad, why


def test_pc_texture_op_on_every_type():
    for t in ('GOURAUD', 'FLAT_GL', 'FLAT_D3D', 'GOURAUD_SEP'):
        a = console_render({'console': 'PC_FIXED', 'pc_type': t, 'pc_texture_op': 'MODULATE'})
        for op in ('MODULATE2X', 'MODULATE4X', 'ADD', 'ADDSIGNED'):
            b = console_render({'console': 'PC_FIXED', 'pc_type': t, 'pc_texture_op': op})
            check(f'PC {t}: Texture Op {op} changes the picture', _dmax(a, b) > 1e-2)
        for op in ('MODULATE4X', 'ADDSIGNED'):
            sc, st = console_scene({'console': 'PC_FIXED', 'pc_type': t, 'pc_texture_op': op}, w=48, h=36, shading_rate='PIXEL')
            d, nbad, why = _twin(sc, st)
            check(f'PC {t} {op}: the simulator frame is the CPU frame', d is not None and d < 6e-3 and nbad == 0, str(why if d is None else d))
    # MODULATE on the three plain types is the plain product (1.90 bits): the recombine hook declines
    from ..core import combine as CB
    sc, st = console_scene({'console': 'PC_FIXED', 'pc_type': 'GOURAUD', 'pc_texture_op': 'MODULATE'})
    check('cb_pc_texop(MOD) is None (the plain product stays)', CB.cb_pc_texop(np.ones((2, 3), f32), np.ones((2, 3), f32), 'MOD') is None)
    check('PC_TEXOP_MODELS names the three non-combine PC models',
          CB.PC_TEXOP_MODELS == frozenset({'GOURAUD', 'FLAT_GL_LAST', 'FLAT_D3D_FIRST'}))


def test_vertex_colour_keeps_a_linked_texture():
    cases = (('GX lit, material source VTX', {'console': 'GAMECUBE', 'gc_material_src': 'VTX'}),
             ('GX vertex', {'console': 'GAMECUBE', 'gc_type': 'VERTEX'}),
             ('N64 vertex (G_LIGHTING off)', {'console': 'N64', 'n64_type': 'VERTEX'}),
             ('Model 3 fixed shading', {'console': 'MODEL3', 'm3_type': 'FIXED'}),
             ('PC colour vertex', {'console': 'PC_FIXED', 'pc_color_vertex': True}))
    for name, props in cases:
        sc_t, st_t = _textured(props)
        sc_u, st_u = console_scene(props)
        check(f'{name}: the linked texture is visible (modulated by the vertex colour, not replaced)',
              _dmax(R.render(sc_t, st_t), R.render(sc_u, st_u)) > 0.1)
        sc_g, st_g = _textured(props, w=48, h=36, shading_rate='PIXEL')
        d, nbad, why = _twin(sc_g, st_g)
        check(f'{name}: the simulator frame is the CPU frame with the texture', d is not None and d < 6e-3 and nbad == 0, str(why if d is None else d))
    # an unlinked Diffuse Color is still REPLACED by the vertex colour (the 1.91 picture)
    a = console_render({'console': 'GAMECUBE', 'gc_type': 'VERTEX'})
    b = console_render({'console': 'GAMECUBE', 'gc_type': 'VERTEX'}, inputs=[_sk('Diffuse Color', 'RGBA', [0.1, 0.1, 0.9, 1.0])])
    check('an unlinked Diffuse Color under a vertex-colour type is replaced (the socket colour does not show)', _dmax(a, b) < 1e-6)


def test_hidden_specular_pins():
    for con in ('SUPERFX', 'THREEDO'):
        kw = dict(palette_mode='EGA16', gamma=1.0, color_management='NONE')
        a = console_render({'console': con}, inputs=[_sk('Specular Level', 'VALUE', 0.0)], **kw)
        b = console_render({'console': con}, inputs=[_sk('Specular Level', 'VALUE', 0.9)], **kw)
        check(f'{con}: the hidden Specular Level socket cannot add a highlight', _dmax(a, b) < 1e-6)
        check(f'{con}: resolve pins spec_level 0', CON.resolve({'console': con}).get('spec_level') == 0.0)


def test_model23_migration_keeps_the_exponent():
    from . import fakebpy
    fakebpy.install()
    from ..nodes import shader_nodes as SN
    from ..core import shading as SH
    N = SN.HALCYON_ConsoleShaderNode

    class _Sock:
        def __init__(self, name, value=None):
            self.name, self.default_value, self.is_linked, self.links, self.hide = name, value, False, [], False

    class _Inputs(list):
        def get(self, name):
            return next((s for s in self if s.name == name), None)

        def new(self, kind, name):
            s = _Sock(name); self.append(s); return s

    class _Node:
        def __init__(self, idn):
            self.bl_idname, self.inputs, self.outputs, self.location, self.label, self.hide, self._raw = idn, _Inputs(), _Inputs(), (0, 0), '', False, {}

        def get(self, k):
            return self._raw.get(k)

    class _Links(list):
        def new(self, a, b):
            self.append((a, b)); b.is_linked = True; return (a, b)

    class _Nodes(list):
        def new(self, idn):
            n = _Node(idn)
            if idn == 'HALCYON_ConsoleShaderNode':
                for kind, name, d in N.SOCKETS:
                    n.inputs.new(kind, name).default_value = d
                n.outputs.new('NodeSocketShader', 'Surface')
                for name, _i, d in CON.ENUM_PROPS:
                    setattr(n, name, d)
                for name, _k, d in CON.SCALAR_PROPS:
                    setattr(n, name, d)
                n.refresh_sockets = lambda: None
            self.append(n); return n

        def remove(self, n):
            if n in self:
                super().remove(n)

    class _Tree:
        def __init__(self):
            self.nodes, self.links = _Nodes(), _Links()

    def migrated(model, gloss, level=0.5):
        tree = _Tree()
        old = _Node('HALCYON_ShaderNode')
        for kind, name, d in SN.HALCYON_ShaderNode.SOCKETS:
            old.inputs.new(kind, name).default_value = d
        old.inputs.get('Glossiness').default_value = gloss
        old.inputs.get('Specular Level').default_value = level
        old.outputs.new('NodeSocketShader', 'Surface')
        old.model = ''
        old._raw['model'] = [m[0] for m in SH.MODEL_ITEMS].index(model)
        tree.nodes.append(old)
        new = SN.migrate_master_node(tree, old)
        return new

    for gloss, want in ((1.0, 'P1'), (2.0, 'P2'), (4.0, 'P4'), (25.0, 'P8')):
        n = migrated('SEGA_MODEL2', gloss)
        check(f'a 1.90 Model 2 master at Glossiness {gloss} migrates to {want}', getattr(n, 'm2_specular', None) == want, str(getattr(n, 'm2_specular', None)))
    for gloss, want in ((8.0, 'P8'), (16.0, 'P16'), (25.0, 'P32'), (64.0, 'P64')):
        n = migrated('SEGA_MODEL3', gloss)
        check(f'a 1.90 Model 3 master at Glossiness {gloss} migrates to {want}', getattr(n, 'm3_specular', None) == want, str(getattr(n, 'm3_specular', None)))
    n = migrated('SEGA_MODEL3', 25.0, level=0.0)
    check('a Specular Level of 0 migrates to OFF', getattr(n, 'm3_specular', None) == 'OFF')
    check('the Model 2 / Model 3 specular labels are 12 characters or more',
          all(len(b) >= 12 for _a, b, _c in CON.M2_SPECULAR_ITEMS + CON.M3_SPECULAR_ITEMS))
    ann = N.__annotations__['pc_color_vertex']
    check('pc_color_vertex refreshes the sockets (an update callback)', ann.kw.get('update') is not None)


def test_generated_frame_signature_and_flat_axis():
    from .test_r253_generated_coords import move_ball, _job
    from ..core import mathx as M
    from ..gpu import shade as GSH
    st = base_settings(64, 48)
    sc0 = demo_scene(st, with_texture=False); j0, _ = _job(sc0, st)
    mw = np.eye(4, dtype=f32); mw[:3, 3] = (0.3, -0.3, 0.0)
    sc1 = demo_scene(st, with_texture=False); move_ball(sc1, mw); j1, _ = _job(sc1, st)
    k0, k1 = GSH._mesh_key(sc0.mesh), GSH._mesh_key(sc1.mesh)
    # the key read the positions as a strided SUM, which this translation
    # (its components cancel) kept: the CPU's G-buffer cache served the
    # unmoved raster. It carries an exact digest of every position now
    # (core/mathx.content_digest; test_r253_generated_coords, heading d)
    check('a translation whose components cancel changes the mesh key (it kept it: the stale-cache case)', k0 != k1)
    check('...and the plan signature fingerprints the baked frame on its own (the same mesh key handed to both)',
          GSH._plan_sig(j0, k0) != GSH._plan_sig(j1, k0))
    sc2 = demo_scene(st, with_texture=False); move_ball(sc2, mw)
    sc2.objects[1].gen_bounds = (np.array([-3.3, -3.3, -3.3], f32), np.array([3.3, 3.3, 3.3], f32))
    j2, _ = _job(sc2, st)
    check('a Texture Space edit alone changes the plan signature', GSH._plan_sig(j1, k1) != GSH._plan_sig(j2, GSH._mesh_key(sc2.mesh)))
    # the flat floor, rotated and moved: its flat axis spans 1.0 and reads ~0
    sc3 = demo_scene(st, with_texture=False)
    a = 0.5; c, s_ = np.cos(a), np.sin(a)
    rot = np.eye(4, dtype=f32); rot[1, 1], rot[1, 2], rot[2, 1], rot[2, 2] = c, -s_, s_, c; rot[:3, 3] = (5.0, 5.0, 5.0)
    mesh = sc3.mesh
    vert_obj = np.zeros(mesh.verts.shape[0], np.int32); vert_obj[mesh.tris.reshape(-1)] = np.repeat(mesh.obj_index, 3)
    sel = vert_obj == 0
    V = mesh.verts.copy(); V[sel] = (V[sel] @ rot[:3, :3].T + rot[:3, 3]).astype(f32); mesh.verts = V
    sc3.objects[0].matrix_world = rot
    j3, _ = _job(sc3, st)
    lo, span = j3.object_generated_frame()
    check('a transformed flat object spans 1.0 on its flat axis', float(span[0][2]) == 1.0, str(span[0].tolist()))
    rng = np.random.RandomState(1); P0 = np.zeros((2000, 3), f32); P0[:, :2] = rng.uniform(-5, 5, (2000, 2))
    P = (P0 @ rot[:3, :3].T + rot[:3, 3]).astype(f32)
    g = (M.object_space_points(P, j3.object_matrices()[0]) - lo[0]) / span[0]
    check('and its Generated.z reads within 1e-5 of 0 (no float32 speckle)', float(np.abs(g[:, 2]).max()) < 1e-5, str(float(np.abs(g[:, 2]).max())))
    sc4 = demo_scene(st, with_texture=False); j4, _ = _job(sc4, st); _lo4, span4 = j4.object_generated_frame()
    check('an identity object keeps the 1e-6 clamp (the 1.91 bits)', abs(float(span4[0][2]) - 1e-6) < 1e-9)
    check('_gen_span: identity keeps max(extent, 1e-6), a transform gives a flat axis 1.0',
          bool(np.array_equal(R._gen_span(np.array([2.0, 0.0, 3.0], f32), True), np.array([2.0, 1e-6, 3.0], f32)))
          and bool(np.array_equal(R._gen_span(np.array([2.0, 0.0, 3.0], f32), False), np.array([2.0, 1.0, 3.0], f32))))


def test_field_hardening_f9_and_undo():
    """The field report (every redo panel greyed, undo / redo refused):
    Blender refuses both while a scene-owned job runs or the step is
    gone. The render job can no longer hang on the pipeline lock, the
    pristine-material watcher converts a material once, and a stale
    Set-Shader model no longer makes every Convert button raise."""
    import inspect
    from ..core import convert as CC
    from ..core.shading import MASTER_MODELS
    p = CC.plan('ShaderNodeBsdfPrincipled', {}, set(), '')
    check("plan() with the stale '' model chooses a master model (AUTO)", p['model'] in MASTER_MODELS, str(p['model']))
    p2 = CC.plan('ShaderNodeBsdfPrincipled', {}, set(), 'GX_LIGHT')
    check('plan() with a moved model (GX_LIGHT) reads as AUTO', p2['model'] in MASTER_MODELS, str(p2['model']))
    p3 = CC.plan('ShaderNodeBsdfPrincipled', {}, set(), 'PHONG')
    check('plan() with a master model keeps it', p3['model'] == 'PHONG')
    root = os.path.dirname(os.path.dirname(os.path.abspath(R.__file__)))
    esrc = open(os.path.join(root, 'engine.py'), encoding='utf-8').read()
    check('the F12 render acquires the GPU pipeline with a timeout (a render job that never ends greys every redo panel)',
          'PIPELINE.acquire(timeout=' in esrc and 'shades on the CPU' in esrc)
    csrc = open(os.path.join(root, 'convert.py'), encoding='utf-8').read()
    check('the pristine-material watcher converts each material once (an undone conversion stays undone)',
          '_HANDLER_CONVERTED' in csrc and csrc.count('_HANDLER_CONVERTED') >= 3)
    check("convert_material guards the node's model assignment", 'master.model = p[' in csrc and 'except (TypeError, ValueError)' in csrc.split('master.model = p[')[1][:200])
    usrc = open(os.path.join(root, 'ui.py'), encoding='utf-8').read()
    check("the panel never pushes an empty model", "(hal.convert_model or 'AUTO')" in usrc)


def test_field_worker_pool_waits_are_bounded():
    """The field pair again (every F9 panel greyed, undo refused): an F12
    job parked forever in the worker pool. The child's stderr was a pipe
    nobody read while it lived, so a chatty worker eventually blocked in
    its own print and the parent's recv() -- a bare pipe read -- waited
    for the rest of the session. Now: stderr is the worker's log file,
    replies come through a reader thread, and recv() waits in slices
    that answer a cancel (test_break) or a deadline."""
    import queue
    import threading
    import time as _t
    from ..core import parallel as P
    root = os.path.dirname(os.path.dirname(os.path.abspath(R.__file__)))
    src = open(os.path.join(root, 'core', 'parallel.py'), encoding='utf-8').read()
    check("a worker's stderr is never a pipe the parent does not read",
          'stderr=subprocess.PIPE' not in src and 'stderr=err' in src)
    check('replies arrive through a reader thread', '_read_loop' in src and 'self._inbox' in src)
    check('the handshake and every band have a deadline',
          'deadline=HANDSHAKE_DEADLINE' in src and src.count('deadline=BAND_DEADLINE') >= 2)
    check('WorkerCancelled is its own outcome, never an in-process retry',
          'except WorkerCancelled:\n        shutdown()\n        raise' in src)
    esrc = open(os.path.join(root, 'engine.py'), encoding='utf-8').read()
    check('the engine hands the pool its test_break',
          'cancel=self.test_break)' in esrc and '_par.WorkerCancelled' in esrc)

    # recv() on a worker that never answers: the cancel ends it within a slice
    w = P.Worker.__new__(P.Worker)
    w._inbox = queue.Queue()
    w.proc = type('P', (), {'poll': staticmethod(lambda: None), 'returncode': None})()
    w.lock = threading.Lock()
    t0 = _t.monotonic()
    try:
        w.recv(cancel=lambda: True)
        got = 'returned'
    except P.WorkerCancelled:
        got = 'cancelled'
    except Exception as exc:                                    # noqa: BLE001
        got = f'{type(exc).__name__}'
    dt = _t.monotonic() - t0
    check('a cancel ends a silent recv() with WorkerCancelled within a slice',
          got == 'cancelled' and dt < 5.0 * P.SLICE + 1.0, f'{got} after {dt:.2f}s')
    t0 = _t.monotonic()
    try:
        w.recv(deadline=0.3)
        got = 'returned'
    except IOError as exc:
        got = 'IOError: ' + str(exc)
    dt = _t.monotonic() - t0
    check('a deadline ends a silent recv() with IOError naming the wait',
          got.startswith('IOError') and 'did not answer' in got and dt < 3.0, f'{got} after {dt:.2f}s')
    import pickle
    w._inbox.put(('msg', pickle.dumps(('ok',))))
    check('a queued reply is returned as the message', w.recv(cancel=lambda: True) == ('ok',))
    w._inbox.put(('eof', 'worker closed the connection'))
    try:
        w.recv()
        got = 'returned'
    except IOError as exc:
        got = str(exc)
    check('a closed connection is an IOError, not a hang', 'closed' in got, got)
    dead = type('P', (), {'poll': staticmethod(lambda: 1), 'returncode': 1})()
    w.proc = dead
    t0 = _t.monotonic()
    try:
        w.recv()
        got = 'returned'
    except IOError as exc:
        got = str(exc)
    check('an exited worker is noticed without a cancel or deadline',
          'exited' in got and _t.monotonic() - t0 < 3.0, got)


def test_field_marshal_pickup_wait_is_cancellable():
    """A GPU burst waiting for the main thread gives up the moment the
    job thread's cancel hook answers true -- Blender's undo and the next
    render JOIN the job thread on the main thread, so the pump could
    not fire and every outstanding burst sat out the whole TIMEOUT."""
    import threading
    import time as _t
    from . import fakebpy
    bpy = fakebpy.install()
    from ..gpu import marshal as M
    while not M._JOBS.empty():
        M._JOBS.get_nowait()
    M._STATE['enabled'] = 0
    M._STATE['timer'] = False
    check('Cancelled passes the stages\' Exception handlers (a BaseException)',
          issubclass(M.Cancelled, BaseException) and not issubclass(M.Cancelled, Exception))
    res = {}

    def worker():
        prev = M.set_cancel(lambda: True)
        try:
            t0 = _t.monotonic()
            try:
                M.run_on_main(lambda: res.setdefault('ran', True), timeout=6.0)
                res['r'] = 'returned'
            except M.Cancelled:
                res['r'] = 'cancelled'
            except BaseException as exc:                        # noqa: BLE001
                res['r'] = type(exc).__name__
            res['dt'] = _t.monotonic() - t0
        finally:
            M.set_cancel(prev)
            res['hook_after'] = M._CANCEL.get(threading.get_ident())

    t = threading.Thread(target=worker)
    t.start()
    t.join(10.0)                     # the main loop never pumps: a join
    check('a cancelled pickup wait raises Cancelled long before the timeout',
          res.get('r') == 'cancelled' and res.get('dt', 99) < 2.0, str(res))
    check('the burst never ran and the hook is restored', 'ran' not in res and res.get('hook_after') is None, str(res))
    res.clear()

    def worker2():
        prev = M.set_cancel(lambda: False)
        try:
            try:
                M.run_on_main(lambda: 1, timeout=0.3)
                res['r'] = 'returned'
            except M.MarshalTimeout:
                res['r'] = 'timeout'
            except BaseException as exc:                        # noqa: BLE001
                res['r'] = type(exc).__name__
        finally:
            M.set_cancel(prev)

    t = threading.Thread(target=worker2)
    t.start()
    t.join(10.0)
    check('a hook answering False leaves the timeout to do its work', res.get('r') == 'timeout', str(res))
    while not M._JOBS.empty():
        M._JOBS.get_nowait()
    # the pump timer flag is checked against Blender, not trusted
    M._STATE['timer'] = True
    bpy.app.timers.unregister(M._pump)
    M._ensure_timer()
    check('_ensure_timer re-registers a pump a file load dropped',
          bpy.app.timers.is_registered(M._pump), str(M._STATE))
    bpy.app.timers.unregister(M._pump)
    M._STATE['timer'] = False
    root = os.path.dirname(os.path.dirname(os.path.abspath(R.__file__)))
    esrc = open(os.path.join(root, 'engine.py'), encoding='utf-8').read()
    check('render() installs test_break as the job thread\'s cancel hook and restores it',
          '_marshal.set_cancel(self.test_break)' in esrc and '_marshal.set_cancel(_prev_cancel)' in esrc
          and 'except _marshal.Cancelled:' in esrc)
    msrc = open(os.path.join(root, 'gpu', 'marshal.py'), encoding='utf-8').read()
    check('the pump is registered persistent (a file load no longer drops it)',
          'persistent=True' in msrc)
    check('the pump retires and re-registers under one lock (no orphaned burst)',
          'with _STATE_LOCK:\n        if not _STATE[\'enabled\'] and _JOBS.empty():' in msrc
          and 'def _ensure_timer():\n    with _STATE_LOCK:' in msrc)
    check('the F12 pipeline wait answers test_break in slices',
          'PIPELINE.acquire(timeout=0.25)' in esrc and 'if self.test_break():\n                    return' in esrc)
    check('a thumbnail never touches the driver or the pipeline lock',
          'if preview and gpu_dev:' in esrc and "settings.render_device = 'CPU'\n            gpu_dev = False" in esrc)
    check('every GPU render marshals (the stale bl_use_gpu_context read is gone)',
          'marshalled = gpu_dev and not background' in esrc and 'granted = ' not in esrc)
    check('view_update pins through the transition table, not per update',
          '_pin_display_handler(depsgraph.scene, depsgraph)' in esrc)


def test_field_display_pin_on_transitions_only():
    """The depsgraph handler pins Color Management when a scene's engine
    BECOMES Halcyon and after a file load, never on every update: the
    every-update write landed after each operator's undo push and
    re-applied an undone edit on the next pass."""
    from . import fakebpy
    fakebpy.install()
    import importlib
    import types
    ENG = importlib.import_module('halcyon.engine')
    pinned = []
    orig = ENG._pin_display
    ENG._pin_display = lambda sc: pinned.append(sc.name)
    import sys
    bpy = sys.modules['bpy']
    had = getattr(bpy.data, 'scenes', None)

    def scene(name, engine, uid):
        return types.SimpleNamespace(name=name, session_uid=uid,
                                     render=types.SimpleNamespace(engine=engine))
    a = scene('A', 'HALCYON_RENDER', 11)
    b = scene('B', 'BLENDER_EEVEE', 12)
    try:
        bpy.data.scenes = [a, b]
        ENG._PIN_SEEN.clear()
        ENG._pin_display_handler(a, None)
        ENG._pin_display_handler(a, None)
        ENG._pin_display_handler(a, None)
        check('three depsgraph updates pin the Halcyon scene once', pinned == ['A'], str(pinned))
        b.render.engine = 'HALCYON_RENDER'
        ENG._pin_display_handler(b, None)
        check('a scene switching to Halcyon is pinned on that update', pinned == ['A', 'B'], str(pinned))
        ENG._pin_display_handler(b, None)
        check('and not again on the next', pinned == ['A', 'B'], str(pinned))
        ENG._pin_display_handler('/tmp/x.blend')
        check('a file load pins every Halcyon scene again', pinned == ['A', 'B', 'A', 'B'], str(pinned))
        a.render.engine = 'BLENDER_EEVEE'
        ENG._pin_display_handler(a, None)
        a.render.engine = 'HALCYON_RENDER'
        ENG._pin_display_handler(a, None)
        check('leaving and coming back to Halcyon pins again', pinned[-1] == 'A' and len(pinned) == 5, str(pinned))
    finally:
        ENG._pin_display = orig
        ENG._PIN_SEEN.clear()
        if had is not None:
            bpy.data.scenes = had
    root = os.path.dirname(os.path.dirname(os.path.abspath(R.__file__)))
    usrc = open(os.path.join(root, 'ui.py'), encoding='utf-8').read()
    check('the Debug panel names a running Blender job (the F9 / undo refusal has a visible cause)',
          'def _running_jobs' in usrc and 'is_job_running' in usrc and 'Blender job running: ' in usrc)
    # every Halcyon handler survives a file load (Blender drops the rest)
    import importlib as _il
    for modname, fname in (('halcyon.convert', '_halcyon_default_material'),
                           ('halcyon.nodes.shader_nodes', '_migrate_master_sockets'),
                           ('halcyon.engine', '_pin_display_handler')):
        fn = getattr(_il.import_module(modname), fname)
        check(f'{fname} is a persistent handler (it survives File > Open)',
              hasattr(fn, '_bpy_persistent'), str(list(vars(fn).keys())))


_CODE_A = """\
uniform float gain = 1.0;
uniform vec3  tint = vec3(1.0, 0.5, 0.25);

out vec4 Color;

void main() {
    Color = vec4(tint * gain, 1.0);
}
"""

_CODE_B = """\
uniform float  gain    = 1.0;
uniform float3 edge    = float3(0.2, 0.4, 0.8);
uniform float  stripes = 8.0;

in float3 vPosition;

out float4 Color;

void main() {
    float s = step(0.5, frac(vPosition.z * stripes));
    Color = float4(edge * gain * lerp(0.5, 1.0, s), 1.0);
}
"""


class _CodeSock:
    """One node socket: exactly what rebuild_sockets reads and writes."""
    _DEFAULTS = {'NodeSocketFloat': 0.0, 'NodeSocketInt': 0, 'NodeSocketBool': False,
                 'NodeSocketVector': (0.0, 0.0, 0.0), 'NodeSocketColor': (0.0, 0.0, 0.0, 1.0)}
    #: bl_idname -> NodeSocket.type, the two things export.serialize_tree
    #: reads off a socket beyond its name and its links
    _TYPES = {'NodeSocketFloat': 'VALUE', 'NodeSocketInt': 'INT', 'NodeSocketBool': 'BOOLEAN',
              'NodeSocketVector': 'VECTOR', 'NodeSocketColor': 'RGBA', 'NodeSocketShader': 'SHADER'}

    def __init__(self, node, stype, name):
        self.node, self.bl_idname, self.name = node, stype, name
        self.links = []
        self.halcyon_uniform = self.halcyon_key = ''
        self.halcyon_is_image = False
        if stype in self._DEFAULTS:
            self.default_value = self._DEFAULTS[stype]

    @property
    def type(self):
        return self._TYPES[self.bl_idname]

    @property
    def is_linked(self):
        return bool(self.links)


class _CodeSockets(list):
    """node.inputs / node.outputs: new / get / clear and by-name indexing;
    clearing takes the sockets' links with it, as Blender does."""

    def __init__(self, node):
        super().__init__()
        self.node = node

    def new(self, stype, name):
        sock = _CodeSock(self.node, stype, name)
        self.append(sock)
        return sock

    def get(self, name, default=None):
        return next((s for s in self if s.name == name), default)

    def __getitem__(self, key):
        if isinstance(key, str):
            return next(s for s in self if s.name == key)
        return super().__getitem__(key)

    def clear(self):
        for sock in self:
            for link in list(sock.links):
                self.node.id_data.links.remove(link)
        super().clear()


class _CodeLinks(list):
    def new(self, from_socket, to_socket):
        link = types.SimpleNamespace(from_node=from_socket.node, from_socket=from_socket,
                                     to_node=to_socket.node, to_socket=to_socket)
        self.append(link)
        from_socket.links.append(link)
        to_socket.links.append(link)
        return link

    def remove(self, link):
        for sock in (link.from_socket, link.to_socket):
            sock.links[:] = [l for l in sock.links if l is not link]
        self[:] = [l for l in self if l is not link]


class _CodeNodes(list):
    def get(self, name, default=None):
        return next((n for n in self if n.name == name), default)


def _code_plain(tree, name, idname, ins=(), outs=(), **attrs):
    """A stand-in node of any other type, appended to `tree`: its sockets
    as (socket bl_idname, name) pairs, its properties as attributes."""
    node = types.SimpleNamespace(name=name, bl_idname=idname, id_data=tree, **attrs)
    node.inputs, node.outputs = _CodeSockets(node), _CodeSockets(node)
    for stype, sn in ins:
        node.inputs.new(stype, sn)
    for stype, sn in outs:
        node.outputs.new(stype, sn)
    tree.nodes.append(node)
    return node


def _code_coded(SN, tree, name, source, cls=None):
    """The REAL Coded Shader class (or `cls`, a subclass of it) run against
    stand-in sockets: appended to `tree` and built from `source`, a Text,
    exactly as `init` builds a new node."""
    code = (cls or SN.HALCYON_CodeNode)()
    code.name, code.id_data = name, tree
    code.language, code.source, code.source_text = 'GLSL', source, ''
    code.as_surface, code.needs_rebuild = False, False
    code.error = code.warn = ''
    code.inputs, code.outputs = _CodeSockets(code), _CodeSockets(code)
    tree.nodes.append(code)
    code.init(None)
    return code


def _code_tree(SN, source, name='Coded', cls=None):
    """A material whose tree is Value -> Coded Shader -> Material Output,
    the coded node being the REAL class (or `cls`, a subclass of it) run
    against stand-in sockets."""
    tree = types.SimpleNamespace(name=name, nodes=_CodeNodes(), links=_CodeLinks())
    value = _code_plain(tree, 'Value', 'ShaderNodeValue', outs=(('NodeSocketFloat', 'Value'),))
    out = _code_plain(tree, 'Material Output', 'ShaderNodeOutputMaterial', ins=(('NodeSocketShader', 'Surface'),))
    code = _code_coded(SN, tree, 'Coded Shader', source, cls)
    tree.links.new(value.outputs['Value'], code.inputs['Gain'])
    tree.links.new(code.outputs['Color'], out.inputs['Surface'])
    return types.SimpleNamespace(name=name, use_nodes=True, node_tree=tree)


class _MemfileUndo:
    """Blender's memfile undo as far as Python can see it: a push encodes
    the datablocks as they stand at that instant; landing on a step swaps
    in fresh copies of them (new pointers) and fires NOT ONE update
    callback -- undo_post / redo_post are all an add-on hears."""

    def __init__(self, bpy):
        self.bpy, self.steps, self.at = bpy, [], -1

    def push(self):
        import copy
        del self.steps[self.at + 1:]
        self.steps.append(copy.deepcopy(list(self.bpy.data.materials)))
        self.at = len(self.steps) - 1

    def restore(self, index):
        import copy
        self.at = index
        self.bpy.data.materials[:] = copy.deepcopy(self.steps[index])


_CODE_EVENTS = ('undo_post', 'redo_post', 'load_post')


@contextmanager
def _code_bench(bpy, SN):
    """An interactive session with the node module registered and nothing
    else in it: no material, no timer, no handler on the three re-arm
    events. Yields (handlers, timers). The handler lists are the stub's
    own for the length of the test, whatever is installed when it starts
    (a test may have swapped the namespace). Everything touched in the
    shared stub goes back as it was, and the module is unregistered on the
    way out unless the test already did that itself (the re-arm handler on
    the lists is what tells)."""
    from . import fakebpy
    prior_handlers = bpy.app.handlers
    bpy.app.handlers = fakebpy._handlers
    handlers, timers = bpy.app.handlers, bpy.app.timers
    saved_hooks = {k: list(v) for k, v in vars(handlers).items() if isinstance(v, list)}
    saved_timers = (list(timers.fns), set(timers._persistent))
    saved_mats, saved_bg, saved_q = bpy.data.materials, bpy.app.background, SN._REBUILD_QUEUED[0]
    had_groups = getattr(bpy.data, 'node_groups', None)
    for name in _CODE_EVENTS:
        getattr(handlers, name)[:] = []
    timers.fns[:] = []
    bpy.data.materials = []
    bpy.app.background = False             # an interactive session: timers fire
    SN._REBUILD_QUEUED[0] = False
    try:
        SN.register()
        yield handlers, timers
    finally:
        if any(SN._rearm_code_rebuilds in getattr(handlers, e) for e in _CODE_EVENTS):
            SN.unregister()
        for k, v in saved_hooks.items():
            getattr(handlers, k)[:] = v
        bpy.app.handlers = prior_handlers
        timers.fns[:] = saved_timers[0]
        timers._persistent.clear()
        timers._persistent.update(saved_timers[1])
        bpy.data.materials, bpy.app.background = saved_mats, saved_bg
        SN._REBUILD_QUEUED[0] = saved_q
        if had_groups is None:
            if hasattr(bpy.data, 'node_groups'):
                del bpy.data.node_groups
        else:
            bpy.data.node_groups = had_groups


class _CodeLayout:
    """A UILayout that only writes down what a node's draw asked of it."""

    def __init__(self, log=None):
        self.log = [] if log is None else log
        self.alert = False

    def prop(self, _data, name, **_kw):
        self.log.append(('prop', name))

    def label(self, text='', **_kw):
        self.log.append(('label', text))

    def operator(self, idname, **_kw):
        self.log.append(('operator', idname))
        return types.SimpleNamespace()

    def separator(self, **_kw):
        self.log.append(('separator', ''))

    def row(self, **_kw):
        return _CodeLayout(self.log)

    column = box = row


def test_code_node_props_do_what_their_tooltips_say():
    """Two Coded Shader properties whose tooltips were not true. Auto
    Compile ("off waits for the Build button") was drawn in the sidebar
    and read by nothing: unticked, the node still rebuilt from the update
    callbacks' timer, from the undo / redo / load re-arm and at every
    export. It is RETIRED, not wired: no rebuild fires while typing (only
    a Language or Text change flags one) and the exporter compiles the
    live source whatever the sockets say, so "off" could only strand the
    OLD sockets under a render already running the NEW program. A file
    saved with the box unticked brings the value back as an ID property
    the class no longer declares, and no road may ask for it. Inline
    Source was described as the NAME of a Text datablock; it is the
    source itself, the one that compiles while no Text is assigned."""
    import importlib
    from . import fakebpy
    bpy = fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    EX = importlib.import_module('halcyon.export')
    Node = SN.HALCYON_CodeNode
    scene = types.SimpleNamespace(name='Scene')
    text_a = types.SimpleNamespace(name='shader_a', as_string=lambda: _CODE_A)
    text_b = types.SimpleNamespace(name='shader_b', as_string=lambda: _CODE_B)
    asked = []

    class _SavedUnticked(Node):
        """The node of a file saved with the box unticked, at its most
        reachable: the stored value answers as a plain attribute (Blender
        itself keeps an undeclared ID property out of attribute access)
        and every look at it is written down."""

        @property
        def auto_compile(self):
            asked.append(sys._getframe(1).f_code.co_name)
            return False

    def names(socks):
        return [s.name for s in socks]

    def node():
        return bpy.data.materials[0].node_tree.nodes.get('Coded Shader')

    def queued():
        return timers.is_registered(SN._run_rebuilds)

    def edit(n):
        """The Text and the Language change, as the two widgets make them."""
        n.source = text_b
        Node._source_changed(n, None)
        n.language = 'HLSL'
        Node._lang_changed(n, None)

    def whole(n):
        return (not n.needs_rebuild and names(n.inputs) == ['Gain', 'Edge', 'Stripes']
                and [(l.from_node.name, l.from_socket.name) for l in n.inputs['Gain'].links] == [('Value', 'Value')]
                and [(l.to_node.name, l.to_socket.name) for l in n.outputs['Color'].links]
                == [('Material Output', 'Surface')])

    def stale(n):
        return n.needs_rebuild and n.language == 'HLSL' and names(n.inputs) == ['Gain', 'Tint']

    def state(n):
        return f'flag={n.needs_rebuild} lang={n.language} in={names(n.inputs)} queued={queued()} asked={asked}'

    def uniforms(prog):
        return [u['name'] for u in prog.uniform_schema()] if prog is not None else None

    # ---- the declaration is gone from every table that carried it
    live = set(Node.__annotations__)
    check('the Coded Shader declares no Auto Compile property', 'auto_compile' not in live)
    tipped = {k[1] for k in SN.PROP_TIPS if k[0] == 'HALCYON_CodeNode'}
    check('every Coded Shader tooltip in PROP_TIPS names a live property (none outlives its property)',
          tipped and tipped <= live, f'tips {sorted(tipped)} props {sorted(live)}')
    check('...and every property the node still declares keeps a tooltip at the 40-character bar',
          all(len(str(Node.__annotations__[k].kw.get('description') or '')) >= 40 for k in live),
          str({k: len(str(Node.__annotations__[k].kw.get('description') or '')) for k in live}))
    check('the exporter copies language and as_surface verbatim (the source ships RESOLVED: finding 14)',
          EX.NODE_PROPS['HALCYON_CodeNode'] == ('language', 'as_surface'))
    root = os.path.dirname(os.path.dirname(os.path.abspath(R.__file__)))
    here, named = os.path.abspath(__file__), []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__']
        for fname in files:
            path = os.path.join(folder, fname)
            if fname.endswith('.py') and os.path.abspath(path) != here:
                if 'auto_compile' in open(path, encoding='utf-8').read():
                    named.append(os.path.relpath(path, root))
    check('no other Python file names the retired property (declaration, draw line, tooltip, census reason)',
          not named, ', '.join(named))

    with _code_bench(bpy, SN) as (_handlers, timers):
        # ---- the node draws no box for it, in the node or in the sidebar
        bpy.data.materials.append(_code_tree(SN, text_a, cls=_SavedUnticked))
        n = node()
        side, face = _CodeLayout(), _CodeLayout()
        n.draw_buttons_ext(None, side)
        n.draw_buttons(None, face)
        check('the sidebar draws no property, only the list of available inputs',
              [name for kind, name in side.log if kind == 'prop'] == []
              and side.log[0] == ('label', 'Available inputs:') and ('label', '  iTime') in side.log
              and all(kind == 'label' for kind, _ in side.log), str(side.log))
        check('the node body draws Language, Text and Output as Surface, and the Compile button',
              [name for kind, name in face.log if kind == 'prop'] == ['language', 'source', 'as_surface']
              and ('operator', 'halcyon.compile_shader') in face.log, str(face.log))

        # ---- a file saved with the box unticked: every road still rebuilds
        check('the node of the saved file starts whole on the GLSL source',
              not n.needs_rebuild and names(n.inputs) == ['Gain', 'Tint'], state(n))
        undo = _MemfileUndo(bpy)
        undo.push()                                              # step 0
        edit(n)
        check('unticked: the update callbacks flag and queue the ONE timer, as for any node',
              stale(n) and timers.fns.count(SN._run_rebuilds) == 1, state(n))
        undo.push()                                              # step 1: flagged, OLD sockets
        timers.pump()
        check('unticked: the timer rebuilds the sockets with no Compile press', whole(n) and not queued(), state(n))
        undo.restore(1)
        fakebpy.fire('undo_post', scene)
        check('unticked: an undo landing on the flagged step schedules the rebuild', queued() and stale(node()),
              state(node()))
        timers.pump()
        check('...and it runs', whole(node()) and not queued(), state(node()))
        undo.restore(1)
        fakebpy.file_load('/tmp/unticked.blend')
        check('unticked: File > Open of the file saved flagged schedules the rebuild', queued() and stale(node()),
              state(node()))
        timers.pump()
        check('...and the loaded node ends whole', whole(node()) and not queued(), state(node()))
        bpy.app.background = True
        undo.restore(1)
        fakebpy.file_load('/tmp/unticked.blend')
        check('unticked: a background load (a render farm, nobody to press Compile) rebuilds at once',
              whole(node()) and not queued(), state(node()))
        bpy.app.background = False

        # ---- the exporter was never the toggle's to hold: it compiles the live source
        undo.restore(1)
        n = node()
        images, programs, warnings = {}, {}, []
        props = EX._node_props(n, images, programs, warnings)
        check('the export of a flagged node carries the NEW program (the picture never waited for a build)',
              uniforms(programs.get(n.name)) == ['gain', 'edge', 'stripes'] and stale(n) and not warnings,
              f'{uniforms(programs.get(n.name))} {warnings} {state(n)}')
        check('...and exactly the three shipped keys', sorted(props) == ['as_surface', 'language', 'source_text'],
              str(sorted(props)))
        op = SN.HALCYON_OT_compile_shader()
        op.node, op.report = n.name, (lambda *_a: None)
        ctx = types.SimpleNamespace(space_data=types.SimpleNamespace(edit_tree=n.id_data), active_node=None)
        got = op.execute(ctx)
        check('the Compile button still rebuilds on demand and clears the flag', got == {'FINISHED'} and whole(n),
              f'{got} {state(n)}')
        check('through all of it NOT ONE road asked for the saved value', not asked, str(asked))

        # ---- Inline Source is the source, not a datablock's name
        tip = SN.PROP_TIPS[('HALCYON_CodeNode', 'source_text')]
        check('the Inline Source tooltip says it is the source that compiles while no Text is assigned',
              len(tip) >= 40 and 'name of' not in tip.lower() and 'no text datablock' in tip.lower()
              and Node.__annotations__['source_text'].kw.get('description') == tip, tip)
        inline = node()
        inline.source, inline.source_text, inline.language = None, _CODE_A, 'GLSL'
        check('with no Text assigned the node compiles source_text itself, in the editor and at export',
              inline.get_source() == _CODE_A and uniforms(inline.compile_source()) == ['gain', 'tint']
              and uniforms(EX._compile_node(inline)[0]) == ['gain', 'tint'])
        inline.source, inline.language = text_b, 'HLSL'
        check('...and an assigned Text takes its place on both roads',
              inline.get_source() == _CODE_B and uniforms(inline.compile_source()) == ['gain', 'edge', 'stripes']
              and uniforms(EX._compile_node(inline)[0]) == ['gain', 'edge', 'stripes'])


#: the master's sockets at tests/scenebuild.add_coded_floor's values
_MASTER_SOCKETS = (
    ('NodeSocketColor', 'Diffuse Color', (0.55, 0.55, 0.6, 1.0)), ('NodeSocketColor', 'Vertex Color', (1.0, 1.0, 1.0, 1.0)),
    ('NodeSocketFloat', 'Vertex Color Mix', 0.0), ('NodeSocketFloat', 'Diffuse Level', 1.0),
    ('NodeSocketColor', 'Specular Color', (1.0, 1.0, 1.0, 1.0)), ('NodeSocketFloat', 'Specular Level', 0.0),
    ('NodeSocketFloat', 'Glossiness', 12.0), ('NodeSocketFloat', 'Roughness', 0.5),
    ('NodeSocketFloat', 'Ambient', 0.6), ('NodeSocketColor', 'Self-Illumination', (0.0, 0.0, 0.0, 1.0)),
    ('NodeSocketFloat', 'Opacity', 1.0), ('NodeSocketFloat', 'IOR', 1.45), ('NodeSocketFloat', 'Anisotropy', 0.0),
    ('NodeSocketFloat', 'Anisotropic Rotation', 0.0), ('NodeSocketFloat', 'Metalness', 0.0),
    ('NodeSocketFloat', 'Soften', 0.0), ('NodeSocketFloat', 'Reflection', 0.0), ('NodeSocketFloat', 'Translucency', 0.0),
    ('NodeSocketFloat', 'Toon Size', 0.5), ('NodeSocketFloat', 'Toon Smooth', 0.05))


def _code_master_tree(SN, source):
    """_code_tree's material with a master in it: Value -> Coded Shader ->
    Halcyon (Diffuse Color) -> Material Output, the wiring test_render's
    coded GPU twins hold. The Value node reads 0.7, so the linked Gain is
    not the shader's declared default."""
    mat = _code_tree(SN, source)
    tree = mat.node_tree
    code, out = tree.nodes.get('Coded Shader'), tree.nodes.get('Material Output')
    tree.nodes.get('Value').outputs['Value'].default_value = 0.7
    for link in list(code.outputs['Color'].links):
        tree.links.remove(link)
    hal = types.SimpleNamespace(name='Halcyon', bl_idname='HALCYON_ShaderNode', id_data=tree, model='LAMBERT',
                                toon_steps=2)
    hal.inputs, hal.outputs = _CodeSockets(hal), _CodeSockets(hal)
    for stype, name, value in _MASTER_SOCKETS:
        hal.inputs.new(stype, name).default_value = value
    hal.outputs.new('NodeSocketShader', 'Surface')
    tree.nodes.append(hal)
    tree.links.new(code.outputs['Color'], hal.inputs['Diffuse Color'])
    tree.links.new(hal.outputs['Surface'], out.inputs['Surface'])
    return mat


def _code_floor(graph, programs, size=(128, 96), shadows=True):
    """The demo scene with its floor wearing an exported graph: (scene,
    settings)."""
    from ..core.scene import Material
    st = base_settings(size[0], size[1], shadows=shadows)
    st.color_depth, st.dither, st.output_scale = '24', 'NONE', 'NONE'
    sc = demo_scene(st, with_texture=False)
    mat = Material(name='Coded', index=0, graph=graph)
    mat.programs = programs
    sc.materials[0] = mat
    return sc, st


def _code_cpu(graph, programs, size=(128, 96)):
    """The CPU's frame of that floor, and nothing else."""
    sc, st = _code_floor(graph, programs, size)
    with redirect_stdout(io.StringIO()):
        return np.asarray(R.render(sc, st))


def _code_twin(graph, programs, keep_plan=False):
    """The demo floor wearing an exported graph: (d_max, n_bad, gpu, cpu,
    why) of the CPU frame against the GLSL simulator's frame of the
    deferred plan, over the covered pixels (_sim_vs_cpu's bar). keep_plan
    leaves the plan cache as the last frame left it: an edit has to re-plan
    by its SIGNATURE, not by a cleared cache."""
    from ..gpu import shade as GSH
    sc, st = _code_floor(graph, programs)
    with redirect_stdout(io.StringIO()):
        cpu = np.asarray(R.render(sc, st))
        g, job = _job_for(sc, st)
        if not keep_plan:
            GSH._PLAN_CACHE.clear()
        passes, why, atlases = GSH.plan_frame(job, g)
        if passes is None:
            return None, None, None, cpu, str(why)
        img, hit = GSH.simulate(job, g, passes, atlases)
    if img is None:
        return None, None, None, cpu, str(hit)
    cov = g.tri >= 0
    d = np.abs(img[cov] - cpu[cov][:, :3])
    return float(d.max()), int((d.max(axis=1) > 1e-2).sum()), img, cpu, None


def test_code_node_one_source_on_every_road():
    """A Coded Shader with a Text assigned ran two shaders. The exporter
    compiled the Text into the program (what the CPU runs on either
    device) and copied the node's raw inline `source_text` into the
    graph -- the starter shader `init` writes there and nothing clears --
    and the graph's copy is what the GPU emitter inlines. The deferred
    pass QUALIFIED and drew the starter (it refused only when a socket's
    type clashed with a like-named starter uniform). The editor and the
    exporter also read an EMPTY assigned Text differently: the editor
    compiled nothing, the exporter reached past it for the inline source
    ('' did; one blank line did not). One rule now,
    shaders/compiler.node_source: the assigned Text, whatever it holds,
    else the inline source. The editor and the exporter compile through
    one call (compile_node), the exporter ships that call's source as the
    graph's, and the emitter reads nothing else -- and refuses by name a
    graph source that is not its program's own."""
    import ast
    import copy
    import importlib
    import inspect
    import textwrap
    from . import fakebpy
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    EX = importlib.import_module('halcyon.export')
    SC = importlib.import_module('halcyon.shaders.compiler')
    from ..gpu import emit as GE
    from ..gpu import shade as GSH
    Node = SN.HALCYON_CodeNode
    STARTER = SC.DEFAULT_GLSL
    # the Text's shader: _CODE_A in a cold tint, so its picture is far from
    # the (orange) starter's and the twin below cannot pass on the wrong one
    TEXT = _CODE_A.replace('vec3(1.0, 0.5, 0.25)', 'vec3(0.1, 0.6, 0.9)')
    held = {'src': TEXT}
    text = types.SimpleNamespace(name='shader_a', as_string=lambda: held['src'])

    def names(socks):
        return [s.name for s in socks]

    def exported(n):
        """The node's whole tree through the real export."""
        images, programs, warnings = {}, {}, []
        graph = EX.serialize_tree(n.id_data, images, programs, warnings)
        return graph, programs, warnings

    def roads(n):
        """What each reader holds for the node: the editor's source, the
        source the exported program was compiled from (None: no program),
        the source the graph carries to the GPU emitter -- and the
        export's warnings."""
        graph, programs, warnings = exported(n)
        return (n.get_source(), getattr(programs.get(n.name), 'source', None),
                graph['nodes'][n.name]['props'].get('source_text'), warnings)

    def short(v):
        return repr(v)[:48]

    # ---- the reported state: the node's own "New Shader Text", then an edit
    n = _code_master_tree(SN, text).node_tree.nodes.get('Coded Shader')
    check('the reported state: a Text assigned, and the starter shader still in source_text (init wrote it)',
          n.source is text and n.source_text == STARTER and TEXT not in (STARTER, _CODE_A)
          and names(n.inputs) == ['Gain', 'Tint'],
          f'{names(n.inputs)} {short(n.source_text)}')
    ed, pr, gr, warns = roads(n)
    check('the editor, the exported program and the graph hold ONE source: the Text',
          ed == pr == gr == TEXT and not warns, f'editor {short(ed)} program {short(pr)} graph {short(gr)} {warns}')
    check('...and the inline property is not what ships while a Text is assigned', gr != n.source_text, short(gr))

    # ---- the picture: the frame pass draws the Text, as the CPU does
    graph_a, programs_a, _w = exported(n)
    d, bad, _gpu, cpu_a, why = _code_twin(graph_a, programs_a)
    check('a Text-sourced coded shader still qualifies for the deferred pass', why is None, str(why))
    check('...and its GPU frame IS the CPU frame (the pass drew the starter shader here)',
          d is not None and bad == 0 and d < 6e-3, f'max {d} bad {bad}')
    # ---- an edit in the Text Editor between two frames, the plan cache kept
    # (it holds the plan of the frame above: the Text before the edit)
    plans = len(GSH._PLAN_CACHE)
    held['src'] = TEXT.replace('tint * gain', 'tint.bgr * gain')
    check('the edit is a new source with the same sockets (nobody pressed Compile)',
          held['src'] != TEXT and names(n.inputs) == ['Gain', 'Tint'])
    graph_b, programs_b, _w = exported(n)
    d, bad, _gpu, cpu_b, why = _code_twin(graph_b, programs_b, keep_plan=True)
    check('the edited Text is a different picture on the CPU', _dmax(cpu_b, cpu_a) > 0.1, str(_dmax(cpu_b, cpu_a)))
    check('...and the GPU frame follows it past the cached plan (the source rides the graph the plan signs)',
          why is None and bad == 0 and d < 6e-3 and len(GSH._PLAN_CACHE) == plans + 1,
          f'{why} max {d} bad {bad} plans {plans} -> {len(GSH._PLAN_CACHE)}')

    # ---- what 1.92.0 shipped: the inline property under the graph's key
    graph_old = copy.deepcopy(graph_a)
    graph_old['nodes'][n.name]['props']['source_text'] = n.source_text
    _d, _b, gpu_starter, _c, why = _code_twin(graph_old, {n.name: SC.compile_shader(STARTER)})
    check('the starter shader is a DIFFERENT picture on this floor (the twins here can tell the two apart)',
          gpu_starter is not None and _dmax(gpu_starter, cpu_a) > 0.3,
          f'{why} {None if gpu_starter is None else _dmax(gpu_starter, cpu_a)}')
    _d, _b, gpu_old, _c, why = _code_twin(graph_old, programs_a)
    check('a graph source that is not its program\'s own is REFUSED by name, never drawn (the CPU renders it)',
          gpu_old is None and 'not the source its program was compiled from' in str(why), str(why))

    # ---- the one state that used to refuse instead: a starter uniform's
    # NAME under another type, here with the out variable renamed too
    held['src'] = ('uniform float baseColor = 0.35;\nuniform vec3 tint = vec3(0.2, 0.9, 0.4);\n\n'
                   'out vec4 Shade;\n\nvoid main() {\n    Shade = vec4(tint * baseColor, 1.0);\n}\n')
    check('the Compile press rebuilds the sockets from the Text (a float Base Color, an out named Shade)',
          n.compile_source() is not None and names(n.inputs) == ['Base Color', 'Tint']
          and n.inputs['Base Color'].type == 'VALUE' and names(n.outputs) == ['Shade'] and not n.error,
          f'{names(n.inputs)} {names(n.outputs)} {n.error}')
    tree = n.id_data
    tree.links.new(n.outputs['Shade'], tree.nodes.get('Halcyon').inputs['Diffuse Color'])
    graph_c, programs_c, _w = exported(n)
    d, bad, _gpu, _cpu, why = _code_twin(graph_c, programs_c)
    check('a Text reusing a starter uniform name under another type, out renamed: qualifies, and the twin holds',
          why is None and bad == 0 and d < 6e-3, f'{why} max {d} bad {bad}')

    # ---- an EMPTY assigned Text is an empty source on every road
    for label, blank in (('empty', ''), ('one blank line', '\n'), ('spaces and newlines', '  \n\n')):
        held['src'] = blank
        before = names(n.inputs)
        got = n.compile_source()
        check(f'an assigned Text that is {label}: the editor compiles nothing, keeps the sockets and says so by name',
              got is None and names(n.inputs) == before and 'shader_a' in n.error and 'empty' in n.error, repr(n.error))
        ed, pr, gr, warns = roads(n)
        check('...and so does the export: no program, the blank source in the graph (NOT the inline starter), '
              'one warning naming the node and the Text',
              ed == gr == blank and pr is None and n.source_text == STARTER and len(warns) == 1
              and n.name in warns[0] and 'shader_a' in warns[0] and 'empty' in warns[0],
              f'editor {short(ed)} program {short(pr)} graph {short(gr)} {warns}')
    op, said = SN.HALCYON_OT_compile_shader(), []
    op.node, op.report = n.name, (lambda kind, msg: said.append((kind, msg)))
    got = op.execute(types.SimpleNamespace(space_data=types.SimpleNamespace(edit_tree=tree), active_node=None))
    check('the Compile button on an emptied Text is cancelled with that reason (not a bare "Compile failed")',
          got == {'CANCELLED'} and len(said) == 1 and said[0][0] == {'ERROR'} and 'shader_a' in said[0][1], f'{got} {said}')
    held['src'] = ''
    graph_e, programs_e, _w = exported(n)
    d, bad, _gpu, cpu_e, why = _code_twin(graph_e, programs_e)
    check('an emptied Text reads zeros on BOTH roads (the exporter ran the unseen inline starter under it)',
          not programs_e and why is None and bad == 0 and d < 6e-3, f'{sorted(programs_e)} {why} max {d} bad {bad}')

    def gone():
        raise ReferenceError('StructRNA of type Text has been removed')

    n.source = types.SimpleNamespace(name='removed', as_string=gone)
    ed, pr, gr, warns = roads(n)
    check('a Text that cannot be read is an empty source too, on every road',
          ed == gr == '' and pr is None and len(warns) == 1 and 'removed' in warns[0], f'{short(ed)} {short(gr)} {warns}')

    # ---- no Text assigned: the inline source, on every road
    n.source, n.source_text = None, _CODE_A
    check('with no Text the node compiles its inline source', n.compile_source() is not None
          and names(n.inputs) == ['Gain', 'Tint'] and not n.error, f'{names(n.inputs)} {n.error}')
    tree.links.new(n.outputs['Color'], tree.nodes.get('Halcyon').inputs['Diffuse Color'])
    ed, pr, gr, warns = roads(n)
    check('...and the editor, the program and the graph hold that one source', ed == pr == gr == _CODE_A and not warns,
          f'editor {short(ed)} program {short(pr)} graph {short(gr)} {warns}')
    graph_i, programs_i, _w = exported(n)
    d, bad, _gpu, _cpu, why = _code_twin(graph_i, programs_i)
    check('...and the inline source twins on the GPU through the real export', why is None and bad == 0 and d < 6e-3,
          f'{why} max {d} bad {bad}')
    n.source_text = '  \n'
    got = n.compile_source()
    ed, pr, gr, warns = roads(n)
    check('no Text and a blank inline source: nothing compiles and nobody complains (as it always was)',
          got is None and n.error == '' and ed == gr == '  \n' and pr is None and not warns, f'{n.error!r} {warns}')

    # ---- the rule is ONE function, read from the code itself
    def reads(f):
        """Every attribute name and string constant a function mentions."""
        tree_ = ast.parse(textwrap.dedent(inspect.getsource(f)))
        return ({a.attr for a in ast.walk(tree_) if isinstance(a, ast.Attribute)}
                | {c.value for c in ast.walk(tree_) if isinstance(c, ast.Constant) and isinstance(c.value, str)
                   and '\n' not in c.value and ' ' not in c.value})

    def calls(f):
        tree_ = ast.parse(textwrap.dedent(inspect.getsource(f)))
        return {ast.unparse(c.func) for c in ast.walk(tree_) if isinstance(c, ast.Call)}

    check('the node module and the exporter import the SAME two functions from shaders/compiler',
          SN.node_source is SC.node_source and SN.compile_node is SC.compile_node
          and EX.compile_node is SC.compile_node)
    check('get_source is node_source; the editor and the exporter both compile through compile_node',
          calls(Node.get_source) == {'node_source'} and 'compile_node' in calls(Node.compile_source)
          and calls(EX._compile_node) == {'compile_node'} and 'node_source' in calls(SC.compile_node),
          f'{calls(Node.get_source)} {calls(Node.compile_source)} {calls(EX._compile_node)}')
    own = {'source', 'source_text', 'as_string', 'language', 'try_compile'}
    resolve = {f.__qualname__: sorted(own & (reads(f) | calls(f)))
               for f in (Node.get_source, Node.compile_source, EX._compile_node)}
    check('...and none of the three resolves a source, reads the Text or picks the language itself',
          not any(resolve.values()), str(resolve))
    root = os.path.dirname(os.path.dirname(os.path.abspath(R.__file__)))
    readers = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('__pycache__', 'tests')]
        for fname in files:
            if fname.endswith('.py') and 'as_string' in open(os.path.join(folder, fname), encoding='utf-8').read():
                readers.append(os.path.relpath(os.path.join(folder, fname), root).replace(os.sep, '/'))
    check('exactly one file reads a Text datablock\'s contents: shaders/compiler.py',
          readers == ['shaders/compiler.py'], str(readers))
    check('the verbatim property table does not carry source_text (it would ship the inline copy again)',
          'source_text' not in EX.NODE_PROPS['HALCYON_CodeNode'])
    emit_tree = ast.parse(textwrap.dedent(inspect.getsource(GE.e_code_node)))
    keys = sorted({c.args[1].value for c in ast.walk(emit_tree)
                   if isinstance(c, ast.Call) and ast.unparse(c.func) == 'prop' and len(c.args) > 1
                   and isinstance(c.args[1], ast.Constant)})
    check('the GPU emitter reads ONE source key, source_text (the \'__source\' nothing ever wrote is gone)',
          keys == ['as_surface', 'language', 'source_text'] and '__source' not in reads(GE.e_code_node), str(keys))

    # ---- the two tooltips state the rule between them
    tip = SN.PROP_TIPS[('HALCYON_CodeNode', 'source')]
    check('the Text tooltip says an assigned Text is the source whatever it holds, and that the sockets wait '
          'for Compile (it promised a recompile "on every edit"; typing in the Text Editor fires nothing on the node)',
          len(tip) >= 40 and 'whatever it holds' in tip and 'empty text' in tip.lower() and 'on compile' in tip.lower()
          and 'every edit' not in tip and Node.__annotations__['source'].kw.get('description') == tip, tip)
    check('...and the Inline Source tooltip still gives the other half: the source while no Text is assigned',
          'no text datablock' in SN.PROP_TIPS[('HALCYON_CodeNode', 'source_text')].lower())


def _code_text(name, src):
    """A Text datablock, as far as shaders/compiler.node_source reads one."""
    return types.SimpleNamespace(name=name, as_string=lambda: src)


def _code_says(rgb, extra=''):
    """A coded shader that says its colour in its BODY. The sockets supply
    every uniform, so two sources that differed in a declared default alone
    would draw one picture under either program -- and hide a swap."""
    return f'uniform float gain = 1.0;\n{extra}\nout vec4 Color;\n\nvoid main() {{\n    Color = vec4({rgb}, 1.0);\n}}\n'


_CODE_RED = _code_says('gain, 0.05, 0.05')
_CODE_BLUE = _code_says('0.05, 0.05, gain')
_CODE_GREEN = _code_says('0.05, gain, 0.05')


def _code_group_node(tree, name, node_tree, gain=1.0):
    """A group node in `tree`: Gain in, Color out, `node_tree` inside."""
    node = _code_plain(tree, name, 'ShaderNodeGroup', ins=(('NodeSocketFloat', 'Gain'),),
                       outs=(('NodeSocketColor', 'Color'),), node_tree=node_tree)
    node.inputs['Gain'].default_value = gain
    return node


#: a Bump node's sockets
_BUMP_INS = (('NodeSocketFloat', 'Strength'), ('NodeSocketFloat', 'Distance'), ('NodeSocketFloat', 'Height'),
             ('NodeSocketVector', 'Normal'))


def _code_bump(tree, name='Bump'):
    """A Bump node in `tree` at Strength 1 and Distance 1, nothing linked."""
    node = _code_plain(tree, name, 'ShaderNodeBump', ins=_BUMP_INS, outs=(('NodeSocketVector', 'Normal'),),
                       invert=False)
    node.inputs['Strength'].default_value = node.inputs['Distance'].default_value = 1.0
    return node


def _code_group_tree(SN, source=None, coded='Coded Shader', nested=None):
    """A node group's tree: Group Input (Gain) -> X -> Group Output (Color).
    X is a Coded Shader named `coded`, built from `source` -- or, given
    `nested` (another group's tree), a group node named 'Group' holding it:
    a group in a group."""
    tree = types.SimpleNamespace(name='Group Tree', nodes=_CodeNodes(), links=_CodeLinks())
    gin = _code_plain(tree, 'Group Input', 'NodeGroupInput', outs=(('NodeSocketFloat', 'Gain'),))
    gout = _code_plain(tree, 'Group Output', 'NodeGroupOutput', ins=(('NodeSocketColor', 'Color'),),
                       is_active_output=True)
    mid = _code_group_node(tree, 'Group', nested) if nested is not None else _code_coded(SN, tree, coded, source)
    tree.links.new(gin.outputs['Gain'], mid.inputs['Gain'])
    tree.links.new(mid.outputs['Color'], gout.inputs['Color'])
    return tree


def _code_feed(tree, nodes):
    """The master's Diffuse Color takes the SUM of the `nodes`' Color
    outputs (a chain of Add mixes at factor 1; one node links straight)."""
    hal = tree.nodes.get('Halcyon')
    for link in list(hal.inputs['Diffuse Color'].links):
        tree.links.remove(link)
    acc = nodes[0].outputs['Color']
    for k, node in enumerate(nodes[1:]):
        mix = _code_plain(tree, 'Mix' if not k else f'Mix.{k:03d}', 'ShaderNodeMixRGB',
                          ins=(('NodeSocketFloat', 'Fac'), ('NodeSocketColor', 'Color1'), ('NodeSocketColor', 'Color2')),
                          outs=(('NodeSocketColor', 'Color'),), blend_type='ADD', use_clamp=False)
        mix.inputs['Fac'].default_value = 1.0
        tree.links.new(acc, mix.inputs['Color1'])
        tree.links.new(node.outputs['Color'], mix.inputs['Color2'])
        acc = mix.outputs['Color']
    tree.links.new(acc, hal.inputs['Diffuse Color'])


def _code_exported(mat):
    """A stand-in material through the REAL exporter: (graph, programs,
    warnings)."""
    import importlib
    EX = importlib.import_module('halcyon.export')
    images, programs, warnings = {}, {}, []
    graph = EX.serialize_tree(mat.node_tree, images, programs, warnings)
    return graph, programs, warnings


def _code_two(SN, name_a, name_b, src_a=None, src_b=None):
    """Two Coded Shaders in ONE tree, summed into the master: the first
    (red unless `src_a` says otherwise) with its Gain linked to the Value
    node's 0.7, the second (blue) at Gain 0.4."""
    mat = _code_master_tree(SN, _code_text('a', _CODE_RED if src_a is None else src_a))
    tree = mat.node_tree
    a = tree.nodes.get('Coded Shader')
    a.name = name_a
    b = _code_coded(SN, tree, name_b, _code_text('b', _CODE_BLUE if src_b is None else src_b))
    b.inputs['Gain'].default_value = 0.4
    _code_feed(tree, [a, b])
    return mat


def _code_pass(graph, programs, shadows=True, size=(128, 96)):
    """The deferred plan's pass for the demo floor wearing an exported
    graph: (source, binds, why) -- the text the device is handed, or the
    reason the plan gives for refusing the frame."""
    from ..gpu import shade as GSH
    sc, st = _code_floor(graph, programs, size, shadows)
    with redirect_stdout(io.StringIO()):
        g, job = _job_for(sc, st)
        GSH._PLAN_CACHE.clear()
        passes, why, _atlases = GSH.plan_frame(job, g)
    if passes is None:
        return None, None, str(why)
    _mi, _name, src, binds = next(ps for ps in passes if ps[1] == 'Coded')
    return src, binds, None


def test_code_node_same_name_across_trees():
    """Compiled Coded Shader programs were filed under the node's NAME,
    in ONE dict that serialize_tree hands down its node-group recursion --
    and Blender keeps node names unique per tree, not per material. The
    material's "Coded Shader" and a group's "Coded Shader" (the default
    name, twice) left one program, the last compiled; n_halcyon_code looked
    it up by the same bare name, so one of the two nodes ran the OTHER's
    shader under its own sockets, on every road the CPU shades. Which one
    lost depended on the order of the nodes in the tree. The graph id is
    the node's PATH now (export.node_id), the one key the node dicts, the
    links and the programs are written under; the Bump pre-pass fields,
    filed by the same id, stop crossing trees with it. On the GPU the
    mangling tag was the id with its punctuation flattened -- 'Coded
    Shader' and 'Coded_Shader' in one tree shared every GLSL name, and the
    pass qualified and drew one of them twice; gpu/emit._code_tag hands out
    one tag per node. Groups themselves have no emitter: a coded shader
    inside one is refused by name and the CPU -- right, now -- draws it."""
    import ast
    import copy
    import importlib
    import inspect
    import itertools
    import re
    import textwrap
    from . import fakebpy
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    EX = importlib.import_module('halcyon.export')
    from ..core import nodeeval as NE
    from ..gpu import emit as GE
    red, blue, green = (_code_text(n, src) for n, src in (('red', _CODE_RED), ('blue', _CODE_BLUE),
                                                          ('green', _CODE_GREEN)))

    def exported(mat):
        images, programs, warnings = {}, {}, []
        graph = EX.serialize_tree(mat.node_tree, images, programs, warnings)
        return graph, programs, warnings

    def cpu(mat, size=(128, 96)):
        graph, programs, _w = exported(mat)
        return _code_cpu(graph, programs, size)

    def same(a, b):
        return bool(np.array_equal(a, b))

    def coded(graph):
        """{id: its graph source} of every Coded Shader at every depth."""
        out = {}
        for nid, node in graph['nodes'].items():
            if node['bl_idname'] == 'HALCYON_CodeNode':
                out[nid] = node['props']['source_text']
            if node.get('group'):
                out.update(coded(node['group']))
        return out

    def whole(graph):
        """Every tree of the graph hangs together: a node sits under its
        own id, every link and the group output name a node of that tree."""
        ok = all(nid == node['id'] and all(not s['link'] or s['link'][0] in graph['nodes'] for s in node['inputs'])
                 and (not node.get('group') or whole(node['group'])) for nid, node in graph['nodes'].items())
        return ok and graph['group_output'] in (None, *graph['nodes'])

    def as_1920(graph, programs):
        """The same export as 1.92.0 wrote it: every node under its bare
        name and the programs filed the same way, in the order
        serialize_tree compiles them (the last one wins)."""
        old = {}

        def bare(g, path):
            nodes = {}
            for nid, node in g['nodes'].items():
                node = dict(node, id=nid[len(path):])
                node['inputs'] = [dict(sk, link=[sk['link'][0][len(path):], sk['link'][1]] if sk['link'] else None)
                                  for sk in node['inputs']]
                if nid in programs:
                    old[node['id']] = programs[nid]
                if node.get('group'):
                    node['group'] = bare(node['group'], nid + EX.ID_SEP)
                nodes[node['id']] = node
            return {'nodes': nodes, 'output': g['output'] and g['output'][len(path):],
                    'group_output': g['group_output'] and g['group_output'][len(path):]}
        return bare(copy.deepcopy(graph), ''), old

    def pair(wire, inner='Coded Shader', top='Coded Shader', group_first=False):
        """The reported material: the master fed by its own tree's Coded
        Shader (RED, its Gain linked to the Value node's 0.7), by a group
        holding a Coded Shader (BLUE, the group's Gain 1.0), or by their
        sum. Both nodes are in the material whatever feeds the master."""
        mat = _code_master_tree(SN, red)
        tree = mat.node_tree
        code = tree.nodes.get('Coded Shader')
        code.name = top
        grp = _code_group_node(tree, 'Group', _code_group_tree(SN, blue, coded=inner))
        if group_first:
            tree.nodes.remove(grp)
            tree.nodes.insert(0, grp)
        _code_feed(tree, {'top': [code], 'group': [grp], 'both': [code, grp]}[wire])
        return mat

    # ---- each shader alone: what "its own picture" means below
    alone_red = cpu(_code_master_tree(SN, red))
    lone = _code_master_tree(SN, blue)
    lone.node_tree.nodes.get('Value').outputs['Value'].default_value = 1.0
    alone_blue = cpu(lone)
    check('the two shaders alone are two pictures (the red one and the blue one)', _dmax(alone_red, alone_blue) > 0.5,
          str(_dmax(alone_red, alone_blue)))

    # ---- the export: one program per node, under its path
    graph, programs, warns = exported(pair('both'))
    check('the reported state: a Coded Shader in the material and one inside a group, both under the default name',
          [n.name for n in pair('both').node_tree.nodes if n.bl_idname == 'HALCYON_CodeNode'] == ['Coded Shader']
          and [n.name for n in pair('both').node_tree.nodes.get('Group').node_tree.nodes
               if n.bl_idname == 'HALCYON_CodeNode'] == ['Coded Shader'])
    check('the export keeps TWO programs, the group\'s under its path (1.92.0 kept one, the last compiled)',
          sorted(programs) == ['Coded Shader', 'Group/Coded Shader'] and not warns, f'{sorted(programs)} {warns}')
    check('...and each is the program of its own node: compiled from the source that node\'s graph entry carries',
          coded(graph) == {'Coded Shader': _CODE_RED, 'Group/Coded Shader': _CODE_BLUE}
          and {k: p.source for k, p in programs.items()} == coded(graph), str(sorted(coded(graph))))
    inner = graph['nodes']['Group']['group']
    check('the group\'s tree is written under the same ids: its node keys, its links and its group output',
          sorted(inner['nodes']) == ['Group/Coded Shader', 'Group/Group Input', 'Group/Group Output']
          and inner['group_output'] == 'Group/Group Output' and whole(graph)
          and inner['nodes']['Group/Coded Shader']['inputs'][0]['link'] == ['Group/Group Input', 0],
          f'{sorted(inner["nodes"])} {inner["group_output"]}')
    check('a node of the material\'s own tree keeps its bare name as its id (every graph[\'nodes\'][node.name] holds)',
          sorted(graph['nodes']) == ['Coded Shader', 'Group', 'Halcyon', 'Material Output', 'Mix', 'Value']
          and graph['output'] == 'Material Output' and EX.node_id('Coded Shader.001') == 'Coded Shader.001')

    # ---- the picture, on the CPU, in both node orders (which node lost its
    # program depended on which was compiled last)
    for first in (False, True):
        order = 'listed first' if first else 'listed last'
        top_only, group_only = cpu(pair('top', group_first=first)), cpu(pair('group', group_first=first))
        check(f'group {order}: the material\'s Coded Shader draws ITS shader -- the frame of that shader alone, '
              'bit for bit', same(top_only, alone_red), str(_dmax(top_only, alone_red)))
        check(f'group {order}: the group\'s Coded Shader draws ITS shader -- the frame of that shader alone, '
              'bit for bit', same(group_only, alone_blue), str(_dmax(group_only, alone_blue)))
        both = cpu(pair('both', group_first=first))
        named = cpu(pair('both', inner='Coded Shader.001', group_first=first))
        check(f'group {order}: summed, the frame is the frame of the same tree with the inner node renamed, bit for '
              'bit -- and neither shader\'s alone', same(both, named) and _dmax(both, alone_red) > 0.3
              and _dmax(both, alone_blue) > 0.3, f'{_dmax(both, named)} {_dmax(both, alone_red)}')
        # what 1.92.0 exported for the same trees: one of the two is the wrong picture
        g_old, p_old = as_1920(*exported(pair('group' if first else 'top', group_first=first))[:2])
        old = _code_cpu(g_old, p_old)
        check(f'group {order}: the 1.92.0 export of it kept one program and drew the OTHER node\'s shader here '
              '(these frames can tell)', len(p_old) == 1 and _dmax(old, group_only if first else top_only) > 0.5,
              f'{sorted(p_old)} {_dmax(old, group_only if first else top_only)}')

    # ---- the same group instanced twice, and a group in a group
    def deep(unique=False):
        mat = _code_master_tree(SN, red)
        tree = mat.node_tree
        tint = _code_group_tree(SN, blue, coded='Coded Shader.001' if unique else 'Coded Shader')
        nest = _code_group_tree(SN, green, coded='Coded Shader.002' if unique else 'Coded Shader')
        nodes = [tree.nodes.get('Coded Shader'), _code_group_node(tree, 'Group', tint, gain=0.6),
                 _code_group_node(tree, 'Group.001', tint, gain=0.25),
                 _code_group_node(tree, 'Outer', _code_group_tree(SN, nested=nest), gain=0.4)]
        _code_feed(tree, nodes)
        return mat

    graph_d, programs_d, warns = exported(deep())
    ids = ['Coded Shader', 'Group.001/Coded Shader', 'Group/Coded Shader', 'Outer/Group/Coded Shader']
    check('one group instanced twice and a group in a group: four Coded Shaders named alike, four programs by path',
          sorted(programs_d) == ids and not warns and whole(graph_d), f'{sorted(programs_d)} {warns}')
    check('...each compiled from its own node\'s source (the two instances of one group: the same source, twice)',
          {k: p.source for k, p in programs_d.items()} == coded(graph_d)
          and [coded(graph_d)[k] for k in ids] == [_CODE_RED, _CODE_BLUE, _CODE_BLUE, _CODE_GREEN])
    frame_d, frame_u = _code_cpu(graph_d, programs_d), cpu(deep(unique=True))
    check('...and the frame is the frame of the same trees under four different names, bit for bit',
          same(frame_d, frame_u), str(_dmax(frame_d, frame_u)))
    old = _code_cpu(*as_1920(graph_d, programs_d))
    check('...where the 1.92.0 export of them ran ONE shader in all four nodes', len(as_1920(graph_d, programs_d)[1]) == 1
          and _dmax(old, frame_d) > 0.3, str(_dmax(old, frame_d)))

    # ---- the id is the path, whatever the names hold
    slashed = pair('both', top='Group/Coded Shader')
    graph_s, programs_s, _w = exported(slashed)
    check('a node NAMED \'Group/Coded Shader\' beside the group\'s Coded Shader: two ids, two programs, each its own',
          sorted(programs_s) == ['Group/Coded Shader', 'Group\\/Coded Shader'] and whole(graph_s)
          and programs_s['Group\\/Coded Shader'].source == _CODE_RED
          and programs_s['Group/Coded Shader'].source == _CODE_BLUE, str(sorted(programs_s)))
    check('...and the frame is the plainly named pair\'s, bit for bit',
          same(_code_cpu(graph_s, programs_s), cpu(pair('both'))))
    names = ['a', 'b', 'a/b', '/', 'a/', '/b', '\\', 'a\\', '\\/b', 'a\\/b', '\\\\', 'Coded Shader', 'Group']
    paths = [p for n in (1, 2, 3) for p in itertools.product(names, repeat=n)]

    def spelled(path):
        nid = ''
        for k, step in enumerate(path):
            nid = EX.node_id(step, nid + EX.ID_SEP if k else '')
        return nid

    check(f'no two of {len(paths)} paths (names holding the separator and the escape, one to three deep) spell one id',
          len({spelled(p) for p in paths}) == len(paths), f'{len({spelled(p) for p in paths})} of {len(paths)}')
    check('a name with neither character is its own id, and a path reads as one',
          all(EX.node_id(n) == n for n in ('Coded Shader', 'Coded Shader.001', 'Señal', 'Mix (old)'))
          and spelled(('Outer', 'Group', 'Coded Shader')) == 'Outer/Group/Coded Shader')

    # ---- a shader that fails to compile is named by its path
    held = {'src': _CODE_BLUE}
    mat = _code_master_tree(SN, red)
    grp = _code_group_node(mat.node_tree, 'Group', _code_group_tree(
        SN, types.SimpleNamespace(name='blue', as_string=lambda: held['src'])))
    _code_feed(mat.node_tree, [mat.node_tree.nodes.get('Coded Shader'), grp])
    held['src'] = _CODE_BLUE.replace('1.0);', '1.0;')
    graph_w, programs_w, warns = exported(mat)
    check('a group\'s Coded Shader that does not compile: the warning names it by its path, and the material\'s '
          'like-named node keeps its own program', sorted(programs_w) == ['Coded Shader'] and len(warns) == 1
          and warns[0].startswith('Group/Coded Shader: ') and programs_w['Coded Shader'].source == _CODE_RED,
          f'{sorted(programs_w)} {warns}')
    broken = _code_cpu(graph_w, programs_w)
    check('...which still draws the red shader (the group\'s output reads zeros: the sum is the red frame)',
          same(broken, alone_red), str(_dmax(broken, alone_red)))

    # ---- the GPU: the material's own coded shader qualifies beside a group
    # that holds its namesake; a group has no emitter, and is refused by name
    d, bad, _gpu, cpu_top, why = _code_twin(*exported(pair('top'))[:2])
    check('the material\'s Coded Shader, a like-named one in a group beside it: qualifies for the deferred pass',
          why is None, str(why))
    check('...and its GPU frame IS the CPU frame, the red one', d is not None and bad == 0 and d < 6e-3
          and same(cpu_top, alone_red), f'max {d} bad {bad}')
    _d, _b, gpu_old, _c, why = _code_twin(*as_1920(*exported(pair('top'))[:2]))
    check('the 1.92.0 export of it was REFUSED there (the graph\'s source against the other node\'s program) while '
          'the CPU drew the wrong shader', gpu_old is None and 'not the source its program was compiled from' in str(why),
          str(why))
    for wire in ('group', 'both'):
        _d, _b, gpu, cpu_g, why = _code_twin(*exported(pair(wire))[:2])
        check(f'a Coded Shader inside a group feeding the master ({wire}): REFUSED by name, never drawn -- groups '
              'have no emitter -- and the CPU frame is the right one', gpu is None and 'ShaderNodeGroup' in str(why)
              and same(cpu_g, alone_blue if wire == 'group' else cpu(pair('both', inner='Coded Shader.001'))),
              str(why))

    # ---- the GPU's own key: the tag a node's GLSL names are mangled under
    def two(name_a, name_b, src_a=_CODE_RED, src_b=_CODE_BLUE):
        """Two Coded Shaders in ONE tree, summed into the master."""
        return _code_two(SN, name_a, name_b, src_a, src_b)

    d, bad, _gpu, cpu_ref, why = _code_twin(*exported(two('Coded Shader', 'Other'))[:2])
    check('two Coded Shaders in one tree under unrelated names: the deferred pass twins the CPU (the reference)',
          why is None and bad == 0 and d < 6e-3, f'{why} max {d} bad {bad}')
    d, bad, _gpu, cpu_t, why = _code_twin(*exported(two('Coded Shader', 'Coded_Shader'))[:2])
    check('\'Coded Shader\' and \'Coded_Shader\' in one tree (one flattens onto the other: the pass drew one shader '
          'twice, 0.80 off the CPU over the whole floor): qualifies, twins, and is the reference frame',
          why is None and bad == 0 and d < 6e-3 and same(cpu_t, cpu_ref), f'{why} max {d} bad {bad}')
    # a tag that is another tag plus '_' plus the start of a name: `B_k` under
    # 'Coded' and `k` under 'Coded B' are both _cnCoded_B_k
    src_a, src_b = (_code_says('gain * B_k, 0.05, 0.05', 'float B_k = 1.0;\n'),
                    _code_says('0.05, 0.05, gain * k', 'float k = 0.5;\n'))
    d, bad, _gpu, cpu_p, why = _code_twin(*exported(two('Coded', 'Coded B', src_a, src_b))[:2])
    check('\'Coded\' declaring B_k beside \'Coded B\' declaring k (one GLSL name between them: 0.57 off): qualifies '
          'and twins', why is None and bad == 0 and d < 6e-3, f'{why} max {d} bad {bad}')
    check('...on the frame the same two shaders draw under unrelated names',
          same(cpu_p, cpu(two('Coded', 'Other', src_a, src_b))))

    em = GE.Emitter({})
    asked = ['Coded Shader', 'Coded Shader.001', 'Coded_Shader', 'Coded.Shader', 'Group/Coded Shader',
             'Group_Coded Shader', 'Group\\/Coded Shader', 'Coded', 'Coded B', '2 Coded Shader', 'Other',
             'Other Shader']
    tags = [GE._code_tag(em, k) for k in asked]
    check('a node alone in its pass, and Blender\'s own .001, keep the tag they always had (the id, flattened)',
          tags[:2] == ['Coded_Shader', 'Coded_Shader_001'] and GE._code_tag(GE.Emitter({}), 'code') == 'code'
          and GE._code_tag(GE.Emitter({}), 'Group/Coded Shader') == 'Group_Coded_Shader', str(tags[:2]))
    check('every later node whose flattened id would meet an earlier tag takes an ordinal in front, counted up '
          'past every tag that begins that way',
          tags[2:] == ['2_Coded_Shader', '3_Coded_Shader', 'Group_Coded_Shader', '2_Group_Coded_Shader',
                       'Group__Coded_Shader', '4_Coded', 'Coded_B', '2_2_Coded_Shader', 'Other', '2_Other_Shader'],
          str(tags))
    check('one tag per node: asked again, every node has the tag it was given, and no two nodes share one',
          [GE._code_tag(em, k) for k in asked] == tags and len(set(tags)) == len(asked), str(tags))
    check('...and no two of them can spell one GLSL name', not any(GE._tags_clash(a, b)
                                                                   for a, b in itertools.combinations(tags, 2)))
    # `once` also holds the emitters' own markers: a node NAMED like one
    graph_m, programs_m, _w = exported(two('__wang', 'Other'))
    em = GE.Emitter(graph_m)
    em.frame_mode, em.resolution, em.programs = True, (128, 96), programs_m
    em.once.add('__wang')                    # the Wang-hash helper's marker, already down
    em.output('__wang', 0)
    check('a Coded Shader named like an emitter marker (\'__wang\', the helper already inlined) is still inlined '
          'and run: the node\'s once-key is its own', len(em.inline) == 1 and '_cn__wang_main' in em.inline[0]
          and any('_cn__wang_main();' in line for line in em.lines), f'{len(em.inline)} {em.lines[-3:]}')
    # the clash rule IS "two tags can spell one name": every pair of tags up
    # to three characters, against every identifier up to four
    alphabet = 'a_1'
    words = [''.join(w) for n in (1, 2, 3, 4) for w in itertools.product(alphabet, repeat=n)]
    idents = [w for w in words if not w[0].isdigit()]
    short = [w for w in words if len(w) <= 3]
    spell = {t: {f'_cn{t}_{n}' for n in idents} for t in short}
    wrong = [(a, b) for a, b in itertools.combinations(short, 2)
             if GE._tags_clash(a, b) != bool(spell[a] & spell[b])]
    check(f'_tags_clash is exactly "two tags can spell one mangled name": all {len(short) * (len(short) - 1) // 2} '
          'pairs of short tags, by brute force', not wrong and GE._tags_clash('a', 'a')
          and GE._tags_clash('Coded', 'Coded_B') and not GE._tags_clash('Coded_Shader', 'Coded_Shader_001'),
          str(wrong[:6]))

    # ---- the Bump pre-pass: the other thing filed by (material, node id)
    bump = _code_bump

    def bumped(inner_name):
        """The master's Normal fed by a group whose Bump has a FLAT height
        (it bends nothing); in the material's own tree a Bump over a steep
        ramp, wired to nothing."""
        mat = _code_master_tree(SN, red)
        tree = mat.node_tree
        hal = tree.nodes.get('Halcyon')
        hal.inputs.new('NodeSocketVector', 'Normal')
        hal.inputs.new('NodeSocketFloat', 'Bump Strength').default_value = 1.0
        ramp = _code_plain(tree, 'Gradient Texture', 'ShaderNodeTexGradient', ins=(('NodeSocketVector', 'Vector'),),
                           outs=(('NodeSocketColor', 'Color'), ('NodeSocketFloat', 'Fac')), gradient_type='LINEAR')
        steep = _code_plain(tree, 'Math', 'ShaderNodeMath', ins=(('NodeSocketFloat', 'Value'),) * 2,
                            outs=(('NodeSocketFloat', 'Value'),), operation='MULTIPLY', use_clamp=False)
        steep.inputs[1].default_value = 40.0
        tree.links.new(ramp.outputs['Fac'], steep.inputs[0])
        tree.links.new(steep.outputs['Value'], bump(tree, 'Bump').inputs['Height'])
        gtree = types.SimpleNamespace(name='Flat Bump', nodes=_CodeNodes(), links=_CodeLinks())
        gout = _code_plain(gtree, 'Group Output', 'NodeGroupOutput', ins=(('NodeSocketVector', 'Normal'),),
                           is_active_output=True)
        flat = _code_plain(gtree, 'Value', 'ShaderNodeValue', outs=(('NodeSocketFloat', 'Value'),))
        flat.outputs['Value'].default_value = 0.25
        inner_bump = bump(gtree, inner_name)
        gtree.links.new(flat.outputs['Value'], inner_bump.inputs['Height'])
        gtree.links.new(inner_bump.outputs['Normal'], gout.inputs['Normal'])
        grp = _code_plain(tree, 'Group', 'ShaderNodeGroup', outs=(('NodeSocketVector', 'Normal'),), node_tree=gtree)
        tree.links.new(grp.outputs['Normal'], hal.inputs['Normal'])
        return mat

    built, real = [], R._bump_height_fields

    def spy(*args, **kw):
        out = real(*args, **kw)
        built.append(sorted(key[1] for key in out))
        return out

    R._bump_height_fields = spy
    try:
        big = (320, 240)                      # the floor outgrows one shading batch: the pre-pass runs
        graph_b, programs_b, _w = exported(bumped('Bump'))
        frame_b = _code_cpu(graph_b, programs_b, big)
        fields_b = list(built)
        frame_n = cpu(bumped('Bump.001'), big)
        del built[:]
        frame_o = _code_cpu(*as_1920(graph_b, programs_b), big)
        fields_o = list(built)
    finally:
        R._bump_height_fields = real
    check('a Bump in the material and a Bump in a group, named alike, on a frame whose Bump pre-pass runs: each '
          'has a field of its own, the group\'s under its path id',
          fields_b == [['Bump', 'Group/Bump']] and 'Group/Bump' in graph_b['nodes']['Group']['group']['nodes'],
          str(fields_b))
    check('...the group\'s flat Bump bends nothing: the frame of the same trees with the inner Bump renamed, bit '
          'for bit', same(frame_b, frame_n), str(_dmax(frame_b, frame_n)))
    check('...where under 1.92.0\'s bare ids the two share ONE field, the material\'s own, and the group\'s Bump '
          'takes it (1.00 off over the floor)', fields_o == [['Bump']] and _dmax(frame_o, frame_b) > 0.5,
          f'{fields_o} {_dmax(frame_o, frame_b)}')

    # ---- the rule, read from the code itself
    def parsed(f):
        return ast.parse(textwrap.dedent(inspect.getsource(f)))

    def calls(f):
        return {ast.unparse(c.func) for c in ast.walk(parsed(f)) if isinstance(c, ast.Call)}

    tree_ = parsed(EX.serialize_tree)
    read = [a for a in ast.walk(tree_) if isinstance(a, ast.Attribute) and a.attr == 'name'
            and isinstance(a.value, ast.Name) and a.value.id in ('node', 'from_node')]
    made = [c.args[0] for c in ast.walk(tree_) if isinstance(c, ast.Call) and ast.unparse(c.func) == 'node_id' and c.args]
    check('serialize_tree reads a node\'s name for ONE purpose, its id: the node key and the link, both through '
          'node_id', len(read) == 2 and all(any(a is m for m in made) for a in read),
          str([ast.unparse(a) for a in read]))
    sub = [c for c in ast.walk(tree_) if isinstance(c, ast.Call) and ast.unparse(c.func) == 'serialize_tree']
    check('...and hands each group its own node\'s id as the path (the recursion passed nothing down)',
          len(sub) == 1 and {k.arg: ast.unparse(k.value) for k in sub[0].keywords}.get('path') == 'nid + ID_SEP',
          str([ast.unparse(c) for c in sub]))
    source = open(os.path.abspath(EX.__file__), encoding='utf-8').read()
    check('one line of the exporter files a program, and it files it under the id it was handed',
          re.findall(r'programs\[[^\]]*\]\s*=', source) == ['programs[key] ='] and 'key = node_id(node.name)' in source,
          str(re.findall(r'programs\[[^\]]*\]\s*=', source)))
    check('the evaluator and the emitter look the program up by the graph id, and the emitter mangles under '
          '_code_tag alone', "node.get('id')" in inspect.getsource(NE.n_halcyon_code)
          and "node.get('id')" in inspect.getsource(GE.e_code_node) and '_code_tag' in calls(GE.e_code_node)
          and 're.sub' not in calls(GE.e_code_node), str(sorted(calls(GE.e_code_node))))


def test_code_node_non_ascii_name_reaches_the_gpu():
    """A Coded Shader's GLSL names are mangled under a tag made from the
    node's graph id, and the tag was the id with every non-WORD character
    flattened to '_' -- Python's word, which is Unicode's: `\\W` keeps the
    'ñ' of 'Señal', every Cyrillic and CJK letter, every digit of every
    script. The letter went into the pass (`_cnSeñal_main`), a GLSL
    identifier is [A-Za-z0-9_] and nothing else, and the device's
    pre-flight refused the text before the driver ("unexpected character
    'ñ'"): the CPU drew the right picture and the frame never reached the
    GPU, for nothing but one node's name. gpu/emit._code_spell spells each
    such letter as its code point ('Seu00F1al', 'u8272u5F69'). Not as one
    more '_': a name of such letters alone would be underscores alone, two
    of them one tag, and GLSL reserves every identifier holding '__'; a
    code point is letters and digits and adds no underscore. Like the
    flattening it is many-to-one (a node NAMED 'Seu00F1al'), and _code_tag
    tells clashing tags apart as it did. A tag that was plain ASCII is the
    tag it was."""
    import ast
    import importlib
    import inspect
    import itertools
    import re
    import textwrap
    from . import fakebpy
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    from ..gpu import device as DV
    from ..gpu import emit as GE
    ident = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\Z')        # what GLSL calls an identifier

    def one(name):
        """The master fed by ONE Coded Shader, the red one, named `name`."""
        mat = _code_master_tree(SN, _code_text('a', _CODE_RED))
        mat.node_tree.nodes.get('Coded Shader').name = name
        return mat

    def two(*args):
        return _code_two(SN, *args)

    def twin(mat):
        return _code_twin(*_code_exported(mat)[:2])

    def handed(mat):
        return _code_pass(*_code_exported(mat)[:2])

    def same(a, b):
        return a is not None and b is not None and bool(np.array_equal(a, b))

    def mangled(src):
        """Every name of a text that a coded shader's tag went into."""
        return sorted(set(re.findall(r'\b_cn\w+', src or '')))

    def flattened(key):
        """The whole tag as 1.92.0 spelled it."""
        return re.sub(r'\W', '_', str(key))

    # ---- the references: the same trees under names GLSL could always spell
    d, bad, gpu_one, cpu_one, why = twin(one('Coded Shader'))
    check('one Coded Shader under its default name: the deferred pass twins the CPU (the reference)',
          why is None and bad == 0 and d < 6e-3, f'{why} max {d} bad {bad}')
    d, bad, gpu_two, cpu_two, why = twin(two('Coded Shader', 'Other'))
    check('two Coded Shaders under unrelated ASCII names: the same (the second reference)',
          why is None and bad == 0 and d < 6e-3 and not same(cpu_two, cpu_one), f'{why} max {d} bad {bad}')

    # ---- the reported node: one non-ASCII letter in its name
    d, bad, gpu, cpu, why = twin(one('Señal'))
    check('a Coded Shader named \'Señal\', alone in its material: QUALIFIES for the deferred pass (it was refused: '
          '"would not compile: unexpected character \'ñ\'")', why is None, str(why))
    check('...and its GPU frame twins the CPU frame', d is not None and bad == 0 and d < 6e-3, f'max {d} bad {bad}')
    check('...both of them the frames the same node draws under its default name, bit for bit (a name is not a '
          'picture)', same(cpu, cpu_one) and same(gpu, gpu_one))
    d, bad, gpu, cpu, why = twin(two('Señal', 'Other'))
    check('\'Señal\' beside a second Coded Shader, \'Other\', summed into the master: qualifies and twins',
          why is None and bad == 0 and d < 6e-3, f'{why} max {d} bad {bad}')
    check('...on the frames the same pair draws under ASCII names, bit for bit',
          same(cpu, cpu_two) and same(gpu, gpu_two))

    # ---- no ASCII letter at all; one letter each; a name spelled like the other's tag
    for name_a, name_b, what in (
            ('Шейдер', '色彩', 'Cyrillic beside CJK, not one ASCII letter between them'),
            ('色', '彩', 'one letter each: flattened, both are \'_\''),
            ('Señal', 'Seu00F1al', 'a node NAMED as the other is spelled: one tag between them')):
        d, bad, gpu, cpu, why = twin(two(name_a, name_b))
        check(f'{name_a!r} beside {name_b!r} ({what}): qualifies and twins', why is None and bad == 0 and d < 6e-3,
              f'{why} max {d} bad {bad}')
        check('...on the reference pair\'s frames, bit for bit', same(cpu, cpu_two) and same(gpu, gpu_two))
    # a tag that is another tag plus '_' plus the start of a name: `B_k` under
    # 'Señal' and `k` under 'Señal B' would both be _cnSeu00F1al_B_k
    src_a, src_b = (_code_says('gain * B_k, 0.05, 0.05', 'float B_k = 1.0;\n'),
                    _code_says('0.05, 0.05, gain * k', 'float k = 0.5;\n'))
    d, bad, _gpu, cpu_p, why = twin(two('Señal', 'Señal B', src_a, src_b))
    check('\'Señal\' declaring B_k beside \'Señal B\' declaring k (one GLSL name between them, unless the tags are '
          'told apart): qualifies and twins', why is None and bad == 0 and d < 6e-3, f'{why} max {d} bad {bad}')
    check('...on the frame the same two shaders draw under unrelated names',
          same(cpu_p, _code_cpu(*_code_exported(two('Coded', 'Other', src_a, src_b))[:2])))

    # ---- the text the device is handed
    src, binds, why = handed(two('Señal', 'Other'))
    check('the pass of \'Señal\' beside \'Other\' is plain ASCII, and runs each shader under its own tag',
          src is not None and src.isascii() and '    _cnSeu00F1al_main();' in src and '    _cnOther_main();' in src,
          str(why))
    check('...every name a tag went into is a GLSL identifier (letters, digits, underscores), none holding the '
          'reserved \'__\'', mangled(src) == ['_cnOther_Color', '_cnOther_gain', '_cnOther_main', '_cnSeu00F1al_Color',
                                              '_cnSeu00F1al_gain', '_cnSeu00F1al_main']
          and all(ident.match(n) and '__' not in n for n in mangled(src)), str(mangled(src)))
    declared = [n for key in ('samplers', 'frame_uniforms') for n in (binds or {}).get(key) or ()]
    check('...and so is every sampler and uniform the device declares for the pass',
          all(ident.match(n) for n in declared), str(declared))
    check('...which the device\'s pre-flight -- the wall that refused it, before the driver -- lets through',
          src is not None and DV.PREFLIGHT and DV.preflight('Coded', src) is None,
          str(src is not None and DV.preflight('Coded', src)))
    src_cjk, _binds, why = handed(two('色', '彩'))
    check('\'色\' beside \'彩\': two tags with no ordinal and no underscore of their own (`_cnu8272_main`, '
          '`_cnu5F69_main`)', mangled(src_cjk) == ['_cnu5F69_Color', '_cnu5F69_gain', '_cnu5F69_main', '_cnu8272_Color',
                                                    '_cnu8272_gain', '_cnu8272_main']
          and src_cjk.isascii() and DV.preflight('Coded', src_cjk) is None, f'{why} {mangled(src_cjk)}')

    # ---- the tag as 1.92.0 spelled it: these checks can tell
    real = GE._code_spell
    GE._code_spell = flattened
    try:
        _d, _b, gpu_old, cpu_old, why_old = twin(one('Señal'))
        src_old, _binds, _why = handed(one('Señal'))
    finally:
        GE._code_spell = real
    check('the tag as 1.92.0 spelled it (the flattening alone) put the letter into the pass -- `_cnSeñal_main`, a '
          'text that is not ASCII -- and the plan QUALIFIED it', src_old is not None and not src_old.isascii()
          and '    _cnSeñal_main();' in src_old and not all(ident.match(n) for n in mangled(src_old)),
          str(mangled(src_old)))
    check('...the pre-flight refused that text by name, so no driver saw it and the whole frame shaded on the CPU',
          'would not compile' in str(DV.preflight('Coded', src_old or ''))
          and "unexpected character 'ñ'" in str(DV.preflight('Coded', src_old or '')),
          str(DV.preflight('Coded', src_old or '')))
    check('...as the simulator did: no GPU frame, and the CPU frame the right one all along', gpu_old is None
          and "unexpected character 'ñ'" in str(why_old) and same(cpu_old, cpu_one), str(why_old))

    # ---- the spelling itself
    spelled = {'Señal': 'Seu00F1al', 'Шейдер': 'u0428u0435u0439u0434u0435u0440', '色': 'u8272', '彩': 'u5F69',
               '色彩': 'u8272u5F69', 'Mi señal 2': 'Mi_seu00F1al_2', 'Group/Señal': 'Group_Seu00F1al',
               '\U0001d6fc glow': 'u1D6FC_glow', '層３': 'u5C64uFF13', 'Capa ٣': 'Capa_u0663', 'x²': 'xu00B2',
               '½': 'u00BD'}
    got = {k: GE._code_spell(k) for k in spelled}
    check('a letter or digit GLSL cannot hold (a full-width 3, an Arabic-Indic one, a superscript) is its code '
          'point -- u and four or more hex digits, beyond the BMP included -- and the rest of the name is flattened '
          'as it was', got == spelled, str(got))
    pins = {'code': 'code', 'code2': 'code2', 'x': 'x', 'Coded Shader': 'Coded_Shader',
            'Coded Shader.001': 'Coded_Shader_001', 'Group/Coded Shader': 'Group_Coded_Shader',
            'Group\\/Coded Shader': 'Group__Coded_Shader', '__wang': '__wang'}
    got = {k: GE._code_tag(GE.Emitter({}), k) for k in pins}
    check('the tags test_render and the same-name test pin are where they were', got == pins, str(got))
    alphabet = ('a', 'B', '7', '_', ' ', '.', '/', '\\', '—', 'ñ', '色')
    keys = [''.join(w) for n in (1, 2, 3, 4) for w in itertools.product(alphabet, repeat=n)]
    plain = [k for k in keys if flattened(k).isascii()]
    moved = [k for k in plain if GE._code_spell(k) != flattened(k)]
    check(f'a tag that was plain ASCII is the tag it was: all {len(plain)} of {len(keys)} names up to four characters '
          '(punctuation, both separators, an em dash) that the flattening left no letter in',
          not moved and 0 < len(plain) < len(keys), str(moved[:6]))
    check(f'...and all {len(keys)} now spell a tag of letters, digits and underscores',
          all(re.fullmatch(r'[A-Za-z0-9_]+', GE._code_spell(k)) for k in keys))
    grew = [k for k in keys if re.findall(r'_+', GE._code_spell(k)) != re.findall(r'_+', flattened(k))]
    check('...with exactly the underscores the flattening put there: no run of them is made or lengthened',
          not grew, str(grew[:6]))
    letters = ('a', 'Z', '7', 'ñ', 'Ш', '色', '\U0001d6fc')
    words = [''.join(w) for n in (1, 2, 3) for w in itertools.product(letters, repeat=n)]
    tags = [GE._code_spell(w) for w in words]
    check(f'{len(words)} names of letters and digits alone (four scripts, one beyond the BMP) spell {len(words)} tags '
          'and not one underscore (flattened to ASCII, \'色\' and \'彩\' are one tag: \'_\')',
          len(set(tags)) == len(words) and not any('_' in t for t in tags), f'{len(set(tags))} tags')

    # ---- one tag per node still: what the spelling cannot tell apart, _code_tag does
    em = GE.Emitter({})
    asked = ['Señal', 'Seu00F1al', 'Señal.001', 'Señal B', 'Señal_B', '色', '彩', '色彩', '色 彩',
             'Group/Señal', 'Group Señal']
    tags = [GE._code_tag(em, k) for k in asked]
    check('a node whose spelled id meets an earlier tag takes the ordinal, as a flattened one does; Blender\'s own '
          '.001 never needs it', tags == ['Seu00F1al', '2_Seu00F1al', 'Seu00F1al_001', '3_Seu00F1al_B', '4_Seu00F1al_B',
                                          'u8272', 'u5F69', 'u8272u5F69', '2_u8272_u5F69', 'Group_Seu00F1al',
                                          '2_Group_Seu00F1al'], str(tags))
    check('...one tag per node, asked again or not; no two can spell one GLSL name; every one in the alphabet '
          '_tags_clash is exact over', [GE._code_tag(em, k) for k in asked] == tags and len(set(tags)) == len(asked)
          and not any(GE._tags_clash(a, b) for a, b in itertools.combinations(tags, 2))
          and all(re.fullmatch(r'[A-Za-z0-9_]+', t) for t in tags), str(tags))

    # ---- every name the port hands on, a sampler's included (the device
    # declares that one by name)
    inline, uniforms, ins, outs, samplers = GE._port_code_node(
        'uniform float gain = 1.0;\nuniform sampler2D img;\nin vec3 vPosition;\nout vec4 Color;\n'
        'float lift = 0.25;\nfloat half_of(float x) { return x * 0.5; }\n'
        'void main() { Color = texture(img, vPosition.xy) * half_of(gain) + vec4(lift); }\n', GE._code_spell('色彩'))
    names = [u[2] for u in uniforms] + [i[1] for i in ins] + [o[0] for o in outs.values()] + [m for _n, m in samplers]
    check('a uniform, a varying, an out, a sampler, a global, a function and the entry point under the tag of '
          '\'色彩\': seven ASCII identifiers, in an ASCII text',
          names == ['_cnu8272u5F69_gain', '_cnu8272u5F69_vPosition', '_cnu8272u5F69_Color', '_cnu8272u5F69_img']
          and mangled(inline) == sorted(names + ['_cnu8272u5F69_half_of', '_cnu8272u5F69_lift', '_cnu8272u5F69_main'])
          and inline.isascii() and all(ident.match(n) for n in mangled(inline)), f'{names} {mangled(inline)}')

    # ---- the rule, read from the code
    def calls(f):
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        return {ast.unparse(c.func) for c in ast.walk(tree) if isinstance(c, ast.Call)}

    check('_code_tag spells through _code_spell and flattens nothing itself; the emitter mangles under _code_tag '
          'alone', '_code_spell' in calls(GE._code_tag) and 're.sub' not in calls(GE._code_tag)
          and '_code_tag' in calls(GE.e_code_node) and not {'re.sub', '_code_spell'} & calls(GE.e_code_node),
          str(sorted(calls(GE._code_tag))))


def _height_chain(tree, scale=None, tag=''):
    """The height of the group-Bump probes, in `tree`: Gradient Texture
    (QUADRATIC_SPHERE) -> Math MULTIPLY, a dome over the whole floor. The
    multiplier is 6.0, or the output socket `scale`; `tag` ends the two
    names (a second chain in one tree). Returns the Math node's output."""
    ramp = _code_plain(tree, 'Gradient Texture' + tag, 'ShaderNodeTexGradient', ins=(('NodeSocketVector', 'Vector'),),
                       outs=(('NodeSocketColor', 'Color'), ('NodeSocketFloat', 'Fac')),
                       gradient_type='QUADRATIC_SPHERE')
    steep = _code_plain(tree, 'Math' + tag, 'ShaderNodeMath', ins=(('NodeSocketFloat', 'Value'),) * 2,
                        outs=(('NodeSocketFloat', 'Value'),), operation='MULTIPLY', use_clamp=False)
    steep.inputs[1].default_value = 6.0
    tree.links.new(ramp.outputs['Fac'], steep.inputs[0])
    if scale is not None:
        tree.links.new(scale, steep.inputs[1])
    return steep.outputs['Value']


def _bump_chain(tree, scale=None, normal=None, tag=''):
    """`_height_chain` -> Bump, in `tree`: the dome bends the whole floor.
    The Bump's Normal takes the output socket `normal`; `tag` ends the three
    names. Returns the Bump."""
    height = _height_chain(tree, scale, tag)
    bump = _code_bump(tree, 'Bump' + tag)
    tree.links.new(height, bump.inputs['Height'])
    if normal is not None:
        tree.links.new(normal, bump.inputs['Normal'])
    return bump


#: the sockets a group of the probe takes (`_bump_group_tree` with inputs)
_BUMP_GROUP_INS = (('NodeSocketFloat', 'Scale'), ('NodeSocketVector', 'Normal'))


def _bump_group_tree(inputs=False, reads=True, nested=None):
    """A node group's tree around `_bump_chain`: [Group Input (Scale,
    Normal)] -> chain -> Group Output (Normal). With `inputs` the chain's
    multiplier and its Bump's Normal are the group's inputs (`reads` False:
    the Group Input is there and nothing reads it); given `nested` (another
    such tree) a group node 'Inner' stands where the chain would, handed
    both inputs: a group in a group."""
    tree = types.SimpleNamespace(name='Bump Group', nodes=_CodeNodes(), links=_CodeLinks())
    gout = _code_plain(tree, 'Group Output', 'NodeGroupOutput', ins=(('NodeSocketVector', 'Normal'),),
                       is_active_output=True)
    gin = _code_plain(tree, 'Group Input', 'NodeGroupInput', outs=_BUMP_GROUP_INS) if inputs else None
    if nested is not None:
        mid = _code_plain(tree, 'Inner', 'ShaderNodeGroup', ins=_BUMP_GROUP_INS,
                          outs=(('NodeSocketVector', 'Normal'),), node_tree=nested)
        for name in ('Scale', 'Normal'):
            tree.links.new(gin.outputs[name], mid.inputs[name])
    else:
        fed = inputs and reads
        mid = _bump_chain(tree, gin.outputs['Scale'] if fed else None, gin.outputs['Normal'] if fed else None)
    tree.links.new(mid.outputs['Normal'], gout.inputs['Normal'])
    return tree


def test_group_bump_gathers_from_a_whole_material_field():
    """A Bump node INSIDE a node group had no gradient pre-pass. The
    pre-pass exists because n_bump differences its height toward the +x /
    +y neighbours shaded in the SAME batch: once a material covers more
    than one shading batch (MIN_CHUNK, 16384 pixels) the gradients are cut
    at every batch boundary, so the height chains render to whole-material
    fields first and every batch gathers from those. Both pre-pass sites
    (core/render._bump_height_fields for the opaque frame, the per-rank
    twin in _shade_fragments_cpu for the layers) walked the material's OWN
    tree; since the path ids a group's Bump is 'Group/Bump', found no field
    and differenced its batch. The same chain drew one picture in the
    material's tree and another inside a group, on any frame large enough:
    0.35 apart on two rows at 320x240, 0.17 at 640x480, nothing at 128x96
    where no pre-pass runs. core/nodeeval.bump_heights walks every
    tree now and evaluates a group-internal chain in its group's context --
    group_evaluator, the binding n_group shades with -- and the field is
    filed under the node's path id, so two instances of one group keep two
    fields."""
    import ast
    import importlib
    import inspect
    import textwrap
    from . import fakebpy, fakedevice
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    EX = importlib.import_module('halcyon.export')
    from ..core import nodeeval as NE
    from ..gpu import shade as GSH
    big = (320, 240)                          # the floor outgrows one shading batch: the pre-pass runs

    def master():
        """_code_master_tree's material and its master, given the Normal
        socket the probe feeds."""
        mat = _code_master_tree(SN, _code_text('red', _CODE_RED))
        hal = mat.node_tree.nodes.get('Halcyon')
        hal.inputs.new('NodeSocketVector', 'Normal')
        hal.inputs.new('NodeSocketFloat', 'Bump Strength').default_value = 1.0
        return mat, mat.node_tree, hal

    def plain(tree, name, idname, value=None, outs=(('NodeSocketFloat', 'Value'),)):
        node = _code_plain(tree, name, idname, outs=outs)
        if value is not None:
            node.outputs['Value'].default_value = value
        return node

    def feeds(tree, scale, tag=''):
        """(Scale, Normal): a Value node at `scale` and the Geometry node's
        Normal, the two sockets a fed chain or group takes."""
        geo = tree.nodes.get('Geometry') or plain(tree, 'Geometry', 'ShaderNodeNewGeometry', outs=(
            ('NodeSocketVector', 'Position'), ('NodeSocketVector', 'Normal')))
        return plain(tree, 'Scale' + tag, 'ShaderNodeValue', scale).outputs['Value'], geo.outputs['Normal']

    def group(tree, name, node_tree, scale=None, normal=None):
        """A group node holding `node_tree`, its two inputs linked when given."""
        fed = scale is not None
        node = _code_plain(tree, name, 'ShaderNodeGroup', ins=_BUMP_GROUP_INS if fed else (),
                           outs=(('NodeSocketVector', 'Normal'),), node_tree=node_tree)
        if fed:
            tree.links.new(scale, node.inputs['Scale'])
            tree.links.new(normal, node.inputs['Normal'])
        return node

    def built_as(make):
        """A material whose master's Normal takes what `make(tree)` returns."""
        mat, tree, hal = master()
        tree.links.new(make(tree).outputs['Normal'], hal.inputs['Normal'])
        return mat

    # the probe's pair: the chain in the material's own tree, and inside a group
    def top():
        return built_as(_bump_chain)

    def grouped():
        return built_as(lambda tree: group(tree, 'Group', _bump_group_tree()))

    # the group's context: the multiplier and the Normal are the group's inputs
    def top_fed(scale=3.5):
        return built_as(lambda tree: _bump_chain(tree, *feeds(tree, scale)))

    def grouped_fed(scale=3.5, reads=True, nested=False):
        def make(tree):
            inner = _bump_group_tree(inputs=True, reads=reads)
            if nested:
                return group(tree, 'Outer', _bump_group_tree(inputs=True, nested=inner), *feeds(tree, scale))
            return group(tree, 'Group', inner, *feeds(tree, scale))
        return built_as(make)

    # two chains, the second bending the first's normal: at the top, and as ONE group tree instanced twice
    def top_two():
        def make(tree):
            first = _bump_chain(tree, *feeds(tree, 6.0))
            return _bump_chain(tree, feeds(tree, 2.0, '.001')[0], first.outputs['Normal'], tag='.001')
        return built_as(make)

    def grouped_two():
        def make(tree):
            inner = _bump_group_tree(inputs=True)
            first = group(tree, 'Group', inner, *feeds(tree, 6.0))
            return group(tree, 'Group.001', inner, feeds(tree, 2.0, '.001')[0], first.outputs['Normal'])
        return built_as(make)

    def frame(mat, size=big, glass=False, band=None, device='CPU'):
        """(frame, printed) of the demo floor wearing `mat`'s export. `glass`
        sets the master's Opacity to 0.6 and flags the material see-through,
        as the exporter flags such a master: its fragments leave the opaque
        pass for the layered road."""
        if glass:
            mat.node_tree.nodes.get('Halcyon').inputs['Opacity'].default_value = 0.6
        images, programs, warnings = {}, {}, []
        graph = EX.serialize_tree(mat.node_tree, images, programs, warnings)
        sc, st = _code_floor(graph, programs, size)
        sc.materials[0].has_alpha = glass
        st.render_device = device
        said = io.StringIO()
        with redirect_stdout(said):
            img = np.asarray(R.render(sc, st, band=band))
        return img, said.getvalue()

    def same(a, b):
        return bool(np.array_equal(a, b))

    def rows_off(a, b):
        """(max difference, the rows holding one)."""
        d = np.abs(a.astype(np.float64) - b.astype(np.float64)).max(axis=-1)
        return float(d.max()), sorted(set(np.nonzero(d > 0)[0].tolist()))

    # ---- the spies: every field the pre-pass builds, what it evaluates on the way, the layered road
    built, value_reads, layered, gathered = [], [], [], []
    real_fields, real_layers, real_chunked = R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked
    real_value = NE.DISPATCH['ShaderNodeValue']
    state = {'prepass': False, 'own_tree_only': False}

    def spy_fields(*args, **kw):
        state['prepass'] = True
        try:
            out = real_fields(*args, **kw)
        finally:
            state['prepass'] = False
        if state['own_tree_only']:            # the 1.92.0 pre-pass: no field for a node below the material's tree
            out = {key: field for key, field in out.items() if EX.ID_SEP not in key[1]}
        built.append(out)
        return out

    def spy_value(ev, node):
        if state['prepass']:
            value_reads.append(node.get('id'))
        return real_value(ev, node)

    def spy_layers(job, tri, *args, **kw):
        layered.append(int(tri.size))
        return real_layers(job, tri, *args, **kw)

    def spy_chunked(job, *args, **kw):
        gathered.append(sorted(key[1] for key in job.bump_fields))
        return real_chunked(job, *args, **kw)

    def keys():
        """The node ids of each pre-pass run since the last reset."""
        return [sorted(key[1] for key in out) for out in built]

    def reset():
        for log in (built, value_reads, layered, gathered):
            del log[:]

    def shot(mat, **kw):
        """frame()'s picture, with the spies' logs of that frame alone."""
        reset()
        return frame(mat, **kw)[0]

    R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked = spy_fields, spy_layers, spy_chunked
    NE.DISPATCH['ShaderNodeValue'] = spy_value
    keep_chunks = R.MIN_CHUNK, R.MAX_CHUNK
    try:
        # ---- the reported pair, on a frame whose pre-pass runs
        frame_top = shot(top())
        check('the probe\'s chain in the material\'s own tree at 320x240: the pre-pass runs and builds its Bump\'s '
              'field (the reference)', keys() == [['Bump']], str(keys()))
        frame_grp = shot(grouped())
        check('the same chain inside a group: the pre-pass RUNS for it too, the field filed under the node\'s path '
              'id (it built nothing, and the group\'s Bump differenced its own batch)', keys() == [['Group/Bump']],
              str(keys()))
        check('...and the frame is the top-level frame, bit for bit (0.35 off on two rows)', same(frame_grp, frame_top),
              str(rows_off(frame_grp, frame_top)))
        R.MIN_CHUNK = R.MAX_CHUNK = 1 << 30
        whole = shot(top())
        whole_keys = keys()
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('both are the frame of the material shaded in ONE batch -- no pre-pass at all, n_bump differencing '
              'the whole floor itself', whole_keys == [] and same(whole, frame_top) and same(whole, frame_grp),
              f'{whole_keys} {rows_off(whole, frame_grp)}')
        state['own_tree_only'] = True
        cut = shot(grouped())
        state['own_tree_only'] = False
        off, rows = rows_off(cut, frame_top)
        check('these frames can tell: with the group\'s field withheld (the 1.92.0 pre-pass, the material\'s own '
              'tree only) the group frame is cut along the batch boundary -- a row or two, more than 0.1 off',
              keys() == [[]] and off > 0.1 and 1 <= len(rows) <= 4, f'{keys()} {off} {rows}')
        small_top, small_grp = shot(top(), size=(128, 96)), shot(grouped(), size=(128, 96))
        check('at 128x96 the floor fits one batch: no pre-pass runs, and the two frames agree as they always did',
              keys() == [] and same(small_grp, small_top), f'{keys()} {rows_off(small_grp, small_top)}')
        large_top, large_grp = shot(top(), size=(640, 480)), shot(grouped(), size=(640, 480))
        check('at 640x480 (the floor in several batches, 0.17 off): bit for bit',
              keys() == [['Group/Bump']] and same(large_grp, large_top), f'{keys()} {rows_off(large_grp, large_top)}')

        # ---- the group's context: a height that reads the group's inputs
        fed_top = shot(top_fed())
        fed_grp = shot(grouped_fed())
        fed_reads = list(value_reads)
        check('a chain that reads its group\'s inputs (Scale from a Value node, Normal from Geometry): the field is '
              'evaluated with them bound, as n_group binds them -- the frame of the same chain at the top level',
              keys() == [['Group/Bump']] and same(fed_grp, fed_top), f'{keys()} {rows_off(fed_grp, fed_top)}')
        check('...which is another picture than the 6.0 chain\'s: the height really is the group input\'s',
              rows_off(fed_top, frame_top)[0] > 0.05, str(rows_off(fed_top, frame_top)[0]))
        unread = shot(grouped_fed(reads=False))
        check('a chain that reads NO group input: the pre-pass leaves what feeds the group alone (the Value at its '
              'Scale is not evaluated there), where the fed chain\'s pre-pass binds it',
              'Scale' not in value_reads and 'Scale' in fed_reads and keys() == [['Group/Bump']]
              and same(unread, frame_top), f'{value_reads} {fed_reads} {rows_off(unread, frame_top)}')
        two_top = shot(top_two())
        two_grp = shot(grouped_two())
        fields = built[-1] if built else {}
        gx_a, gx_b = (fields.get((0, nid), (np.zeros(1),))[0] for nid in ('Group/Bump', 'Group.001/Bump'))
        check('ONE group instanced twice at two scales: two fields, each under its own instance\'s path',
              keys() == [['Group.001/Bump', 'Group/Bump']] and gx_a.shape == gx_b.shape and bool(gx_b.any())
              and float(np.abs(gx_a - 3.0 * gx_b).max()) < 1e-5 and float(np.abs(gx_a - gx_b).max()) > 1e-3,
              f'{keys()} {float(np.abs(gx_a).max())} {float(np.abs(gx_b).max())}')
        check('...and the frame is the frame of the two chains at the top level, bit for bit',
              same(two_grp, two_top), str(rows_off(two_grp, two_top)))
        nested = shot(grouped_fed(nested=True))
        check('a group in a group, the Scale handed down two levels: the field is filed under the whole path and '
              'the frame is the top-level chain\'s, bit for bit',
              keys() == [['Outer/Inner/Bump']] and same(nested, fed_top), f'{keys()} {rows_off(nested, fed_top)}')

        # ---- the layered road: the same floor, see-through
        glass_top = shot(top(), glass=True)
        check('the floor flagged see-through leaves the opaque pass for the layered road, whose per-rank fields '
              'the top-level Bump gathers from (the reference)',
              len(layered) == 1 and keys() == [] and ['Bump'] in gathered and rows_off(glass_top, frame_top)[0] > 0.1,
              f'{layered} {keys()} {gathered}')
        glass_grp = shot(grouped(), glass=True)
        check('the group\'s Bump on the layered road: a field per rank under its path id, and the top-level frame '
              'bit for bit (no field at all: one mixed batch per chunk, 0.21 off)',
              len(layered) == 1 and ['Group/Bump'] in gathered and same(glass_grp, glass_top),
              f'{layered} {gathered} {rows_off(glass_grp, glass_top)}')
        R.MAX_CHUNK = 20000                   # that road evaluates its heights MAX_CHUNK fragments at a time
        glass_two = shot(grouped(), glass=True)
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('...and with the layer\'s heights evaluated in two chunks (MAX_CHUNK lowered under the floor\'s '
              'fragment count): the same frame, bit for bit',
              layered and 20000 < layered[0] <= 40000 and same(glass_two, glass_grp),
              f'{layered} {rows_off(glass_two, glass_grp)}')

        # ---- bands: the fields come from the G-buffer's full coverage (job.bump_field_source)
        reset()
        height = big[1]
        bands = [(0, height // 3), (height // 3, height // 2 + 7), (height // 2 + 7, height)]
        joined = np.concatenate([frame(grouped(), band=band)[0] for band in bands], axis=0)
        check('three bands of the group frame, joined: each band builds the group Bump\'s whole-frame field, and '
              'the rows are the whole frame\'s, bit for bit (0.53 off)',
              keys() == [['Group/Bump']] * 3 and same(joined, frame_grp), f'{keys()} {rows_off(joined, frame_grp)}')

        # ---- the GPU device: a group has no emitter, so the CPU shades the frame -- pre-passed
        reset()
        R._GBUF_CACHE.clear()
        GSH._PLAN_CACHE.clear()
        with fakedevice.installed():
            on_gpu, said = frame(grouped(), device='GPU')
        R._GBUF_CACHE.clear()
        GSH._PLAN_CACHE.clear()
        check('on the GPU device the material is refused by name (a node group has no emitter) and the CPU shades '
              'the frame: the same pre-passed frame, bit for bit',
              'no GLSL emitter for ShaderNodeGroup' in said and keys() == [['Group/Bump']] and same(on_gpu, frame_grp),
              f'{keys()} {rows_off(on_gpu, frame_grp)} {said[-300:]}')
    finally:
        R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked = real_fields, real_layers, real_chunked
        NE.DISPATCH['ShaderNodeValue'] = real_value
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks

    # ---- the rule, read from the code itself
    def calls(f):
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        return {ast.unparse(c.func) for c in ast.walk(tree) if isinstance(c, ast.Call)}

    check('both pre-pass sites take their heights from ONE walk (bump_heights), and the layered road finds its '
          'Bump materials at any depth (has_bump)',
          'bump_heights' in calls(R._bump_height_fields) and 'bump_heights' in calls(R._shade_fragments_cpu)
          and 'has_bump' in calls(R._bump_height_fields) and 'has_bump' in calls(R._bump_materials_of),
          str(sorted(calls(R._bump_materials_of))))
    check('the shading pass and the pre-pass bind a group through ONE function (group_evaluator), the only place '
          'a group\'s inputs are bound',
          'group_evaluator' in calls(NE.n_group) and 'group_evaluator' in calls(NE.bump_heights)
          and inspect.getsource(NE).count('.group_inputs = ') == 1
          and '.group_inputs = ' in inspect.getsource(NE.group_evaluator))


#: the three sockets a master's bump rides, behind _MASTER_SOCKETS in the
#: node's own order (nodes/shader_nodes.SOCKETS)
_MASTER_BUMP_SOCKETS = (('NodeSocketVector', 'Normal', None), ('NodeSocketFloat', 'Bump Strength', 1.0),
                        ('NodeSocketFloat', 'Bump Height', 0.5))

#: what a master of the probe can be fed, and what a group around one
#: takes through its interface: name -> socket type
_MASTER_FEEDS = {'Scale': 'NodeSocketFloat', 'Normal': 'NodeSocketVector', 'Strength': 'NodeSocketFloat',
                 'Height': 'NodeSocketFloat'}


def _bump_master(tree, feeds=None, linked=True, strength=1.0, opacity=1.0, name='Halcyon'):
    """A master in `tree` (at _MASTER_SOCKETS' values) whose Bump Height is
    LINKED: to feeds['Height'], or to a `_height_chain` of its own whose
    multiplier is feeds['Scale']. `feeds` maps those names to output sockets
    of `tree`; 'Normal' feeds the master's Normal and 'Strength' its Bump
    Strength, which reads `strength` unlinked. Not `linked`: no height at
    all, the Bump Height socket at its 0.5."""
    feeds = feeds or {}
    hal = _code_plain(tree, name, 'HALCYON_ShaderNode', outs=(('NodeSocketShader', 'Surface'),), model='LAMBERT',
                      toon_steps=2)
    for stype, sname, value in _MASTER_SOCKETS + _MASTER_BUMP_SOCKETS:
        sock = hal.inputs.new(stype, sname)
        if value is not None:
            sock.default_value = value
    hal.inputs['Bump Strength'].default_value, hal.inputs['Opacity'].default_value = strength, opacity
    if linked:
        height = feeds['Height'] if 'Height' in feeds else _height_chain(tree, feeds.get('Scale'))
        tree.links.new(height, hal.inputs['Bump Height'])
    for fed, sname in (('Normal', 'Normal'), ('Strength', 'Bump Strength')):
        if fed in feeds:
            tree.links.new(feeds[fed], hal.inputs[sname])
    return hal


def _master_group_node(tree, name, node_tree, feeds=None):
    """A group node in `tree` holding `node_tree`: Surface out, and one
    input per name in `feeds`, linked to that output socket of `tree`."""
    feeds = feeds or {}
    node = _code_plain(tree, name, 'ShaderNodeGroup', ins=tuple((_MASTER_FEEDS[fed], fed) for fed in feeds),
                       outs=(('NodeSocketShader', 'Surface'),), node_tree=node_tree)
    for fed, sock in feeds.items():
        tree.links.new(sock, node.inputs[fed])
    return node


def _master_group_tree(reads=(), nested=None, **master):
    """A node group's tree around `_bump_master`: [Group Input] -> master ->
    Group Output (Surface). `reads` names the group's inputs, each handed to
    the master as its feed of that name (`master`: `_bump_master`'s other
    arguments); given `nested` (another such tree, taking the same inputs)
    a group node 'Inner' stands where the master would: a group in a
    group."""
    tree = types.SimpleNamespace(name='Master Group', nodes=_CodeNodes(), links=_CodeLinks())
    gout = _code_plain(tree, 'Group Output', 'NodeGroupOutput', ins=(('NodeSocketShader', 'Surface'),),
                       is_active_output=True)
    gin = _code_plain(tree, 'Group Input', 'NodeGroupInput',
                      outs=tuple((_MASTER_FEEDS[fed], fed) for fed in reads)) if reads else None
    feeds = {fed: gin.outputs[fed] for fed in reads}
    mid = _master_group_node(tree, 'Inner', nested, feeds) if nested is not None \
        else _bump_master(tree, feeds, **master)
    tree.links.new(mid.outputs['Surface'], gout.inputs['Surface'])
    return tree


def test_master_bump_height_inside_a_group_is_a_bump_of_that_group():
    """A master shader INSIDE a node group ignored its linked Bump Height:
    the surface drew with no bump at all. The socket is sugar -- nothing
    shades from it; core/nodeeval.desugar_master_bump rewrites it, at the
    top of every render, into a real Bump node the master's Normal then
    reads -- and the rewrite walked graph['nodes'], the material's OWN tree.
    A group node carries its tree under 'group', which it never entered, so
    in there the link was read by nothing: the same master with the same
    height drew 0.89 apart over 4435 pixels of a 128x96 floor in the
    material's tree and inside a group, the group frame being, bit for bit,
    the frame of the master with nothing linked. The rewrite walks every
    tree now, to any depth. The synthesized Bump goes into the tree its
    master sits in -- the one that holds the nodes its links name, and the
    one the group's evaluator shades -- under that tree's path
    (nodeeval.synth_bump_id: 'Group/__bump_Halcyon', the id the exporter
    would give a node of that name there), so two instances of one group
    and a like-named master of another tree keep a Bump and a pre-pass
    field each, and on a frame large enough to pre-pass the new Bump
    gathers from a whole-material field like any other."""
    import ast
    import copy
    import importlib
    import inspect
    import textwrap
    from . import fakebpy, fakedevice
    fakebpy.install()
    EX = importlib.import_module('halcyon.export')
    from ..core import nodeeval as NE
    from ..gpu import shade as GSH
    small, big = (128, 96), (320, 240)        # the floor in one shading batch; outgrowing one: the pre-pass runs
    synth = 'Group/__bump_Halcyon'

    def value(tree, name, v):
        node = _code_plain(tree, name, 'ShaderNodeValue', outs=(('NodeSocketFloat', 'Value'),))
        node.outputs['Value'].default_value = v
        return node.outputs['Value']

    def fed(scale=None, strength=None, normal=False, height=False, tag=''):
        """What feeds a master, or the group around one, from the nodes of
        the material's own tree: a Value at the height's Scale, a Value at
        the Bump Strength, a real Bump (a shallower dome) for the master's
        own Normal chain, the height chain itself."""
        def make(tree):
            feeds = {}
            if scale is not None:
                feeds['Scale'] = value(tree, 'Scale' + tag, scale)
            if normal:
                feeds['Normal'] = _bump_chain(tree, value(tree, 'Under' + tag, 2.0), tag='.001' + tag).outputs['Normal']
            if strength is not None:
                feeds['Strength'] = value(tree, 'Strength' + tag, strength)
            if height:
                feeds['Height'] = _height_chain(tree, tag='.002' + tag)
            return feeds
        return make

    def material(make):
        """A material whose Material Output takes the Surface of what
        `make(tree)` returns."""
        tree = types.SimpleNamespace(name='Floor', nodes=_CodeNodes(), links=_CodeLinks())
        out = _code_plain(tree, 'Material Output', 'ShaderNodeOutputMaterial', ins=(('NodeSocketShader', 'Surface'),))
        tree.links.new(make(tree).outputs['Surface'], out.inputs['Surface'])
        return types.SimpleNamespace(name='Floor', use_nodes=True, node_tree=tree)

    # the reported pair: the master in the material's own tree, and inside a group
    def top(feeds=None, **master):
        return material(lambda tree: _bump_master(tree, feeds(tree) if feeds else None, **master))

    def grouped(feeds=None, nested=False, **master):
        def make(tree):
            outer = feeds(tree) if feeds else {}
            inner = _master_group_tree(tuple(outer), **master)
            if nested:
                return _master_group_node(tree, 'Outer', _master_group_tree(tuple(outer), nested=inner), outer)
            return _master_group_node(tree, 'Group', inner, outer)
        return material(make)

    def wired_by_hand():
        """The rewrite, done by hand in the node editor: the height chain
        into a real Bump node of the GROUP's tree (Strength 1, Distance 1),
        that Bump into the master's Normal, the Bump Height left alone."""
        def make(tree):
            inner = _master_group_tree(linked=False)
            inner.links.new(_bump_chain(inner).outputs['Normal'], inner.nodes.get('Halcyon').inputs['Normal'])
            return _master_group_node(tree, 'Group', inner)
        return material(make)

    def twice(wired):
        """ONE group tree instanced twice, at Scale 6.0 and at 2.0; the
        Material Output takes the instance `wired`."""
        def make(tree):
            inner = _master_group_tree(('Scale',))
            return {name: _master_group_node(tree, name, inner, fed(scale, tag=tag)(tree))
                    for name, scale, tag in (('Group', 6.0, ''), ('Group.001', 2.0, '.001'))}[wired]
        return material(make)

    def both(wired):
        """A master 'Halcyon' in the material's own tree (Scale 6.0) and a
        group holding a master of the SAME name (Scale 2.0); the Material
        Output takes `wired`."""
        def make(tree):
            return {'Halcyon': _bump_master(tree, fed(6.0)(tree)),
                    'Group': _master_group_node(tree, 'Group', _master_group_tree(('Scale',)),
                                                fed(2.0, tag='.001')(tree))}[wired]
        return material(make)

    def exported(mat):
        return _code_exported(mat)[0]

    last = {}

    def frame(mat, size=big, glass=False, band=None, device='CPU'):
        """(frame, printed) of the demo floor wearing `mat`'s export; the
        scene and settings stay in `last`. `glass` flags the material
        see-through, as the exporter flags a master whose Opacity is under
        1: its fragments leave the opaque pass for the layered road."""
        graph, programs, _warnings = _code_exported(mat)
        sc, st = _code_floor(graph, programs, size)
        sc.materials[0].has_alpha = glass
        st.render_device = device
        last['scene'], last['settings'] = sc, st
        said = io.StringIO()
        with redirect_stdout(said):
            img = np.asarray(R.render(sc, st, band=band))
        return img, said.getvalue()

    def same(a, b):
        return bool(np.array_equal(a, b))

    def off(a, b):
        """(max difference, the pixels holding one, the rows holding one)."""
        d = np.abs(a.astype(np.float64) - b.astype(np.float64)).max(axis=-1)
        return float(d.max()), int((d > 0).sum()), sorted(set(np.nonzero(d > 0)[0].tolist()))

    def sock(node, name):
        return next(s for s in node['inputs'] if s['name'] == name)

    def bumps(graph):
        """The id of every Bump node of the graph, tree by tree, each read
        off the node AND the key it is filed under."""
        out = []
        for nid, node in graph['nodes'].items():
            if node['bl_idname'] == 'ShaderNodeBump':
                out.append(nid if node['id'] == nid else f'{nid} holds {node["id"]}')
            if node.get('group'):
                out += bumps(node['group'])
        return sorted(out)

    def whole(graph):
        """Every tree hangs together: a node sits under its own id and every
        link names a node of THAT tree."""
        return all(nid == node['id'] and all(not s['link'] or s['link'][0] in graph['nodes'] for s in node['inputs'])
                   and (not node.get('group') or whole(node['group'])) for nid, node in graph['nodes'].items())

    def inner_of(graph, *path):
        """The nodes of the tree behind the group nodes `path` names."""
        nodes, nid = graph['nodes'], ''
        for step in path:
            nid = EX.node_id(step, nid + EX.ID_SEP if nid else '')
            nodes = nodes[nid]['group']['nodes']
        return nodes

    # ---- the spies: every field the pre-pass builds, the layered road, what each shading batch can gather from
    built, layered, gathered = [], [], []
    real_fields, real_layers, real_chunked = R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked
    state = {'own_tree_only': False}

    def spy_fields(*args, **kw):
        out = real_fields(*args, **kw)
        if state['own_tree_only']:            # no field for a node below the material's tree
            out = {key: field for key, field in out.items() if EX.ID_SEP not in key[1]}
        built.append(out)
        return out

    def spy_layers(job, tri, *args, **kw):
        layered.append(int(tri.size))
        return real_layers(job, tri, *args, **kw)

    def spy_chunked(job, *args, **kw):
        gathered.append(sorted(key[1] for key in job.bump_fields))
        return real_chunked(job, *args, **kw)

    def keys():
        """The node ids of each pre-pass run since the last reset."""
        return [sorted(key[1] for key in out) for out in built]

    def reset():
        for log in (built, layered, gathered):
            del log[:]

    def shot(mat, **kw):
        """frame()'s picture, with the spies' logs of that frame alone."""
        reset()
        return frame(mat, **kw)[0]

    R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked = spy_fields, spy_layers, spy_chunked
    keep_chunks = R.MIN_CHUNK, R.MAX_CHUNK
    try:
        # ---- the reported pair at 128x96: no pre-pass at that size, the height is simply read or not
        flat_top, small_top = shot(top(linked=False), size=small), shot(top(), size=small)
        seen, pixels, _rows = off(small_top, flat_top)
        check('the master in the material\'s own tree at 128x96: its linked Bump Height bends the floor -- more than '
              '0.5 off the unlinked frame over thousands of pixels, with no pre-pass at that size (the reference)',
              seen > 0.5 and pixels > 3000 and keys() == [], f'{seen} {pixels} {keys()}')
        flat_grp, small_grp = shot(grouped(linked=False), size=small), shot(grouped(), size=small)
        graph = last['scene'].materials[0].graph
        check('the same master inside a group: the frame is the top-level frame, bit for bit (0.89 off over 4435 '
              'pixels: the height was read by nothing)', same(small_grp, small_top), str(off(small_grp, small_top)[:2]))
        check('...so linked and unlinked are two pictures inside the group as well (they were ONE, bit for bit), and '
              'the unlinked pair still agrees', off(small_grp, flat_grp)[0] > 0.5 and same(flat_grp, flat_top),
              f'{off(small_grp, flat_grp)[:2]} {off(flat_grp, flat_top)[:2]}')
        nodes = inner_of(graph, 'Group')
        bump, hal = nodes.get(synth, {'inputs': []}), nodes['Group/Halcyon']
        links = {name: next((s['link'] for s in bump['inputs'] if s['name'] == name), 'no socket')
                 for name in ('Strength', 'Height', 'Normal')}
        check('the rewrite, read off the graph that frame was shaded from: ONE Bump node, in the GROUP\'s tree under '
              'that tree\'s path (Group/__bump_Halcyon) and nothing new in the material\'s own; its Height is the '
              'chain\'s Math node, the master\'s Normal reads it and the Bump Height link is consumed',
              bumps(graph) == [synth] and sorted(graph['nodes']) == ['Group', 'Material Output'] and whole(graph)
              and links == {'Strength': None, 'Height': ['Group/Math', 0], 'Normal': None}
              and sock(hal, 'Normal')['link'] == [synth, 0] and sock(hal, 'Bump Height')['link'] is None,
              f'{bumps(graph)} {sorted(graph["nodes"])} {links}')
        check('...and a master with nothing linked grows no Bump node, in either tree',
              bumps(NE.desugar_master_bump(exported(grouped(linked=False)))) == []
              and bumps(NE.desugar_master_bump(exported(top(linked=False)))) == []
              and bumps(NE.desugar_master_bump(exported(top()))) == ['__bump_Halcyon'],
              str(bumps(NE.desugar_master_bump(exported(grouped(linked=False))))))

        # ---- a frame whose pre-pass runs: the synthesized Bump gathers from a whole-material field
        frame_top = shot(top())
        check('the master in the material\'s own tree at 320x240: the pre-pass runs and builds the field of its '
              'synthesized Bump (the reference)', keys() == [['__bump_Halcyon']], str(keys()))
        frame_grp = shot(grouped())
        check('the master inside a group at 320x240: the pre-pass runs for ITS synthesized Bump, the field filed '
              'under the node\'s path id', keys() == [[synth]], str(keys()))
        check('...and the frame is the top-level frame, bit for bit', same(frame_grp, frame_top),
              str(off(frame_grp, frame_top)))
        R.MIN_CHUNK = R.MAX_CHUNK = 1 << 30
        whole_grp = shot(grouped())
        whole_keys = keys()
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('both are the frame of the group material shaded in ONE batch -- no pre-pass at all, the synthesized '
              'Bump differencing the whole floor itself', whole_keys == [] and same(whole_grp, frame_grp),
              f'{whole_keys} {off(whole_grp, frame_grp)}')
        state['own_tree_only'] = True
        cut = shot(grouped())
        state['own_tree_only'] = False
        seen, _pixels, rows = off(cut, frame_top)
        check('these frames can tell: with the group\'s field withheld the synthesized Bump differences its own '
              'batch and the frame is cut along the batch boundary -- a row or two, more than 0.1 off',
              keys() == [[]] and seen > 0.1 and 1 <= len(rows) <= 4, f'{keys()} {seen} {rows}')
        large_top, large_grp = shot(top(), size=(640, 480)), shot(grouped(), size=(640, 480))
        check('at 640x480 (the floor in several batches): the field again, and bit for bit',
              keys() == [[synth]] and same(large_grp, large_top), f'{keys()} {off(large_grp, large_top)}')
        by_hand = shot(wired_by_hand())
        check('the socket is sugar for exactly this: the height wired BY HAND into a real Bump node of the group\'s '
              'tree, and that into the master\'s Normal, is the same frame bit for bit (its field under Group/Bump)',
              keys() == [['Group/Bump']] and same(by_hand, frame_grp), f'{keys()} {off(by_hand, frame_grp)}')

        # ---- each input of the synthesized node, one at a time (128x96) and together (320x240)
        alone = {'the height\'s Scale': dict(scale=3.5), 'the master\'s Bump Strength': dict(strength=0.4),
                 'the master\'s own Normal chain': dict(normal=True)}
        told = {}
        for what, kw in alone.items():
            in_top, in_grp = shot(top(fed(**kw)), size=small), shot(grouped(fed(**kw)), size=small)
            told[what] = (same(in_grp, in_top), off(in_top, small_top)[0])
        check('a group that takes ONE thing through its interface -- the Scale of the height, the Bump Strength, the '
              'Normal the bump bends -- draws the frame of the master fed the same at the top level, bit for bit, '
              'and each is another picture than the plain pair\'s (the synthesized node reads that input)',
              all(ok and seen > 0.02 for ok, seen in told.values()), str(told))
        handed = shot(grouped(fed(height=True)), size=small)
        check('the HEIGHT itself handed in through the interface (the chain outside, the master\'s Bump Height on '
              'the Group Input): the plain pair\'s frame, bit for bit', same(handed, small_top),
              str(off(handed, small_top)[:2]))
        dialled = shot(grouped(strength=0.4), size=small)
        check('an unlinked Bump Strength of 0.4 on the group\'s master is the synthesized node\'s Strength: the frame '
              'of the same master at the top level, and of the Strength linked to a Value at 0.4',
              same(dialled, shot(top(strength=0.4), size=small))
              and same(dialled, shot(top(fed(strength=0.4)), size=small)), str(off(dialled, small_top)[:2]))
        every = dict(scale=3.5, strength=0.6, normal=True)
        fed_top = shot(top(fed(**every)))
        top_keys = keys()
        fed_grp = shot(grouped(fed(**every)))
        check('all three at once on a frame that pre-passes: the field of the synthesized Bump is evaluated with the '
              'group\'s inputs bound, beside the field of the real Bump under it -- the top-level frame, bit for bit',
              top_keys == [['Bump.001', '__bump_Halcyon']] and keys() == [['Bump.001', synth]]
              and same(fed_grp, fed_top) and off(fed_top, frame_top)[0] > 0.05,
              f'{top_keys} {keys()} {off(fed_grp, fed_top)} {off(fed_top, frame_top)[0]}')

        # ---- an id per tree and per instance
        at_6, at_2 = shot(top(fed(6.0))), shot(top(fed(2.0)))
        check('the 6.0 and the 2.0 height are two pictures at the top level (the references of the next three)',
              off(at_6, at_2)[0] > 0.05 and same(at_6, frame_top), str(off(at_6, at_2)[0]))
        first, second = shot(twice('Group')), shot(twice('Group.001'))
        fields = built[-1] if built else {}
        gx_a, gx_b = (fields.get((0, nid), (np.zeros(1),))[0] for nid in (synth, 'Group.001/__bump_Halcyon'))
        check('ONE group instanced twice at two Scales: two synthesized Bumps and two fields, each under its own '
              'instance\'s path, one three times the other',
              keys() == [['Group.001/__bump_Halcyon', synth]] and gx_a.shape == gx_b.shape and bool(gx_b.any())
              and float(np.abs(gx_a - 3.0 * gx_b).max()) < 1e-5 and float(np.abs(gx_a - gx_b).max()) > 1e-3,
              f'{keys()} {float(np.abs(gx_a).max())} {float(np.abs(gx_b).max())}')
        check('...and each instance wired to the output draws ITS height: the top-level frames at 6.0 and at 2.0, '
              'bit for bit', same(first, at_6) and same(second, at_2), f'{off(first, at_6)} {off(second, at_2)}')
        own, held = shot(both('Halcyon')), shot(both('Group'))
        check('a master named Halcyon in the material\'s tree AND one inside a group, both bumped: two Bumps, two '
              'fields (__bump_Halcyon and Group/__bump_Halcyon), and each wired to the output draws its own height',
              keys() == [[synth, '__bump_Halcyon']] and same(own, at_6) and same(held, at_2),
              f'{keys()} {off(own, at_6)} {off(held, at_2)}')
        nested = shot(grouped(fed(**every), nested=True))
        check('a group in a group, the three inputs handed down two levels: the Bump is synthesized in the INNER '
              'tree under the whole path, and the frame is the top-level frame, bit for bit',
              keys() == [['Bump.001', 'Outer/Inner/__bump_Halcyon']] and same(nested, fed_top)
              and bumps(last['scene'].materials[0].graph) == ['Bump.001', 'Outer/Inner/__bump_Halcyon']
              and whole(last['scene'].materials[0].graph), f'{keys()} {off(nested, fed_top)}')

        # ---- the rewrite runs at the top of every render: idempotent
        graph = NE.desugar_master_bump(exported(grouped(fed(**every), nested=True)))
        once = copy.deepcopy(graph)
        for _again in range(3):
            NE.desugar_master_bump(graph)
        check('the rewrite is idempotent in a group\'s tree as in the material\'s: three more passes leave the graph '
              'exactly as the first left it', repr(graph) == repr(once) and whole(graph)
              and bumps(graph) == ['Bump.001', 'Outer/Inner/__bump_Halcyon'], str(bumps(graph)))
        reset()
        fresh = frame(grouped())[0]
        sc, st = last['scene'], last['settings']
        with redirect_stdout(io.StringIO()):
            again = np.asarray(R.render(sc, st))
            third = np.asarray(R.render(sc, st))
        check('...and so is the picture: the SAME scene rendered a second and a third time (its graph already '
              'rewritten) builds the one field each time and draws the first frame, bit for bit',
              keys() == [[synth]] * 3 and same(fresh, frame_grp) and same(again, fresh) and same(third, fresh)
              and bumps(sc.materials[0].graph) == [synth], f'{keys()} {bumps(sc.materials[0].graph)}')

        # ---- the layered road: the same floor, see-through
        glass_top = shot(top(opacity=0.6), glass=True)
        check('the floor flagged see-through leaves the opaque pass for the layered road, whose per-rank fields the '
              'top-level master\'s Bump gathers from (the reference)',
              len(layered) == 1 and keys() == [] and ['__bump_Halcyon'] in gathered
              and off(glass_top, frame_top)[0] > 0.1, f'{layered} {keys()} {gathered}')
        glass_grp = shot(grouped(opacity=0.6), glass=True)
        check('the group master\'s Bump on the layered road: a field per rank under its path id, and the top-level '
              'frame bit for bit', len(layered) == 1 and [synth] in gathered and same(glass_grp, glass_top),
              f'{layered} {gathered} {off(glass_grp, glass_top)}')

        # ---- bands: the fields come from the G-buffer's full coverage (job.bump_field_source)
        reset()
        height = big[1]
        bands = [(0, height // 3), (height // 3, height // 2 + 7), (height // 2 + 7, height)]
        joined = np.concatenate([frame(grouped(), band=band)[0] for band in bands], axis=0)
        check('three bands of the group frame, joined: each band builds the synthesized Bump\'s whole-frame field, '
              'and the rows are the whole frame\'s, bit for bit',
              keys() == [[synth]] * 3 and same(joined, frame_grp), f'{keys()} {off(joined, frame_grp)}')

        # ---- the GPU device: nothing emits a group's tree, so the CPU shades the frame -- bumped and pre-passed
        def refusal(mat):
            """(frame, the plan's refusal lines) on the GPU device, over the
            stand-in driver, from empty caches."""
            R._GBUF_CACHE.clear()
            GSH._PLAN_CACHE.clear()
            with fakedevice.installed():
                img, said = frame(mat, device='GPU')
            R._GBUF_CACHE.clear()
            GSH._PLAN_CACHE.clear()
            return img, [line for line in said.splitlines() if 'shading on the CPU' in line]

        reset()
        on_gpu, said = refusal(grouped())
        gpu_keys = keys()
        said_hand, said_flat = refusal(wired_by_hand())[1], refusal(grouped(linked=False))[1]
        check('on the GPU device the material is refused by name and the CPU shades the frame: the same bumped, '
              'pre-passed frame, bit for bit', len(said) == 1 and gpu_keys == [[synth]] and same(on_gpu, frame_grp),
              f'{gpu_keys} {off(on_gpu, frame_grp)} {said}')
        check('...the name being the one the Bump wired by hand always got (a normal bent below the material\'s own '
              'tree); the master with nothing linked keeps the group\'s own refusal',
              said == said_hand and 'bends the shading normal outside' in ''.join(said)
              and len(said_flat) == 1 and 'no GLSL emitter for ShaderNodeGroup' in said_flat[0],
              f'{said} {said_hand} {said_flat}')
    finally:
        R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked = real_fields, real_layers, real_chunked
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks

    # ---- every master the sugar is drawn on, and the id, read from the graph alone
    masters = ('HALCYON_ShaderNode', 'HALCYON_BIMaterialNode', 'HALCYON_MaxStandardNode', 'HALCYON_MaxRaytraceNode',
               'HALCYON_ConsoleShaderNode')
    strengths = {}
    for kind in masters + ('ShaderNodeBsdfPrincipled',):
        graph = exported(grouped(strength=0.4))
        node = inner_of(graph, 'Group')['Group/Halcyon']
        node['bl_idname'], node['props'] = kind, dict(node['props'], bump_amount=60)
        made = inner_of(NE.desugar_master_bump(graph), 'Group').get(synth)
        strengths[kind] = made and sock(made, 'Strength')['default']
    check('each of the five masters that draw the socket is rewritten inside a group (the two 3ds Max nodes with '
          'their Bump Amount spinner for a strength: 60 of 30 is 2.0), and a node of any other type is left alone',
          strengths == {**dict.fromkeys(masters, 0.4), 'HALCYON_MaxStandardNode': 2.0,
                        'HALCYON_MaxRaytraceNode': 2.0, 'ShaderNodeBsdfPrincipled': None}, str(strengths))
    names = ('Halcyon', 'Halcyon.001', 'a/b', '/', 'a\\', '\\/b', 'Group/Halcyon', '__bump_Halcyon')
    paths = [''] + [EX.node_id(inner, EX.node_id(outer) + EX.ID_SEP if outer else '') + EX.ID_SEP
                    for outer, inner in (('', 'Group'), ('', 'a/b'), ('Outer', 'Inner'), ('a\\', '/'))]
    spelt = {(path, name): NE.synth_bump_id(EX.node_id(name, path), path) for path in paths for name in names}
    check(f'the synthesized id is the id the exporter gives a node named __bump_<master> of that same tree, for '
          f'{len(spelt)} masters whose names and paths hold the separator and the escape -- so it can only meet a '
          'node of its own tree', all(nid == EX.node_id('__bump_' + name, path) for (path, name), nid in spelt.items())
          and len(set(spelt.values())) == len(spelt) and NE.synth_bump_id('hal') == '__bump_hal'
          and NE.synth_bump_id('Group/Halcyon', 'Group/') == synth,
          str([k for k, nid in spelt.items() if nid != EX.node_id('__bump_' + k[1], k[0])]))

    graph = exported(grouped())
    nodes = inner_of(graph, 'Group')
    nodes[synth] = dict(nodes['Group/Math'], id=synth)
    before = repr(graph)
    NE.desugar_master_bump(graph)
    check('the one clash the id can have, a node of the SAME tree that already carries that very name: the rewrite '
          'looks before it writes, the node is not written over and the graph is left as it was (as in the '
          'material\'s own tree)', repr(graph) == before and nodes[synth]['bl_idname'] == 'ShaderNodeMath',
          str(nodes[synth]['bl_idname']))

    def bare(g, path=''):
        """The same export with every id cut back to the node's bare name,
        as a graph built by hand (and the 1.92.0 exporter) spells it."""
        nodes = {}
        for nid, node in g['nodes'].items():
            node = dict(node, id=nid[len(path):])
            node['inputs'] = [dict(sk, link=[sk['link'][0][len(path):], sk['link'][1]] if sk['link'] else None)
                              for sk in node['inputs']]
            if node.get('group'):
                node['group'] = bare(node['group'], nid + EX.ID_SEP)
            nodes[node['id']] = node
        return {'nodes': nodes, 'output': g['output'] and g['output'][len(path):],
                'group_output': g['group_output'] and g['group_output'][len(path):]}

    spelt_bare = bare(exported(both('Group')))
    hand = _code_cpu(spelt_bare, {}, big)
    check('a graph spelt by hand, the like-named masters of two trees both under the bare id Halcyon: the group\'s '
          'Bump still takes its tree\'s path, so it cannot gather from the field of the material\'s own -- the '
          'frame of the 2.0 height, bit for bit', bumps(spelt_bare) == [synth, '__bump_Halcyon'] and same(hand, at_2),
          f'{bumps(spelt_bare)} {off(hand, at_2)}')

    # ---- the rule, read from the code itself
    def calls(f):
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        return {ast.unparse(c.func) for c in ast.walk(tree) if isinstance(c, ast.Call)}

    check('both render entries rewrite every material before anything reads a graph (render and bake_lightmap), '
          'the rewrite enters a group by calling itself, and the id of what it makes is written in one place',
          'desugar_master_bump' in calls(R.render) and 'desugar_master_bump' in calls(R.bake_lightmap)
          and {'desugar_master_bump', 'synth_bump_id'} <= calls(NE.desugar_master_bump)
          and inspect.getsource(NE).count('__bump_{') == 1 and '__bump_{' in inspect.getsource(NE.synth_bump_id),
          str(sorted(calls(NE.desugar_master_bump))))
    check('the exporter and the core join a path with ONE separator (the exporter imports nodeeval.ID_SEP and '
          'defines none), which serialize_tree and the rewrite both put behind a group node\'s id',
          EX.ID_SEP is NE.ID_SEP and 'from .core.nodeeval import ID_SEP\n' in inspect.getsource(EX)
          and 'ID_SEP =' not in inspect.getsource(EX) and inspect.getsource(NE).count('ID_SEP =') == 1
          and 'nid + ID_SEP' in inspect.getsource(EX.serialize_tree)
          and "f'{nid}{ID_SEP}'" in inspect.getsource(NE.desugar_master_bump))


def _bump_lean(tree, normal, tag=''):
    """What the dependency probe hands a downstream Bump's Height, in
    `tree`: the output socket `normal` (an upstream Bump's Normal) ->
    Separate XYZ (X) -> Math MULTIPLY 6.0. `tag` ends the two names.
    Returns the Math's Value output."""
    split = _code_plain(tree, 'Separate XYZ' + tag, 'ShaderNodeSeparateXYZ', ins=(('NodeSocketVector', 'Vector'),),
                        outs=(('NodeSocketFloat', 'X'), ('NodeSocketFloat', 'Y'), ('NodeSocketFloat', 'Z')))
    lean = _code_plain(tree, 'Lean' + tag, 'ShaderNodeMath', ins=(('NodeSocketFloat', 'Value'),) * 2,
                       outs=(('NodeSocketFloat', 'Value'),), operation='MULTIPLY', use_clamp=False)
    lean.inputs[1].default_value = 6.0
    tree.links.new(normal, split.inputs['Vector'])
    tree.links.new(split.outputs['X'], lean.inputs[0])
    return lean.outputs['Value']


def _bump_fed(tree, height, name):
    """A Bump named `name` in `tree`, its Height taking the output socket
    `height`."""
    bump = _code_bump(tree, name)
    tree.links.new(height, bump.inputs['Height'])
    return bump


def _bump_on_bump(tree, levels=2):
    """The dependency probe, in `tree`: `_bump_chain`'s Bump, its Normal
    leaned (`_bump_lean`) into the Height of 'Bump B' -- and, at three
    `levels`, B's Normal into the Height of 'Bump C'. Returns the last
    Bump."""
    bump = _bump_chain(tree)
    for tag, name in (('', 'Bump B'), ('.001', 'Bump C'))[:levels - 1]:
        bump = _bump_fed(tree, _bump_lean(tree, bump.outputs['Normal'], tag), name)
    return bump


def _bump_tree_of(make, ins=()):
    """A node group's tree: [Group Input (`ins`)] -> make(tree, the Group
    Input) -> Group Output (Normal), `make` returning the node whose Normal
    the group hands out."""
    tree = types.SimpleNamespace(name='Bump Group', nodes=_CodeNodes(), links=_CodeLinks())
    gout = _code_plain(tree, 'Group Output', 'NodeGroupOutput', ins=(('NodeSocketVector', 'Normal'),),
                       is_active_output=True)
    gin = _code_plain(tree, 'Group Input', 'NodeGroupInput', outs=ins) if ins else None
    tree.links.new(make(tree, gin).outputs['Normal'], gout.inputs['Normal'])
    return tree


def _bump_group(tree, name, node_tree, ins=(), outs=(('NodeSocketVector', 'Normal'),), **links):
    """A group node `name` in `tree` holding `node_tree`; `links` wires an
    output socket to each input it names."""
    node = _code_plain(tree, name, 'ShaderNodeGroup', ins=ins, outs=outs, node_tree=node_tree)
    for key, sock in links.items():
        tree.links.new(sock, node.inputs[key])
    return node


def _bump_grid(n=96, size=11.0):
    """demo_scene's floor plane cut into n x n quads (a scenebuild part
    wearing material 0): a floor of triangles a few pixels across, so a
    band's scissor -- which keeps whole triangles -- holds the context rows
    it asks for and no more. The one plane's two triangles cover the floor
    whatever the scissor."""
    half = size * 0.5
    line = np.linspace(-half, half, n + 1, dtype=np.float32)
    xx, yy = np.meshgrid(line, line)
    verts = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size, np.float32)], axis=1).astype(np.float32)
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], np.float32), (verts.shape[0], 1))
    uvs = ((verts[:, :2] + half) / size * 4.0).astype(np.float32)
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    a = (j * (n + 1) + i).ravel()
    tris = np.concatenate([np.stack([a, a + 1, a + n + 2], 1), np.stack([a, a + n + 2, a + n + 1], 1)])
    return verts, normals, uvs, tris.astype(np.int32), 0, 0


def _bump_floors(sc, *floors):
    """The demo scene with `floors` (scenebuild parts wearing material 0)
    in place of its one floor plane; the ball and the box stay where
    demo_scene puts them."""
    from . import scenebuild as SB
    mesh = SB._mesh_concat(list(floors) + [SB.sphere(centre=(-1.3, 0.2, 1.0), radius=1.0, mat=1, obj=1),
                                           SB.cube(centre=(1.4, -0.4, 0.9), size=1.8, mat=2, obj=2)])
    mesh.smooth = mesh.mat_index == 1
    sc.mesh = mesh


def test_bump_fed_by_a_bump_builds_its_fields_in_dependency_order():
    """A Bump whose HEIGHT is fed by another Bump's normal was still cut
    at chunk boundaries, both nodes in the material's own tree or not. The
    pre-pass (core/render._bump_height_fields, and the layered road's twin
    in _shade_fragments_cpu) evaluated every Bump's height chain in ONE
    pass over the material, chunk by chunk, and the material's fields
    exist only once it returns: Bump B's chain evaluated Bump A with no
    field, so A differenced the PRE-PASS chunk (n_bump's fallback,
    _screen_grad) and its normal -- B's height -- was cut at every chunk
    boundary. The probe (Gradient Texture -> x6 -> Bump A; A's Normal ->
    Separate XYZ (X) -> x6 -> Bump B's Height; B -> the master) was 0.84
    off the one-batch frame on rows 52-54 at 320x240. The same reading cut
    more than the opaque frame: the last row of every band and the edge of
    a render region (they kept ONE pixel of context past what they shade,
    and B reads two), the flagged pixels of a refine pass on the GPU
    device (the CPU's height image grew its mask by one ring), and a
    see-through material in two layers (A differenced both ranks'
    fragments at once, colliding at every pixel both cover: 0.79 off).
    core/nodeeval.bump_levels sorts the Bumps by what their heights read
    and the fields are built a level at a time, each level evaluated with
    the fields before it in reach; a material whose Bumps do not feed each
    other's height is one level, the one pass it always was."""
    import ast
    import importlib
    import inspect
    import textwrap
    from . import fakebpy, fakedevice
    from . import scenebuild as SB
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    EX = importlib.import_module('halcyon.export')
    from ..core import nodeeval as NE
    from ..core.scene import Material
    from ..gpu import shade as GSH
    big = (320, 240)                          # the floor outgrows one shading batch: the pre-pass runs

    def built_as(make, height=False):
        """_code_master_tree's material, its master's Normal taking what
        `make(tree)` returns -- or, with `height`, the master's own Bump
        Height taking that output socket."""
        mat = _code_master_tree(SN, _code_text('red', _CODE_RED))
        tree = mat.node_tree
        hal = tree.nodes.get('Halcyon')
        hal.inputs.new('NodeSocketVector', 'Normal')
        hal.inputs.new('NodeSocketFloat', 'Bump Strength').default_value = 1.0
        if height:
            tree.links.new(make(tree), hal.inputs.new('NodeSocketFloat', 'Bump Height'))
        else:
            tree.links.new(make(tree).outputs['Normal'], hal.inputs['Normal'])
        return mat

    # the probe, at two levels and three, in the material's own tree
    def top(levels=2):
        return built_as(lambda tree: _bump_on_bump(tree, levels))

    # ...and inside groups: the whole probe in one; A in a group under B; B in a group over A; a group in a group
    def grouped(levels=2):
        return built_as(lambda tree: _bump_group(tree, 'Group', _bump_tree_of(lambda t, gin: _bump_on_bump(t, levels))))

    def up(tree):
        inner = _bump_group(tree, 'Group', _bump_tree_of(lambda t, gin: _bump_chain(t)))
        return _bump_fed(tree, _bump_lean(tree, inner.outputs['Normal']), 'Bump B')

    def down(tree):
        ins = (('NodeSocketFloat', 'Height'),)
        inner = _bump_tree_of(lambda t, gin: _bump_fed(t, gin.outputs['Height'], 'Bump B'), ins)
        return _bump_group(tree, 'Group', inner, ins, Height=_bump_lean(tree, _bump_chain(tree).outputs['Normal']))

    def deep(tree):
        innermost = _bump_tree_of(lambda t, gin: _bump_chain(t))
        return _bump_group(tree, 'Outer', _bump_tree_of(lambda t, gin: _bump_fed(t, _bump_lean(
            t, _bump_group(t, 'Inner', innermost).outputs['Normal']), 'Bump B')))

    # Bumps that do NOT feed each other's height: three groups, each bending the normal the last one hands it
    def stack(tree):
        geo = _code_plain(tree, 'Geometry', 'ShaderNodeNewGeometry', outs=(('NodeSocketVector', 'Position'),
                                                                           ('NodeSocketVector', 'Normal')))
        inner, node = _bump_group_tree(inputs=True), geo
        for name, scale in (('Group', 6.0), ('Group.001', 2.0), ('Group.002', 1.0)):
            value = _code_plain(tree, 'Scale ' + name, 'ShaderNodeValue', outs=(('NodeSocketFloat', 'Value'),))
            value.outputs['Value'].default_value = scale
            node = _bump_group(tree, name, inner, _BUMP_GROUP_INS, Scale=value.outputs['Value'],
                               Normal=node.outputs['Normal'])
        return node

    def side(reads):
        """A group handing out its Bump's Normal AND its ramp's Fac, under a
        top-level Bump B whose Height takes the output `reads` names."""
        def make(tree):
            inner = _bump_tree_of(lambda t, gin: _bump_chain(t))
            gout = inner.nodes.get('Group Output')
            inner.links.new(inner.nodes.get('Gradient Texture').outputs['Fac'], gout.inputs.new('NodeSocketFloat', 'Fac'))
            node = _bump_group(tree, 'Group', inner, outs=(('NodeSocketVector', 'Normal'), ('NodeSocketFloat', 'Fac')))
            fed = node.outputs['Fac'] if reads == 'Fac' else _bump_lean(tree, node.outputs['Normal'])
            return _bump_fed(tree, fed, 'Bump B')
        return built_as(make)

    # a height that reads a Bump THROUGH another Bump: C reads Bump.001, whose Normal (or Strength) takes B's
    def threaded(tree, via='Normal'):
        normal = _bump_on_bump(tree).outputs['Normal']
        second = _bump_chain(tree, normal=normal if via == 'Normal' else None, tag='.001')
        if via != 'Normal':
            tree.links.new(_bump_lean(tree, normal, '.002'), second.inputs[via])
        return _bump_fed(tree, _bump_lean(tree, second.outputs['Normal'], '.001'), 'Bump C')

    # what a link can pass through on its way from A's Normal to B's Height: a Reroute and a muted node, a
    # group that hands its input straight out, both; and a diamond (B and C both on A, D on both)
    def wired(kind):
        def make(tree):
            normal = _bump_chain(tree).outputs['Normal']
            if kind in ('hops', 'both'):
                hop = _code_plain(tree, 'Reroute', 'NodeReroute', ins=(('NodeSocketVector', 'Input'),),
                                  outs=(('NodeSocketVector', 'Output'),))
                off = _code_plain(tree, 'Muted', 'ShaderNodeVectorMath', ins=(('NodeSocketVector', 'Vector'),) * 2,
                                  outs=(('NodeSocketVector', 'Vector'),), operation='ADD', mute=True)
                tree.links.new(normal, hop.inputs[0])
                tree.links.new(hop.outputs[0], off.inputs[0])
                normal = off.outputs[0]
            if kind in ('through', 'both'):
                ins = (('NodeSocketVector', 'Normal'),)
                normal = _bump_group(tree, 'Through', _bump_tree_of(lambda t, gin: gin, ins), ins,
                                     Normal=normal).outputs['Normal']
            if kind == 'diamond':
                left = _bump_fed(tree, _bump_lean(tree, normal), 'Bump B')
                right = _bump_fed(tree, _bump_lean(tree, normal, '.001'), 'Bump C')
                both = _code_plain(tree, 'Sum', 'ShaderNodeMath', ins=(('NodeSocketFloat', 'Value'),) * 2,
                                   outs=(('NodeSocketFloat', 'Value'),), operation='ADD', use_clamp=False)
                tree.links.new(_bump_lean(tree, left.outputs['Normal'], '.002'), both.inputs[0])
                tree.links.new(_bump_lean(tree, right.outputs['Normal'], '.003'), both.inputs[1])
                return _bump_fed(tree, both.outputs['Value'], 'Bump D')
            return _bump_fed(tree, _bump_lean(tree, normal), 'Bump B')
        return built_as(make)

    # a master INSIDE a group whose Bump Height is fed by a Bump's normal (the Bump the socket desugars to sits
    # in the group's tree): A in the material's tree, handed in at the group's Height input, or inside the group
    def group_master(inside):
        tree = types.SimpleNamespace(name='Floor', nodes=_CodeNodes(), links=_CodeLinks())
        out = _code_plain(tree, 'Material Output', 'ShaderNodeOutputMaterial', ins=(('NodeSocketShader', 'Surface'),))
        if inside:
            inner = _master_group_tree(linked=False)
            inner.links.new(_bump_lean(inner, _bump_chain(inner).outputs['Normal']),
                            inner.nodes.get('Halcyon').inputs['Bump Height'])
            node = _master_group_node(tree, 'Group', inner)
        else:
            node = _master_group_node(tree, 'Group', _master_group_tree(('Height',)),
                                      {'Height': _bump_lean(tree, _bump_chain(tree).outputs['Normal'])})
        tree.links.new(node.outputs['Surface'], out.inputs['Surface'])
        return types.SimpleNamespace(name='Floor', use_nodes=True, node_tree=tree)

    def graph_of(mat):
        return EX.serialize_tree(mat.node_tree, {}, {}, [])

    def frame(mat, size=big, glass=False, band=None, device='CPU', floors=(), ball=False, **settings):
        """(frame, printed) of the demo floor wearing `mat`'s export:
        `glass` as test_group_bump_gathers_from_a_whole_material_field's,
        `floors` in place of the floor plane (_bump_floors), `ball` the
        demo ball wearing the same export as a second material,
        `settings` set on the render settings."""
        if glass:
            mat.node_tree.nodes.get('Halcyon').inputs['Opacity'].default_value = 0.6
        images, programs, warnings = {}, {}, []
        graph = EX.serialize_tree(mat.node_tree, images, programs, warnings)
        sc, st = _code_floor(graph, programs, size)
        sc.materials[0].has_alpha = glass
        if floors:
            _bump_floors(sc, *floors)
        if ball:
            sc.materials[1] = Material(name='Coded Ball', index=1, graph=graph)
            sc.materials[1].programs, sc.materials[1].has_alpha = programs, glass
        st.render_device = device
        for key, value in settings.items():
            setattr(st, key, value)
        said = io.StringIO()
        with redirect_stdout(said):
            if device == 'GPU':
                R._GBUF_CACHE.clear()
                GSH._PLAN_CACHE.clear()
                with fakedevice.installed():
                    img = np.asarray(R.render(sc, st, band=band))
                R._GBUF_CACHE.clear()
                GSH._PLAN_CACHE.clear()
            else:
                img = np.asarray(R.render(sc, st, band=band))
        return img, said.getvalue()

    def same(a, b):
        return bool(np.array_equal(a, b))

    def rows_off(a, b):
        """(max difference, the rows holding one)."""
        d = np.abs(a.astype(np.float64) - b.astype(np.float64)).max(axis=-1)
        return float(d.max()), sorted(set(np.nonzero(d > 0)[0].tolist()))

    # ---- the order, read from the graphs (no frame drawn)
    levels = NE.bump_levels
    check('the probe is two levels: Bump A, whose height reads no Bump, then Bump B, whose height reads A',
          levels(graph_of(top())) == [['Bump'], ['Bump B']], str(levels(graph_of(top()))))
    check('...three with Bump C on B\'s normal, and one list per level whichever tree a Bump sits in: path ids',
          levels(graph_of(top(3))) == [['Bump'], ['Bump B'], ['Bump C']]
          and levels(graph_of(grouped())) == [['Group/Bump'], ['Group/Bump B']]
          and levels(graph_of(built_as(up))) == [['Group/Bump'], ['Bump B']]
          and levels(graph_of(built_as(down))) == [['Bump'], ['Group/Bump B']]
          and levels(graph_of(built_as(deep))) == [['Outer/Inner/Bump'], ['Outer/Bump B']],
          f'{levels(graph_of(built_as(down)))} {levels(graph_of(built_as(deep)))}')
    chained = built_as(lambda tree: _bump_chain(tree, normal=_bump_chain(tree).outputs['Normal'], tag='.001'))
    check('a Bump that takes another Bump\'s normal at its NORMAL socket reads nothing of it for its height: one '
          'level, at the top and down a stack of three groups (the group boundary is read socket by socket)',
          levels(graph_of(chained)) == [['Bump', 'Bump.001']]
          and levels(graph_of(built_as(stack))) == [['Group/Bump', 'Group.001/Bump', 'Group.002/Bump']],
          f'{levels(graph_of(chained))} {levels(graph_of(built_as(stack)))}')
    check('a group that hands out its Bump\'s Normal and its ramp\'s Fac: a height that reads the Fac is level '
          'with the group\'s Bump, one that reads the Normal comes after it',
          levels(graph_of(side('Fac'))) == [['Bump B', 'Group/Bump']]
          and levels(graph_of(side('Normal'))) == [['Group/Bump'], ['Bump B']],
          f'{levels(graph_of(side("Fac")))} {levels(graph_of(side("Normal")))}')
    check('a height reads what the Bump it takes READS: Bump.001\'s height is its own ramp (first level), but its '
          'Normal takes B\'s, so C -- fed by Bump.001\'s normal -- comes after B, on the third',
          levels(graph_of(built_as(threaded))) == [['Bump', 'Bump.001'], ['Bump B'], ['Bump C']],
          str(levels(graph_of(built_as(threaded)))))
    check('...and the same through its Strength or its Distance: every socket of a met Bump but its Height is read',
          all(levels(graph_of(built_as(lambda tree: threaded(tree, via)))) == [['Bump', 'Bump.001'], ['Bump B'], ['Bump C']]
              for via in ('Strength', 'Distance')),
          str(levels(graph_of(built_as(lambda tree: threaded(tree, 'Strength'))))))
    check('the link is followed through whatever passes it on: a Reroute and a muted node, a group that hands its '
          'input straight to its output (in by the group\'s output socket, out by its input), both in a row',
          all(levels(graph_of(wired(kind))) == [['Bump'], ['Bump B']] for kind in ('hops', 'through', 'both')),
          str([levels(graph_of(wired(kind))) for kind in ('hops', 'through', 'both')]))
    check('a diamond -- B and C each on A\'s normal, D on both -- is three levels: a level is the LONGEST way down',
          levels(graph_of(wired('diamond'))) == [['Bump'], ['Bump B', 'Bump C'], ['Bump D']],
          str(levels(graph_of(wired('diamond')))))
    sugar = graph_of(built_as(lambda tree: _bump_lean(tree, _bump_chain(tree).outputs['Normal']), height=True))
    check('the master\'s own Bump Height fed by a Bump\'s normal: the Bump it desugars to is the second level',
          levels(NE.desugar_master_bump(sugar)) == [['Bump'], ['__bump_Halcyon']], str(levels(sugar)))
    in_group = [levels(NE.desugar_master_bump(graph_of(group_master(inside)))) for inside in (False, True)]
    check('...and so is a master\'s INSIDE a group, the Bump it desugars to filed in the group\'s tree: after a Bump of '
          'the material\'s tree handed in at the group\'s input, and after one inside the group beside it',
          in_group == [[['Bump'], ['Group/__bump_Halcyon']], [['Group/Bump'], ['Group/__bump_Halcyon']]], str(in_group))

    def looped(*feeds):
        """A hand-built graph of Bumps 'a', 'b', ...: each one's Height
        linked to the Bump `feeds` names for it (None: unlinked)."""
        return {'nodes': {nid: {'id': nid, 'bl_idname': 'ShaderNodeBump', 'outputs': [{'name': 'Normal'}], 'inputs': [
            {'name': 'Height', 'link': [fed, 0] if fed else None}]} for nid, fed in zip('abc', feeds)}}

    check('no Bump, no level; and a loop of heights (no tree Blender exports has one) is cut, not walked for ever',
          levels({'nodes': {}}) == [] and levels(None) == [] and levels(looped(None, 'a', 'b')) == [['a'], ['b'], ['c']]
          and sorted(n for level in levels(looped('b', 'a', 'a')) for n in level) == ['a', 'b', 'c'],
          str(levels(looped('b', 'a', 'a'))))

    # ---- the spies: every pre-pass run (its fields, its cost), n_bump's batch fallback, the layered road
    built, layered, gathered = [], [], []
    real_fields, real_layers, real_chunked = R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked
    real_grad, real_levels = NE._screen_grad, NE.bump_levels
    state = {'prepass': 0, 'fallbacks': 0}

    def spy_fields(job, mat, mi, tri_m, bary_m, px_m, py_m, front_m, blin_m, chunkn, first=0):
        real_context, contexts = job.context, [0]

        def counted(*args, **kw):
            contexts[0] += 1
            return real_context(*args, **kw)

        job.context = counted
        state['prepass'] += 1
        before = state['fallbacks']
        try:
            out = real_fields(job, mat, mi, tri_m, bary_m, px_m, py_m, front_m, blin_m, chunkn, first)
        finally:
            state['prepass'] -= 1
            del job.context
        built.append({'ids': sorted(key[1] for key in out), 'first': first, 'contexts': contexts[0],
                      'chunks': -(-int(tri_m.size) // int(chunkn)), 'fallbacks': state['fallbacks'] - before})
        return out

    def spy_grad(c, values):
        if state['prepass']:
            state['fallbacks'] += 1
        return real_grad(c, values)

    def spy_layers(job, tri, bary, px, py, front, rank, st):
        layered.append(sorted(set(rank.tolist())))
        return real_layers(job, tri, bary, px, py, front, rank, st)

    def whole_ranks(job, tri, bary, px, py, front, rank, st):
        """The layered road's definition, with no field at all: each rank
        shaded in ONE batch, every Bump differencing the layer itself."""
        col = np.zeros((tri.size, 4), np.float32)
        for r in range(int(rank.max()) + 1 if rank.size else 0):
            sel = np.nonzero(rank == r)[0]
            col[sel] = job.shade(tri[sel], bary[sel], px[sel], py[sel], front[sel] if front is not None else None, None)
        return col

    def planted(job, tri, bary, px, py, front, rank, st):
        """spy_layers, with a stale field (a constant 7) filed first under
        the upstream Bump's key for both materials: what an opaque pass
        of the same material would have left behind."""
        stale = np.full((job.height, job.width), 7.0, np.float32)
        for mi in (0, 1):
            job.bump_fields[(mi, 'Bump')] = (stale, stale)
        return spy_layers(job, tri, bary, px, py, front, rank, st)

    def spy_chunked(job, *args, **kw):
        gathered.append(sorted(key[1] for key in job.bump_fields))
        return real_chunked(job, *args, **kw)

    def one_pass(graph):
        """bump_levels as the pre-pass read it before: every Bump in ONE
        level -- one pass, no field in reach, one pixel of context."""
        return [[nid for level in real_levels(graph) for nid in level]] if real_levels(graph) else []

    def ids():
        """The node ids of each pre-pass run since the last reset."""
        return [run['ids'] for run in built]

    def passes():
        """Per pre-pass run: how many times it evaluated the material
        (contexts built / chunks the material is evaluated in)."""
        return [run['contexts'] / max(run['chunks'], 1) for run in built]

    def reset():
        for log in (built, layered, gathered):
            del log[:]

    def shot(mat, **kw):
        """frame()'s picture, with the spies' logs of that frame alone."""
        reset()
        return frame(mat, **kw)[0]

    R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked = spy_fields, spy_layers, spy_chunked
    NE._screen_grad = spy_grad
    keep_chunks = R.MIN_CHUNK, R.MAX_CHUNK
    try:
        # ---- the reported probe, on a frame whose pre-pass runs
        nested = shot(top())
        check('the probe at 320x240: the pre-pass RUNS, in more than one chunk, and builds both Bumps\' fields in '
              'two passes over the material -- A\'s, then B\'s', ids() == [['Bump', 'Bump B']] and passes() == [2.0]
              and built[0]['chunks'] >= 2, str(built))
        check('...in which no Bump differences a chunk: A gathers from its whole-material field while B\'s height is '
              'evaluated (n_bump\'s batch fallback is never reached)', built and built[0]['fallbacks'] == 0, str(built))
        R.MIN_CHUNK = R.MAX_CHUNK = 1 << 30
        whole = shot(top())
        whole_ids = ids()
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('the frame is the frame of the material shaded in ONE batch -- no pre-pass at all, each Bump '
              'differencing the whole floor itself -- bit for bit (0.84 off on rows 52-54)',
              whole_ids == [] and same(nested, whole), f'{whole_ids} {rows_off(nested, whole)}')
        NE.bump_levels = one_pass
        cut = shot(top())
        NE.bump_levels = real_levels
        off, rows = rows_off(cut, whole)
        check('these frames can tell: with every Bump in one level (the pre-pass as it was: one pass, A with no '
              'field in reach) A differences each chunk and the frame is cut along the chunk boundary -- a few rows, '
              'more than 0.1 off', passes() == [1.0] and built[0]['fallbacks'] == built[0]['chunks'] and off > 0.1
              and 1 <= len(rows) <= 4, f'{built} {off} {rows}')
        R.MIN_CHUNK = 4096
        finer = shot(top())
        finer_runs = list(built)
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('whatever the chunking: with MIN_CHUNK lowered the pre-pass takes more, smaller chunks -- two passes '
              'still, the same frame', [run['ids'] for run in finer_runs] == [['Bump', 'Bump B']]
              and finer_runs[0]['chunks'] >= 3 and finer_runs[0]['contexts'] == 2 * finer_runs[0]['chunks']
              and finer_runs[0]['fallbacks'] == 0 and same(finer, whole), f'{finer_runs} {rows_off(finer, whole)}')
        routed = shot(wired('both'))
        check('A\'s normal through a Reroute, a muted node and a pass-through group before B reads it: two passes, no '
              'chunk differenced, and the plain probe\'s one-batch frame bit for bit',
              ids() == [['Bump', 'Bump B']] and passes() == [2.0] and built[0]['fallbacks'] == 0
              and same(routed, whole), f'{built} {rows_off(routed, whole)}')
        small = shot(top(), size=(128, 96))
        small_ids = ids()
        check('at 128x96 the floor fits one batch: no pre-pass runs, as none ever did, and the probe inside a group '
              'draws the same frame', small_ids == [] and same(shot(grouped(), size=(128, 96)), small), str(small_ids))
        large = shot(top(), size=(640, 480))
        large_runs = list(built)
        R.MIN_CHUNK = R.MAX_CHUNK = 1 << 30
        large_whole = shot(top(), size=(640, 480))
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('at 640x480 (the floor in several batches, 0.98 off on nine rows): two passes again, and the one-batch '
              'frame bit for bit', [run['ids'] for run in large_runs] == [['Bump', 'Bump B']]
              and large_runs[0]['contexts'] == 2 * large_runs[0]['chunks'] and large_runs[0]['chunks'] >= 3
              and same(large, large_whole), f'{large_runs} {rows_off(large, large_whole)}')

        # ---- inside groups: the same picture, the fields under the nodes' path ids
        for name, mat, want in (('the whole probe inside one group', grouped(), ['Group/Bump', 'Group/Bump B']),
                                ('Bump A inside a group, B reading the group\'s output', built_as(up),
                                 ['Bump B', 'Group/Bump']),
                                ('Bump B inside a group, its height the group\'s input fed by A\'s normal',
                                 built_as(down), ['Bump', 'Group/Bump B']),
                                ('a group in a group: A two trees down, B one', built_as(deep),
                                 ['Outer/Bump B', 'Outer/Inner/Bump'])):
            got = shot(mat)
            check(f'{name}: two passes, no chunk differenced, and the top-level probe\'s one-batch frame bit for bit '
                  '(0.84 off, each of them)', ids() == [want] and passes() == [2.0] and built[0]['fallbacks'] == 0
                  and same(got, whole), f'{built} {rows_off(got, whole)}')

        # ---- three levels
        three = shot(top(3))
        three_runs = list(built)
        R.MIN_CHUNK = R.MAX_CHUNK = 1 << 30
        three_whole = shot(top(3))
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('Bump C on B\'s normal: three passes, one per level, and the one-batch frame bit for bit (1.35 off on '
              'rows 51-54) -- another picture than the two-level probe\'s',
              [run['ids'] for run in three_runs] == [['Bump', 'Bump B', 'Bump C']]
              and three_runs[0]['contexts'] == 3 * three_runs[0]['chunks'] and three_runs[0]['fallbacks'] == 0
              and same(three, three_whole) and rows_off(three_whole, whole)[0] > 0.1,
              f'{three_runs} {rows_off(three, three_whole)}')

        through = shot(built_as(threaded))
        through_runs = list(built)
        R.MIN_CHUNK = R.MAX_CHUNK = 1 << 30
        through_whole = shot(built_as(threaded))
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('a Bump read through another Bump\'s Normal socket (four Bumps, three levels): three passes, no chunk '
              'differenced, the one-batch frame bit for bit',
              [run['ids'] for run in through_runs] == [['Bump', 'Bump B', 'Bump C', 'Bump.001']]
              and through_runs[0]['contexts'] == 3 * through_runs[0]['chunks'] and through_runs[0]['fallbacks'] == 0
              and same(through, through_whole), f'{through_runs} {rows_off(through, through_whole)}')

        # ---- Bumps that do not feed each other's height pay nothing
        shot(built_as(stack))
        check('three groups handing the NORMAL down, each Bump\'s height its own ramp: ONE pass over the material '
              'builds the three fields, as it always did', ids() == [['Group.001/Bump', 'Group.002/Bump', 'Group/Bump']]
              and passes() == [1.0], str(built))

        # ---- the layered road: one see-through material in TWO layers, the levels above the first per rank
        sheets = (SB.plane(z=0.0, size=11.0, mat=0, obj=0), SB.plane(z=0.7, size=7.0, mat=0, obj=0))
        R._shade_fragments_cpu = whole_ranks
        glass_whole = shot(top(3), glass=True, floors=sheets)
        R._shade_fragments_cpu = spy_layers
        R.MAX_CHUNK = 20000                   # that road evaluates its heights MAX_CHUNK fragments at a time
        glass = shot(top(3), glass=True, floors=sheets)
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('the three-level probe see-through, a second sheet over the floor: the fragments shade in two ranks, '
              'and the levels above the first are built PER RANK by the opaque frame\'s builder (first=1), over more '
              'than one chunk', layered == [[0, 1]] and ids() == [['Bump B', 'Bump C']] * 2
              and all(run['first'] == 1 and run['contexts'] == 2 * run['chunks'] and run['fallbacks'] == 0
                      for run in built) and built[0]['chunks'] >= 2
              and ['Bump', 'Bump B', 'Bump C'] in gathered, f'{layered} {built} {gathered}')
        check('...and the frame is the frame of each rank shaded in ONE batch with no field at all, every Bump '
              'differencing its own layer, bit for bit', same(glass, glass_whole), str(rows_off(glass, glass_whole)[0]))
        glass_grouped = shot(grouped(3), glass=True, floors=sheets)
        check('the same probe inside a group on that road: the fields under the path ids, the same frame bit for '
              'bit', ids() == [['Group/Bump B', 'Group/Bump C']] * 2 and same(glass_grouped, glass_whole),
              f'{ids()} {rows_off(glass_grouped, glass_whole)[0]}')
        R._shade_fragments_cpu = whole_ranks
        pair_whole = shot(top(3), glass=True, ball=True)
        R._shade_fragments_cpu = planted
        R.MAX_CHUNK = 3000
        pair = shot(top(3), glass=True, ball=True)
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        R._shade_fragments_cpu = spy_layers
        check('TWO see-through materials wearing the probe (the floor, and the ball\'s front and back faces): three '
              'ranks of mixed materials, each material\'s upper levels built per rank; with a stale field planted '
              'under the upstream Bump\'s key and the heights in small chunks, still each rank shaded whole, bit for bit',
              layered == [[0, 1, 2]] and len(built) >= 4 and all(run['first'] == 1 and run['fallbacks'] == 0
                                                                 and run['ids'] == ['Bump B', 'Bump C'] for run in built)
              and same(pair, pair_whole), f'{layered} {built} {rows_off(pair, pair_whole)[0]}')
        NE.bump_levels = one_pass
        glass_cut = shot(top(3), glass=True, floors=sheets)
        NE.bump_levels = real_levels
        check('this scene can tell, at the stock chunk size: with one level (every height evaluated across the '
              'ranks at once, as it was) A differences both layers\' fragments in one batch and the frame is more '
              'than 0.1 off', ids() == [] and rows_off(glass_cut, glass_whole)[0] > 0.1,
              f'{ids()} {rows_off(glass_cut, glass_whole)[0]}')

        # ---- bands and the render region: one pixel of context per level
        fine = (_bump_grid(),)
        tiled = shot(top(), floors=fine)
        height = big[1]
        bands = [(0, height // 3), (height // 3, height // 2 + 7), (height // 2 + 7, height)]
        reset()
        joined = np.concatenate([frame(top(), floors=fine, band=band)[0] for band in bands], axis=0)
        check('the probe on a floor of small triangles, in three bands: each band builds both fields over the '
              'G-buffer\'s coverage, and the joined rows are the whole frame\'s, bit for bit (1.0 off: the last row '
              'of a band read B\'s height on the one context row, and A\'s gradient there had no row to read)',
              ids() == [['Bump', 'Bump B']] * 3 and passes() == [2.0] * 3 and same(joined, tiled),
              f'{built} {rows_off(joined, tiled)}')
        border = dict(use_border=True, border_min_x=0.25, border_min_y=0.2, border_max_x=0.75, border_max_y=0.45)
        x0, y0, x1, y1 = R.region_pixels(types.SimpleNamespace(**border), *big)
        region = frame(top(), floors=fine, **border)[0]
        check('...and in a render region: the rect is the whole frame\'s, bit for bit (1.05 off along its edge: the '
              'ring past the rect was one pixel)', same(region[y0:y1, x0:x1], tiled[y0:y1, x0:x1]),
              str(rows_off(region[y0:y1, x0:x1], tiled[y0:y1, x0:x1])))
        NE.bump_levels = one_pass
        band_cut = frame(top(), floors=fine, band=bands[0])[0]
        region_cut = frame(top(), floors=fine, **border)[0]
        NE.bump_levels = real_levels
        off, rows = rows_off(band_cut, tiled[:bands[0][1]])
        check('this floor can tell: with one level (one context row, one ring) the first band is off on its last '
              'row and the region inside its rect, by more than 0.1',
              off > 0.1 and bands[0][1] - 1 in rows and rows_off(region_cut[y0:y1, x0:x1], tiled[y0:y1, x0:x1])[0] > 0.1,
              f'{off} {rows} {rows_off(region_cut[y0:y1, x0:x1], tiled[y0:y1, x0:x1])[0]}')

        # ---- the master inside a group: its Bump Height fed by a Bump
        mastered = shot(group_master(False))
        mastered_runs = list(built)
        R.MIN_CHUNK = R.MAX_CHUNK = 1 << 30
        mastered_whole = shot(group_master(False))
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks
        check('a master inside a group, its Bump Height the group\'s input fed by A\'s normal: two passes -- A\'s field, '
              'then the desugared Bump\'s -- no chunk differenced, and the one-batch frame bit for bit',
              [run['ids'] for run in mastered_runs] == [['Bump', 'Group/__bump_Halcyon']]
              and mastered_runs[0]['contexts'] == 2 * mastered_runs[0]['chunks'] and mastered_runs[0]['fallbacks'] == 0
              and same(mastered, mastered_whole), f'{mastered_runs} {rows_off(mastered, mastered_whole)}')
        within = shot(group_master(True))
        check('...and with A inside the group beside the master: the same two passes under the group\'s path ids, the '
              'same frame', ids() == [['Group/Bump', 'Group/__bump_Halcyon']] and passes() == [2.0]
              and built[0]['fallbacks'] == 0 and same(within, mastered_whole), f'{built} {rows_off(within, mastered_whole)}')
        mastered_tiled = shot(group_master(False), floors=fine)
        mastered_joined = np.concatenate([frame(group_master(False), floors=fine, band=band)[0] for band in bands], axis=0)
        check('...and in three bands on the floor of small triangles: the whole frame\'s rows, bit for bit',
              same(mastered_joined, mastered_tiled), str(rows_off(mastered_joined, mastered_tiled)))

        # ---- the GPU device
        reset()
        on_gpu, said = frame(top(), device='GPU')
        check('on the GPU device the deferred pass refuses the probe by name (it carries no Bump inside a height '
              'chain) and the CPU shades the frame: the same pre-passed frame, bit for bit',
              'a Bump node inside another Bump\'s height chain is not in the deferred pass yet' in said
              and ids() == [['Bump', 'Bump B']] and same(on_gpu, nested), f'{ids()} {rows_off(on_gpu, nested)} {said[-300:]}')
        tiny = (160, 120)
        yy, xx = np.mgrid[0:tiny[1], 0:tiny[0]]
        flagged = (xx // 3 + yy // 3) % 5 == 0            # a refine pass's mask: 3x3 blocks, most of each border unflagged
        reset()
        drawn, said = frame(built_as(up), size=tiny, device='GPU')
        refined = frame(built_as(up), size=tiny, device='GPU', _refine_mask=flagged)[0]
        check('Bump A inside a group IS drawn by the deferred pass (B\'s height chain, the group in it, is evaluated '
              'on the CPU into B\'s height image; no CPU pre-pass runs)',
              'shading on the CPU' not in said and 'shade split' in said and ids() == [], f'{ids()} {said[-300:]}')
        check('...and a refine pass over flagged pixels draws them as the whole frame does, bit for bit (1.27 off at '
              '446 of the 3840: the height image was evaluated one ring past the mask, and A\'s gradient on that '
              'ring reads a second)', same(refined[flagged], drawn[flagged]),
              str(float(np.abs(refined[flagged] - drawn[flagged]).max())))
        NE.bump_levels = one_pass
        refined_cut = frame(built_as(up), size=tiny, device='GPU', _refine_mask=flagged)[0]
        NE.bump_levels = real_levels
        check('this mask can tell: with one level (one ring) the flagged pixels are more than 0.1 off',
              float(np.abs(refined_cut[flagged] - drawn[flagged]).max()) > 0.1)
    finally:
        R._bump_height_fields, R._shade_fragments_cpu, R._shade_chunked = real_fields, real_layers, real_chunked
        NE._screen_grad, NE.bump_levels = real_grad, real_levels
        R.MIN_CHUNK, R.MAX_CHUNK = keep_chunks

    # ---- the rule, read from the code itself
    def calls(f):
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        return {ast.unparse(c.func) for c in ast.walk(tree) if isinstance(c, ast.Call)}

    check('ONE order for every road (bump_levels): the opaque pre-pass, the layered road -- which hands its levels '
          'above the first to that same builder -- the frame\'s context rows, and the GPU road\'s CPU height image',
          'bump_levels' in calls(R._bump_height_fields)
          and {'bump_levels', '_bump_height_fields'} <= calls(R._shade_fragments_cpu)
          and '_bump_levels' in calls(R.render) and 'bump_levels' in calls(GSH._cpu_height_image),
          str(sorted(calls(R._shade_fragments_cpu))))
    check('...and one difference (_bump_gradients) behind every field, whichever site builds it',
          '_bump_gradients' in calls(R._bump_height_fields) and '_bump_gradients' in calls(R._shade_fragments_cpu)
          and inspect.getsource(R).count('valid[:, 1:] & valid[:, :-1]') == 1)


def test_code_node_rebuild_survives_undo_redo_and_load():
    """A coded shader's update callbacks may only FLAG the socket rebuild
    (needs_rebuild) and leave the topology to a one-shot timer. Blender
    pushes the edit's undo step BEFORE that timer runs, so the step holds
    the flag with the OLD sockets, and memfile undo brings it back without
    an update callback -- the only road to the timer. Redo (and an undo
    from any later step) left a node with stale sockets and a flag nobody
    would read; a file saved there carried it into the next session.
    Persistent undo_post / redo_post / load_post handlers re-arm it."""
    import ast
    import importlib
    import inspect
    import textwrap
    from . import fakebpy
    bpy = fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    events = _CODE_EVENTS
    scene = types.SimpleNamespace(name='Scene')
    text_a = types.SimpleNamespace(name='shader_a', as_string=lambda: _CODE_A)
    text_b = types.SimpleNamespace(name='shader_b', as_string=lambda: _CODE_B)

    def names(socks):
        return [s.name for s in socks]

    def node(tree=None):
        return (tree or bpy.data.materials[0].node_tree).nodes.get('Coded Shader')

    def queued():
        return timers.is_registered(SN._run_rebuilds)

    def whole(n, stripes=8.0):
        """The rebuilt node: the new source's sockets, the flag down, the
        links that still have somewhere to go."""
        return (not n.needs_rebuild and names(n.inputs) == ['Gain', 'Edge', 'Stripes']
                and names(n.outputs) == ['Color'] and n.inputs['Stripes'].default_value == stripes
                and [(l.from_node.name, l.from_socket.name) for l in n.inputs['Gain'].links] == [('Value', 'Value')]
                and [(l.to_node.name, l.to_socket.name) for l in n.outputs['Color'].links]
                == [('Material Output', 'Surface')])

    def stale(n):
        return n.needs_rebuild and n.language == 'HLSL' and names(n.inputs) == ['Gain', 'Tint']

    def state(n):
        return f'flag={n.needs_rebuild} lang={n.language} in={names(n.inputs)} queued={queued()}'

    with _code_bench(bpy, SN) as (handlers, timers):
        fn = SN._rearm_code_rebuilds
        check('register() puts the re-arm on undo_post, redo_post and load_post, once each',
              all(getattr(handlers, e).count(fn) == 1 for e in events))
        check('_rearm_code_rebuilds is a persistent handler (it survives File > Open)',
              hasattr(fn, '_bpy_persistent'), str(list(vars(fn).keys())))

        # ---- the edit, in Blender's order: callbacks, undo push, THEN the timer
        bpy.data.materials.append(_code_tree(SN, text_a))
        undo = _MemfileUndo(bpy)
        n = node()
        check('the node starts whole on the GLSL source', not n.needs_rebuild and names(n.inputs) == ['Gain', 'Tint'],
              state(n))
        undo.push()                                              # step 0
        n.source = text_b
        SN.HALCYON_CodeNode._source_changed(n, None)
        n.language = 'HLSL'
        SN.HALCYON_CodeNode._lang_changed(n, None)
        check('the update callbacks only flag: the sockets are untouched and ONE timer is queued',
              stale(n) and timers.fns.count(SN._run_rebuilds) == 1, state(n))
        undo.push()                                              # step 1: flagged, OLD sockets
        timers.pump()
        check('the timer rebuilds outside the step: new sockets, flag down, links kept',
              whole(n) and not queued(), state(n))
        n.inputs['Stripes'].default_value = 12.0
        undo.push()                                              # step 2: a later edit

        # ---- undo from the later step lands on the flagged one
        undo.restore(1)
        n = node()
        check('the restored step IS the flagged one, and the restore alone arms nothing (the 1.92.0 state)',
              stale(n) and not queued(), state(n))
        fakebpy.fire('undo_post', scene)
        check('undo_post schedules the rebuild of the flagged node', queued(), state(n))
        check('...and only schedules it: the handler itself changes no socket', stale(n), state(n))
        timers.pump()
        check('the scheduled rebuild leaves the node whole (the later edit undone, the Gain link kept)',
              whole(node()) and not queued(), state(node()))

        # ---- undo again: a clean step schedules nothing
        undo.restore(0)
        fakebpy.fire('undo_post', scene)
        n = node()
        check('a step with no flagged node schedules nothing',
              not queued() and not n.needs_rebuild and n.language == 'GLSL' and names(n.inputs) == ['Gain', 'Tint'],
              state(n))

        # ---- Ctrl+Shift+Z: the field's symptom
        undo.restore(1)
        fakebpy.fire('redo_post', scene)
        check('redo_post schedules the rebuild of the flagged node', queued() and stale(node()), state(node()))
        timers.pump()
        check('redo onto the flagged step ends whole', whole(node()) and not queued(), state(node()))
        undo.restore(2)
        fakebpy.fire('redo_post', scene)
        check('redo onto the later step keeps its own edit and schedules nothing',
              whole(node(), stripes=12.0) and not queued(), state(node()))

        # ---- File > Open of a file saved flagged, with a rebuild still queued
        undo.restore(1)
        SN._schedule_rebuild()
        check('a rebuild is queued when the load begins', queued() and SN._REBUILD_QUEUED[0])
        probe = lambda *_a: None                                 # noqa: E731
        handlers.load_post.append(probe)
        fakebpy.file_load('/tmp/flagged.blend')
        check('the load dropped the plain handler and kept the persistent re-arm',
              probe not in handlers.load_post and fn in handlers.load_post)
        check('load_post re-schedules although the dropped timer left its queued flag set',
              queued() and stale(node()), f'{state(node())} flag={SN._REBUILD_QUEUED[0]}')
        timers.pump()
        check('the loaded file ends whole', whole(node()) and not queued(), state(node()))

        # ---- a node group's tree is scanned too
        group = _code_tree(SN, text_a, name='Group').node_tree
        g = node(group)
        g.source, g.language, g.needs_rebuild = text_b, 'HLSL', True
        bpy.data.node_groups = [group]
        fakebpy.fire('undo_post', scene)
        check('a flagged node inside a node group is scheduled too', queued() and stale(g), state(g))
        timers.pump()
        check('...and rebuilt', whole(g), state(g))
        bpy.data.node_groups = []

        # ---- background: no main loop will ever fire a timer
        bpy.app.background = True
        undo.restore(1)
        fakebpy.fire('load_post', '/tmp/flagged.blend')
        check('in background the handler rebuilds at once and leaves no timer waiting',
              whole(node()) and not queued(), state(node()))
        bpy.app.background = False

        # ---- the Compile button's own undo step is whole
        undo.restore(1)
        n = node()
        op = SN.HALCYON_OT_compile_shader()
        op.node, op.report = n.name, (lambda *_a: None)
        ctx = types.SimpleNamespace(space_data=types.SimpleNamespace(edit_tree=n.id_data), active_node=None)
        got = op.execute(ctx)
        check('the Compile operator clears the flag as it rebuilds', got == {'FINISHED'} and whole(n),
              f'{got} {state(n)}')
        undo.push()                                              # the operator's REGISTER|UNDO step
        undo.restore(undo.at)
        fakebpy.fire('redo_post', scene)
        check('landing on the step the operator pushed schedules nothing', not queued() and whole(node()),
              state(node()))

        # ---- the rules the fix stands on, read from the code itself
        def calls(f):
            tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
            return sorted({ast.unparse(c.func) for c in ast.walk(tree) if isinstance(c, ast.Call)})

        topo = [c for f in (SN.HALCYON_CodeNode._lang_changed, SN.HALCYON_CodeNode._source_changed)
                for c in calls(f)
                if c.split('.')[-1] in ('new', 'clear', 'remove', 'compile_source', 'rebuild_sockets',
                                        '_run_rebuilds')]
        check('the update callbacks still only flag (no socket is made or cleared inside one)', not topo, str(topo))
        pushes = [c for f in (SN._run_rebuilds, SN._schedule_rebuild, SN._rearm_code_rebuilds,
                              SN.HALCYON_CodeNode.compile_source, SN.HALCYON_CodeNode.rebuild_sockets)
                  for c in calls(f) if 'bpy.ops' in c or 'undo' in c.lower()]
        check('the re-armed rebuild never pushes an undo step (one pushed after an undo would cut the redo '
              'stack and trap Ctrl+Z on the flagged step)', not pushes, str(pushes))
        check('needs_rebuild keeps its >= 40-character tooltip and its census reason',
              len(SN.PROP_TIPS[('HALCYON_CodeNode', 'needs_rebuild')]) >= 40
              and len(str(SN.HALCYON_CodeNode.__annotations__['needs_rebuild'].kw.get('description') or '')) >= 40)

        SN.unregister()
        check('unregister() takes the re-arm off all three lists',
              not any(fn in getattr(handlers, e) for e in events))


# ------------------------------- (13) a colour wired into a shader socket

_WIRED_CODE = '''
uniform vec3 baseColor = vec3(0.1, 0.9, 0.3);
in vec3 vPosition;
out vec4 Color;
void main() {
    float s = step(0.5, fract(vPosition.x * 2.0));
    Color = vec4(baseColor * (0.4 + 0.6 * s), 1.0);
}
'''


def _wired_source(kind, rgb=(0.9, 0.3, 0.1)):
    """(nodes, link, programs): one source node and the link off its
    COLOUR, VALUE or VECTOR output (the vector is the interpolated
    normal, so it varies per pixel and goes negative), or a Coded
    Shader's Color output."""
    if kind == 'colour':
        return ({'src': {'id': 'src', 'bl_idname': 'ShaderNodeRGB', 'props': {'value': [rgb[0], rgb[1], rgb[2], 1.0]},
                         'inputs': [], 'outputs': [{'name': 'Color', 'type': 'RGBA'}]}}, ['src', 0], {})
    if kind == 'value':
        return ({'src': {'id': 'src', 'bl_idname': 'ShaderNodeValue', 'props': {'value': 0.4},
                         'inputs': [], 'outputs': [{'name': 'Value', 'type': 'VALUE'}]}}, ['src', 0], {})
    if kind == 'vector':
        return ({'src': {'id': 'src', 'bl_idname': 'ShaderNodeTexCoord', 'props': {}, 'inputs': [],
                         'outputs': [{'name': 'Generated', 'type': 'VECTOR'}, {'name': 'Normal', 'type': 'VECTOR'},
                                     {'name': 'UV', 'type': 'VECTOR'}]}}, ['src', 1], {})
    from ..shaders.compiler import compile_shader
    return ({'src': {'id': 'src', 'bl_idname': 'HALCYON_CodeNode', 'props': {'source_text': _WIRED_CODE, 'language': 'GLSL'},
                     'inputs': [{'name': 'Base Color', 'type': 'VECTOR', 'uniform': 'baseColor',
                                 'default': [0.9, 0.15, 0.6], 'link': None}],
                     'outputs': [{'name': 'Color', 'key': 'Color', 'type': 'RGBA'}]}},
            ['src', 0], {'src': compile_shader(_WIRED_CODE)})


def _wired_out(nodes, surface_link):
    nodes = dict(nodes)
    nodes['out'] = {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
                    'inputs': [_sk('Surface', 'SHADER', None, surface_link)], 'outputs': []}
    return {'output': 'out', 'nodes': nodes}


def _wired_emission(nodes, link):
    """The explicit node Blender's conversion stands for: an Emission at
    Strength 1 whose Color takes the same link."""
    nodes = dict(nodes)
    nodes['em'] = {'id': 'em', 'bl_idname': 'ShaderNodeEmission', 'props': {},
                   'inputs': [_sk('Color', 'RGBA', [1.0, 1.0, 1.0, 1.0], link), _sk('Strength', 'VALUE', 1.0)],
                   'outputs': [{'name': 'Emission', 'type': 'SHADER'}]}
    return nodes, ['em', 0]


def _wired_two(nodes, link, idname):
    """A Diffuse BSDF and `link` through a Mix Shader (Fac 0.5) or an Add
    Shader: the second shader socket takes the link."""
    nodes = dict(nodes)
    nodes['dif'] = {'id': 'dif', 'bl_idname': 'ShaderNodeBsdfDiffuse', 'props': {},
                    'inputs': [_sk('Color', 'RGBA', [0.2, 0.3, 0.9, 1.0]), _sk('Roughness', 'VALUE', 0.0)],
                    'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}
    ins = [_sk('Shader', 'SHADER', None, ['dif', 0]), _sk('Shader', 'SHADER', None, link)]
    if idname == 'ShaderNodeMixShader':
        ins.insert(0, _sk('Fac', 'VALUE', 0.5))
    nodes['two'] = {'id': 'two', 'bl_idname': idname, 'props': {}, 'inputs': ins,
                    'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}
    return nodes, ['two', 0]


def _wired_master(nodes, diffuse=None, emit=None):
    """The road the refusal names: a Halcyon Shader in between, the chain
    in its Diffuse Color or its Self-Illumination."""
    nodes = dict(nodes)
    nodes['hal'] = {'id': 'hal', 'bl_idname': 'HALCYON_ShaderNode', 'props': {'model': 'PHONG', 'toon_steps': 2},
                    'inputs': [_sk('Diffuse Color', 'RGBA', [0.6, 0.6, 0.6, 1.0], diffuse), _sk('Diffuse Level', 'VALUE', 1.0),
                               _sk('Specular Color', 'RGBA', [1, 1, 1, 1]), _sk('Specular Level', 'VALUE', 0.4),
                               _sk('Glossiness', 'VALUE', 24.0), _sk('Ambient', 'VALUE', 1.0),
                               _sk('Self-Illumination', 'RGBA', [0, 0, 0, 1], emit), _sk('Opacity', 'VALUE', 1.0)],
                    'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}
    return nodes, ['hal', 0]


def _wired_scene(graph, programs=None, device='CPU'):
    """The demo scene at 128x96 with `graph` on the Ball (material 1)."""
    from ..core.scene import Material
    st = base_settings(128, 96, shadows=True, render_device=device)
    st.color_depth, st.dither, st.output_scale = '24', 'NONE', 'NONE'
    sc = demo_scene(st, with_texture=False)
    mat = Material(name='Wired', index=1, graph=graph)
    mat.programs = programs or {}
    sc.materials[1] = mat
    return sc, st


def _wired_cpu(graph, programs=None):
    sc, st = _wired_scene(graph, programs)
    return np.asarray(R.render(sc, st))


def _wired_plan(graph, programs=None):
    """(passes, why) of the deferred plan for `graph` on the Ball."""
    from ..gpu import shade as GSH
    from .test_r251_material import _job_for
    sc, st = _wired_scene(graph, programs)
    g, job = _job_for(sc, st)
    GSH._PLAN_CACHE.clear()
    passes, why, _atl = GSH.plan_frame(job, g)
    return passes, why


def test_colour_wired_into_a_shader_socket_is_an_emission_on_both_roads():
    """A colour (a value, a vector) output wired straight into the
    Material Output's Surface -- no shader node in between -- drew two
    pictures: `coerce(v, SHADER)` handed the CPU an EMPTY closure, so it
    shaded the material's fallback surface as if nothing were wired,
    while `assemble_frame` cast the same link into the pass's one colour
    chain and drew it as the albedo. The plan QUALIFIED: 1.69 apart over
    all 598 pixels of the demo ball. Blender's own reading is the rule
    now (an Emission of the value, Strength 1): the CPU shades it,
    bitwise the explicit node, on every shader socket. The deferred plan
    refused it by name; since the emission slot routing (item 21, the
    test after this one) a closure of emission lobes ALONE rides the
    pass's emission term, and what is refused by name here is the link
    BESIDE another kind of lobe -- one chain cannot be two slots."""
    from ..core import nodeeval as NE
    from ..gpu import shade as GSH
    from ..gpu import sky as GSKY
    from . import fakedevice
    from .test_r251_material import _job_for

    want = "'Wired': " + GSH.IMPLICIT_EMISSION_REFUSAL
    bare = _wired_cpu(_wired_out({}, None))
    sc0, st0 = _wired_scene(_wired_out({}, None))
    g0, _job0 = _job_for(sc0, st0)
    ball = (g0.tri >= 0) & (sc0.mesh.mat_index[np.maximum(g0.tri, 0)] == 1)
    check('the Ball covers the pixels the finding counted (598)', int(ball.sum()) == 598, str(int(ball.sum())))

    # ---- the three socket types straight into Surface
    for kind in ('colour', 'value', 'vector'):
        nodes, link, _pr = _wired_source(kind)
        wired = _wired_cpu(_wired_out(nodes, link))
        en, el = _wired_emission(nodes, link)
        check(f'a {kind} wired into Surface: the CPU frame is BITWISE the Emission node\'s (Strength 1, the same link in Color)',
              np.array_equal(wired, _wired_cpu(_wired_out(en, el))))
        check(f'a {kind} wired into Surface: no longer the frame of an unwired Surface socket (the 1.92.0 CPU answer)',
              float(np.abs(wired - bare)[ball].max()) > 0.25, str(float(np.abs(wired - bare)[ball].max())))
        check(f'a {kind} wired into Surface: every pixel off the Ball is bitwise the unwired frame',
              np.array_equal(wired[~ball], bare[~ball]))
        # (the plan's own answer for the lone link is item 21's test)
        # the road the refusal names qualifies and twins, in either socket
        for slot in ('emit', 'diffuse'):
            mn, ml = _wired_master(nodes, **{slot: link})
            sc, st = _wired_scene(_wired_out(mn, ml))
            d, nbad, _img, _cpu, mp, mwhy = _sim_vs_cpu(sc, st)
            where = 'Self-Illumination' if slot == 'emit' else 'Diffuse Color'
            check(f'a {kind} through a Halcyon Shader\'s {where}: the plan qualifies and the simulator frame is the CPU frame '
                  f'(max < 6e-3, no px > 1e-2)', mp is not None and d is not None and d < 6e-3 and nbad == 0,
                  str(mwhy if d is None else (d, nbad)))

    # ---- the colour ARRIVES, as light the surface gives off
    nodes, link, _pr = _wired_source('colour')
    lit = _wired_cpu(_wired_out(nodes, link))
    nodes_k, link_k, _pr = _wired_source('colour', rgb=(0.0, 0.0, 0.0))
    dark = _wired_cpu(_wired_out(nodes_k, link_k))
    gain = float(np.abs((lit - dark)[ball][:, :3] - np.array([0.9, 0.3, 0.1], f32)).max())
    check('the wired colour ARRIVES as itself: frame(colour) - frame(black) is the colour at every Ball pixel (1e-6)',
          gain < 1e-6, str(gain))
    under = float(np.abs(dark[ball][:, :3]).max())
    check('...over NOTHING: black wired in is a black Ball (the material\'s fallback diffuse was lit under the glow)',
          under == 0.0, str(under))
    check('...and the alpha stays opaque', float(lit[ball][:, 3].min()) == 1.0 and float(lit[ball][:, 3].max()) == 1.0)

    # ---- the text names what the user wired and where it shades
    for part in ('wired straight into a shader socket beside another kind of lobe', 'the link is an Emission of it',
                 "Blender's implicit conversion", 'ONE colour chain', 'this material shades on the CPU exactly',
                 'alone, the link rides the emission slot', 'a Halcyon Shader', 'Diffuse Color', 'Self-Illumination'):
        check(f'the refusal says "{part}"', part in GSH.IMPLICIT_EMISSION_REFUSAL)

    # ---- every other shader socket, BESIDE a Diffuse BSDF: the Mix and Add Shader inputs (refused by name); then a
    # Reroute on the way and a Coded Shader's output (the CPU law; their plan is item 21's)
    for label, idname in (('a Mix Shader input', 'ShaderNodeMixShader'), ('an Add Shader input', 'ShaderNodeAddShader')):
        tn, tl = _wired_two(nodes, link, idname)
        wired = _wired_cpu(_wired_out(tn, tl))
        en, el = _wired_emission(nodes, link)
        xn, xl = _wired_two(en, el, idname)
        check(f'a colour wired into {label}: the CPU frame is bitwise the Emission node\'s in that socket',
              np.array_equal(wired, _wired_cpu(_wired_out(xn, xl))))
        passes, why = _wired_plan(_wired_out(tn, tl))
        check(f'a colour wired into {label} beside a Diffuse BSDF: the plan refuses by name, word for word',
              passes is None and why == want, str(why))
    zn, zl = _wired_two(nodes, link, 'ShaderNodeMixShader')
    zn['two']['inputs'][0]['default'] = 0.0
    passes, why = _wired_plan(_wired_out(zn, zl))
    check('a colour wired into a Mix Shader input at Fac 0: refused on the lobe\'s PRESENCE (a weight is sampled, the wiring is a fact)',
          passes is None and why == want, str(why))
    rn = dict(nodes)
    rn['rr'] = {'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {}, 'inputs': [_sk('Input', 'RGBA', [0, 0, 0, 1], link)],
                'outputs': [{'name': 'Output', 'type': 'RGBA'}]}
    check('a colour through a Reroute into Surface: the CPU frame is the direct link\'s, bit for bit',
          np.array_equal(_wired_cpu(_wired_out(rn, ['rr', 0])), lit))
    cn, cl_, cprog = _wired_source('coded')
    coded = _wired_cpu(_wired_out(cn, cl_), cprog)
    en, el = _wired_emission(cn, cl_)
    check('a Coded Shader\'s Color wired into Surface: the CPU frame is bitwise the Emission node\'s',
          np.array_equal(coded, _wired_cpu(_wired_out(en, el), cprog)))
    check('...and the shader\'s own stripes reach the Ball', float(np.abs(coded - bare)[ball].max()) > 0.25)

    # ---- what does NOT become an emission
    check('link_closure: a closure passes through untouched', NE.link_closure(NE.Closure().add('DIFFUSE', 1.0), 4).items[0][0] == 'DIFFUSE')
    check('link_closure: an output with no value stays the empty closure', len(NE.link_closure(None, 4)) == 0)
    one = NE.link_closure(np.full((4, 4), 0.5, f32), 4)
    check('link_closure: a value becomes ONE lobe -- EMISSION, weight 1, strength 1, marked implicit',
          len(one) == 1 and one.items[0][0] == 'EMISSION' and bool(np.all(one.items[0][1] == 1.0))
          and bool(np.all(one.items[0][2]['strength'] == 1.0)) and one.items[0][2].get('implicit') is True)
    ev = NE.GraphEvaluator({'output': 'out', 'nodes': {'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
                            'inputs': [_sk('Surface', 'SHADER', [0.9, 0.3, 0.1, 1.0])], 'outputs': []}}}, NE.ShadeContext(4), {}, {})
    surf, _disp = ev.evaluate_surface()
    check('an UNLINKED shader socket stays empty whatever default a hand graph gave it (the link is the conversion)', len(surf) == 0)

    # ---- the controls: the roads on either side of the wiring are untouched
    sc, st = _wired_scene(_wired_out({}, None))
    d, nbad, _img, _cpu, cp, cwhy = _sim_vs_cpu(sc, st)
    check('control, an unwired Surface socket: the plan qualifies and the simulator frame is the CPU frame',
          cp is not None and d is not None and d < 6e-3 and nbad == 0, str(cwhy if d is None else (d, nbad)))
    dn = dict(nodes)
    dn['dif'] = {'id': 'dif', 'bl_idname': 'ShaderNodeBsdfDiffuse', 'props': {},
                 'inputs': [_sk('Color', 'RGBA', [1, 1, 1, 1], link), _sk('Roughness', 'VALUE', 0.0)],
                 'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}
    sc, st = _wired_scene(_wired_out(dn, ['dif', 0]))
    d, nbad, _img, _cpu, cp, cwhy = _sim_vs_cpu(sc, st)
    check('control, a Diffuse BSDF in between: the plan qualifies and the simulator frame is the CPU frame',
          cp is not None and d is not None and d < 6e-3 and nbad == 0, str(cwhy if d is None else (d, nbad)))
    en, el = _wired_emission(nodes, link)
    xn, xl = _wired_two(en, el, 'ShaderNodeMixShader')
    passes, why = _wired_plan(_wired_out(xn, xl))
    check('control, an explicit Emission node beside a Diffuse BSDF keeps the raw-lobe refusal, not the wiring\'s',
          passes is None and 'a raw EMISSION lobe' in str(why) and 'wired straight' not in str(why), str(why))

    # ---- the device road end to end, for the refused wiring: the GPU device's frame IS the CPU device's, and says why
    tn, tl = _wired_two(nodes, link, 'ShaderNodeMixShader')
    mixed = _wired_cpu(_wired_out(tn, tl))
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    sc, st = _wired_scene(_wired_out(tn, tl), device='GPU')
    buf = io.StringIO()
    with fakedevice.installed():
        with redirect_stdout(buf):
            gpu = np.asarray(R.render(sc, st))
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    check('the GPU device road draws the refused wiring\'s CPU frame bit for bit (the fake driver)', np.array_equal(gpu, mixed),
          str(float(np.abs(gpu - mixed).max())) if gpu.shape == mixed.shape else str(gpu.shape))
    check('...and prints the reason once, by name', buf.getvalue().count('[Halcyon GPU] shading on the CPU: ' + want) == 1,
          buf.getvalue()[-400:])

    # ---- the World Output's Surface is a shader socket too
    from ..core.scene import World

    def world_frame(graph):
        stw = base_settings(64, 48)
        scw = demo_scene(stw, with_texture=False)
        scw.world = World()
        scw.world.graph = graph
        return np.asarray(R.render(scw, stw)), scw, stw
    wn = {'src': dict(nodes['src'], props={'value': [0.15, 0.35, 0.8, 1.0]})}
    w_out = {'id': 'w', 'bl_idname': 'ShaderNodeOutputWorld', 'props': {}, 'outputs': []}
    wired_w, scw, stw = world_frame({'output': 'w', 'nodes': dict(wn, w=dict(w_out, inputs=[_sk('Surface', 'SHADER', None, ['src', 0])]))})
    bg = {'id': 'bg', 'bl_idname': 'ShaderNodeBackground', 'props': {},
          'inputs': [_sk('Color', 'RGBA', [0, 0, 0, 1], ['src', 0]), _sk('Strength', 'VALUE', 1.0)],
          'outputs': [{'name': 'Background', 'type': 'SHADER'}]}
    node_w, _s, _t = world_frame({'output': 'w', 'nodes': dict(wn, bg=bg, w=dict(w_out, inputs=[_sk('Surface', 'SHADER', None, ['bg', 0])]))})
    check('a colour wired into the World Output\'s Surface: the CPU frame is bitwise the Background node\'s at Strength 1',
          np.array_equal(wired_w, node_w))
    sky = wired_w[-6:, :, :3].reshape(-1, 3).mean(0)
    check('...and the colour is the sky', bool(np.allclose(sky, [0.15, 0.35, 0.8], atol=0.02)), str(np.round(sky, 3)))
    check('...which the GPU sky pass refuses by name (the node road)',
          GSKY.refusal(scw, stw) == 'the world node graph is evaluated on the CPU', str(GSKY.refusal(scw, stw)))


#: the reported source: `nothing` is declared nowhere
_CODE_UNDECLARED = """\
uniform float gain = 1.0;

out vec4 Color;

void main() {
    Color = vec4(nothing, 0.05, gain, 1.0);
}
"""


class _Layout:
    """node.draw_buttons' layout: every label it draws, in order."""

    def __init__(self, seen=None):
        self.seen = [] if seen is None else seen
        self.alert = False

    def row(self, **_kw):
        return _Layout(self.seen)

    box = column = row

    def prop(self, *_a, **_kw):
        pass

    def operator(self, *_a, **_kw):
        return types.SimpleNamespace()

    def label(self, text='', icon='NONE'):
        self.seen.append((text, icon))


def test_code_node_name_errors_are_compile_errors():
    """An identifier nothing declares was accepted by the Coded Shader
    compiler and failed only when the program ran: the node's error box
    stayed empty on Compile, the exporter filed the program and warned of
    nothing, and at shading time the evaluator caught the exception and the
    node's outputs read zeros. On the GPU road the plan's probe refused the
    whole frame when a probed lane reached the name -- and qualified it
    when none did, handing the driver the text as written. The name is a
    compile error now (shaders/names.py): in the box, in the export's
    warnings, and with no program there is nothing to run and nothing to
    inline."""
    import importlib
    from . import fakebpy
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    from .. import export as EX
    from ..core import raster
    from ..core.nodeeval import GraphEvaluator
    from ..gpu import device as DV
    from ..gpu import shade as GSH
    from ..shaders.compiler import try_compile
    from .scenebuild import add_coded_floor
    from .test_render import _ctx

    want = "line 6: undeclared identifier 'nothing'"
    good = types.SimpleNamespace(name='good', as_string=lambda: _CODE_A)
    bad = types.SimpleNamespace(name='bad', as_string=lambda: _CODE_UNDECLARED)
    mended = types.SimpleNamespace(name='mended',
                                   as_string=lambda: _CODE_UNDECLARED.replace('nothing', 'gain * 0.5'))

    def names(socks):
        return [s.name for s in socks]

    def links(n):
        return ([(l.from_node.name, l.from_socket.name) for l in n.inputs['Gain'].links],
                [(l.to_node.name, l.to_socket.name) for l in n.outputs['Color'].links])

    def boxed(n):
        lay = _Layout()
        n.draw_buttons(None, lay)
        return [text for text, icon in lay.seen if icon == 'ERROR']

    # ---- the node: Compile puts the error in the box and keeps the sockets
    tree = _code_tree(SN, good).node_tree
    n = tree.nodes.get('Coded Shader')
    wired = links(n)
    check('the node starts whole: no error, the good source\'s sockets, both links',
          n.error == '' and boxed(n) == [] and names(n.inputs) == ['Gain', 'Tint']
          and wired == ([('Value', 'Value')], [('Material Output', 'Surface')]), f'{n.error!r} {names(n.inputs)}')
    n.source = bad
    said = []
    op = SN.HALCYON_OT_compile_shader()
    op.node, op.report = n.name, (lambda kind, text: said.append((kind, text)))
    ctx = types.SimpleNamespace(space_data=types.SimpleNamespace(edit_tree=tree), active_node=None)
    got = op.execute(ctx)
    check('Compile on a source with an undeclared identifier is cancelled and reports it by name and line',
          got == {'CANCELLED'} and said == [({'ERROR'}, want)], f'{got} {said}')
    check('the node\'s error box shows that line', n.error == want and boxed(n) == [want], f'{n.error!r} {boxed(n)}')
    check('...and the sockets are left as they were, links and all (no program, nothing to rebuild from)',
          names(n.inputs) == ['Gain', 'Tint'] and names(n.outputs) == ['Color'] and links(n) == wired,
          f'{names(n.inputs)} {links(n)}')
    check('the rebuild timer\'s road (compile_source) answers the same', n.compile_source() is None and n.error == want)

    # ---- the export: no program is filed, the warning names node, name and line
    twin = _code_coded(SN, tree, 'Good Shader', good)
    programs, warnings = {}, []
    graph = EX.serialize_tree(tree, {}, programs, warnings)
    check('serialize_tree files the good node\'s program and none for the node that does not compile',
          sorted(programs) == ['Good Shader'] and twin.error == '', str(sorted(programs)))
    check('...and the export warns, naming the node, the identifier and the line',
          warnings == [f'Coded Shader: {want}'], str(warnings))

    # ---- shading time: the node reads zeros with NOTHING for the evaluator to catch
    ev = GraphEvaluator(graph, _ctx(), programs=programs)
    col = ev.eval_output('Coded Shader', 0)
    check('at shading time the node reads zeros and the evaluator records no error (it used to catch '
          'ShaderError: unknown identifier per batch)',
          col is not None and not np.any(col) and not ev.unsupported and not ev.errors,
          f'{sorted(ev.unsupported)} {ev.errors}')

    # ---- mending the source clears the box and rebuilds
    n.source = mended
    said[:] = []
    got = op.execute(ctx)
    check('the mended source compiles: the box is empty and the sockets follow the new declarations',
          got == {'FINISHED'} and n.error == '' and boxed(n) == [] and names(n.inputs) == ['Gain']
          and links(n) == wired, f'{got} {n.error!r} {names(n.inputs)} {links(n)}')

    # ---- the GPU road. A name behind a branch the sixteen probe points miss used to qualify the frame
    # and ride into the pass as written (here `vUV`, which the frame shader itself declares: a driver
    # compiles that text and draws the full-screen quad's UV where the CPU zeroes the node)
    strip = ('in vec2 vScreenUV;\nout vec4 Color;\nvoid main() {\n    Color = vec4(0.2, 0.6, 0.9, 1.0);\n'
             '    if (vScreenUV.x > 0.5 && vScreenUV.x < 0.53) { Color = vec4(vUV, 0.0, 1.0); }\n}\n')
    prog, err = try_compile(strip)
    check('a varying read without its declaration, behind a branch, is a compile error that says what to write',
          prog is None and err == "line 5: undeclared identifier 'vUV' (declare it: in vec2 vUV;)", repr(err))
    w, h = 96, 72
    st = base_settings(w, h, shadows=True)
    st.color_depth, st.dither, st.output_scale = '24', 'NONE', 'NONE'
    sc = add_coded_floor(demo_scene(st, with_texture=False))
    code = sc.materials[0].graph['nodes']['code']
    code['props']['source_text'], code['inputs'] = strip, []
    sc.materials[0].programs = {}                # what the exporter files for a source that does not compile
    cpu = R.render(sc, st)
    view, _proj, vp, eye = R.camera_matrices(sc.camera, w, h)
    g = raster.GBuffer(w, h)
    raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, w, h, gbuf=g)
    job = R.ShadeJob(sc, st, {}, None, view, eye, w, h)
    GSH._PLAN_CACHE.clear()
    passes, why, atlases = GSH.plan_frame(job, g)
    check('the frame still qualifies for the GPU: the node is zeros there, as on the CPU', passes is not None, str(why))
    if passes is not None:
        texts = [x for ps in passes for x in ps if isinstance(x, str) and 'void main' in x]
        check('no pass carries the coded text (the unresolved name never reaches a driver)',
              bool(texts) and not any('vScreenUV' in t or '_cncode_' in t for t in texts))
        img, _hit = GSH.simulate(job, g, passes, atlases)
        cov = g.tri >= 0
        d = float(np.abs(img[cov] - cpu[cov][:, :3]).max())
        check('...and the simulated GPU frame is the CPU frame', d < 6e-3, f'max {d:.5f}')
    GSH._PLAN_CACHE.clear()

    # ---- the pre-flight every dynamic pass crosses is the same front-end: a pass text that names
    # something undeclared in a branch is refused before the driver, with the name and its line
    stray = 'in vec2 vUV;\nout vec4 fragColor;\nvoid main() {\n    fragColor = vec4(vUV, 0.0, 1.0);\n' \
            '    if (vUV.x > 2.0) { fragColor = vec4(hal_missing); }\n}\n'
    pre = DV.preflight('Stray', stray)
    check('device.preflight refuses a pass that names something undeclared',
          pre is not None and "line 5: undeclared identifier 'hal_missing'" in pre and 'refused before the driver' in pre,
          str(pre))
    check('...and lets the same pass through once the name is declared',
          DV.preflight('Stray', 'uniform float hal_missing;\n' + stray) is None)


#: the shadow atlas sampler's declaration, as a line of a pass
_SHADOWPACK_LINE = 'uniform sampler2D hal_shadowpack;'


def _shadow_plan(edit=None, size=(48, 36), **kw):
    """The demo scene's deferred plan with shadows ON -- its SUN and its
    POINT both cast, both MAP unless `edit(scene)` or the settings say
    otherwise: (passes, why, job, gbuf, atlases, scene, settings). The BVH
    rides on the job by render()'s own rule for ray shadows, so a RAY
    lamp plans its traversal."""
    from ..gpu import shade as GSH
    st = base_settings(size[0], size[1], **dict({'shadows': True}, **kw))
    st.color_depth, st.dither, st.output_scale = '24', 'NONE', 'NONE'
    sc = demo_scene(st, with_texture=False)
    if edit is not None:
        edit(sc)
    traced = st.shadows and (st.shadow_default == 'RAY' or R._per_light_ray_shadows(sc, st))
    with redirect_stdout(io.StringIO()):
        g, job = _job_for(sc, st, bvh=R._cached_bvh(sc, sc.mesh) if traced else None)
        GSH._PLAN_CACHE.clear()
        passes, why, atlases = GSH.plan_frame(job, g)
    GSH._PLAN_CACHE.clear()
    return passes, why, job, g, atlases, sc, st


def _shadow_fns(src, ray=False):
    """The lamps whose shadow function a pass DEFINES: the mapped ones
    (three arguments, the atlas fetch), or with `ray` the traced ones
    (a fourth, the distance)."""
    import re
    tail = r', float dist\)' if ray else r'\)'
    return [int(i) for i in re.findall(r'^float hal_shadow_vis(\d+)\(vec3 P, vec3 N, vec3 L' + tail + r'\s*$', src, re.M)]


def _declared_twice(src):
    """The names a text declares as a global `uniform` more than once --
    what a strict GLSL front-end calls a redefinition (the text-level
    stand-in for glslang, which the suite does not have). Whole lines,
    comments aside, any number of declarations to a line: the same lines
    `device.strip_declarations` reads."""
    import re
    names = []
    for line in str(src).splitlines():
        names += re.findall(r'(?:^|;)\s*uniform\s+\w+\s+(\w+)\s*(?=;)', line.split('//', 1)[0])
    return sorted({n for n in names if names.count(n) > 1})


def _as_1_92_declared(src):
    """A pass as 1.92.0 wrote it: no declaration ahead of the shadow
    functions, one opening EACH mapped lamp's own."""
    import re
    body = src.replace(_SHADOWPACK_LINE + '\n\n', '', 1)
    return re.sub(r'^(float hal_shadow_vis\d+\(vec3 P, vec3 N, vec3 L\))\s*$', _SHADOWPACK_LINE + r'\n\1', body, flags=re.M)


def _driver_handover(src, binds, createinfo):
    """What `gpu/device._compile_dynamic_miss` hands a driver for a
    material pass, over a stand-in `gpu` module: (error, fragment text,
    [(slot, sampler)]). With `createinfo` the module has
    GPUShaderCreateInfo (every current Blender); without, the legacy
    `GPUShader(vertex, fragment)` constructor is the only road left. The
    spec is the one `gpu/shade` builds for a material pass."""
    from ..gpu import device as DV
    got = {'fragment': None, 'samplers': []}

    class _Info:
        def vertex_in(self, *_a):
            pass

        vertex_out = fragment_out = push_constant = vertex_source = vertex_in

        def sampler(self, slot, _kind, name):
            got['samplers'].append((slot, name))

        def fragment_source(self, text):
            got['fragment'] = text

    def _legacy(_vertex, fragment):
        got['fragment'] = fragment
        return object()

    gpu = types.ModuleType('gpu')
    gpu.types = types.SimpleNamespace(GPUShader=_legacy)
    gpu.shader = types.SimpleNamespace(create_from_info=lambda _info: object())
    if createinfo:
        gpu.types.GPUShaderCreateInfo = _Info
        gpu.types.GPUStageInterfaceInfo = lambda _name: types.SimpleNamespace(smooth=lambda *_a: None)
    spec = {'samplers': ['hal_gb_ids', 'hal_gb_attrs', 'hal_gb_tris'] + list(binds.get('samplers', ())),
            'floats': ['hal_attr_side', 'hal_slot_count', 'hal_tri_side'] + list(binds.get('frame_uniforms', ())),
            'vec3': ['hal_eye', 'hal_cam_right', 'hal_cam_up', 'hal_cam_back']}
    key = ('HAL_SHADOWPACK_HANDOVER', hash(src))
    absent = object()
    saved_mod = sys.modules.get('gpu', absent)
    saved = {k: DV._STATE[k] for k in ('checked', 'available', 'reason')}
    try:
        sys.modules['gpu'] = gpu
        DV._STATE.update(checked=True, available=True, reason='a stand-in driver')
        _shader, err = DV._compile_dynamic_miss(key, 'HAL_TMAT', src, spec)
    finally:
        DV._STATE.update(saved)
        DV._STATE['shaders'].pop(key, None)
        if saved_mod is absent:
            sys.modules.pop('gpu', None)
        else:
            sys.modules['gpu'] = saved_mod
    return err, got['fragment'], got['samplers']


def test_shadow_atlas_sampler_is_declared_once_per_pass():
    """Every mapped lamp reads ONE combined shadow atlas, `hal_shadowpack`,
    and `_shadow_function` opened each lamp's `hal_shadow_vis<i>` with its
    own `uniform sampler2D hal_shadowpack;` -- so the raw text of a pass
    under two shadowed lamps (the demo scene: a SUN and a POINT, both
    MAP) declared the sampler twice, and a strict front-end refuses the
    second as a redefinition (glslang 15.1: `'hal_shadowpack' :
    redefinition`). `strip_declarations` takes every such line off on the
    CreateInfo road, so current Blender builds never saw it; the legacy
    `GPUShader(vertex, fragment)` fallback hands the driver the raw text.
    Halcyon's own front-end accepts the redeclaration, the pre-flight
    counts function bodies only, and the strict gate planned every scene
    with shadows off. The assembler declares it once now
    (`gpu/material.SHADOWPACK_DECL`), ahead of the first function that
    fetches from it, however many lamps cast."""
    import ast
    import inspect
    import re
    import textwrap
    from ..core.scene import Light
    from ..gpu import device as DV
    from ..gpu import material as GM
    from ..gpu import shade as GSH
    from ..shaders.compiler import try_compile

    def spot(k):
        return Light(type='SPOT', name=f'Spot {k}', position=(0.5 - k, -3.0, 5.0), direction=(-0.1, 0.5, -0.85),
                     color=(1.0, 0.9, 0.8), energy=300.0, shadow='MAP', spot_size=1.0)

    def more(n):
        def edit(sc):
            sc.lights += [spot(k) for k in range(n)]
        return edit

    def point_traced(sc):
        sc.lights[1].shadow = 'RAY'

    def sun_traced(sc):
        sc.lights[0].shadow = 'RAY'

    def texts(passes):
        return [(name, src, binds) for _mi, name, src, binds in passes]

    def count(src):
        return len(re.findall(r'^\s*uniform\s+sampler2D\s+hal_shadowpack\s*;', src, re.M))

    decl = getattr(GM, 'SHADOWPACK_DECL', None)
    check('the assembler has the declaration to write, and it is that one line (`gpu/material.SHADOWPACK_DECL`)',
          decl == _SHADOWPACK_LINE + '\n', repr(decl))

    # ---- the report: the demo scene, shadows on -- two mapped lamps
    passes, why, job, g, atlases, sc, st = _shadow_plan()
    check('the demo scene with shadows on qualifies for the deferred road', passes is not None, str(why))
    if passes is None:
        return
    demo = texts(passes)
    check('it plans its three material passes, each defining a mapped shadow function for BOTH lamps (the SUN and the POINT)',
          [n for n, _s, _b in demo] == ['Floor', 'Ball', 'Box'] and all(_shadow_fns(s) == [0, 1] for _n, s, _b in demo),
          str([(n, _shadow_fns(s)) for n, s, _b in demo]))
    check('every pass declares the atlas sampler exactly ONCE (it was once per shadowed lamp: twice here)',
          [count(s) for _n, s, _b in demo] == [1, 1, 1], str([count(s) for _n, s, _b in demo]))
    check('...as the line `uniform sampler2D hal_shadowpack;`, alone on its line',
          all(s.splitlines().count(_SHADOWPACK_LINE) == 1 for _n, s, _b in demo))
    check('...ahead of the first function that fetches from it (declaration before use, in file order)',
          all(0 < s.find(_SHADOWPACK_LINE) < s.find('float hal_shadow_vis0(') < s.find('texelFetch(hal_shadowpack')
              for _n, s, _b in demo))
    check('...and both lamps\' functions still fetch from it',
          all(s.count('texelFetch(hal_shadowpack') >= 2 for _n, s, _b in demo))
    check('the sampler is listed once in each pass\'s binds, as before',
          all(list(b['samplers']).count('hal_shadowpack') == 1 for _n, _s, b in demo),
          str([list(b['samplers']) for _n, _s, b in demo]))
    check('no pass declares ANY uniform twice (the text-level reading of a strict front-end\'s "redefinition")',
          all(_declared_twice(s) == [] for _n, s, _b in demo), str([_declared_twice(s) for _n, s, _b in demo]))
    check('the frame still uploads the one packed atlas under that name',
          sorted(k for k in atlases if k.startswith('hal_shadow')) == ['hal_shadowpack'], str(sorted(atlases)))

    # ---- a SIZED lamp (R254): its mapped function is written by another
    # module, gpu/softmap.py -- the measured-penumbra lookup a lamp with a
    # size takes from Samples 2 up. That text opened with its own copy of
    # the declaration, so beside the assembler's one a pass declared the
    # sampler twice with one sized lamp and three times with two
    def sized(*which):
        def edit(sc):
            for k in which:
                sc.lights[k].radius = 0.25
                sc.lights[k].shadow_samples = 4
        return edit

    for label, edit in (('the POINT sized', sized(1)), ('both lamps sized', sized(0, 1))):
        planned = _shadow_plan(edit)[0]
        soft = texts(planned) if planned is not None else []
        check(f'{label}: the scene still qualifies and every pass takes the sized lookup (`hal_sm_*`)',
              bool(soft) and all('hal_sm_' in s for _n, s, _b in soft), str(planned is None))
        check(f'{label}: every pass still declares the atlas sampler exactly once, and no uniform twice',
              bool(soft) and all(count(s) == 1 and _declared_twice(s) == [] for _n, s, _b in soft),
              str([(count(s), _declared_twice(s)) for _n, s, _b in soft]))
    gpu_dir = os.path.dirname(os.path.abspath(GM.__file__))
    writers = []
    for fname in sorted(os.listdir(gpu_dir)):
        if not fname.endswith('.py'):
            continue
        with open(os.path.join(gpu_dir, fname), encoding='utf-8') as fh:
            mod = ast.parse(fh.read())
        docs = {id(n.body[0].value) for n in ast.walk(mod)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        writers += [fname for n in ast.walk(mod)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
                    and re.search(r'uniform\s+sampler2D\s+hal_shadowpack\s*;', n.value)]
    check('one string under gpu/ writes the declaration: SHADOWPACK_DECL in material.py (no emitter carries a copy)',
          writers == ['material.py'], str(writers))

    # ---- however many lamps cast, and whatever else shadows them
    for label, edit, kw, mapped, traced in (
            ('three mapped lamps', more(1), {}, [0, 1, 2], []),
            ('eight mapped lamps', more(6), {}, list(range(8)), []),
            ('one mapped lamp beside a traced one (Per Light)', point_traced, {'shadow_default': 'PER_LIGHT'}, [0], [1]),
            ('a traced lamp ahead of the one mapped lamp (Per Light)', sun_traced, {'shadow_default': 'PER_LIGHT'}, [1], [0]),
            ('two traced lamps (Ray)', None, {'shadow_default': 'RAY'}, [], [0, 1])):
        p2, why2 = _shadow_plan(edit, size=(24, 18), **kw)[:2]
        check(f'{label}: the plan qualifies', p2 is not None, str(why2))
        if p2 is None:
            continue
        t2 = texts(p2)
        check(f'{label}: every pass defines exactly those shadow functions',
              all(_shadow_fns(s) == mapped and _shadow_fns(s, ray=True) == traced for _n, s, _b in t2),
              str([(_shadow_fns(s), _shadow_fns(s, ray=True)) for _n, s, _b in t2]))
        want = 1 if mapped else 0
        check(f'{label}: the sampler is declared {"once" if want else "nowhere"} and listed {"once" if want else "nowhere"}',
              all(count(s) == want and list(b['samplers']).count('hal_shadowpack') == want for _n, s, b in t2),
              str([(count(s), list(b['samplers']).count('hal_shadowpack')) for _n, s, b in t2]))
        if mapped:
            check(f'{label}: ...ahead of the first fetch, whichever lamp makes it',
                  all(0 < s.find(_SHADOWPACK_LINE) < s.find('texelFetch(hal_shadowpack') for _n, s, _b in t2))
        check(f'{label}: no uniform is declared twice', all(_declared_twice(s) == [] for _n, s, _b in t2),
              str([_declared_twice(s) for _n, s, _b in t2]))
        if not mapped:
            check(f'{label}: the text never names the atlas', all('hal_shadowpack' not in s for _n, s, _b in t2))
    for label, kw in (('at the vertex rate (the corners carry the shadowed light)', {'shading_rate': 'VERTEX'}),
                      ('with shadows off', {'shadows': False})):
        p3, why3 = _shadow_plan(size=(24, 18), **kw)[:2]
        check(f'{label}: the plan qualifies and no pass names the atlas, in its text or in its binds',
              p3 is not None and all('hal_shadowpack' not in s and 'hal_shadowpack' not in b['samplers']
                                     and _shadow_fns(s) == [] for _n, s, b in texts(p3)), str(why3))

    # ---- the 1.92.0 text put back, so the checks can tell -- and so the picture is known not to move
    old = [(n, _as_1_92_declared(s), b) for n, s, b in demo]
    check('the 1.92.0 text put back declares it once per lamp, and the text-level check names it',
          [count(s) for _n, s, _b in old] == [2, 2, 2] and all(_declared_twice(s) == ['hal_shadowpack'] for _n, s, _b in old),
          str([(count(s), _declared_twice(s)) for _n, s, _b in old]))
    check('...which the pre-flight every pass crosses lets through (function bodies are all it counts; Halcyon\'s own '
          'front-end takes a redeclared uniform) -- why no headless check saw it',
          all(DV.duplicate_definitions(s) == [] and DV.preflight(n, s) is None for n, s, _b in old))
    lines = [[ln for ln in DV.strip_declarations(s).splitlines() if ln.strip()] for _n, s, _b in demo]
    check('the CreateInfo road\'s text is unmoved: stripped, each pass is line for line the stripped 1.92.0 text',
          lines == [[ln for ln in DV.strip_declarations(s).splitlines() if ln.strip()] for _n, s, _b in old])
    check('...and holds no declaration at all (the interface declares the sampler)',
          all(not re.search(r'^\s*(?:uniform|in|out)\s+\w', DV.strip_declarations(s), re.M) for _n, s, _b in demo))
    with redirect_stdout(io.StringIO()):
        cpu = np.asarray(R.render(sc, st))
        img, hit = GSH.simulate(job, g, passes, atlases)
        img_old, hit_old = GSH.simulate(job, g, [(mi, n, s, b) for (mi, _n, _s, _b), (n, s, b) in zip(passes, old)], atlases)
    check('the simulator draws the once-declared passes', img is not None, str(hit))
    check('...and the 1.92.0 text\'s frame is that frame bit for bit (a declaration moves no value)',
          img is not None and img_old is not None and np.array_equal(img, img_old), str(hit_old))
    if img is not None:
        cov = g.tri >= 0
        d = np.abs(img[cov] - cpu[cov][:, :3])
        check('...which is the CPU frame, shadows and all (max < 6e-3, no px > 1e-2)',
              float(d.max()) < 6e-3 and int((d.max(axis=1) > 1e-2).sum()) == 0, f'max {float(d.max()):.5f}')

    # ---- what each road hands the driver
    for name, src, binds in demo[:1]:
        err, frag, _samplers = _driver_handover(src, binds, createinfo=False)
        check('the legacy constructor is handed the planned text itself -- the raw text, one declaration',
              err is None and frag == src and count(frag) == 1, str(err))
        err, frag, samplers = _driver_handover(src, binds, createinfo=True)
        names = [nm for _slot, nm in samplers]
        check('CreateInfo is handed the stripped text: the fetches, and no declaration of the sampler',
              err is None and frag == DV.strip_declarations(src) and count(frag) == 0
              and frag.count('texelFetch(hal_shadowpack') == src.count('texelFetch(hal_shadowpack'), str(err))
        check('...and the sampler once, in the slot its place in the list gives it (the three G-buffer samplers first)',
              names == ['hal_gb_ids', 'hal_gb_attrs', 'hal_gb_tris'] + list(binds['samplers'])
              and names.count('hal_shadowpack') == 1 and [slot for slot, _nm in samplers] == list(range(len(names))),
              str(samplers))
        err, frag, _samplers = _driver_handover(_as_1_92_declared(src), binds, createinfo=False)
        check('the 1.92.0 text reached the legacy constructor with BOTH declarations (the text glslang refuses)',
              err is None and count(frag) == 2)

    # ---- the strict front-end itself, where there is one (tests/glsl_strict.py is the gate; the suite has no glslang)
    from . import glsl_strict as GS
    if GS._glslang() is None:
        print('  note HALCYON_GLSLANG is not set: the strict front-end did not run on the shadowed passes')
    else:
        said = [GS.compile_source(s) for _n, s, _b in demo]
        check('glslang compiles each shadowed pass as raw text (strict GLSL 4.30)', all(ok for ok, _msg in said),
              '; '.join(msg[:160] for ok, msg in said if not ok))
        said = [GS.compile_source(s) for _n, s, _b in old]
        check('...and refuses the 1.92.0 text of each as a redefinition of the sampler',
              all(not ok and "'hal_shadowpack' : redefinition" in msg for ok, msg in said),
              '; '.join(msg[:160] for _ok, msg in said))

    # ---- the rule, read from the code
    fn = ast.parse(textwrap.dedent(inspect.getsource(GM._shadow_function)))
    said = [c.value for c in ast.walk(fn) if isinstance(c, ast.Constant) and isinstance(c.value, str)][1:]
    check('`_shadow_function` writes no declaration of its own: no string in it says `uniform` (its docstring aside)',
          bool(said) and not any('uniform' in t for t in said), str([t for t in said if 'uniform' in t]))
    asm = inspect.getsource(GM.assemble_frame)
    check('`assemble_frame` appends SHADOWPACK_DECL in one place, ahead of the loop that writes the functions, and lists the '
          'sampler in one place',
          asm.count('SHADOWPACK_DECL') == 1 and asm.count("'hal_shadowpack'") == 1
          and 0 < asm.find('SHADOWPACK_DECL') < asm.find('_shadow_function(i, smeta, consts)'))
    one = 'uniform sampler2D hal_shadowpack;\nuniform sampler2D hal_other; uniform float hal_k;  // note\n' \
          'float hal_f() { return hal_k; }\n'
    check('the text-level check reads whole lines the way `strip_declarations` does: comments aside, any number to a line',
          _declared_twice(one) == [] and _declared_twice(one + '  uniform sampler2D hal_other;  // again\n') == ['hal_other']
          and _declared_twice(one + 'uniform float hal_x; uniform float hal_k;\n') == ['hal_k']
          and _declared_twice(one + '// uniform float hal_k;\n') == [])
    check('...and Halcyon\'s front-end does take the redeclared sampler (the simulator could never have caught it)',
          try_compile('uniform sampler2D hal_a;\nuniform sampler2D hal_a;\nuniform vec2 vUV;\nout vec4 Color;\n'
                      'void main() { Color = texelFetch(hal_a, ivec2(0, 0), 0); }\n', 'GLSL')[0] is not None)


_CODE_MISSPELLED = """\
uniform float gain = 1.0;

in vec3 vNormals;

out vec4 Color;

void main() {
    Color = vec4(vNormals * gain, 1.0);
}
"""

_CODE_SHADERTOY = """\
uniform float gain = 1.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    fragColor = vec4(fragCoord, gain, 1.0);
}
"""


def test_code_node_compiles_what_it_runs():
    """Six sources the Coded Shader compiler accepted and the program then
    refused or got wrong, as the node, the exporter, the evaluator and the
    pre-flight meet them. The front-end's own pins are in test_shaders; this
    is the same fix where the user sees it: the warning box that could
    never show a line, the error box for a call with the wrong count or two
    widths that cannot be combined, the output socket of a Shadertoy entry
    point, and the pass the pre-flight now stops before a driver does."""
    import importlib
    from . import fakebpy
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    from .. import export as EX
    from ..core.nodeeval import GraphEvaluator
    from ..gpu import device as DV
    from ..gpu import emit as EM
    from .test_render import _ctx

    def text(body, name='t'):
        return types.SimpleNamespace(name=name, as_string=lambda: body)

    def names(socks):
        return [s.name for s in socks]

    def boxed(n, icon):
        lay = _Layout()
        n.draw_buttons(None, lay)
        return [t for t, i in lay.seen if i == icon]

    def compile_(n, tree):
        said = []
        op = SN.HALCYON_OT_compile_shader()
        op.node, op.report = n.name, (lambda kind, t: said.append((kind, t)))
        ctx = types.SimpleNamespace(space_data=types.SimpleNamespace(edit_tree=tree), active_node=None)
        return op.execute(ctx), said

    tree = _code_tree(SN, text(_CODE_A)).node_tree
    n = tree.nodes.get('Coded Shader')
    warning = "unknown input 'vNormals': bound to zero"

    # ---- the warning box: it had a property, a draw branch and nothing that ever filled it
    n.source = text(_CODE_MISSPELLED)
    got, said = compile_(n, tree)
    check('a misspelled input compiles (it is not an error) and Compile finishes',
          got == {'FINISHED'} and n.error == '' and names(n.inputs) == ['Gain'], f'{got} {said} {n.error!r}')
    check('...and the node\'s warning box names it: the input reads zero',
          n.warn == warning and boxed(n, 'INFO') == [warning] and boxed(n, 'ERROR') == [],
          f'{n.warn!r} {boxed(n, "INFO")}')
    n.source = text(_CODE_MISSPELLED.replace('vNormals', 'vNormal'))
    got, said = compile_(n, tree)
    check('the name spelled as the table has it: the box is empty again',
          got == {'FINISHED'} and n.warn == '' and boxed(n, 'INFO') == [], f'{got} {n.warn!r}')

    # ---- the error box: the wrong count and the two widths, with their lines
    n.source = text(_CODE_MISSPELLED)
    compile_(n, tree)
    refused = [
        ('a call with one argument too many',
         'out vec4 Color;\nfloat f(float a) { return a * 2.0; }\nvoid main() {\n    Color = vec4(f(1.0, 2.0));\n}\n',
         'line 4: f() takes 1 argument, got 2'),
        ('two vector widths that cannot be combined',
         'out vec4 Color;\nvoid main() {\n    vec2 a = vec2(1.0);\n    vec3 b = vec3(2.0);\n'
         '    Color = vec4(a + b, 1.0);\n}\n',
         'line 5: cannot combine vec2 with vec3'),
    ]
    for what, body, want in refused:
        n.warn = warning                     # the last good program's line, as the node held it
        n.source = text(body)
        got, said = compile_(n, tree)
        check(f'{what}: Compile is cancelled, the error box shows the line',
              got == {'CANCELLED'} and said == [({'ERROR'}, want)] and boxed(n, 'ERROR') == [want],
              f'{got} {said} {boxed(n, "ERROR")}')
        check('...and the warning of the program that is gone went with it', n.warn == '', repr(n.warn))
        programs, warnings = {}, []
        EX.serialize_tree(tree, {}, programs, warnings)
        check('...the export files no program for it and warns with the node, the reason and the line',
              programs == {} and warnings == [f'Coded Shader: {want}'], f'{sorted(programs)} {warnings}')
    n.warn = warning
    n.source, n.source_text = None, '   \n'
    check('an empty source has no program, no error and no warning left over',
          n.compile_source() is None and n.error == '' and n.warn == '', f'{n.error!r} {n.warn!r}')

    # ---- a Shadertoy entry point: its out parameter is the node's output, its fragCoord the pixel
    n.source = text(_CODE_SHADERTOY)
    got, said = compile_(n, tree)
    check('mainImage compiles into a node with an output socket for its out parameter',
          got == {'FINISHED'} and names(n.outputs) == ['Frag Color'] and n.outputs[0].halcyon_key == 'fragColor'
          and n.outputs[0].bl_idname == 'NodeSocketColor' and names(n.inputs) == ['Gain'] and n.warn == '',
          f'{got} {said} {names(n.outputs)} {n.warn!r}')
    tree.nodes.get('Value').outputs[0].default_value = 0.75      # the link into Gain survived the rebuild
    programs, warnings = {}, []
    graph = EX.serialize_tree(tree, {}, programs, warnings)
    c = _ctx(16)
    c.px, c.py = np.arange(16, dtype=np.int32), np.arange(16, dtype=np.int32)[::-1].copy()
    c.width, c.height = 16, 16
    ev = GraphEvaluator(graph, c, programs=programs)
    col = ev.eval_output('Coded Shader', 0)
    check('at shading time that output is what the entry wrote: the pixel centre from fragCoord, the linked '
          'Gain in blue',
          col is not None and np.allclose(col[:, 0], c.px + 0.5) and np.allclose(col[:, 1], c.py + 0.5)
          and np.allclose(col[:, 2:], [0.75, 1.0]) and not ev.unsupported and not ev.errors
          and warnings == [], f'{None if col is None else col[:3]} {sorted(ev.unsupported)} {ev.errors} {warnings}')

    # ---- the GPU road refuses by name what the frame pass cannot bind (it calls the shader's main with
    # no arguments: a driver refuses that call, and the front-end's count check now does too)
    def port(body):
        EM._CODE_PORTS.clear()
        try:
            EM._port_code_node(body, 'x')
            return None
        except EM.Unsupported as exc:
            return str(exc)
    why = port('out vec4 Color;\nvoid main(in vec2 uv) { Color = vec4(uv, 0.0, 1.0); }\n')
    check('a main that takes parameters is refused for the deferred pass by name',
          why is not None and 'main takes parameters' in why, str(why))
    why = port(_CODE_SHADERTOY)
    check('...as a mainImage entry already was', why is not None and 'mainImage' in why, str(why))
    check('a plain void main() still ports', port(_CODE_A) is None)
    EM._CODE_PORTS.clear()

    # ---- the pre-flight every dynamic pass crosses is the same front-end: a pass that calls with the
    # wrong count, or combines two widths, is refused before the driver, by name and line
    head = 'in vec2 vUV;\nout vec4 fragColor;\nfloat hal_half(float x) { return x * 0.5; }\n'
    pre = DV.preflight('Count', head + 'void main() {\n    fragColor = vec4(hal_half(vUV.x, 1.0));\n}\n')
    check('device.preflight refuses a pass that calls a function with the wrong count',
          pre is not None and 'line 5: hal_half() takes 1 argument, got 2' in pre
          and 'refused before the driver' in pre, str(pre))
    pre = DV.preflight('Width', head + 'void main() {\n    vec3 c = vec3(1.0);\n'
                                      '    fragColor = vec4(c * vUV, hal_half(1.0));\n}\n')
    check('...and one that combines a vec3 with a vec2',
          pre is not None and 'line 6: cannot combine vec3 with vec2' in pre, str(pre))
    check('the same pass with the call and the widths right goes through',
          DV.preflight('Fine', head + 'void main() {\n    vec3 c = vec3(1.0);\n'
                                      '    fragColor = vec4(c.xy * vUV, hal_half(1.0), 1.0);\n}\n') is None)
# ---------------------------------------------------------------------------
# (25) a closure with no diffuse lobe has no diffuse, at every pixel
# ---------------------------------------------------------------------------

_ND_BLUE = (0.2, 0.3, 0.9)
_ND_GLOW = (0.9, 0.3, 0.1)


def _nd_node(kind, color=None):
    """(nodes, link): one plain shader node of `kind`."""
    c4 = lambda c: [c[0], c[1], c[2], 1.0]                      # noqa: E731
    if kind == 'emission':
        return _wired_emission({}, None)[0] | {'em': dict(_wired_emission({}, None)[0]['em'], inputs=[
            _sk('Color', 'RGBA', c4(color or _ND_GLOW)), _sk('Strength', 'VALUE', 1.0)])}, ['em', 0]
    spec = {'diffuse': ('ShaderNodeBsdfDiffuse', [_sk('Color', 'RGBA', c4(color or _ND_BLUE)), _sk('Roughness', 'VALUE', 0.0)]),
            'glossy': ('ShaderNodeBsdfGlossy', [_sk('Color', 'RGBA', c4(color or (0.9, 0.6, 0.2))), _sk('Roughness', 'VALUE', 0.35),
                                                _sk('Anisotropy', 'VALUE', 0.0), _sk('Rotation', 'VALUE', 0.0)]),
            'metallic': ('ShaderNodeBsdfMetallic', [_sk('Base Color', 'RGBA', c4(color or (0.9, 0.6, 0.2))), _sk('Roughness', 'VALUE', 0.3)]),
            'glass': ('ShaderNodeBsdfGlass', [_sk('Color', 'RGBA', c4(color or (0.7, 0.9, 0.8))), _sk('Roughness', 'VALUE', 0.1),
                                              _sk('IOR', 'VALUE', 1.45)]),
            'transparent': ('ShaderNodeBsdfTransparent', [_sk('Color', 'RGBA', c4(color or (1.0, 1.0, 1.0)))]),
            'principled_metal': ('ShaderNodeBsdfPrincipled', [
                _sk('Base Color', 'RGBA', c4(color or (0.8, 0.5, 0.2))), _sk('Metallic', 'VALUE', 1.0), _sk('Roughness', 'VALUE', 0.4),
                _sk('IOR', 'VALUE', 1.45), _sk('Alpha', 'VALUE', 1.0), _sk('Specular IOR Level', 'VALUE', 0.5),
                _sk('Transmission Weight', 'VALUE', 0.0)])}[kind]
    return {kind: {'id': kind, 'bl_idname': spec[0], 'props': {}, 'inputs': spec[1],
                   'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}}, [kind, 0]


def _nd_lone(kind, color=None):
    nodes, link = _nd_node(kind, color)
    return _wired_out(nodes, link)


def _nd_masked(kind):
    """Mix Shader (Fac = the mask, a Diffuse BSDF, `kind`): the mask is
    the interpolated normal's z > 0, so the UPPER side of the Ball is
    `kind` alone, the lower side the Diffuse BSDF alone -- Fac exactly 0
    or 1, the case the batch rule split."""
    nodes, link = _nd_node(kind)
    dn, dl = _nd_node('diffuse')
    nodes = dict(nodes, **dn)
    nodes['tc'] = {'id': 'tc', 'bl_idname': 'ShaderNodeTexCoord', 'props': {}, 'inputs': [],
                   'outputs': [{'name': 'Generated', 'type': 'VECTOR'}, {'name': 'Normal', 'type': 'VECTOR'},
                               {'name': 'UV', 'type': 'VECTOR'}]}
    nodes['sep'] = {'id': 'sep', 'bl_idname': 'ShaderNodeSeparateXYZ', 'props': {},
                    'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0], ['tc', 1])],
                    'outputs': [{'name': 'X', 'type': 'VALUE'}, {'name': 'Y', 'type': 'VALUE'}, {'name': 'Z', 'type': 'VALUE'}]}
    nodes['gt'] = {'id': 'gt', 'bl_idname': 'ShaderNodeMath', 'props': {'operation': 'GREATER_THAN'},
                   'inputs': [_sk('Value', 'VALUE', 0.5, ['sep', 2]), _sk('Value', 'VALUE', 0.0)],
                   'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
    nodes['mix'] = {'id': 'mix', 'bl_idname': 'ShaderNodeMixShader', 'props': {},
                    'inputs': [_sk('Fac', 'VALUE', 0.5, ['gt', 0]), _sk('Shader', 'SHADER', None, dl),
                               _sk('Shader', 'SHADER', None, link)],
                    'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}
    return _wired_out(nodes, ['mix', 0])


def _nd_scene(graph, w=128, h=96, see_through=False, **kw):
    """The demo scene with `graph` on the Ball (material 1; None = a
    graph-less material), at any size and settings."""
    from ..core.scene import Material
    st = base_settings(w, h, **kw)
    st.color_depth, st.dither, st.output_scale = '24', 'NONE', 'NONE'
    sc = demo_scene(st, with_texture=False)
    mat = Material(name='Wired', index=1, graph=graph)
    mat.programs = {}
    if see_through:
        # what the exporter's alpha evidence says of a Transparent BSDF
        mat.has_alpha, mat.alpha_why = True, 'a Transparent BSDF node'
    sc.materials[1] = mat
    return sc, st


def _nd_frame(graph, w=128, h=96, band=None, see_through=False, lamps=True, **kw):
    sc, st = _nd_scene(graph, w, h, see_through, **kw)
    if not lamps:
        sc.lights = []
    R._GBUF_CACHE.clear()
    return np.asarray(R.render(sc, st, band=band))


def _nd_ball(w, h):
    from .test_r251_material import _job_for
    sc, st = _nd_scene(None, w, h)
    g, _job = _job_for(sc, st)
    return (g.tri >= 0) & (sc.mesh.mat_index[np.maximum(g.tri, 0)] == 1)


def _nd_closure(kind, fac, n_extra=0):
    """The closure a masked Mix Shader (Diffuse, `kind`) hands on for the
    Fac values `fac`, one pixel each."""
    from ..core import nodeeval as NE
    fac = np.asarray(fac, f32)
    n = fac.size
    col = lambda c: np.tile(np.array([[c[0], c[1], c[2], 1.0]], f32), (n, 1))     # noqa: E731
    cl = NE.Closure()
    cl.add('DIFFUSE', 1.0 - fac, color=col(_ND_BLUE), roughness=np.full(n, 0.6, f32), model='LAMBERT')
    if kind == 'EMISSION':
        cl.add('EMISSION', fac, color=col(_ND_GLOW), strength=np.ones(n, f32))
    elif kind == 'GLOSSY':
        cl.add('GLOSSY', fac, color=col((0.9, 0.6, 0.2)), roughness=np.full(n, 0.35, f32), model='COOK_TORRANCE')
    elif kind in ('GLASS', 'REFRACTION'):
        cl.add(kind, fac, color=col((0.7, 0.9, 0.8)), roughness=np.full(n, 0.1, f32), ior=np.full(n, 1.45, f32))
    elif kind == 'HOLDOUT':
        cl.add('HOLDOUT', fac)
    else:                                                       # TRANSPARENT, TRANSLUCENT
        cl.add(kind, fac, color=col((0.3, 0.8, 0.3)))
    return cl


def _nd_slots(surf, i):
    """Every per-fragment slot of pixel `i`, as bytes."""
    from ..core import shading as SH
    out = {}
    for name in SH.Surface.__slots__:
        v = getattr(surf, name, None)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == surf.n:
            out[name] = np.ascontiguousarray(v[i]).tobytes()
    return out


def test_a_closure_with_no_diffuse_lobe_has_no_diffuse_at_every_pixel():
    """`closure_to_surface` decided a plain closure's slots with
    `np.any(...)` over the BATCH. A pixel with no diffuse lobe kept the
    material's fallback diffuse fully LIT when no pixel of its batch had
    a diffuse weight, and had no diffuse at all when one did -- and a
    batch is a chunk of the shading loop, a band of the worker pool, a
    render region: a masked Mix Shader (Diffuse, Emission) showed a hard
    edge through its glow wherever one of those boundaries fell (the
    demo Ball at 1280x960, in process: 27929 pixels, 1.93 apart; a
    3-worker pool at 640x480: 3093 pixels, 1.79). The rule is per pixel
    now and it is Blender's: no diffuse lobe, no diffuse -- level 0 and
    no ambient share, over a white albedo, so the corner road and a
    see-through pixel's tint keep the identity. The graph-less material
    and the unwired socket keep the fallback surface."""
    from ..core import nodeeval as NE
    from ..core import parallel as PAR
    from ..core.scene import Material
    from ..gpu import shade as GSH
    from .test_r251_material import _job_for
    glow = np.array(_ND_GLOW, f32)
    mat = Material(name='m', index=0, diffuse=(0.31, 0.47, 0.11), diffuse_level=0.83, ambient_level=0.6,
                   specular=(0.9, 0.8, 0.7), specular_level=0.45, glossiness=19.0, roughness=0.27)
    st0 = base_settings(8, 8)

    def surf_of(kind, fac, material=mat):
        return R.closure_to_surface(_nd_closure(kind, fac), NE.ShadeContext(len(fac)), st0, material)[0]

    # ---- the finding, at the function: one pixel, two batches
    with_neighbour = surf_of('EMISSION', [1.0, 0.0])
    alone = surf_of('EMISSION', [1.0])
    check('a pure-emission pixel: diffuse level 0 with a diffuse neighbour in its batch (it always was)',
          float(with_neighbour.diffuse_level[0]) == 0.0)
    check('a pure-emission pixel: diffuse level 0 ALONE in its batch too (it read the fallback\'s level, fully lit)',
          float(alone.diffuse_level[0]) == 0.0, str(float(alone.diffuse_level[0])))

    # ---- no slot of any pixel reads its batch: alone, or among every other Fac
    facs = [1.0, 0.0, 0.4, 1.0, 0.0, 1e-7, 0.999999]
    for kind in ('EMISSION', 'GLOSSY', 'GLASS', 'REFRACTION', 'TRANSPARENT', 'HOLDOUT', 'TRANSLUCENT'):
        for material, tag in ((mat, 'a material'), (None, 'no material')):
            whole = surf_of(kind, facs, material)
            off = []
            for i, f in enumerate(facs):
                one = _nd_slots(surf_of(kind, [f], material), 0)
                here = _nd_slots(whole, i)
                off += [f'{name}@{f}' for name in one if one[name] != here.get(name)]
            check(f'Mix (Diffuse, {kind}), {tag}: every slot of every pixel is bitwise the same alone and in a mixed batch',
                  not off, ', '.join(off[:6]))

    # ---- the rule: no diffuse weight, no diffuse response
    for kind in ('EMISSION', 'GLOSSY', 'GLASS', 'REFRACTION', 'TRANSPARENT', 'HOLDOUT'):
        s = surf_of(kind, [1.0, 0.0, 0.4])
        check(f'a {kind}-only pixel: diffuse level 0, NO ambient share, a white albedo',
              float(s.diffuse_level[0]) == 0.0 and float(s.ambient[0]) == 0.0 and bool(np.all(s.diffuse[0] == 1.0)),
              f'{s.diffuse_level[0]} {s.ambient[0]} {s.diffuse[0]}')
        # (26): the ambient level carries the diffuse share of the COVERED surface -- a Transparent and a Holdout take none of it
        amb = [0.6, 0.6] if kind in ('TRANSPARENT', 'HOLDOUT') else [0.6, 0.6 * 0.6]
        check(f'...and beside it the diffuse pixels keep the lobe\'s colour, its weight as the level, the material\'s ambient by '
              f'their share of the covered surface',
              bool(np.allclose(s.diffuse[1:], _ND_BLUE, atol=1e-6)) and bool(np.allclose(s.diffuse_level[1:], [1.0, 0.6], atol=1e-6))
              and bool(np.allclose(s.ambient[1:], amb, rtol=0, atol=1e-6)), f'{s.diffuse[1:]} {s.diffuse_level[1:]} {s.ambient[1:]}')
    s = surf_of('EMISSION', [1.0, 0.0])
    check('no glossy weight: specular level 0, the colour the material\'s own (level 0 always was; the colour read its batch)',
          bool(np.all(s.specular_level == 0.0)) and bool(np.allclose(s.specular, (0.9, 0.8, 0.7), atol=1e-6)))
    check('no rough-carrying lobe: the pixel keeps the material\'s roughness and exponent (0 and 8192 in a mixed batch)',
          float(s.roughness[0]) == f32(0.27) and float(s.glossiness[0]) == 19.0 and abs(float(s.roughness[1]) - 0.6) < 1e-6,
          f'{s.roughness} {s.glossiness}')
    s = surf_of('TRANSLUCENT', [1.0])
    check('a Translucent BSDF IS a diffuse lobe (half its weight): level 0.5, the material\'s ambient kept',
          abs(float(s.diffuse_level[0]) - 0.5) < 1e-6 and float(s.ambient[0]) == f32(0.6))

    # ---- what must keep the fallback surface: the graph-less material and the empty closure
    for cl, tag in ((None, 'no closure (a graph-less material)'), (NE.Closure(), 'an EMPTY closure (an unwired Surface socket)')):
        s = R.closure_to_surface(cl, NE.ShadeContext(3), st0, mat)[0]
        check(f'{tag}: the material\'s own diffuse, level, ambient and specular, untouched',
              bool(np.allclose(s.diffuse, (0.31, 0.47, 0.11), atol=1e-6)) and bool(np.all(s.diffuse_level == f32(0.83)))
              and bool(np.all(s.ambient == f32(0.6))) and bool(np.all(s.specular_level == f32(0.45))),
              f'{s.diffuse[0]} {s.diffuse_level[0]} {s.ambient[0]} {s.specular_level[0]}')
    ball = _nd_ball(128, 96)
    bare = _nd_frame(_wired_out({}, None))
    check('the graph-less Ball and the unwired Surface socket are one frame, bit for bit', np.array_equal(_nd_frame(None), bare))
    check('...and it is the LIT fallback surface (the Ball mean is over 1.0 in every channel)',
          float(bare[ball][:, :3].mean(0).min()) > 1.0, str(bare[ball][:, :3].mean(0)))

    # ---- the frame: an Emission node alone is its colour, and nothing under it
    em = _nd_frame(_nd_lone('emission'))
    dev = float(np.abs(em[ball][:, :3] - glow).max())
    check('an Emission node on the Ball: every Ball pixel IS the colour (1e-6) -- the fallback diffuse was lit under it '
          '(the Ball mean was (2.04, 1.44, 1.27))', dev < 1e-6, str(dev))
    check('...every pixel off the Ball is bitwise the fallback frame\'s', np.array_equal(em[~ball], bare[~ball]))
    read = dict(_nd_node('emission')[0])
    read['s2r'] = {'id': 's2r', 'bl_idname': 'ShaderNodeShaderToRGB', 'props': {}, 'inputs': [_sk('Shader', 'SHADER', None, ['em', 0])],
                   'outputs': [{'name': 'Color', 'type': 'RGBA'}, {'name': 'Alpha', 'type': 'VALUE'}]}
    read['em2'] = {'id': 'em2', 'bl_idname': 'ShaderNodeEmission', 'props': {},
                   'inputs': [_sk('Color', 'RGBA', [1.0, 1.0, 1.0, 1.0], ['s2r', 0]), _sk('Strength', 'VALUE', 1.0)],
                   'outputs': [{'name': 'Emission', 'type': 'SHADER'}]}
    dev = float(np.abs(_nd_frame(_wired_out(read, ['em2', 0]))[ball][:, :3] - glow).max())
    check('Shader to RGB of an Emission reads the colour itself: through a second Emission the Ball is still exactly the colour '
          '(the read lit a default surface under the glow: the Ball mean was (3.19, 2.58, 2.44))', dev < 1e-6, str(dev))
    for rate in ('VERTEX', 'FACE'):
        fr = _nd_frame(_nd_lone('emission'), shading_rate=rate)
        dev = float(np.abs(fr[ball][:, :3] - glow).max())
        check(f'an Emission node at the {rate} rate: the corner road\'s light x albedo still shows the colour (1e-5; a black '
              f'albedo would wipe it, the fallback\'s dimmed and lit it)', dev < 1e-5, str(dev))

    # ---- the frame: the two sides of a masked mix are each their own node's picture
    mixed = _nd_frame(_nd_masked('emission'))
    side = ball & (np.abs(mixed[..., :3] - glow).max(-1) < 1e-6)
    check('the mask splits the Ball (both sides hold pixels)', 100 < int(side.sum()) < int(ball.sum()) - 100,
          f'{int(side.sum())} of {int(ball.sum())}')
    dif = _nd_frame(_nd_lone('diffuse'))
    check('Mix (Diffuse, Emission) by a mask: the emission side is bitwise the Emission node\'s frame there',
          np.array_equal(mixed[side], em[side]))
    check('...and the diffuse side bitwise the Diffuse BSDF\'s', np.array_equal(mixed[ball & ~side], dif[ball & ~side]))

    # ---- the picture no longer reads its batches: bands, the pool, a region, the chunks
    W, H = 160, 120
    ball_b = _nd_ball(W, H)
    full = _nd_frame(_nd_masked('emission'), W, H)
    side_b = ball_b & (np.abs(full[..., :3] - glow).max(-1) < 1e-6)
    rows_all = np.nonzero(ball_b.any(1))[0]
    rows_glow = [int(y) for y in rows_all if bool(np.all(side_b[y][ball_b[y]]))]
    check('the masked Ball has rows wholly on the emission side (the batches the rule split)', len(rows_glow) >= 6, str(len(rows_glow)))
    if len(rows_glow) < 6:
        return              # nothing below has a premise (the checks above already failed by name)
    y0, y1 = min(rows_glow), max(rows_glow) + 1
    contiguous = rows_glow == list(range(y0, y1))
    check('...and they are one run of rows', contiguous, str(rows_glow))
    band = _nd_frame(_nd_masked('emission'), W, H, band=(y0, y1))
    check('a band wholly on the emission side is the full frame\'s rows, bit for bit (its glow sat on the lit fallback)',
          band.shape == full[y0:y1].shape and np.array_equal(band, full[y0:y1]),
          str(float(np.abs(band - full[y0:y1]).max())) if band.shape == full[y0:y1].shape else str(band.shape))
    edges = [0, y0, y1, H]
    joined = np.concatenate([_nd_frame(_nd_masked('emission'), W, H, band=(edges[i], edges[i + 1])) for i in range(3)], 0)
    check('three bands cut at the emission side\'s edges rejoin to the in-process frame, bit for bit', np.array_equal(joined, full))
    # (the four rows nearest the mask's edge: the widest of the cap)
    cols = np.nonzero(side_b[y0:y0 + 4].all(0))[0]
    check('the emission side holds a rectangle of its own (4 rows, 12 columns or more)', cols.size >= 12, str(cols.size))
    x0, x1 = int(cols.min()), int(cols.max()) + 1
    sc_r, st_r = _nd_scene(_nd_masked('emission'), W, H, use_border=True, border_min_x=x0 / W, border_max_x=x1 / W,
                           border_min_y=y0 / H, border_max_y=(y0 + 4) / H)
    rect = R.region_pixels(st_r, W, H)
    R._GBUF_CACHE.clear()
    region = np.asarray(R.render(sc_r, st_r))
    check('...and the region is that rectangle', rect == (x0, y0, x1, y0 + 4), f'{rect} vs {(x0, y0, x1, y0 + 4)}')
    check('a render region wholly on the emission side is the full frame inside its rect, zero outside, bit for bit',
          rect is not None and np.array_equal(region, R._apply_region(full.copy(), rect)), str(rect))
    saved = (R.MIN_CHUNK, R.MAX_CHUNK)
    try:
        R.MIN_CHUNK = R.MAX_CHUNK = 96
        chunked = _nd_frame(_nd_masked('emission'), W, H)
    finally:
        R.MIN_CHUNK, R.MAX_CHUNK = saved
    check('the shading loop in 96-pixel chunks draws the one-chunk frame, bit for bit (chunks of pure glow sat on the lit fallback)',
          np.array_equal(chunked, full), str(float(np.abs(chunked - full).max())))
    for rate in ('VERTEX', 'FACE'):
        full_r = _nd_frame(_nd_masked('emission'), W, H, shading_rate=rate)
        band_r = _nd_frame(_nd_masked('emission'), W, H, band=(y0, y1), shading_rate=rate)
        check(f'...and at the {rate} rate the same band is the full frame\'s rows, bit for bit', np.array_equal(band_r, full_r[y0:y1]))
        lit_side = float(np.abs(full_r[y0:y1][side_b[y0:y1]][:, :3] - glow).max())
        check(f'...where the emission side shows its colour (1e-5; the pixel pass\'s black albedo wiped it)', lit_side < 1e-5, str(lit_side))
    # the pool itself: 3 workers band 320x240 at rows 80 and 160, and the Ball's cap above 160 is pure glow
    WP, HP = 320, 240
    ball_p = _nd_ball(WP, HP)
    ref_p = _nd_frame(_nd_masked('emission'), WP, HP)
    side_p = ball_p & (np.abs(ref_p[..., :3] - glow).max(-1) < 1e-6)
    check('the pool\'s top band (rows 160..240) holds Ball pixels, every one on the emission side',
          int(ball_p[160:].sum()) > 100 and bool(np.all(side_p[160:][ball_p[160:]])), str(int(ball_p[160:].sum())))
    if PAR.find_interpreter() is not None:
        sc_p, st_p = _nd_scene(_nd_masked('emission'), WP, HP)
        img, err = PAR.render_parallel(sc_p, st_p, workers=3, scene_key='r253-no-diffuse')
        PAR.shutdown()
    else:
        img, err = None, 'no worker interpreter'
    if img is None:
        check('the worker pool draws the in-process frame (skipped: unavailable here)', True, str(err))
    else:
        img = np.asarray(img)
        check('the 3-worker pool draws the in-process frame, bit for bit (its top band lit the fallback under the glow)',
              np.array_equal(img, ref_p), str(float(np.abs(img - ref_p).max())) if img.shape == ref_p.shape else str(img.shape))

    # ---- the siblings through the same branch: no lamp, no light -- nothing answers the ambient pool
    for kind in ('glossy', 'metallic', 'principled_metal'):
        dark = _nd_frame(_nd_lone(kind), lamps=False)
        check(f'a {kind} Ball with every lamp removed is BLACK (no diffuse lobe: the ambient pool lit the fallback colour)',
              float(np.abs(dark[ball][:, :3]).max()) == 0.0, str(float(np.abs(dark[ball][:, :3]).max())))
        lit = _nd_frame(_nd_lone(kind))
        mx = _nd_frame(_nd_masked(kind))
        side_k = ball & np.all(mx[..., :3] == lit[..., :3], -1) & ~np.all(mx[..., :3] == dif[..., :3], -1)
        check(f'Mix (Diffuse, {kind}) by a mask: every Ball pixel is bitwise its own side\'s node alone',
              bool(np.all((np.all(mx == lit, -1) | np.all(mx == dif, -1))[ball])) and int(side_k.sum()) > 100, str(int(side_k.sum())))
        if kind == 'glossy' and int(side_k.sum()) >= GSH.PROBE_FRAGMENTS:
            # the deferred probe is a batch too: sixteen fragments, here every one on the glossy side
            # (without a glossy side the check above has already failed by name)
            sc_k, st_k = _nd_scene(_nd_masked(kind))
            g_k, job_k = _job_for(sc_k, st_k)
            ys_k, xs_k = np.nonzero(side_k)
            pick = np.linspace(0, ys_k.size - 1, GSH.PROBE_FRAGMENTS).astype(np.int64)
            bake, _model, pwhy = GSH._probe_material(job_k, g_k, 1, ys_k[pick], xs_k[pick])
            # R255: sixteen fragments that all sit on the glossy side cannot see the Diffuse island, and the pass has ONE
            # colour chain for both -- the blend is refused from its STRUCTURE now, whatever the probe was shown (it baked
            # the glossy side for the whole material and routed the island's colour to the highlight)
            check('the probe is a batch too: sixteen glossy fragments of the MASKED Ball do not qualify the material -- the Mix '
                  'Shader is refused by name, from its structure (a Glossy Ball with a Diffuse island qualified 1.93 off the '
                  'CPU on all 598 pixels)',
                  bake is None and 'a Mix Shader blends ShaderNodeBsdfDiffuse into the specular colour' in str(pwhy), str(pwhy))
            sc_l, st_l = _nd_scene(_nd_lone(kind))
            g_l, job_l = _job_for(sc_l, st_l)
            ys_l, xs_l = np.nonzero(ball)
            pick = np.linspace(0, ys_l.size - 1, GSH.PROBE_FRAGMENTS).astype(np.int64)
            bake, _model, pwhy = GSH._probe_material(job_l, g_l, 1, ys_l[pick], xs_l[pick])
            check('...and a Glossy BSDF alone bakes diffuse level 0 and ambient 0, the frame\'s own rule (it baked the lit '
                  'fallback)',
                  bake is not None and bake.get('diffuse_level') == 0.0 and bake.get('ambient') == 0.0,
                  str(pwhy if bake is None else (bake.get('diffuse_level'), bake.get('ambient'))))
    check('control, a Diffuse BSDF Ball with every lamp removed is NOT black (its lobe answers the ambient pool)',
          float(_nd_frame(_nd_lone('diffuse'), lamps=False)[ball][:, :3].max()) > 0.01)
    glass_dark = _nd_frame(_nd_lone('glass'), lamps=False, env_reflection=False)
    check('a glass Ball with no lamp and no environment is BLACK', float(np.abs(glass_dark[ball][:, :3]).max()) == 0.0)

    # ---- transparent alone: invisible where alpha composites, black where it cannot
    clear = _nd_frame(_nd_lone('transparent'), see_through=True)
    check('a Transparent BSDF Ball composites to alpha 1 over the floor behind it (the layer road, as before)',
          float(clear[ball][:, 3].min()) == 1.0 and float(clear[ball][:, :3].max()) < 1.0)
    solid = _nd_frame(_nd_lone('transparent'), see_through=True, transparency='NONE')
    check('...and under Transparency None, where nothing composites, it is opaque BLACK (it was the lit fallback surface)',
          float(np.abs(solid[ball][:, :3]).max()) == 0.0 and float(solid[ball][:, 3].min()) == 1.0)

    # ---- both roads: what the deferred plan qualifies it twins, what it cannot carry it refuses by name
    for kind in ('glossy', 'metallic'):
        for rate in ('PIXEL', 'VERTEX', 'FACE'):
            sc, st = _nd_scene(_nd_lone(kind), shading_rate=rate)
            d, nbad, _img, _cpu, passes, why = _sim_vs_cpu(sc, st)
            check(f'a {kind} Ball at the {rate} rate: the plan qualifies and the simulator frame is the CPU frame (max < 6e-3, no px > 1e-2)',
                  passes is not None and d is not None and d < 6e-3 and nbad == 0, str(why if d is None else (d, nbad)))
            g, job = _job_for(sc, st)
            ys, xs = np.nonzero((g.tri >= 0) & (sc.mesh.mat_index[np.maximum(g.tri, 0)] == 1))
            bake, _model, pwhy = GSH._probe_material(job, g, 1, ys[::37], xs[::37])
            check(f'...and the probe bakes diffuse level 0, ambient 0, a white diffuse (the same rule, read through closure_to_surface)',
                  bake is not None and bake.get('diffuse_level') == 0.0 and bake.get('ambient') == 0.0
                  and bake.get('diffuse') == (1.0, 1.0, 1.0),
                  str(pwhy if bake is None else (bake.get('diffuse_level'), bake.get('ambient'), bake.get('diffuse'))))
    for mode in ('NONE', 'STIPPLE'):
        sc, st = _nd_scene(_nd_lone('transparent', (0.9, 0.2, 0.2)), see_through=True, transparency=mode)
        d, nbad, _img, _cpu, passes, why = _sim_vs_cpu(sc, st)
        check(f'a tinted Transparent BSDF Ball under Transparency {mode}: the simulator frame is the CPU frame (the pass lit the '
              f'node\'s colour as an albedo over the CPU\'s fallback: 1.44 off on all 598 pixels)',
              passes is not None and d is not None and d < 6e-3 and nbad == 0, str(why if d is None else (d, nbad)))
    # an Emission node ALONE rides the emission slot routing (22), which bakes what closure_to_surface hands the probe
    for rate in ('PIXEL', 'VERTEX', 'FACE'):
        sc, st = _nd_scene(_nd_lone('emission'), shading_rate=rate)
        d, nbad, sim, _cpu, passes, why = _sim_vs_cpu(sc, st)
        check(f'an Emission node at the {rate} rate: the plan qualifies (the emission slot routing) and the simulator frame is the '
              f'CPU frame (max < 6e-3, no px > 1e-2)', passes is not None and d is not None and d < 6e-3 and nbad == 0,
              str(why if d is None else (d, nbad)))
        dev = float(np.abs(np.asarray(sim)[ball][:, :3] - glow).max()) if sim is not None else None
        check('...and the SIMULATOR\'s Ball is the colour itself (1e-4): no fallback is lit under the glow on the driver either',
              dev is not None and dev < 1e-4, str(dev))
    sc, st = _nd_scene(_nd_lone('emission'))
    g, job = _job_for(sc, st)
    ys, xs = np.nonzero(ball)
    bake, _model, pwhy = GSH._probe_material(job, g, 1, ys[::37], xs[::37])
    check('...the probe grants the emission slot and bakes diffuse level 0, ambient 0, a white diffuse under it',
          bake is not None and bake.get('__slot') == 'emission' and bake.get('diffuse_level') == 0.0 and bake.get('ambient') == 0.0
          and bake.get('diffuse') == (1.0, 1.0, 1.0),
          str(pwhy if bake is None else (bake.get('__slot'), bake.get('diffuse_level'), bake.get('ambient'), bake.get('diffuse'))))
    sc, st = _nd_scene(_nd_masked('emission'))
    g, job = _job_for(sc, st)
    GSH._PLAN_CACHE.clear()
    passes, why, _atl = GSH.plan_frame(job, g)
    check('Mix (Diffuse, Emission) by a mask: the deferred plan still refuses the raw EMISSION lobe by name (one chain cannot be two '
          'slots; both devices draw the CPU frame)', passes is None and 'a raw EMISSION lobe' in str(why), str(why))


# ---------------------------------------------------------------------------
# (26) the ambient share, the master branch per pixel, the material's vote
# ---------------------------------------------------------------------------


def _nd_master(nid, model='PHONG', color=_ND_BLUE, **sock):
    """(nodes, link): one Halcyon Shader; `sock` overrides socket values
    by name (Diffuse Level, Specular Level, Glossiness, Ambient, Opacity)."""
    v = {'Diffuse Level': 1.0, 'Specular Level': 0.4, 'Glossiness': 24.0, 'Ambient': 1.0, 'Opacity': 1.0}
    v.update(sock)
    return {nid: {'id': nid, 'bl_idname': 'HALCYON_ShaderNode', 'props': {'model': model, 'toon_steps': 2},
                  'inputs': [_sk('Diffuse Color', 'RGBA', [color[0], color[1], color[2], 1.0]),
                             _sk('Diffuse Level', 'VALUE', v['Diffuse Level']), _sk('Specular Color', 'RGBA', [1, 1, 1, 1]),
                             _sk('Specular Level', 'VALUE', v['Specular Level']), _sk('Glossiness', 'VALUE', v['Glossiness']),
                             _sk('Ambient', 'VALUE', v['Ambient']), _sk('Self-Illumination', 'RGBA', [0, 0, 0, 1]),
                             _sk('Opacity', 'VALUE', v['Opacity'])],
                  'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}}, [nid, 0]


def _nd_mix(a, b, fac=None, thr=0.0):
    """Mix Shader of two (nodes, link) pairs: a constant `fac`, or the
    mask (the interpolated normal's z > `thr` is `b` alone)."""
    probe = _nd_masked('emission')['nodes']
    nodes = dict(a[0], **b[0])
    for nid in ('tc', 'sep', 'gt'):
        nodes[nid] = probe[nid]
    nodes['gt'] = dict(nodes['gt'], inputs=[nodes['gt']['inputs'][0], _sk('Value', 'VALUE', thr)])
    nodes['mix'] = {'id': 'mix', 'bl_idname': 'ShaderNodeMixShader', 'props': {},
                    'inputs': [_sk('Fac', 'VALUE', 0.5 if fac is None else fac, ['gt', 0] if fac is None else None),
                               _sk('Shader', 'SHADER', None, a[1]), _sk('Shader', 'SHADER', None, b[1])],
                    'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}
    return _wired_out(nodes, ['mix', 0])


def _nd_master_closure(kind, fac, hot=True, ambient=0.3):
    """Mix Shader (a Halcyon Shader, `kind`) for the Fac values `fac`,
    one pixel each. `hot` gives the master levels over 1 and a low
    opacity: the values a batch-wide clip or a 1 - (1 - o) shows on."""
    from ..core import nodeeval as NE
    fac = np.asarray(fac, f32)
    n = fac.size
    col = lambda c: np.tile(np.array([[c[0], c[1], c[2], 1.0]], f32), (n, 1))     # noqa: E731
    full = lambda v: np.full(n, v, f32)                                        # noqa: E731
    cl = NE.Closure()
    cl.add('HALCYON', 1.0 - fac, color=col(_ND_BLUE), model='PHONG', ambient=full(ambient),
           diffuse_level=full(1.5 if hot else 0.7), spec_level=full(2.0 if hot else 0.4), reflect=full(1.4 if hot else 0.2),
           opacity=full(0.1 if hot else 1.0), emission=col((0.1, 0.2, 0.3)), glossiness=full(31.0), roughness=full(0.2),
           translucency=full(0.3))
    if kind == 'EMISSION':
        cl.add('EMISSION', fac, color=col(_ND_GLOW), strength=np.ones(n, f32))
    elif kind == 'HOLDOUT':
        cl.add('HOLDOUT', fac)
    elif kind in ('GLASS', 'REFRACTION'):
        cl.add(kind, fac, color=col((0.7, 0.9, 0.8)), roughness=full(0.1), ior=full(1.45))
    elif kind in ('DIFFUSE', 'GLOSSY'):
        cl.add(kind, fac, color=col((0.9, 0.6, 0.2)), roughness=full(0.35), model='LAMBERT' if kind == 'DIFFUSE' else 'COOK_TORRANCE')
    elif kind is not None:                                      # TRANSPARENT, TRANSLUCENT
        cl.add(kind, fac, color=col((0.3, 0.8, 0.3)))
    return cl


def test_a_mix_carries_its_ambient_by_share_and_votes_once_per_material():
    """What (25) left in `closure_to_surface`, each seen in a frame
    first. (a) A diffuse lobe at any weight above zero kept the WHOLE
    ambient term, so a Fac running up to 1 dropped the lobe's colour
    times the ambient pool where it arrived ((0.021, 0.036, 0.145) on
    the demo Ball, plain and master alike): the ambient level carries
    the diffuse share of the covered surface now. (b) The master
    branch's mix with plain lobes ran for the WHOLE batch when any pixel
    carried a plain weight: a pure-master pixel's levels and Reflection
    were clipped at 1 beside a plain pixel and its opacity re-derived --
    per pixel now, the master alone bit for bit. A master mixed with an
    Emission by a mask rendered its glow BLACK at the vertex and face
    rates (the weighted colour is black where no master weighs). (c)
    What cannot blend was named by the heaviest lobe over the BATCH: two
    masters mixed by a mask shaded each band with whichever side filled
    it (3089 pixels, 1.51, at 640x480 across three bands). The vote is
    cast once per material, over its own surface."""
    from ..core import nodeeval as NE
    from ..core.scene import Material
    from ..gpu import shade as GSH
    from .test_r251_material import _job_for
    glow = np.array(_ND_GLOW, f32)
    A = 0.6
    mat = Material(name='m', index=0, diffuse=(0.31, 0.47, 0.11), ambient_level=A)
    st0 = base_settings(8, 8)

    def plain(kind, fac):
        return R.closure_to_surface(_nd_closure(kind, fac), NE.ShadeContext(len(fac)), st0, mat)[0]

    def master(kind, fac, **kw):
        return R.closure_to_surface(_nd_master_closure(kind, fac, **kw), NE.ShadeContext(len(fac)), st0, mat)[0]

    # ---- (a) the plain branch: the ambient level is the material's times the diffuse share
    facs = np.array([0.25, 0.5, 0.999], f32)
    want = f32(A) * (f32(1.0) - facs)
    for kind in ('EMISSION', 'GLOSSY', 'GLASS', 'REFRACTION'):
        got = plain(kind, facs).ambient
        check(f'Mix (Diffuse, {kind}) at Fac 0.25 / 0.5 / 0.999: the ambient level is the material\'s x the diffuse share (it was the '
              f'whole level at every Fac under 1)', bool(np.allclose(got, want, rtol=0, atol=1e-7)), f'{got} vs {want}')
    whole = f32(A)
    check('Mix (Diffuse, Transparent): the share is of the COVERED surface -- the ambient level is the material\'s own, bit for bit',
          bool(np.all(plain('TRANSPARENT', [0.25, 0.5, 0.999, 0.3]).ambient == whole)))
    check('Mix (Diffuse, Holdout): the same', bool(np.all(plain('HOLDOUT', [0.25, 0.5, 0.9]).ambient == whole)))
    check('Mix (Diffuse, Translucent): a Translucent answers the pool at its WHOLE weight -- the material\'s own, bit for bit',
          bool(np.all(plain('TRANSLUCENT', [0.0, 0.25, 0.5, 1.0]).ambient == whole)))
    n3 = 3
    col = lambda c: np.tile(np.array([[c[0], c[1], c[2], 1.0]], f32), (n3, 1))     # noqa: E731
    added = NE.Closure().add('DIFFUSE', np.ones(n3, f32), color=col(_ND_BLUE)).add('EMISSION', np.ones(n3, f32), color=col(_ND_GLOW),
                                                                                  strength=np.ones(n3, f32))
    check('Add Shader (Diffuse, Emission): nothing is diluted -- the material\'s own, bit for bit',
          bool(np.all(R.closure_to_surface(added, NE.ShadeContext(n3), st0, mat)[0].ambient == whole)))
    f1, f2 = f32(0.3), f32(0.7)
    nested = NE.Closure().add('DIFFUSE', np.full(n3, (1 - f1) * (1 - f2), f32), color=col(_ND_BLUE))
    nested.add('TRANSPARENT', np.full(n3, f1 * (1 - f2), f32), color=col((1, 1, 1))).add('TRANSPARENT', np.full(n3, f2, f32), color=col((1, 1, 1)))
    check('Mix (Mix (Diffuse, Transparent), Transparent): a share within float noise of the whole IS the whole, bit for bit',
          bool(np.all(R.closure_to_surface(nested, NE.ShadeContext(n3), st0, mat)[0].ambient == whole)))
    three = NE.Closure().add('DIFFUSE', np.full(n3, 0.25, f32), color=col(_ND_BLUE))
    three.add('EMISSION', np.full(n3, 0.25, f32), color=col(_ND_GLOW), strength=np.ones(n3, f32)).add('TRANSPARENT', np.full(n3, 0.5, f32),
                                                                                                    color=col((1, 1, 1)))
    got = R.closure_to_surface(three, NE.ShadeContext(n3), st0, mat)[0].ambient
    check('Mix (Mix (Diffuse, Emission, 0.5), Transparent, 0.5): half of what is COVERED is diffuse -- half the level',
          bool(np.allclose(got, f32(A) * f32(0.5), rtol=0, atol=1e-7)), str(got))
    check('...and still 0 where no diffuse lobe weighs at all', float(plain('EMISSION', [1.0]).ambient[0]) == 0.0)

    # ---- (b) the master branch: no slot of any pixel reads its batch
    facs_b = [0.0, 1.0, 0.4, 0.0, 1e-7]
    for kind in ('EMISSION', 'GLOSSY', 'DIFFUSE', 'GLASS', 'TRANSPARENT', 'TRANSLUCENT', 'HOLDOUT'):
        batch = master(kind, facs_b)
        off = []
        for i, f in enumerate(facs_b):
            one = _nd_slots(master(kind, [f]), 0)
            here = _nd_slots(batch, i)
            off += [f'{name}@{f}' for name in one if one[name] != here.get(name)]
        check(f'Mix (a hot Halcyon Shader, {kind}): every slot of every pixel is bitwise the same alone and in a mixed batch',
              not off, ', '.join(off[:6]))
    alone = _nd_slots(master(None, [0.0]), 0)
    beside = _nd_slots(master('GLOSSY', [0.0, 1.0]), 0)
    check('a pure-master pixel beside a glossy one IS the master alone, bit for bit (Specular Level 2 and Reflection 1.4 were clipped '
          'at 1 there, the opacity re-derived)', alone == beside, ', '.join(k for k in alone if alone[k] != beside.get(k)))
    s = master('GLOSSY', [0.0, 0.5])
    check('...its Specular Level 2 stands; the mixed pixel beside it sums toward 1 as it did',
          float(s.specular_level[0]) == 2.0 and float(s.specular_level[1]) == 1.0, str(s.specular_level))

    def three_way(emit, third, kind):
        emit, third = np.asarray(emit, f32), np.asarray(third, f32)
        cl = _nd_master_closure(None, emit + third)
        k = emit.size
        cl.add('EMISSION', emit, color=np.tile(np.array([[0.9, 0.3, 0.1, 1.0]], f32), (k, 1)), strength=np.ones(k, f32))
        cl.add(kind, third, color=np.tile(np.array([[0.9, 0.6, 0.2, 1.0]], f32), (k, 1)), roughness=np.full(k, 0.35, f32),
               model='COOK_TORRANCE' if kind == 'GLOSSY' else 'LAMBERT')
        return R.closure_to_surface(cl, NE.ShadeContext(k), st0, mat)[0]
    for kind, what in (('GLOSSY', 'Specular Level 2'), ('DIFFUSE', 'Diffuse Level 1.5')):
        one, both = _nd_slots(three_way([0.3], [0.0], kind), 0), _nd_slots(three_way([0.3, 0.0], [0.0, 0.5], kind), 0)
        check(f'the inner tests are per pixel too: a master + Emission pixel with NO plain {kind} weight is bitwise itself beside a '
              f'{kind} pixel (its {what} x 0.7 was clipped at 1 there)', one == both, ', '.join(k for k in one if one[k] != both.get(k)))
    # the master's ambient level: its own by its share, 1.0 for a plain diffuse / the transparent share, nothing for the rest
    fm = np.array([0.25, 0.5, 0.999], f32)
    hw = f32(1.0) - fm
    kept = (1.0 + (np.full(3, 0.3, f32) - 1.0) * hw).astype(f32)
    for kind in ('DIFFUSE', 'TRANSPARENT', 'TRANSLUCENT', 'HOLDOUT'):
        got = master(kind, fm, hot=False).ambient
        check(f'Mix (Halcyon Shader at Ambient 0.3, {kind}): the ambient level is 1 + (0.3 - 1) x the master\'s share, bit for bit '
              f'(as it always was)', bool(np.all(got == kept)), f'{got} vs {kept}')
    for kind in ('EMISSION', 'GLOSSY', 'GLASS'):
        got = master(kind, fm, hot=False).ambient
        check(f'Mix (Halcyon Shader at Ambient 0.3, {kind}): the plain side answers no ambient -- 0.3 x the master\'s share (it counted '
              f'as a diffuse at 1.0)', bool(np.allclose(got, f32(0.3) * hw, rtol=0, atol=1e-6)), f'{got} vs {f32(0.3) * hw}')
    for kind in ('EMISSION', 'DIFFUSE'):
        madd = _nd_master_closure(None, [0.0, 0.0], hot=False)
        if kind == 'EMISSION':
            madd.add('EMISSION', np.ones(2, f32), color=np.tile(np.array([[0.9, 0.3, 0.1, 1.0]], f32), (2, 1)), strength=np.ones(2, f32))
        else:
            madd.add('DIFFUSE', np.ones(2, f32), color=np.tile(np.array([[0.9, 0.3, 0.1, 1.0]], f32), (2, 1)))
        check(f'Add Shader (Halcyon Shader, {kind}): nothing is diluted and nothing over-counted -- the master\'s 0.3',
              bool(np.allclose(R.closure_to_surface(madd, NE.ShadeContext(2), st0, mat)[0].ambient, 0.3, rtol=0, atol=1e-7)))
    for kind in ('EMISSION', 'TRANSPARENT'):
        s = master(kind, [1.0, 0.0], hot=False)
        check(f'Mix (Halcyon Shader, {kind}) at Fac 1: no master and no diffuse lobe -- level 0, no ambient, a white albedo (the plain '
              f'branch\'s rule; the weighted colour is black there)',
              float(s.diffuse_level[0]) == 0.0 and float(s.ambient[0]) == 0.0 and bool(np.all(s.diffuse[0] == 1.0)),
              f'{s.diffuse_level[0]} {s.ambient[0]} {s.diffuse[0]}')

    # ---- (c) the vote: what cannot blend is named once per material
    def two(fac, rank=None):
        fac = np.asarray(fac, f32)
        n = fac.size
        c4 = lambda c: np.tile(np.array([[c[0], c[1], c[2], 1.0]], f32), (n, 1))  # noqa: E731
        up = np.tile(np.array([[0.0, 0.0, 1.0]], f32), (n, 1))
        side = np.tile(np.array([[1.0, 0.0, 0.0]], f32), (n, 1))
        cl = NE.Closure()
        cl.add('HALCYON', 1.0 - fac, color=c4(_ND_BLUE), model='PHONG', normal=up, anime_extras={'who': 'first'})
        cl.add('HALCYON', fac, color=c4(_ND_GLOW), model='TOON', normal=side, anime_extras={'who': 'second'})
        surf, model, nrm = R.closure_to_surface(cl, NE.ShadeContext(n), st0, mat, rank)
        return model, tuple(np.asarray(nrm)[0]), surf.anime_ramp['who'], R.closure_rank(cl, n)
    first, second = ('PHONG', (0.0, 0.0, 1.0), 'first'), ('TOON', (1.0, 0.0, 0.0), 'second')
    check('with no vote handed in the BATCH votes, as before: the same two masters name Phong in one batch and Toon in another '
          '(a bare call; the frame never makes one)', two([0.0, 0.0, 1.0])[:3] == first and two([0.0, 1.0, 1.0])[:3] == second)
    rank = two([0.0, 0.0, 1.0, 1.0, 1.0])[3]
    check('closure_rank: the mean weight of each master lobe in order, the plain glossy side\'s and the masters\' sum\'s',
          bool(np.allclose(rank['masters'], (0.4, 0.6), atol=1e-6)) and rank['spec'] == 0.0 and abs(rank['hw'] - 1.0) < 1e-6, str(rank))
    for fac in ([0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0], [1.0]):
        check(f'with the material\'s vote (0.4 / 0.6) the batch {fac} takes the model, the normal and the extras of the SECOND master',
              two(fac, rank)[:3] == second and two(fac, lambda: rank)[:3] == second, str(two(fac, rank)[:3]))
    check('a vote for another closure\'s shape (three masters) is not ours: the batch votes',
          two([0.0, 0.0, 1.0], {'masters': (0.1, 0.2, 0.7), 'spec': 0.0, 'hw': 1.0})[:3] == first)
    check('a vote that could not be read (None) leaves the batch voting', two([0.0, 0.0, 1.0], lambda: None)[:3] == first)
    all_gloss = _nd_master_closure('GLOSSY', [0.9, 0.9], hot=False)
    light_gloss = {'masters': (0.7,), 'spec': 0.3, 'hw': 0.7}
    check('...and a batch of glossy pixels does not outvote a material whose vote is the master\'s (alone it names the glossy model)',
          R.closure_to_surface(all_gloss, NE.ShadeContext(2), st0, mat)[1] == 'COOK_TORRANCE'
          and R.closure_to_surface(all_gloss, NE.ShadeContext(2), st0, mat, light_gloss)[1] == 'PHONG')
    gl = _nd_master_closure('GLOSSY', [0.0, 0.0], hot=False)
    heavy_gloss = {'masters': (0.3,), 'spec': 0.7, 'hw': 0.3}
    check('a plain glossy side heavier than the masters BY THE MATERIAL\'S VOTE outvotes the model in a batch that holds no glossy '
          'pixel (the batch\'s own vote kept the master\'s there)',
          R.closure_to_surface(gl, NE.ShadeContext(2), st0, mat)[1] == 'PHONG'
          and R.closure_to_surface(gl, NE.ShadeContext(2), st0, mat, heavy_gloss)[1] == 'COOK_TORRANCE')

    # ---- the frames. The mask: normal z > 0.5 is the SECOND shader -- a quarter of the Ball's surface, its cap
    W, H = 160, 120
    ball_b = _nd_ball(W, H)
    cap = ball_b & (np.abs(_nd_frame(_nd_mix(_nd_node('diffuse'), _nd_node('emission'), thr=0.5), W, H)[..., :3] - glow).max(-1) < 1e-6)
    rows_cap = [int(y) for y in np.nonzero(ball_b.any(1))[0] if bool(np.all(cap[y][ball_b[y]]))]
    check('the cap fills whole rows of the Ball (the batches that voted for themselves)', len(rows_cap) >= 6, str(len(rows_cap)))
    if len(rows_cap) < 6:
        return
    y0, y1 = min(rows_cap), max(rows_cap) + 1
    pair = lambda m1, m2, thr=0.5: _nd_mix(_nd_master('a', m1), _nd_master('b', m2, _ND_GLOW), thr=thr)   # noqa: E731
    full = _nd_frame(pair('PHONG', 'TOON'), W, H)
    band = _nd_frame(pair('PHONG', 'TOON'), W, H, band=(y0, y1))
    check('two masters (Phong, Toon) by a mask: a band wholly on the Toon side is the full frame\'s rows, bit for bit (the band '
          'voted Toon, the frame Phong)', np.array_equal(band, full[y0:y1]),
          str(float(np.abs(band - full[y0:y1]).max())) if band.shape == full[y0:y1].shape else str(band.shape))
    saved = (R.MIN_CHUNK, R.MAX_CHUNK)
    try:
        R.MIN_CHUNK = R.MAX_CHUNK = 96
        chunked = _nd_frame(pair('PHONG', 'TOON'), W, H)
    finally:
        R.MIN_CHUNK, R.MAX_CHUNK = saved
    check('...and in 96-pixel chunks the one-chunk frame, bit for bit', np.array_equal(chunked, full))
    check('the vote is the SURFACE\'s: Phong holds three quarters of it, and the frame is bitwise the one whose second master is '
          'Phong too', np.array_equal(full, _nd_frame(pair('PHONG', 'PHONG'), W, H)))
    check('...with the mask turned (z > -0.5: Toon holds three quarters) it is bitwise the one whose FIRST master is Toon too',
          np.array_equal(_nd_frame(pair('PHONG', 'TOON', -0.5), W, H), _nd_frame(pair('TOON', 'TOON', -0.5), W, H)))
    sc, st = _nd_scene(pair('PHONG', 'TOON'), W, H)
    g, job = _job_for(sc, st)
    vote = job.lobe_rank(sc.materials[1])
    check('ShadeJob.lobe_rank: one vote per material, read over its own triangles by their area (3/4 against 1/4 of the sphere, '
          'within 0.05), and cached',
          vote is not None and len(vote['masters']) == 2 and abs(vote['masters'][0] - 0.75) < 0.05
          and abs(sum(vote['masters']) - 1.0) < 1e-5 and job.lobe_rank(sc.materials[1]) is vote, str(vote))
    check('...None for a graph-less material (nothing to vote on)', job.lobe_rank(sc.materials[0]) is None)
    _g2, job2 = _job_for(sc, st)

    def _no_context(*_a, **_k):
        raise RuntimeError('no context here')
    job2.context = _no_context
    said = io.StringIO()
    with redirect_stdout(said):
        unread = (job2.lobe_rank(sc.materials[1]), job2.lobe_rank(sc.materials[1]))
    check('...and a vote that cannot be read is None, said ONCE by name (each batch then votes for itself, as before)',
          unread == (None, None) and said.getvalue().count("'Wired': the lobe vote could not be read") == 1
          and 'each batch votes for itself' in said.getvalue(), said.getvalue()[-300:])
    ys, xs = np.nonzero(cap)
    pick = np.linspace(0, ys.size - 1, GSH.PROBE_FRAGMENTS).astype(np.int64)
    bake, _mi, pwhy = GSH._probe_material(job, g, 1, ys[pick], xs[pick])
    check('the deferred probe is a batch too: sixteen fragments on the Toon cap bake the MATERIAL\'s model, Phong',
          bake is not None and bake.get('__model') == 'PHONG', str(pwhy if bake is None else bake.get('__model')))
    d, nbad, _img, _cpu, passes, why = _sim_vs_cpu(sc, st)
    check('...and the plan qualifies with the simulator frame the CPU frame (max < 6e-3, no px > 1e-2)',
          passes is not None and d is not None and d < 6e-3 and nbad == 0, str(why if d is None else (d, nbad)))
    hot = lambda: _nd_mix(_nd_master('a', **{'Specular Level': 2.0}), _nd_node('glossy'), thr=0.5)       # noqa: E731
    full_h = _nd_frame(hot(), W, H)
    lo = _nd_frame(hot(), W, H, band=(0, y0))
    check('a master at Specular Level 2 mixed with a Glossy BSDF by a mask: the band UNDER the glossy cap is the full frame\'s '
          'rows, bit for bit', np.array_equal(lo, full_h[:y0]),
          str(float(np.abs(lo - full_h[:y0]).max())) if lo.shape == full_h[:y0].shape else str(lo.shape))
    ball = _nd_ball(128, 96)
    side = ball & (np.abs(_nd_frame(_nd_mix(_nd_node('diffuse'), _nd_node('emission')))[..., :3] - glow).max(-1) < 1e-6)
    for rate in ('PIXEL', 'VERTEX', 'FACE'):
        fr = _nd_frame(_nd_mix(_nd_master('a'), _nd_node('emission')), shading_rate=rate)
        dev = float(np.abs(fr[side][:, :3] - glow).max())
        check(f'a master mixed with an Emission by a mask at the {rate} rate: the emission side shows its colour (1e-5; black at '
              f'the corner rates)', int(side.sum()) > 100 and dev < 1e-5, str(dev))
    em = _nd_frame(_nd_lone('emission'))
    for first, tag in ((_nd_node('diffuse'), 'a Diffuse BSDF'), (_nd_master('a'), 'a Halcyon Shader')):
        near = _nd_frame(_nd_mix(first, _nd_node('emission'), fac=0.999))
        step = float(np.abs(near - em)[ball][:, :3].max())
        check(f'{tag} mixed with an Emission at Fac 0.999 is within 0.01 of the Emission alone on every Ball pixel (the lobe kept its '
              f'whole ambient term: 0.146 in the blue channel)', step < 0.01, str(step))
    # R255: the ambient share reaches the probe's bake -- shown on the one node that carries a diffuse lobe at PART weight
    # alone, a Principled BSDF at Metallic 0.5. The two Mix Shaders this was first shown on baked that share and still shaded
    # the average of the two nodes' colours through the pass's one chain (0.45 from the CPU's frame); they are refused by name.
    half_nodes, half_link = _nd_node('principled_metal')
    for sock in half_nodes['principled_metal']['inputs']:
        if sock['name'] == 'Metallic':
            sock['default'] = 0.5
    sc, st = _nd_scene(_wired_out(half_nodes, half_link))
    g, job = _job_for(sc, st)
    ys, xs = np.nonzero(ball)
    bake, _mi, pwhy = GSH._probe_material(job, g, 1, ys[::37], xs[::37])
    check('a Principled BSDF at Metallic 0.5: the probe bakes ambient 0.5, the CPU\'s own share (it baked 1.0)',
          bake is not None and abs(bake.get('ambient') - 0.5) < 1e-6, str(pwhy if bake is None else bake.get('ambient')))
    for first, tag, said in ((_nd_node('diffuse'), 'Mix (Diffuse, Glossy, 0.5)',
                              'a Mix Shader blends ShaderNodeBsdfGlossy into the diffuse colour of another lobe'),
                             (_nd_master('a'), 'Mix (Halcyon Shader, Glossy, 0.5)',
                              'a Mix Shader blends a master shader with a glossy lobe alone')):
        sc, st = _nd_scene(_nd_mix(first, _nd_node('glossy'), fac=0.5))
        g, job = _job_for(sc, st)
        ys, xs = np.nonzero(ball)
        bake, _mi, pwhy = GSH._probe_material(job, g, 1, ys[::37], xs[::37])
        check(f'{tag}: the one colour chain cannot carry both lobes, and the probe says so by name (it qualified, and the '
              f'driver shaded another picture)', bake is None and said in str(pwhy), str(pwhy)[:160])


# ------------------------------------------ (21) the emission slot routing

def _em_node(nid, rgb=(1.0, 1.0, 1.0), strength=1.0, color_link=None, strength_link=None):
    """An Emission node: constant or linked Color, constant or linked Strength."""
    return {nid: {'id': nid, 'bl_idname': 'ShaderNodeEmission', 'props': {},
                  'inputs': [_sk('Color', 'RGBA', [rgb[0], rgb[1], rgb[2], 1.0], color_link),
                             _sk('Strength', 'VALUE', strength, strength_link)],
                  'outputs': [{'name': 'Emission', 'type': 'SHADER'}]}}


def _shader_pair(idname, first, second, fac=0.5, fac_link=None):
    """A Mix Shader (Fac, Shader, Shader) or an Add Shader (Shader, Shader)
    over two links; None leaves that socket bare."""
    ins = [_sk('Shader', 'SHADER', None, first), _sk('Shader', 'SHADER', None, second)]
    if idname == 'ShaderNodeMixShader':
        ins.insert(0, _sk('Fac', 'VALUE', fac, fac_link))
    return {'two': {'id': 'two', 'bl_idname': idname, 'props': {}, 'inputs': ins,
                    'outputs': [{'name': 'Shader', 'type': 'SHADER'}]}}


def _wired_twin(graph, programs=None, **settings):
    """(max, pixels over 1e-2, simulator frame, CPU frame, why) of `graph`
    on the Ball: the CPU frame against gpu/shade.simulate over the
    covered pixels; max is None when the plan (or the simulator) refuses."""
    sc, st = _wired_scene(graph, programs)
    for k, v in settings.items():
        setattr(st, k, v)
    d, nbad, img, cpu, _passes, why = _sim_vs_cpu(sc, st)
    return d, nbad, img, cpu, why


def _on_bar(d, nbad):
    """The twin tests' bar: under 6e-3 with no pixel over 1e-2."""
    return d is not None and d < 6e-3 and nbad == 0


def _mirror_twin(rgb):
    """The feature matrix's traced-reflection row (the Box mirrors at 0.5)
    with a colour wired straight into the FLOOR's Surface: (max, pixels
    over 1e-2, simulator frame, CPU frame, the Box's mask, why)."""
    from ..core.bvh import BVH
    from ..core.scene import Material
    from ..gpu import shade as GSH
    from .featurematrix import build
    sc, st = build('traced reflection', 128, 96)
    nodes, link, _pr = _wired_source('colour', rgb)
    sc.materials[0] = Material(name='Wired', index=0, graph=_wired_out(nodes, link))
    st.render_device = 'GPU'
    with redirect_stdout(io.StringIO()):
        cpu = np.asarray(R.render(sc, st))
    g, job = _job_for(sc, st, bvh=BVH(sc.mesh.verts, sc.mesh.tris))
    GSH._PLAN_CACHE.clear()
    passes, why, atl = GSH.plan_frame(job, g)
    if passes is None:
        return None, None, None, cpu, None, why
    img, hit = GSH.simulate(job, g, passes, atl)
    if img is None:
        return None, None, None, cpu, None, hit
    cov = g.tri >= 0
    box = cov & (sc.mesh.mat_index[np.maximum(g.tri, 0)] == 2)
    d = np.abs(img[cov] - cpu[cov][:, :3])
    return float(d.max()), int((d.max(axis=1) > 1e-2).sum()), img, cpu, box, None


def test_emission_slot_routing_twins_an_emission_only_closure():
    """The frame pass emits ONE colour chain. When every lobe of the
    closure is an EMISSION -- a colour wired straight into Surface, an
    Emission node, a Mix or Add Shader of those -- that chain is the light
    the surface gives off and nothing else: no lobe feeds the diffuse or
    the specular slot, so `closure_to_surface` hands back constants there
    and puts the weighted sum of colour x strength in `surf.emission`.
    The probe grants the EMISSION SLOT (`bake['__slot']`), the pass adds
    the chain where `light_surface` adds the emission and bakes the flat
    diffuse, and the plan that refused these graphs by name now draws
    them: the simulator frame is the CPU frame."""
    from ..core.scene import Material
    from ..gpu import material as GM
    from ..gpu import shade as GSH
    from ..gpu.emit import Emitter
    from . import fakedevice

    sc0, st0 = _wired_scene(_wired_out({}, None))
    g0, _job0 = _job_for(sc0, st0)
    ball = (g0.tri >= 0) & (sc0.mesh.mat_index[np.maximum(g0.tri, 0)] == 1)
    src, link, _pr = _wired_source('colour')

    # ---- a colour, a value, a vector and a Coded Shader's Color, straight into Surface
    for kind in ('colour', 'value', 'vector', 'coded'):
        nodes, lk, prog = _wired_source(kind)
        d, nbad, sim, cpu, why = _wired_twin(_wired_out(nodes, lk), prog)
        check(f'a {kind} wired into Surface: the deferred plan QUALIFIES (it refused by name) and the simulator frame is the CPU '
              f'frame (max < 6e-3, no px > 1e-2)', _on_bar(d, nbad), str(why if d is None else (d, nbad)))
    d, nbad, sim, cpu, why = _wired_twin(_wired_out(src, link))
    dark_n, dark_l, _pr = _wired_source('colour', rgb=(0.0, 0.0, 0.0))
    dk, _nb, sim_k, _cpu_k, _why = _wired_twin(_wired_out(dark_n, dark_l))
    gain = float(np.abs((sim - sim_k)[ball] - np.array([0.9, 0.3, 0.1], f32)).max()) if d is not None and dk is not None else None
    check('the twin is not vacuous: the SIMULATOR\'s frame(colour) - frame(black) is the colour at every Ball pixel (1e-6)',
          gain is not None and gain < 1e-6, str(gain))
    check('...and on the Ball alone the two roads are within 1e-5', d is not None and float(np.abs(sim[ball] - cpu[ball][:, :3]).max()) < 1e-5)

    # ---- the pass itself: the chain rides the emission term, the diffuse is the material's constant
    sc, st = _wired_scene(_wired_out(src, link))
    passes = _sim_vs_cpu(sc, st)[4]
    text = next((s for _m, nm, s, _b in (passes or ()) if nm == 'Wired'), '')
    adds = [ln.strip() for ln in text.splitlines() if ln.strip().startswith('total = total +')]
    dif = [ln.strip() for ln in text.splitlines() if ln.strip().startswith('s.diffuse =')]
    check('the pass adds the emitted chain to the total (light_surface\'s `out + surf.emission`)',
          len(adds) == 1 and '_v' in adds[0] and 'vec3(' not in adds[0], str(adds))
    check('...and its diffuse is a constant, never the chain', len(dif) == 1 and '_v' not in dif[0] and dif[0].startswith('s.diffuse = vec3('),
          str(dif))

    # ---- the Emission node, and the Mix / Add Shader over emissions: each chain IS the closure's emission
    e1 = _em_node('e1', (0.9, 0.3, 0.1), 2.0)
    e2 = _em_node('e2', (0.1, 0.8, 0.3), 0.5)
    both = dict(e1, **e2)
    tex = {'uv': {'id': 'uv', 'bl_idname': 'ShaderNodeTexCoord', 'props': {}, 'inputs': [],
                  'outputs': [{'name': 'Generated', 'type': 'VECTOR'}, {'name': 'Normal', 'type': 'VECTOR'},
                              {'name': 'UV', 'type': 'VECTOR'}]},
           'sep': {'id': 'sep', 'bl_idname': 'ShaderNodeSeparateXYZ', 'props': {}, 'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0], ['uv', 2])],
                   'outputs': [{'name': 'X', 'type': 'VALUE'}, {'name': 'Y', 'type': 'VALUE'}, {'name': 'Z', 'type': 'VALUE'}]}}
    rr = {'rr': {'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {}, 'inputs': [_sk('Input', 'RGBA', [0, 0, 0, 1], link)],
                 'outputs': [{'name': 'Output', 'type': 'RGBA'}]}}
    cases = (
        ('an Emission node (constant colour, Strength 2)', dict(e1), ['e1', 0]),
        ('an Emission node with a linked Color and a linked Strength',
         dict(tex, **_em_node('e1', color_link=['uv', 1], strength_link=['sep', 0])), ['e1', 0]),
        ('a Mix Shader of two Emissions at Fac 0.3', dict(both, **_shader_pair('ShaderNodeMixShader', ['e1', 0], ['e2', 0], 0.3)), ['two', 0]),
        ('a Mix Shader of two Emissions under a per-pixel Fac',
         dict(both, **tex, **_shader_pair('ShaderNodeMixShader', ['e1', 0], ['e2', 0], 0.5, ['sep', 1])), ['two', 0]),
        ('an Add Shader of two Emissions', dict(both, **_shader_pair('ShaderNodeAddShader', ['e1', 0], ['e2', 0])), ['two', 0]),
        ('a Mix Shader of an Emission and a wired colour (the explicit lobe beside the implicit one)',
         dict(src, **e2, **_shader_pair('ShaderNodeMixShader', ['e2', 0], link, 0.4)), ['two', 0]),
        ('a Mix Shader of an Emission and a BARE socket (the empty closure adds no light)',
         dict(e1, **_shader_pair('ShaderNodeMixShader', ['e1', 0], None, 0.25)), ['two', 0]),
        ('an Add Shader of a wired colour and a BARE socket', dict(src, **_shader_pair('ShaderNodeAddShader', link, None)), ['two', 0]),
        ('a colour through a Reroute', dict(src, **rr), ['rr', 0]),
    )
    for label, nodes, lk in cases:
        d, nbad, _sim, _cpu, why = _wired_twin(_wired_out(nodes, lk))
        check(f'{label}: the plan qualifies and the simulator frame is the CPU frame', _on_bar(d, nbad), str(why if d is None else (d, nbad)))
    full = _wired_cpu(_wired_out(dict(e1), ['e1', 0]))
    part = _wired_cpu(_wired_out(dict(e1, **_shader_pair('ShaderNodeMixShader', ['e1', 0], None, 0.25)), ['two', 0]))
    dim = float(np.abs((full - part)[ball][:, :3] - np.array([0.9, 0.3, 0.1], f32) * 2.0 * 0.25).max())
    check('a bare Mix side SCALES the emission by its weight on the CPU (0.75 of it; a master lobe would be normalised back to full)',
          dim < 1e-6, str(dim))

    # ---- the constants the pass bakes are the CPU's own for THIS material, never the engine's defaults
    plain_sim, plain_cpu = sim, cpu
    sc, st = _wired_scene(_wired_out(src, link))
    sc.materials[1].diffuse, sc.materials[1].diffuse_level = (0.25, 0.55, 0.2), 0.7
    sc.materials[1].specular, sc.materials[1].model = (0.2, 0.9, 0.4), 'LAMBERT'
    d, nbad, sim, cpu, _passes, why = _sim_vs_cpu(sc, st)
    check('a colour wired into the Surface of a material with its own fallback diffuse, level and model: the simulator frame is the CPU frame',
          _on_bar(d, nbad), str(why if d is None else (d, nbad)))
    moved = float(np.abs((sim - plain_sim)[ball] - (cpu - plain_cpu)[ball][:, :3]).max()) if d is not None else None
    check('...and the simulator\'s Ball moves with that material exactly as the CPU\'s does (whatever closure_to_surface makes of a '
          'surface with no diffuse lobe, the pass bakes THAT), within 1e-5', moved is not None and moved < 1e-5, str(moved))

    # ---- the rates and the shadeless early return
    vn, vl, _pr = _wired_source('vector')
    for rate in ('VERTEX', 'FACE'):
        d, nbad, _sim, _cpu, why = _wired_twin(_wired_out(vn, vl), shading_rate=rate)
        check(f'a vector wired into Surface at the {rate} rate (the emission rides the CPU-lit corners, the pass multiplies the constant '
              f'diffuse): the simulator frame is the CPU frame', _on_bar(d, nbad), str(why if d is None else (d, nbad)))
    faint_n, faint_l, _pr = _wired_source('colour')
    faint_n['src']['props']['value'] = [0.9, 0.3, 0.1, 0.3]
    for model in ('DS_DECAL', 'DECAL_ALPHA', 'N64_BLENDRGBA'):
        d, nbad, _sim, _cpu, why = _wired_twin(_wired_out(faint_n, faint_l), force_model=model, shading_rate='VERTEX')
        check(f'a colour whose ALPHA is 0.3, wired into Surface under {model} (the decal combine reads the albedo pass\'s alpha, the opaque '
              f'1.0 -- never the routed chain\'s): the simulator frame is the CPU frame', _on_bar(d, nbad), str(why if d is None else (d, nbad)))
    glossy = dict(faint_n, gl={'id': 'gl', 'bl_idname': 'ShaderNodeBsdfGlossy', 'props': {'distribution': 'GGX'},
                               'inputs': [_sk('Color', 'RGBA', [1, 1, 1, 1], faint_l), _sk('Roughness', 'VALUE', 0.3)],
                               'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]})
    for model in ('DS_DECAL', 'DECAL_ALPHA', 'N64_BLENDRGBA'):
        d, nbad, _sim, _cpu, why = _wired_twin(_wired_out(glossy, ['gl', 0]), force_model=model, shading_rate='VERTEX')
        check(f'found on the way, the SPECULAR route under {model}: a lone Glossy BSDF whose colour carries alpha 0.3 drew 0.48 off the CPU '
              f'(the routed chain\'s alpha read as the texel\'s); the simulator frame is the CPU frame', _on_bar(d, nbad),
              str(why if d is None else (d, nbad)))
    d, nbad, _sim, _cpu, why = _wired_twin(_wired_out(vn, vl), force_model='CONSTANT')
    check('a vector wired into Surface under the CONSTANT model (diffuse x level + emission, no light): the simulator frame is the CPU frame',
          _on_bar(d, nbad), str(why if d is None else (d, nbad)))

    # ---- beside an Ambient Only lamp: the light row's ambient tail (R254) is read by the routed pass like any other
    from ..core.scene import Light
    sc, st = _wired_scene(_wired_out(vn, vl))
    amb = Light(type='POINT', name='Amb', position=(0.0, 0.0, 3.0), color=(0.4, 0.6, 1.0), energy=0.4, shadow='NONE')
    amb.ambient_only = True
    sc.lights = list(sc.lights) + [amb]
    d, nbad, _sim, amb_cpu, _passes, why = _sim_vs_cpu(sc, st)
    check('a vector wired into Surface in a frame with an Ambient Only lamp: the simulator frame is the CPU frame', _on_bar(d, nbad),
          str(why if d is None else (d, nbad)))
    check('...and the ambient lamp is in that frame (it moves the CPU picture by more than 0.1)',
          float(np.abs(amb_cpu - _wired_cpu(_wired_out(vn, vl))).max()) > 0.1)

    # ---- an Image Texture straight into Surface (the quick look at a texture), nearest and through the mip footprint
    for label, kw in (('the scene\'s default filter', {}), ('TRILINEAR with mipmaps', {'tex_filter': 'TRILINEAR', 'tex_mipmap': True})):
        st = base_settings(128, 96, shadows=True, **kw)
        st.color_depth, st.dither, st.output_scale = '24', 'NONE', 'NONE'
        sc = demo_scene(st, with_texture=True)
        img_nodes = {'src': {'id': 'src', 'bl_idname': 'ShaderNodeTexImage', 'props': {'image': 'checker', 'interpolation': 'Linear', 'extension': 'REPEAT'},
                             'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0])],
                             'outputs': [{'name': 'Color', 'type': 'RGBA'}, {'name': 'Alpha', 'type': 'VALUE'}]}}
        sc.materials[1] = Material(name='Wired', index=1, graph=_wired_out(img_nodes, ['src', 0]))
        d, nbad, _img, _cpu, _p, why = _sim_vs_cpu(sc, st)
        check(f'an Image Texture wired into Surface, {label}: the simulator frame is the CPU frame', _on_bar(d, nbad), str(why if d is None else (d, nbad)))

    # ---- a ray hit on the routed surface: the mirror Box shows the emissive floor on both roads
    d, nbad, sim, cpu, box, why = _mirror_twin((0.9, 0.3, 0.1))
    dk, _nb, sim_k, cpu_k, _box, _why = _mirror_twin((0.0, 0.0, 0.0))
    check('traced reflection, a colour wired into the FLOOR\'s Surface: the plan qualifies and the simulator frame is the CPU frame',
          _on_bar(d, nbad), str(why if d is None else (d, nbad)))
    if d is not None and dk is not None:
        seen = float(np.abs(sim[box] - sim_k[box]).max())
        seen_cpu = float(np.abs(cpu[box] - cpu_k[box])[:, :3].max())
        check('...and the hit pass carries it: the emission moves the mirror\'s pixels by the same 0.45 on both roads (0.5 x 0.9)',
              abs(seen - 0.45) < 1e-3 and abs(seen_cpu - 0.45) < 1e-3, f'sim {seen} cpu {seen_cpu}')

    # ---- two routed materials: one structure, so one compiled text -- the colours ride the material texels
    sc, st = _wired_scene(_wired_out(src, link))
    other_n, other_l, _pr = _wired_source('colour', rgb=(0.1, 0.7, 0.9))
    sc.materials[2] = Material(name='Wired2', index=2, graph=_wired_out(other_n, other_l))
    d, nbad, _img, _cpu, passes, why = _sim_vs_cpu(sc, st)
    check('two materials, each a colour wired into Surface: the simulator frame is the CPU frame', _on_bar(d, nbad), str(why if d is None else (d, nbad)))
    texts = {nm: s for _m, nm, s, _b in (passes or ()) if nm in ('Wired', 'Wired2')}
    check('...and their passes are ONE source text (a colour change is a texel, not a recompile)',
          len(texts) == 2 and texts['Wired'] == texts['Wired2'])

    # ---- what the one chain cannot carry is still refused, by name
    dif = {'dif': {'id': 'dif', 'bl_idname': 'ShaderNodeBsdfDiffuse', 'props': {},
                   'inputs': [_sk('Color', 'RGBA', [0.2, 0.3, 0.9, 1.0]), _sk('Roughness', 'VALUE', 0.0)],
                   'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}}
    for label, fac in (('at Fac 0.5', 0.5), ('at Fac 1 (the diffuse lobe weighs nothing, and is still a lobe: the route is structural)', 1.0)):
        passes, why = _wired_plan(_wired_out(dict(e1, **dif, **_shader_pair('ShaderNodeMixShader', ['dif', 0], ['e1', 0], fac)), ['two', 0]))
        check(f'a Diffuse BSDF mixed with an Emission {label}: refused as a raw EMISSION lobe', passes is None and 'a raw EMISSION lobe' in str(why), str(why))
    mx = {'mx': {'id': 'mx', 'bl_idname': 'HALCYON_MaxBlendNode', 'props': {},
                 'inputs': [_sk('Material 1', 'SHADER', None, ['e1', 0]), _sk('Material 2', 'SHADER', None, ['e2', 0]), _sk('Mix Amount', 'VALUE', 0.3)],
                 'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}}
    passes, why = _wired_plan(_wired_out(dict(both, **mx), ['mx', 0]))
    check('two Emissions through a Max Blend (its chain drops a bare side OUT; an emission lobe is scaled): refused by that node\'s name, word for word',
          passes is None and why == "'Wired': " + GSH.emission_route_refusal('HALCYON_MaxBlendNode'), str(why))
    behind_mix = dict(both, **mx, **_shader_pair('ShaderNodeMixShader', ['mx', 0], ['e1', 0], 0.5))
    passes, why = _wired_plan(_wired_out(behind_mix, ['two', 0]))
    check('...and so is a Max Blend BEHIND a Mix Shader (the walk follows every shader input)',
          passes is None and why == "'Wired': " + GSH.emission_route_refusal('HALCYON_MaxBlendNode'), str(why))
    behind_rr = dict(both, **mx, rr={'id': 'rr', 'bl_idname': 'NodeReroute', 'props': {}, 'inputs': [_sk('Input', 'SHADER', None, ['mx', 0])],
                                     'outputs': [{'name': 'Output', 'type': 'SHADER'}]})
    passes, why = _wired_plan(_wired_out(behind_rr, ['rr', 0]))
    check('...and a Max Blend behind a Reroute (the walk follows the Reroute)',
          passes is None and why == "'Wired': " + GSH.emission_route_refusal('HALCYON_MaxBlendNode'), str(why))
    check('the refusal names the nodes the route IS proven on',
          all(part in GSH.emission_route_refusal('X') for part in ('through X', 'Emission, Mix Shader, Add Shader and Reroute', 'shades on the CPU exactly')))

    # ---- the walk and the emitter's bare-socket rule
    check('EMISSION_ROUTE_NODES is the four proven nodes',
          GM.EMISSION_ROUTE_NODES == ('ShaderNodeEmission', 'ShaderNodeMixShader', 'ShaderNodeAddShader', 'NodeReroute'))
    from ..core import nodeeval as NE
    lobe = NE.Closure().add('EMISSION', 1.0)
    g_mix = _wired_out(dict(both, **_shader_pair('ShaderNodeMixShader', ['e1', 0], ['e2', 0])), ['two', 0])
    g_max = _wired_out(dict(both, **mx), ['mx', 0])
    check('emission_route_block: a Mix Shader of Emissions is open (None); a value chain on a shader socket is open; a bare socket is open',
          GM.emission_route_block(g_mix, {('two', 0): lobe, ('e1', 0): lobe, ('e2', 0): lobe}) is None
          and GM.emission_route_block(_wired_out(src, link), {('src', 0): np.ones((4, 4), f32)}) is None
          and GM.emission_route_block(_wired_out(dict(e1, **_shader_pair('ShaderNodeAddShader', ['e1', 0], None)), ['two', 0]),
                                      {('two', 0): lobe, ('e1', 0): lobe}) is None)
    check('emission_route_block: a Max Blend stops it, by its bl_idname',
          GM.emission_route_block(g_max, {('mx', 0): lobe, ('e1', 0): lobe, ('e2', 0): lobe}) == 'HALCYON_MaxBlendNode')
    em = Emitter({})
    check('the emitter writes zero for a bare shader socket ONLY under the route (bare_shader_zero is off by default)', em.bare_shader_zero is False)
    pair = _shader_pair('ShaderNodeAddShader', None, None)['two']
    em.bare_shader_zero = True
    check('...and under it the socket is vec4(0, 0, 0, 1)', em.input_indexed(pair, 'Shader', 0, 'vec4') == 'vec4(0.0, 0.0, 0.0, 1.0)')

    # ---- the device road end to end: the GPU device DRAWS it (the fake driver), within the bar of the CPU device's frame
    lit = _wired_cpu(_wired_out(src, link))
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    sc, st = _wired_scene(_wired_out(src, link), device='GPU')
    buf = io.StringIO()
    with fakedevice.installed() as dev:
        with redirect_stdout(buf):
            gpu = np.asarray(R.render(sc, st))
        n_shaders = len(dev.shaders)
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    said = buf.getvalue()
    dd = np.abs(gpu[..., :3] - lit[..., :3]) if gpu.shape == lit.shape else None
    check('the GPU device road shades the wired colour on the driver: material passes drawn, no "shading on the CPU" line',
          n_shaders >= 1 and 'material pass' in said and 'shading on the CPU' not in said, said[-300:])
    check('...and its frame is the CPU device\'s within the bar (max < 6e-3, no px > 1e-2)',
          dd is not None and float(dd.max()) < 6e-3 and int((dd.max(axis=-1) > 1e-2).sum()) == 0,
          str(None if dd is None else float(dd.max())))


# ----------------------------------------------- (23) the world tree's programs


#: the reported sky: a coded shader that writes one colour, and the RGB node
#: of that colour it has to match
_SKY_RGB = (0.15, 0.35, 0.8)
_CODE_SKY = _code_says('0.15, 0.35, 0.8')

#: what each Coded Shader input reads in a WORLD tree: the output of the
#: stock node that reads the same field of the world evaluator's context
#: (bl_idname, output socket type, output name), or the constant a context
#: with no such thing holds. Every name of shaders.codegen.VARYINGS is here
_SKY_INPUTS = {
    'I': ('ShaderNodeCameraData', 'NodeSocketVector', 'View Vector'),
    'vObject': ('ShaderNodeTexCoord', 'NodeSocketVector', 'Generated'),
    'vNormal': ('ShaderNodeTexCoord', 'NodeSocketVector', 'Normal'),
    'N': ('ShaderNodeTexCoord', 'NodeSocketVector', 'Normal'),
    'normal': ('ShaderNodeTexCoord', 'NodeSocketVector', 'Normal'),
    'vUV': ('ShaderNodeTexCoord', 'NodeSocketVector', 'UV'),
    'uv': ('ShaderNodeTexCoord', 'NodeSocketVector', 'UV'),
    'vUv': ('ShaderNodeTexCoord', 'NodeSocketVector', 'UV'),
    'texCoord': ('ShaderNodeTexCoord', 'NodeSocketVector', 'UV'),
    'vScreenUV': ('ShaderNodeTexCoord', 'NodeSocketVector', 'Window'),
    'vPosition': ('ShaderNodeNewGeometry', 'NodeSocketVector', 'Position'),
    'P': ('ShaderNodeNewGeometry', 'NodeSocketVector', 'Position'),
    'worldPos': ('ShaderNodeNewGeometry', 'NodeSocketVector', 'Position'),
    'vTangent': ('ShaderNodeNewGeometry', 'NodeSocketVector', 'Tangent'),
    'vGeoNormal': ('ShaderNodeNewGeometry', 'NodeSocketVector', 'True Normal'),
    'vView': ('ShaderNodeNewGeometry', 'NodeSocketVector', 'Incoming'),
    'V': ('ShaderNodeNewGeometry', 'NodeSocketVector', 'Incoming'),
    'vBackfacing': ('ShaderNodeNewGeometry', 'NodeSocketFloat', 'Backfacing'),
    'vRandom': ('ShaderNodeNewGeometry', 'NodeSocketFloat', 'Random Per Island'),
    'vDepth': ('ShaderNodeCameraData', 'NodeSocketFloat', 'View Z Depth'),
    'vColor': ('ShaderNodeVertexColor', 'NodeSocketColor', 'Color'),
    'iTime': ('HALCYON_ScreenInfoNode', 'NodeSocketFloat', 'Time'),
    'time': ('HALCYON_ScreenInfoNode', 'NodeSocketFloat', 'Time'),
    'iFrame': ('HALCYON_ScreenInfoNode', 'NodeSocketFloat', 'Frame'),
    # no stock node hands these on: the context's own defaults
    'vUV2': (0.0, 0.0, 0.0), 'vBitangent': (0.0, 0.0, 0.0), 'vCamera': (0.0, 0.0, 0.0),
    'gl_FragCoord': (0.0, 0.0, 0.0), 'iResolution': (0.0, 0.0, 1.0),
}

#: the inputs a sky has nothing for: each reads exactly this in a world tree
_SKY_NOTHING = {
    'vUV': 0.0, 'uv': 0.0, 'vUv': 0.0, 'texCoord': 0.0, 'vUV2': 0.0, 'vGeoNormal': 0.0, 'vBitangent': 0.0,
    'vDepth': 0.0, 'vBackfacing': 0.0, 'vRandom': 0.0, 'vScreenUV': 0.0, 'vCamera': 0.0, 'gl_FragCoord': 0.0,
    'vColor': 1.0,
}


def _sky_reads(name, gtype, sign=''):
    """A coded shader that writes the input `name` as its colour (`sign`
    '-': its negative, for a reader that keeps the positive part alone)."""
    kind = 'int' if gtype.base == 'int' else ('float', 'vec2', 'vec3', 'vec4')[gtype.n - 1]
    value = {'int': f'vec4(vec3({sign}float({name})), 1.0)', 'float': f'vec4(vec3({sign}{name}), 1.0)',
             'vec2': f'vec4({sign}{name}, 0.0, 1.0)', 'vec3': f'vec4({sign}{name}, 1.0)',
             'vec4': f'vec4({sign}{name}.xyz, 1.0)'}[kind]
    declared = '' if name == 'gl_FragCoord' else f'in {kind} {name};\n'
    return f'{declared}out vec4 Color;\n\nvoid main() {{\n    Color = {value};\n}}\n'


def _sky_tree(feed, strength=1.0, background=True):
    """A world's node tree: `feed(tree)` -> Background (Color) -> World
    Output, `feed` handing back the output socket it wires. Without the
    Background that socket goes straight into the World Output's Surface."""
    tree = types.SimpleNamespace(name='World Nodetree', nodes=_CodeNodes(), links=_CodeLinks())
    out = _code_plain(tree, 'World Output', 'ShaderNodeOutputWorld', ins=(('NodeSocketShader', 'Surface'),),
                      is_active_output=True)
    sock = feed(tree)
    if background:
        bg = _code_plain(tree, 'Background', 'ShaderNodeBackground',
                         ins=(('NodeSocketColor', 'Color'), ('NodeSocketFloat', 'Strength')),
                         outs=(('NodeSocketShader', 'Background'),))
        bg.inputs['Strength'].default_value = strength
        tree.links.new(sock, bg.inputs['Color'])
        sock = bg.outputs['Background']
    tree.links.new(sock, out.inputs['Surface'])
    return tree


def _sky_rgb(tree, rgb, name='RGB'):
    """An RGB node of that colour in `tree`: its Color output."""
    node = _code_plain(tree, name, 'ShaderNodeRGB', outs=(('NodeSocketColor', 'Color'),))
    node.outputs['Color'].default_value = (*rgb, 1.0)
    return node.outputs['Color']


def _sky_value(tree, value, name='Value'):
    node = _code_plain(tree, name, 'ShaderNodeValue', outs=(('NodeSocketFloat', 'Value'),))
    node.outputs['Value'].default_value = value
    return node.outputs['Value']


def _sky_sum(tree, socks):
    """The sum of those Color outputs: a chain of Add mixes at factor 1."""
    acc = socks[0]
    for k, sock in enumerate(socks[1:]):
        mix = _code_plain(tree, 'Mix' if not k else f'Mix.{k:03d}', 'ShaderNodeMixRGB',
                          ins=(('NodeSocketFloat', 'Fac'), ('NodeSocketColor', 'Color1'), ('NodeSocketColor', 'Color2')),
                          outs=(('NodeSocketColor', 'Color'),), blend_type='ADD', use_clamp=False)
        mix.inputs['Fac'].default_value = 1.0
        tree.links.new(acc, mix.inputs['Color1'])
        tree.links.new(sock, mix.inputs['Color2'])
        acc = mix.outputs['Color']
    return acc


def _sky_exported(tree):
    """A stand-in World wearing `tree` through the REAL export_scene (the
    world block is what is under test, so nothing of it is rebuilt here):
    (the exported core World, the export's warnings)."""
    from . import fakeblender as FB
    from .. import export as EX
    from ..core.settings import RenderSettings
    props, _engine = FB.install()
    depsgraph, scene, _hs, _mat = FB.build_scene(props)
    scene.world = types.SimpleNamespace(name='World', color=(0.05, 0.05, 0.05), use_nodes=True, node_tree=tree,
                                        halcyon=FB.live(props.HalcyonWorldSettings, mode='NODES'))
    warnings = []
    with redirect_stdout(io.StringIO()):
        sc = EX.export_scene(depsgraph, RenderSettings(), warnings)
    return sc.world, warnings


def _sky_scene(world, size=(96, 72), device='CPU', mirror=0.0):
    """The demo scene under that world: (scene, settings). `mirror` makes
    the Ball reflect its environment by that much."""
    st = base_settings(size[0], size[1], shadows=False)
    st.transparency, st.render_device = 'NONE', device
    sc = demo_scene(st, with_texture=False)
    sc.world = world
    if mirror:
        sc.materials[1].reflect_level = mirror
    return sc, st


def _sky_frame(world, **kw):
    """The CPU's frame of the demo scene under that world."""
    sc, st = _sky_scene(world, **kw)
    with redirect_stdout(io.StringIO()):
        return np.asarray(R.render(sc, st))


def _sky_open(size=(96, 72)):
    """The pixels of that frame no surface covers: the sky's own."""
    from ..core import raster as CR
    sc, _st = _sky_scene(None, size)
    _view, _proj, vp, _eye = R.camera_matrices(sc.camera, size[0], size[1])
    g = CR.GBuffer(size[0], size[1])
    CR.rasterize(sc.mesh.verts, sc.mesh.tris, vp, size[0], size[1], gbuf=g)
    return ~g.mask()


def test_code_node_in_the_world_tree():
    """A Coded Shader in a WORLD's node tree drew a black sky. The node is
    offered there (HalcyonNodeBase.poll takes any ShaderNodeTree) and
    export.serialize_tree compiled its program -- into a dict literal the
    world export handed it and kept no reference to. core/scene.World had a
    field for the ground material's programs and none for its own tree's;
    core/render.world_color, the one place a world graph is evaluated, built
    its evaluator over an empty dict, and n_halcyon_code answers zeros for a
    node with no program. No warning, on any road: the GPU sky pass refuses
    every world graph but a lone Background by name, so the GPU device drew
    the same zeros from the CPU's evaluator. The programs ride the World
    now (`programs`, beside `ground_programs`), filed under the graph ids
    serialize_tree writes, and the world evaluator is handed them -- so a
    node group in the world tree finds its own, as a material's does. The
    shader's inputs read the world evaluator's context, as every other node
    of a world tree does: the ray, and the context's defaults for what a
    sky has none of."""
    import dataclasses
    import importlib
    import pickle
    from . import fakebpy
    from . import fakedevice
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    from ..core import mathx as MX
    from ..core import nodeeval as NE
    from ..core.scene import World
    from ..gpu import shade as GSH
    from ..gpu import sky as GSKY
    from ..presets import skies as SKP
    from ..shaders.codegen import VARYINGS

    f3 = lambda rgb: np.asarray(rgb, f32)                       # noqa: E731

    def coded(source, name='Coded Shader', gain=None, surface=False):
        """feed: a Coded Shader built from `source` (its Gain linked to a
        Value node reading `gain`), handing on its Color -- or, as a
        surface, the closure of its first output."""
        def feed(tree):
            node = _code_coded(SN, tree, name, _code_text(name, source))
            if gain is not None:
                tree.links.new(_sky_value(tree, gain), node.inputs['Gain'])
            if surface:
                node.as_surface = True
                node.compile_source()
            return node.outputs['Surface' if surface else 'Color']
        return feed

    def rgb(colour):
        return lambda tree: _sky_rgb(tree, colour)

    def grouped(inner, name='Group', gain=1.0):
        """feed: a group node holding `inner` (a group's tree)."""
        return lambda tree: _code_group_node(tree, name, inner, gain).outputs['Color']

    def world_of(feed, **kw):
        return _sky_exported(_sky_tree(feed, **kw))[0]

    def same(a, b):
        return bool(np.array_equal(a, b))

    def as_1920(world):
        """The same export as 1.92.0 handed the renderer: the graph, and
        no program for it."""
        return dataclasses.replace(world, programs=None)

    open_ = _sky_open()
    n_open = int(open_.sum())

    def sky_is(img, colour):
        """Every sky pixel of the frame is exactly that colour, opaque."""
        return bool((img[open_][:, :3] == f3(colour)).all() and (img[open_][:, 3] == 1.0).all())

    # ---- the report: Coded Shader (Color) -> Background (Color) -> World Output (Surface)
    world, warns = _sky_exported(_sky_tree(coded(_CODE_SKY)))
    check('the reported world: the export keeps the program its Coded Shader compiles, under the node\'s graph id, '
          'beside the graph (1.92.0 compiled it into a dict nothing kept)',
          world.mode == 'NODES' and sorted(world.programs or {}) == ['Coded Shader'] and not warns
          and world.programs['Coded Shader'].source == world.graph['nodes']['Coded Shader']['props']['source_text']
          == _CODE_SKY, f'{sorted(getattr(world, "programs", None) or {})} {warns}')
    sky = _sky_frame(world)
    plain = _sky_frame(world_of(rgb(_SKY_RGB)))
    check(f'the sky is the shader\'s colour: all {n_open} uncovered pixels of the 96x72 frame read exactly '
          f'{_SKY_RGB}', n_open > 2000 and sky_is(sky, _SKY_RGB), f'{n_open} {sky[open_][:, :3].mean(axis=0)}')
    check('...and the frame is the frame of an RGB node of that colour in the node\'s place, bit for bit',
          same(sky, plain) and sky_is(plain, _SKY_RGB), str(_dmax(sky, plain)))
    old = _sky_frame(as_1920(world))
    check('the 1.92.0 export of the same tree drew a black sky (these frames can tell)',
          sky_is(old, (0.0, 0.0, 0.0)) and not same(old, sky), str(old[open_][:, :3].max()))
    check('a World built by hand has no programs and none is asked for (the field\'s default is None)',
          World().programs is None and same(_sky_frame(World(mode='NODES', graph=world.graph)), old)
          and 'programs' in {f.name for f in dataclasses.fields(World)})
    check('the programs travel with the node tree, never with a sky preset or a sky file',
          'programs' not in SKP.sky_fields() and 'graph' not in SKP.sky_fields())

    # ---- the node as Add > Coded Shader leaves it: the starter shader, inline, no Text
    fresh, warns = _sky_exported(_sky_tree(lambda tree: _code_coded(SN, tree, 'Coded Shader', None).outputs['Color']))
    started = _sky_frame(fresh)[open_][:, :3]
    shades = len(np.unique(started, axis=0))
    check('a node nobody has typed in yet draws its starter shader on the sky: the base colour in its bands, where '
          'the 1.92.0 export of it was black', sorted(fresh.programs) == ['Coded Shader'] and not warns
          and float(started.min()) > 0.1 and 2 <= shades <= 7 and bool((started[:, 0] > started[:, 2]).all())
          and sky_is(_sky_frame(as_1920(fresh)), (0.0, 0.0, 0.0)), f'{shades} shades, min {started.min()} {warns}')

    # ---- the sockets feed the program there too, and the Background's Strength scales it
    linked = _sky_frame(world_of(coded(_CODE_BLUE, gain=0.7), strength=1.3))
    wanted = f3((0.05, 0.05, 0.7)) * f32(1.3)
    check('a linked uniform reaches the world\'s program: Gain from a Value node at 0.7 under a Background of '
          'Strength 1.3 is the RGB node\'s frame, bit for bit',
          same(linked, _sky_frame(world_of(rgb((0.05, 0.05, 0.7)), strength=1.3))) and sky_is(linked, wanted),
          str(linked[open_][:, :3].mean(axis=0)))

    # ---- the other two ways a coded colour reaches the World Output
    straight = _sky_frame(world_of(coded(_CODE_SKY), background=False))
    check('the Color wired straight into the World Output\'s Surface (an Emission of it) is the same sky, bit for '
          'bit', same(straight, sky), str(_dmax(straight, sky)))
    surf_world, warns = _sky_exported(_sky_tree(coded(_CODE_SKY, surface=True), background=False))
    check('Output as Surface: the node\'s own closure into the World Output is the same sky, bit for bit',
          [o['name'] for o in surf_world.graph['nodes']['Coded Shader']['outputs']] == ['Surface', 'Color']
          and surf_world.graph['nodes']['Coded Shader']['props']['as_surface'] is True and not warns
          and same(_sky_frame(surf_world), sky), str(_dmax(_sky_frame(surf_world), sky)))

    # ---- inside a node group: the program is filed under the node's path and found there
    in_group, warns = _sky_exported(_sky_tree(grouped(_code_group_tree(SN, _code_text('blue', _CODE_BLUE)))))
    check('a Coded Shader inside a node group of the world tree: its program is kept under its path',
          sorted(in_group.programs) == ['Group/Coded Shader'] and not warns
          and in_group.programs['Group/Coded Shader'].source == _CODE_BLUE
          and sorted(in_group.graph['nodes']['Group']['group']['nodes'])
          == ['Group/Coded Shader', 'Group/Group Input', 'Group/Group Output'], f'{sorted(in_group.programs)} {warns}')
    grp = _sky_frame(in_group)
    check('...and its sky is the RGB node\'s (the group\'s Gain, 1.0, through the Group Input), bit for bit',
          sky_is(grp, (0.05, 0.05, 1.0)) and same(grp, _sky_frame(world_of(rgb((0.05, 0.05, 1.0))))),
          str(grp[open_][:, :3].mean(axis=0)))
    check('...the same shader in the world\'s own tree draws that frame too',
          same(grp, _sky_frame(world_of(coded(_CODE_BLUE, gain=1.0)))))
    check('...where the 1.92.0 export of the group drew black', sky_is(_sky_frame(as_1920(in_group)), (0.0, 0.0, 0.0)))

    def pair(inner='Coded Shader'):
        """The world's own Coded Shader (RED, Gain 0.7) plus a group's
        (BLUE, Gain 1.0): both under the default name unless told."""
        def feed(tree):
            top = coded(_CODE_RED, gain=0.7)(tree)
            inside = _code_group_tree(SN, _code_text('blue', _CODE_BLUE), coded=inner)
            return _sky_sum(tree, [top, grouped(inside)(tree)])
        return feed

    both, warns = _sky_exported(_sky_tree(pair()))
    check('the world\'s Coded Shader beside a group\'s, both under the default name: two programs, each its own',
          sorted(both.programs) == ['Coded Shader', 'Group/Coded Shader'] and not warns
          and both.programs['Coded Shader'].source == _CODE_RED
          and both.programs['Group/Coded Shader'].source == _CODE_BLUE, f'{sorted(both.programs)} {warns}')
    summed = _sky_frame(both)
    two_rgb = _sky_frame(world_of(lambda tree: _sky_sum(tree, [_sky_rgb(tree, (0.7, 0.05, 0.05)),
                                                              _sky_rgb(tree, (0.05, 0.05, 1.0), 'RGB.001')])))
    check('...their sum is the frame of the same trees with the inner node renamed, and of two RGB nodes through '
          'the same Mix, bit for bit', same(summed, _sky_frame(world_of(pair('Coded Shader.001'))))
          and same(summed, two_rgb) and sky_is(summed, f3((0.7, 0.05, 0.05)) + f3((0.05, 0.05, 1.0))),
          str(summed[open_][:, :3].mean(axis=0)))
    nest = _code_group_tree(SN, nested=_code_group_tree(SN, _code_text('green', _CODE_GREEN)))
    deep, warns = _sky_exported(_sky_tree(grouped(nest, 'Outer', gain=0.6)))
    check('a group in a group: the program two levels down is found by its whole path',
          sorted(deep.programs) == ['Outer/Group/Coded Shader'] and not warns
          and sky_is(_sky_frame(deep), (0.05, 0.6, 0.05)), f'{sorted(deep.programs)} {warns}')

    # ---- a source that does not compile: no program, a warning by the node's id, zeros and no error
    broken = _CODE_SKY.replace('0.15, 0.35, 0.8', 'nothing, 0.35, 0.8')
    bad, warns = _sky_exported(_sky_tree(coded(broken)))
    check('a world Coded Shader that does not compile files no program and the export warns by the node\'s id',
          bad.programs == {} and len(warns) == 1 and warns[0].startswith('Coded Shader: line ')
          and "undeclared identifier 'nothing'" in warns[0], f'{sorted(bad.programs)} {warns}')
    inner = _code_group_tree(SN, _code_text('blue', _CODE_BLUE))
    inner.nodes.get('Coded Shader').source = _code_text('bad', broken)       # edited after its sockets were built
    bad_in, warns = _sky_exported(_sky_tree(grouped(inner)))
    check('...inside a group, by its path', bad_in.programs == {} and len(warns) == 1
          and warns[0].startswith('Group/Coded Shader: line '), str(warns))
    check('...and its sky is black, as a node without a program reads on every road',
          sky_is(_sky_frame(bad), (0.0, 0.0, 0.0)))

    # ---- the inputs: what the world evaluator's context gives every other node, or the context's
    # defaults -- and nothing raises (STRICT lets no node error be swallowed)
    check('every input the Coded Shader binds is accounted for below', set(_SKY_INPUTS) == set(VARYINGS)
          and set(_SKY_NOTHING) <= set(VARYINGS), str(sorted(set(_SKY_INPUTS) ^ set(VARYINGS))))
    rng = np.random.default_rng(21)
    dirs = rng.normal(size=(64, 3)).astype(f32)
    unit = MX.normalize(dirs)
    sc_in, st_in = _sky_scene(None)
    sc_in.time, sc_in.frame = 2.5, 61
    eye = np.asarray(sc_in.camera.matrix_world, f32)[:3, 3]

    def reads(world_):
        sc_in.world = world_
        return np.asarray(R.world_color(sc_in, st_in, dirs, {}, eye=eye))

    def stock(idname, stype, output):
        def feed(tree):
            return _code_plain(tree, 'Stock', idname, outs=((stype, output),)).outputs[output]
        return feed

    strict = NE.STRICT
    NE.STRICT = True
    got, raised, differs = {}, [], []
    try:
        for name in sorted(VARYINGS):
            source = _sky_reads(name, VARYINGS[name][1])
            world_, warns = _sky_exported(_sky_tree(coded(source)))
            if warns or sorted(world_.programs) != ['Coded Shader']:
                raised.append(f'{name}: {warns}')
                continue
            try:
                got[name] = reads(world_)
                want = _SKY_INPUTS[name]
                ref = reads(world_of(stock(*want))) if isinstance(want[0], str) else \
                    np.broadcast_to(f3(want), (64, 3))
            except Exception as exc:                            # noqa: BLE001
                raised.append(f'{name}: {type(exc).__name__}: {exc}')
                continue
            if not same(got[name], ref):
                differs.append(name)
        extra = {
            'pixel': 'in vec3 vObject;\nout vec4 Color;\n\nvoid main() {\n'
                     '    vec3 d = dFdx(vObject) + dFdy(vObject) + fwidth(vObject);\n'
                     '    Color = vec4(d + vec3(dither4x4(0.25)), 1.0);\n}\n',
            'fourth': 'in vec4 vColor;\nout vec4 Color;\n\nvoid main() {\n'
                      '    Color = vec4(gl_FragCoord.w, vColor.a, 0.0, 1.0);\n}\n'}
        for name, source in extra.items():
            try:
                got[name] = reads(world_of(coded(source)))
            except Exception as exc:                            # noqa: BLE001
                raised.append(f'{name}: {type(exc).__name__}: {exc}')
        # the stock outputs named above are ones their nodes really hand on (a misspelled one would read
        # zero beside an input that reads zero, and agree with it for nothing)
        ghost = []
        for idname, stype, output in sorted({v for v in _SKY_INPUTS.values() if isinstance(v[0], str)}):
            graph = world_of(stock(idname, stype, output)).graph
            vals = NE.GraphEvaluator(graph, NE.ShadeContext(4)).eval_node(graph['nodes']['Stock'])
            if output not in (vals or {}):
                ghost.append(f'{idname}.{output}')
    finally:
        NE.STRICT = strict
    check(f'all {len(VARYINGS)} inputs compile, export and run in a world tree and none raises', not raised
          and len(got) == len(VARYINGS) + len(extra), '; '.join(raised[:3]))
    check('the stock outputs they are held against are outputs those nodes produce', not ghost, ', '.join(ghost))
    check('each reads what the stock node of the same field reads in a world tree (Texture Coordinate, Geometry, '
          'Camera Data, Color Attribute, Screen Info), or the context\'s default, bit for bit', not differs,
          ', '.join(differs))
    check('the ray: I is the direction, vObject the direction, vNormal and vView its reverse, vPosition a point '
          '1e6 along it', raised or (
              same(got['I'], MX.normalize(unit)) and same(got['vObject'], unit) and same(got['vNormal'], -unit)
              and same(got['vView'], -MX.normalize(unit)) and same(got['vPosition'], unit * f32(1e6))))
    wrong = [k for k, v in _SKY_NOTHING.items() if k in got and not bool((got[k] == f32(v)).all())]
    check('what a sky has none of reads zeros (UVs, the geometric normal, the bitangent, depth, backfacing, '
          'random, the screen and the camera position) and the vertex colour white', not wrong and not raised,
          ', '.join(wrong))
    check('the pixel\'s builtins stand down: derivatives read zero and the ordered dither hands its value on',
          raised or bool((got['pixel'] == f32(0.25)).all()), str(None if raised else got['pixel'][0]))
    check('the fourth components: gl_FragCoord.w is 1 and the vertex colour\'s alpha is 1',
          raised or bool((got['fourth'] == f3((1.0, 1.0, 0.0))).all()), str(None if raised else got['fourth'][0]))

    # ---- the frame's other roads onto the sky: reflections, bands, a worker's copy
    mirror = _sky_frame(world, mirror=0.6)
    ball = (~open_) & (np.abs(mirror[:, :, :3] - sky[:, :, :3]).max(axis=2) > 1e-3)
    off = float(np.abs(mirror[:, :, :3] - _sky_frame(as_1920(world), mirror=0.6)[:, :, :3])[ball].max())
    check('a mirror reflects the coded sky as it reflects the RGB node\'s (bit for bit), where the 1.92.0 export '
          'reflected black', int(ball.sum()) > 200 and same(mirror, _sky_frame(world_of(rgb(_SKY_RGB)), mirror=0.6))
          and off > 0.05, f'{int(ball.sum())} px, {off}')
    sc_b, st_b = _sky_scene(world)
    with redirect_stdout(io.StringIO()):
        bands = [np.asarray(R.render(sc_b, st_b, band=b)) for b in ((0, 25), (25, 50), (50, 72))]
    check('rendered in three bands, as the worker pool does, the frame is the whole frame bit for bit',
          same(np.concatenate(bands, axis=0), sky), str([b.shape for b in bands]))
    shipped = pickle.loads(pickle.dumps(world))
    check('the world as a worker receives it (pickled: each program recompiles on arrival) draws the same frame',
          sorted(shipped.programs) == ['Coded Shader'] and shipped.programs['Coded Shader'] is not
          world.programs['Coded Shader'] and same(_sky_frame(shipped), sky))

    # ---- the GPU device: the sky pass refuses a world graph by name and the CPU draws it
    def gpu_frame(world_, mirror_=0.0, clear=True):
        sc, st = _sky_scene(world_, device='GPU', mirror=mirror_)
        if clear:
            R._GBUF_CACHE.clear()
            GSH._PLAN_CACHE.clear()
        said = io.StringIO()
        with redirect_stdout(said), fakedevice.installed():
            img = np.asarray(R.render(sc, st))
        return img, dict(GSH.LAST_TIMINGS), dict(R.LAST_GPU_VERDICT), said.getvalue()

    sc_g, st_g = _sky_scene(world, device='GPU')
    why = GSKY.refusal(sc_g, st_g)
    check('the GPU sky pass refuses the coded world by name', why == 'the world node graph is evaluated on the CPU',
          str(why))
    GSKY._WARNED.discard(why)                # said once a session: this frame is the one that says it
    gpu, LT, verdict, said = gpu_frame(world)
    check('the GPU device shades the surfaces and its sky is the CPU\'s, bit for bit',
          verdict.get('engaged') is True and LT.get('sky') == -1 and LT.get('sky_why') == why
          and same(gpu[open_], sky[open_]) and sky_is(gpu, _SKY_RGB),
          f'{verdict.get("engaged")} {LT.get("sky")} {LT.get("sky_why")!r}')
    check('...and the console says why the sky is not the pass\'s own, by name',
          f'[Halcyon GPU] sky on the CPU: {why}' in said.splitlines(), said[-300:])
    gpu_m, LT, verdict, _said = gpu_frame(world, 0.6)
    d = float(np.abs(gpu_m[:, :, :3] - mirror[:, :, :3]).max())
    check('...and a mirror on the GPU device reflects it (the environment term is the CPU\'s evaluator there): '
          'the frame within the shading twin\'s rounding of the CPU\'s', verdict.get('engaged') is True
          and d <= 6e-6 and same(gpu_m[open_], mirror[open_]), f'{verdict.get("engaged")} max {d}')

    # ---- an edit of the source: nothing caches the world graph, so nothing has to follow it
    edited, warns = _sky_exported(_sky_tree(coded(_CODE_SKY.replace('0.15, 0.35, 0.8', '0.8, 0.35, 0.15'))))
    plan_keys = set(GSH._PLAN_CACHE)
    gpu_e, LT, verdict, _said = gpu_frame(edited, 0.6, clear=False)
    cpu_e = _sky_frame(edited, mirror=0.6)
    d = float(np.abs(gpu_e[:, :, :3] - cpu_e[:, :, :3]).max())
    check('the source edited and exported again, every cache left warm: the sky and the mirror follow on both '
          'devices', sky_is(cpu_e, (0.8, 0.35, 0.15)) and same(gpu_e[open_], cpu_e[open_]) and d <= 6e-6
          and float(np.abs(cpu_e[:, :, :3] - mirror[:, :, :3])[ball].max()) > 0.05, f'max {d}')
    check('...on ONE deferred plan: the plan\'s signature holds whether the world has a graph, not the graph (the '
          'sky and the environment term are evaluated per frame, never baked into a pass)',
          len(plan_keys) == 1 and set(GSH._PLAN_CACHE) == plan_keys, f'{len(plan_keys)} {len(GSH._PLAN_CACHE)}')


# ------------------- (27) the volume march's and the Anime bakes' programs


#: the reported density: a coded shader that writes one number
_CODE_DENSITY = 'out float Value;\n\nvoid main() {\n    Value = 0.5;\n}\n'

#: a density off the box coordinate, in the arithmetic two Math nodes do in
#: the same order (Multiply, then Add)
_CODE_SLOPE = 'in vec3 vObject;\nout float Value;\n\nvoid main() {\n    Value = vObject.z * 0.8 + 0.1;\n}\n'

#: a density that reads all a march sample has of its pixel: the fragment
#: coordinate, the ordered dither, and the three derivatives (which have
#: nothing to difference in a volume)
_CODE_OF_THE_PIXEL = ('in vec3 vObject;\nout float Value;\n\nvoid main() {\n'
                      '    float d = fwidth(vObject.x) + abs(dFdx(vObject.y)) + abs(dFdy(vObject.z));\n'
                      '    Value = 40.0 * d + 0.5 * dither4x4(vObject.z) + fract(gl_FragCoord.x * 0.125)'
                      ' * fract(gl_FragCoord.y * 0.25);\n}\n')

#: a coded shader that fails when it RUNS (a sampler no socket binds: the
#: world entry's finding), where one that fails to COMPILE files no program
_CODE_UNBOUND = ('uniform sampler2D tex;\nin vec2 vUV;\nout float Value;\n\nvoid main() {\n'
                 '    Value = texture(tex, vUV).r;\n}\n')

#: the input sockets of Blender's own volume nodes as far as the march
#: reads them (core/volume._sample_volume), at Blender's defaults
_VOLUME_SOCKETS = {
    'ShaderNodeVolumeAbsorption': (('NodeSocketColor', 'Color', (0.8, 0.8, 0.8, 1.0)),
                                   ('NodeSocketFloat', 'Density', 1.0)),
    'ShaderNodeVolumeScatter': (('NodeSocketColor', 'Color', (0.8, 0.8, 0.8, 1.0)), ('NodeSocketFloat', 'Density', 1.0),
                                ('NodeSocketFloat', 'Anisotropy', 0.0)),
    'ShaderNodeVolumePrincipled': (('NodeSocketColor', 'Color', (0.5, 0.5, 0.5, 1.0)),
                                   ('NodeSocketFloat', 'Density', 1.0), ('NodeSocketFloat', 'Anisotropy', 0.0),
                                   ('NodeSocketFloat', 'Emission Strength', 0.0),
                                   ('NodeSocketColor', 'Emission Color', (1.0, 1.0, 1.0, 1.0))),
}

#: the Coded Shader inputs with NO stock node of the same field at a volume
#: sample (the rest are held to _SKY_INPUTS' stock outputs there too): each
#: is held to the value the test works out from the sample itself
_VOL_BY_HAND = ('vScreenUV', 'vUV2', 'vBitangent', 'vCamera', 'gl_FragCoord', 'iResolution')

#: what a point in a medium has none of: each reads exactly this there
_VOL_NOTHING = {
    'vNormal': 0.0, 'N': 0.0, 'normal': 0.0, 'vGeoNormal': 0.0, 'vTangent': 0.0, 'vBitangent': 0.0, 'vDepth': 0.0,
    'vBackfacing': 0.0, 'vRandom': 0.0, 'vUV2': 0.0, 'vColor': 1.0,
}

#: the GPU device's frame against the CPU's on the demo scene: the shading
#: twin's rounding (3.8e-6 at most on the frames below)
_TWIN = 1e-5

#: what a baked table has none of (everything but the sweep): each reads
#: exactly this in the Shadow Ramp and the Face Shadow (SDF) bake
_BAKE_NOTHING = {
    'I': 0.0, 'vPosition': 0.0, 'P': 0.0, 'worldPos': 0.0, 'vNormal': 0.0, 'N': 0.0, 'normal': 0.0, 'vGeoNormal': 0.0,
    'vTangent': 0.0, 'vBitangent': 0.0, 'vView': 0.0, 'V': 0.0, 'vDepth': 0.0, 'vBackfacing': 0.0, 'vRandom': 0.0,
    'vScreenUV': 0.0, 'vCamera': 0.0, 'gl_FragCoord': 0.0, 'iTime': 0.0, 'time': 0.0, 'iFrame': 1.0, 'vColor': 1.0,
}


def _halcyon_node(SN, tree, cls_name, name, **props):
    """A REAL Halcyon node class run against stand-in sockets, appended to
    `tree` and built by its own `init`: its properties at their declared
    defaults (Blender materialises those; the stub leaves the declarations)
    unless `props` says otherwise."""
    cls = getattr(SN, cls_name)
    node = cls()
    node.name, node.id_data = name, tree
    node.inputs, node.outputs = _CodeSockets(node), _CodeSockets(node)
    for key, prop in getattr(cls, '__annotations__', {}).items():
        kw = getattr(prop, 'kw', {})
        default = kw.get('default')
        if default is None and kw.get('items') is not None and not callable(kw['items']):
            default = kw['items'][0][0]
        setattr(node, key, default)
    for key, value in props.items():
        setattr(node, key, value)
    tree.nodes.append(node)
    node.init(None)
    return node


def _coded_feed(SN, source, name='Coded Shader', gain=None, language='GLSL'):
    """feed: a Coded Shader named `name` built from `source` (a Text), its
    Gain linked to a Value node reading `gain`: its first output."""
    def feed(tree):
        node = _code_coded(SN, tree, name, _code_text(name, source) if language == 'GLSL' else None)
        if language != 'GLSL':
            node.language, node.source = language, _code_text(name, source)
            node.compile_source()
        if gain is not None:
            tree.links.new(_sky_value(tree, gain, f'Value of {name}'), node.inputs['Gain'])
        return node.outputs[0]
    return feed


def _stock_feed(idname, stype, output, name='Stock'):
    """feed: a stock node of that type handing on that output."""
    def feed(tree):
        return _code_plain(tree, name, idname, outs=((stype, output),)).outputs[output]
    return feed


def _math_node(tree, operation, sock, value, name):
    """`sock` (operation) `value` through a Math node of `tree`: its Value."""
    node = _code_plain(tree, name, 'ShaderNodeMath', ins=(('NodeSocketFloat', 'Value'),) * 3,
                       outs=(('NodeSocketFloat', 'Value'),), operation=operation, use_clamp=False)
    tree.links.new(sock, node.inputs[0])
    node.inputs[1].default_value = value
    return node.outputs['Value']


def _slope_feed(feed, component, times, plus):
    """feed: one component of `feed`'s vector, times `times`, plus `plus`:
    Separate XYZ and two Math nodes, Multiply then Add."""
    def chain(tree):
        sep = _code_plain(tree, 'Separate XYZ', 'ShaderNodeSeparateXYZ', ins=(('NodeSocketVector', 'Vector'),),
                          outs=(('NodeSocketFloat', 'X'), ('NodeSocketFloat', 'Y'), ('NodeSocketFloat', 'Z')))
        tree.links.new(feed(tree), sep.inputs['Vector'])
        return _math_node(tree, 'ADD', _math_node(tree, 'MULTIPLY', sep.outputs[component], times, 'Math'), plus,
                          'Math.001')
    return chain


def _negated_feed(feed):
    """feed: `feed`'s output times -1 (a Vector Math node at Scale)."""
    def chain(tree):
        node = _code_plain(tree, 'Vector Math', 'ShaderNodeVectorMath',
                           ins=(('NodeSocketVector', 'Vector'),) * 3 + (('NodeSocketFloat', 'Scale'),),
                           outs=(('NodeSocketVector', 'Vector'), ('NodeSocketFloat', 'Value')), operation='SCALE')
        node.inputs['Scale'].default_value = -1.0
        tree.links.new(feed(tree), node.inputs[0])
        return node.outputs['Vector']
    return chain


def _vol_tree(SN, feeds, kind='ShaderNodeVolumeAbsorption', sockets=None, **props):
    """A volume material: each `feeds[socket](tree)` -> the volume node
    (`socket`) -> Material Output (Volume). `kind` is one of Blender's three
    (stand-ins) or the Halcyon Volume (the real class, `props` its
    properties); `sockets` sets unlinked sockets by name."""
    tree = types.SimpleNamespace(name='Fog', nodes=_CodeNodes(), links=_CodeLinks())
    out = _code_plain(tree, 'Material Output', 'ShaderNodeOutputMaterial',
                      ins=(('NodeSocketShader', 'Surface'), ('NodeSocketShader', 'Volume')), is_active_output=True)
    if kind == 'HALCYON_VolumeNode':
        vol = _halcyon_node(SN, tree, kind, 'Volume', **props)
    else:
        vol = _code_plain(tree, 'Volume', kind, outs=(('NodeSocketShader', 'Volume'),))
        for stype, name, default in _VOLUME_SOCKETS[kind]:
            vol.inputs.new(stype, name).default_value = default
    for name, value in (sockets or {}).items():
        vol.inputs[name].default_value = value
    for name, feed in feeds.items():
        tree.links.new(feed(tree), vol.inputs[name])
    tree.links.new(vol.outputs['Volume'], out.inputs['Volume'])
    return types.SimpleNamespace(name='Fog', use_nodes=True, node_tree=tree)


def _vol_scene(graph=None, programs=None, size=(96, 72), device='CPU'):
    """The demo scene under one sun, with a fog box wearing that exported
    volume material (none: no container at all): (scene, settings)."""
    from ..core.scene import Light
    from .test_render import _with_volume
    st = base_settings(size[0], size[1], shadows=False)
    st.render_device = device
    sc = demo_scene(st, with_texture=False)
    sc.lights = [Light(type='SUN', direction=(-0.4, 0.35, -0.85), energy=3.0, shadow='NONE')]
    if graph is not None:
        sc = _with_volume(sc, graph)
        sc.materials[-1].programs = programs
    return sc, st


def _vol_frame(graph=None, programs=None, **kw):
    """The CPU's frame of that scene and what the console said of it."""
    sc, st = _vol_scene(graph, programs, **kw)
    said = io.StringIO()
    with redirect_stdout(said):
        img = np.asarray(R.render(sc, st))
    return img, said.getvalue()


def _anime_tree(SN, feeds, sockets=None, **props):
    """An Anime Shader material: the REAL node class on stand-in sockets,
    each `feeds[socket](tree)` wired into it, -> Material Output (Surface).
    The highlight is off (Specular Level 0): the tone bands are the picture."""
    tree = types.SimpleNamespace(name='Anime', nodes=_CodeNodes(), links=_CodeLinks())
    out = _code_plain(tree, 'Material Output', 'ShaderNodeOutputMaterial', ins=(('NodeSocketShader', 'Surface'),),
                      is_active_output=True)
    node = _halcyon_node(SN, tree, 'HALCYON_AnimeShaderNode', 'Anime Shader', **props)
    node.inputs['Specular Level'].default_value = 0.0
    for name, value in (sockets or {}).items():
        node.inputs[name].default_value = value
    for name, feed in feeds.items():
        tree.links.new(feed(tree), node.inputs[name])
    tree.links.new(node.outputs['Surface'], out.inputs['Surface'])
    return types.SimpleNamespace(name='Anime', use_nodes=True, node_tree=tree)


def _anime_scene(graph, programs, size=(96, 72), device='CPU', theta=0.5):
    """The demo scene with its Ball wearing that exported material under one
    sun `theta` round the vertical: (scene, settings)."""
    from ..core.scene import Light, Material
    st = base_settings(size[0], size[1])
    st.transparency, st.render_device = 'NONE', device
    sc = demo_scene(st, with_texture=False)
    sc.lights = [Light(type='SUN', name='Key', direction=(-float(np.sin(theta)), float(np.cos(theta)), -0.4),
                       color=(1.0, 1.0, 1.0), energy=3.0, shadow='NONE')]
    mat = Material(name='Anime', index=1, graph=graph)
    mat.programs = programs
    sc.materials[1] = mat
    return sc, st


def _anime_frame(graph, programs, band=None, **kw):
    """The CPU's frame of that scene (or one band of it)."""
    sc, st = _anime_scene(graph, programs, **kw)
    with redirect_stdout(io.StringIO()):
        return np.asarray(R.render(sc, st) if band is None else R.render(sc, st, band=band))


def _device_frame(sc, st, clear=True):
    """That scene's frame on the GPU device (the stand-in driver): (frame,
    the pass's timings, the verdict, the console)."""
    from . import fakedevice
    from ..gpu import shade as GSH
    st.render_device = 'GPU'
    if clear:
        R._GBUF_CACHE.clear()
        GSH._PLAN_CACHE.clear()
    said = io.StringIO()
    with redirect_stdout(said), fakedevice.installed():
        img = np.asarray(R.render(sc, st))
    return img, dict(GSH.LAST_TIMINGS), dict(R.LAST_GPU_VERDICT), said.getvalue()


def test_code_node_in_a_volume_chain():
    """A Coded Shader upstream of a volume node read zeros: the container
    was not there. core/volume._sample_volume builds the evaluator every
    march sample is read through, and built it with no programs --
    n_halcyon_code answers zeros for a node with none -- so a coded Density
    marched an empty box, and nothing said so (a zero is a value: the
    march's `problems` stayed empty). The march hands every sample's
    evaluator the container material's programs now. The shader's inputs
    read the sample's context, as every other node of a volume chain does:
    the point, its box coordinate, the ray, the ray's pixel, the eye and the
    clock, and the context's defaults for what a point in a medium has none
    of. Derivatives read zero there: a march's samples are no pixel grid,
    and a difference across them made a pixel's march depend on which rays
    shared its batch (a band's edge)."""
    import importlib
    import pickle
    from . import fakebpy
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    from ..core import mathx as MX
    from ..core import nodeeval as NE
    from ..core import volume as VOL
    from ..gpu import shade as GSH
    from ..shaders import builtins as SB
    from ..shaders.codegen import VARYINGS

    f3 = lambda rgb: np.asarray(rgb, f32)                       # noqa: E731
    same = lambda a, b: bool(np.array_equal(a, b))              # noqa: E731

    def coded(source, **kw):
        return _coded_feed(SN, source, **kw)

    def value(v):
        return lambda tree: _sky_value(tree, v)

    def rgb(colour):
        return lambda tree: _sky_rgb(tree, colour)

    def vol(feeds, **kw):
        """(graph, programs, warnings): a volume material through the real
        exporter."""
        return _code_exported(_vol_tree(SN, feeds, **kw))

    def frame(exported=None, **kw):
        return _vol_frame(*(exported[:2] if exported is not None else (None, None)), **kw)

    def says_volume(said):
        return [line for line in said.splitlines() if 'volume' in line]

    # ---- the probe: Volume Absorption, Color 0.2, Density from a node reading 2.5
    lo, hi = f3((-1.5, -1.5, -1.0)), f3((1.5, 1.5, 2.0))
    rng = np.random.default_rng(27)
    P = (lo + rng.random((64, 3)).astype(f32) * (hi - lo)).astype(f32)
    st0 = base_settings(96, 72)
    grey = {'Color': (0.2, 0.2, 0.2, 1.0)}

    def sample(exported, programs='its own', **kw):
        graph, progs, _warns = exported
        return VOL._sample_volume(VOL.volume_output(graph), graph, {}, st0, P, lo, hi,
                                  programs=progs if programs == 'its own' else programs, **kw)

    two5 = vol({'Density': coded(_CODE_DENSITY.replace('0.5', '2.5'))}, sockets=grey)
    check('the reported volume: the export keeps the program its Coded Shader compiles, under the node\'s graph id, '
          'and the node hands on the float it writes', sorted(two5[1]) == ['Coded Shader'] and not two5[2]
          and [(o['name'], o['key'], o['type']) for o in two5[0]['nodes']['Coded Shader']['outputs']]
          == [('Value', 'Value', 'VALUE')], f'{sorted(two5[1])} {two5[2]}')
    got = sample(two5)
    ref = sample(vol({'Density': value(2.5)}, sockets=grey))
    check('a coded Density of 2.5 under Color 0.2 is extinction (2, 2, 2) at every sample, bit for bit the Value '
          'node\'s, where the march read (0, 0, 0)', bool((got['sigma'] == f32(2.0)).all())
          and same(got['sigma'], ref['sigma']) and not got['problems'], f'{got["sigma"][0]} {sorted(got["problems"])}')
    old = sample(two5, programs=None)
    check('...and the sampler handed no programs (the 1.92.0 call) reads zero and reports nothing: a zero is a '
          'value, not a failure', bool((old['sigma'] == 0.0).all()) and not old['problems'], str(old['sigma'][0]))

    # ---- the picture: the container is there
    base, said = frame()
    plain, _said = frame(vol({'Density': value(0.5)}))
    half = vol({'Density': coded(_CODE_DENSITY)})
    fog, said = frame(half)
    box = np.abs(plain - base).max(axis=2) > 1e-6
    n_box = int(box.sum())
    check(f'a coded Density draws the container: the frame is the frame of a Value node at that density, bit for '
          f'bit ({n_box} of the 96x72 frame\'s pixels are fogged)', n_box > 1000 and same(fog, plain)
          and not says_volume(said), f'{n_box} px, max {_dmax(fog, plain)}')
    gone, said = frame((half[0], {}))
    check('the same material with no programs handed down (the 1.92.0 march) is the frame of no container at all, '
          'bit for bit, with nothing on the console (these frames can tell)',
          same(gone, base) and not same(gone, fog) and not says_volume(said), f'{_dmax(gone, base)}')

    # ---- a chain of arithmetic, and the sockets
    slope, _said = frame(vol({'Density': coded(_CODE_SLOPE)}))
    stock = _stock_feed('ShaderNodeTexCoord', 'NodeSocketVector', 'Generated')
    check('a density written from the box coordinate (vObject.z * 0.8 + 0.1) is the frame of Texture Coordinate > '
          'Separate XYZ > Multiply > Add, bit for bit',
          same(slope, frame(vol({'Density': _slope_feed(stock, 'Z', 0.8, 0.1)}))[0]) and not same(slope, plain))
    gained = coded('uniform float gain = 1.0;\nout float Value;\n\nvoid main() {\n    Value = gain;\n}\n', gain=0.7)
    check('a linked uniform reaches the program at every sample: Gain from a Value node at 0.7 is the Value node\'s '
          'frame', same(frame(vol({'Density': gained}))[0], frame(vol({'Density': value(0.7)}))[0]))

    # ---- every node that can end a volume chain, and its colour sockets
    wrong = []
    for kind, socket, feeds, sockets in (
            ('ShaderNodeVolumeScatter', 'Density', (coded(_CODE_DENSITY), value(0.5)), None),
            ('ShaderNodeVolumePrincipled', 'Density', (coded(_CODE_DENSITY), value(0.5)), None),
            ('HALCYON_VolumeNode', 'Density', (coded(_CODE_DENSITY), value(0.5)), None),
            ('ShaderNodeVolumeAbsorption', 'Color', (coded(_CODE_SKY), rgb(_SKY_RGB)), None),
            ('ShaderNodeVolumeScatter', 'Color', (coded(_CODE_SKY), rgb(_SKY_RGB)), None),
            ('ShaderNodeVolumePrincipled', 'Emission Color', (coded(_CODE_SKY), rgb(_SKY_RGB)),
             {'Emission Strength': 1.0}),
            ('HALCYON_VolumeNode', 'Emission Color', (coded(_CODE_SKY), rgb(_SKY_RGB)), {'Emission Strength': 1.0})):
        a = frame(vol({socket: feeds[0]}, kind=kind, sockets=sockets))[0]
        b = frame(vol({socket: feeds[1]}, kind=kind, sockets=sockets))[0]
        if not same(a, b) or same(a, base) or same(a, frame((vol({socket: feeds[0]}, kind=kind, sockets=sockets)[0],
                                                              {}))[0]):
            wrong.append(f'{kind}.{socket}')
    check('Volume Scatter, Principled Volume and the Halcyon Volume march a coded Density, and a coded Color and '
          'Emission Color, as they march the Value and the RGB node (bit for bit; none is the frame without the '
          'programs)', not wrong, ', '.join(wrong))

    # ---- inside a node group: the program is found by its path
    inner = _code_group_tree(SN, _code_text('blue', _CODE_BLUE))
    grouped = vol({'Color': lambda tree: _code_group_node(tree, 'Group', inner, 0.6).outputs['Color']})
    check('a Coded Shader inside a node group of a volume chain runs the program kept under its path: the frame of '
          'the RGB node (the group\'s Gain, 0.6, through the Group Input)', sorted(grouped[1]) == ['Group/Coded Shader']
          and not grouped[2] and same(frame(grouped)[0], frame(vol({'Color': rgb((0.05, 0.05, 0.6))}))[0])
          and not same(frame(grouped)[0], frame((grouped[0], {}))[0]), f'{sorted(grouped[1])} {grouped[2]}')
    pair = vol({'Density': coded(_CODE_DENSITY),
                'Color': lambda tree: _code_group_node(tree, 'Group', _code_group_tree(
                    SN, _code_text('blue', _CODE_BLUE)), 0.6).outputs['Color']})
    check('the material\'s Coded Shader (Density) beside a group\'s (Color), both under the default name: two '
          'programs, each its own', sorted(pair[1]) == ['Coded Shader', 'Group/Coded Shader'] and not pair[2]
          and pair[1]['Coded Shader'].source == _CODE_DENSITY and pair[1]['Group/Coded Shader'].source == _CODE_BLUE
          and same(frame(pair)[0], frame(vol({'Density': value(0.5), 'Color': rgb((0.05, 0.05, 0.6))}))[0]),
          f'{sorted(pair[1])} {pair[2]}')

    # ---- a source that does not compile, and a program that fails when it runs
    broken = vol({'Density': coded(_CODE_DENSITY.replace('0.5', 'nothing'))})
    none, said = frame(broken)
    check('a Coded Shader that does not compile files no program, the export warns by the node\'s id, and the '
          'container marches the zeros a node without a program reads on every road (no container)',
          broken[1] == {} and len(broken[2]) == 1 and broken[2][0].startswith('Coded Shader: line ')
          and "undeclared identifier 'nothing'" in broken[2][0] and same(none, base) and not says_volume(said),
          f'{broken[2]} {says_volume(said)}')
    unbound = vol({'Density': coded(_CODE_UNBOUND)})
    none, said = frame(unbound)
    told = says_volume(said)
    check('a program that raises when it runs is told by name, once a frame, by the march (the chain\'s problems): '
          'the volume is not silently empty', sorted(unbound[1]) == ['Coded Shader'] and not unbound[2]
          and len(told) == 1 and told[0].startswith("[Halcyon] volume 'Fog': its chain has problems -- "
                                                    "HALCYON_CodeNode: "), str(told))

    # ---- the inputs: what the sample's context gives every other node of the chain, or the
    # context's defaults -- and nothing raises (STRICT lets no node error be swallowed)
    check('every input the Coded Shader binds is accounted for below',
          set(_VOL_BY_HAND) <= set(VARYINGS) and set(_VOL_NOTHING) <= set(VARYINGS)
          and all(isinstance(_SKY_INPUTS[k][0], str) for k in set(VARYINGS) - set(_VOL_BY_HAND)))
    W, H = 96, 72
    pix = rng.choice(W * H, 64, replace=False).astype(np.int64)
    px, py = (pix % W).astype(f32), (pix // W).astype(f32)
    eye = f3((4.5, -5.5, 3.2))
    vframe = VOL.VolumeFrame(eye=eye, width=W, height=H, time=2.5, frame=61, obj=None,
                             view_matrix=np.eye(4, dtype=f32))
    glow = {'Emission Strength': 1.0}

    def reads(feed, negative):
        """What `feed` hands the march, read through a Principled Volume's
        Emission Color at Strength 1 (the march keeps a colour's positive
        part, so the negative part is read from `negative`, the same feed
        negated)."""
        parts = []
        for one in (feed, negative):
            sm = sample(vol({'Emission Color': one}, kind='ShaderNodeVolumePrincipled', sockets=glow), frame=vframe,
                        pix=pix)
            if sm['problems']:
                raise RuntimeError('; '.join(sorted(sm['problems'])))
            parts.append(sm['emission'])
        return parts[0] - parts[1]

    strict = NE.STRICT
    NE.STRICT = True
    got, raised, differs = {}, [], []
    try:
        for name in sorted(VARYINGS):
            gtype = VARYINGS[name][1]
            try:
                got[name] = reads(coded(_sky_reads(name, gtype)), coded(_sky_reads(name, gtype, '-')))
                if name not in _VOL_BY_HAND:
                    want = _stock_feed(*_SKY_INPUTS[name])
                    if not same(got[name], reads(want, _negated_feed(want))):
                        differs.append(name)
            except Exception as exc:                            # noqa: BLE001
                raised.append(f'{name}: {type(exc).__name__}: {exc}')
        extra = {
            'pixel': ('in vec3 vObject;\nout vec4 Color;\n\nvoid main() {\n'
                      '    vec3 d = dFdx(vObject) + dFdy(vObject) + fwidth(vObject);\n'
                      '    Color = vec4(d.xy + vec2(1.0), dither4x4(0.25), 1.0);\n}\n'),
            'fourth': 'in vec4 vColor;\nout vec4 Color;\n\nvoid main() {\n'
                      '    Color = vec4(gl_FragCoord.w, vColor.a, gl_FragCoord.z + 1.0, 1.0);\n}\n',
            'left': 'in vec3 vObject;\nout vec4 Color;\n\nvoid main() {\n    Color = vec4(0.25, 0.25, 0.25, 1.0);\n'
                    '    if (vObject.z > 0.5) discard;\n    Color = vec4(0.75, 0.75, 0.75, 1.0);\n}\n'}
        for name, source in extra.items():
            try:
                got[name] = reads(coded(source), value(0.0))
            except Exception as exc:                            # noqa: BLE001
                raised.append(f'{name}: {type(exc).__name__}: {exc}')
    finally:
        NE.STRICT = strict
    check(f'all {len(VARYINGS)} inputs compile, export and run at a volume sample and none raises', not raised
          and len(got) == len(VARYINGS) + len(extra), '; '.join(raised[:3]))
    check('each reads what the stock node of the same field reads there (Texture Coordinate, Geometry, Camera Data, '
          'Color Attribute, Screen Info), negative components included, bit for bit', not differs and not raised,
          ', '.join(differs))
    gen = ((P - lo) / (hi - lo)).astype(f32)
    ray = MX.normalize(P - eye)
    flat = lambda xy: np.concatenate([xy, np.zeros((64, 1), f32)], axis=1)        # noqa: E731
    check('the sample: vPosition is the point, vObject its coordinate in the container\'s box, vUV that '
          'coordinate\'s xy', raised or (same(got['vPosition'], P) and same(got['vObject'], gen)
                                         and same(got['vUV'], flat(gen[:, :2]))))
    check('the ray: I runs from the eye to the sample, vView back along it, vCamera is the eye',
          raised or (same(got['I'], MX.normalize(ray)) and same(got['vView'], -MX.normalize(ray))
                     and same(got['vCamera'], np.broadcast_to(eye, (64, 3)))))
    frag = np.stack([px + f32(0.5), py + f32(0.5)], axis=1)
    check('the ray\'s pixel: gl_FragCoord is its centre (depth 0), vScreenUV that over the frame\'s WIDTH (the '
          'surface road\'s own rule: its x is Texture Coordinate > Window\'s), iResolution the frame',
          raised or (same(got['gl_FragCoord'], flat(frag)) and same(got['vScreenUV'], flat(frag / f32(W)))
                     and same(got['iResolution'], np.broadcast_to(f3((W, H, 1.0)), (64, 3)))
                     and same(got['vScreenUV'][:, 0], reads(_stock_feed('ShaderNodeTexCoord', 'NodeSocketVector',
                                                                        'Window'), value(0.0))[:, 0])))
    check('the clock is the scene\'s: iTime 2.5 and iFrame 61 (the march carries them down)',
          raised or (bool((got['iTime'] == f32(2.5)).all()) and bool((got['iFrame'] == f32(61.0)).all())))
    wrong = [k for k, v in _VOL_NOTHING.items() if k in got and not bool((got[k] == f32(v)).all())]
    check('what a point in a medium has none of reads zeros (the three normals, the tangent and bitangent, depth, '
          'backfacing, random, the second UV) and the vertex colour white', not wrong and not raised, ', '.join(wrong))
    bayer = (f32(0.25) > SB.BAYER4[pix // W & 3, pix % W & 3]).astype(f32)
    check('the pixel\'s builtins: derivatives read ZERO (a march\'s samples are no pixel grid) and the ordered '
          'dither is the ray\'s pixel\'s', raised or (bool((got['pixel'][:, :2] == f32(1.0)).all())
                                                     and same(got['pixel'][:, 2], bayer) and 0 < bayer.sum() < 64),
          str(None if raised else got['pixel'][0]))
    check('the fourth components: gl_FragCoord.w is 1, its z (the depth) 0, the vertex colour\'s alpha 1',
          raised or bool((got['fourth'] == f32(1.0)).all()), str(None if raised else got['fourth'][0]))
    check('discard is not read (a density has no alpha to cut): a lane that left at it hands on what it had '
          'written', raised or same(got['left'][:, 0], np.where(gen[:, 2] > 0.5, f32(0.25), f32(0.75))),
          str(None if raised else got['left'][:4, 0]))
    ctx = NE.ShadeContext(12)
    ctx.px, ctx.py, ctx.width, ctx.height = np.arange(12) % 4, np.arange(12) // 4, 4, 3
    ctx.generated[:, 0] = ctx.px * 0.25
    graph, progs, _warns = vol({'Color': coded(
        'in vec3 vObject;\nout vec4 Color;\n\nvoid main() {\n    Color = vec4(vec3(dFdx(vObject.x)), 1.0);\n}\n')})
    lanes = NE.GraphEvaluator(graph, ctx, {}, progs).eval_node(graph['nodes']['Coded Shader'])['Color'][:, 0]
    ctx.is_volume = True
    in_volume = NE.GraphEvaluator(graph, ctx, {}, progs).eval_node(graph['nodes']['Coded Shader'])['Color'][:, 0]
    check('...where a SURFACE batch still differences its pixel grid (the node itself on a 4x3 grid of pixels: 0.25 '
          'a pixel, 0 in the last column; the same grid marked a volume\'s: 0)',
          same(lanes, np.where(ctx.px < 3, f32(0.25), f32(0.0))) and bool((in_volume == 0.0).all()), str(lanes[:4]))

    # ---- the frame's other roads: voxels, bands, a worker's copy, the clock
    vox = dict(kind='HALCYON_VolumeNode', voxels=6)
    blocky = frame(vol({'Density': coded(_CODE_SLOPE)}, **vox))[0]
    check('under Voxels the coded chain reads the voxel\'s centre, as the stock chain does: bit for bit, and not '
          'the continuous frame', same(blocky, frame(vol({'Density': _slope_feed(stock, 'Z', 0.8, 0.1)}, **vox))[0])
          and not same(blocky, frame(vol({'Density': coded(_CODE_SLOPE)}, kind='HALCYON_VolumeNode'))[0]))
    of_pixel = vol({'Density': coded(_CODE_OF_THE_PIXEL)})
    sc_b, st_b = _vol_scene(*of_pixel[:2])
    with redirect_stdout(io.StringIO()):
        whole = np.asarray(R.render(sc_b, st_b))
        bands = [np.asarray(R.render(sc_b, st_b, band=b)) for b in ((0, 25), (25, 50), (50, 72))]
    check('a density that reads its pixel (the fragment coordinate, the dither, the derivatives), rendered in three '
          'bands as the worker pool does: the whole frame, bit for bit', not of_pixel[2]
          and same(np.concatenate(bands, axis=0), whole) and not same(whole, base) and not same(whole, plain),
          f'{of_pixel[2]} max {_dmax(np.concatenate(bands, axis=0), whole)}')
    sc_w, st_w = _vol_scene(*half[:2])
    sc_w.materials[-1] = pickle.loads(pickle.dumps(sc_w.materials[-1]))
    with redirect_stdout(io.StringIO()):
        shipped = np.asarray(R.render(sc_w, st_w))
    check('the material as a worker receives it (pickled: the program recompiles on arrival) marches the same frame',
          sc_w.materials[-1].programs['Coded Shader'] is not half[1]['Coded Shader'] and same(shipped, fog))
    ticking = vol({'Density': coded(
        'in float iTime;\nout float Value;\n\nvoid main() {\n    Value = iTime * 0.2;\n}\n')})
    sc_t, st_t = _vol_scene(*ticking[:2])
    sc_t.time, sc_t.frame = 2.5, 61
    with redirect_stdout(io.StringIO()):
        at_25 = np.asarray(R.render(sc_t, st_t))
    check('a density written from iTime animates: at 2.5 seconds it is the Value node\'s frame at 0.5, at 0 seconds '
          'no container', same(at_25, plain) and same(frame(ticking)[0], base))

    # ---- the GPU device: the march is the CPU's on both devices, over the device's frame
    gpu, _LT, verdict, said = _device_frame(*_vol_scene(*half[:2]))
    gpu_plain = _device_frame(*_vol_scene(*vol({'Density': value(0.5)})[:2]))[0]
    d = float(np.abs(gpu[:, :, :3] - fog[:, :, :3]).max())
    check('the GPU device shades the surfaces and marches the coded container on the CPU, as it marches every '
          'container: its frame is its frame of the Value node bit for bit, within the shading twin\'s rounding of '
          'the CPU\'s, and nothing is refused', verdict.get('engaged') is True and same(gpu, gpu_plain) and d <= _TWIN
          and float(np.abs(gpu - _device_frame(*_vol_scene())[0])[box].max()) > 0.05
          and not [line for line in said.splitlines() if 'shading on the CPU' in line],
          f'{verdict.get("engaged")} max {d}')

    # ---- an edit of the source: nothing caches a volume chain, so nothing has to follow it
    thick = vol({'Density': coded(_CODE_DENSITY.replace('0.5', '1.5'))})
    _device_frame(*_vol_scene(*half[:2]))
    gpu_e = _device_frame(*_vol_scene(*thick[:2]), clear=False)[0]
    cpu_e = frame(thick)[0]
    check('the source edited and exported again, every cache left warm from the frame before the edit: the '
          'container follows on both devices (the Value node\'s frame at the new density)',
          same(cpu_e, frame(vol({'Density': value(1.5)}))[0]) and not same(cpu_e, fog)
          and float(np.abs(gpu_e[:, :, :3] - cpu_e[:, :, :3]).max()) <= _TWIN
          and float(np.abs(gpu_e - gpu)[box].max()) > 0.01, f'{len(GSH._PLAN_CACHE)} plan(s)')


def test_code_node_in_the_anime_bakes():
    """A Coded Shader feeding the Anime Shader's Shadow Ramp or its Face
    Shadow (SDF) baked a table of zeros. Both sockets are resolved once into
    a table the lamp loop samples (core/nodeeval.bake_anime_ramp and
    bake_face_sdf), each bake builds its own evaluator over the material's
    graph, and each built it with no programs. The bakes take the
    material's programs now, from all four callers (the frame's pre-bake,
    the shader's own evaluation, and the two the deferred plan makes for
    its atlases). The tables are cached on the graph under a fingerprint
    that held the graph and its image pixels alone: it holds the programs
    too, so a table baked without them is never served to a caller that has
    them. The GPU device needs no refusal: it samples the texels the CPU
    baked. Its atlases were keyed on a rounded SUM of a sample of each
    table, so an edit that kept the sum kept the old texels on the device;
    they are keyed on the texels."""
    import importlib
    import pickle
    from . import fakebpy
    from . import fakedevice
    fakebpy.install()
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    from ..core import nodeeval as NE
    from ..gpu import shade as GSH
    from ..shaders.codegen import VARYINGS

    f3 = lambda rgb: np.asarray(rgb, f32)                       # noqa: E731
    same = lambda a, b: bool(np.array_equal(a, b))              # noqa: E731
    RAMP, FACE = 'Shadow Ramp', 'Face Shadow (SDF)'
    KEY = {RAMP: '__anime_ramp_lut', FACE: '__face_sdf_lut'}
    BAKE = {RAMP: NE.bake_anime_ramp, FACE: NE.bake_face_sdf}
    uv = _stock_feed('ShaderNodeTexCoord', 'NodeSocketVector', 'UV')
    reads_uv = 'in vec2 vUV;\nout vec4 Color;\n\nvoid main() {\n    Color = vec4(vUV, 0.0, 1.0);\n}\n'

    def coded(source, **kw):
        return _coded_feed(SN, source, **kw)

    def rgb(colour):
        return lambda tree: _sky_rgb(tree, colour)

    def flat(colour):
        """A coded shader that writes that colour."""
        return 'out vec4 Color;\n\nvoid main() {\n    Color = vec4(%s, 1.0);\n}\n' % ', '.join(str(c) for c in colour)

    def anime(feeds, **kw):
        """(graph, programs, warnings): an Anime Shader material through
        the real exporter."""
        return _code_exported(_anime_tree(SN, feeds, **kw))

    def frame(exported, **kw):
        return _anime_frame(exported[0], exported[1], **kw)

    def table(exported, socket=RAMP, programs='its own', images=None):
        graph, progs, _warns = exported
        spec = BAKE[socket](graph, images or {}, None, progs if programs == 'its own' else programs)
        return None if spec is None else spec['lut']

    def unbaked(exported):
        """The same export with no table cached on its graph yet."""
        graph = dict(exported[0])
        for key in KEY.values():
            graph.pop(key, None)
        return (graph,) + tuple(exported[1:])

    unlinked = frame(anime({}))
    sc0, _st0 = _anime_scene(None, None)
    from ..core import raster as CR
    _view, _proj, vp, _eye = R.camera_matrices(sc0.camera, 96, 72)
    g0 = CR.GBuffer(96, 72)
    CR.rasterize(sc0.mesh.verts, sc0.mesh.tris, vp, 96, 72, gbuf=g0)
    ball = (g0.tri >= 0) & (sc0.mesh.mat_index[np.maximum(g0.tri, 0)] == 1)
    n_ball = int(ball.sum())

    # ---- the Shadow Ramp: Coded Shader (Color) -> Anime Shader (Shadow Ramp)
    ramp = anime({RAMP: coded(reads_uv)})
    lut = table(ramp)
    ref = table(anime({RAMP: uv}))
    check('the reported ramp: the export keeps the program, and the bake over it is the table of Texture '
          'Coordinate > UV in the node\'s place, bit for bit: the sweep in red, the row in green',
          sorted(ramp[1]) == ['Coded Shader'] and not ramp[2] and lut.shape == (NE.ANIME_RAMP_H, NE.ANIME_RAMP_W, 3)
          and same(lut, ref) and same(lut[3, :, 0], np.linspace(0.0, 1.0, NE.ANIME_RAMP_W, dtype=f32))
          and bool((lut[3, :, 1] == f32(3.5) / f32(NE.ANIME_RAMP_H)).all()), f'{sorted(ramp[1])} {ramp[2]}')
    check('...where the bake handed no programs (the 1.92.0 call) is a table of zeros',
          bool((table(unbaked(ramp), programs=None) == 0.0).all()))
    ramped = frame(unbaked(ramp))
    stock = frame(anime({RAMP: uv}))
    moved = int((np.abs(stock - unlinked).max(axis=2) > 1e-6).sum())
    check(f'the picture: the Ball under the coded ramp is the Ball under the stock node\'s, the whole frame bit for '
          f'bit (the ramp tints {moved} of the Ball\'s {n_ball} pixels)', n_ball > 250 and moved > 0.9 * n_ball
          and same(ramped, stock) and not same(ramped, unlinked), f'{moved}/{n_ball} max {_dmax(ramped, stock)}')
    old = frame((unbaked(ramp)[0], {}))
    off = int((np.abs(old - ramped).max(axis=2) > 1e-6).sum())
    check('the same material with no programs handed down drew the zero table\'s tones over the whole Ball (these '
          'frames can tell)', off > 0.9 * n_ball and bool((unbaked(ramp)[0] is not ramp[0])), f'{off}/{n_ball}')
    sloped = 'in vec2 vUV;\nout vec4 Color;\n\nvoid main() {\n    Color = vec4(vec3(vUV.x * 0.8 + 0.2), 1.0);\n}\n'
    check('a ramp written as arithmetic (vUV.x * 0.8 + 0.2) is the table and the frame of Texture Coordinate > '
          'Separate XYZ > Multiply > Add, bit for bit', same(table(anime({RAMP: coded(sloped)})),
                                                             table(anime({RAMP: _slope_feed(uv, 'X', 0.8, 0.2)})))
          and same(frame(anime({RAMP: coded(sloped)})), frame(anime({RAMP: _slope_feed(uv, 'X', 0.8, 0.2)}))))
    check('a linked uniform reaches the bake: Gain from a Value node at 0.7 is the RGB node\'s table',
          same(table(anime({RAMP: coded(_CODE_BLUE, gain=0.7)})), table(anime({RAMP: rgb((0.05, 0.05, 0.7))})))
          and bool((table(anime({RAMP: coded(_CODE_BLUE, gain=0.7)})) == f3((0.05, 0.05, 0.7))).all()))
    spark = dict(compat='SPARKING')
    check('under Sparking! ZERO the bake sweeps the light term down v, and the coded ramp follows it as the stock '
          'node does', same(table(anime({RAMP: coded(reads_uv)}, **spark)), table(anime({RAMP: uv}, **spark)))
          and not same(table(anime({RAMP: coded(reads_uv)}, **spark)), lut))

    # ---- the Face Shadow (SDF): Coded Shader (Color) -> Anime Shader (Face Shadow (SDF))
    face = anime({FACE: coded(reads_uv)})
    flut = table(face, FACE)
    check('the reported face map: the bake over the program is the stock node\'s table, bit for bit (the red '
          'channel: the sweep across u)', sorted(face[1]) == ['Coded Shader'] and not face[2]
          and flut.shape == (NE.FACE_SDF_N, NE.FACE_SDF_N) and same(flut, table(anime({FACE: uv}), FACE))
          and same(flut[7], np.linspace(0.0, 1.0, NE.FACE_SDF_N, dtype=f32)))
    check('...where the bake handed no programs is a table of zeros',
          bool((table(unbaked(face), FACE, programs=None) == 0.0).all()))
    turn = dict(theta=2.2)
    faced = frame(unbaked(face), **turn)
    f_stock = frame(anime({FACE: uv}), **turn)
    f_old = frame((unbaked(face)[0], {}), **turn)
    moved = int((np.abs(f_stock - frame(anime({}), **turn)).max(axis=2) > 1e-6).sum())
    off = int((np.abs(f_old - faced).max(axis=2) > 1e-6).sum())
    check(f'the picture: the face under the coded map is the face under the stock node\'s, bit for bit ({moved} '
          f'pixels of the Ball take their terminator from the map; {off} were wrong without the programs)',
          moved > 40 and off > 40 and same(faced, f_stock), f'{moved} moved, {off} off, max {_dmax(faced, f_stock)}')

    # ---- both at once, a node group, and the bake the shader makes for itself
    both = anime({RAMP: coded(flat((0.9, 0.4, 0.2)), name='Ramp'), FACE: coded(reads_uv, name='Face')})
    check('a ramp and a face map on one node, each from its own Coded Shader: two programs, each table its own',
          sorted(both[1]) == ['Face', 'Ramp'] and bool((table(both) == f3((0.9, 0.4, 0.2))).all())
          and same(table(both, FACE), flut)
          and same(frame(both, **turn), frame(anime({RAMP: rgb((0.9, 0.4, 0.2)), FACE: uv}), **turn)))
    inner = _code_group_tree(SN, _code_text('blue', _CODE_BLUE))
    in_group = anime({RAMP: lambda tree: _code_group_node(tree, 'Group', inner, 0.6).outputs['Color']})
    check('a Coded Shader inside a node group feeding the ramp: the bake finds the program by its path',
          sorted(in_group[1]) == ['Group/Coded Shader'] and not in_group[2]
          and bool((table(in_group) == f3((0.05, 0.05, 0.6))).all())
          and bool((table(unbaked(in_group), programs=None) == 0.0).all()), f'{sorted(in_group[1])} {in_group[2]}')
    fresh = unbaked(both)
    NE.GraphEvaluator(fresh[0], NE.ShadeContext(4), {}, fresh[1]).evaluate_surface()
    check('the node bakes for itself when it is shaded (the face map has no other bake on the CPU road): the '
          'evaluator that shades it hands its own programs to both bakes',
          same(fresh[0][KEY[RAMP]]['lut'], table(both)) and same(fresh[0][KEY[FACE]]['lut'], flut))
    sc_2, st_2 = _anime_scene(*unbaked(both)[:2], **turn)
    with redirect_stdout(io.StringIO()):
        R.render(sc_2, st_2)
        kept = [sc_2.materials[1].graph[KEY[k]] for k in (RAMP, FACE)]
        R.render(sc_2, st_2)
    check('a second frame of the scene bakes nothing: every caller hands the same programs, so the tables on the '
          'graph are the first frame\'s (a caller without them would re-bake zeros under the others each frame)',
          all(sc_2.materials[1].graph[KEY[k]] is kept[i] for i, k in enumerate((RAMP, FACE)))
          and same(kept[0]['lut'], table(both)) and same(kept[1]['lut'], flut))

    # ---- the tables' cache: keyed on the programs as on the graph and the image pixels
    held = anime({RAMP: coded(reads_uv)})
    first = BAKE[RAMP](held[0], {}, None, held[1])
    check('a table is baked once: the same graph over the same programs is a cache hit',
          BAKE[RAMP](held[0], {}, None, held[1]) is first and BAKE[RAMP](held[0], {}, None, dict(held[1])) is first)
    without = BAKE[RAMP](held[0], {}, None, None)
    again = BAKE[RAMP](held[0], {}, None, held[1])
    check('...and a caller with no programs is not handed that table, nor a caller with them the zeros it left '
          '(the key holds the programs; with no image in the scene the cached table used to be served whatever '
          'it was)', without is not first and bool((without['lut'] == 0.0).all()) and same(again['lut'], lut))
    pixels = {'unrelated': np.zeros((2, 2, 4), f32)}
    with_px = BAKE[RAMP](held[0], pixels, None, held[1])
    check('...the same with images in the scene (the fingerprint road)', same(with_px['lut'], lut)
          and BAKE[RAMP](held[0], pixels, None, held[1]) is with_px
          and bool((BAKE[RAMP](held[0], pixels, None, None)['lut'] == 0.0).all())
          and same(BAKE[RAMP](held[0], pixels, None, held[1])['lut'], lut))
    edited = types.SimpleNamespace(source=flat((0.2, 0.4, 0.9)), lang='GLSL',
                                   run=lambda uniforms, inputs, n, ctx=None: (
                                       {'Color': np.broadcast_to(np.asarray((0.2, 0.4, 0.9, 1.0), f32), (n, 4))}, None))
    relang = types.SimpleNamespace(source=held[1]['Coded Shader'].source, lang='HLSL', run=edited.run)
    check('...another program under the same node (another source; the same source in the other language) is '
          'another table, on the graph as it stands', all(
              bool((BAKE[RAMP](held[0], {}, None, {'Coded Shader': p})['lut'] == f3((0.2, 0.4, 0.9))).all())
              and same(BAKE[RAMP](held[0], {}, None, held[1])['lut'], lut) for p in (edited, relang)))
    swapped = BAKE[RAMP](both[0], {}, None, {'Ramp': both[1]['Face'], 'Face': both[1]['Ramp']})['lut']
    check('...and two programs swapped between two nodes are another table (the key holds each program under its '
          'node)', same(swapped, lut) and bool((BAKE[RAMP](both[0], {}, None, both[1])['lut']
                                               == f3((0.9, 0.4, 0.2))).all()))
    g_held = anime({RAMP: lambda tree: _code_group_node(tree, 'Group', _code_group_tree(
        SN, _code_text('blue', _CODE_BLUE)), 0.6).outputs['Color']})
    before = BAKE[RAMP](g_held[0], {}, None, g_held[1])['lut']
    after = BAKE[RAMP](g_held[0], {}, None, {'Group/Coded Shader': edited})['lut']
    check('...inside a group as well, where the fingerprint\'s node loop does not reach: the program is what '
          'tells', bool((before == f3((0.05, 0.05, 0.6))).all()) and bool((after == f3((0.2, 0.4, 0.9))).all()))
    f_held = anime({FACE: coded(reads_uv)})
    f_first = BAKE[FACE](f_held[0], {}, None, f_held[1])
    check('the face map\'s cache holds the programs the same way', BAKE[FACE](f_held[0], {}, None, f_held[1]) is f_first
          and bool((BAKE[FACE](f_held[0], {}, None, None)['lut'] == 0.0).all())
          and same(BAKE[FACE](f_held[0], {}, None, f_held[1])['lut'], flut))
    plain = anime({RAMP: uv})
    p_first = BAKE[RAMP](plain[0], {}, None, plain[1])
    check('a graph with no Coded Shader bakes and caches as it did: {} and None are the same (no) programs, and an '
          'imageless caller still cannot clobber a bake', BAKE[RAMP](plain[0], {}, None, None) is p_first
          and BAKE[RAMP](plain[0], None, None, {}) is p_first and NE._programs_sig(None) == NE._programs_sig({}) == ())

    # ---- a source that does not compile
    broken = anime({RAMP: coded(flat(('nothing', 0.4, 0.2)))})
    check('a Coded Shader that does not compile files no program, the export warns by the node\'s id, and the ramp '
          'is the zeros a node without a program reads on every road', broken[1] == {} and len(broken[2]) == 1
          and broken[2][0].startswith('Coded Shader: line ') and bool((table(broken) == 0.0).all()), str(broken[2]))

    # ---- the inputs: the bake's context (the sweep), or its defaults -- and nothing raises
    check('every input the Coded Shader binds is accounted for below', set(_BAKE_NOTHING) <= set(VARYINGS))
    strict = NE.STRICT
    NE.STRICT = True
    got, raised, differs = {}, [], []
    try:
        for name in sorted(VARYINGS):
            source = _sky_reads(name, VARYINGS[name][1])
            try:
                got[name] = table(anime({RAMP: coded(source)}))
                on_face = table(anime({FACE: coded(source)}), FACE)
                want = _SKY_INPUTS[name]
                if isinstance(want[0], str) and not (
                        same(got[name], table(anime({RAMP: _stock_feed(*want)})))
                        and same(on_face, table(anime({FACE: _stock_feed(*want)}), FACE))):
                    differs.append(name)
                if not same(on_face, got[name][7:8, :, 0].repeat(NE.FACE_SDF_N, axis=0)) and name not in (
                        'vUV', 'uv', 'vUv', 'texCoord', 'vUV2', 'vObject'):
                    differs.append(name + ' (face)')
            except Exception as exc:                            # noqa: BLE001
                raised.append(f'{name}: {type(exc).__name__}: {exc}')
        try:
            got['pixel'] = table(anime({RAMP: coded(
                'in vec2 vUV;\nout vec4 Color;\n\nvoid main() {\n'
                '    Color = vec4(dFdx(vUV.x) + fwidth(vUV.y), dither4x4(0.25), 0.5, 1.0);\n}\n')}))
        except Exception as exc:                                # noqa: BLE001
            raised.append(f'pixel: {type(exc).__name__}: {exc}')
    finally:
        NE.STRICT = strict
    check(f'all {len(VARYINGS)} inputs compile, export and run in both bakes and none raises', not raised
          and len(got) == len(VARYINGS) + 1, '; '.join(raised[:3]))
    check('each reads what the stock node of the same field reads in the bake (Texture Coordinate, Geometry, Camera '
          'Data, Color Attribute, Screen Info), bit for bit, in the ramp\'s table and the face map\'s', not differs,
          ', '.join(differs))
    sweep = np.zeros((NE.ANIME_RAMP_H, NE.ANIME_RAMP_W, 3), f32)
    sweep[:, :, 0] = np.linspace(0.0, 1.0, NE.ANIME_RAMP_W, dtype=f32)[None, :]
    sweep[:, :, 1] = ((np.arange(NE.ANIME_RAMP_H, dtype=f32) + f32(0.5)) / f32(NE.ANIME_RAMP_H))[:, None]
    check('the sweep is all a table has: vUV (under each of its names), vUV2 and the xy of vObject read it',
          raised or all(same(got[k], sweep) for k in ('vUV', 'uv', 'vUv', 'texCoord', 'vUV2', 'vObject')))
    wrong = [k for k, v in _BAKE_NOTHING.items() if k in got and not bool((got[k] == f32(v)).all())]
    check('everything else reads the context\'s default: zeros (no position, no normal, no ray, no pixel, no eye; '
          'the clock at 0 seconds), frame 1, the vertex colour white, iResolution (0, 0, 1)', not wrong and not raised
          and (raised or bool((got['iResolution'] == f3((0.0, 0.0, 1.0))).all()))
          and set(_BAKE_NOTHING) | {'vUV', 'uv', 'vUv', 'texCoord', 'vUV2', 'vObject', 'iResolution'} == set(VARYINGS),
          ', '.join(wrong))
    check('the pixel\'s builtins stand down: derivatives read zero and the ordered dither hands its value on',
          raised or bool((got['pixel'] == f3((0.0, 0.25, 0.5))).all()), str(None if raised else got['pixel'][0, 0]))

    # ---- the frame's other roads: bands, a worker's copy
    bands = [frame(ramp, band=b) for b in ((0, 25), (25, 50), (50, 72))]
    check('rendered in three bands, as the worker pool does, the frame is the whole frame bit for bit',
          same(np.concatenate(bands, axis=0), ramped))
    sc_w, st_w = _anime_scene(*unbaked(ramp)[:2])
    sc_w.materials[1] = pickle.loads(pickle.dumps(sc_w.materials[1]))
    with redirect_stdout(io.StringIO()):
        shipped = np.asarray(R.render(sc_w, st_w))
    check('the material as a worker receives it (pickled: the program recompiles on arrival, and its table with '
          'it) draws the same frame', sc_w.materials[1].programs['Coded Shader'] is not ramp[1]['Coded Shader']
          and same(shipped, ramped) and same(sc_w.materials[1].graph[KEY[RAMP]]['lut'], lut))

    # ---- the GPU device: the lamp loop samples the texels the CPU baked; nothing is refused
    def plan(exported, **kw):
        """The deferred plan of that material's frame: (the Anime pass's
        text, the plan's atlases, why it was refused)."""
        sc, st = _anime_scene(exported[0], exported[1], **kw)
        with redirect_stdout(io.StringIO()):
            g, job = _job_for(sc, st)
            GSH._PLAN_CACHE.clear()
            passes, why, atlases = GSH.plan_frame(job, g)
        if passes is None:
            return None, None, str(why)
        return next(ps[2] for ps in passes if ps[1] == 'Anime'), atlases, None

    src, atlases, why = plan(unbaked(ramp))
    texels = None if why else atlases['hal_animeramp'][1]()
    check('the deferred plan takes the Anime material and uploads the CPU\'s table as its ramp atlas, texel for '
          'texel', why is None and same(texels[:, :, :3], lut) and bool((texels[:, :, 3] == 1.0).all())
          and 'hal_animeramp' in src, str(why))
    on_colour, _atl, why_c = plan(anime({'Diffuse Color': coded(reads_uv)}))
    check('...and its pass holds none of the shader\'s text (the chain behind the socket is never emitted), where '
          'the same node into Diffuse Color is inlined in it', why is None and '_cnCoded_Shader' not in src
          and why_c is None and '_cnCoded_Shader' in on_colour, str(why_c))
    hlsl = ('float4 PSMain(float2 uv : TEXCOORD0) : SV_Target\n{\n    return float4(uv, 0.0, 1.0);\n}\n')
    in_hlsl = anime({RAMP: coded(hlsl, language='HLSL')})
    src_h, atl_h, why_h = plan(in_hlsl)
    _src, _atl, why_d = plan(anime({'Diffuse Color': coded(hlsl, language='HLSL')}))
    check('so a ramp written in HLSL bakes and plans as well (the same table, the same atlas), where the pass '
          'refuses that node BY NAME as a colour and the CPU draws the material', not in_hlsl[2]
          and why_h is None and same(atl_h['hal_animeramp'][1]()[:, :, :3], lut) and '_cnCoded_Shader' not in src_h
          and why_d is not None and 'HALCYON_CodeNode HLSL needs translating first' in why_d,
          f'{in_hlsl[2]} {why_h} / {why_d}')
    gpu, LT, verdict, said = _device_frame(*_anime_scene(*unbaked(ramp)[:2]))
    gpu_stock = _device_frame(*_anime_scene(*anime({RAMP: uv})[:2]))[0]
    d = float(np.abs(gpu[:, :, :3] - ramped[:, :, :3]).max())
    check('the GPU device draws the coded ramp: its frame is its frame of the stock node bit for bit, within the '
          'shading twin\'s rounding of the CPU\'s, on three material passes with nothing refused',
          verdict.get('engaged') is True and LT.get('passes') == 3 and same(gpu, gpu_stock) and d <= _TWIN
          and not [line for line in said.splitlines() if 'shading on the CPU' in line],
          f'{verdict.get("engaged")} {LT.get("passes")} max {d}')
    _src, atl_f, why_f = plan(unbaked(face), **turn)
    gpu_f, _LT, verdict, _said = _device_frame(*_anime_scene(*unbaked(face)[:2], **turn))
    d = float(np.abs(gpu_f[:, :, :3] - faced[:, :, :3]).max())
    check('...and the coded face map: the face atlas is the CPU\'s table in red, and the device\'s frame within '
          'that rounding of the CPU\'s', why_f is None and same(atl_f['hal_facesdf'][1]()[:, :, 0], flut)
          and verdict.get('engaged') is True and d <= _TWIN, f'{why_f} max {d}')

    # ---- an edit of the source: the device's atlases are keyed on the texels
    def followed(make, device_frames=None, **kw):
        """Each of those materials rendered in turn on ONE device, every
        cache left warm: the worst difference from the CPU's frame."""
        R._GBUF_CACHE.clear()
        GSH._PLAN_CACHE.clear()
        worst = []
        with fakedevice.installed():
            for exported in make:
                cpu = frame(exported, **kw)
                sc, st = _anime_scene(exported[0], exported[1], device='GPU', **kw)
                with redirect_stdout(io.StringIO()):
                    img = np.asarray(R.render(sc, st))
                worst.append(float(np.abs(img[:, :, :3] - cpu[:, :, :3]).max()))
        return worst

    a_rgb, b_rgb = (0.9, 0.4, 0.2), (0.2, 0.4, 0.9)
    key_of = lambda exported: plan(exported)[1]['hal_animeramp'][0]             # noqa: E731
    check('two ramps whose texels differ and whose sums agree (red and blue swapped) are two atlas keys (the key '
          'was a rounded sum over a sample of the table: one key)',
          key_of(anime({RAMP: coded(flat(a_rgb))})) != key_of(anime({RAMP: coded(flat(b_rgb))}))
          and key_of(anime({RAMP: coded(flat(a_rgb))})) == key_of(anime({RAMP: rgb(a_rgb)})))
    worst = followed([anime({RAMP: coded(flat(a_rgb))}), anime({RAMP: coded(flat(b_rgb))}),
                      anime({RAMP: rgb(a_rgb)}), anime({RAMP: rgb(b_rgb)})])
    gap = _dmax(frame(anime({RAMP: rgb(a_rgb)})), frame(anime({RAMP: rgb(b_rgb)})))
    check('the ramp\'s source edited that way and exported again, every cache left warm: the device follows each '
          'edit, a Coded Shader\'s and an RGB node\'s alike (it drew the ramp before the edit, 0.53 off)',
          max(worst) <= _TWIN and gap > 0.5, f'{worst} gap {gap}')
    # two face maps that differ off the old key's sample lattice alone (every seventh column was read)
    off_lattice = ('in vec2 vUV;\nout vec4 Color;\n\nvoid main() {\n    float c = floor(vUV.x * 255.0 + 0.5);\n'
                   '    Color = vec4(vec3(vUV.x * 0.5 + 0.4 * step(0.5, mod(c, 7.0))), 1.0);\n}\n')
    on_lattice = 'in vec2 vUV;\nout vec4 Color;\n\nvoid main() {\n    Color = vec4(vec3(vUV.x * 0.5), 1.0);\n}\n'
    lut_a, lut_b = table(anime({FACE: coded(on_lattice)}), FACE), table(anime({FACE: coded(off_lattice)}), FACE)
    worst = followed([anime({FACE: coded(on_lattice)}), anime({FACE: coded(off_lattice)})], **turn)
    gap = _dmax(frame(anime({FACE: coded(on_lattice)}), **turn), frame(anime({FACE: coded(off_lattice)}), **turn))
    check('...and the face map\'s atlas the same way: two maps that agree on every texel the old key read and '
          'differ between them (a map that steps at every texel magnifies the twin\'s rounding of the lookup, so '
          'the bar here is 1e-3: the map before the edit is 0.3 and more off)',
          same(lut_a[::5, ::7], lut_b[::5, ::7]) and not same(lut_a, lut_b) and max(worst) <= 1e-3 and gap > 0.3,
          f'{worst} gap {gap}')


def _into_group(graph, name='Group'):
    """An exported graph with everything but its Material Output moved
    into ONE node group, as serialize_tree writes a group: the nodes under
    the group node's path, a Group Output taking what the Material Output
    took, the group node handing it on socket for socket. The same nodes,
    so the picture must not change."""
    import copy
    out_id, path = graph['output'], name + '/'
    inner = {}
    for nid, node in graph['nodes'].items():
        if nid == out_id:
            continue
        node = copy.deepcopy(node)
        node['id'] = path + nid
        for s in node['inputs']:
            if s.get('link'):
                s['link'] = [path + s['link'][0], s['link'][1]]
        inner[node['id']] = node
    out = copy.deepcopy(graph['nodes'][out_id])
    handed, taken = [], []
    for s in out['inputs']:
        if s.get('link'):
            taken.append(_sk(s['name'], s.get('type', 'SHADER'), s.get('default'),
                             [path + s['link'][0], s['link'][1]]))
            handed.append({'name': s['name'], 'type': s.get('type', 'SHADER')})
            s['link'] = [name, len(handed) - 1]
    inner[path + 'Group Output'] = {'id': path + 'Group Output', 'bl_idname': 'NodeGroupOutput', 'props': {},
                                    'inputs': taken, 'outputs': []}
    node = {'id': name, 'bl_idname': 'ShaderNodeGroup', 'props': {}, 'inputs': [], 'outputs': handed,
            'group': {'nodes': inner, 'output': None, 'group_output': path + 'Group Output'}}
    return dict(graph, nodes={name: node, out_id: out})


def test_master_inside_a_group_names_the_model_and_the_rate():
    """A Gouraud or Flat master INSIDE a node group shaded per pixel.
    Gouraud and Flat are shading RATES: core/render._shade_all dispatches
    each material's fragments to the vertex, face or pixel road by the
    model the material names, and material_model read that model off the
    nodes of the material's OWN tree. A grouped master was not found, the
    material answered its default (Phong) and the floor shaded per pixel,
    while the evaluator -- which does shade a group's tree -- handed the
    light loop a closure that said Gouraud: 0.64 off the same master at the
    top level over 4848 pixels of a 128x96 floor, 1.09 for Flat. Every
    other decision made from the model went with it: 28 of the menu's 59
    models draw another picture inside a group at the pixel scene rate (a
    Wireframe master a flat fill with no edges, the period machines their
    combine), and a Console Emulation Shader 628 of its 660 machine / type
    / rate pairs. nodeeval.first_in_trees asks the material's own tree as
    before and, when no node of it answers, the node groups its surface is
    fed from; material_model, material_wire_size and console.console_node
    ask through it."""
    import ast
    import importlib
    import inspect
    import textwrap
    from . import fakebpy, fakedevice
    fakebpy.install()
    EX = importlib.import_module('halcyon.export')
    from ..core import combine as CB
    from ..core import nodeeval as NE
    from ..core import shading as SH
    from ..core.scene import Material
    from ..gpu import shade as GSH
    small, tiny = (128, 96), (64, 48)
    shader = (('NodeSocketShader', 'Surface'),)

    def tree_of(name):
        return types.SimpleNamespace(name=name, nodes=_CodeNodes(), links=_CodeLinks())

    def material(make):
        """A material whose Material Output takes the Surface of what
        `make(tree)` returns."""
        tree = tree_of('Floor')
        out = _code_plain(tree, 'Material Output', 'ShaderNodeOutputMaterial',
                          ins=shader + (('NodeSocketShader', 'Volume'),))
        tree.links.new(make(tree).outputs[0], out.inputs['Surface'])
        return types.SimpleNamespace(name='Floor', use_nodes=True, node_tree=tree)

    def master(tree, model, name='Halcyon', **attrs):
        """A master in `tree` shading `model`, nothing linked; `attrs` are
        more of the node's properties."""
        hal = _bump_master(tree, linked=False, name=name)
        hal.model = model
        for key, value in attrs.items():
            setattr(hal, key, value)
        return hal

    def group_tree(make, socket='Surface'):
        """A node group's tree: what `make(tree)` returns -> Group Output,
        on a socket named `socket`."""
        tree = tree_of('Master Group')
        gout = _code_plain(tree, 'Group Output', 'NodeGroupOutput', ins=(('NodeSocketShader', socket),),
                           is_active_output=True)
        tree.links.new(make(tree).outputs[0], gout.inputs[socket])
        return tree

    def group(tree, inner, name='Group', socket='Surface'):
        return _code_plain(tree, name, 'ShaderNodeGroup', outs=(('NodeSocketShader', socket),), node_tree=inner)

    def diffuse(tree, name='Diffuse BSDF'):
        """A surface that names no model: a Diffuse BSDF."""
        node = _code_plain(tree, name, 'ShaderNodeBsdfDiffuse', ins=(('NodeSocketColor', 'Color'),
                           ('NodeSocketFloat', 'Roughness')), outs=(('NodeSocketShader', 'BSDF'),))
        node.inputs['Color'].default_value = (0.55, 0.55, 0.6, 1.0)
        return node

    def mix(tree, first, second, fac=0.25):
        node = _code_plain(tree, 'Mix Shader', 'ShaderNodeMixShader', ins=(('NodeSocketFloat', 'Fac'),
                           ('NodeSocketShader', 'Shader'), ('NodeSocketShader', 'Shader')),
                           outs=(('NodeSocketShader', 'Shader'),))
        node.inputs[0].default_value = fac
        tree.links.new(first.outputs[0], node.inputs[1])
        tree.links.new(second.outputs[0], node.inputs[2])
        return node

    # the reported pair: the master in the material's own tree, and inside a group (or a group in a group)
    def top(model, **attrs):
        return material(lambda tree: master(tree, model, **attrs))

    def grouped(model, nested=False, **attrs):
        def make(tree):
            inner = group_tree(lambda t: master(t, model, **attrs))
            if nested:
                return group(tree, group_tree(lambda t: group(t, inner, 'Inner'), 'Shader'), 'Outer', 'Shader')
            return group(tree, inner)
        return material(make)

    def exported(mat):
        """The Material the floor wears, through the real exporter."""
        graph, programs, _warnings = _code_exported(mat)
        made = Material(name='Coded', index=0, graph=graph)
        made.programs = programs
        return made

    def frame(mat, size=small, rate='PIXEL', band=None, device='CPU', graphs=None):
        """(frame, printed) of the demo floor wearing `mat`'s export at the
        scene rate `rate` -- or of the demo scene with its Ball and Box
        wearing the hand-written `graphs`."""
        if graphs is None:
            made = exported(mat)
            sc, st = _code_floor(made.graph, made.programs, size)
        else:
            st = base_settings(size[0], size[1], shadows=False)
            sc = demo_scene(st)
            for lamp in sc.lights:
                lamp.energy = float(lamp.energy) * 0.45
            sc.materials[1].graph, sc.materials[2].graph = graphs
        st.shading_rate, st.render_device = rate, device
        said = io.StringIO()
        with redirect_stdout(said):
            img = np.asarray(R.render(sc, st, band=band))
        return img, said.getvalue()

    def shot(mat, **kw):
        return frame(mat, **kw)[0]

    def same(a, b):
        return bool(np.array_equal(a, b))

    def off(a, b):
        """(max difference, the pixels holding one)."""
        d = np.abs(a.astype(np.float64) - b.astype(np.float64)).max(axis=-1)
        return round(float(d.max()), 4), int((d > 0).sum())

    st = base_settings(*small)

    def model(mat):
        """What material_model answers for a stand-in material's export."""
        return R.material_model(exported(mat), st)

    @contextmanager
    def own_tree_only():
        """The three questions asked of the material's own tree alone, as
        they were: no group is in sight of the walk."""
        real = NE.first_in_trees
        NE.first_in_trees = lambda graph, pick, *args: real(dict(graph or {}, output=None), pick)
        try:
            yield
        finally:
            NE.first_in_trees = real

    def as_it_was(mat, **kw):
        with own_tree_only():
            return shot(mat, **kw)

    # ---- the reported pair: Gouraud and Flat are rates, and the grouped master lost its own
    for name, least in (('GOURAUD', 0.5), ('FLAT', 0.9)):
        want = 'VERTEX' if name == 'GOURAUD' else 'FACE'
        at_top, in_grp = shot(top(name)), shot(grouped(name))
        before = as_it_was(grouped(name))
        seen, pixels = off(before, at_top)
        check(f'a {name} master in the material\'s own tree names its model, so the floor shades at its rate '
              f'({want}); with the group\'s tree out of material_model\'s sight the grouped one answered the '
              f'default and shaded per pixel, more than {least} off over thousands of pixels (these frames can tell)',
              model(top(name)) == name and R.RATE_FOR_MODEL[name] == want and seen > least and pixels > 3000
              and same(as_it_was(top(name)), at_top), f'{model(top(name))} {seen} {pixels}')
        check(f'the {name} master inside a group names it too, and the frame is the top-level frame, bit for bit',
              model(grouped(name)) == name and same(in_grp, at_top), f'{model(grouped(name))} {off(in_grp, at_top)}')
        check('...at any depth (a group in a group, the outer one handing it on through a socket named Shader), and '
              'at 320x240 where the floor is shaded in several batches',
              model(grouped(name, nested=True)) == name and same(shot(grouped(name, nested=True)), at_top)
              and same(shot(grouped(name), size=(320, 240)), shot(top(name), size=(320, 240))),
              str(off(shot(grouped(name, nested=True)), at_top)))
    bands = [(0, 30), (30, 61), (61, 96)]
    joined = np.concatenate([shot(grouped('GOURAUD'), band=band) for band in bands], axis=0)
    check('three bands of the grouped Gouraud frame, joined, are the whole frame\'s rows, bit for bit',
          same(joined, shot(top('GOURAUD'))), str(off(joined, shot(top('GOURAUD')))))

    # ---- every model of the menu, at every scene rate
    names = [item[0] for item in SH.MODEL_ITEMS]
    apart, wrong, told = [], [], 0
    for rate in ('PIXEL', 'VERTEX', 'FACE'):
        for name in names:
            at_top, in_grp = shot(top(name), size=tiny, rate=rate), shot(grouped(name), size=tiny, rate=rate)
            if not same(in_grp, at_top):
                apart.append(f'{rate} {name} {off(in_grp, at_top)}')
            if rate == 'PIXEL':
                told += not same(as_it_was(grouped(name), size=tiny), at_top)
                if model(grouped(name)) != name:
                    wrong.append(name)
    check(f'all {len(names)} models of the master\'s menu, inside a group, at the three scene rates: {3 * len(names)} '
          'frames, each the top-level frame bit for bit, and material_model answers the model itself',
          len(names) >= 59 and not apart and not wrong, f'{apart[:6]} {wrong[:6]}')
    check('...where, with the group\'s tree out of sight, more than twenty of them drew another picture at the '
          'pixel scene rate (the rates, the wire carve, the period machines\' combines)', told > 20, str(told))

    # ---- the wire carve, and the size it is carved at
    wide, thin = shot(grouped('WIREFRAME', wire_size=4.0)), shot(grouped('WIREFRAME', wire_size=1.0))
    check('a Wireframe master inside a group is carved into wires at ITS node\'s Wire Size: the top-level frame at '
          '4.0, another picture than at 1.0, and material_wire_size reads the grouped node',
          same(wide, shot(top('WIREFRAME', wire_size=4.0))) and off(wide, thin)[1] > 100
          and R.material_wire_size(exported(grouped('WIREFRAME', wire_size=4.0))) == 4.0
          and R.material_wire_size(exported(top('WIREFRAME', wire_size=4.0))) == 4.0
          and R.material_wire_size(exported(grouped('WIREFRAME', nested=True, wire_size=2.5))) == 2.5,
          f'{off(wide, shot(top("WIREFRAME", wire_size=4.0)))} {off(wide, thin)}')

    # ---- which node answers: the tree's own first, then the groups its surface is fed from
    def beside(first, second, wired):
        """Two nodes in ONE tree, made in that order; the output takes
        `wired` (0 or 1), or both through a Mix Shader ('mix')."""
        def make(tree):
            made = [first(tree), second(tree)]
            return mix(tree, *made) if wired == 'mix' else made[wired]
        return make

    def holding(name, group_name='Group'):
        return lambda tree: group(tree, group_tree(lambda t: master(t, name)), group_name)

    def own(name, node_name='Halcyon'):
        return lambda tree: master(tree, name, node_name)

    plain = shot(material(diffuse))
    left_over = material(beside(diffuse, holding('FLAT'), 0))
    check('a group nothing wires to the surface is never asked: a Flat master in a group left over beside a Diffuse '
          'BSDF leaves the material its answer and its frame, bit for bit (it must not start shading per face)',
          model(left_over) == model(material(diffuse)) != 'FLAT' and same(shot(left_over), plain),
          f'{model(left_over)} {off(shot(left_over), plain)}')
    carved = material(beside(diffuse, holding('WIREFRAME'), 0))
    check('...nor carving it into wires (a Wireframe master in the left-over group)',
          model(carved) != 'WIREFRAME' and same(shot(carved), plain), f'{model(carved)} {off(shot(carved), plain)}')
    mixed = material(beside(diffuse, holding('GOURAUD'), 'mix'))
    flat_mix = material(beside(diffuse, own('GOURAUD'), 'mix'))
    check('a group that reaches the surface THROUGH another node (a Mix Shader with a Diffuse BSDF) is asked: the '
          'frame of the same master ungrouped in that mix, bit for bit',
          model(mixed) == model(flat_mix) == 'GOURAUD' and same(shot(mixed), shot(flat_mix))
          and off(as_it_was(mixed), shot(flat_mix))[1] > 3000, f'{model(mixed)} {off(shot(mixed), shot(flat_mix))}')
    hollow = material(beside(lambda tree: group(tree, group_tree(diffuse)), holding('GOURAUD', 'Group.001'), 'mix'))
    check('a group that is asked and holds no master passes the question on to the next one that feeds the surface '
          '(the Diffuse BSDF in a group of its own, mixed with the group holding the master): the same frame again',
          model(hollow) == 'GOURAUD' and same(shot(hollow), shot(flat_mix)), f'{model(hollow)} '
          f'{off(shot(hollow), shot(flat_mix))}')
    two = material(beside(holding('FLAT', 'Group'), holding('GOURAUD', 'Group.001'), 'mix'))
    two_flat = material(beside(own('FLAT'), own('GOURAUD', 'Halcyon.001'), 'mix'))
    check('two groups mixed into the surface: the first in node order names the model, as the first of two masters '
          'in one tree always did -- the same nodes ungrouped, bit for bit',
          model(two) == model(two_flat) == 'FLAT' and same(shot(two), shot(two_flat)),
          f'{model(two)} {model(two_flat)} {off(shot(two), shot(two_flat))}')
    ahead = material(beside(holding('FLAT'), own('GOURAUD'), 0))
    check('a master of the material\'s own tree answers before any group, wired or not -- the old question and its '
          'old answer (the output takes a group holding a Flat master; a Gouraud master sits unwired beside it)',
          model(ahead) == 'GOURAUD', str(model(ahead)))
    inside = material(lambda tree: group(tree, group_tree(beside(own('FLAT'), own('GOURAUD', 'Halcyon.001'), 1))))
    outside = material(beside(own('FLAT'), own('GOURAUD', 'Halcyon.001'), 1))
    check('a group\'s tree is asked the way the material\'s is: its first master in node order, so two masters '
          'moved into a group together answer as they did before the move',
          model(inside) == model(outside) == 'FLAT' and same(shot(inside), shot(outside)),
          f'{model(inside)} {model(outside)}')

    def to_volume(tree):
        grp = holding('FLAT')(tree)
        tree.links.new(grp.outputs[0], tree.nodes.get('Material Output').inputs['Volume'])
        return diffuse(tree)

    renamed = material(lambda tree: group(tree, group_tree(lambda t: master(t, 'FLAT'), 'Shader'), 'Group', 'Shader'))
    check('the Material Output is followed from its Surface alone (a group on its Volume is not asked); a Group '
          'Output from every socket, whatever the group calls it',
          model(material(to_volume)) != 'FLAT' and same(shot(material(to_volume)), plain)
          and model(renamed) == 'FLAT' and same(shot(renamed), shot(top('FLAT'))),
          f'{model(material(to_volume))} {model(renamed)}')
    graph = exported(grouped('FLAT')).graph
    empty = {key: value for key, value in graph['nodes']['Group'].items() if key != 'group'}
    check('a graph that names no output asks no group; a group node that carries no tree (the exporter writes it '
          'without one) answers nothing; and the walk reads the links, never the node order alone',
          R.model_node(dict(graph, output=None)) is None and R.model_node(graph)['id'] == 'Group/Halcyon'
          and R.model_node({'nodes': {'Group': empty, 'Material Output': graph['nodes']['Material Output']},
                            'output': 'Material Output'}) is None
          and NE._feeders(graph['nodes'], 'Material Output', 'Surface') == {'Group'}
          and NE._feeders(graph['nodes'], 'Material Output', 'Volume') == set())

    # ---- the other masters: the Console node's model, its Rate menu and its combine; 3ds Max's Wire
    def pair(props, rate='PIXEL', make=console_graph):
        made = [make(dict(props)), make(dict(props), diffuse=(0.2, 0.45, 0.85))]
        return (frame(None, size=tiny, rate=rate, graphs=made)[0],
                frame(None, size=tiny, rate=rate, graphs=[_into_group(g) for g in made])[0])

    apart, pairs, told = [], 0, 0
    for con, _label, _tip in CON.CONSOLE_ITEMS:
        panel = CON.PANEL.get(con, ())
        types_of = next((items for prop, items, _d in CON.ENUM_PROPS if panel and prop == panel[0]), ((None,),))
        for item in types_of:
            props = dict({'console': con}, **({panel[0]: item[0]} if item[0] else {}))
            at_top, in_grp = pair(props)
            pairs += 1
            if not same(in_grp, at_top):
                apart.append(f'{con}/{item[0]} {off(in_grp, at_top)}')
            made = _into_group(console_graph(dict(props)))
            if R.material_model(Material(name='m', graph=made), st) != CON.model_of(props) \
                    or CON.console_node(made) is not made['nodes']['Group']['group']['nodes']['Group/bsdf']:
                apart.append(f'{con}/{item[0]} model')
            with own_tree_only():
                told += not same(pair(props)[1], at_top)
    check(f'a Console Emulation Shader inside a group, every machine and type ({pairs} pairs): the model it names, '
          'the node console_node hands the combine, and the frame of the same node in the material\'s own tree, '
          'bit for bit', pairs >= 50 and not apart, str(apart[:6]))
    check('...where most of them drew another picture with the group out of sight', told > pairs // 2,
          f'{told} of {pairs}')
    apart = []
    for menu in ('SCENE', 'VERTEX', 'FACE'):
        for rate in ('PIXEL', 'VERTEX', 'FACE'):
            props = {'console': 'PS1', 'rate': menu}
            at_top, in_grp = pair(props, rate)
            made = Material(name='m', graph=_into_group(console_graph(dict(props))))
            if not same(in_grp, at_top) or CB.console_rate(made) != CON.rate_of(props):
                apart.append(f'{menu} at {rate} {off(in_grp, at_top)} {CB.console_rate(made)}')
    check('the grouped Console node\'s own Rate menu decides as it does ungrouped (Scene, Vertex and Face on a '
          'PlayStation, at the three scene rates: nine frames, bit for bit)', not apart, str(apart))
    saturn = {'console': 'SATURN', 'sat_type': 'MESH'}
    check('...and a type that pins the opacity (the Saturn mesh) is see-through evidence inside a group too: the '
          'classifier reads the same node', CON.pinned_alpha_reason(console_graph(dict(saturn))) is not None
          and CON.pinned_alpha_reason(_into_group(console_graph(dict(saturn))))
          == CON.pinned_alpha_reason(console_graph(dict(saturn))))

    def one(node, **props):
        """A hand-written graph of one master, as the exporter carries it."""
        return {'output': 'out', 'nodes': {
            'bsdf': {'id': 'bsdf', 'bl_idname': node, 'props': props, 'inputs': [],
                     'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
            'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
                    'inputs': [_sk('Surface', 'SHADER', None, ['bsdf', 0])], 'outputs': []}}}

    def answer(graph):
        return R.material_model(Material(name='m', graph=graph), st)

    answers = {}
    for node in ('HALCYON_MaxStandardNode', 'HALCYON_MaxRaytraceNode'):
        for wire in (True, False):
            flat = one(node, shader_type='METAL', wire=wire)
            made = _into_group(flat)
            answers[node, wire] = (answer(made), answer(flat),
                                   same(*(frame(None, size=tiny, graphs=[g, g])[0] for g in (made, flat))))
    check('the two 3ds Max masters inside a group: Wire is the wireframe road and the shader type its model, the '
          'answer and the frame of the same node in the material\'s own tree',
          all(a == b and ok and (a == 'WIREFRAME') == wire for (_n, wire), (a, b, ok) in answers.items())
          and len({a for a, _b, _ok in answers.values()}) == 2, str(answers))
    bi = one('HALCYON_BIMaterialNode', diffuse_shader='MINNAERT', spec_shader='WARDISO')
    check('...and a BI Material node inside a group names its diffuse / specular pair as it does ungrouped',
          answer(_into_group(bi)) == answer(bi) == R.bi_matrix_model(bi['nodes']['bsdf']['props'])
          and answer(bi).startswith('BI_MATRIX_') and answer(bi) != answer(one('HALCYON_BIMaterialNode')),
          f'{answer(_into_group(bi))} {answer(bi)}')

    # ---- the GPU device: nothing emits a group's tree, so the CPU shades the frame -- at the master's rate
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    with fakedevice.installed():
        on_gpu, said = frame(grouped('GOURAUD'), device='GPU')
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    lines = [line for line in said.splitlines() if 'shading on the CPU' in line]
    check('on the GPU device the grouped Gouraud material is refused by name (a node group has no emitter) and the '
          'CPU shades the frame at the vertex rate: the CPU device\'s frame, bit for bit',
          len(lines) == 1 and 'no GLSL emitter for ShaderNodeGroup' in lines[0]
          and same(on_gpu, shot(grouped('GOURAUD'))), f'{lines} {off(on_gpu, shot(top("GOURAUD")))}')

    # ---- the rule, read from the code itself
    def calls(f):
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        return {ast.unparse(c.func) for c in ast.walk(tree) if isinstance(c, ast.Call)}

    def loops_over_nodes(f):
        return ".get('nodes'" in inspect.getsource(f) or "['nodes']" in inspect.getsource(f)

    check('ONE walk answers the three questions asked of a graph without evaluating it (first_in_trees): the model '
          '(material_model through model_node), the wire size and the Console node -- none of them loops over a '
          'tree\'s nodes itself', 'model_node' in calls(R.material_model) and 'first_in_trees' in calls(R.model_node)
          and 'first_in_trees' in calls(R.material_wire_size) and 'first_in_trees' in calls(CON.console_node)
          and not any(loops_over_nodes(f) for f in (R.material_model, R.model_node, R.material_wire_size,
                                                    CON.console_node))
          and {'first_in_trees', '_feeders'} <= calls(NE.first_in_trees))
    check('the rate, the wire carve, the provoking vertex and the Console combine all read the model through '
          'material_model, and the Console\'s options through console_node',
          'material_model' in calls(R._shade_all) and 'material_model' in calls(R.apply_wireframe)
          and 'material_model' in calls(CB._models_of) and 'CON.console_node' in calls(CB.console_opts)
          and 'CON.console_node' in calls(CB.console_rate) and 'console_node' in calls(CON.pinned_alpha_reason))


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
    print('all R253 review-fix checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
