"""Turn an evaluated Blender scene into the plain dataclasses the renderer eats.

Nothing downstream of this file imports bpy. That boundary is what makes the
renderer testable headlessly, and it is why node trees are flattened into dicts
here rather than walked live during shading.
"""

import math
import re

import numpy as np

from . import compat
from .core.scene import (Camera, ImageBuffer, Light, Material, MeshData,
                         ObjectInfo, Scene, World)
from .core.nodeeval import ID_SEP
from .shaders.compiler import compile_node
from .core import console as _console

SOCKET_KIND = {
    'VALUE': 'VALUE', 'INT': 'VALUE', 'BOOLEAN': 'VALUE',
    'VECTOR': 'VECTOR', 'ROTATION': 'VECTOR',
    'RGBA': 'RGBA', 'SHADER': 'SHADER',
}


def socket_kind(sock):
    return SOCKET_KIND.get(getattr(sock, 'type', 'VALUE'), 'VALUE')


def socket_default(sock):
    kind = socket_kind(sock)
    if kind == 'SHADER':
        return None
    v = getattr(sock, 'default_value', None)
    if v is None:
        return None
    try:
        if hasattr(v, '__len__') and not isinstance(v, str):
            return [float(x) for x in v]
        return float(v)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------- node property table

NODE_PROPS = {
    'ShaderNodeMixRGB': ('blend_type', 'use_clamp'),
    'ShaderNodeMix': ('data_type', 'blend_type', 'clamp_factor', 'clamp_result',
                      'factor_mode'),
    'ShaderNodeMath': ('operation', 'use_clamp'),
    'ShaderNodeVectorMath': ('operation',),
    'ShaderNodeMapping': ('vector_type',),
    'ShaderNodeVectorRotate': ('rotation_type', 'invert'),
    'ShaderNodeTexImage': ('interpolation', 'extension', 'projection',
                           'projection_blend'),
    'ShaderNodeTexEnvironment': ('interpolation', 'projection'),
    'ShaderNodeTexGradient': ('gradient_type',),
    'ShaderNodeTexSky': ('sky_type', 'sun_elevation', 'sun_rotation', 'turbidity',
                         'ground_albedo', 'sun_disc', 'sun_size', 'sun_intensity',
                         'altitude', 'air_density', 'dust_density',
                         'ozone_density'),
    'ShaderNodeTexWave': ('wave_type', 'wave_profile', 'bands_direction',
                          'rings_direction'),
    'ShaderNodeTexVoronoi': ('distance', 'feature', 'voronoi_dimensions'),
    'ShaderNodeTexMagic': ('turbulence_depth',),
    'ShaderNodeTexBrick': ('offset', 'offset_frequency', 'squash',
                           'squash_frequency'),
    'ShaderNodeTexNoise': ('noise_dimensions', 'noise_type', 'normalize'),
    'ShaderNodeTexMusgrave': ('musgrave_type', 'musgrave_dimensions'),
    'ShaderNodeBsdfGlossy': ('distribution',),
    'ShaderNodeBsdfAnisotropic': ('distribution',),
    'ShaderNodeBsdfGlass': ('distribution',),
    'ShaderNodeBsdfRefraction': ('distribution',),
    'ShaderNodeBsdfPrincipled': ('distribution', 'subsurface_method'),
    'ShaderNodeSubsurfaceScattering': ('falloff',),
    'ShaderNodeNormalMap': ('space', 'uv_map'),
    'ShaderNodeTangent': ('direction_type', 'axis', 'uv_map'),
    'ShaderNodeUVMap': ('uv_map', 'from_instancer'),
    'ShaderNodeAttribute': ('attribute_name', 'attribute_type'),
    'ShaderNodeVertexColor': ('layer_name',),
    'ShaderNodeBump': ('invert',),
    'ShaderNodeDisplacement': ('space',),
    'ShaderNodeVectorDisplacement': ('space',),
    'ShaderNodeMapRange': ('interpolation_type', 'data_type', 'clamp'),
    'ShaderNodeClamp': ('clamp_type',),
    'ShaderNodeSeparateColor': ('mode',),
    'ShaderNodeCombineColor': ('mode',),
    'ShaderNodeBsdfToon': ('component',),
    'ShaderNodeOutputMaterial': ('target',),
    'HALCYON_AnimeShaderNode': ('compat', 'tones', 'use_vertex_ao',
                                'emission_alpha', 'rim_blend',
                                'matcap_mode',
                                # R229: the 80s additions' menus
                                'airbrush_side', 'line_source',
                                # R238: the cel's light
                                'light_source', 'rim_mode', 'rim_side',
                                'smooth_shape',
                                # R239: the SDF face shadow's frame
                                'face_forward', 'face_up',
                                # R241: the hair pass's wave shape
                                'hair_shine_shape'),
    # R225: the volume master's law, container shape and voxel lattice
    'HALCYON_VolumeNode': ('model', 'shape', 'voxels'),
    # R253: the Halo node (ui_page is panel paging; image is a Pointer)
    'HALCYON_HaloNode': (
        'hardness', 'seed', 'animate_seed', 'rings', 'ring_count',
        'rings_even', 'ring_width', 'lines', 'line_count', 'line_width',
        'star', 'star_tips', 'shape', 'noise', 'noise_scale', 'bolts',
        'bolt_width', 'bolt_own_color', 'rays', 'ray_sharp',
        'ray_own_color', 'gradient', 'gradient_type', 'gradient_noise',
        'aspect', 'rotation', 'rand_hue', 'rand_sat', 'rand_val',
        'hue_shift', 'sat_shift', 'val_shift', 'pulse', 'flicker',
        'spin', 'anim_speed', 'pulse_speed', 'flicker_speed',
        'noise_speed', 'bolt_speed', 'grad_noise_speed', 'xalpha',
        'soft', 'shaded', 'puno', 'falloff', 'ring_inner', 'blend',
        'depth_mode', 'glow_own_color'),
    # R228: the cartoon master's shadow mode (the Era menu is a preset
    # applicator: it writes the sockets, which serialize by themselves)
    'HALCYON_CartoonNode': ('shadow_mode', 'rim_blend',
                            # R238: the cel's light and the airbrush
                            'light_source', 'rim_mode', 'rim_side',
                            'smooth_shape', 'airbrush_side',
                            # R241: the hair pass's wave shape
                            'hair_shine_shape'),
    'HALCYON_ShaderNode': ('model', 'toon_steps', 'wire_size',
                           'fresnel_blend', 'rim_blend', 'matcap_mode',
                           'faceted'),
    # R252: the Console Emulation Shader -- every machine's type and
    # option menus, the shared rate / light-limit / toon-steps props
    # (core/console.ENUM_PROPS + SCALAR_PROPS, named here verbatim so the
    # audit test reads a literal)
    'HALCYON_ConsoleShaderNode': (
        'console', 'gc_type', 'gc_diffuse_fn', 'gc_attn_fn',
        'gc_material_src', 'm2_type', 'm2_specular', 'm3_type',
        'm3_specular', 'ds_type', 'ds_table', 'ps1_type', 'ps2_type',
        'psp_type', 'sat_type', 'n64_type', 's22_type', 'dc_type',
        'pc_type', 'pc_texture_op', 'pcx_base', 'md_type', 'sfx_type',
        'jag_type', 'tdo_type', 'rw_type', 'rw_platform', 'rw_specular',
        'rw_matfx', 'rw_dual_blend', 'rate', 'light_limit', 'm3_sun_clamp',
        'm3_alpha_steps', 'pc_local_viewer', 'pc_color_vertex',
        'luma_gamma', 'toon_steps'),
    'HALCYON_BIMaterialNode': (
        'diff_shader', 'spec_shader', 'shadeless',
        # the BI panel round: sorted by panel
        'use_cubic', 'use_tangent_v',
        'use_transparency', 'transp_mode',
        'use_mirror',
        'use_ramp_dif', 'ramp_dif_input', 'ramp_dif_blend',
        'ramp_dif_factor',
        'use_ramp_spec', 'ramp_spec_input', 'ramp_spec_blend',
        'ramp_spec_factor',
        'use_mist', 'vcol_paint', 'vcol_light',
        'light_group', 'light_group_exclusive',
        'shadow_receive', 'shadow_cast', 'shadow_cast_only',
        'shadow_only',
        # R164: terminator fix + object colour
        'sbias', 'raybias', 'use_obcolor',
        # R162: the Subsurface Scattering panel
        'sss_enable', 'sss_scale', 'sss_radius', 'sss_color',
        'sss_ior', 'sss_error', 'sss_colfac', 'sss_texfac',
        'sss_front', 'sss_back'),
    'HALCYON_RampNode': ('space', 'stops', 'positions', 'easing'),
    'HALCYON_BlurNode': ('taps',),
    'ShaderNodeTexGabor': ('gabor_type',),
    # R253 (review): NOT source_text. This table copies properties
    # verbatim, and the node's inline source is only one of its two
    # sources; _node_props ships the RESOLVED one under that key
    'HALCYON_CodeNode': ('language', 'as_surface'),
    # the retro utilities. Dither's pattern and Depth Cue's falloff were
    # MISSING from this table from the day those nodes shipped: the
    # evaluator read the prop, the exporter never copied it, and both
    # dropdowns silently rendered as their defaults. A test now walks the
    # DISPATCH handlers' _prop reads against this table so a node cannot
    # ship half-wired again.
    'HALCYON_DitherNode': ('pattern',),
    'HALCYON_NormalMapNode': ('space', 'map_type'),
    'HALCYON_NormalMixNode': ('mode',),
    # R203 field find: the Iridescent node shipped WITHOUT this entry,
    # so its Type never reached the renderer -- every mode rendered as
    # Rainbow Sweep, which also deadened Tint (Pearl's) and Noise
    # Scale (Oil's). A guard test now audits every node's annotations
    # against this table so the class of bug is closed, not the case
    'HALCYON_IridescentNode': ('mode',),
    'HALCYON_SmoothStepNode': ('interp',),
    'HALCYON_ChannelShuffleNode': ('out_r', 'out_g', 'out_b', 'out_a'),
    'HALCYON_WaveNode': ('wave',),
    'HALCYON_BIInfluenceNode': ('blend', 'tex_rgb', 'rgbtoint',
                                'negative', 'alphamix', 'calc_alpha',
                                'neg_alpha'),
    'HALCYON_BIRGBBlendNode': ('blend', 'tex_rgb', 'rgbtoint',
                               'negative', 'alphamix', 'map_alpha',
                               'calc_alpha', 'neg_alpha'),
    'HALCYON_DepthCueNode': ('mode',),
    'HALCYON_ScrollNode': ('animate', 'fps'),
    'HALCYON_ScanlinesNode': ('animate',),
    'HALCYON_PaletteNode': ('palette',),
    'HALCYON_ColorCycleNode': ('animate',),
    'HALCYON_FlipbookNode': ('animate',),
    'HALCYON_UVWaveNode': ('animate',),
    # R253: the pointer-carrying mapping nodes (the image key rides the
    # generic `node.image` hook; the object's matrix the hook below)
    'HALCYON_TriPlanarTextureNode': ('interpolation', 'extension'),
    'HALCYON_ObjectMapNode': ('mode',),
}

try:
    from .nodes.pattern_nodes import NODE_PROPS as _PATTERN_PROPS
    NODE_PROPS.update(_PATTERN_PROPS)
    from .nodes.shader_nodes import FAMILY_NODE_PROPS as _FAM_PROPS
    NODE_PROPS.update(_FAM_PROPS)
except Exception:                                               # noqa: BLE001
    pass

try:
    from .nodes.bitex_node import BI_NODE_PROPS as _BI_PROPS
    NODE_PROPS['HALCYON_BITextureNode'] = _BI_PROPS
except Exception:                                               # noqa: BLE001
    pass

try:
    # R242: the 3DS Max shelf's menus travel with their nodes
    from .nodes.max_nodes import NODE_PROPS as _MAX_PROPS
    NODE_PROPS.update(_MAX_PROPS)
except Exception:                                               # noqa: BLE001
    pass

RAMP_NODES = {'ShaderNodeValToRGB'}
CURVE_NODES = {'ShaderNodeRGBCurve': 4, 'ShaderNodeFloatCurve': 1,
               'ShaderNodeVectorCurve': 3}
VALUE_NODES = {'ShaderNodeRGB', 'ShaderNodeValue', 'ShaderNodeNormal'}


def _node_props(node, images, programs, warnings, key=None):
    """One node's shipped properties. `key` is the node's graph id
    (`node_id`): what a Coded Shader's compiled program is filed under.
    Left out, it is the node's bare name -- right for a node of the
    material's own tree and for nothing below it."""
    if key is None:
        key = node_id(node.name)
    props = {}
    for name in NODE_PROPS.get(node.bl_idname, ()):
        if hasattr(node, name):
            v = getattr(node, name)
            try:
                if hasattr(v, '__len__') and not isinstance(v, str):
                    v = [float(x) for x in v]
            except TypeError:
                pass
            props[name] = v

    if node.bl_idname == 'HALCYON_BITextureNode':
        if '__bitex_tables__' not in images:
            from .core.bitex_tables import table_pixels
            images['__bitex_tables__'] = ImageBuffer(
                name='__bitex_tables__', pixels=table_pixels(),
                colorspace='Non-Color')
        stops = getattr(node, 'stops', None)
        if stops is not None and len(stops):
            props['coba'] = [(float(s.position), float(s.color[0]),
                              float(s.color[1]), float(s.color[2]),
                              float(s.color[3])) for s in stops]

    if node.bl_idname == 'HALCYON_BIMaterialNode':
        # the ramps' stops, position-sorted as colorband_eval expects,
        # and the ipo enum mapped to do_colorband's integer
        ipo_map = {'LINEAR': 0, 'EASE': 1, 'B_SPLINE': 2,
                   'CARDINAL': 3, 'CONSTANT': 4}
        for prefix, which, attr in (('ramp_dif', 'dif', 'dif_stops'),
                                    ('ramp_spec', 'spec', 'spec_stops')):
            stops = None
            if hasattr(node, 'ramp_stops'):
                # the gradient widget, when the artist has one, IS the
                # band; the collection is the fallback
                try:
                    stops = node.ramp_stops(which)
                except Exception:                               # noqa: BLE001
                    stops = None
            if not stops:
                coll = getattr(node, attr, None)
                if coll is not None and len(coll):
                    stops = sorted(
                        (float(s.position), float(s.color[0]),
                         float(s.color[1]), float(s.color[2]),
                         float(s.color[3])) for s in coll)
            if stops:
                props[f'{prefix}_stops'] = [tuple(s) for s in stops]
            if hasattr(node, 'ramp_ipo'):
                try:
                    props[f'{prefix}_ipo'] = int(node.ramp_ipo(which))
                    continue
                except Exception:                               # noqa: BLE001
                    pass
            props[f'{prefix}_ipo'] = ipo_map.get(
                str(getattr(node, f'{prefix}_ipo', 'LINEAR')), 0)
        # the Light Group resolved to lamp names NOW, in bpy's world:
        # the engine never sees collections, only the name list
        gname = str(getattr(node, 'light_group', '') or '')
        if gname:
            # R254: this module has no module-level bpy, so the lookup
            # below raised NameError, the guard swallowed it, and EVERY
            # Light Group resolved to no lamps in Blender. The core reads
            # an empty list as no group at all: the material took every
            # lamp while the warning blamed the collection
            try:
                import bpy
                coll = bpy.data.collections.get(gname)
            except Exception:                                   # noqa: BLE001
                coll = None
            names = []
            if coll is not None:
                for ob in coll.all_objects:
                    if getattr(ob, 'type', '') == 'LIGHT':
                        names.append(ob.name)
            props['light_group_lights'] = sorted(names)
            if not names:
                warnings.append(
                    f"BI Material light group '{gname}': no lamps "
                    "found (missing collection or no lights in it) -- "
                    "the material will receive NO direct light")

    img = getattr(node, 'image', None)
    if img is not None:
        key = img.name_full
        if key not in images:
            px = compat.image_pixels(img)
            if px is not None:
                cs = 'Non-Color'
                try:
                    cs = img.colorspace_settings.name
                except Exception:                               # noqa: BLE001
                    pass
                images[key] = ImageBuffer(name=key, pixels=px, colorspace=cs)
        props['image'] = key if key in images else None

    if node.bl_idname in RAMP_NODES and hasattr(node, 'color_ramp'):
        props['lut'] = compat.sample_ramp(node.color_ramp).tolist()

    n_curves = CURVE_NODES.get(node.bl_idname)
    if n_curves and hasattr(node, 'mapping'):
        cols = []
        for i in range(min(n_curves, len(node.mapping.curves))):
            cols.append(compat.sample_curve(node.mapping, i))
        if node.bl_idname == 'ShaderNodeRGBCurve' and len(cols) == 4:
            lut = np.stack([cols[3], cols[0], cols[1], cols[2]], axis=1)
        elif len(cols) == 1:
            lut = cols[0]
        else:
            lut = np.stack(cols, axis=1)
        props['lut'] = np.asarray(lut, np.float32).tolist()
        if node.bl_idname == 'ShaderNodeVectorCurve':
            props['range_min'] = [node.mapping.clip_min_x] * 3
            props['range_max'] = [node.mapping.clip_max_x] * 3

    if node.bl_idname in VALUE_NODES:
        outs = list(node.outputs)
        if outs and hasattr(outs[0], 'default_value'):
            props['value'] = socket_default(outs[0])
        if node.bl_idname == 'ShaderNodeNormal':
            props['direction'] = socket_default(outs[0]) if outs else [0, 0, 1]

    if node.bl_idname == 'HALCYON_CodeNode':
        prog, err, src = _compile_node(node)
        # R253 (review): the graph carries the source the program was
        # compiled FROM -- the assigned Text when there is one, the inline
        # source_text when there is none (shaders.compiler.node_source) --
        # and this is the only line that writes the key. The GPU emitter
        # inlines props.source_text as GLSL; it used to arrive as a verbatim
        # copy of the inline property, so a node with a Text assigned ran
        # the Text on the CPU and the starter shader in the deferred pass.
        # Riding the graph also puts the Text's contents in the GPU plan's
        # signature (gpu/shade._mat_sig hashes the graph, not the programs):
        # an edit in the Text Editor re-plans instead of hitting the cache
        props['source_text'] = src
        # R253 (review): filed under the node's GRAPH ID, not its name. One
        # `programs` dict serves the material's tree and every group tree
        # under it, and a name is unique per tree only: the material's
        # "Coded Shader" and a group's "Coded Shader" (the default name,
        # twice) left ONE program, the last compiled, and the other node
        # ran it under its own sockets. The id is the node's path
        # (`node_id`), which is what the evaluator and the emitter look a
        # program up by; the warning names the node the same way, so two
        # same-named nodes that fail to compile can be told apart
        if prog is not None:
            programs[key] = prog
        elif err:
            warnings.append(f"{key}: {err}")

    if node.bl_idname == 'HALCYON_ObjectMapNode':
        # R253: the picked object's frame travels with the material
        props.update(object_map_props(node, warnings))
    return props


def _lit8(x):
    """R253: a baked scalar as BOTH devices read it -- rounded through
    the 8-significant-digit decimal gpu/emit prints as the GLSL
    literal (nodeeval._lit8 does the same before its float32 cast)."""
    return float(f'{float(x):.8g}')


def _socket_value(node, name, default):
    """(default_value, is_linked) of an input socket by name, or
    (default, False) when the node has no such socket."""
    for sock in getattr(node, 'inputs', ()) or ():
        if getattr(sock, 'name', '') != name:
            continue
        linked = bool(getattr(sock, 'is_linked', False))
        try:
            return float(getattr(sock, 'default_value', default)), linked
        except (TypeError, ValueError):
            return float(default), linked
    return float(default), False


def object_map_props(node, warnings):
    """R253: the Object Projection node's baked frame. `object_inv` is
    rows 0..2 of the picked object's inverse matrix_world (the
    object_matrices() convention of core/render.py, scale included),
    twelve floats; `proj_mode` the AUTO mode resolved from the object's
    type (spot lamp / perspective camera -> PERSPECTIVE, sun lamp /
    orthographic camera -> ORTHO, anything else -> FRAME); `proj_tan`
    the lens half-angle's tangent (a spot's spot_size / 2, a camera's
    sensor over twice the lens -- sensor_fit VERTICAL reads
    sensor_height) and `proj_half` the parallel window's half-width (an
    ortho camera's ortho_scale / 2), each written whenever one number
    can be resolved -- the object's own lens first, else the node's
    Angle / Ortho Size socket when it is not linked (a linked socket is
    read per lane at shading time: the CPU computes it, the GPU refuses
    the Angle by name). No object picked: the identity, with a
    warning."""
    out = {}
    ob = getattr(node, 'object', None)
    label = getattr(node, 'name', 'Object Projection')
    if ob is None:
        warnings.append(f"{label}: no object picked; world space")
        inv = np.eye(4, dtype=np.float32)
        kind, sub = '', ''
    else:
        try:
            mw = np.asarray(ob.matrix_world, np.float32).reshape(4, 4)
            inv = np.linalg.inv(mw)
        except Exception:                                       # noqa: BLE001
            warnings.append(f"{label}: '{getattr(ob, 'name', '?')}' has "
                            "no usable matrix; world space")
            inv = np.eye(4, dtype=np.float32)
        kind = str(getattr(ob, 'type', '') or '')
        sub = str(getattr(getattr(ob, 'data', None), 'type', '') or '')
    out['object_inv'] = [_lit8(x) for x in inv[:3, :].reshape(-1)]
    if kind == 'LIGHT':
        # R254: this material carries a LAMP's frame (and a spot's cone
        # below). The viewport's lights-only export shares the parked
        # materials, so it must stand down for a scene that holds one
        # (export_lights_into): the projection stayed at the old pose
        # while the lamp moved. Written for a lamp only -- every other
        # node's props are what they were
        out['object_is_light'] = True
    elif kind == 'CAMERA':
        # R255: ... and this one a CAMERA's. The viewport draws from the
        # view's own matrices, so a camera that moves (Lock Camera to
        # View, a fly-through, a dolly on a path) changes nothing in the
        # parked export -- unless a material carries the camera's frame,
        # which is what this says (engine._classify_updates)
        out['object_is_camera'] = True

    mode = str(getattr(node, 'mode', 'AUTO') or 'AUTO')
    data = getattr(ob, 'data', None)
    lens_tan = None
    lens_half = None
    if kind == 'LIGHT' and sub == 'SPOT':
        lens_tan = math.tan(float(getattr(data, 'spot_size', 0.785398)) * 0.5)
        auto = 'PERSPECTIVE'
    elif kind == 'LIGHT' and sub == 'SUN':
        auto = 'ORTHO'
    elif kind == 'CAMERA':
        if str(getattr(data, 'type', 'PERSP')) == 'ORTHO':
            lens_half = float(getattr(data, 'ortho_scale', 6.0)) * 0.5
            auto = 'ORTHO'
        else:
            fit = str(getattr(data, 'sensor_fit', 'AUTO'))
            sensor = float(getattr(data, 'sensor_height', 24.0)) \
                if fit == 'VERTICAL' else float(getattr(data, 'sensor_width', 36.0))
            lens = max(float(getattr(data, 'lens', 50.0)), 1e-6)
            lens_tan = sensor / (2.0 * lens)
            auto = 'PERSPECTIVE'
    else:
        auto = 'FRAME'
    out['proj_mode'] = auto if mode == 'AUTO' else mode

    ang, ang_linked = _socket_value(node, 'Angle', 45.0)
    size, size_linked = _socket_value(node, 'Ortho Size', 2.0)
    if lens_tan is not None:
        out['proj_tan'] = _lit8(lens_tan)
    elif not ang_linked:
        out['proj_tan'] = _lit8(math.tan(math.radians(ang) * 0.5))
    if lens_half is not None:
        out['proj_half'] = _lit8(lens_half)
    elif not size_linked:
        out['proj_half'] = _lit8(size * 0.5)
    return out


def _compile_node(node):
    """(program, error, source) of a Coded Shader node, by the one rule
    the node editor compiles by (shaders.compiler.compile_node -- the same
    call HALCYON_CodeNode.compile_source makes). R253 (review): this used
    to resolve the source itself, and differently -- an EMPTY assigned
    Text fell back to the inline source the editor never looked at."""
    return compile_node(node)


# ------------------------------------------------------------- tree flatten


#: an identifier carrying a suffix ('Shader_001', 'A_Color', 'Socket_3',
#: 'From_Min_FLOAT3', 'Color.001') is a DISAMBIGUATOR, not a name
_IDENT_DECORATED = re.compile(r'[._]')


def canonical_socket_name(sock):
    """The socket name Halcyon's evaluators and emitters key on.

    R226 field find ("the Blender default textures just make the
    volume vanish"): Blender 4/5 renamed many DISPLAY names -- the
    texture nodes' "Fac" outputs are "Factor" now, so are the Fresnel,
    Wireframe and Attribute factors and the Mix Shader's factor input
    -- while keeping each socket's IDENTIFIER, the Python-API-stable
    name, exactly as it was. Every Halcyon evaluator and GLSL emitter
    keys its outputs by the classic names, and the graph was
    serialized by display name: under 5.x a Noise Texture's Factor
    output resolved to NOTHING, read zero, and a volume fed by it
    vanished (a surface fed by it went black, a mix went to its
    second input). A plain identifier that differs from the display
    name IS the classic name: use it. A decorated identifier is a
    disambiguator ('Shader_001', the Mix node's 'A_Color', a group's
    'Socket_3'): those keep the display name, which the evaluators
    match by name OR identifier for inputs.
    """
    name = str(getattr(sock, 'name', '') or '')
    ident = str(getattr(sock, 'identifier', '') or '')
    if ident and ident != name and not _IDENT_DECORATED.search(ident):
        return ident
    return name


#: ID_SEP, what joins the steps of a group-internal node's path into its
#: graph id, is imported at the top of this file from core/nodeeval.py:
#: the core may not import this file, and `desugar_master_bump` writes the
#: one id that is not written here -- a node synthesized inside a group's
#: tree at render time (`nodeeval.synth_bump_id`)


def node_id(name, path=''):
    """A node's id in the serialized graph: its name behind `path`, the
    id of the group node whose tree it sits in plus ID_SEP ('' for a node
    of the material's own tree).

    R253 (review): Blender keeps node names unique PER TREE, and a
    material is several trees -- its own and one per node group, nested
    to any depth, each instanced any number of times. Everything that is
    filed per node across the whole material was filed under the bare
    name: the compiled Coded Shader programs (one dict handed down the
    group recursion) and the Bump pre-pass fields
    (`core/render._bump_height_fields`, keyed (material, node id)). Two
    nodes that shared a name across trees shared the entry. The id is
    the PATH instead -- 'Coded Shader' in the material, 'Group/Coded
    Shader' inside the group node 'Group', 'Group.001/Coded Shader'
    inside a second instance of the same group, 'Outer/Inner/Coded
    Shader' two levels down -- and it is written in ONE place, here, so
    the graph's node keys, its links, `group_output` and the `programs`
    keys cannot disagree.

    A name may itself contain the separator, so each step is escaped
    ('/' -> '\\/', '\\' -> '\\\\'): no two different paths spell one id
    -- a node NAMED 'Group/Coded Shader' beside a group node 'Group'
    holding a 'Coded Shader' included. A name with neither character is
    its own id, which is every name Blender hands out.
    """
    step = str(name).replace('\\', '\\\\').replace(ID_SEP, '\\' + ID_SEP)
    return path + step


def serialize_tree(tree, images, programs, warnings, output_type='OUTPUT_MATERIAL',
                   depth=0, path=''):
    """Flatten a node tree into plain dicts. Groups recurse, and every
    node below the top tree carries its path in its id (`node_id`)."""
    if tree is None or depth > 12:
        return None
    nodes = {}
    output_id = None
    group_output_id = None

    for node in tree.nodes:
        nid = node_id(node.name, path)
        idname = node.bl_idname
        if idname == 'NodeFrame':
            continue
        if getattr(node, 'mute', False):
            idname = 'NodeMuted'
        entry = {
            'id': nid,
            'bl_idname': idname,
            'props': _node_props(node, images, programs, warnings, nid)
            if idname != 'NodeMuted' else {},
            'inputs': [],
            'outputs': [],
        }
        for sock in node.inputs:
            link = None
            if sock.is_linked and sock.links:
                lk = sock.links[0]
                from_node = lk.from_node
                try:
                    oi = list(from_node.outputs).index(lk.from_socket)
                except ValueError:
                    oi = 0
                link = [node_id(from_node.name, path), oi]
            entry['inputs'].append({
                'name': canonical_socket_name(sock),
                'label': sock.name,
                'identifier': getattr(sock, 'identifier', sock.name),
                'type': socket_kind(sock),
                'default': socket_default(sock),
                'link': link,
                'uniform': getattr(sock, 'halcyon_uniform', None),
                'is_image': getattr(sock, 'halcyon_is_image', False),
                'image': getattr(sock, 'halcyon_image_key', None),
            })
        for sock in node.outputs:
            entry['outputs'].append({
                'name': canonical_socket_name(sock),
                'label': sock.name,
                'identifier': getattr(sock, 'identifier', sock.name),
                'type': socket_kind(sock),
                'key': getattr(sock, 'halcyon_key', None),
            })

        if idname == 'ShaderNodeGroup' and getattr(node, 'node_tree', None):
            sub = serialize_tree(node.node_tree, images, programs, warnings,
                                 output_type=None, depth=depth + 1,
                                 path=nid + ID_SEP)
            entry['group'] = sub

        if idname == 'NodeGroupOutput' and getattr(node, 'is_active_output', True):
            group_output_id = nid
        if idname in ('ShaderNodeOutputMaterial', 'ShaderNodeOutputWorld',
                      'ShaderNodeOutputLight'):
            if output_id is None or getattr(node, 'is_active_output', False):
                output_id = nid
        nodes[nid] = entry

    return {'nodes': nodes, 'output': output_id, 'group_output': group_output_id}


# ---------------------------------------------------------------- materials


def export_material(mat, images, warnings):
    m = Material(name=mat.name if mat else 'Default')
    if mat is None:
        return m
    hs = getattr(mat, 'halcyon', None)
    if hs is not None and hs.use_override:
        m.use_override = True
        m.model = hs.model
        m.diffuse = tuple(hs.diffuse)
        m.diffuse_level = hs.diffuse_level
        m.specular = tuple(hs.specular)
        m.specular_level = hs.specular_level
        m.glossiness = hs.glossiness
        m.ambient_level = hs.ambient_level
        m.emission = tuple(hs.emission)
        m.emission_level = hs.emission_level
        m.opacity = hs.opacity
        m.ior = hs.ior
        m.roughness = hs.roughness
        m.anisotropy = hs.anisotropy
        m.aniso_rotation = hs.aniso_rotation
        m.metallic = hs.metallic
        m.reflect_level = hs.reflect_level
        m.two_sided = hs.two_sided
        m.shadeless = hs.shadeless
        m.wire = hs.wire
    else:
        try:
            m.diffuse = tuple(mat.diffuse_color[:3])
            m.metallic = float(mat.metallic)
            m.roughness = float(mat.roughness)
            m.specular_level = float(getattr(mat, 'specular_intensity', 0.5))
        except Exception:                                       # noqa: BLE001
            pass
    if hs is not None:
        # outside the override branch on purpose: a material shaded as
        # Wireframe by its *node* never went through that branch, so its wire
        # width was stuck at the dataclass default with no way to change it
        m.wire_size = hs.wire_size
        # R219: the SURFACE FLAGS ride with every material, node-shaded or
        # overridden. They lived inside the override branch above, so a
        # NODE material -- which is what every fur pelt wears -- exported
        # with the dataclass defaults no matter what the panel said:
        # cast_shadow stayed True and sixteen stacked shells blanketed
        # their own lower layers and the body in cast shadow ("the lower
        # layers of the pelt are black, and the original model is very
        # dark"), and alpha_mode stayed BLEND so the R211 punch-through
        # never rode the z-pass in the field. These are flags about how
        # the surface meets the frame, not shading parameters -- the
        # override toggle was never meant to gate them.
        m.cast_shadow = hs.cast_shadow
        m.receive_shadow = hs.receive_shadow
        # R251 C134: the gel of the Tron printer's backlit matte
        m.glow_gel = tuple(float(c) for c in
                           getattr(hs, 'glow_gel', (0.0, 0.0, 0.0)))
        # R251 C020/C036: the material's triangles as an authored volume
        m.volume_role = str(getattr(hs, 'volume_role', 'NONE'))
        m.polygon_id = int(getattr(hs, 'polygon_id', 0))
        m.shadow_alpha = int(getattr(hs, 'shadow_alpha', 16))
        m.alpha_mode = str(getattr(hs, 'alpha_mode', 'BLEND'))
        m.alpha_clip = float(getattr(hs, 'alpha_clip', 0.5))
        # R251: the per-material blend equation rides the same road
        m.blend_mode = str(getattr(hs, 'blend_mode', 'INHERIT') or 'INHERIT')
        # R251 C126: Blender 2.4x's Zoffs / ZInvert
        m.z_offset = float(getattr(hs, 'z_offset', 0.0))
        m.z_invert = bool(getattr(hs, 'z_invert', False))
        # R251 C095: Max's Thin Wall Refraction Thickness Offset
        m.thin_wall_offset = float(getattr(hs, 'thin_wall_offset', 0.5))
        # R251 C101: Imagine's Fog Length
        m.fog_length = float(getattr(hs, 'fog_length', 1.0))
        # R220: per-material ink rides the same unconditional road
        m.ink_mode = str(getattr(hs, 'ink_mode', 'INHERIT') or 'INHERIT')
        m.ink_use_color = bool(getattr(hs, 'ink_use_color', False))
        m.ink_color = tuple(getattr(hs, 'ink_color', (0.0, 0.0, 0.0)))
        m.ink_width = int(getattr(hs, 'ink_width', 0))
        # R239: the Guilty Gear vertex-colour line control
        m.ink_vc = str(getattr(hs, 'ink_vc', 'OFF') or 'OFF')
        # R233: the cel or the painting
        m.paint_mode = str(getattr(hs, 'paint_mode', 'CEL') or 'CEL')
    # R253: the Halo node wins; the panel kit is the DEPRECATED fallback
    # for a material that still carries hs.halo without a node (a legacy
    # import or a failed migration), so old files render bit for bit
    _hn = halo_node_of(mat)
    if _hn is not None:
        m.halo = _halo_spec_from_node(_hn, mat, images, warnings)
    elif hs is not None and getattr(hs, 'halo', False):
        m.halo = _halo_spec_from_panel(hs, mat, images)
    if compat.uses_nodes(mat) and mat.node_tree and \
            not (hs is not None and hs.use_override):
        # a material with Override on shades from the panel's own fields --
        # THE WHOLE PANEL, not just the model. Serialising the tree anyway
        # meant the graph won every field except `model` and the Material
        # tab's sliders moved nothing: the "tab that doesn't do anything".
        # With the graph withheld, the core's graphless-constants path
        # shades from exactly the values the panel shows, on both devices,
        # and alpha falls to the override's own Opacity above.
        m.programs = {}
        m.graph = serialize_tree(mat.node_tree, images, m.programs, warnings)
    # R208: a material marked Hair Geometry (the fur-shell material, or
    # any custom hair mesh) shades with the strand convention -- the
    # colour layer carries intercept/random/length/thickness and Hair
    # Info reads it. The flag rides the graph so both devices see it.
    if hs is not None and getattr(hs, 'strand', False):
        m.strand = True
        if m.graph:
            m.graph['strand'] = True
    m.alpha_why = _alpha_reason(mat, m)
    m.has_alpha = m.alpha_why is not None
    return m


#: nodes whose presence in a tree IS alpha, whatever the sockets say
_ALPHA_NODES = {'ShaderNodeBsdfTransparent': 'a Transparent BSDF node',
                'ShaderNodeBsdfGlass': 'a Glass BSDF node',
                'ShaderNodeBsdfRefraction': 'a Refraction BSDF node',
                'ShaderNodeHoldout': 'a Holdout node'}


def _alpha_reason(mat, m):
    """Why this material needs the see-through pass -- or None.

    The rule that matters here: a blend MODE is a policy for handling
    alpha, not evidence that any alpha exists. This function used to
    return True for any `blend_method` other than OPAQUE, and the field
    found what that costs. A Sonic model imported from a game format
    arrived with all 25 of its materials carrying a non-opaque blend
    mode -- as importers routinely set -- so every one of its 1209
    triangles was classified see-through, the depth-buffered pass got
    NOTHING, and a solid character was rendered as a stack of A-buffer
    layers with culling off and no depth writes. Under Sorted Blend
    that is polygon-centroid ordering, which shows exactly the classic
    sorting errors: wedges of one surface punching through another.
    It read as broken depth for three rounds.

    So alpha must be USED, not merely permitted: an opacity below one,
    a transparent/glass/refraction/holdout node, or an Alpha socket
    that is linked or set below one. A material with none of those is
    opaque whatever its blend mode says -- and blending it would have
    blended with alpha 1.0 anyway, so nothing is lost by putting it
    back where hidden-surface removal happens.

    `blend_method` is deliberately not consulted. Halcyon's own alpha
    lives on the master shader's sockets and is independent of EEVEE's
    blend mode (the add-on's Glass template sets Opacity 0.12 with the
    blend mode untouched), so reading the mode in either direction
    would misclassify the engine's own presets.
    """
    if m.opacity < 0.999:
        return f'Opacity {float(m.opacity):.3f}'
    if not m.graph:
        return None
    for node in m.graph['nodes'].values():
        idn = node['bl_idname']
        if idn in _ALPHA_NODES:
            return _ALPHA_NODES[idn] + ' in its tree'
        if idn == 'ShaderNodeBsdfPrincipled':
            for s in node['inputs']:
                if s['name'] != 'Alpha':
                    continue
                if s['link'] is not None:
                    return 'its Principled Alpha socket is linked'
                if s['default'] is not None and float(s['default']) < 0.999:
                    return f'Principled Alpha {float(s["default"]):.3f}'
        if idn == 'HALCYON_BIMaterialNode':
            # the BI node's transparency panel gates everything: OFF,
            # the material is opaque whatever Alpha says (n_bi_material
            # forces opacity 1), so the alpha predicate must agree or
            # the layer plan peels an opaque surface
            props = node.get('props', {})
            if props.get('shadow_only'):
                # the catcher's alpha IS the shadow, transparency
                # panel or no transparency panel (as BI had it)
                return 'it is a Shadows Only catcher'
            if props.get('shadow_cast_only'):
                # invisible to the camera = alpha 0 on the camera pass
                return 'it is Cast Only (camera-invisible)'
            if not props.get('use_transparency'):
                continue
            for s in node['inputs']:
                sname = s.get('identifier') or s['name']
                if sname == 'Transp Fresnel':
                    if s['link'] is not None:
                        return 'its Transparency Fresnel is linked'
                    if s['default'] is not None and \
                            abs(float(s['default'])) > 0.0:
                        return ('its Transparency Fresnel '
                                f'{float(s["default"]):.3f} makes alpha '
                                'view-dependent')
                if sname != 'Opacity' and s['name'] != 'Alpha':
                    continue
                if s['link'] is not None:
                    return f'its {s["name"]} socket is linked'
                if s['default'] is not None and float(s['default']) < 0.999:
                    return f'{s["name"]} {float(s["default"]):.3f}'
            continue
        if idn in ('HALCYON_MaxStandardNode', 'HALCYON_MaxRaytraceNode'):
            # R243: Max's materials -- Opacity is a percentage, Falloff
            # fades it by the view angle, Raytrace's Transparency colour
            # is its see-through amount
            for s in node['inputs']:
                sname = s.get('identifier') or s['name']
                if sname == 'Max Opacity':
                    if s['link'] is not None:
                        return 'its Opacity socket is linked'
                    if s['default'] is not None and float(s['default']) < 99.9:
                        return f'Opacity {float(s["default"]):.1f} percent'
                elif sname == 'Max Falloff Amount':
                    if s['link'] is not None or (
                            s['default'] is not None and float(s['default']) > 0.0):
                        return 'its Opacity Falloff fades the surface'
                elif sname == 'Max Transparency':
                    if s['link'] is not None:
                        return 'its Transparency socket is linked'
                    d = s['default']
                    if d is not None and max(float(v) for v in list(d)[:3]) > 1e-3:
                        return 'Raytrace Transparency above black'
            continue
        if idn == 'HALCYON_ShaderNode':
            # the master shader's own alpha lives on its sockets, and the
            # add-on's templates put it there (Glass: Opacity 0.12) with
            # use_override off -- so m.opacity never sees it. Without this
            # check the engine's own glass presets exported as OPAQUE and
            # skipped the transparent pass entirely. Edge Opacity below
            # 1.0 is see-through at the silhouette even when Opacity is
            # 1.0, so it counts the same way.
            for s in node['inputs']:
                sname = s.get('identifier') or s['name']
                if sname not in ('Opacity', 'Edge Opacity') and \
                        s['name'] not in ('Opacity', 'Edge Opacity'):
                    continue
                if s['link'] is not None:
                    return f'its {s["name"]} socket is linked'
                if s['default'] is not None and float(s['default']) < 0.999:
                    return f'{s["name"]} {float(s["default"]):.3f}'
        if idn in ('HALCYON_AnimeShaderNode', 'HALCYON_CartoonNode',
                   'HALCYON_ConsoleShaderNode'):
            # R253: the cel masters and the console carry their alpha on
            # the same Opacity socket (the console its Edge Opacity too)
            # and were classified opaque whatever it said -- a converted
            # semi-transparent Principled is the first thing that reaches
            # here. Neutral at the nodes' default Opacity 1.0 unlinked.
            names = ('Opacity', 'Edge Opacity') \
                if idn == 'HALCYON_ConsoleShaderNode' else ('Opacity',)
            if idn == 'HALCYON_ConsoleShaderNode':
                # R253 (review): a TYPE can pin the opacity below 1 with
                # the socket hidden at 1.0 (the Saturn mesh)
                pinned = _console.pinned_alpha_reason(m.graph)
                if pinned:
                    return pinned
            for s in node['inputs']:
                sname = s.get('identifier') or s['name']
                if sname not in names and s['name'] not in names:
                    continue
                if s['link'] is not None:
                    return f'its {s["name"]} socket is linked'
                if s['default'] is not None and float(s['default']) < 0.999:
                    return f'{s["name"]} {float(s["default"]):.3f}'
    return None


def _tree_has_alpha(mat, m):
    return _alpha_reason(mat, m) is not None


# -------------------------------------------------------------------- mesh


def _check_fur_strand_health(ob, me, data, warnings):
    """R216: "The shells are still black." Say WHY, at export, by name.

    A pelt built by 1.55.0..1.57.x carries a corrupt mesh in the .blend
    -- the fast-path builder zeroed the strand colour layer, and a mesh
    is DATA: upgrading the add-on does not heal what is already built.
    At intercept 0 every shell passes its alpha test and wears the root
    colour, which is exactly a dense black pelt. This check reads the
    pelt the renderer is about to wear and names the failure in the
    console, so a field paste pins the cause in one line:
    - the strand layer is MISSING (never built / stripped),
    - the strand layer is SHADOWED (another colour attribute sits at
      index 0, so the export reads the wrong layer as strand data), or
    - the strand layer reads ALL ZEROS (the pre-1.58 corrupt build).
    The cure for all three is the same and is printed with the warning:
    Rebuild From Source on 1.58+, which builds via from_pydata and
    verifies the layer by reading it back.
    """
    try:
        if not getattr(getattr(ob, 'halcyon_fur', None), 'is_fur', False):
            return
        if not isinstance(data, dict):
            return
        layers = compat.color_layers(me)
        names = [str(getattr(a, 'name', '') or '') for a in layers]
        why = None
        if 'HalcyonFur' not in names:
            why = ("its strand colour layer 'HalcyonFur' is MISSING from "
                   "the mesh")
        elif names[0] != 'HalcyonFur':
            why = (f"its strand colour layer is SHADOWED -- "
                   f"'{names[0]}' sits first and the export reads that "
                   f"as strand data")
        else:
            cols = data.get('colors')
            if cols is not None and cols.size and \
                    float(np.abs(np.asarray(cols)[:, :3]).max()) < 1e-6:
                why = ('its strand colour layer reads ALL ZEROS -- the '
                       'corrupt pre-1.58 mesh build, still in the .blend')
        # R219: a pelt whose tuft material CASTS is its own eclipse --
        # sixteen stacked shells drop cast shadow on every layer beneath
        # them and on the body, and the field reads it as "the lower
        # layers of the pelt are black, and the original model is very
        # dark" no matter how strong the light. The builder turns the
        # flag off (the era's shell fur was never in a shadow map), but
        # a hand-made tuft material, or one edited back on, still can.
        try:
            for slot_mat in [s.material for s in
                             getattr(ob, 'material_slots', [])
                             if getattr(s, 'material', None) is not None]:
                mh = getattr(slot_mat, 'halcyon', None)
                if mh is not None and getattr(mh, 'strand', False) and \
                        getattr(mh, 'cast_shadow', True):
                    cmsg = (f"fur pelt '{getattr(ob, 'name', '?')}': its "
                            f"tuft material "
                            f"'{getattr(slot_mat, 'name', '?')}' has Cast "
                            f"Shadows ON, so the stacked shells blanket "
                            f"their own lower layers and the body in cast "
                            f"shadow -- a black pelt under any light. "
                            f"Untick Cast Shadows on that material, or "
                            f"press Rebuild From Source")
                    print(f'[Halcyon] {cmsg}')
                    warnings.append(cmsg)
                    break
        except Exception:                                       # noqa: BLE001
            pass
        if why is None:
            return
        msg = (f"fur pelt '{getattr(ob, 'name', '?')}': {why}. At "
               f"intercept 0 every shell passes its alpha test and "
               f"wears the root colour: a dense BLACK pelt. Select the "
               f"pelt and press Rebuild From Source (Object Properties "
               f"> Halcyon Fur), or nudge any fur dial, to re-grow it "
               f"verified")
        print(f'[Halcyon] {msg}')
        warnings.append(msg)
    except Exception:                                           # noqa: BLE001
        pass


def _mesh_arrays(me, matrix, mat_offset, obj_index):
    """Per-corner (split) vertex buffer for one evaluated mesh."""
    tris = compat.loop_triangles(me)
    n_tris = len(tris)
    if n_tris == 0:
        return None
    compat.ensure_normals(me)

    n_loops = len(me.loops)
    n_verts = len(me.vertices)

    co = np.empty(n_verts * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    # R253: the mesh's texture space, measured on the UNTRANSFORMED
    # vertices so Generated coordinates never scroll when the object
    # moves, turns or scales (Blender's BKE_mesh_texspace_calc: the
    # object-space bounding box; Cycles' mesh_texture_space reads the
    # manual Texture Space as loc - size .. loc + size). The getattr
    # guards fall back to the vertex box on an evaluated mesh that does
    # not expose the texspace RNA.
    g_lo = co.min(0).astype(np.float32)
    g_hi = co.max(0).astype(np.float32)
    try:
        if not getattr(me, 'use_auto_texspace', True):
            _tloc = np.asarray(tuple(me.texspace_location), np.float32)
            _tsize = np.asarray(tuple(me.texspace_size), np.float32)
            if _tloc.shape == (3,) and _tsize.shape == (3,):
                g_lo = (_tloc - _tsize).astype(np.float32)
                g_hi = (_tloc + _tsize).astype(np.float32)
    except Exception:                                           # noqa: BLE001
        pass
    gen_bounds = (g_lo, g_hi)

    lv = np.empty(n_loops, np.int32)
    me.loops.foreach_get('vertex_index', lv)

    nrm = compat.corner_normal_array(me, n_loops)
    if nrm is None:
        vn = np.empty(n_verts * 3, np.float32)
        me.vertices.foreach_get('normal', vn)
        nrm = vn.reshape(-1, 3)[lv]

    uvs = np.zeros((n_loops, 2), np.float32)
    uvs2 = None
    uv_names = []
    layers = list(compat.uv_layers(me))
    if len(layers):
        # the RENDER-ACTIVE layer is the primary -- BI's unnamed slots
        # sample it, and layer ORDER lied on the field's meshes (the
        # edit-active head layer sampled a white region of the fur map)
        prim = next((i for i, l in enumerate(layers)
                     if getattr(l, 'active_render', False)), 0)
        order = [layers[prim]] + [l for i, l in enumerate(layers)
                                  if i != prim]
        buf = np.empty(n_loops * 2, np.float32)
        order[0].data.foreach_get('uv', buf)
        uvs = buf.reshape(-1, 2)
        uv_names.append(str(getattr(order[0], 'name', '') or ''))
        if len(order) > 1:
            buf2 = np.empty(n_loops * 2, np.float32)
            order[1].data.foreach_get('uv', buf2)
            uvs2 = buf2.reshape(-1, 2)
            uv_names.append(str(getattr(order[1], 'name', '') or ''))

    cols = np.ones((n_loops, 4), np.float32)
    color_name = ''
    clayers = compat.color_layers(me)
    if len(clayers):
        try:
            lay = clayers[0]
            color_name = str(getattr(lay, 'name', '') or '')
            domain = getattr(lay, 'domain', 'CORNER')
            n_items = n_loops if domain == 'CORNER' else n_verts
            buf = np.empty(n_items * 4, np.float32)
            lay.data.foreach_get('color', buf)
            arr = buf.reshape(-1, 4)
            cols = arr if domain == 'CORNER' else arr[lv]
        except Exception:                                       # noqa: BLE001
            pass

    lt = np.empty(n_tris * 3, np.int32)
    tris.foreach_get('loops', lt)
    lt = lt.reshape(-1, 3)

    mat_idx = np.zeros(n_tris, np.int32)
    tris.foreach_get('material_index', mat_idx)

    smooth = np.zeros(n_tris, bool)
    try:
        poly_smooth = np.zeros(len(me.polygons), bool)
        me.polygons.foreach_get('use_smooth', poly_smooth)
        pidx = np.empty(n_tris, np.int32)
        tris.foreach_get('polygon_index', pidx)
        smooth = poly_smooth[pidx]
    except Exception:                                           # noqa: BLE001
        pass

    mw = np.asarray(matrix, np.float32)
    pos = co[lv] @ mw[:3, :3].T + mw[:3, 3]
    nmat = np.linalg.inv(mw[:3, :3]).T
    nn = nrm @ nmat.T
    ln = np.linalg.norm(nn, axis=1, keepdims=True)
    nn = nn / np.where(ln < 1e-12, 1.0, ln)

    fn = np.empty(n_tris * 3, np.float32)
    try:
        tris.foreach_get('normal', fn)
        fn = fn.reshape(-1, 3) @ nmat.T
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.where(ln < 1e-12, 1.0, ln)
    except Exception:                                           # noqa: BLE001
        e1 = pos[lt[:, 1]] - pos[lt[:, 0]]
        e2 = pos[lt[:, 2]] - pos[lt[:, 0]]
        fn = np.cross(e1, e2)
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.where(ln < 1e-12, 1.0, ln)

    # R220: the artist's marked edges (Sharp, creases, Freestyle edge
    # marks -- UV seams deliberately excluded, they mark unwrapping,
    # not looks), folded into a per-TRIANGLE bitmask: bit k set = the
    # edge opposite corner k is marked. The ink pass measures each
    # pixel's exact distance to its own triangle's marked slots, so
    # hidden-line removal is the z-buffer's own verdict and the mask
    # concatenates like any other per-tri array. A mesh with no marks
    # exports None and costs one boolean sweep.
    ink_mask = None
    try:
        ie = compat.edge_ink_arrays(me)
        if ie is not None:
            eidx, eflags = ie
            drawn = (eflags & (2 | 4 | 8)) != 0
            if drawn.any():
                eidx = eidx[drawn].astype(np.int64)
                stride = np.int64(max(n_verts, 1))
                key = np.minimum(eidx[:, 0], eidx[:, 1]) * stride \
                    + np.maximum(eidx[:, 0], eidx[:, 1])
                ov = lv[lt].astype(np.int64)          # (T,3) original ids

                def _pk(a, b):
                    return np.minimum(a, b) * stride + np.maximum(a, b)

                ink_mask = (
                    np.isin(_pk(ov[:, 1], ov[:, 2]), key).astype(np.uint8)
                    | (np.isin(_pk(ov[:, 2], ov[:, 0]), key)
                       .astype(np.uint8) << 1)
                    | (np.isin(_pk(ov[:, 0], ov[:, 1]), key)
                       .astype(np.uint8) << 2))
                if not ink_mask.any():
                    ink_mask = None
    except Exception:                                           # noqa: BLE001
        ink_mask = None

    return dict(verts=pos.astype(np.float32), normals=nn.astype(np.float32),
                uvs=uvs.astype(np.float32),
                uvs2=uvs2.astype(np.float32) if uvs2 is not None else None,
                uv_names=uv_names, color_name=color_name,
                colors=cols.astype(np.float32), tris=lt.astype(np.int32),
                mat_index=(mat_idx + mat_offset).astype(np.int32),
                obj_index=np.full(n_tris, obj_index, np.int32),
                face_normals=fn.astype(np.float32), smooth=smooth,
                ink_tri_mask=ink_mask,
                # R253: the object-space texture space (rides the mesh
                # cache's 'data' untouched; _concat ignores it)
                gen_bounds=gen_bounds)


# ------------------------------------------------------------------- lights

#: R254: the Distance at which Blender Internal's area form factor
#: (pow(stokes * dist^2 / A, gamma), energy / 4 pi) gives Blender's own
#: watts. Far from the lamp stokes = 2 A cos cos' / r^2, so the pixel is
#: albedo * P * D^2 cos cos' / (2 pi^2 r^2). Blender's Area lamp is a
#: one-sided Lambertian face of flux P, radiance P / (pi A) (EEVEE
#: shape_radiance_get; Cycles renders the same), which lights that
#: pixel albedo * P cos cos' / (pi^2 r^2) -- four times a Point lamp of
#: the same Power on its axis. The ratio D^2 / 2 is 1 at D = sqrt(2)
#: (and 312.5 at the Distance dial's factory 25)
AREA_WATTS_DISTANCE = math.sqrt(2.0)


def area_power_units(hs):
    """The power units an Area lamp's panel carries: 'WATTS' (Blender's)
    or 'BI' (Blender Internal: Power times Distance squared). A lamp
    without the property -- a test's fake settings, a panel older than
    the option -- is the lamp it always was, 'BI'."""
    return str(getattr(hs, 'area_power', 'BI') or 'BI')


def area_blender_watts(energy, distance, units):
    """What an Area lamp gives in Blender's watts: the Power itself
    under 'WATTS', Power * Distance^2 / 2 under 'BI' (Gamma 1; the
    panel prints it beside the Distance dial)."""
    if units == 'WATTS':
        return float(energy)
    d = max(float(distance), 1e-6)
    return float(energy) * d * d / 2.0


class _Columns:
    """The lengths of a lamp matrix's three columns (the object's scale
    along its axes), each taken ONCE: `cols(i)` is
    float(np.linalg.norm(mw[:3, i])), the very call every reader made.

    export_light and the helpers it calls asked for the same lengths up
    to six times per Area lamp and five per Spot -- the Size, the
    Blender Internal gain, the cone's scale and the slide's frame each
    took their own -- at 2.5 microseconds a call on the path that runs
    once per lamp per slider tick. One object per lamp, handed down; a
    helper called on its own builds its own."""
    __slots__ = ('mw', 'n')

    def __init__(self, mw):
        self.mw = mw
        self.n = [None, None, None]

    def __call__(self, i):
        v = self.n[i]
        if v is None:
            v = self.n[i] = float(np.linalg.norm(self.mw[:3, i]))
        return v


def _face_flipped(ax, ay, mw):
    """True when an Area lamp's face, wound by its two axes, looks along
    the lamp's +Z: dot(cross(area_x, area_y), Z) < 0, the mirrored lamp
    of _native_light_options.

    The cross product is np.cross's own float32 products and
    differences, taken by component -- np.cross on two 3-vectors is
    twenty microseconds of Python, half of what an Area lamp's export
    had come to cost -- and the dot is the same np.dot on the same
    operands, so the answer is the same on every machine."""
    f = np.float32
    a0, a1, a2 = f(ax[0]), f(ax[1]), f(ax[2])
    b0, b1, b2 = f(ay[0]), f(ay[1]), f(ay[2])
    c = np.array((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0),
                 np.float32)
    return float(np.dot(c, mw[:3, 2])) < 0.0


def bke_light_area(la, mw, cols=None):
    """Blender's BKE_light_area (blenkernel/intern/light.cc), the factor
    a lamp with Normalize OFF is multiplied by: an Area lamp's face
    (Size times the object's scale, pi / 4 of it for the round shapes),
    4 pi r^2 for a Point or Spot of Radius r (4 at Radius 0), and
    pi sin^2(angle / 2) for a Sun (1 at Angle 0). `cols` is the matrix's
    column lengths when the caller holds them (_Columns)."""
    kind = str(getattr(la, 'type', 'POINT'))
    if kind == 'AREA':
        cols = cols or _Columns(mw)
        shape = str(getattr(la, 'shape', 'SQUARE'))
        sx = float(getattr(la, 'size', 1.0))
        sy = float(getattr(la, 'size_y', sx)) \
            if shape in ('RECTANGLE', 'ELLIPSE') else sx
        a = (sx * cols(0)) * (sy * cols(1))
        return a * (math.pi / 4.0) if shape in ('DISK', 'ELLIPSE') else a
    if kind == 'SUN':
        h = float(getattr(la, 'angle', 0.0)) * 0.5
        return math.pi * math.sin(h) ** 2 if h > 0.0 else 1.0
    r = float(getattr(la, 'shadow_soft_size', 0.0))
    return 4.0 * math.pi * r * r if r > 0.0 else 4.0


def spot_scale_fold(lt, mw, cols=None):
    """R254: a Spot's OBJECT scale shapes its cone, as in Blender
    (eevee_light.cc: spot_size_inv = scale.z / scale.xy, the tangent to
    the axis divided by scale.x / scale.z across and scale.y / scale.z
    up). Unit and uniform scale return at once: the lamp it was.

    The wider of the two ratios, k, is FOLDED into the exported angles,
    so every reader of the cone on both roads (the cone laws, the
    shadow buffer, the beam, the slide, its focus blur) follows without
    knowing: the half-angle becomes atan(k tan(half)), and Blend is
    re-derived so the full-strength edge lands where Blender puts it
    (inner = acos(ci + (1 - ci) blend) in the scaled frame). The POV
    hotspot angle moves the same way. When the two ratios differ the
    cone is an ellipse: spot_scale carries what is left for the
    narrower axis (core/lights.scaled_cos and its GLSL twin). `cols` is
    the matrix's column lengths when the caller holds them (_Columns)."""
    cols = cols or _Columns(mw)
    nx, ny, nz = cols(0), cols(1), cols(2)
    if min(nx, ny, nz) <= 1e-12:
        return
    kx = nx / nz
    ky = ny / nz
    if abs(kx - 1.0) <= 1e-6 and abs(ky - 1.0) <= 1e-6:
        return
    k = max(kx, ky)
    lim = math.radians(89.9)
    half = min(float(lt.spot_size) * 0.5, lim)
    ci = math.cos(half)
    inner = math.acos(min(max(ci + (1.0 - ci) * float(lt.spot_blend),
                              -1.0), 1.0))
    half_k = min(math.atan(k * math.tan(half)), lim)
    inner_k = math.atan(k * math.tan(min(inner, lim)))
    co = math.cos(half_k)
    lt.spot_size = 2.0 * half_k
    lt.spot_blend = max((math.cos(inner_k) - co) / max(1.0 - co, 1e-12),
                        1e-3)
    hot = float(getattr(lt, 'hotspot', 0.0) or 0.0)
    if hot > 0.0:
        lt.hotspot = 2.0 * math.atan(k * math.tan(min(hot * 0.5, lim)))
    if abs(kx - ky) > 1e-6 * k:
        lt.spot_scale = (k / kx, k / ky)


def _native_light_options(ob, la, hs, lt, kind, mw, cols=None):
    """R254: Blender's OWN light options, with Blender's own meaning.

    Every statement is gated on the option being moved off its default,
    so a default lamp exports the fields it always did. Energy, colour,
    the cone angles and the two lobe switches already travel on both
    roads; only the elliptical cone needed a field (spot_scale). `cols`
    is the matrix's column lengths when the caller holds them."""
    # Exposure: BKE_light_power = energy * 2^exposure
    ex = float(getattr(la, 'exposure', 0.0) or 0.0)
    if ex != 0.0:
        lt.energy = lt.energy * (2.0 ** ex)
    # Temperature: BKE_light_color multiplies the colour (the Tint) by
    # the blackbody colour. Blender's own value is read, so no table
    if getattr(la, 'use_temperature', False):
        tc = getattr(la, 'temperature_color', None)
        if tc is not None:
            lt.color = tuple(float(c) * float(t)
                             for c, t in zip(lt.color[:3], tuple(tc)[:3]))
    # Normalize off: the lamp's power grows with its size
    if not getattr(la, 'normalize', True):
        lt.energy = lt.energy * bke_light_area(la, mw, cols)
    if kind == 'SPOT':
        spot_scale_fold(lt, mw, cols)
        # Blender's own Square survives its versioning of a 2.79 file
        # opened directly; it is Blender Internal's cone exactly
        if getattr(la, 'use_square', False):
            lt.spot_square = True
    if kind == 'AREA':
        # a lamp mirrored across ONE of its face axes (object scale -1
        # in X or in Y: half of a mirrored rig) winds its face the
        # other way, and the form factor of a face seen from behind is
        # zero -- the lamp lit nothing. Blender keeps the handedness
        # (eevee_light.cc Light::sync negates the Y axis), so the lamp
        # goes on shining along its -Z; an unmirrored lamp runs nothing
        if _face_flipped(lt.area_x, lt.area_y, mw):
            lt.area_y = tuple(-np.asarray(lt.area_y, np.float32))
    if kind == 'AREA' and hs is not None \
            and area_power_units(hs) == 'WATTS':
        # Power in Blender's watts: the form factor normalised at the
        # one Distance where it IS watts. The hidden Falloff menu and
        # the render's default no longer reach the lamp either (Custom
        # Range would cut its beam at that Distance): an Area lamp
        # never attenuates, on both roads.
        # Blender keeps the POWER under object scale (the face grows,
        # its radiance drops), and so does the lamp as exported: the
        # scale is folded into the Size above, and the form factor is
        # normalised by that true face
        lt.decay_end = AREA_WATTS_DISTANCE
        lt.decay = 'INVERSE_SQUARE'
    elif kind == 'AREA':
        # Blender Internal's units: the matrix scale was a GAIN of
        # scale_x * scale_y on the form factor ("the matrix size works
        # on energy"), and every older file was lit that way. With the
        # scale folded into the Size the face is the true one and the
        # shadow softens with it; the gain is put back here, so a
        # scaled lamp of an older file keeps its brightness
        cols = cols or _Columns(mw)
        nx, ny = cols(0), cols(1)
        if (abs(nx - 1.0) > 1e-5 or abs(ny - 1.0) > 1e-5) \
                and nx * ny > 1e-12:
            lt.energy = lt.energy * (nx * ny) ** float(lt.area_gamma)
    # Influence: Blender's Diffuse / Glossy factors at exactly 0 and
    # the lamp OBJECT's ray visibility (EEVEE multiplies each lobe by
    # both, eevee_light.cc Light::sync) are the lobe switched off
    if float(getattr(la, 'diffuse_factor', 1.0)) == 0.0 \
            or not getattr(ob, 'visible_diffuse', True):
        lt.affect_diffuse = False
    if float(getattr(la, 'specular_factor', 1.0)) == 0.0 \
            or not getattr(ob, 'visible_glossy', True):
        lt.affect_specular = False


def export_light(ob, matrix, unit_scale=1.0):
    la = ob.data
    hs = getattr(la, 'halcyon', None)
    mw = np.asarray(matrix, np.float32)
    pos = mw[:3, 3]
    direction = -mw[:3, 2]
    kind = {'POINT': 'POINT', 'SUN': 'SUN', 'SPOT': 'SPOT', 'AREA': 'AREA'}.get(
        la.type, 'POINT')
    # the matrix's column lengths, each taken once: an Area lamp and a
    # Spot read them several times over (a Point or a Sun only for the
    # slide's frame at the end, as it always did)
    cols = _Columns(mw) if kind in ('AREA', 'SPOT') else None
    lt = Light(type=kind, name=ob.name, position=tuple(pos),
               direction=tuple(direction), color=tuple(la.color[:3]),
               energy=float(la.energy),
               radius=float(getattr(la, 'shadow_soft_size', 0.0)))
    if kind == 'SUN':
        lt.energy = float(la.energy)
        lt.radius = float(getattr(la, 'angle', 0.0))
        if hs is not None and getattr(hs, 'hemi', False):
            # BI's Hemi rides a Sun since 2.8 removed the type; the
            # engine shades the wrap and skips shadows
            lt.type = 'HEMI'
            lt.shadow = 'NONE'
    if kind == 'SPOT':
        lt.spot_size = float(la.spot_size)
        lt.spot_blend = max(float(la.spot_blend), 1e-3)
    if kind == 'AREA':
        sx = float(getattr(la, 'size', 1.0))
        sy = float(getattr(la, 'size_y', sx)) if la.shape in ('RECTANGLE', 'ELLIPSE') \
            else sx
        lt.area_size = (sx, sy)
        lt.area_shape = la.shape
        lt.area_x = tuple(mw[:3, 0])
        lt.area_y = tuple(mw[:3, 1])
        # The object's scale multiplies the lamp's Size, as Blender
        # does it (EEVEE: area.size *= scale.xy): S in the viewport
        # makes the lamp BIGGER. The raw matrix columns used to carry
        # the scale into the lit contour alone -- the emitting area
        # the energy is divided by and the shadow rays' rectangle
        # still read the unscaled Size, so a lamp scaled x4 lit the
        # floor sixteen times brighter and its penumbra did not move.
        # An unscaled lamp takes the lines above untouched
        sxw, syw = cols(0), cols(1)
        if abs(sxw - 1.0) > 1e-5 or abs(syw - 1.0) > 1e-5:
            lt.area_size = (sx * sxw, sy * syw)
            lt.area_x = tuple(mw[:3, 0] / max(sxw, 1e-9))
            lt.area_y = tuple(mw[:3, 1] / max(syw, 1e-9))
        if hs is not None:
            lt.area_gamma = float(getattr(hs, 'area_gamma', 1.0) or 1.0)
    if hs is not None:
        lt.decay = hs.decay
        lt.decay_start = hs.decay_start
        lt.decay_end = hs.decay_end
        lt.decay_ld1 = getattr(hs, 'decay_ld1', 0.0)
        lt.decay_ld2 = getattr(hs, 'decay_ld2', 0.0)
        lt.bi_sphere = getattr(hs, 'bi_sphere', False)
        lt.gx_ref_brite = float(getattr(hs, 'gx_ref_brite', 0.5) or 0.5)
        lt.shadow = hs.shadow
        lt.shadow_map_size = hs.shadow_map_size
        lt.shadow_bias = hs.shadow_bias
        lt.shadow_map_depth = str(getattr(hs, 'shadow_map_depth', 'INHERIT'))
        lt.shadow_softness = hs.shadow_softness
        lt.shadow_samples = hs.shadow_samples
        lt.shadow_density = hs.shadow_density
        lt.shadow_color = tuple(hs.shadow_color)
        lt.negative = hs.negative
        lt.only_shadow = bool(getattr(hs, 'only_shadow', False))
        lt.diffuse_only = hs.diffuse_only
        lt.specular_only = hs.specular_only
        lt.ambient_only = hs.ambient_only
        lt.hotspot = hs.hotspot
        lt.spot_law = str(getattr(hs, 'spot_law', 'BLENDER') or 'BLENDER')
        lt.spot_exponent = float(getattr(hs, 'spot_exponent', 0.0) or 0.0)
        lt.screen_spot = bool(getattr(hs, 'screen_spot', False))
        lt.volumetric = hs.volumetric
        # R254: a lamp whose Volumetric the load-time sort of an older
        # file divided for its beam notes what the dial held, and its
        # Light Shafts keep reading that (None for every other lamp)
        from . import light_units
        lt.shaft_strength = light_units.shaft_strength(la)
        lt.volumetric_occlusion = getattr(hs, 'volumetric_occlusion', False)
        lt.flare = float(getattr(hs, 'flare', 0.0))
        lt.flare_scale = float(getattr(hs, 'flare_scale', 1.0))
        lt.flare_streaks = int(getattr(hs, 'flare_streaks', 6))
        lt.flare_rings = int(getattr(hs, 'flare_rings', 1))
        lt.flare_ghosts = int(getattr(hs, 'flare_ghosts', 6))
        lt.caustics = float(getattr(hs, 'caustics', 0.0))
        lt.caustics_scale = float(getattr(hs, 'caustics_scale', 4.0))
        lt.caustics_speed = float(getattr(hs, 'caustics_speed', 1.0))
        lt.exclude_mode = getattr(hs, 'exclude_mode', 'EXCLUDE')
        coll = getattr(hs, 'exclude_collection', None)
        if coll is not None:
            # a set even when the collection is EMPTY: "a collection is
            # picked" is what tells 'Only nothing' from no link at all
            # (_resolve_links). R254: library-qualified link names
            lt.exclude_names = {compat.link_name(o)
                                for o in coll.all_objects}
        # R253 light options: every new dial through getattr with the
        # dataclass default -- an older panel (or a test's fake hs
        # without the fields) exports the inert lamp
        lt.spot_square = bool(getattr(hs, 'spot_square', False))
        lt.specular_color = tuple(float(v) for v in getattr(
            hs, 'specular_color', (1.0, 1.0, 1.0)))[:3]
        lt.hemi_ground = tuple(float(v) for v in getattr(
            hs, 'hemi_ground', (0.0, 0.0, 0.0)))[:3]
        lt.decay_near_start = float(getattr(hs, 'decay_near_start', 0.0)
                                    or 0.0)
        lt.decay_near_end = float(getattr(hs, 'decay_near_end', 0.0) or 0.0)
        lt.shadow_clip_start = float(getattr(hs, 'shadow_clip_start', 0.0)
                                     or 0.0)
        lt.shadow_clip_end = float(getattr(hs, 'shadow_clip_end', 0.0)
                                   or 0.0)
        lt.light_style = str(getattr(hs, 'light_style', 'NORMAL')
                             or 'NORMAL')
        lt.light_style_rate = float(getattr(hs, 'light_style_rate', 10.0)
                                    or 10.0)
        ck = getattr(hs, 'cookie', None)
        if ck is not None:
            # R219: every lamp kind projects (the old gate let only
            # SPOT and SUN through -- "Gobos only work with Sun")
            px = compat.image_pixels(ck)
            if px is not None:
                lt.cookie = ImageBuffer(name=ck.name_full, pixels=px,
                                        colorspace='Non-Color')
                lt.cookie_strength = float(getattr(hs, 'cookie_strength',
                                                   1.0))
                lt.cookie_scale = float(getattr(hs, 'cookie_scale', 10.0))
                lt.cookie_extend = str(getattr(hs, 'cookie_extend',
                                               'AUTO') or 'AUTO')
                lt.cookie_filter = str(getattr(hs, 'cookie_filter',
                                               'BILINEAR') or 'BILINEAR')
                # R253 (G): the slide's Offset / Tiling / Angle
                lt.cookie_offset = tuple(float(v) for v in getattr(
                    hs, 'cookie_offset', (0.0, 0.0)))[:2]
                lt.cookie_tile = tuple(float(v) for v in getattr(
                    hs, 'cookie_tile', (1.0, 1.0)))[:2]
                lt.cookie_rotation = float(getattr(hs, 'cookie_rotation',
                                                   0.0) or 0.0)
    else:
        lt.shadow = 'MAP' if getattr(la, 'use_shadow', True) else 'NONE'
    if not getattr(la, 'use_shadow', True):
        lt.shadow = 'NONE'
    _native_light_options(ob, la, hs, lt, kind, mw, cols)
    # the lamp's own axes, so a projected texture turns with the object
    if cols is not None:
        nx, ny = cols(0), cols(1)
    else:
        nx = float(np.linalg.norm(mw[:3, 0]))
        ny = float(np.linalg.norm(mw[:3, 1]))
    lt.frame_x = tuple(mw[:3, 0] / max(nx, 1e-9))
    lt.frame_y = tuple(mw[:3, 1] / max(ny, 1e-9))
    return lt


def _resolve_links(lights, objects):
    """Light linking: the names of a lamp's linked collection -> the
    object indices the renderer works in (Light.exclude_objects).

    R254. The old resolver kept ONE index per name, so of three
    instances of a linked object only the last was affected, and a lamp
    linked to the collection holding the instancer empties reached
    nothing (an instancer is no exported object). Every exported row of
    a name answers now, and every row INSTANCED BY a named object
    (ObjectInfo.instancer). Names are the library-qualified link names
    (compat.link_name), falling back to the plain name for a row built
    without one.

    A collection that is picked but resolves to no rendered object
    writes (-1,) under 'Only': no object carries that index, so the
    lamp lights nothing on either road -- 'nothing but the collection'.
    It used to write (), which both roads read as 'no link at all'.
    Under 'Exclude' an unresolved link leaves the lamp unlinked."""
    by_name, by_inst = {}, {}
    for i, o in enumerate(objects or ()):
        if o is None:
            continue
        by_name.setdefault(getattr(o, 'link_name', '') or o.name,
                           []).append(i)
        par = getattr(o, 'instancer', '') or ''
        if par:
            by_inst.setdefault(par, []).append(i)
    for lt in lights:
        names = getattr(lt, 'exclude_names', None)
        if names is None:
            continue
        idx = set()
        for n in names:
            idx.update(by_name.get(n, ()))
            idx.update(by_inst.get(n, ()))
        if idx:
            lt.exclude_objects = tuple(sorted(idx))
        elif str(getattr(lt, 'exclude_mode', 'EXCLUDE')) == 'ONLY':
            lt.exclude_objects = (-1,)
        else:
            lt.exclude_objects = ()


# ------------------------------------------------------------------ the job


#: R170: where the last export_scene's milliseconds went (meshes,
#: materials, concat, other) -- the engine prints it under the F12
#: breakdown so the field's next paste names the export wall
EXPORT_SPLIT = {}

# --------------------------------------------------- the mesh export cache
#
# R171. The field's warm F12 was 74% export, and the export split named it:
# "meshes 171x 332 ms" -- 171 unchanged objects pushed through
# `evaluated_get` + `to_mesh` + eleven foreach_get walks per frame, to
# rebuild arrays identical to the last frame's. The cache keeps each
# object's finished `_mesh_arrays` output keyed on (data session_uid,
# depsgraph mode, world matrix bytes), and a depsgraph_update_post handler
# marks data stale the moment Blender reports ANY update touching it --
# so an edit of any kind re-exports the object live, and an unchanged
# object costs a dict lookup.
#
# Exactness rules, in force:
# * The key's identity is the OBJECT (session_uid; name as the stub
#   fallback -- names are unique in bmain), NOT the data-block: modifier
#   stacks are per-object, so two objects sharing one mesh can evaluate
#   to DIFFERENT geometry at the same matrix. Each entry remembers its
#   data-block's uid separately so a direct data edit (a Mesh update)
#   still drops every user object's entries even if the depsgraph did
#   not list all the users.
# * The key carries the depsgraph MODE: render and viewport depsgraphs
#   evaluate DIFFERENT meshes from the same datablock (show_render vs
#   show_viewport modifiers, render-level subdivision), so the two sides
#   warm separately and can never serve each other a wrong mesh.
# * mat_index and obj_index are REBUILT on every reuse (the stored entry
#   keeps the pre-remap slot indices and the slot NAMES): material list
#   order and object numbering come out identical to a fully live export.
# * ObjectInfo fields are snapshotted from the EVALUATED object at store
#   time -- a driven color or pass_index reads the driven value, and any
#   change dirties the object anyway.
# * The update handler is deliberately pessimistic: only ID types that
#   provably cannot alter another object's evaluated geometry are ignored
#   (materials, images, lamps, worlds, cameras, shader/compositor trees);
#   an Object or geometry-data update dirties that data everywhere it is
#   instanced, and ANY unrecognised update flushes the whole cache.
#   Undo, redo, file load and frame changes flush it whole too.
# * A stored slot name that no longer names a material (renamed since the
#   store) sends that object down the RETRY path: a live re-export, in
#   the exact list position the cache reserved for it.
# Without handlers (a bpy stub, a failed registration) the cache never
# arms and every export runs the full live path, exactly as before.

_MESH_CACHE = {}          # (object token, mode, matrix bytes) -> entry
_MESH_CACHE_CAP = 8192    # count backstop; the real bounds are below
_MESH_CACHE_BUDGET = 512 * 1024 * 1024   # bytes of cached arrays, LRU
_MESH_CACHE_BYTES = 0     # running total of entry array bytes
_DIRTY_OBJS = set()       # object tokens whose entries must be dropped
_DIRTY_DATA = set()       # data session_uids whose entries must be dropped
_DIRTY_ALL = False
_DIRTY_ALL_BY = None      # the ID type name that last set _DIRTY_ALL
_DIRTY_RENDER = None      # the ID type that outdated the RENDER pool (R254)
_CACHE_ARMED = False

#: ID type names whose updates cannot change any object's evaluated mesh
#: geometry, our matrices, or the ObjectInfo fields we serve. Material
#: edits re-export every frame anyway (materials are never cached);
#: images/textures that feed a modifier re-evaluate their OBJECT too, and
#: that update is the one that dirties. Scene is here as of R173: its one
#: geometry lever (Simplify) is fingerprinted directly at every export
#: (_scene_geo_sig below), which catches it MORE reliably than update
#: reports. Collection and ViewLayer joined in R178: the field's
#: viewport printed 'dirt ALL(Collection)' on EVERY refine -- Blender
#: tags collections on ordinary edits, and each tag was a full
#: 171-object re-export. What a collection or view-layer toggle CAN
#: change about a cached object -- its evaluated flags: holdout,
#: visibility, colour -- is re-read FRESH from the evaluated object on
#: every reuse now (~1 ms for the whole scene), and geometry that
#: depends on a collection (a node-tree collection input) re-evaluates
#: its OBJECT, whose own update dirties it -- the same dependency
#: propagation Image and Texture already trust. Everything not named
#: here still flushes the whole cache -- unknown means dirty.
#
# R254: light DATA reports as its concrete subclass (PointLight, never
# Light), so the name above never matched and every lamp edit flushed
# the whole pool: the split line read 'dirt ALL(PointLight)' after a
# Power tick. The four subclasses are named now, and the Freestyle line
# style beside them (every new depsgraph lists one; it draws lines and
# cannot reach a mesh).
_IRRELEVANT_IDS = frozenset({
    'Material', 'Image', 'Texture', 'ImageTexture', 'Light', 'World',
    'PointLight', 'SunLight', 'SpotLight', 'AreaLight',
    'FreestyleLineStyle',
    'Camera', 'Scene', 'Collection', 'ViewLayer', 'ShaderNodeTree',
    'CompositorNodeTree', 'TextureNodeTree', 'Brush', 'Palette',
    'Screen', 'WindowManager', 'WorkSpace'})

#: R254. Three of the names above CAN change a mesh: an image or a texture
#: that a Displace / Warp / Wave modifier (or a node tree's Image input)
#: reads. Blender reports the texture and does NOT re-evaluate the object
#: (measured: a displacement image rewritten on disk and reloaded reports
#: ['ImageTexture'] alone), so the viewport depsgraph keeps showing the
#: old mesh and the VIEWPORT pool agrees with it. A RENDER depsgraph is
#: built new for every F12 and evaluates the new picture: every RENDER
#: entry is dropped when one of these is reported (2106 px of stale
#: displacement on the F12 after a reload otherwise).
_RENDER_FEEDS = frozenset({'Image', 'Texture', 'ImageTexture'})

#: geometry datablock types whose session_uid IS a cache key prefix
_GEOM_DATA_IDS = frozenset({'Mesh', 'Curve', 'SurfaceCurve', 'TextCurve',
                            'MetaBall'})


def _persistent(fn):
    """bpy.app.handlers.persistent where it exists, identity elsewhere."""
    try:
        import bpy
        return bpy.app.handlers.persistent(fn)
    except Exception:                                           # noqa: BLE001
        return fn


def _obj_token(ob):
    """The object's stable identity: session_uid, or its unique name."""
    uid = getattr(ob, 'session_uid', None)
    if uid is not None:
        return int(uid)
    name = getattr(ob, 'name', None)
    return ('n', name) if name else None


@_persistent
def _watch_updates(scene, depsgraph, heard=None):
    """depsgraph_update_post: turn Blender's update report into dirt.

    `heard` (R254, _on_frame_change only): the tokens of the objects whose
    every edit the main depsgraph has already reported here. With it the
    list is a newly built RENDER depsgraph's, which names every ID it
    holds: an object in `heard` is skipped, any other object is dirtied
    as always, and the non-object IDs are skipped too (each cached entry
    belongs to an object, and every object is either heard or dirtied)."""
    global _DIRTY_ALL, _DIRTY_ALL_BY, _DIRTY_RENDER
    if not _CACHE_ARMED:
        return
    try:
        for u in depsgraph.updates:
            idb = u.id
            idb = getattr(idb, 'original', None) or idb
            t = type(idb).__name__
            if t == 'Object':
                # any Object update -- transform, geometry, a modifier,
                # shading, even a selection tick -- dirties THAT object:
                # the arrays bake its modifier stack, its matrix and the
                # ObjectInfo snapshot, so the cheap answer is the
                # correct one
                tok = _obj_token(idb)
                if tok is not None:
                    if heard is None or tok not in heard:
                        _DIRTY_OBJS.add(tok)
                else:
                    _DIRTY_ALL = True
                    _DIRTY_ALL_BY = t
                    return
                continue
            if heard is not None:
                continue
            if t in _IRRELEVANT_IDS:
                if t in _RENDER_FEEDS:
                    _DIRTY_RENDER = t
                continue
            uid = getattr(idb, 'session_uid', None)
            if t in _GEOM_DATA_IDS and uid is not None:
                # a direct data edit: drop EVERY user object's entries
                # via the data uid each entry remembers
                _DIRTY_DATA.add(int(uid))
            else:
                # Scene (simplify!), Collection (holdout!), node groups,
                # shape keys, actions, anything new in a future Blender:
                # correctness first
                _DIRTY_ALL = True
                _DIRTY_ALL_BY = t
                return
    except Exception:                                           # noqa: BLE001
        _DIRTY_ALL = True
        _DIRTY_ALL_BY = 'error'


@_persistent
def _flush_mesh_cache(*_args):
    """undo/redo/load: identities survive but contents moved wholesale."""
    global _DIRTY_ALL, _DIRTY_ALL_BY
    _DIRTY_ALL = True
    _DIRTY_ALL_BY = 'flush'


#: last (frame, subframe) seen per scene name, for the handler below
_LAST_FRAME = {}


@_persistent
def _on_frame_change(scene, depsgraph=None):
    """frame_change_post: flush only when the frame actually MOVED.

    R173, from the field's own instrument: every still F12 fires
    frame_change on the CURRENT frame (the render pipeline re-sets the
    frame it is about to draw), and the old blanket flush wiped both
    pools before every render -- 'dirt ALL(flush)' on every warm F12,
    150 objects re-exported for nothing. A re-evaluation of the SAME
    (frame, subframe) has identical time inputs, so it cannot change
    any object the depsgraph does not list -- whatever it DOES list
    walks through the ordinary targeted dirt. A real frame step (an
    animation render, playback, scrubbing) still flushes whole,
    exactly as before.

    R254: on an F12 that depsgraph is the RENDER depsgraph Blender has
    just built, and a newly built depsgraph lists every ID it holds --
    so 'whatever it lists' was every object of the scene, and no F12
    ever reused a cached mesh ('meshes live 62 cached 0' with nothing
    edited). Edits do not need that list: they arrive through
    depsgraph_update_post of the main depsgraph before the render
    starts. _heard_objects says which objects that is true for; they are
    skipped, and every other object is dirtied as before.
    """
    global _DIRTY_ALL, _DIRTY_ALL_BY
    if not _CACHE_ARMED:
        return
    try:
        key = getattr(scene, 'name', '') or ''
        fr = int(getattr(scene, 'frame_current', 0))
        sub = float(getattr(scene, 'frame_subframe', 0.0) or 0.0)
        last = _LAST_FRAME.get(key)
        _LAST_FRAME[key] = (fr, sub)
        while len(_LAST_FRAME) > 16:
            _LAST_FRAME.pop(next(iter(_LAST_FRAME)))
        if last == (fr, sub):
            if depsgraph is not None:
                _watch_updates(scene, depsgraph,
                               heard=_heard_objects(depsgraph))
            return
    except Exception:                                           # noqa: BLE001
        pass
    _DIRTY_ALL = True
    _DIRTY_ALL_BY = 'frame'


#: the handler lists whose functions run between the main depsgraph's
#: last report and the export of an F12: an edit made there is seen by
#: the RENDER depsgraph alone
_RENDER_HOOKS = ('render_init', 'render_pre', 'frame_change_pre',
                 'frame_change_post')


def _foreign_render_hooks(bpy):
    """True when a function that is not this add-on's sits in one of
    _RENDER_HOOKS (another add-on, a script in the file)."""
    root = __name__.rpartition('.')[0]
    for name in _RENDER_HOOKS:
        for fn in getattr(bpy.app.handlers, name, ()) or ():
            mod = str(getattr(fn, '__module__', '') or '')
            if not root or not (mod == root or mod.startswith(root + '.')):
                return True
    return False


#: modifier types whose result can change with no depsgraph update: they
#: read a file or a baked cache at evaluation (a point cache, an Alembic
#: archive, an ocean or fluid bake), or run a node tree that may sample
#: an image
_OUTSIDE_MODIFIERS = frozenset({'NODES', 'MESH_CACHE', 'MESH_SEQUENCE_CACHE',
                                'OCEAN', 'FLUID'})


def _reads_outside(ob):
    """True when the object's evaluated mesh can change while the
    viewport depsgraph reports nothing, so that only a newly built RENDER
    depsgraph sees it; such an object is never taken as heard.

    * a driver on the object, its data or its shape keys: a scripted
      driver can read a file or a module global;
    * a modifier that reads a texture (Displace, Warp, Wave, the vertex
      weight modifiers' mask): pixels written from a script fire no
      update at all;
    * a modifier in _OUTSIDE_MODIFIERS."""
    data = getattr(ob, 'data', None)
    for holder in (ob, data, getattr(data, 'shape_keys', None)):
        ad = getattr(holder, 'animation_data', None)
        if ad is not None and len(getattr(ad, 'drivers', ()) or ()):
            return True
    for md in getattr(ob, 'modifiers', ()) or ():
        if str(getattr(md, 'type', '')) in _OUTSIDE_MODIFIERS:
            return True
        if getattr(md, 'texture', None) is not None or \
                getattr(md, 'mask_texture', None) is not None:
            return True
    return False


def _viewport_enabled(view_layer):
    """The tokens of the objects the view layer's VIEWPORT depsgraph
    holds and reports: the bases enabled in viewports. Blender's layer
    sync, read off the original data: a collection's Disable in Viewports
    is inherited by everything under it, Exclude is each layer
    collection's own, and an object's own Disable in Viewports removes
    its base. (An object reached only through an instanced collection is
    not here: it stays unheard and is exported live, as before; so does
    an object whose mesh can change behind the depsgraph's back,
    _reads_outside.)"""
    out = set()
    stack = [(view_layer.layer_collection, False)]
    while stack:
        lc, restricted = stack.pop()
        coll = lc.collection
        restricted = restricted or bool(coll.hide_viewport)
        if not restricted and not lc.exclude:
            for ob in coll.objects:
                if not ob.hide_viewport and not _reads_outside(ob):
                    tok = _obj_token(ob)
                    if tok is not None:
                        out.add(tok)
        for child in lc.children:
            stack.append((child, restricted))
    return out


def _heard_objects(depsgraph):
    """The objects of a still F12 whose edits have all been reported
    already, or None when nothing may be assumed (the whole update list
    is then walked, as it always was).

    A set comes back only when every one of these holds:
    * the depsgraph is a RENDER one (a viewport re-evaluation of the same
      frame lists real changes and is walked whole);
    * no foreign function is registered in _RENDER_HOOKS -- a render_pre
      handler that moves a vertex is seen by the render depsgraph alone
      (measured: 207 px of stale mesh under a rule without this test);
    * a window shows this scene and view layer, so its main depsgraph is
      the one Blender evaluates after every edit and before the render
      (a scene rendered by name from a script has no such depsgraph);
    * that main depsgraph holds no tag it has not reported yet
      (Depsgraph.id_type_updated is set when an ID is tagged and cleared
      by the evaluation that reports it).
    The set is _viewport_enabled: an object disabled in viewports but
    enabled in renders is in the render depsgraph only, nobody reports
    its edits, and it is exported live every time; so is an object whose
    mesh can change with no update fired (_reads_outside)."""
    try:
        if str(getattr(depsgraph, 'mode', '')) != 'RENDER':
            return None
        import bpy
        if _foreign_render_hooks(bpy):
            return None
        sc = depsgraph.scene
        vl = depsgraph.view_layer
        shown = False
        for wm in bpy.data.window_managers:
            for win in wm.windows:
                if win.scene == sc and win.view_layer == vl:
                    shown = True
        if not shown:
            return None
        main = vl.depsgraph
        if str(getattr(main, 'mode', '')) != 'VIEWPORT':
            return None
        if _pending_types(main):
            return None
        return _viewport_enabled(vl)
    except Exception:                                           # noqa: BLE001
        return None


def _pending_types(depsgraph):
    """The ID types this depsgraph holds a tag for that it has not
    reported yet (measured in 5.2: `ob.location.x += 1` sets 'OBJECT',
    a vertex write 'MESH', and the next evaluation clears them)."""
    kinds = type(depsgraph).bl_rna.functions[
        'id_type_updated'].parameters['id_type'].enum_items
    return [k.identifier for k in kinds
            if depsgraph.id_type_updated(k.identifier)]


#: the Scene fields that can change EVALUATED MESH GEOMETRY -- the
#: Simplify block. Fingerprinted at every export instead of trusting
#: Scene update reports: a change flushes both pools deterministically,
#: whether or not an update ever fired.
_SCENE_GEO_SIG = None


def _scene_geo_sig(scene):
    r = getattr(scene, 'render', None)
    if r is None:
        return ()
    try:
        return (bool(getattr(r, 'use_simplify', False)),
                int(getattr(r, 'simplify_subdivision', 6)),
                int(getattr(r, 'simplify_subdivision_render', 6)),
                float(getattr(r, 'simplify_child_particles', 1.0)),
                float(getattr(r, 'simplify_child_particles_render', 1.0)),
                float(getattr(r, 'simplify_volumes', 1.0)))
    except Exception:                                           # noqa: BLE001
        return None


def _entry_bytes(ent):
    n = 0
    try:
        for v in ent['data'].values():
            if hasattr(v, 'nbytes'):
                n += int(v.nbytes)
        n += int(ent['raw_mat'].nbytes)
    except Exception:                                           # noqa: BLE001
        pass
    return n


def _cache_pop(key):
    global _MESH_CACHE_BYTES
    ent = _MESH_CACHE.pop(key, None)
    if ent is not None:
        _MESH_CACHE_BYTES = max(
            _MESH_CACHE_BYTES - ent.get('bytes', 0), 0)
    return ent


def _cache_store(key, ent):
    """Insert under the byte budget and the count backstop, LRU."""
    global _MESH_CACHE_BYTES
    ent['bytes'] = _entry_bytes(ent)
    if key in _MESH_CACHE:
        _cache_pop(key)
    while _MESH_CACHE and (
            len(_MESH_CACHE) >= _MESH_CACHE_CAP
            or _MESH_CACHE_BYTES + ent['bytes'] > _MESH_CACHE_BUDGET):
        _cache_pop(next(iter(_MESH_CACHE)))
    _MESH_CACHE[key] = ent
    _MESH_CACHE_BYTES += ent['bytes']


def _cache_scrub(mode=None):
    """Apply the dirt collected since the last export, then forget it.

    Returns (all_by, n_objs, n_data) -- what the dirt WAS, for the
    split instrument: the field's next paste can then say whether live
    re-exports came from real edits or from something spamming updates.
    `mode` is the depsgraph mode of the export that asks: a RENDER export
    whose pool an image or texture update emptied (_RENDER_FEEDS) reports
    that type as its dirt.
    """
    global _DIRTY_ALL, _DIRTY_ALL_BY, _DIRTY_RENDER
    took = (_DIRTY_ALL_BY if _DIRTY_ALL else None,
            len(_DIRTY_OBJS), len(_DIRTY_DATA))
    if _DIRTY_RENDER is not None:
        for k in [k for k in _MESH_CACHE if k[1] == 'RENDER']:
            _cache_pop(k)
        if mode == 'RENDER' and took[0] is None:
            took = (_DIRTY_RENDER,) + took[1:]
        _DIRTY_RENDER = None
    if _DIRTY_ALL:
        for k in list(_MESH_CACHE):
            _cache_pop(k)
        _DIRTY_OBJS.clear()
        _DIRTY_DATA.clear()
        _DIRTY_ALL = False
        _DIRTY_ALL_BY = None
        return took
    if _DIRTY_OBJS or _DIRTY_DATA:
        doomed = [k for k, e in _MESH_CACHE.items()
                  if k[0] in _DIRTY_OBJS
                  or e.get('data_uid') in _DIRTY_DATA]
        for k in doomed:
            _cache_pop(k)
        _DIRTY_OBJS.clear()
        _DIRTY_DATA.clear()
    return took


def _material_by_key(key, depsgraph):
    """The material whose name_full is `key`, evaluated -- or None.

    The live path exports the EVALUATED material a mesh slot points at;
    resolving a cached slot name must land on the same thing, so the
    bmain datablock found by name is pushed through evaluated_get.
    name_full is unique across a session (locals by name, linked
    qualified by library), which is exactly why it is the stored key.
    """
    try:
        import bpy
        mats = getattr(bpy.data, 'materials', None)
        if mats is None:
            return None
        for m in mats:
            if getattr(m, 'name_full', None) == key:
                try:
                    getter = getattr(m, 'evaluated_get', None)
                    return getter(depsgraph) if getter is not None else m
                except Exception:                               # noqa: BLE001
                    return m
    except Exception:                                           # noqa: BLE001
        pass
    return None


def _empty_part():
    """A zero-triangle part: keeps later objects' baked obj_index true."""
    z = np.zeros
    return dict(verts=z((0, 3), np.float32), normals=z((0, 3), np.float32),
                uvs=z((0, 2), np.float32), uvs2=None, uv_names=[],
                colors=z((0, 4), np.float32), tris=z((0, 3), np.int32),
                mat_index=z(0, np.int32), obj_index=z(0, np.int32),
                face_normals=z((0, 3), np.float32),
                smooth=z(0, bool))


def _smoke_grid(ob, warnings=None):
    """R223: a fluid DOMAIN's density voxels, read defensively.

    Mantaflow exposes the cached grids as flat float sequences on the
    domain settings; a domain whose cache is not baked (or a build that
    hides the attribute) reads None, with the reason in the warnings --
    the volume marcher then runs on the node chain alone.
    """
    try:
        for mod in getattr(ob, 'modifiers', ()) or ():
            if getattr(mod, 'type', '') != 'FLUID':
                continue
            if str(getattr(mod, 'fluid_type', '')) != 'DOMAIN':
                continue
            ds = getattr(mod, 'domain_settings', None)
            if ds is None:
                return None
            res = tuple(int(v) for v in
                        getattr(ds, 'domain_resolution', ()) or ())
            if len(res) != 3 or min(res) < 1:
                return None
            try:
                dens = np.asarray(list(ds.density_grid), np.float32)
            except Exception:                                   # noqa: BLE001
                dens = None
            want = res[0] * res[1] * res[2]
            if dens is None or dens.size != want:
                if warnings is not None:
                    warnings.append(
                        f"smoke domain '{getattr(ob, 'name', '?')}': no "
                        f"readable density grid (is the sim baked?) -- "
                        f"the volume marches on its node chain alone")
                return None
            flame = None
            try:
                fl = np.asarray(list(ds.flame_grid), np.float32)
                if fl.size == want:
                    flame = fl
            except Exception:                                   # noqa: BLE001
                flame = None
            return {'res': res, 'density': dens, 'flame': flame}
    except Exception:                                           # noqa: BLE001
        return None
    return None


def _info_snapshot(ob):
    """The ObjectInfo fields, read from the evaluated object."""
    return dict(
        name=ob.name,
        # R254: what light linking matches this object by
        link_name=compat.link_name(ob),
        color=tuple(ob.color) if hasattr(ob, 'color') else (1, 1, 1, 1),
        index=int(getattr(ob, 'pass_index', 0)),
        random=float(abs(hash(ob.name)) % 10000) / 10000.0,
        visible_camera=getattr(ob, 'visible_camera', True),
        cast_shadow=getattr(ob, 'visible_shadow', True),
        holdout=getattr(ob, 'is_holdout', False),
        smoothresh=float(ob.get('halcyon_smoothresh', 0.0))
        if hasattr(ob, 'get') else 0.0,
        smoke_grid=_smoke_grid(ob))


def _info_object(info, matrix, gen_bounds=None, instancer=''):
    # R253: `gen_bounds` is the mesh's object-space texture space from
    # _mesh_arrays (None = the renderer derives it); an optional third
    # argument so every older two-argument caller still works. R254:
    # `instancer` is compat.instancer_name of the instance this row
    # stands for ('' = a real object), for _resolve_links
    mw = np.asarray(matrix, np.float32)
    return ObjectInfo(
        instancer=str(instancer or ''),
        link_name=str(info.get('link_name', '') or ''),
        name=info['name'], location=tuple(mw[:3, 3]), matrix_world=mw,
        color=info['color'], index=info['index'], random=info['random'],
        visible_camera=info['visible_camera'],
        cast_shadow=info['cast_shadow'], holdout=info['holdout'],
        smoothresh=info['smoothresh'],
        smoke_grid=info.get('smoke_grid'),
        gen_bounds=gen_bounds)


def register():
    """Arm the cache: without every handler in place it stays off."""
    global _CACHE_ARMED
    if _CACHE_ARMED:
        return
    try:
        import bpy
        h = bpy.app.handlers
        h.depsgraph_update_post.append(_watch_updates)
        h.frame_change_post.append(_on_frame_change)
        for name in ('undo_post', 'redo_post', 'load_post'):
            getattr(h, name).append(_flush_mesh_cache)
    except Exception:                                           # noqa: BLE001
        unregister()
        return
    _CACHE_ARMED = True


def unregister():
    global _CACHE_ARMED, _DIRTY_ALL, _DIRTY_ALL_BY, _MESH_CACHE_BYTES
    global _SCENE_GEO_SIG, _DIRTY_RENDER
    _CACHE_ARMED = False
    _DIRTY_RENDER = None
    _MESH_CACHE.clear()
    _MESH_CACHE_BYTES = 0
    _DIRTY_OBJS.clear()
    _DIRTY_DATA.clear()
    _DIRTY_ALL = False
    _DIRTY_ALL_BY = None
    _LAST_FRAME.clear()
    _SCENE_GEO_SIG = None
    try:
        import bpy
        h = bpy.app.handlers
    except Exception:                                           # noqa: BLE001
        return
    for fn, names in ((_watch_updates, ('depsgraph_update_post',)),
                      (_on_frame_change, ('frame_change_post',)),
                      (_flush_mesh_cache,
                       ('undo_post', 'redo_post', 'load_post'))):
        for name in names:
            try:
                hooks = getattr(h, name)
                if fn in hooks:
                    hooks.remove(fn)
            except Exception:                                   # noqa: BLE001
                pass

_KINDS = {'MESH': "Mesh", 'FONT': "Text", 'CURVE': "Curve",
          'SURFACE': "Surface", 'META': "Metaball", 'CURVES': "Hair curves",
          'POINTCLOUD': "Point cloud", 'VOLUME': "Volume",
          'GPENCIL': "Grease pencil", 'GREASEPENCIL': "Grease pencil"}


def _kind(ob):
    """What to call an object in a message, in the user's words not Blender's."""
    return _KINDS.get(getattr(ob, 'type', ''), "Object")


def _lamp_bound(materials):
    """What the exported materials bake of the scene's LAMPS, for
    export_lights_into: (projects, grouped).

    `projects`: an Object Projection node picked a lamp, so the material
    graph carries that lamp's inverse matrix and cone (object_map_props).
    `grouped`: a material names lamps through a Light Group, resolved to
    lamp NAMES when the material was exported. Node groups are walked (a
    group node carries its tree under 'group'), and so is anything else
    with a graph that is handed in (the world and its ground material)."""
    projects = grouped = False
    todo = [getattr(m, name, None) for m in materials or ()
            for name in ('graph', 'ground_graph')]
    while todo:
        graph = todo.pop()
        for node in ((graph or {}).get('nodes', {}) or {}).values():
            props = node.get('props') or {}
            if props.get('object_is_light'):
                projects = True
            if props.get('light_group_lights'):
                grouped = True
            if node.get('group'):
                todo.append(node['group'])
    return projects, grouped


def hair_eye(bscene):
    """The point hair ribbons are turned to at export: the scene camera's
    position, or the origin without one (_collect_hair_parts)."""
    cam = getattr(bscene, 'camera', None)
    try:
        if cam is not None:
            return tuple(float(v) for v in
                         np.asarray(cam.matrix_world, np.float32)[:3, 3])
    except Exception:                                           # noqa: BLE001
        pass
    return (0.0, 0.0, 0.0)


def hair_eye_moved(parked, bscene):
    """True when `parked` holds hair built for another eye than the
    scene camera's now (R255 review). The viewport asks on every update
    it would otherwise skip: a camera that moved is listed and exports by
    the classifier's own rule, but the ACTIVE camera switched (a marker
    cut, Scene.camera reassigned) arrives as a bare Scene update, which
    no version of the classifier counts -- and the ribbons kept facing
    the camera that was."""
    eye = getattr(parked, 'hair_eye', None)
    return eye is not None and tuple(eye) != hair_eye(bscene)


def _camera_bound(materials):
    """True when an exported material (or the world) carries a CAMERA's
    frame: an Object Projection node that picked one. A scene without
    such a node -- and without hair, which export_scene adds to this
    answer: every strand is a ribbon turned to the scene camera -- exports
    the same whichever way its cameras point, and the viewport's update
    classifier lets a camera move through without an export (R255).
    Walks node groups, like _lamp_bound."""
    todo = [getattr(m, name, None) for m in materials or ()
            for name in ('graph', 'ground_graph')]
    while todo:
        graph = todo.pop()
        for node in ((graph or {}).get('nodes', {}) or {}).values():
            if (node.get('props') or {}).get('object_is_camera'):
                return True
            if node.get('group'):
                todo.append(node['group'])
    return False


def _lamp_names(lights):
    """The exported lamps' names, sorted; the world's own light (made at
    render entry by core/worldlight.sync, never exported) left out."""
    return sorted(str(getattr(l, 'name', '')) for l in lights or ()
                  if not getattr(l, 'world_light', False))


def scene_time(bscene):
    """Seconds of scene time at the frame being exported: the frame AND
    its subframe over the real frame rate, fps / fps_base.

    R254: the clock every timed feature reads (light styles, caustics,
    the time nodes) used to be frame_current / fps: a scene at 48 fps
    with base 2 ran at half speed, and each shutter step of an
    accumulated motion blur read a whole frame. With an integer frame
    and base 1 the old expression is kept, so those frames are the
    value they were."""
    rd = bscene.render
    fps = max(rd.fps, 1)
    sub = float(getattr(bscene, 'frame_subframe', 0.0) or 0.0)
    base = float(getattr(rd, 'fps_base', 1.0) or 1.0)
    if sub == 0.0 and base == 1.0:
        return bscene.frame_current / fps
    return (bscene.frame_current + sub) * base / fps


def _clock_of(bscene, parked):
    """(frame, fps, time) as export_scene would read them now, or None
    for a stub scene with no clock (the parked one stands). The time
    comes from the one clock (scene_time: subframe and fps_base
    included)."""
    fr = getattr(bscene, 'frame_current', None)
    if fr is None:
        return None
    fps = getattr(getattr(bscene, 'render', None), 'fps',
                  getattr(parked, 'fps', 24))
    try:
        t = scene_time(bscene)
    except Exception:                                           # noqa: BLE001
        t = fr / max(fps, 1)
    return fr, fps, t


def export_clock_into(parked, depsgraph):
    """The parked export under the depsgraph's CLOCK, everything else
    shared -- or None when the clock has not moved.

    R255 (review). The frame number and the scene time are written at
    export only, and a viewport update that exports nothing leaves them
    where they were. That was always so for a frame step in a scene with
    no keyframe at all; since 1.93.0 a camera update is no export either
    (see engine._classify_updates), so a fly-through -- the camera
    keyframed, nothing else -- played and scrubbed on the clock of its
    first frame: Light Style, caustics, the time nodes and every post
    stage seeded by the frame froze, and the frame at rest was shaded
    at the wrong time. The viewport asks this on every update it would
    otherwise skip; a moved clock costs a shallow copy, no mesh read,
    and (through set_scene) a new scene version, which is also what
    retires a real-time kit recorded at the old time."""
    import copy
    clock = _clock_of(depsgraph.scene, parked)
    if clock is None or clock == (getattr(parked, 'frame', None),
                                  getattr(parked, 'fps', None),
                                  getattr(parked, 'time', None)):
        return None
    scene = copy.copy(parked)
    scene.frame, scene.fps, scene.time = clock
    return scene


def export_lights_into(parked, depsgraph, space=None):
    """A next Scene with FRESH lights and everything else SHARED.

    A lamp drag fires view_update every tick, and each tick used to run
    the full main-thread re-export -- every mesh through foreach_get,
    every material through the serializer -- for data no lamp can
    change (~2 s per tick on the field's file: 'Blender will freeze
    up'). This walks depsgraph.object_instances for the LIGHTS only and
    shallow-copies the parked export around them, so the mesh, material,
    image and world objects keep their identities and every downstream
    identity-keyed cache (BVH, prepared textures, shadow signatures)
    stays warm.

    R254. The clock is read here as export_scene reads it: a keyframed
    lamp scrubbed or played takes this path, and the parked frame number
    froze Light Style and Caustics while the lamp's Power and position
    animated. `space` is the view's SpaceView3D (compat.in_view): a lamp
    this viewport hides is left out, as export_scene leaves it out.

    Returns None when the parked MATERIALS bake something of a lamp, so
    that fresh lamps around old materials would be a wrong picture and
    the caller must export fully: an Object Projection node that projects
    from a lamp (its matrix and cone sit in the material graph), or a
    Light Group while the set of lamp names differs from the parked one
    (the group was resolved to names at material export)."""
    import copy
    bscene = depsgraph.scene
    projects, grouped = getattr(parked, 'lamp_bound', None) or (False, False)
    if projects:
        return None
    view = space if str(getattr(depsgraph, 'mode', 'VIEWPORT')) \
        == 'VIEWPORT' else None
    lights = []
    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob is None or ob.type != 'LIGHT' or not inst.show_self:
            continue
        if not compat.in_view(inst, view):
            continue
        lights.append(export_light(ob, inst.matrix_world,
                                   bscene.unit_settings.scale_length))
    if grouped and _lamp_names(lights) != _lamp_names(parked.lights):
        return None
    name_to_index = {o.name: i
                     for i, o in enumerate(parked.objects or [])}
    for lt in lights:
        names = getattr(lt, 'exclude_names', None)
        if names:
            lt.exclude_objects = tuple(sorted(
                name_to_index[n] for n in names if n in name_to_index))
    # R254: the resolver export_scene runs (every instance of a name,
    # everything a named object instances, an empty 'Only'); it decides
    # every link, over the single-index answer above
    _resolve_links(lights, parked.objects or [])
    scene = copy.copy(parked)
    scene.lights = lights
    # the three values export_scene ends on; a stub depsgraph with no
    # clock keeps the parked one. R254: the time comes from the one
    # clock (scene_time: subframe and fps_base included), so a
    # lights-only tick cannot leave the timed features (light styles,
    # caustics) on the parked export's time
    clock = _clock_of(bscene, parked)
    if clock is not None:
        scene.frame, scene.fps, scene.time = clock
    return scene


def _halo_spec_from_panel(hs, mat, images):
    """R191: BI's halo material -- the whole panel in one spec.

    R253: the DEPRECATED road. A material that still carries `hs.halo`
    without a Halo node (a legacy import that could not convert, a
    file whose load-time migration failed) exports through this
    function UNCHANGED, so every pre-1.92 file renders bit for bit;
    a material with a node never reaches it (_halo_spec_from_node).
    """
    # Counts are 0 when their toggle is off, exactly the 2.79
    # mode-bit-gates-count arrangement
    halo = {
        'size': float(hs.halo_size),
        'hardness': int(hs.halo_hardness),
        'add': float(hs.halo_add),
        'alpha': float(hs.halo_alpha),
        'color': tuple(hs.halo_color),
        'seed': int(hs.halo_seed),
        'rings': int(hs.halo_ring_count) if hs.halo_rings else 0,
        'lines': int(hs.halo_line_count) if hs.halo_lines else 0,
        'star_points': int(hs.halo_star_tips) if hs.halo_star
                       else 0,
        'ring_color': tuple(hs.halo_ring_color),
        'line_color': tuple(hs.halo_line_color),
        'xalpha': bool(hs.halo_xalpha),
        'soft': bool(hs.halo_soft),
        'shaded': bool(hs.halo_shaded),
        'puno': bool(hs.halo_puno),
        # R194: the expansion kit -- all neutral at defaults
        'shape': str(getattr(hs, 'halo_shape', 'DISC')),
        'line_width': float(getattr(hs, 'halo_line_width', 1.0)),
        'ring_width': float(getattr(hs, 'halo_ring_width', 1.0)),
        'gradient': bool(getattr(hs, 'halo_gradient', False)),
        'color2': tuple(getattr(hs, 'halo_color2',
                                (0.0, 0.0, 0.0))),
        'rand_hue': float(getattr(hs, 'halo_rand_hue', 0.0)),
        'rand_sat': float(getattr(hs, 'halo_rand_sat', 0.0)),
        'rand_val': float(getattr(hs, 'halo_rand_val', 0.0)),
        'pulse': float(getattr(hs, 'halo_pulse', 0.0)),
        'flicker': float(getattr(hs, 'halo_flicker', 0.0)),
        'spin': float(getattr(hs, 'halo_spin', 0.0)),
        'anim_speed': float(getattr(hs, 'halo_anim_speed', 1.0)),
        'aspect': float(getattr(hs, 'halo_aspect', 1.0)),
        'rotation': float(getattr(hs, 'halo_rotation', 0.0)),
        # R198: the energy kit
        'noise': float(getattr(hs, 'halo_noise', 0.0)),
        'noise_scale': float(getattr(hs, 'halo_noise_scale',
                                     4.0)),
        'bolts': int(getattr(hs, 'halo_bolts', 0)),
        'bolt_width': float(getattr(hs, 'halo_bolt_width', 1.0)),
        'rays': int(getattr(hs, 'halo_rays', 0)),
        'ray_sharp': float(getattr(hs, 'halo_ray_sharp', 8.0)),
        'rings_even': bool(getattr(hs, 'halo_rings_even',
                                   False)),
        'gradient_type': str(getattr(hs, 'halo_gradient_type',
                                     'RADIAL')),
        'gradient_noise': float(getattr(hs,
                                        'halo_gradient_noise',
                                        0.0)),
        # R200: master HSV shift and the per-effect clocks --
        # all exactly neutral at 0 / 1 / 1 and x1.0
        'hue_shift': float(getattr(hs, 'halo_hue_shift', 0.0)),
        'sat_shift': float(getattr(hs, 'halo_sat_shift', 1.0)),
        'val_shift': float(getattr(hs, 'halo_val_shift', 1.0)),
        'pulse_speed': float(getattr(hs, 'halo_pulse_speed',
                                     1.0)),
        'flicker_speed': float(getattr(hs,
                                       'halo_flicker_speed',
                                       1.0)),
        'noise_speed': float(getattr(hs, 'halo_noise_speed',
                                     1.0)),
        'bolt_speed': float(getattr(hs, 'halo_bolt_speed',
                                    1.0)),
        'grad_noise_speed': float(getattr(
            hs, 'halo_grad_noise_speed', 1.0)),
    }
    # R200: Ray/Bolt Colour ship only once the artist has SET
    # them -- untouched, the key stays absent and the core
    # keeps riding the Line Colour, so every existing scene
    # renders exactly as before the dials existed
    for pk, sk in (('ray_color', 'halo_ray_color'),
                   ('bolt_color', 'halo_bolt_color')):
        try:
            if hs.is_property_set(sk):
                halo[pk] = tuple(getattr(hs, sk))
        except Exception:                               # noqa: BLE001
            pass
    # the image halo: the picture rides the scene's image pool
    himg = getattr(hs, 'halo_image', None)
    if himg is not None and \
            str(getattr(hs, 'halo_shape', '')) == 'IMAGE':
        try:
            key = himg.name_full
            if key not in images:
                px = compat.image_pixels(himg)
                if px is not None:
                    images[key] = ImageBuffer(name=key,
                                              pixels=px)
            halo['image'] = images.get(key)
        except Exception:                               # noqa: BLE001
            pass
    # the colour ramp, sampled into a small LUT (the widget
    # lives on the hidden '__halo_ramp' node)
    try:
        if getattr(hs, 'halo_gradient', False) and \
                compat.uses_nodes(mat) and mat.node_tree:
            rn = mat.node_tree.nodes.get('__halo_ramp')
            if rn is not None:
                cr = rn.color_ramp
                halo['ramp'] = [tuple(cr.evaluate(i / 31.0))
                                  for i in range(32)]
    except Exception:                                   # noqa: BLE001
        pass
    return halo


# ------------------------------------------------- R253: the Halo node road


def halo_node_of(mat):
    """R253: the Halo node a material shades by, or None.

    Every touch is getattr-guarded: the stub materials of the suite
    are SimpleNamespaces with node_tree=None, and a material whose
    `use_nodes` is off keeps its tree out of the picture."""
    if mat is None:
        return None
    try:
        if not compat.uses_nodes(mat):
            return None
    except Exception:                                           # noqa: BLE001
        return None
    tree = getattr(mat, 'node_tree', None)
    if tree is None:
        return None
    try:
        from .nodes.shader_nodes import halo_node_of as _in_tree
        return _in_tree(tree)
    except Exception:                                           # noqa: BLE001
        return None


def material_is_halo(obj):
    """R253: does this material (or a slot stub carrying `.halcyon`)
    glow? A Halo node in its tree, or the deprecated panel toggle."""
    if obj is None:
        return False
    mat = getattr(obj, 'material', None)
    if mat is None and not hasattr(obj, 'material'):
        mat = obj                      # a material (or a stub) itself
    hs = getattr(obj, 'halcyon', None)
    if hs is None and mat is not None:
        hs = getattr(mat, 'halcyon', None)
    if mat is not None and halo_node_of(mat) is not None:
        return True
    return bool(getattr(hs, 'halo', False))


def _halo_puno_of(obj, hs):
    """Vertex Normal scaling: the node's flag, else the panel's."""
    mat = getattr(obj, 'material', None)
    if mat is None and not hasattr(obj, 'material'):
        mat = obj
    node = halo_node_of(mat)
    if node is not None:
        return bool(getattr(node, 'puno', False))
    return bool(getattr(hs, 'halo_puno', False))


def _halo_sock(node, name):
    ins = getattr(node, 'inputs', None)
    if ins is None:
        return None
    get = getattr(ins, 'get', None)
    if callable(get):
        try:
            s = get(name)
            if s is not None:
                return s
        except Exception:                                       # noqa: BLE001
            pass
    for s in ins:
        if getattr(s, 'name', None) == name:
            return s
    return None


def _halo_link_source(sock):
    """(from_node, from_socket) of a linked socket, else None."""
    if sock is None or not getattr(sock, 'is_linked', False):
        return None
    links = getattr(sock, 'links', None) or ()
    if not links:
        return None
    lk = links[0]
    return getattr(lk, 'from_node', None), getattr(lk, 'from_socket', None)


def _halo_plain(v):
    """A socket value as the spec carries it: a float, or an (r, g, b)."""
    if v is None:
        return None
    if hasattr(v, '__len__') and not isinstance(v, str):
        vals = [float(x) for x in v]
        return tuple(vals[:3]) if len(vals) >= 3 else tuple(vals)
    return float(v)


def _halo_socket_value(node, name, warnings, mat=None):
    """A Halo socket's value at export: its own, or the constant an RGB /
    Value node feeds it. A shader chain cannot be evaluated per halo at
    export, so any other link warns BY NAME and the socket value is
    used."""
    sock = _halo_sock(node, name)
    if sock is None:
        return None
    src = _halo_link_source(sock)
    if src is not None:
        fnode, _fs = src
        idn = getattr(fnode, 'bl_idname', '')
        if idn in ('ShaderNodeRGB', 'ShaderNodeValue'):
            try:
                return _halo_plain(fnode.outputs[0].default_value)
            except Exception:                                   # noqa: BLE001
                pass
        if warnings is not None:
            warnings.append(
                f"Halo {name} on '{getattr(mat, 'name', '?')}': only an "
                f"RGB/Value node can drive this socket at export "
                f"({idn or 'unknown node'} is linked); the socket value "
                f"is used")
    return _halo_plain(getattr(sock, 'default_value', None))


#: the Size socket's three per-halo sources (an attribute per vertex, a
#: colour attribute's red channel, the particle's own size)
_HALO_SIZE_SOURCES = ('ShaderNodeAttribute', 'ShaderNodeVertexColor',
                      'ShaderNodeParticleInfo')


def _halo_size_source_of_node(node, warnings=None, mat=None):
    """('ATTR', name) / ('VCOL', layer) / ('PARTICLE',) when the Size
    socket is linked from one of the three per-halo sources, else None
    (an RGB/Value or stranger link is the constant road, which
    _halo_socket_value resolves and names)."""
    src = _halo_link_source(_halo_sock(node, 'Size'))
    if src is None:
        return None
    fnode, fsock = src
    idn = getattr(fnode, 'bl_idname', '')
    if idn == 'ShaderNodeAttribute':
        return ('ATTR', str(getattr(fnode, 'attribute_name', '') or ''))
    if idn == 'ShaderNodeVertexColor':
        return ('VCOL', str(getattr(fnode, 'layer_name', '') or ''))
    if idn == 'ShaderNodeParticleInfo':
        if getattr(fsock, 'name', 'Size') == 'Size':
            return ('PARTICLE',)
        if warnings is not None:
            warnings.append(
                f"Halo Size on '{getattr(mat, 'name', '?')}': only "
                f"Particle Info > Size can size the halos per particle "
                f"({getattr(fsock, 'name', '?')} is linked); the socket "
                f"value is used")
        return None
    return None


def _halo_size_source(mat):
    """The per-halo size source of a material's Halo node, or None."""
    node = halo_node_of(mat)
    if node is None:
        return None
    try:
        return _halo_size_source_of_node(node)
    except Exception:                                           # noqa: BLE001
        return None


def _halo_sizes_from(data, src, n, warnings):
    """R253: the per-halo 'sizes' array from a mesh's / point cloud's
    POINT-domain attribute, or None (with a warning by name) when the
    attribute is missing or of another domain / type -- CORNER colour
    layers are refused rather than averaged."""
    label = getattr(data, 'name', '?')
    try:
        if src[0] == 'ATTR':
            attrs = getattr(data, 'attributes', None)
            attr = attrs.get(src[1]) if attrs is not None else None
            if attr is None:
                if warnings is not None:
                    warnings.append(
                        f"Halo Size: point attribute '{src[1]}' not found "
                        f"on '{label}'; the socket value sizes every halo")
                return None
            dom = str(getattr(attr, 'domain', 'POINT'))
            typ = str(getattr(attr, 'data_type', 'FLOAT'))
            if dom != 'POINT' or typ != 'FLOAT':
                if warnings is not None:
                    warnings.append(
                        f"Halo Size: attribute '{src[1]}' on '{label}' is "
                        f"{dom}/{typ}, not a POINT float; the socket value "
                        f"sizes every halo")
                return None
            if len(attr.data) != n:
                return None
            buf = np.empty(n, np.float32)
            attr.data.foreach_get('value', buf)
            return buf
        if src[0] == 'VCOL':
            cols = getattr(data, 'color_attributes', None)
            layer = cols.get(src[1]) if cols is not None else None
            if layer is None:
                if warnings is not None:
                    warnings.append(
                        f"Halo Size: colour attribute '{src[1]}' not found "
                        f"on '{label}'; the socket value sizes every halo")
                return None
            dom = str(getattr(layer, 'domain', 'POINT'))
            if dom != 'POINT':
                if warnings is not None:
                    warnings.append(
                        f"Halo Size: colour attribute '{src[1]}' on "
                        f"'{label}' is on the {dom} domain; only a POINT "
                        f"layer can size halos -- the socket value is used")
                return None
            if len(layer.data) != n:
                return None
            buf = np.empty(n * 4, np.float32)
            layer.data.foreach_get('color', buf)
            return np.ascontiguousarray(buf.reshape(-1, 4)[:, 0])
    except Exception as exc:                                    # noqa: BLE001
        if warnings is not None:
            warnings.append(f"Halo Size on '{label}': the attribute could "
                            f"not be read ({type(exc).__name__}: {exc})")
    return None


def _halo_spec_from_node(node, mat, images, warnings):
    """R253: the Halo node as the spec dict _draw_halos reads -- the
    panel road's exact keys and arithmetic (counts gated by their
    toggles, Ray/Bolt Colour only once their Own Colour flag is set,
    the image through the scene's pool, the ramp as a 32-entry LUT),
    plus the node-only keys, every one neutral at its default."""
    def P(name, default):
        v = getattr(node, name, default)
        return default if v is None else v

    def S(name):
        return _halo_socket_value(node, name, warnings, mat)

    size_source = _halo_size_source_of_node(node, warnings, mat)
    if size_source is not None:
        size = _halo_plain(getattr(_halo_sock(node, 'Size'),
                                   'default_value', 0.5))
    else:
        size = S('Size')
    _alpha = S('Alpha')
    _stretch = S('Stretch')
    _gstr = S('Glow Strength')
    halo = {
        'size': float(size if size is not None else 0.5),
        'hardness': int(P('hardness', 50)),
        'add': float(S('Add') or 0.0),
        'alpha': float(_alpha if _alpha is not None else 1.0),
        'color': tuple(S('Color') or (0.8, 0.8, 0.8)),
        'seed': int(P('seed', 0)),
        'rings': int(P('ring_count', 4)) if P('rings', False) else 0,
        'lines': int(P('line_count', 12)) if P('lines', False) else 0,
        'star_points': int(P('star_tips', 4)) if P('star', False) else 0,
        'ring_color': tuple(S('Ring Color') or (1.0, 1.0, 1.0)),
        'line_color': tuple(S('Line Color') or (1.0, 1.0, 1.0)),
        'xalpha': bool(P('xalpha', False)),
        'soft': bool(P('soft', False)),
        'shaded': bool(P('shaded', False)),
        'puno': bool(P('puno', False)),
        'shape': str(P('shape', 'DISC')),
        'line_width': float(P('line_width', 1.0)),
        'ring_width': float(P('ring_width', 1.0)),
        'gradient': bool(P('gradient', False)),
        'color2': tuple(S('Edge Color') or (0.0, 0.0, 0.0)),
        'rand_hue': float(P('rand_hue', 0.0)),
        'rand_sat': float(P('rand_sat', 0.0)),
        'rand_val': float(P('rand_val', 0.0)),
        'pulse': float(P('pulse', 0.0)),
        'flicker': float(P('flicker', 0.0)),
        'spin': float(P('spin', 0.0)),
        'anim_speed': float(P('anim_speed', 1.0)),
        'aspect': float(P('aspect', 1.0)),
        'rotation': float(P('rotation', 0.0)),
        'noise': float(P('noise', 0.0)),
        'noise_scale': float(P('noise_scale', 4.0)),
        'bolts': int(P('bolts', 0)),
        'bolt_width': float(P('bolt_width', 1.0)),
        'rays': int(P('rays', 0)),
        'ray_sharp': float(P('ray_sharp', 8.0)),
        'rings_even': bool(P('rings_even', False)),
        'gradient_type': str(P('gradient_type', 'RADIAL')),
        'gradient_noise': float(P('gradient_noise', 0.0)),
        'hue_shift': float(P('hue_shift', 0.0)),
        'sat_shift': float(P('sat_shift', 1.0)),
        'val_shift': float(P('val_shift', 1.0)),
        'pulse_speed': float(P('pulse_speed', 1.0)),
        'flicker_speed': float(P('flicker_speed', 1.0)),
        'noise_speed': float(P('noise_speed', 1.0)),
        'bolt_speed': float(P('bolt_speed', 1.0)),
        'grad_noise_speed': float(P('grad_noise_speed', 1.0)),
        # ---- the node-only keys (R253), neutral at these defaults
        'falloff': str(P('falloff', 'BI')),
        'ring_inner': float(P('ring_inner', 0.6)),
        'blend': str(P('blend', 'ADD_SLIDER')),
        'depth_mode': str(P('depth_mode', 'ZBUFFER')),
        'fade_near': float(S('Fade Near') or 0.0),
        'fade_far': float(S('Fade Far') or 0.0),
        'stretch': float(_stretch if _stretch is not None else 1.0),
        'stretch_angle': float(S('Stretch Angle') or 0.0),
        'glow_size': float(S('Glow Size') or 0.0),
        'glow_strength': float(_gstr if _gstr is not None else 1.0),
        'animate_seed': bool(P('animate_seed', False)),
        'size_source': size_source,
    }
    # R200's contract as toggles: the colour ships only when its Own
    # Colour flag is on -- off, the key stays absent and the element
    # rides the Line Colour
    if bool(P('ray_own_color', False)):
        halo['ray_color'] = tuple(S('Ray Color') or (1.0, 1.0, 1.0))
    if bool(P('bolt_own_color', False)):
        halo['bolt_color'] = tuple(S('Bolt Color') or (1.0, 1.0, 1.0))
    if bool(P('glow_own_color', False)):
        halo['glow_color'] = tuple(S('Glow Color') or (1.0, 1.0, 1.0))
    # the image halo: the picture rides the scene's image pool
    himg = getattr(node, 'image', None)
    if himg is not None and halo['shape'] == 'IMAGE':
        try:
            key = himg.name_full
            if key not in images:
                px = compat.image_pixels(himg)
                if px is not None:
                    images[key] = ImageBuffer(name=key, pixels=px)
            halo['image'] = images.get(key)
        except Exception:                                       # noqa: BLE001
            pass
    # the colour ramp: a ColorRamp linked into the Ramp socket (else a
    # surviving '__halo_ramp' widget), sampled into a small LUT
    if halo['gradient']:
        rn = None
        src = _halo_link_source(_halo_sock(node, 'Ramp'))
        if src is not None and \
                getattr(src[0], 'bl_idname', '') == 'ShaderNodeValToRGB':
            rn = src[0]
        elif src is not None and warnings is not None:
            warnings.append(
                f"Halo Ramp on '{getattr(mat, 'name', '?')}': only a Color "
                f"Ramp node can drive this socket at export "
                f"({getattr(src[0], 'bl_idname', '?')} is linked); the two "
                f"colours are used")
        if rn is None:
            try:
                tree = getattr(mat, 'node_tree', None)
                rn = tree.nodes.get('__halo_ramp') if tree is not None \
                    else None
            except Exception:                                   # noqa: BLE001
                rn = None
        if rn is not None:
            try:
                cr = rn.color_ramp
                halo['ramp'] = [tuple(cr.evaluate(i / 31.0))
                                for i in range(32)]
            except Exception:                                   # noqa: BLE001
                pass
    return halo


def _collect_halo_points(me, matrix, slots, warnings=None):
    """R191: the raw VERTICES of a mesh wearing halo materials.

    make_render_halos reads mvert directly -- every vertex, loose ones
    included (the classic halo workflow is a mesh of nothing but
    vertices) -- once per halo-material slot, so a mesh with two halo
    slots glows twice, exactly as 2.79 did. Returns None when no slot
    is a halo, else per-slot dicts of world positions (and world
    normals when the material's Vertex Normal scaling asks)."""
    # R253: a Halo node OR the deprecated panel toggle makes a slot glow
    halo_slots = [si for si, s in enumerate(slots)
                  if s is not None and material_is_halo(s)]
    if not halo_slots:
        return None
    try:
        n = len(me.vertices)
    except Exception:                                           # noqa: BLE001
        return None
    if n == 0:
        return None
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('co', co)
    mw = np.asarray(matrix, np.float32)
    pos = (co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]).astype(np.float32)
    out = []
    for si in halo_slots:
        hs = getattr(slots[si], 'halcyon', None)
        entry = {'slot': si, 'pos': pos}
        # R253: per-halo sizes from the node's Size link
        _src = _halo_size_source(slots[si])
        if _src is not None:
            _sz = _halo_sizes_from(me, _src, n, warnings)
            if _sz is not None:
                entry['sizes'] = _sz
        if _halo_puno_of(slots[si], hs):
            no = np.empty(n * 3, np.float32)
            try:
                me.vertices.foreach_get('normal', no)
                nw = no.reshape(-1, 3) @ np.linalg.inv(mw[:3, :3])
                nw /= np.maximum(np.linalg.norm(nw, axis=1),
                                 1e-9)[:, None]
                entry['normals'] = nw.astype(np.float32)
            except Exception:                                   # noqa: BLE001
                pass
        out.append(entry)
    return out


def _halo_groups_from(points, remap, materials):
    """Slot-local halo points -> final scene groups with running seeds."""
    groups = []
    for entry in points or ():
        si = int(entry['slot'])
        mi = int(remap[min(si, len(remap) - 1)])
        m = materials[mi] if 0 <= mi < len(materials) else None
        spec = getattr(m, 'halo', None) if m is not None else None
        if not spec:
            continue
        n = entry['pos'].shape[0]
        base = int(spec.get('seed', 0))
        groups.append({'mat': mi, 'pos': entry['pos'],
                       # seed1 + running vertex index, mod 256 at use
                       # exactly as RE_inithalo stores seed % 256
                       'seeds': (base + np.arange(n, dtype=np.int64)) % 256,
                       # R253: per-halo sizes ride along (None = the
                       # material's Size)
                       'sizes': entry.get('sizes'),
                       'normals': entry.get('normals')})
    return groups


def _strand_material(mat, mat_lookup, materials, images, warnings):
    """The hair CLONE of a material: same graph, marked as strand.

    Hair ribbons carry their strand data in the colour layer; the Hair
    Info node needs to know the difference between hair geometry and a
    mesh that merely has vertex paint. The material clone carries
    `strand=True` and its GRAPH root carries `'strand': True` -- the
    CPU evaluator and the GLSL emitter both read the graph flag, so
    the whole thing travels inside data that already flows to both
    devices. The original material is untouched: a mesh wearing it
    renders exactly as before.
    """
    key = ((mat.name_full if mat is not None else '__default__')
           + '::strand')
    if key in mat_lookup:
        return mat_lookup[key]
    exported = export_material(mat, images, warnings)
    try:
        exported.strand = True
        if getattr(exported, 'graph', None):
            exported.graph['strand'] = True
        exported.name = (getattr(exported, 'name', 'Material')
                         + '.strand')
    except Exception:                                           # noqa: BLE001
        pass
    mat_lookup[key] = len(materials)
    materials.append(exported)
    return mat_lookup[key]


def _collect_hair_parts(depsgraph, bscene, mat_lookup, materials, images,
                        objects, parts, warnings, space=None):
    """R208: hair renders. Particle-system hair and Curves objects both
    become camera-facing ribbon meshes (core.geometry.hair_ribbons --
    the primitive BI rendered strands as), wearing a strand-flagged
    clone of the emitter's material so its full node graph runs on the
    hair, Hair Info included. Every bpy touch is getattr-guarded: an
    API this Blender does not carry contributes nothing and breaks
    nothing.
    """
    from .core import geometry as _geo

    cam = getattr(bscene, 'camera', None)
    try:
        eye = tuple(np.asarray(cam.matrix_world, np.float32)[:3, 3]) \
            if cam is not None else (0.0, 0.0, 0.0)
    except Exception:                                           # noqa: BLE001
        eye = (0.0, 0.0, 0.0)

    # R254: the instancer of the instance the loop below stands on, for
    # the strand rows' ObjectInfo (light linking by instancer)
    inst_by = ['']

    def _push_part(strands, widths, uv_roots, mat, ob, label):
        if not strands:
            return
        try:
            root_w, tip_w = widths
            v, t, n, uv, c = _geo.hair_ribbons(
                strands, eye, root_width=root_w, tip_width=tip_w,
                uv_roots=uv_roots,
                seed=abs(hash(label)) % 65536)
            if not len(t):
                return
            mi = _strand_material(mat, mat_lookup, materials, images,
                                  warnings)
            obj_index = len(objects)
            fn = np.zeros((t.shape[0], 3), np.float32)
            a = v[t[:, 1]] - v[t[:, 0]]
            b = v[t[:, 2]] - v[t[:, 0]]
            fx = np.cross(a, b)
            ln = np.sqrt((fx * fx).sum(1, keepdims=True))
            fn = (fx / np.maximum(ln, 1e-12)).astype(np.float32)
            parts.append({
                'verts': v, 'normals': n, 'uvs': uv, 'uvs2': None,
                'colors': c, 'tris': t,
                'mat_index': np.full(t.shape[0], mi, np.int32),
                'obj_index': np.full(t.shape[0], obj_index, np.int32),
                'face_normals': fn,
                'smooth': np.ones(t.shape[0], bool),
                'uv_names': []})
            info = _info_snapshot(ob)
            objects.append(_info_object(info, np.eye(4, dtype=np.float32),
                                        None, inst_by[0]))
        except Exception as exc:                                # noqa: BLE001
            warnings.append(f"hair on '{getattr(ob, 'name', '?')}' "
                            f"could not be exported "
                            f"({type(exc).__name__}: {exc})")

    for inst in depsgraph.object_instances:
        inst_by[0] = compat.instancer_name(inst)
        ob = inst.object
        if ob is None or not getattr(inst, 'show_self', True):
            continue
        if not compat.in_view(inst, space):
            continue

        # ---- legacy particle-system hair ----
        for ps in (getattr(ob, 'particle_systems', None) or ()):
            try:
                st_ = ps.settings
                if str(getattr(st_, 'type', '')) != 'HAIR':
                    continue
                step = int(getattr(st_, 'render_step', 3))
                steps = (1 << max(min(step, 7), 1)) + 1
                n_par = len(getattr(ps, 'particles', ()) or ())
                n_child = len(getattr(ps, 'child_particles', ()) or ())
                total = n_par + n_child \
                    if str(getattr(st_, 'child_type', 'NONE')) != 'NONE' \
                    and n_child else n_par
                if total == 0:
                    continue
                strands = []
                uv_roots = []
                mod = next((m for m in getattr(ob, 'modifiers', ())
                            if getattr(m, 'type', '')
                            == 'PARTICLE_SYSTEM'
                            and getattr(m, 'particle_system', None)
                            and m.particle_system.name == ps.name),
                           None)
                for i in range(total):
                    pts = []
                    for k in range(steps):
                        co = ps.co_hair(ob, particle_no=i, step=k)
                        pts.append((co[0], co[1], co[2]))
                    P = np.asarray(pts, np.float32)
                    if not np.isfinite(P).all() or \
                            float(np.abs(np.diff(P, axis=0)).sum()) \
                            < 1e-9:
                        continue
                    strands.append(P)
                    uvr = None
                    if mod is not None and i < n_par:
                        try:
                            uvr = tuple(ps.uv_on_emitter(
                                mod, particle=ps.particles[i],
                                particle_no=i, uv_no=0))[:2]
                        except Exception:                       # noqa: BLE001
                            uvr = None
                    uv_roots.append(uvr if uvr is not None
                                    else (float(i) / max(total, 1), 0.0))
                if not strands:
                    continue
                rscale = float(getattr(st_, 'radius_scale', 0.01)
                               or 0.01)
                root_w = float(getattr(st_, 'root_radius', 1.0)
                               or 1.0) * rscale
                tip_w = float(getattr(st_, 'tip_radius', 0.0)
                              or 0.0) * rscale
                mslot = int(getattr(st_, 'material', 1)) - 1
                slots = list(getattr(ob, 'material_slots', ()) or ())
                mat = slots[mslot].material \
                    if 0 <= mslot < len(slots) else None
                _push_part(strands, (root_w, tip_w), uv_roots, mat, ob,
                           f'{ob.name}/{ps.name}')
            except Exception as exc:                            # noqa: BLE001
                warnings.append(
                    f"hair system on '{getattr(ob, 'name', '?')}' could "
                    f"not be exported ({type(exc).__name__}: {exc})")

        # ---- Curves-object hair (the sculptable kind) ----
        if getattr(ob, 'type', '') == 'CURVES':
            try:
                cd = ob.data
                pos_attr = cd.attributes.get('position')
                npts = len(pos_attr.data)
                co = np.empty(npts * 3, np.float32)
                pos_attr.data.foreach_get('vector', co)
                co = co.reshape(-1, 3)
                mw = np.asarray(inst.matrix_world, np.float32)
                co = (co @ mw[:3, :3].T + mw[:3, 3]).astype(np.float32)
                ncur = len(getattr(cd, 'curves', ()) or ())
                offs = np.empty(ncur + 1, np.int32)
                try:
                    cd.curve_offset_data.foreach_get('value', offs)
                except Exception:                               # noqa: BLE001
                    counts = npts // max(ncur, 1)
                    offs = (np.arange(ncur + 1) * counts).astype(np.int32)
                strands = [co[offs[i]:offs[i + 1]]
                           for i in range(ncur)
                           if offs[i + 1] - offs[i] >= 2]
                rad = 0.005
                try:
                    r_attr = cd.attributes.get('radius')
                    if r_attr is not None and len(r_attr.data):
                        rr = np.empty(len(r_attr.data), np.float32)
                        r_attr.data.foreach_get('value', rr)
                        rad = float(np.median(rr)) or 0.005
                except Exception:                               # noqa: BLE001
                    pass
                slots = list(getattr(ob, 'material_slots', ()) or ())
                mat = slots[0].material if slots else None
                _push_part(strands, (rad * 2.0, rad * 0.4), None, mat,
                           ob, f'{ob.name}/curves')
            except Exception as exc:                            # noqa: BLE001
                warnings.append(
                    f"hair curves '{getattr(ob, 'name', '?')}' could "
                    f"not be exported ({type(exc).__name__}: {exc})")


def _collect_extra_halos(depsgraph, mat_lookup, materials, images,
                         halo_groups, warnings, space=None):
    """Particles and point clouds as halos, API-guarded.

    BI rendered particles through the same halo road when their
    material was a halo. Blender 5.x may or may not still carry the
    legacy particle API, so every touch is getattr-guarded: if the
    API is gone this collects nothing and says nothing. Point-cloud
    objects contribute their points the same way."""
    import numpy as _np
    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob is None or not getattr(inst, 'show_self', True):
            continue
        if not compat.in_view(inst, space):
            continue
        mw = _np.asarray(inst.matrix_world, _np.float32)
        # ---- legacy particle systems ----
        for ps in (getattr(ob, 'particle_systems', None) or ()):
            try:
                st_ = ps.settings
                mslot = int(getattr(st_, 'material', 1)) - 1
                slots = list(getattr(ob, 'material_slots', ()) or ())
                mat = slots[mslot].material if 0 <= mslot < len(slots) \
                    else None
                if not material_is_halo(mat):
                    continue
                alive = [p for p in ps.particles
                         if getattr(p, 'alive_state', 'ALIVE') == 'ALIVE']
                locs = [tuple(p.location) for p in alive]
                if not locs:
                    continue
                key = mat.name_full
                if key not in mat_lookup:
                    mat_lookup[key] = len(materials)
                    materials.append(export_material(mat, images,
                                                     warnings))
                mi = mat_lookup[key]
                spec = materials[mi].halo or {}
                pos = _np.asarray(locs, _np.float32)
                n = pos.shape[0]
                base = int(spec.get('seed', 0))
                # R253: Particle Info > Size on the node's Size socket
                _sz = None
                if _halo_size_source(mat) == ('PARTICLE',):
                    try:
                        _sz = _np.asarray([float(p.size) for p in alive],
                                          _np.float32)
                    except Exception:                       # noqa: BLE001
                        _sz = None
                halo_groups.append({
                    'mat': mi, 'pos': pos,
                    'seeds': (base + _np.arange(n, dtype=_np.int64))
                             % 256,
                    'sizes': _sz,
                    'normals': None})
            except Exception:                                   # noqa: BLE001
                continue
        # ---- point clouds ----
        if getattr(ob, 'type', '') == 'POINTCLOUD':
            try:
                slots = list(getattr(ob, 'material_slots', ()) or ())
                mat = slots[0].material if slots else None
                if not material_is_halo(mat):
                    continue
                attr = ob.data.attributes.get('position')
                n = len(attr.data)
                co = _np.empty(n * 3, _np.float32)
                attr.data.foreach_get('vector', co)
                pos = (co.reshape(-1, 3) @ mw[:3, :3].T
                       + mw[:3, 3]).astype(_np.float32)
                key = mat.name_full
                if key not in mat_lookup:
                    mat_lookup[key] = len(materials)
                    materials.append(export_material(mat, images,
                                                     warnings))
                mi = mat_lookup[key]
                spec = materials[mi].halo or {}
                base = int(spec.get('seed', 0))
                # R253: a point attribute on the cloud sizes each glow
                _sz = None
                _src = _halo_size_source(mat)
                if _src is not None:
                    _sz = _halo_sizes_from(ob.data, _src, n, warnings)
                halo_groups.append({
                    'mat': mi, 'pos': pos,
                    'seeds': (base + _np.arange(n, dtype=_np.int64))
                             % 256,
                    'sizes': _sz,
                    'normals': None})
            except Exception:                                   # noqa: BLE001
                continue


def _world_image(hs, attr, images):
    """R253: one world-side image slot as the exporter carries
    env_image: the datablock's pixels into `images[name_full]` once
    (Linear) and the ImageBuffer back, or None without a datablock or
    its pixels."""
    img = getattr(hs, attr, None)
    if img is None:
        return None
    key = img.name_full
    if key not in images:
        px = compat.image_pixels(img)
        if px is not None:
            images[key] = ImageBuffer(name=key, pixels=px,
                                      colorspace='Linear')
    return images.get(key)


def export_scene(depsgraph, settings, warnings=None, space=None):
    """Evaluated depsgraph -> Scene.

    `space` (R254): the SpaceView3D of the rendered viewport this export
    is for, or None. A VIEWPORT depsgraph keeps an object whose collection
    was hidden with the outliner's eye, or that Local View left out, with
    show_self True; what says it is hidden is the per-viewport test
    Blender's own engines make (compat.in_view), so every instance loop
    below asks it. F12 passes no space and keeps its own rule (show_self
    of the RENDER depsgraph: hide_render decides)."""
    import time as _time
    warnings = warnings if warnings is not None else []
    bscene = depsgraph.scene
    # R255 (second review): the pixel cache's bound is applied between
    # exports, never during one (compat._PIXEL_BYTES)
    compat.image_export_begins()
    images = {}
    materials = []
    mat_lookup = {}
    objects = []
    lights = []
    parts = []
    halo_groups = []
    _t_all = _time.perf_counter()
    _sp = {'mesh_ms': 0.0, 'mat_ms': 0.0, 'meshes': 0, 'mats': 0,
           'cached': 0, 'cached_ms': 0.0, 'cached_dup': 0}

    # R171/R172: the mesh export cache -- see the block above EXPORT_SPLIT
    # R173: Simplify is fingerprinted here, not trusted to update reports
    global _SCENE_GEO_SIG, _DIRTY_ALL, _DIRTY_ALL_BY
    _sig = _scene_geo_sig(bscene)
    if _CACHE_ARMED and _SCENE_GEO_SIG is not None \
            and _sig != _SCENE_GEO_SIG:
        _DIRTY_ALL = True
        _DIRTY_ALL_BY = 'simplify'
    _SCENE_GEO_SIG = _sig
    _dg_mode = str(getattr(depsgraph, 'mode', 'VIEWPORT'))
    _dirt_all_by, _dirt_objs, _dirt_data = _cache_scrub(_dg_mode)
    _sp['dirt_all'] = _dirt_all_by or ''
    _sp['dirt_n'] = _dirt_objs + _dirt_data
    _view = space if _dg_mode == 'VIEWPORT' else None
    _cache_on = _CACHE_ARMED and not _DIRTY_ALL
    _touched = set()          # keys stored or reused THIS export
    retries = []

    def _cache_key(orig, matrix):
        tok = _obj_token(orig)
        if tok is None:
            return None
        try:
            return (tok, _dg_mode,
                    np.asarray(matrix, np.float32).tobytes())
        except Exception:                                       # noqa: BLE001
            return None

    def _skip(orig, matrix):
        if not _cache_on:
            return False
        k = _cache_key(orig, matrix)
        return k is not None and k in _MESH_CACHE

    # consumed lazily on purpose: the generator frees each converted mesh on
    # the way to the next one, and wrapping it in list() would read every one
    # of them after it had been freed. See compat.evaluated_meshes.
    for ob, me, matrix, temp in compat.evaluated_meshes(depsgraph,
                                                        skip=_skip,
                                                        space=_view):
        if me is None:
            # the skip path: this object was never evaluated -- serve its
            # arrays from the cache. Materials still export FRESH every
            # frame (they are cheap and they are what the user tweaks
            # between renders); only the per-mesh foreach_get walls skip.
            k = _cache_key(getattr(ob, 'original', None) or ob, matrix)
            ent = _MESH_CACHE.get(k) if k is not None else None
            if ent is None:                     # cannot happen; stay safe
                continue
            _MESH_CACHE[k] = _MESH_CACHE.pop(k)             # LRU touch
            _t0 = _time.perf_counter()
            ok = True
            for key in ent['slot_keys']:
                if key in mat_lookup:
                    continue
                m_db = None
                if key != '__default__':
                    m_db = _material_by_key(key, depsgraph)
                    if m_db is None:
                        ok = False
                        break
                mat_lookup[key] = len(materials)
                materials.append(export_material(m_db, images, warnings))
                _sp['mats'] += 1
            _sp['mat_ms'] += (_time.perf_counter() - _t0) * 1000.0
            obj_index = len(objects)
            if not ok:
                # a stored slot name no longer names a material (renamed
                # since the store): the only exact answer is the live
                # path, run after the loop in the position reserved here
                retries.append((len(parts), obj_index, ob, matrix,
                                compat.LAST_INSTANCER[0]))
                parts.append(None)
                objects.append(None)
                continue
            _t0 = _time.perf_counter()
            remap = np.array([mat_lookup[kk] for kk in ent['slot_keys']],
                             np.int32)
            data = dict(ent['data'])
            data['uv_names'] = list(data['uv_names'])
            raw = ent['raw_mat']
            data['mat_index'] = remap[np.clip(raw, 0, len(remap) - 1)]
            data['obj_index'] = np.full(len(raw), obj_index, np.int32)
            parts.append(data)
            if ent.get('halos'):
                halo_groups += _halo_groups_from(ent['halos'], remap,
                                                 materials)
            # R178: the ObjectInfo fields are read FRESH from the
            # evaluated object -- an evaluated_get is a pointer lookup,
            # and six RNA reads per object cost ~1 ms for a whole
            # scene. This is what lets Collection and ViewLayer updates
            # be ignored above: a holdout toggle, a colour edit or a
            # visibility flag lands here every frame regardless of any
            # dirt. The stored snapshot remains the fallback for
            # environments without evaluated_get.
            info = ent['info']
            try:
                getter = getattr(ob, 'evaluated_get', None)
                _ev = getter(depsgraph) if getter is not None else ob
                info = _info_snapshot(_ev)
            except Exception:                                   # noqa: BLE001
                pass
            # R253: the texture space rides the cached 'data'
            objects.append(_info_object(info, matrix,
                                        data.get('gen_bounds'),
                                        compat.LAST_INSTANCER[0]))
            _sp['cached_ms'] += (_time.perf_counter() - _t0) * 1000.0
            _sp['cached'] += 1
            if k in _touched:
                # the same object at the same matrix TWICE in one frame
                # (an instance overlapping its original): a same-frame
                # dup -- the instrument separates these from real warmth
                _sp['cached_dup'] += 1
            _touched.add(k)
            continue
        try:
            slots = list(me.materials) if me.materials else [None]
            _t0 = _time.perf_counter()
            for slot in slots:
                key = slot.name_full if slot else '__default__'
                if key not in mat_lookup:
                    mat_lookup[key] = len(materials)
                    materials.append(export_material(slot, images, warnings))
                    _sp['mats'] += 1
            _sp['mat_ms'] += (_time.perf_counter() - _t0) * 1000.0
            remap = np.array([mat_lookup[(s.name_full if s else '__default__')]
                              for s in slots], np.int32)
            obj_index = len(objects)
            _t0 = _time.perf_counter()
            data = _mesh_arrays(me, matrix, 0, obj_index)
            _check_fur_strand_health(ob, me, data, warnings)
            halo_pts = _collect_halo_points(me, matrix, slots, warnings)
            _sp['mesh_ms'] += (_time.perf_counter() - _t0) * 1000.0
            _sp['meshes'] += 1
        except Exception as exc:                                # noqa: BLE001
            # one object that will not convert is not a reason to lose the
            # frame. Say which one it was, in the console and in the UI, and
            # carry on with the rest of the scene.
            import traceback
            traceback.print_exc()
            warnings.append(f"{_kind(ob)} '{getattr(ob, 'name', '?')}' could "
                            f"not be exported ({type(exc).__name__}: {exc}) "
                            f"and is missing from the render")
            continue
        if halo_pts:
            halo_groups += _halo_groups_from(halo_pts, remap, materials)
        if data is None:
            if halo_pts:
                # a mesh of nothing but vertices wearing a halo
                # material IS a render -- the classic sparkle object
                continue
            if getattr(ob, 'type', 'MESH') in compat.ALLOCATING_TYPES:
                # the usual reason a text object is invisible: it converted,
                # but to outlines rather than to faces
                warnings.append(
                    f"{_kind(ob)} '{ob.name}' has no faces to render. Give it "
                    f"a Fill Mode (Object Data ▸ Geometry) or an Extrude, or "
                    f"convert it to a mesh")
            continue
        info = _info_snapshot(ob)
        if _cache_on:
            # store BEFORE the in-place remap below: raw_mat is the
            # pre-remap slot-index array, and the shared 'data' arrays
            # exclude the two that are rebuilt per reuse
            _orig = getattr(ob, 'original', None) or ob
            _ck = _cache_key(_orig, matrix)
            if _ck is not None:
                _cache_store(_ck, {
                    'data': {kk: vv for kk, vv in data.items()
                             if kk not in ('mat_index', 'obj_index')},
                    'raw_mat': data['mat_index'].copy(),
                    'slot_keys': [(s.name_full if s else '__default__')
                                  for s in slots],
                    'data_uid': getattr(getattr(_orig, 'data', None),
                                        'session_uid', None),
                    'halos': halo_pts,
                    'info': info})
                _touched.add(_ck)
        idx = np.clip(data['mat_index'], 0, len(remap) - 1)
        data['mat_index'] = remap[idx]
        parts.append(data)
        objects.append(_info_object(info, matrix, data.get('gen_bounds'),
                                    compat.LAST_INSTANCER[0]))

    # the RETRY pass: cached entries whose stored slot names went
    # unresolvable (a material rename). One live re-export each, one at a
    # time AFTER the generator has closed (its finally already freed the
    # last mesh, so the to_mesh lifetime rules hold), into the exact
    # parts/objects positions the loop reserved -- object numbering and
    # every later object's baked obj_index stay identical to a fully
    # live export.
    for i_part, obj_index, r_ob, r_matrix, r_inst_by in retries:
        data = None
        info = None
        ev = None
        try:
            getter = getattr(r_ob, 'evaluated_get', None)
            ev = getter(depsgraph) if getter is not None else r_ob
            me = ev.to_mesh()
            r_halo_pts = None
            if me is not None:
                slots = list(me.materials) if me.materials else [None]
                _t0 = _time.perf_counter()
                for slot in slots:
                    key = slot.name_full if slot else '__default__'
                    if key not in mat_lookup:
                        mat_lookup[key] = len(materials)
                        materials.append(
                            export_material(slot, images, warnings))
                        _sp['mats'] += 1
                _sp['mat_ms'] += (_time.perf_counter() - _t0) * 1000.0
                remap = np.array(
                    [mat_lookup[(s.name_full if s else '__default__')]
                     for s in slots], np.int32)
                _t0 = _time.perf_counter()
                data = _mesh_arrays(me, r_matrix, 0, obj_index)
                r_halo_pts = _collect_halo_points(me, r_matrix, slots,
                                                  warnings)
                if r_halo_pts:
                    halo_groups += _halo_groups_from(r_halo_pts, remap,
                                                     materials)
                _sp['mesh_ms'] += (_time.perf_counter() - _t0) * 1000.0
                _sp['meshes'] += 1
                info = _info_snapshot(ev)
                if data is not None:
                    if _cache_on:
                        # refresh the entry so the NEXT frame resolves
                        _rorig = getattr(ev, 'original', None) or r_ob
                        _ck = _cache_key(_rorig, r_matrix)
                        if _ck is not None:
                            _cache_store(_ck, {
                                'data': {kk: vv for kk, vv in data.items()
                                         if kk not in ('mat_index',
                                                       'obj_index')},
                                'raw_mat': data['mat_index'].copy(),
                                'slot_keys': [(s.name_full if s
                                               else '__default__')
                                              for s in slots],
                                'data_uid': getattr(
                                    getattr(_rorig, 'data', None),
                                    'session_uid', None),
                                'info': info})
                            _touched.add(_ck)
                    idx = np.clip(data['mat_index'], 0, len(remap) - 1)
                    data['mat_index'] = remap[idx]
        except Exception as exc:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            warnings.append(f"{_kind(r_ob)} '{getattr(r_ob, 'name', '?')}' "
                            f"could not be exported ({type(exc).__name__}: "
                            f"{exc}) and is missing from the render")
        finally:
            if ev is not None:
                compat.free_mesh(ev)
        if info is None:
            info = _info_snapshot(r_ob)
        parts[i_part] = data if data is not None else _empty_part()
        objects[obj_index] = _info_object(info, r_matrix,
                                          (data or {}).get('gen_bounds'),
                                          r_inst_by)

    # R172: the stale sweep. Keys nobody visits again -- an instancer
    # empty dragged through fifty matrices, a scene emptied out -- used
    # to pile into a fixed cap whose LRU then evicted the OTHER pool
    # (the field's viewport churn silently wiped the F12 pool: '21
    # cached' where 171 should have been). Now each export sweeps ITS
    # OWN mode's untouched entries once they outnumber the live set 2:1
    # -- the other mode's pool is never touched, and the 2x hysteresis
    # spares alternating view layers the worst of it.
    if _cache_on and _touched:
        _mode_keys = [k for k in _MESH_CACHE if k[1] == _dg_mode]
        if len(_mode_keys) > 2 * len(_touched):
            for k in _mode_keys:
                if k not in _touched:
                    _cache_pop(k)

    for name, kind in compat.unconvertible(depsgraph, space=_view):
        warnings.append(f"{_KINDS.get(kind, kind.title())} '{name}' is not a "
                        f"surface Halcyon can render. Convert it to a mesh "
                        f"to include it")

    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob is None or ob.type != 'LIGHT' or not inst.show_self:
            continue
        if not compat.in_view(inst, _view):
            continue
        lights.append(export_light(ob, inst.matrix_world,
                                   bscene.unit_settings.scale_length))

    # R191: particles and point clouds wearing halo materials
    try:
        _collect_extra_halos(depsgraph, mat_lookup, materials, images,
                             halo_groups, warnings, space=_view)
    except Exception:                                           # noqa: BLE001
        pass

    # R208: hair -- particle-system strands and Curves objects become
    # camera-facing ribbons wearing a strand-flagged material clone
    _parts_before_hair = len(parts)
    try:
        _collect_hair_parts(depsgraph, bscene, mat_lookup, materials,
                            images, objects, parts, warnings, space=_view)
    except Exception:                                           # noqa: BLE001
        pass
    # R255 (review): hair is built FACING the scene camera's position
    # (core/geometry.hair_ribbons takes the eye), so a mesh that holds a
    # strand depends on where that camera stood at export
    hair_built = len(parts) > _parts_before_hair

    # light linking is authored by object name; resolve to the indices the
    # renderer works in, now that every object has one. R254: AFTER the
    # hair parts (a strand row carries its emitter's name, so the hair
    # of a linked object is linked with it -- the resolver used to run
    # before those rows existed)
    _resolve_links(lights, objects)

    _t0 = _time.perf_counter()
    mesh = _concat([p for p in parts if p is not None])
    _sp['concat_ms'] = (_time.perf_counter() - _t0) * 1000.0

    # R251 C020/C036: the authored shadow volumes leave the surface mesh
    # HERE, once, on the merged mesh with its FINAL global mat_index (the
    # per-object cache stores data without mat_index and remaps at every
    # export, so a split at the _mesh_arrays sites would freeze the role)
    shadow_volumes = _split_volumes(mesh, materials, objects)

    # R191: a halo material draws NO faces -- 2.79 turned the mesh into
    # halos and never converted its geometry. Drop the soup triangles
    # wearing a halo material (vertices stay; unreferenced is harmless)
    if halo_groups and mesh is not None and \
            getattr(mesh, 'tris', None) is not None and len(mesh.tris):
        _is_halo = np.array([1 if getattr(m, 'halo', None) else 0
                             for m in materials], bool)
        if _is_halo.any():
            _keep = ~_is_halo[np.clip(mesh.mat_index, 0,
                                      len(materials) - 1)]
            if not _keep.all():
                mesh.tris = mesh.tris[_keep]
                mesh.mat_index = mesh.mat_index[_keep]
                mesh.obj_index = mesh.obj_index[_keep]
                if getattr(mesh, 'face_normals', None) is not None:
                    mesh.face_normals = mesh.face_normals[_keep]
                if getattr(mesh, 'smooth', None) is not None:
                    mesh.smooth = mesh.smooth[_keep]

    cam_ob = bscene.camera
    camera = Camera()
    if cam_ob is not None:
        cam = cam_ob.data
        # R205: strip object scale from the camera at the source. A
        # camera under a scaled import rig ($$$DUMMY chains) carries the
        # parents' unit scale in matrix_world; the picture composes the
        # same but fog, clip and depth of field read distances
        # multiplied by the inverse scale -- the field's pagoda drowned
        # in fog colour on F12 while the viewport (whose camera-view
        # matrix Blender keeps rigid) looked right. Blender's renderers
        # ignore camera scale; Halcyon does too, saying so once.
        _raw_mw = np.asarray(cam_ob.matrix_world, np.float32)
        from .core import mathx as _mx
        camera.matrix_world = _mx.rigid_camera_matrix(_raw_mw)
        if camera.matrix_world is not _raw_mw:
            _sc = np.sqrt((_raw_mw[:3, :3] ** 2).sum(axis=0))
            print(f"[Halcyon] camera '{getattr(cam_ob, 'name', '?')}' "
                  f"carries object scale ~{float(_sc.mean()):.4g} from "
                  "its parents; ignored for rendering (fog, clip and "
                  "depth of field read true distances), exactly as "
                  "Blender's own renderers do")
        camera.type = cam.type
        camera.lens = float(getattr(cam, 'lens', 50.0))
        camera.sensor = float(getattr(cam, 'sensor_width', 36.0))
        camera.clip_start = float(cam.clip_start)
        camera.clip_end = float(cam.clip_end)
        camera.ortho_scale = float(getattr(cam, 'ortho_scale', 6.0))
        camera.shift_x = float(cam.shift_x)
        camera.shift_y = float(cam.shift_y)
        camera.dof = bool(getattr(cam.dof, 'use_dof', False))
        # R251 C098: the lens-pass road reads the camera's own f-number
        camera.fstop = float(getattr(cam.dof, 'aperture_fstop', 2.8))
        camera.focus_distance = float(getattr(cam.dof, 'focus_distance', 5.0))
        camera.projection = _projection_from_camera(cam_ob, depsgraph, settings)

    world = World()
    bw = bscene.world
    if bw is not None:
        hs = getattr(bw, 'halcyon', None)
        try:
            world.color = tuple(bw.color[:3])
        except Exception:                                       # noqa: BLE001
            pass
        if hs is not None:
            import dataclasses as _dc
            for f in _dc.fields(World):
                if f.name in ('graph', 'env_image', 'mist', 'mist_start',
                              'mist_depth', 'mist_color', 'mist_falloff',
                              'mist_intensity', 'ground_image',
                              # R253 (review): the world tree's compiled
                              # programs (filed with the graph, below)
                              'programs',
                              # R253: the six cube-map slots (loaded below)
                              'cube_image_px', 'cube_image_nx',
                              'cube_image_py', 'cube_image_ny',
                              'cube_image_pz', 'cube_image_nz'):
                    continue
                if hasattr(hs, f.name):
                    v = getattr(hs, f.name)
                    setattr(world, f.name, tuple(v)
                            if isinstance(f.default, tuple) else v)
            img = getattr(hs, 'env_image', None)
            if img is not None:
                key = img.name_full
                if key not in images:
                    px = compat.image_pixels(img)
                    if px is not None:
                        images[key] = ImageBuffer(name=key, pixels=px,
                                                  colorspace='Linear')
                world.env_image = images.get(key)
            # R251 C048: the Mode 7 map, an image datablock like env_image
            img7 = getattr(hs, 'ground_image', None)
            if img7 is not None:
                key = img7.name_full
                if key not in images:
                    px = compat.image_pixels(img7)
                    if px is not None:
                        images[key] = ImageBuffer(name=key, pixels=px,
                                                  colorspace='Linear')
                world.ground_image = images.get(key)
            # R253: the six cube-map face slots -- the env_image road six
            # times (Linear, like env_image: the sky is not a colour-managed
            # albedo), each on the World by the slot's own name
            for _slot in ('px', 'nx', 'py', 'ny', 'pz', 'nz'):
                setattr(world, f'cube_image_{_slot}',
                        _world_image(hs, f'cube_image_{_slot}', images))
            # R251 C038: the rear-plane depth bitmap -- the red channel of
            # a float Z pass in Non-Color space (an 8-bit or colour-managed
            # image is not a distance)
            imgd = getattr(hs, 'backdrop_depth_image', None)
            if imgd is not None:
                _cs = getattr(getattr(imgd, 'colorspace_settings', None),
                              'name', '')
                if not bool(getattr(imgd, 'is_float', False)) or \
                        str(_cs) != 'Non-Color':
                    print('[Halcyon] Backdrop Depth ignored: the image must '
                          'be a float Z pass in Non-Color space (an 8-bit '
                          'or colour-managed image is not a distance)')
                else:
                    pxd = compat.image_pixels(imgd)
                    if pxd is not None:
                        world.backdrop_depth = np.ascontiguousarray(
                            np.asarray(pxd, np.float32)[:, :, 0])
                        world.backdrop_offset = (
                            int(getattr(hs, 'backdrop_offset_x', 0)),
                            int(getattr(hs, 'backdrop_offset_y', 0)))
            # R203: the material-ground road -- the picked material's
            # tree serialized onto the world, programs beside it, so
            # the bpy-free plane can wear it
            gm = getattr(hs, 'ground_material', None)
            if gm is not None and str(world.ground_mode) == 'MATERIAL':
                try:
                    if compat.uses_nodes(gm) and gm.node_tree:
                        progs = {}
                        world.ground_graph = serialize_tree(
                            gm.node_tree, images, progs, warnings)
                        world.ground_programs = progs
                except Exception:                               # noqa: BLE001
                    warnings.append(
                        f"Ground material '{gm.name}' could not "
                        "serialize; the plane falls back to Solid")
        if compat.uses_nodes(bw) and bw.node_tree:
            # R253 (review): the programs the world tree's Coded Shaders
            # compile to ride beside the graph, as a material's and the
            # ground material's do. This call handed serialize_tree a
            # throwaway dict: _node_props compiled every program into it,
            # filed under the node's graph id, and the dict was dropped on
            # the next line -- the sky read zeros (core/render.world_color)
            progs = {}
            world.graph = serialize_tree(bw.node_tree, images, progs, warnings)
            world.programs = progs
    if bscene.render.use_freestyle:
        warnings.append("Freestyle is not supported; use the Wireframe shader instead")

    # a UV Map node referencing a layer name outside the merged pair:
    # if some object carries that name as its SECOND layer, promote it
    # into slot 1 -- each object's uvs2 rows are its own second layer,
    # so the by-name lookup lands on the right DATA (the field's
    # 'Blood' splatters, present on one head mesh only)
    try:
        pairs = getattr(mesh, 'uv_name_pairs', None) or []
        have = set(mesh.uv_names or ())
        wanted = set()
        for m in materials:
            for node in ((getattr(m, 'graph', None) or {})
                         .get('nodes', {})).values():
                if node.get('bl_idname') == 'ShaderNodeUVMap':
                    nm = (node.get('props') or {}).get('uv_map')
                    if nm:
                        wanted.add(str(nm))
        for nm in sorted(wanted - have):
            if any(len(p) > 1 and p[1] == nm for p in pairs):
                names = list(mesh.uv_names or [''])
                while len(names) < 2:
                    names.append('')
                names[1] = nm
                mesh.uv_names = names
                break
    except Exception:                                           # noqa: BLE001
        pass

    sc = Scene(mesh=mesh, materials=materials or [Material()], objects=objects,
               shadow_volumes=shadow_volumes,
               lights=lights, camera=camera, world=world, settings=settings,
               frame=bscene.frame_current, fps=bscene.render.fps,
               time=scene_time(bscene))
    # A material's `index` is its place in this list: the number the merged
    # mesh carries for its triangles (mat_index, through every remap above),
    # a halo group for its points ('mat'), the passes for IndexMA. Numbered
    # HERE, once, where the list becomes the scene's -- a material is
    # appended at six sites above (a mesh's slots live, cached and retried,
    # a hair strand's clone, a particle system's and a point cloud's halo),
    # each of them once per material however many objects wear it
    # (mat_lookup), and nothing reorders the list after an append. Through
    # 1.92 nothing set it: every exported material carried the dataclass's
    # 0, and the CPU light loop, which found a scatter tree and the SDF
    # face frame by it, found the first material's for all of them.
    for _place, _m in enumerate(sc.materials):
        _m.index = _place
    sc.halos = halo_groups or None
    sc.images = images
    sc.warnings = warnings
    # R254: what these materials bake of the lamps (export_lights_into)
    sc.lamp_bound = _lamp_bound(list(materials) + [world])
    # R255: ... and whether any of them holds a camera's frame.
    # (Review: or the MESH does. With hair in it a camera move changes
    # the export -- the ribbons turn -- and the first form of this flag,
    # which looked at materials only, let the viewport keep ribbons that
    # faced where the camera used to be: edge-on after a quarter turn
    # under Lock Camera to View, on both devices, while an F12 from the
    # same camera drew them full width.)
    sc.camera_bound = _camera_bound(list(materials) + [world]) \
        or hair_built
    # ... and the eye they were turned to (hair_eye_moved)
    sc.hair_eye = hair_eye(bscene) if hair_built else None
    # R170: the export split -- at 0.36s of a 0.75s warm F12, "export"
    # is a number and a split is a diagnosis (engine prints it)
    _sp['total_ms'] = (_time.perf_counter() - _t_all) * 1000.0
    _sp['other_ms'] = max(_sp['total_ms'] - _sp['mesh_ms']
                          - _sp['mat_ms'] - _sp.get('concat_ms', 0.0)
                          - _sp.get('cached_ms', 0.0), 0.0)
    EXPORT_SPLIT.clear()
    EXPORT_SPLIT.update(_sp)
    return sc


def _projection_from_camera(cam_ob, depsgraph, settings):
    """Blender's own projection matrix, so framing matches the viewport exactly.

    `calc_matrix_camera` is C code that dereferences the depsgraph it is handed.
    Passing None segfaults the whole process, and a segfault cannot be caught by
    try/except -- so the guard has to happen before the call, not around it.
    The previous version fished a depsgraph out of `scene.view_layers[0]`, which
    is NULL during a material preview render. That was the crash.
    """
    if depsgraph is None or cam_ob is None:
        return None
    if not hasattr(cam_ob, 'calc_matrix_camera'):
        return None
    w = max(int(settings.resolution_x), 1)
    h = max(int(settings.resolution_y), 1)
    try:
        m = cam_ob.calc_matrix_camera(depsgraph, x=w, y=h,
                                      scale_x=float(settings.pixel_aspect_x),
                                      scale_y=float(settings.pixel_aspect_y))
        return np.asarray(m, np.float32)
    except Exception:                                           # noqa: BLE001
        return None


def _split_volumes(mesh, materials, objects):
    """R251 C020/C036: pull every volume-role material's triangles OUT of
    the merged mesh into Scene.shadow_volumes entries (one per (object,
    material) pair, object order then material order) and compact the
    corner arrays to the corners the kept triangles reference -- so a
    volume never touches the surface mesh, not even its bounds (an
    unreferenced far corner would coarsen every shadow map's texel).
    Returns the list; the mesh is edited in place."""
    vols = []
    if mesh is None or getattr(mesh, 'tris', None) is None or \
            not len(mesh.tris) or not materials or \
            getattr(mesh, 'mat_index', None) is None:
        return vols
    roles = np.array([str(getattr(m, 'volume_role', 'NONE') or 'NONE')
                      for m in materials])
    mi_all = np.clip(mesh.mat_index, 0, len(materials) - 1)
    vol = roles[mi_all] != 'NONE'
    if not vol.any():
        return vols
    oi_all = mesh.obj_index if getattr(mesh, 'obj_index', None) is not None \
        else np.zeros(len(mesh.tris), np.int32)
    pairs = sorted({(int(o), int(m))
                    for o, m in zip(oi_all[vol], mi_all[vol])})
    for oi, mi in pairs:
        sel = vol & (oi_all == oi) & (mi_all == mi)
        t = mesh.tris[sel]
        used, inv = np.unique(t.ravel(), return_inverse=True)
        mat = materials[mi]
        name = objects[oi].name if objects and 0 <= oi < len(objects) \
            else f'object {oi}'
        vols.append({
            'name': str(name),
            'verts': np.ascontiguousarray(mesh.verts[used], np.float32),
            'tris': inv.reshape(t.shape).astype(np.int32),
            'role': str(mat.volume_role),
            'polygon_id': int(getattr(mat, 'polygon_id', 0)),
            'alpha': int(getattr(mat, 'shadow_alpha', 16)),
            'color': tuple(float(v) for v in
                           (getattr(mat, 'diffuse', None) or (0.8, 0.8, 0.8))[:3]),
        })
    keep = ~vol
    for name in ('tris', 'mat_index', 'obj_index', 'face_normals', 'smooth',
                 'ink_tri_mask'):
        a = getattr(mesh, name, None)
        if a is not None and len(a) == keep.size:
            setattr(mesh, name, a[keep])
    keep_v = np.zeros(mesh.verts.shape[0], bool)
    if len(mesh.tris):
        keep_v[mesh.tris.ravel()] = True
    idx = np.cumsum(keep_v) - 1
    if len(mesh.tris):
        mesh.tris = idx[mesh.tris].astype(np.int32)
    for name in ('verts', 'normals', 'uvs', 'uvs2', 'colors'):
        a = getattr(mesh, name, None)
        if a is not None and len(a) == keep_v.size:
            setattr(mesh, name, a[keep_v])
    return vols


def _concat(parts):
    mesh = MeshData()
    if not parts:
        mesh.verts = np.zeros((0, 3), np.float32)
        mesh.tris = np.zeros((0, 3), np.int32)
        mesh.face_normals = np.zeros((0, 3), np.float32)
        mesh.normals = np.zeros((0, 3), np.float32)
        mesh.uvs = np.zeros((0, 2), np.float32)
        mesh.colors = np.zeros((0, 4), np.float32)
        mesh.mat_index = np.zeros(0, np.int32)
        mesh.obj_index = np.zeros(0, np.int32)
        mesh.smooth = np.zeros(0, bool)
        return mesh
    base = 0
    V, N, U, U2, C, T, MI, OI, FN, S = ([] for _ in range(10))
    has_uv2 = any(p['uvs2'] is not None for p in parts)
    for p in parts:
        V.append(p['verts'])
        N.append(p['normals'])
        U.append(p['uvs'])
        if has_uv2:
            U2.append(p['uvs2'] if p['uvs2'] is not None else p['uvs'])
        C.append(p['colors'])
        T.append(p['tris'] + base)
        MI.append(p['mat_index'])
        OI.append(p['obj_index'])
        FN.append(p['face_normals'])
        S.append(p['smooth'])
        base += p['verts'].shape[0]
    mesh.verts = np.concatenate(V)
    mesh.normals = np.concatenate(N)
    mesh.uvs = np.concatenate(U)
    mesh.uvs2 = np.concatenate(U2) if has_uv2 else None
    # layer NAMES, first-seen: the UV Map node resolves by name on both
    # devices. Two sets travel -- the period dual-texture budget -- and
    # a mesh whose objects disagree about names keeps the first pair.
    # Every part's pair is kept alongside so the scene build can put a
    # NODE-REFERENCED second name (the field's 'Blood') into the slot.
    mesh.uv_names = next((p['uv_names'] for p in parts
                          if p.get('uv_names')), [])
    mesh.uv_name_pairs = [tuple(p['uv_names']) for p in parts
                          if p.get('uv_names')]
    # R246: the colour layer's name, first-seen, the same way
    mesh.color_name = next((p['color_name'] for p in parts
                            if p.get('color_name')), None)
    mesh.colors = np.concatenate(C)
    mesh.tris = np.concatenate(T)
    mesh.mat_index = np.concatenate(MI)
    mesh.obj_index = np.concatenate(OI)
    mesh.face_normals = np.concatenate(FN)
    mesh.smooth = np.concatenate(S)
    # R220: the marked-edge tri masks ride alongside like smooth --
    # per-tri, so no rebasing; .get() keeps parts from a pre-R220 mesh
    # cache legal, and a part without marks contributes zeros
    IM = [p.get('ink_tri_mask') for p in parts]
    if any(m is not None for m in IM):
        mesh.ink_tri_mask = np.concatenate(
            [m if m is not None
             else np.zeros(p['tris'].shape[0], np.uint8)
             for m, p in zip(IM, parts)])
    return mesh
