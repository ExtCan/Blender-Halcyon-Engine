"""Panels. Grouped the way the settings actually relate, not alphabetically."""

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy.types import Operator, Panel

from .core.settings import (RESOLUTION_GROUPS, RESOLUTION_PRESETS,
                            resolution_label)
from .presets.library import DEVICE_KEYS, PRESETS, apply_preset

ENGINE = 'HALCYON_RENDER'

# error-diffusion kernels, the ones the wavefront path accelerates
_DIFFUSION_KERNELS = {'FLOYD', 'JJN', 'STUCKI', 'ATKINSON', 'BURKES', 'SIERRA',
                      'SIERRA_LITE'}


class HalcyonPanel:
    COMPAT_ENGINES = {ENGINE}
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE


# ------------------------------------------------------------------ operators


def _poke_updated(context, *ids):
    """Tell Blender that `ids` changed, so the rendered view redraws NOW.

    A preset writes dozens of properties through plain setattr, and none of
    those writes tags the datablock for the depsgraph -- so a Bryce sky
    preset applied over a rendered viewport showed the OLD sky until the
    user nudged any slider (whose update callback finally did the tagging).
    Applying a preset must poke the same machinery a slider pokes.
    """
    for _id in ids:
        if _id is None:
            continue
        try:
            _id.update_tag()
        except Exception:                                       # noqa: BLE001
            pass
    try:
        scr = getattr(context, 'screen', None)
        for area in (scr.areas if scr else ()):
            area.tag_redraw()
    except Exception:                                           # noqa: BLE001
        pass


class HALCYON_OT_apply_preset(Operator):
    bl_idname = 'halcyon.apply_preset'
    bl_label = "Apply Preset"
    bl_description = "Load this renderer's settings over the current ones"
    bl_options = {'REGISTER', 'UNDO'}

    preset: StringProperty()

    reset: BoolProperty(
        name="Reset First", default=True,
        description="Return every setting to its default before applying, so "
                    "nothing carries over from the previous preset")

    def execute(self, context):
        import dataclasses

        from .core.settings import RenderSettings
        from .presets.library import PRESERVED

        key = self.preset or context.scene.halcyon.preset
        entry = PRESETS.get(key)
        if not entry:
            self.report({'ERROR'}, f"Unknown preset '{key}'")
            return {'CANCELLED'}
        hs = context.scene.halcyon

        if self.reset:
            # property_unset restores each property's registered default, which
            # is generated from the dataclass -- so this and the bpy-free
            # reset_settings() cannot disagree.
            for f in dataclasses.fields(RenderSettings):
                if f.name in PRESERVED or not hasattr(hs, f.name):
                    continue
                try:
                    hs.property_unset(f.name)
                except Exception:                               # noqa: BLE001
                    pass

        for name, value in entry['settings'].items():
            if name in DEVICE_KEYS:
                continue                # a look never chooses the device
            if not hasattr(hs, name):
                continue
            try:
                setattr(hs, name, value)
            except (TypeError, ValueError):
                pass
        r = context.scene.render
        if self.reset and 'resolution_x' not in entry['settings']:
            r.pixel_aspect_x = r.pixel_aspect_y = 1.0
        if 'resolution_x' in entry['settings']:
            r.resolution_x = entry['settings']['resolution_x']
            r.resolution_y = entry['settings']['resolution_y']
            r.resolution_percentage = 100
        if 'pixel_aspect_x' in entry['settings']:
            r.pixel_aspect_x = entry['settings']['pixel_aspect_x']
            r.pixel_aspect_y = entry['settings']['pixel_aspect_y']
        if entry['settings'].get('film_transparent') is not None:
            r.film_transparent = bool(entry['settings']['film_transparent'])
        # R253 (console presets): a preset's console_node hint points the
        # Game conversion's Console menu at the machine -- UI state only
        # (convert_console is not a RenderSettings field, so to_settings
        # and the frame are untouched)
        hint = entry.get('console_node')
        if hint:
            try:
                hs.convert_console = str(hint['console'])
            except (TypeError, ValueError, KeyError):
                pass
        _poke_updated(context, context.scene)
        self.report({'INFO'}, f"Applied {entry['label']}"
                              + (" (settings reset first)" if self.reset else ""))
        return {'FINISHED'}


class HALCYON_OT_set_resolution(Operator):
    bl_idname = 'halcyon.set_resolution'
    bl_label = "Set Resolution"
    bl_description = "Set the output resolution and pixel aspect to a period format"
    bl_options = {'REGISTER', 'UNDO'}

    key: EnumProperty(items=lambda self, ctx: [
        (k, resolution_label(k), f"{v[0]}x{v[1]}")
        for k, v in RESOLUTION_PRESETS.items()])

    def execute(self, context):
        entry = RESOLUTION_PRESETS.get(self.key)
        if not entry:
            return {'CANCELLED'}
        r = context.scene.render
        r.resolution_x = int(entry[0])
        r.resolution_y = int(entry[1])
        r.resolution_percentage = 100
        if len(entry) >= 4:
            r.pixel_aspect_x = float(entry[2])
            r.pixel_aspect_y = float(entry[3])
        return {'FINISHED'}


# -------------------------------------------------------------------- panels


FREE_DISCLAIMER = (
    "This Addon is and always will be free. If you paid for this, you were "
    "scammed. Please demand your money back and report the seller"
)


def draw_disclaimer(layout, width=58, boxed=True):
    """The anti-resale notice, wrapped to whatever panel it is drawn in."""
    target = layout.box() if boxed else layout
    col = target.column(align=True)
    col.scale_y = 0.85
    lines = _wrap(FREE_DISCLAIMER, width)
    for i, line in enumerate(lines):
        col.label(text=line, icon='ERROR' if i == 0 else 'BLANK1')
    return target


class HalcyonPreferences(bpy.types.AddonPreferences):
    """Shown in Preferences > Add-ons, which is where someone who installed a
    resold copy will actually look."""

    bl_idname = __package__

    debug_mode: BoolProperty(
        name="Developer Options", default=False,
        description="Show the diagnostic tools: render passes, the per-frame "
                    "timing breakdown, the scene dump and the experimental "
                    "worker pool. Off by default so they stay out of the way "
                    "of normal work")
    strict_nodes: BoolProperty(
        name="Strict Node Evaluation", default=False,
        description="Raise when a node fails instead of falling back to passing "
                    "its input through. The fallback still produces "
                    "plausible-looking output, which can hide a broken node for "
                    "a long time")

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        box.alert = True
        col = box.column(align=True)
        col.scale_y = 0.9
        for i, line in enumerate(_wrap(FREE_DISCLAIMER, 72)):
            col.label(text=line, icon='ERROR' if i == 0 else 'BLANK1')

        col = layout.column(align=True)
        col.label(text="Halcyon is licensed GPL-3.0-or-later, the same as "
                       "Blender itself.", icon='FILE_TEXT')
        col.label(text="You are free to use, modify and share it. Nobody is "
                       "entitled to charge you for it.", icon='BLANK1')
        layout.separator()
        col = layout.column(align=True)
        col.prop(self, 'debug_mode')
        sub = col.column(align=True)
        sub.active = self.debug_mode
        sub.prop(self, 'strict_nodes')
        if self.debug_mode:
            note = layout.row()
            note.active = False
            note.label(text="A Debug panel is now shown in Render Properties",
                       icon='INFO')
        layout.separator()
        row = layout.row()
        row.active = False
        row.label(text="Halcyon Render Engine "
                       + '.'.join(str(v) for v in _version()), icon='INFO')


def _version():
    from .version import version
    return version()


class HALCYON_OT_fix_view_transform(Operator):
    bl_idname = 'halcyon.fix_view_transform'
    bl_label = "Disable Blender's Color Management (Raw)"
    bl_description = ("Halcyon's output is display-referred and this panel "
                      "is its whole grading chain. ANY Blender view "
                      "transform regrades it a second time -- even "
                      "'Standard', which encodes for scene-linear data "
                      "and washes the render grey. Raw shows the "
                      "engine's pixels untouched")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from .engine import _pin_display
        _pin_display(context.scene)
        self.report({'INFO'}, "Blender color management disabled (Raw)")
        return {'FINISHED'}


class HALCYON_PT_presets(HalcyonPanel, Panel):
    bl_label = "Halcyon Presets"
    bl_context = "render"

    def draw(self, context):
        layout = self.layout
        hs = context.scene.halcyon
        # the device switch, first thing in render properties: choosing GPU
        # turns on every hardware-proven stage (raster, shading, post), and
        # anything a frame uses that the GPU does not reproduce falls back
        # per stage with the reason on the console
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.prop(hs, 'render_device', expand=True)
        layout.separator()
        col = layout.column(align=True)
        col.prop(hs, 'preset', text="")
        op = col.operator('halcyon.apply_preset', icon='IMPORT')
        op.preset = hs.preset
        op.reset = True
        row = col.row(align=True)
        op = row.operator('halcyon.apply_preset', text="Add On Top",
                          icon='PLUS')
        op.preset = hs.preset
        op.reset = False
        op = row.operator('halcyon.apply_preset', text="Reset All",
                          icon='LOOP_BACK')
        op.preset = 'DEFAULT'
        op.reset = True
        entry = PRESETS.get(hs.preset)
        if entry:
            box = layout.box()
            box.scale_y = 0.8
            for line in _wrap(entry['note'], 46):
                box.label(text=line)
            # R253 (console presets): the machine / type Convert to Game
            # builds from this preset's hint
            if entry.get('console_node'):
                from .core.console import label_of
                box.label(text="Game conversion: "
                          + label_of(entry['console_node']),
                          icon='NODE_MATERIAL')
        layout.separator()
        draw_disclaimer(layout)


def _resolution_group_menu(index, label, keys):
    """One submenu per category -- Blender menus take no arguments, so each
    category gets its own generated class."""

    def draw(self, context):
        for k in keys:
            v = RESOLUTION_PRESETS[k]
            aspect = "" if v[2] == v[3] else "  wide px" if v[2] > v[3] else "  tall px"
            self.layout.operator(
                'halcyon.set_resolution',
                text=f"{resolution_label(k)}  ({v[0]}x{v[1]}){aspect}").key = k

    return type(f'HALCYON_MT_res_group_{index}', (bpy.types.Menu,), {
        'bl_idname': f'HALCYON_MT_res_group_{index}',
        'bl_label': label,
        'draw': draw,
    })


RESOLUTION_MENUS = tuple(_resolution_group_menu(i, label, keys)
                         for i, (label, keys) in enumerate(RESOLUTION_GROUPS))


class HALCYON_OT_halo_ramp(Operator):
    """R198: give a halo material its colour ramp widget.

    A ColorRamp cannot live on a PropertyGroup, so the widget rides a
    dedicated, UNLINKED ColorRamp node stashed in the material's node
    tree -- the serializer only walks from the output, so shading
    never sees it, and the exporter samples it into a small LUT."""

    bl_idname = 'halcyon.halo_ramp'
    bl_label = "Add Halo Colour Ramp"
    bl_description = ("Add a colour ramp to this halo material -- the "
                      "gradient then follows the ramp instead of the "
                      "two colours")
    bl_options = {'REGISTER', 'UNDO'}

    remove: BoolProperty(default=False, options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def execute(self, context):
        mat = context.material
        if not mat.use_nodes:
            mat.use_nodes = True
        tree = mat.node_tree
        node = tree.nodes.get('__halo_ramp')
        if self.remove:
            if node is not None:
                tree.nodes.remove(node)
            return {'FINISHED'}
        if node is None:
            node = tree.nodes.new('ShaderNodeValToRGB')
            node.name = '__halo_ramp'
            node.label = "Halo Ramp"
            node.location = (-600, -600)
        return {'FINISHED'}


class HALCYON_OT_halo_node(Operator):
    """R253: give a material its Halo node.

    A material still carrying the deprecated panel kit (hs.halo) is
    converted value for value (shader_nodes.migrate_halo_material);
    any other material gets a bare Halo node linked to an unlinked
    Surface. Node creation is legal here (an operator), never in a
    draw or update callback."""

    bl_idname = 'halcyon.halo_node'
    bl_label = "Add Halo Node"
    bl_description = ("Add a Halo node to this material -- its vertices "
                      "then glow as billboard halos and its faces do not "
                      "draw; legacy panel halo settings convert to the "
                      "node value for value")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def execute(self, context):
        from .nodes import shader_nodes as SN
        mat = context.material
        if not mat.use_nodes:
            mat.use_nodes = True
        hs = getattr(mat, 'halcyon', None)
        node = None
        if hs is not None and getattr(hs, 'halo', False):
            node = SN.migrate_halo_material(mat)
        tree = mat.node_tree
        if node is None and tree is not None and \
                SN.halo_node_of(tree) is None:
            node = tree.nodes.new('HALCYON_HaloNode')
            node.label = "Halo"
            node.location = (-300, 300)
            out = SN._active_output_node(tree)
            if out is not None:
                surf = out.inputs.get('Surface')
                if surf is not None and not surf.is_linked:
                    tree.links.new(node.outputs[0], surf)
        return {'FINISHED'}


class HALCYON_MT_resolutions(bpy.types.Menu):
    bl_idname = 'HALCYON_MT_resolutions'
    bl_label = "Resolution Presets"

    def draw(self, context):
        for menu in RESOLUTION_MENUS:
            self.layout.menu(menu.bl_idname)


class HALCYON_PT_output(HalcyonPanel, Panel):
    """R194: the resolution presets live with Blender's own Format
    fields now -- the Output tab is where everyone looks for them."""

    bl_label = "Halcyon Output"
    bl_context = "output"

    def draw(self, context):
        layout = self.layout
        r = context.scene.render
        layout.menu('HALCYON_MT_resolutions', icon='OUTPUT')
        row = layout.row()
        row.active = False
        row.label(text=f"Current: {r.resolution_x} x {r.resolution_y}"
                       + ("" if r.pixel_aspect_x == r.pixel_aspect_y
                          else "  (shaped pixels)"))
        cam = context.scene.camera
        if cam is not None and getattr(cam.data, 'type', '') == 'PANO':
            note = layout.column()
            note.active = False
            note.label(text="Panoramic camera: pair with a Panoramas "
                            "& 360 preset", icon='INFO')
        if bool(getattr(r, 'use_border', False)):
            # R253: a passive status row -- Blender's own Render Region /
            # Crop to Render Region checkboxes (RENDER_PT_format, adopted
            # through enable_compatible_panels) are the controls; this
            # names the rect Halcyon will shade, in output pixels
            try:
                from .engine import _border_rect
                pct = max(int(getattr(r, 'resolution_percentage', 100)),
                          1) / 100.0
                tw = max(int(int(r.resolution_x) * pct), 1)
                th = max(int(int(r.resolution_y) * pct), 1)
                rect = _border_rect(r, tw, th)
            except Exception:                                   # noqa: BLE001
                rect = None
            if rect is not None:
                srow = layout.row()
                srow.active = False
                srow.label(text=f"Render Region: {rect[0]}..{rect[2]} x "
                                f"{rect[1]}..{rect[3]}"
                                + ("  (cropped)"
                                   if getattr(r, 'use_crop_to_border', False)
                                   else "  (placed in the full frame)"),
                           icon='INFO')


class HALCYON_PT_sampling(HalcyonPanel, Panel):
    bl_label = "Sampling"
    bl_context = "render"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'aa_mode')
        sub = col.column()
        sub.active = hs.aa_mode != 'NONE'
        sub.prop(hs, 'aa_samples')
        if hs.aa_mode in ('EDGE', 'ADAPTIVE'):
            # both flag edge pixels off the depth buffer; neither runs
            # the downfilter (Edge tents in place, Adaptive averages
            # its own samples), so the filter rows would be dead knobs
            sub.prop(hs, 'aa_edge_threshold')
        else:
            sub.prop(hs, 'aa_filter')
            sub.prop(hs, 'aa_filter_width')
        sub = col.column()                              # R251 C127
        sub.active = hs.aa_mode in ('NONE', 'SUPERSAMPLE')
        sub.prop(hs, 'aa_sample_pattern')
        col.separator()                                 # R251 C001
        col.prop(hs, 'n64_coverage_aa')
        sub = col.column()
        sub.active = hs.n64_coverage_aa
        sub.prop(hs, 'n64_divot')
        # R251 (RAST-B): the two resolve-side period dials -- the
        # LightWave clamp works at one sample too, the Blender 2.41
        # gamma blend only with samples to blend
        col.prop(hs, 'aa_clamp_samples')
        sub = col.column()
        sub.active = hs.aa_mode not in ('NONE', 'EDGE', 'ADAPTIVE') and hs.aa_samples > 1
        sub.prop(hs, 'aa_gamma_blend')
        col.separator()
        col.prop(hs, 'stereo_mode')
        sub = col.column()
        sub.active = hs.stereo_mode != 'NONE'
        sub.prop(hs, 'stereo_eye_distance')
        sub.prop(hs, 'stereo_convergence')
        sub.prop(hs, 'stereo_parallax_layers')
        sub2 = sub.column()
        sub2.active = hs.stereo_parallax_layers
        sub2.prop(hs, 'stereo_parallax_max')
        col.separator()
        col.prop(hs, 'camera_yshear')
        col.prop(hs, 'pano_parts')
        col.separator()
        col.prop(hs, 'motion_blur')
        sub = col.column()
        sub.active = hs.motion_blur
        sub.prop(hs, 'motion_shutter')
        sub.prop(hs, 'motion_steps')
        sub.prop(hs, 'motion_blur_mode')
        if hs.motion_blur_mode == 'MAX_SLICES':
            sub.prop(hs, 'motion_samples')
            sub.prop(hs, 'motion_dither')
            sub2 = sub.column()
            sub2.active = hs.motion_dither > 0.0
            sub2.prop(hs, 'motion_dither_tile')
        col.separator()
        col.prop(hs, 'seed')


class HALCYON_PT_geometry(HalcyonPanel, Panel):
    bl_label = "Geometry"
    bl_context = "render"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'backface_cull')
        col.prop(hs, 'two_sided_lighting')
        col.separator()
        col.prop(hs, 'vertex_snap')
        sub = col.column()
        sub.active = hs.vertex_snap
        sub.prop(hs, 'vertex_snap_grid')
        col.prop(hs, 'vertex_quantize')                # R251 C012
        sub = col.column()
        sub.active = hs.vertex_quantize != 'NONE'
        sub.prop(hs, 'vertex_units')
        col.prop(hs, 'pixel_center')                   # R251 C084
        col.separator()
        col.prop(hs, 'depth_sort')
        sub = col.column()
        sub.active = hs.depth_sort == 'PAINTERS'
        sub.prop(hs, 'painters_key')
        if hs.painters_key == 'ORDERING_TABLE':        # R251 C004
            sub.prop(hs, 'ot_length')
            sub.prop(hs, 'ot_far')
        sub = col.column()                              # R251 C007/C026/C075
        sub.active = hs.depth_sort != 'PAINTERS'
        sub.prop(hs, 'depth_encoding')
        sub = col.column()
        sub.active = hs.depth_sort == 'PAINTERS' or \
            hs.depth_encoding in ('LINEAR', 'W_FIXED')
        sub.prop(hs, 'depth_precision')
        col.prop(hs, 'near_clip_mode')                 # R251 C027


class HALCYON_PT_shading(HalcyonPanel, Panel):
    bl_label = "Shading"
    bl_context = "render"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'shading_rate')
        col.prop(hs, 'default_model')
        col.prop(hs, 'force_model')
        col.prop(hs, 'material_override')
        if str(getattr(hs, 'material_override', 'NONE')) != 'NONE':
            col.prop(hs, 'override_color')
        col.prop(hs, 'normal_source')
        # R251 C119 (MAT-B): the REYES grid is a per-pixel rate's dial;
        # drawn greyed at VERTEX / FACE, never hidden
        sub = col.column()
        sub.active = hs.shading_rate == 'PIXEL'
        sub.prop(hs, 'shading_rate_area')
        col.prop(hs, 'displacement_scale')
        col.separator()
        col.prop(hs, 'specular_in_gamma')
        col.prop(hs, 'specular_viewer')
        col.prop(hs, 'clamp_specular')
        col.prop(hs, 'light_clamp')
        col.prop(hs, 'crand_per_frame')


class HALCYON_PT_lighting(HalcyonPanel, Panel):
    bl_label = "Lighting"
    bl_context = "render"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'global_ambient')
        col.prop(hs, 'global_ambient_level')
        col.separator()
        col.prop(hs, 'sss', text="Subsurface Scattering")
        col.separator()
        col.prop(hs, 'max_lights')
        sub = col.column()
        sub.active = hs.max_lights > 0
        sub.prop(hs, 'light_limit_mode')
        # R254: the lamps the last render left unlit, by name -- its own
        # report (core/lights.limit_report), shown while the limit and
        # the mode are still the ones that render used. The limit used
        # to drop lamps without a word anywhere. The report is the last
        # render of ONE scene (the F12 stamps it with that scene's
        # session_uid): another scene, or another file, whose limit and
        # mode match draws no note. A report without a stamp is drawn
        try:
            from .core.lights import LAST_LIMIT_REPORT as rep
        except Exception:                                       # noqa: BLE001
            rep = {}
        stamp = rep.get('scene')
        here = getattr(context.scene, 'session_uid', None) or \
            getattr(context.scene, 'name', None)
        if rep.get('unlit') and rep.get('max_lights') == hs.max_lights \
                and rep.get('mode') == hs.light_limit_mode \
                and (stamp is None or stamp == here):
            names = ', '.join(rep['unlit'][:4])
            if len(rep['unlit']) > 4:
                names += f" and {len(rep['unlit']) - 4} more"
            note = col.column(align=True)
            note.label(text=f"Last render: {len(rep['unlit'])} of "
                            f"{rep.get('total', 0)} lamps not lit",
                       icon='ERROR')
            note.label(text=names, icon='BLANK1')
            if rep.get('world_light'):
                # eight lamps under a limit of 8 and one unlit: say why
                note.label(text="The World Light holds one slot",
                           icon='BLANK1')
        col.prop(hs, 'light_falloff_default')
        # the repair for lamps brought in via plain File > Append:
        # Blender's own append converts 2.79 energies to its modern
        # units (every sun arrives at 1.0 W). The watch stamps the
        # classic file's OWN values back on automatically the moment
        # they arrive; the button does the same by hand for scenes
        # appended before the watch existed (or with it off)
        col.separator()
        col.prop(hs, 'auto_fix_appended_lamps',
                 text="Auto-Fix Appended Lamps")
        col.operator('halcyon.fix_appended_lamps', icon='LIGHT')


class HALCYON_PT_spot_cones(HalcyonPanel, Panel):
    # R254: the switch gates the beam of every Spot, Point and Area lamp
    # (it was titled "Spot Cones" and said "spot light" throughout)
    bl_label = "Volumetric Lights"
    bl_parent_id = "HALCYON_PT_lighting"
    bl_context = "render"
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'spot_cones', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.spot_cones
        col.prop(hs, 'spot_cone_density')
        col.prop(hs, 'spot_cone_samples')
        col.prop(hs, 'spot_cone_falloff')
        col.prop(hs, 'spot_cone_reach')
        # R254: only in a scene that carries the mark of an older file
        # that drew beams (light_units.keep_beams): its beam lamps keep
        # their Light Shafts beside the beam, and this is the switch
        from . import light_units
        if light_units.beams_kept(context.scene):
            col.prop(hs, 'beam_lamp_shafts')
        note = col.column(align=True)
        note.active = False
        note.scale_y = 0.8
        note.label(text="Each Spot, Point or Area light's own Volumetric",
                   icon='INFO')
        note.label(text="value decides whether it has a beam, and how "
                        "strong.")
        # R222: the real volumes -- always live; a scene without volume
        # containers pays nothing, so there is no master switch to forget
        layout.separator()
        vcol = layout.column()
        vcol.prop(context.scene.halcyon, 'volume_steps')
        vcol.prop(context.scene.halcyon, 'volume_shadows')
        vnote = vcol.column(align=True)
        vnote.active = False
        vnote.scale_y = 0.8
        vnote.label(text="A mesh whose material output links a Volume",
                    icon='INFO')
        vnote.label(text="chain marches as a container inside its bound.")


class HALCYON_PT_shadows(HalcyonPanel, Panel):
    bl_label = "Shadows"
    bl_parent_id = 'HALCYON_PT_lighting'

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'shadows', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.shadows
        col.prop(hs, 'shadow_default')
        method = hs.shadow_default
        if method in ('PLANAR', 'PER_LIGHT'):
            # R251 C052. Under Per Light a lamp set to Planar reads it
            # too (the row used to be hidden there)
            col.prop(hs, 'planar_plane_z')
        # the map dials grey when no light can read them, and the
        # traced pair is reachable here whenever a light can trace --
        # it used to live only inside the Ray Tracing panel, greyed by
        # a master switch it does not depend on
        mapped = col.column()
        mapped.active = method in ('MAP', 'PER_LIGHT')
        mapped.prop(hs, 'shadow_map_size')
        mapped.prop(hs, 'shadow_map_depth')         # R251 C117
        mapped.prop(hs, 'shadow_bias')
        mapped.prop(hs, 'shadow_softness')
        both = col.column()
        both.active = method in ('MAP', 'RAY', 'PER_LIGHT')
        both.prop(hs, 'shadow_samples')
        if method in ('RAY', 'PER_LIGHT'):
            col.prop(hs, 'ray_shadows')
            traced = col.column()
            traced.active = hs.ray_shadows
            traced.prop(hs, 'ray_bias')
            if method == 'RAY' and not hs.ray_shadows:
                note = col.row()
                note.alert = True
                note.label(text="Ray Shadows is off: traced lights cast "
                                "nothing", icon='ERROR')
        col.prop(hs, 'modvol_scale')                # R251 C020
        col.operator('halcyon.adopt_shadow_settings',
                     text="All Lights Use These Settings",
                     icon='FILE_REFRESH').scope = 'SCENE'


class HALCYON_PT_ao(HalcyonPanel, Panel):
    bl_label = "Ambient Occlusion"
    bl_parent_id = 'HALCYON_PT_lighting'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'ambient_occlusion', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.ambient_occlusion
        col.label(text="Not period correct -- off by default", icon='INFO')
        col.prop(hs, 'ao_distance')
        col.prop(hs, 'ao_samples')
        col.prop(hs, 'ao_intensity')


class HALCYON_PT_radiosity(HalcyonPanel, Panel):
    bl_label = "Radiosity"
    bl_parent_id = 'HALCYON_PT_lighting'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'radiosity', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.radiosity
        col.label(text="One bounce of colour bleed, the 1996 way",
                  icon='INFO')
        col.prop(hs, 'radiosity_samples')
        col.prop(hs, 'radiosity_distance')
        col.prop(hs, 'radiosity_intensity')
        col.prop(hs, 'radiosity_spacing')
        if hs.radiosity and hs.ambient_occlusion:
            col.label(text="Supersedes Ambient Occlusion while on",
                      icon='INFO')


class HALCYON_PT_raytrace(HalcyonPanel, Panel):
    bl_label = "Ray Tracing"
    bl_context = "render"
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'raytrace', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.raytrace
        col.prop(hs, 'ray_depth')
        col.prop(hs, 'ray_reflection')
        col.prop(hs, 'ray_refraction')
        # Ray Shadows and Ray Bias do not hang on this panel's master
        # (it gates reflections and refractions): each greys by what
        # reads it. Ray Shadows is the switch of the traced shadows,
        # live while the Shadow Method lets a light trace; Ray Bias is
        # the origin offset of EVERY ray, live while anything traces
        shadow_rays = hs.shadows and hs.shadow_default in ('RAY',
                                                           'PER_LIGHT')
        row = layout.column()
        row.active = shadow_rays
        row.prop(hs, 'ray_shadows')
        row = layout.column()
        row.active = bool(hs.raytrace or hs.ambient_occlusion
                          or hs.radiosity
                          or (shadow_rays and hs.ray_shadows))
        row.prop(hs, 'ray_bias')
        col = layout.column()
        col.active = hs.raytrace
        sub = col.column()
        sub.active = hs.raytrace and hs.ray_reflection
        sub.prop(hs, 'reflection_blur')
        sub2 = sub.column()
        sub2.active = hs.reflection_blur > 0.0
        sub2.prop(hs, 'reflection_blur_samples')
        col.separator()
        col.prop(hs, 'env_reflection')


class HALCYON_PT_textures(HalcyonPanel, Panel):
    bl_label = "Textures"
    bl_context = "render"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'tex_filter')
        # R251 texture pack: the rows in the machine's order; greying
        # follows sample_opts (core/texture.py) so a greyed dial is inert
        sub = col.column()
        sub.active = hs.tex_filter in {'BILINEAR', 'TRILINEAR'}
        sub.prop(hs, 'tex_frac_bits')                                # C080
        col.prop(hs, 'tex_mipmap')
        sub_bias = col.column()
        sub_bias.active = (hs.tex_mipmap and hs.tex_lod_source != 'GS_Q') \
            or hs.tex_filter == 'SUMMED_AREA'                        # C088 (live without mips), C022 (inert under GS_Q)
        sub_bias.prop(hs, 'tex_mip_bias')
        # R251 TEX-2: the level roads, sample_opts rules (1) and (2)
        sub = col.column()
        sub.active = hs.tex_mipmap and hs.tex_filter in {'NEAREST', 'BILINEAR', 'N64_3POINT', 'TRILINEAR'}
        sub.prop(hs, 'tex_mip_select')                               # C072
        sub.prop(hs, 'tex_lod_source')                               # C022 / C079
        sub2 = sub.column()
        sub2.active = hs.tex_lod_source == 'GS_Q'
        sub2.prop(hs, 'tex_lod_k')
        sub2.prop(hs, 'tex_lod_l')
        sub.prop(hs, 'tex_lod_sharpen')                              # C008
        col.separator()
        col.prop(hs, 'tex_perspective')
        col.prop(hs, 'generated_space')                              # R253
        col.separator()
        col.prop(hs, 'tex_max_size')
        col.prop(hs, 'tex_quantize')
        sub_fmt = col.column()
        sub_fmt.active = hs.tex_tmem_format == 'OFF'
        sub_fmt.prop(hs, 'tex_format')                               # C074 (greyed under TMEM, A2.1)
        col.prop(hs, 'tex_tmem_format')                              # C013
        col.prop(hs, 'tex_compress')                                 # C024
        col.prop(hs, 'tex_wrap_default')
        col.prop(hs, 'tex_clamp_mode')                               # C077
        col.prop(hs, 'tex_colorkey')                                 # C083
        sub = col.column()
        sub.active = hs.tex_colorkey
        sub.prop(hs, 'tex_colorkey_range')


class HALCYON_PT_transparency(HalcyonPanel, Panel):
    bl_label = "Transparency"
    bl_context = "render"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'transparency')
        if hs.transparency == 'STIPPLE':
            col.prop(hs, 'stipple_pattern')
        if hs.transparency in ('SORTED', 'ABUFFER'):
            # R251: the blend unit and the composite order (DS)
            col.prop(hs, 'blend_equation')
            col.prop(hs, 'translucent_order')
            col.prop(hs, 'translucent_depth_write')
        col.prop(hs, 'max_transparent_layers')
        col.prop(hs, 'alpha_bits')
        col.prop(hs, 'alpha_threshold')
        # R251: the framebuffer format is read in EVERY mode (the frame
        # itself is what it truncates); RGBA6 always dithers, so its
        # knob is dead there and is not drawn
        col.prop(hs, 'framebuffer')
        if hs.framebuffer != 'NONE' and not hs.framebuffer.startswith('GC'):
            row = col.row(align=True)
            row.prop(hs, 'fb_dither')
            if hs.framebuffer.startswith('VOODOO'):
                row.prop(hs, 'fb_dither_subtract')


class HALCYON_PT_fog(HalcyonPanel, Panel):
    bl_label = "Fog / Depth Cue"
    bl_context = "render"
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'fog', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.fog
        col.prop(hs, 'fog_mode')
        col.prop(hs, 'fog_depth')
        col.prop(hs, 'fog_color')
        col.prop(hs, 'fog_color_source')      # R251 F008 (LIGHT-A2)
        _ranged = hs.fog_mode in ('LINEAR', 'TABLE16', 'GTE_1Z')
        if _ranged:
            col.prop(hs, 'fog_start')
            col.prop(hs, 'fog_end')
        elif hs.fog_mode == 'GROUND':
            # R251 F009: POV's fog_type 2 reads Distance and the layer
            col.prop(hs, 'fog_density')
            col.prop(hs, 'fog_ground_offset')
            col.prop(hs, 'fog_ground_alt')
        else:
            col.prop(hs, 'fog_density')
        # R251: the hardware tables (F002 / F003 / F022); inert under
        # Ground Fog (a ray integral has no depth curve to fill them)
        sub = col.column()
        sub.active = hs.fog_mode != 'GROUND'
        sub.prop(hs, 'fog_table')
        if hs.fog_table == 'PVR128' and not _ranged:
            col.prop(hs, 'fog_end', text="Fog End (density register)")
        if hs.fog_table == 'DS32' and not _ranged:
            col.prop(hs, 'fog_start', text="Fog Start (table entry 0)")
            col.prop(hs, 'fog_end', text="Fog End (last table entry)")
        sub = col.column()
        sub.active = hs.fog_table == 'VOODOO64'
        sub.prop(hs, 'fog_dither')
        col.prop(hs, 'fog_vertex')
        col.prop(hs, 'fog_face')      # R251 F005 (LIGHT-A2)
        col.prop(hs, 'fog_range_adjust')    # R251 F004 (LIGHT-A2)
        col.prop(hs, 'fog_bands')
        # R251 F015: the Model 3 spotlight's share of the fog colour
        col.prop(hs, 'fog_spot')
        # R251 F006: Model 3's fogAmbient and System 22's second cz bank
        col.prop(hs, 'fog_ambient')
        sub = col.column()
        sub.active = hs.fog and hs.fog_mode in ('LINEAR', 'TABLE16', 'GTE_1Z')
        sub.prop(hs, 'fog_bank1_start')
        sub.prop(hs, 'fog_bank1_end')
        # R251 F010: POV's turbulent fog
        col.prop(hs, 'fog_turbulence')
        sub = col.column()
        sub.active = hs.fog_turbulence > 0.0
        sub.prop(hs, 'fog_turb_depth')
        col.separator()
        col.prop(hs, 'fog_height')
        sub = col.column()
        sub.active = hs.fog_height and hs.fog_mode != 'GROUND'
        sub.prop(hs, 'fog_height_top')
        sub.prop(hs, 'fog_height_falloff')


class HALCYON_PT_effects(HalcyonPanel, Panel):
    bl_label = "Optical Effects"
    bl_context = "render"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column(heading="Glow")
        col.prop(hs, 'glow', text="Enable")
        sub = col.column()
        sub.active = hs.glow
        sub.prop(hs, 'glow_threshold')
        sub.prop(hs, 'glow_radius')
        sub.prop(hs, 'glow_intensity')
        sub.prop(hs, 'glow_quality')
        col = layout.column(heading="Star Filter")
        col.prop(hs, 'star_filter', text="Enable")
        sub = col.column()
        sub.active = hs.star_filter
        sub.prop(hs, 'star_points')
        sub.prop(hs, 'star_length')
        sub.prop(hs, 'star_rotation')
        sub.prop(hs, 'star_intensity')
        col = layout.column(heading="Lens")
        col.prop(hs, 'lens_distortion')
        col.prop(hs, 'chromatic_aberration')
        col.prop(hs, 'lens_vignette_edges')
        col = layout.column(heading="Light Shafts")
        sub = col.column()
        sub.prop(hs, 'shaft_threshold')
        sub.prop(hs, 'shaft_length')
        sub.prop(hs, 'shaft_decay')
        sub.prop(hs, 'shaft_samples')
        row = col.row()
        row.active = False
        row.label(text="Set Volumetric on a light to cast them", icon='LIGHT')
        # R254: one lamp, one volumetric effect -- a Spot, Point or Area
        # lamp throws shafts only while its in-air beam is not drawn
        row = col.row()
        row.active = False
        row.label(text="(a Sun always; other lamps while Volumetric "
                       "Lights is off)", icon='BLANK1')
        # R251 C134: the optical printer's backlit mattes
        col = layout.column(heading="Matte Glow")
        col.prop(hs, 'matte_glow', text="Enable")
        mg = col.column()
        mg.active = hs.matte_glow
        mg.prop(hs, 'matte_glow_radius')
        mg.prop(hs, 'matte_glow_passes')
        mg.prop(hs, 'matte_glow_exposure')
        row = col.row()
        row.active = False
        row.label(text="Set a Glow Gel on a material to expose it",
                  icon='MATERIAL')
        col = layout.column(heading="Depth of Field")
        col.prop(hs, 'dof', text="Enable")
        sub = col.column()
        sub.active = hs.dof
        sub.prop(hs, 'dof_focus')
        sub.prop(hs, 'dof_method')
        if hs.dof_method == 'LENS_ACCUMULATE':
            sub.prop(hs, 'dof_lens_pattern')
            sub.prop(hs, 'dof_lens_samples')
            row = sub.row()
            row.active = False
            row.label(text="f-number: the camera's Depth of Field > F-Stop")
        else:
            sub.prop(hs, 'dof_amount')
            sub.prop(hs, 'dof_layers')
            sub.prop(hs, 'dof_max_radius')
        col = layout.column(heading="Lens Flare")
        col.prop(hs, 'lens_flare', text="Enable")
        sub = col.column()
        sub.active = hs.lens_flare
        sub.prop(hs, 'flare_intensity')
        sub.prop(hs, 'flare_ghosts')
        sub.prop(hs, 'flare_streak')


class HALCYON_PT_colour(HalcyonPanel, Panel):
    bl_label = "Colour Depth"
    bl_context = "render"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        # R251 (C050 / C060): the era roads that OWN the colour stage --
        # while one is on, Colour Depth and the palette controls idle
        col.prop(hs, 'attribute_cells')
        col.prop(hs, 'scanline_palette')
        _era_free = hs.attribute_cells == 'NONE' and \
            hs.scanline_palette == 'NONE'
        cd = col.row()
        cd.active = _era_free
        cd.prop(hs, 'color_depth')
        indexed = hs.color_depth in ('8', '4', 'HAM8', 'HAM6')
        sub = col.column()
        # R202: a non-adaptive palette (Custom included) forces itself
        # at ANY depth, so the controls only dim while they truly idle
        sub.active = (indexed or hs.palette_mode != 'ADAPTIVE') and _era_free
        sub.prop(hs, 'palette_mode')
        if hs.palette_mode == 'CUSTOM':
            sub.template_ID(hs, 'palette_image', open='image.open')
            note = sub.row()
            note.active = False
            if getattr(hs, 'palette_image', None) is not None:
                iw, ih = tuple(hs.palette_image.size)[:2]
                note.label(text=f"{iw}x{ih} image -- its colours become "
                                "the whole frame's palette",
                           icon='COLOR')
            else:
                note.label(text="Pick an image (Image editor > Image > "
                                "Make Palette Table builds one)",
                           icon='INFO')
        s2a = sub.column()
        # the size doubles as the Custom image's colour cap
        s2a.active = hs.palette_mode in ('ADAPTIVE', 'CUSTOM')
        s2a.prop(hs, 'palette_size')
        s2 = sub.column()
        s2.active = hs.palette_mode in ('ADAPTIVE', 'EHB')
        s2.prop(hs, 'palette_method')
        s2.prop(hs, 'palette_lock')
        if hs.palette_lock:
            s2.operator('halcyon.clear_palette_cache', icon='FILE_REFRESH')
        # R251 (C061): the register / DAC lattice; applies to fixed modes
        # too, so it draws with the palette controls, lock or not
        sub.prop(hs, 'palette_bits')
        col.separator()
        col.prop(hs, 'dither')
        s3 = col.column()
        # R251 (C050 / C060): the cell and scanline fits take an ordered
        # dither only; diffusion and noise are inert there
        _era_inert = (not _era_free) and hs.dither not in (
            'NONE', 'BAYER2', 'BAYER4', 'BAYER8', 'BAYER16', 'HALFTONE',
            'COLUMNS')
        s3.active = hs.dither != 'NONE' and not _era_inert and \
            (not _era_free or hs.color_depth not in ('CRY16', 'YJK'))
        if _era_inert:
            note = col.row()
            note.active = False
            note.label(text="Attribute cells and scanline palettes take "
                            "an ordered dither only", icon='INFO')
        s3.prop(hs, 'dither_strength')
        s3.prop(hs, 'dither_serpentine')
        if hs.dither_serpentine and hs.dither in _DIFFUSION_KERNELS:
            note = s3.row()
            note.active = False
            note.label(text="Off is ~2x faster (diagonal processing)",
                       icon='SORTTIME')
        # R251 post-signal: the machine's scan-out, on the frame it wrote
        col.separator()
        vi = col.column()
        vi.active = hs.color_depth in ('15', '16')
        vi.prop(hs, 'vi_dither_filter')
        vi.prop(hs, 'vi_gamma')
        col.prop(hs, 'copy_filter')
        col.prop(hs, 'crtc_blend')
        sub2 = col.column()
        sub2.active = hs.crtc_blend != 'NONE'
        sub2.prop(hs, 'crtc_alpha')
        sub2.prop(hs, 'crtc_bg_color')
        col.prop(hs, 'video_filter')
        sub3 = col.column()
        sub3.active = hs.video_filter != 'NONE' and hs.color_depth == '16'
        sub3.prop(hs, 'video_filter_threshold')
        if hs.color_depth in ('CRY16', 'YJK'):
            # R251 (C011 / C059): the integer encodes have no dither seat
            note = col.row()
            note.active = False
            note.label(text="This encode takes no dither", icon='INFO')


class HALCYON_PT_display(HalcyonPanel, Panel):
    bl_label = "Display"
    bl_context = "render"

    def draw(self, context):
        layout = self.layout
        view = getattr(context.scene, 'view_settings', None)
        if view is not None and getattr(view, 'view_transform', 'Raw') \
                != 'Raw':
            box = layout.box()
            box.alert = True
            box.label(text=f"Blender's view transform is "
                           f"{view.view_transform}", icon='ERROR')
            col = box.column(align=True)
            col.scale_y = 0.8
            for line in _wrap("Blender's color management regrades "
                              "Halcyon's display-referred output -- even "
                              "Standard washes it grey. This panel is the "
                              "engine's own grading; Blender's should be "
                              "Raw (the engine pins it on the next "
                              "update).", 44):
                col.label(text=line)
            box.operator('halcyon.fix_view_transform', icon='FILE_REFRESH')
            layout.separator()
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'color_management')
        col.prop(hs, 'exposure')
        col.prop(hs, 'gamma')
        col.prop(hs, 'brightness')
        col.prop(hs, 'contrast')
        col.prop(hs, 'saturation')
        # R251 (C092 / C093): the 3D Studio / Max video-out pair
        col.separator()
        col.prop(hs, 'super_black')
        sb = col.column()
        sb.active = hs.super_black
        sb.prop(hs, 'super_black_threshold')
        col.separator()
        col.prop(hs, 'video_color_check')
        vc = col.column()
        vc.active = hs.video_color_check != 'NONE'
        vc.prop(hs, 'video_system')
        vc.prop(hs, 'video_ire_limit')
        col.separator()
        col.prop(hs, 'output_scale')
        col.prop(hs, 'pixel_grid')
        col.separator()
        col.prop(hs, 'film_transparent')
        col.separator()
        col.prop(hs, 'watermark')
        if hs.watermark:
            note = col.column(align=True)
            note.active = False
            note.scale_y = 0.8
            note.label(text="%F frame  %R resolution  %V version",
                       icon='INFO')
            note.label(text="%D date  %T time  %S render time  "
                            "%B Blender")
            note.label(text="Ink: &%r &%g &%b &%y &%c &%m  "
                            "(&%w white again)")


class HALCYON_PT_crt(HalcyonPanel, Panel):
    bl_label = "CRT Simulation"
    bl_parent_id = 'HALCYON_PT_display'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'crt', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.crt
        col.prop(hs, 'crt_scanlines')
        col.prop(hs, 'crt_mask')
        sub = col.column()
        sub.active = hs.crt_mask != 'NONE'
        sub.prop(hs, 'crt_mask_strength')
        col.prop(hs, 'crt_bloom')
        col.prop(hs, 'crt_curvature')
        col.prop(hs, 'crt_vignette')


class HALCYON_PT_composite(HalcyonPanel, Panel):
    bl_label = "Composite Video"
    bl_parent_id = 'HALCYON_PT_display'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'composite', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        # R251 SIG-2: the cable is one or the other -- the composite rows
        # grey under the S-Video items
        col.active = hs.composite and hs.signal not in ('SVIDEO', 'SVIDEO_PAL')
        col.prop(hs, 'composite_bleed')
        col.prop(hs, 'composite_ringing')
        dc = col.column()
        dc.active = hs.pal_crawl <= 0.0      # one crawl: the PAL one wins
        dc.prop(hs, 'composite_dot_crawl')
        col.separator()
        col.prop(hs, 'interlace')
        # R251 SIG-2: the cable, the tape, the PAL receiver and the digital
        # formats' chroma -- a fresh column, never gated by Composite Video
        c2 = layout.column()
        c2.separator()
        c2.prop(hs, 'signal')
        rf = c2.column()
        rf.active = hs.signal == 'RF'
        rf.prop(hs, 'rf_bandwidth')
        rf.prop(hs, 'rf_beat')
        rf.prop(hs, 'rf_snow')
        rf.prop(hs, 'rf_ghost')
        rf.prop(hs, 'rf_ghost_delay')
        c2.separator()
        c2.prop(hs, 'tape')
        tp = c2.column()
        tp.active = hs.tape != 'NONE'
        tp.prop(hs, 'tape_generations')
        tp.prop(hs, 'tape_noise')
        tp.prop(hs, 'tape_head_switch')
        tp.prop(hs, 'tape_dropouts')
        c2.separator()
        c2.prop(hs, 'pal_decoder')
        pl = c2.column()
        pl.active = hs.pal_decoder == 'SIMPLE'
        pl.prop(hs, 'pal_phase_error')
        c2.prop(hs, 'pal_crawl')
        c2.separator()
        c2.prop(hs, 'chroma_format')
        cu = c2.column()
        cu.active = hs.chroma_format != 'NONE'
        cu.prop(hs, 'chroma_upsample')


class HALCYON_PT_film(HalcyonPanel, Panel):
    """R230: the era looks -- the cel photographed and printed."""
    bl_label = "Cel Film"
    bl_parent_id = 'HALCYON_PT_display'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        # R236: the colour process -- records, dyes, key, registration
        box = layout.box()
        box.label(text="Colour Process", icon='SEQ_CHROMA_SCOPE')
        bc = box.column()
        bc.prop(hs, 'film_process')
        sub = bc.column()
        sub.active = hs.film_process != 'NONE'
        sub.prop(hs, 'film_process_amount')
        sub.prop(hs, 'film_exposure')
        sub.prop(hs, 'film_gamma')
        sub.prop(hs, 'film_density')
        sub.prop(hs, 'film_filters')
        sub.prop(hs, 'film_dye_purity')
        sub.prop(hs, 'film_key')
        row = sub.row(align=True)
        row.prop(hs, 'film_halation')
        row.prop(hs, 'film_halation_radius')
        sub.prop(hs, 'film_register')
        col = layout.column()
        col.prop(hs, 'film_grade')
        sub = col.column()
        sub.active = hs.film_grade != 'NONE'
        sub.prop(hs, 'film_grade_amount')
        col.separator()
        col.prop(hs, 'film_softness')
        col.prop(hs, 'film_weave')
        col.prop(hs, 'film_flicker')
        col.separator()
        col.prop(hs, 'film_hold')
        col.separator()
        # R237: the print's wear -- grain, dust, hairs, scratches, cues
        box = layout.box()
        box.label(text="Print Wear", icon='MOD_NOISE')
        bc = box.column()
        bc.prop(hs, 'film_grain')
        sub = bc.column()
        sub.active = hs.film_grain > 0.0
        sub.prop(hs, 'film_grain_size')
        sub.prop(hs, 'film_grain_clump')
        sub.prop(hs, 'film_grain_chroma')
        bc.separator()
        bc.prop(hs, 'film_dust')
        sub = bc.column()
        sub.active = hs.film_dust > 0.0
        sub.prop(hs, 'film_dust_size')
        sub.prop(hs, 'film_dust_negative')
        sub.prop(hs, 'film_dust_cel')
        bc.separator()
        bc.prop(hs, 'film_hairs')
        sub = bc.column()
        sub.active = hs.film_hairs > 0.0
        row = sub.row(align=True)
        row.prop(hs, 'film_hair_length')
        row.prop(hs, 'film_hair_width')
        sub.prop(hs, 'film_hair_hold')
        bc.separator()
        bc.prop(hs, 'film_scratches')
        sub = bc.column()
        sub.active = hs.film_scratches > 0.0
        sub.prop(hs, 'film_scratch_side')
        row = sub.row(align=True)
        row.prop(hs, 'film_scratch_width')
        row.prop(hs, 'film_scratch_hold')
        bc.separator()
        bc.prop(hs, 'film_reel')
        box = layout.box()
        box.label(text="Paint", icon='COLOR')
        bc = box.column()
        bc.prop(hs, 'film_misregister')
        bc.prop(hs, 'film_bleed')
        box = layout.box()
        box.label(text="Print", icon='TEXTURE')
        bc = box.column()
        bc.prop(hs, 'film_halftone')
        sub = bc.column()
        sub.active = hs.film_halftone > 0.0
        sub.prop(hs, 'film_halftone_pitch')
        note = layout.column(align=True)
        note.active = False
        note.scale_y = 0.8
        for line in _wrap("Every stage is a pure function of the frame "
                          "number and the seed: the same frame renders "
                          "the same bits on either device. Shoot On 2 or "
                          "3 skips the held frames' renders entirely -- "
                          "render sequences from their first frame.", 46):
            note.label(text=line)


class HALCYON_PT_backgrounds(HalcyonPanel, Panel):
    """R233: the painted background road and the Fleischer setback."""
    bl_label = "Painted Backgrounds"
    bl_parent_id = 'HALCYON_PT_display'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'bg_paint')
        sub = col.column()
        sub.active = hs.bg_paint > 0.0
        sub.prop(hs, 'bg_stroke_size')
        sub.prop(hs, 'bg_stroke_length')
        sub.prop(hs, 'bg_direction')
        row = sub.row(align=True)
        row.prop(hs, 'bg_angle')
        row.prop(hs, 'bg_spread', text="Spread")
        sub.prop(hs, 'bg_bristles')
        sub.prop(hs, 'bg_variation')
        sub.prop(hs, 'bg_smooth')
        sub.prop(hs, 'bg_paper')
        box = layout.box()
        box.label(text="Setback", icon='VIEW_CAMERA')
        bc = box.column()
        bc.prop(hs, 'setback')
        sub = bc.column()
        sub.active = hs.setback > 0.0
        sub.prop(hs, 'setback_start')
        sub.prop(hs, 'setback_range')
        sub.prop(hs, 'setback_sky')
        note = layout.column(align=True)
        note.active = False
        note.scale_y = 0.8
        for line in _wrap("Materials whose Paint Mode is Background take "
                          "the road: strokes fixed on the surface, drawn "
                          "far to near at a screen-constant size, no ink "
                          "unless the material says Always. Cel materials "
                          "stay sharp over the setback.", 46):
            note.label(text=line)


class HALCYON_PT_jpeg(HalcyonPanel, Panel):
    bl_label = "JPEG Artefacts"
    bl_parent_id = 'HALCYON_PT_display'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'jpeg_artifacts', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.jpeg_artifacts and not hs.mpeg1   # one codec at a time
        col.prop(hs, 'jpeg_quality')
        col.prop(hs, 'jpeg_passes')
        col.prop(hs, 'block_size')
        # R251 SIG-3: the era's other codecs, each under its own switch
        cd = layout.column(heading="MPEG-1")
        cd.prop(hs, 'mpeg1', text="Enable")
        mp = cd.column()
        mp.active = hs.mpeg1
        mp.prop(hs, 'mpeg1_qscale')
        mp.prop(hs, 'mpeg1_gop')
        cd = layout.column(heading="Smacker")
        cd.prop(hs, 'smacker', text="Enable")
        sm = cd.column()
        sm.active = hs.smacker
        sm.prop(hs, 'smacker_quality')


class HALCYON_PT_performance(HalcyonPanel, Panel):
    bl_label = "Performance"
    bl_context = "render"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'cache_shadows')
        col.prop(hs, 'fast_background')
        row = col.row()
        row.active = False
        row.label(text=f"{_cpu_count()} logical cores detected", icon='INFO')
        col.separator()
        col.prop(hs, 'preview_scale')
        col.prop(hs, 'orbit_scale')
        col.prop(hs, 'viewport_camera_frame')        # R253
        # R255: real-time navigation, and what it is doing in this
        # session -- a switch that silently does nothing is worse than
        # none, so the reason it is not drawing stands under it
        col.prop(hs, 'viewport_realtime')
        note = col.column(align=True)
        note.active = False
        first = True
        for line in _wrap(_realtime_note(hs), 46):
            note.label(text=line, icon='INFO' if first else 'BLANK1')
            first = False



# ------------------------------------------------------------ data panels


class HALCYON_PT_world_ground(HalcyonPanel, Panel):
    bl_label = "Infinite Ground"
    bl_parent_id = 'HALCYON_PT_world'

    @classmethod
    def poll(cls, context):
        # shown whatever the sky mode is: the ground works under a node tree
        # as readily as under a gradient, and hiding it made it unfindable
        return context.engine == ENGINE and context.world is not None

    def draw_header(self, context):
        self.layout.prop(context.world.halcyon, 'ground_plane', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        col = layout.column()
        col.active = hs.ground_plane
        col.prop(hs, 'ground_mode')
        col.prop(hs, 'ground_height')
        if hs.ground_mode not in ('MATERIAL', 'MODE7'):
            col.prop(hs, 'ground_color')
        # R203 field find: every two-colour mode owns the second
        # colour, and every mode's dials draw -- Tiles and Lava were
        # UNEDITABLE because this panel never showed their controls
        if hs.ground_mode in ('CHECKER', 'NOISE', 'TILES', 'DESERT',
                              'SNOW', 'LAVA'):
            col.prop(hs, 'ground_color2')
        if hs.ground_mode not in ('SOLID', 'MODE7'):
            col.prop(hs, 'ground_scale')
        if hs.ground_mode == 'TILES':
            col.prop(hs, 'ground_grout')
            col.prop(hs, 'ground_grout_glow')
            col.prop(hs, 'ground_tile_shade')
            note = col.row()
            note.active = False
            note.label(text="Thin grout + glow above 1 = the neon "
                            "grid floor", icon='INFO')
        elif hs.ground_mode == 'LAVA':
            # R204: embers earned their own colour
            col.prop(hs, 'ground_color3', text="Ember Colour")
            col.prop(hs, 'ground_crack_width')
            col.prop(hs, 'ground_glow')
            col.prop(hs, 'ground_pulse')
        elif hs.ground_mode == 'SNOW':
            # R204: the glints earned a colour and a strength
            col.prop(hs, 'ground_color3', text="Glint Colour")
            col.prop(hs, 'ground_sparkle')
        elif hs.ground_mode == 'DESERT':
            col.prop(hs, 'ground_ridge')
        elif hs.ground_mode == 'MATERIAL':
            col.template_ID(hs, 'ground_material')
            note = col.row()
            note.active = False
            note.label(text="The material's node graph paints the "
                            "plane to the horizon", icon='INFO')
        elif hs.ground_mode == 'OCEAN':
            col.prop(hs, 'ocean_choppiness')
            col.prop(hs, 'ocean_speed')
        elif hs.ground_mode == 'MODE7':
            # R251 C048: the map, its texel size and the M7SEL over-map
            # rule; the floor is unlit and unfaded, so those dials stay off
            col.template_ID(hs, 'ground_image', open='image.open')
            col.prop(hs, 'mode7_texel_size')
            col.prop(hs, 'mode7_over')
        col.separator()
        # R204 field find: the floors ignored every lamp in the scene.
        # This dial hands them to the lighting; OCEAN keeps its own
        # sun-and-sky model and doesn't need it
        if hs.ground_mode not in ('OCEAN', 'MODE7'):
            col.prop(hs, 'ground_lighting')
        if hs.ground_mode != 'MODE7':
            col.prop(hs, 'ground_fade')
        if not hs.ground_plane:
            note = layout.column(align=True)
            note.active = False
            note.scale_y = 0.8
            for line in _wrap("This is a world property, not an object -- there "
                              "is nothing to add to the scene. Tick the box in "
                              "this panel's header.", 46):
                note.label(text=line)

        if hs.ground_plane and hs.ground_mode == 'OCEAN':
            layout.separator()
            # Bryce kept its waters in the Materials Library, not the Sky
            # Lab, so this is its own library and picking a sky never
            # touches it
            lib = layout.box()
            lib.label(text="Water Presets", icon='MOD_FLUIDSIM')
            lib.prop(hs, 'water_preset', text="")
            lib.operator('halcyon.water_preset', text="Apply Preset",
                         icon='CHECKMARK')
            row = lib.row(align=True)
            op = row.operator('halcyon.water_save', text="Save As...",
                              icon='FILE_TICK')
            op.to_library = False
            op = row.operator('halcyon.water_save', text="Add to Library",
                              icon='ADD')
            op.to_library = True
            lib.operator('halcyon.water_load', text="Import Preset...",
                         icon='IMPORT')

            box = layout.column()
            box.label(text="Water", icon='MOD_OCEAN')
            box.prop(hs, 'ocean_deep')
            box.prop(hs, 'ocean_shallow')
            box.prop(hs, 'ocean_transparency')
            box.separator()
            box.prop(hs, 'ocean_choppiness', text="Wave Height")
            box.prop(hs, 'ocean_wave_scale')
            box.prop(hs, 'ocean_detail')
            box.prop(hs, 'ocean_sparkle')
            box.prop(hs, 'ocean_horizon_smooth')
            box.prop(hs, 'ocean_wind_angle')
            box.prop(hs, 'ocean_spread')
            box.prop(hs, 'ocean_speed')
            box.separator()
            box.prop(hs, 'ocean_glitter')
            sub = box.column()
            sub.active = hs.ocean_glitter > 0.0
            sub.prop(hs, 'ocean_glitter_size')
            box.separator()
            box.prop(hs, 'ocean_foam')
            sub = box.column()
            sub.active = hs.ocean_foam > 0.0
            sub.prop(hs, 'ocean_foam_color')


class _BrycePanel(HalcyonPanel):
    """Sub-panels that only make sense for the Bryce atmosphere."""

    bl_parent_id = 'HALCYON_PT_world'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return (context.engine == ENGINE and context.world is not None
                and context.world.halcyon.mode == 'BRYCE')


class HALCYON_PT_world_sun(_BrycePanel, Panel):
    bl_label = "Sun & Corona"
    bl_options = set()

    @classmethod
    def poll(cls, context):
        return (context.engine == ENGINE and context.world is not None
                and context.world.halcyon.mode in ('BRYCE', 'PHYSICAL'))

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        col = layout.column()
        if hs.mode == 'BRYCE':
            col.prop(hs, 'celestial')
        col.prop(hs, 'sun_elevation')
        col.prop(hs, 'sun_rotation')
        col.prop(hs, 'sun_intensity')
        if hs.mode == 'BRYCE' and hs.celestial == 'MOON':
            col.prop(hs, 'moon_color')
            col.prop(hs, 'moon_size')
            col.prop(hs, 'moon_phase')
            col.prop(hs, 'moon_earthshine')
            col.prop(hs, 'moon_softness')
        else:
            col.prop(hs, 'sun_color')
            if hs.mode == 'BRYCE':
                col.prop(hs, 'sun_glow')
                col.prop(hs, 'sun_glow_color')
                col.prop(hs, 'sun_corona')
        if hs.mode == 'BRYCE':
            col.separator()
            col.prop(hs, 'shadow_color')
            col.prop(hs, 'shadow_intensity')
            col.separator()
            col.prop(hs, 'sun_disc')
            sub = col.column()
            sub.active = hs.sun_disc
            sub.prop(hs, 'sun_size')


class HALCYON_PT_world_light(HalcyonPanel, Panel):
    """R254: the world's own luminary as a scene light. Shown for every
    world type -- one with no sun or moon says so instead of offering a
    control that could do nothing."""
    bl_label = "World Light"
    bl_context = "world"
    bl_parent_id = 'HALCYON_PT_world'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE and context.world is not None

    def draw_header(self, context):
        from .core import worldlight as _WL
        hs = context.world.halcyon
        row = self.layout.row()
        row.active = hs.mode in _WL.MODES_WITH_LUMINARY
        row.prop(hs, 'world_light', text="")

    def draw(self, context):
        from .core import worldlight as _WL
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        if hs.mode not in _WL.MODES_WITH_LUMINARY:
            layout.label(text="This world type has no sun or moon to "
                              "light with", icon='INFO')
            layout.label(text="Bryce, Physical, a Sky Texture node, an "
                              "HDRI or a cube map do")
            return
        col = layout.column()
        col.active = bool(hs.world_light)
        if hs.mode == 'BRYCE':
            col.label(text="Lit by the Bryce moon" if hs.celestial == 'MOON'
                      else "Lit by the Bryce sun", icon='LIGHT_SUN')
        elif hs.mode == 'PHYSICAL':
            col.label(text="Lit by the Physical sky's sun", icon='LIGHT_SUN')
        elif hs.mode == 'NODES':
            col.label(text="Lit by the Sky Texture node's sun",
                      icon='LIGHT_SUN')
        else:
            col.prop(hs, 'world_light_find')
            if hs.world_light_find == 'MANUAL':
                col.prop(hs, 'world_light_elevation')
                col.prop(hs, 'world_light_azimuth')
                col.prop(hs, 'world_light_color')
        col.prop(hs, 'world_light_strength')
        col.prop(hs, 'world_light_shadow')
        col.prop(hs, 'world_light_shafts')
        if hs.world_light:
            said = _WL.LAST_REPORT.get('text', '')
            if said:
                layout.label(text=said, icon='INFO')
            scene = getattr(context, 'scene', None)
            if any(getattr(ob, 'type', '') == 'LIGHT'
                   and getattr(getattr(ob, 'data', None), 'type', '') == 'SUN'
                   for ob in (getattr(scene, 'objects', None) or ())):
                layout.label(text="The scene's Sun lamps light it as well",
                             icon='ERROR')


class HALCYON_PT_world_atmosphere(_BrycePanel, Panel):
    bl_label = "Atmosphere"
    bl_options = set()

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        col = layout.column(heading="Haze")
        col.prop(hs, 'haze_density', text="Amount")
        col.prop(hs, 'haze_base_height')
        sub = col.column()
        sub.active = hs.haze_density > 0.0
        sub.prop(hs, 'haze_color')
        sub.prop(hs, 'haze_height')
        sub.prop(hs, 'haze_sun_tint')
        sub.prop(hs, 'haze_blend_sky')
        col = layout.column(heading="Atmosphere")
        col.prop(hs, 'atmosphere_density', text="Density")
        sub = col.column()
        sub.active = hs.atmosphere_density > 0.0
        sub.prop(hs, 'atmosphere_color')
        sub.prop(hs, 'atmosphere_falloff')
        col = layout.column(heading="Ground Fog")
        col.prop(hs, 'fog_density', text="Amount")
        sub = col.column()
        sub.active = hs.fog_density > 0.0
        sub.prop(hs, 'fog_color')
        sub.prop(hs, 'fog_height')
        sub.prop(hs, 'fog_base_height')
        sub.prop(hs, 'fog_sun_tint')
        sub.prop(hs, 'fog_blend_sky')
        col.separator()
        col.prop(hs, 'color_perspective')
        col.prop(hs, 'volumetric_world')


class HALCYON_PT_world_cumulus(_BrycePanel, Panel):
    bl_label = "Cumulus"

    def draw_header(self, context):
        self.layout.prop(context.world.halcyon, 'clouds', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        col = layout.column()
        col.active = hs.clouds
        col.prop(hs, 'cloud_cover')
        col.prop(hs, 'cloud_density')
        col.prop(hs, 'cloud_scale')
        col.prop(hs, 'cloud_frequency')
        col.prop(hs, 'cloud_amplitude')
        col.prop(hs, 'cloud_turbulence')
        col.prop(hs, 'cloud_height')
        col.prop(hs, 'cloud_thickness')
        col.prop(hs, 'cloud_softness')
        col.prop(hs, 'cloud_detail')
        col.prop(hs, 'cloud_seed')
        col.separator()
        col.prop(hs, 'cloud_wind')
        col.prop(hs, 'cloud_wind_angle')
        col.separator()
        col.prop(hs, 'cloud_color')
        col.prop(hs, 'cloud_shadow')
        col.prop(hs, 'cloud_rim')
        col.prop(hs, 'cloud_ambience')
        col.prop(hs, 'cloud_shadows')
        col.separator()
        col.prop(hs, 'spherical_clouds')
        col.prop(hs, 'link_clouds_to_view')
        col.prop(hs, 'fixed_cloud_plane')


class HALCYON_PT_world_stratus(_BrycePanel, Panel):
    bl_label = "Stratus"

    def draw_header(self, context):
        self.layout.prop(context.world.halcyon, 'stratus', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        col = layout.column()
        col.active = hs.stratus
        col.prop(hs, 'stratus_amount')
        col.prop(hs, 'stratus_density')
        col.prop(hs, 'stratus_scale')
        col.prop(hs, 'stratus_frequency')
        col.prop(hs, 'stratus_amplitude')
        col.prop(hs, 'stratus_altitude')
        col.prop(hs, 'stratus_squash')
        col.prop(hs, 'stratus_sharpness')
        col.prop(hs, 'stratus_detail')
        col.separator()
        col.prop(hs, 'stratus_color')


class HALCYON_PT_world_effects(_BrycePanel, Panel):
    bl_label = "Rainbow & Stars"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        col = layout.column(heading="Rainbow")
        col.prop(hs, 'rainbow', text="Enable")
        sub = col.column()
        sub.active = hs.rainbow
        sub.prop(hs, 'rainbow_intensity')
        sub.prop(hs, 'rainbow_radius')
        sub.prop(hs, 'rainbow_width')
        sub.prop(hs, 'rainbow_secondary')
        col = layout.column(heading="Stars")
        col.prop(hs, 'stars', text="Enable")
        sub = col.column()
        sub.active = hs.stars
        sub.prop(hs, 'star_density')
        sub.prop(hs, 'star_brightness')
        sub.prop(hs, 'star_size')
        sub.prop(hs, 'old_stars')
        col.separator()
        col.prop(hs, 'comets')
        sub = col.column()
        sub.active = hs.comets > 0.0
        sub.prop(hs, 'comet_count')
        sub.prop(hs, 'comet_speed')
        sub.prop(hs, 'comet_length')
        sub.prop(hs, 'comet_width')
        sub.prop(hs, 'comet_tail_sun')
        sub.prop(hs, 'comet_color')


def prefs(context=None):
    """Add-on preferences, or None if they cannot be reached."""
    import bpy as _bpy
    ctx = context or getattr(_bpy, 'context', None)
    try:
        return ctx.preferences.addons[__package__].preferences
    except Exception:                                           # noqa: BLE001
        return None


def debug_enabled(context=None):
    p = prefs(context)
    return bool(getattr(p, 'debug_mode', False))


def material_state(mat):
    """(model, converted) for a material, without evaluating anything."""
    if mat is None:
        return '-', False
    hs = getattr(mat, 'halcyon', None)
    if hs is not None and hs.use_override:
        return hs.model, True
    if _uses_nodes(mat) and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.bl_idname == 'HALCYON_ShaderNode':
                return node.model, True
            if node.bl_idname == 'HALCYON_ConsoleShaderNode':
                # R252: the Console Emulation Shader names its machine
                from .core.console import label_of
                try:
                    props = {k: getattr(node, k) for k in
                             ('console', 'gc_type', 'm2_type', 'm3_type',
                              'ds_type', 'ps1_type', 'ps2_type', 'psp_type',
                              'sat_type', 'n64_type', 's22_type', 'dc_type',
                              'pc_type', 'pcx_base', 'md_type', 'sfx_type',
                              'jag_type', 'tdo_type', 'rw_type')
                             if hasattr(node, k)}
                    return label_of(props), True
                except Exception:                               # noqa: BLE001
                    return 'Console', True
            if node.bl_idname == 'HALCYON_BIMaterialNode':
                return ('CONSTANT' if node.shadeless else
                        f'BI {node.diff_shader}/{node.spec_shader}'), True
            if node.bl_idname in ('HALCYON_MaxStandardNode',
                                  'HALCYON_MaxRaytraceNode'):
                return f'3ds Max {node.shader_type}', True
            # R253: the cel masters are converted materials too -- the
            # slot list used to label them 'not converted'
            if node.bl_idname == 'HALCYON_AnimeShaderNode':
                style = str(getattr(node, 'style', 'CUSTOM') or 'CUSTOM')
                return (f'Anime {style}' if style != 'CUSTOM'
                        else 'Anime'), True
            if node.bl_idname == 'HALCYON_CartoonNode':
                era = str(getattr(node, 'era', 'CUSTOM') or 'CUSTOM')
                return (f'Cartoon {era}' if era != 'CUSTOM'
                        else 'Cartoon'), True
        for node in mat.node_tree.nodes:
            if node.bl_idname == 'HALCYON_CodeNode':
                return 'CODED', True
    return 'auto', False


class HALCYON_UL_materials(bpy.types.UIList):
    """Material slots with the Halcyon model each one resolves to."""

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index):
        mat = item.material
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            if mat is None:
                row.label(text="(empty slot)", icon='MATERIAL')
                return
            row.prop(mat, 'name', text="", emboss=False,
                     icon_value=layout.icon(mat))
            model, converted = material_state(mat)
            sub = row.row()
            sub.alignment = 'RIGHT'
            sub.active = converted
            sub.label(text=model.replace('_', ' ').title() if converted
                      else "not converted")
            row.label(text="", icon='CHECKMARK' if converted else 'DOT')
        else:
            layout.label(text="", icon_value=icon)


class HALCYON_OT_adopt_shadow_settings(Operator):
    """Point lights back at the render settings' shadow quality.

    A light whose own Map Size or Bias is set overrides the render
    sliders -- and every light saved before 1.30.1 carries the old
    per-light defaults (512 / 0.02) explicitly, which is why raising the
    render setting's Shadow Map Size changed nothing in older scenes.
    This clears the per-light overrides to inherit: Map Size, Bias and
    Samples to 0, Map Depth to Inherit. Softness and Density are the
    light's own (a multiplier and a strength, not overrides) and stay.
    """

    bl_idname = 'halcyon.adopt_shadow_settings'
    bl_label = "Use Render Shadow Settings"
    bl_options = {'REGISTER', 'UNDO'}

    scope: EnumProperty(name="Scope", items=(
        ('ACTIVE', "Active Light", ""),
        ('SCENE', "Every Light in the Scene", "")), default='SCENE')

    def execute(self, context):
        if self.scope == 'ACTIVE':
            lights = [context.light] if getattr(context, 'light', None) \
                else []
        else:
            lights = [ob.data for ob in context.scene.objects
                      if getattr(ob, 'type', '') == 'LIGHT'
                      and getattr(ob, 'data', None) is not None]
        n = 0
        for light in lights:
            hs = getattr(light, 'halcyon', None)
            if hs is None:
                continue
            if hs.shadow_map_size != 0 or hs.shadow_bias != 0.0 \
                    or getattr(hs, 'shadow_samples', 0) != 0 \
                    or getattr(hs, 'shadow_map_depth',
                               'INHERIT') != 'INHERIT':
                hs.shadow_map_size = 0
                hs.shadow_bias = 0.0
                # the two overrides the button used to leave behind: a
                # lamp's own Samples (0 = the render's) and its Map
                # Depth -- the panel it sits under lists both
                if hasattr(hs, 'shadow_samples'):
                    hs.shadow_samples = 0
                if hasattr(hs, 'shadow_map_depth'):
                    hs.shadow_map_depth = 'INHERIT'
                n += 1
        self.report({'INFO'},
                    f"{n} light(s) now inherit the render shadow settings"
                    if n else "Every light already inherits them")
        return {'FINISHED'}


def light_shadow_method(light, hs, sh, cast=None):
    """The shadow method that will RUN for one light -- 'NONE', 'MAP',
    'RAY' or 'PLANAR' -- from the light's own settings `hs` and the
    render's `sh`, by the renderer's rule (core/lights.visibility): the
    Shadows master and the light's None veto first, a hemi sun, a Screen
    Spotlight and an Ambient Only light never shadow, then the render's
    Shadow Method decides for every light unless it is Per Light. The
    light panel greys its rows by this, not by the light's menu.

    `cast` stands in for Blender's Cast Shadow checkbox when given: the
    Light panel asks what the light would do with the box ticked, to
    know whether the box decides anything."""
    on, method, _rays, _n = render_shadow_state(sh)
    if hs.shadow == 'NONE' or not on:
        return 'NONE'
    kind = getattr(light, 'type', '')
    if kind == 'SUN' and getattr(hs, 'hemi', False):
        return 'NONE'
    if kind == 'SPOT' and getattr(hs, 'screen_spot', False):
        # the Model 3 ellipse is pinned to the screen: nothing to cast
        return 'NONE'
    if getattr(hs, 'ambient_only', False):
        # no member of the frame's lamp list (core/lights.is_ambient_lamp)
        return 'NONE'
    if not (getattr(light, 'use_shadow', True) if cast is None else cast):
        # Blender's own Shadow checkbox: the export honours it
        return 'NONE'
    if method is None or method == 'PER_LIGHT':
        # (no render method in reach: the light's own menu)
        return hs.shadow
    return method


def light_shadow_veto(light, hs, sh):
    """Why this light casts no shadow WHATEVER its own Shadows menu and
    Blender's Cast Shadow say, as the panel's one line -- or None while
    those two rows still decide (R254). The Shadows block of Halcyon
    Light and the Cast Shadow row of the Light panel grey by it and
    print it. Without render settings in reach (the panel preview, a
    test's bare context) there is nothing to judge by: None."""
    on, method, _rays, _n = render_shadow_state(sh)
    if method is None:
        return None
    if not on:
        return "Shadows are switched off for the render"
    if getattr(hs, 'ambient_only', False):
        return "An Ambient Only light casts no shadows"
    kind = getattr(light, 'type', '')
    if kind == 'SUN' and getattr(hs, 'hemi', False):
        return "A hemi light casts no shadows"
    if kind == 'SPOT' and getattr(hs, 'screen_spot', False):
        return "A Screen Spotlight casts no shadows"
    return None


def light_samples(hs, sh):
    """The Samples one light's shadow runs with: its own when set, else
    the render's (core/lights.shadow_sample_count's panel twin)."""
    own = int(getattr(hs, 'shadow_samples', 0) or 0)
    return own if own > 0 else render_shadow_state(sh)[3]


def light_map_depth(hs, sh):
    """'CLASSIC' or 'MIDPOINT': what this light's shadow map stores, its
    own Map Depth or the render's (core/lights.midpoint_map's twin)."""
    own = str(getattr(hs, 'shadow_map_depth', 'INHERIT') or 'INHERIT')
    if own != 'INHERIT':
        return own
    return str(getattr(sh, 'shadow_map_depth', 'CLASSIC') or 'CLASSIC')


def render_shadow_state(sh):
    """(Shadows on, Shadow Method or None, Ray Shadows on, Samples) of
    the render settings `sh`, each with the renderer's own default when
    `sh` is missing or does not carry it."""
    return (bool(getattr(sh, 'shadows', True)),
            getattr(sh, 'shadow_default', None),
            bool(getattr(sh, 'ray_shadows', True)),
            int(getattr(sh, 'shadow_samples', 4) or 4))


def shadow_method_label(key):
    """The Shadow Method menu's own label for an item key."""
    from .properties import SHADOW_MODE
    for item in SHADOW_MODE:
        if item[0] == key:
            return item[1]
    return str(key).replace('_', ' ').title()


def light_has_size(light):
    """Whether the light's size dial is above zero: Radius for a point
    or spot, Angle for a sun, Size for an area light."""
    kind = getattr(light, 'type', '')
    if kind == 'SUN':
        return float(getattr(light, 'angle', 0.0) or 0.0) > 0.0
    if kind == 'AREA':
        # (a Rectangle or an Ellipse is sized while either side is)
        side = float(getattr(light, 'size', 0.0) or 0.0)
        if str(getattr(light, 'shape', 'SQUARE')) in ('RECTANGLE',
                                                      'ELLIPSE'):
            side = max(side, float(getattr(light, 'size_y', 0.0) or 0.0))
        return side > 0.0
    return float(getattr(light, 'shadow_soft_size', 0.0) or 0.0) > 0.0


def light_size_dial(light):
    """The name the Light panel draws a light's size dial under."""
    kind = getattr(light, 'type', '')
    return "Angle" if kind == 'SUN' else "Size" if kind == 'AREA' \
        else "Radius"


def light_no_shadow_reason(light, hs, sh, cast=None):
    """Why one light casts no shadow, as a short phrase for a note, or
    None while it casts one (R254). The vetoes of light_shadow_veto
    first, then the light's own Shadows menu, the render's None,
    Blender's Cast Shadow and a traced light with Ray Shadows off.
    `cast` is light_shadow_method's: True asks what holds whatever the
    Cast Shadow box says."""
    veto = light_shadow_veto(light, hs, sh)
    if veto:
        return veto
    _on, method, rays, _n = render_shadow_state(sh)
    if hs.shadow == 'NONE':
        return "Shadows is None for this light"
    if method == 'NONE':
        return "The render's Shadow Method is None"
    if not (getattr(light, 'use_shadow', True) if cast is None else cast):
        return "Cast Shadow is off"
    if light_shadow_method(light, hs, sh, cast=cast) == 'RAY' and not rays:
        return "Ray Shadows is off for the render"
    return None


def light_size_note(light, hs, sh):
    """None while the light's size dial (Radius, a Sun's Angle, an Area
    lamp's Size) changes the picture, else the one line that says why
    it does not (R254) -- the Light panel greys the dial by it.

    The readers of the size are few (export.py, core/lights.visibility,
    core/softmap.lamp_shape, core/lights.cookie blur): the soft shadow,
    mapped or traced, at more than one Sample; the blur of a projected
    image; the Power of a lamp with Normalize off; and an Area lamp's
    lit field. With none of them in force the dial moved no pixel and
    nothing said so, which is how "the lights do not get softer with
    size" reads from the user's chair."""
    dial = light_size_dial(light)
    if not getattr(light, 'normalize', True):
        return None                 # the Power grows with the size
    if getattr(hs, 'ambient_only', False):
        return f"Ambient Only: {dial} is not read"
    kind = getattr(light, 'type', '')
    if kind == 'AREA':
        return None                 # the Size shapes the lit field
    if kind == 'SPOT' and getattr(hs, 'screen_spot', False):
        return f"Screen Spotlight: {dial} is not read"
    if getattr(hs, 'cookie', None) is not None:
        return None                 # softens the projected image
    why = light_no_shadow_reason(light, hs, sh)
    if why:
        return f"{why}: {dial} is not read"
    eff = light_shadow_method(light, hs, sh)
    if eff == 'NONE':
        return f"This light casts no shadow: {dial} is not read"
    if eff == 'PLANAR':
        return f"Planar shadows are hard: {dial} is not read"
    if light_samples(hs, sh) <= 1:
        return f"Samples is 1, shadows are hard: {dial} is not read"
    return None


def light_limit_note(context, light):
    """(line, line) when the last render's Light Limit left THIS lamp
    unlit, else None (R254). The Lighting panel names the lamps a
    render dropped; on the lamp itself every row then moved no pixel
    with no word why. The same report (core/lights.LAST_LIMIT_REPORT)
    under the same conditions: the limit and the mode are still that
    render's, and a report stamped with a scene is this scene's. The
    lamp is looked up by its object's name, as the report lists it; a
    pinned datablock has no object to ask."""
    ob = getattr(context, 'object', None)
    if ob is None or getattr(ob, 'data', None) != light:
        return None
    scene = getattr(context, 'scene', None)
    sh = getattr(scene, 'halcyon', None)
    if sh is None:
        return None
    try:
        from .core.lights import LAST_LIMIT_REPORT as rep
    except Exception:                                           # noqa: BLE001
        return None
    if not rep.get('unlit') \
            or rep.get('max_lights') != getattr(sh, 'max_lights', None) \
            or rep.get('mode') != getattr(sh, 'light_limit_mode', None):
        return None
    stamp = rep.get('scene')
    if stamp is not None and stamp != (
            getattr(scene, 'session_uid', None)
            or getattr(scene, 'name', None)):
        return None
    if getattr(ob, 'name', None) not in rep['unlit']:
        return None
    return ("Last render: this lamp was NOT LIT",
            f"The Light Limit of {int(rep['max_lights'])} left it out "
            "(Render > Lighting)")


class HALCYON_OT_shadows_per_light(Operator):
    """Set the render's Shadow Method to Per Light.

    Under any other method the render decides for every light and a
    light's own Shadows menu is only read for None; under Per Light each
    light uses the method its own menu names. Lights left on their
    default (Shadow Map) keep mapping.
    """

    bl_idname = 'halcyon.shadows_per_light'
    bl_label = "Per-Light Shadow Methods"
    bl_description = ("Set the render's Shadow Method to Per Light, so "
                      "that every light casts by the method its own "
                      "Shadows menu names")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        hs = context.scene.halcyon
        if hs.shadow_default == 'PER_LIGHT':
            self.report({'INFO'}, "The Shadow Method is already Per Light")
            return {'CANCELLED'}
        hs.shadow_default = 'PER_LIGHT'
        _poke_updated(context, context.scene)
        self.report({'INFO'}, "Shadow Method set to Per Light: each light's "
                              "own Shadows menu now decides")
        return {'FINISHED'}


class HALCYON_OT_clear_palette_cache(Operator):
    bl_idname = 'halcyon.clear_palette_cache'
    bl_label = "Rebuild Palette"
    bl_description = ("Discard the locked palette so the next render builds a "
                      "fresh one from the current scene")

    def execute(self, context):
        from .core.palette import clear_caches
        clear_caches()
        self.report({'INFO'}, "Palette cache cleared")
        return {'FINISHED'}


class HALCYON_OT_diagnostics(Operator):
    bl_idname = 'halcyon.diagnostics'
    bl_label = "Print Halcyon Diagnostics"
    bl_description = ("Dump what the engine actually exports -- node trees, "
                      "materials, world and settings -- to the system console")

    def execute(self, context):
        import pprint
        from . import export as _export
        from .engine import _settings_from_scene
        scene = context.scene
        depsgraph = context.evaluated_depsgraph_get()
        st = _settings_from_scene(scene, scene.render.resolution_x,
                                  scene.render.resolution_y)
        warnings = []
        try:
            exported = _export.export_scene(depsgraph, st, warnings)
        except Exception as exc:                                # noqa: BLE001
            self.report({'ERROR'}, f"export failed: {exc}")
            return {'CANCELLED'}
        from .core.render import material_model, material_wire_size
        print("=" * 70)
        print("HALCYON DIAGNOSTICS")
        print("=" * 70)
        print(f"version        : {'.'.join(str(v) for v in _version())}  "
              f"({__package__})")
        mesh = exported.mesh
        print(f"triangles      : {0 if mesh is None or mesh.tris is None else len(mesh.tris)}")
        print(f"objects        : {len(exported.objects)}")
        print(f"lights         : {[(l.type, round(l.energy, 2)) for l in exported.lights]}")
        print(f"images         : {list(getattr(exported, 'images', {}))}")
        print(f"world mode     : {exported.world.mode}  graph={'yes' if exported.world.graph else 'no'}")
        print(f"render pass    : {st.debug_pass}"
              + ("" if st.debug_pass == 'BEAUTY'
                 else "   (the beauty image is replaced by this)"))
        wire = [(i, m.name) for i, m in enumerate(exported.materials)
                if material_model(m, st) == 'WIREFRAME']
        print(f"wire materials : {wire if wire else 'none resolve to WIREFRAME'}"
              f"   mode={st.wire_mode} angle={st.wire_angle}")
        for i, name in wire:
            print(f"                 [{i}] {name!r} wire size "
                  f"{material_wire_size(exported.materials[i])}")
        tri_count = 0 if mesh is None or mesh.tris is None else len(mesh.tris)
        px = max(st.resolution_x * st.resolution_y, 1)
        if wire and tri_count:
            print(f"                 ~{px * 0.5 / tri_count:.1f} pixels per "
                  f"triangle -- under about 5, All Edges fills solid")
        print(f"resolution     : {st.resolution_x}x{st.resolution_y} "
              f"scale={st.output_scale} aa={st.aa_mode}/{st.aa_samples}")
        for m in exported.materials:
            print(f"-- material {m.name!r} model={m.model} override={m.use_override} "
                  f"alpha={getattr(m, 'has_alpha', False)}")
            if m.graph:
                for nid, nd in m.graph['nodes'].items():
                    links = [(i['name'], i['link']) for i in nd['inputs'] if i['link']]
                    print(f"     {nd['bl_idname']:34s} props={nd['props']} links={links}")
                print(f"     output node = {m.graph['output']}")
        if exported.world.graph:
            print("-- world graph")
            for nid, nd in exported.world.graph['nodes'].items():
                links = [(i['name'], i['link']) for i in nd['inputs'] if i['link']]
                print(f"     {nd['bl_idname']:34s} props={nd['props']} links={links}")
            print(f"     output node = {exported.world.graph['output']}")
        if warnings:
            print("warnings:", warnings)
        print("=" * 70)
        self.report({'INFO'}, "Diagnostics written to the system console")
        return {'FINISHED'}


#: the job kinds bpy.app.is_job_running can name
_JOB_KINDS = ('RENDER', 'RENDER_PREVIEW', 'OBJECT_BAKE', 'COMPOSITE',
              'SHADER_COMPILATION')


def _running_jobs():
    """Names of the Blender jobs running now (see bpy.app.is_job_running);
    empty when none, or when this Blender cannot say."""
    out = []
    probe = getattr(bpy.app, 'is_job_running', None)
    if probe is None:
        return out
    for kind in _JOB_KINDS:
        try:
            if probe(kind):
                out.append(kind)
        except Exception:                                       # noqa: BLE001
            pass
    return out


class HALCYON_PT_debug(HalcyonPanel, Panel):
    bl_label = "Debug"
    bl_context = "render"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE and debug_enabled(context)

    def draw(self, context):
        layout = self.layout
        hs = context.scene.halcyon
        p = prefs(context)

        col = layout.column()
        col.use_property_split = True
        col.prop(hs, 'debug_pass')
        col.prop(hs, 'show_stats')
        col.prop(hs, 'viewport_gpu')
        if hs.show_stats:
            note = col.row()
            note.active = False
            note.label(text="Breakdown prints to the system console",
                       icon='CONSOLE')
        # R253 (field): Blender greys every Adjust Last Operation (F9)
        # panel and refuses undo / redo while a scene job runs -- name
        # the running ones here, so a render that never ended is seen
        # as what it is instead of as a broken interface
        running = _running_jobs()
        if running:
            warn = layout.box().column(align=True)
            warn.alert = True
            warn.label(text="Blender job running: " + ", ".join(running),
                       icon='ERROR')
            warn.scale_y = 0.8
            for line in _wrap("While a scene job runs, Blender greys the "
                              "F9 panels and refuses undo and redo. A "
                              "render that never finished shows here; "
                              "Esc in the render window stops it.", 46):
                warn.label(text=line)
        layout.operator('halcyon.diagnostics', icon='CONSOLE')

        box = layout.box()
        box.label(text="Measure this machine", icon='SYSTEM')
        col = box.column(align=True)
        col.operator('halcyon.selftest', icon='PLAY')
        note = box.column(align=True)
        note.active = False
        note.scale_y = 0.8
        for line in _wrap("Compiles and runs the GPU shaders on your driver, "
                          "times thread scaling and the worker pool, and prints "
                          "a report to the console and clipboard.", 46):
            note.label(text=line)

        box = layout.box()
        box.label(text="Experimental", icon='ERROR')
        col = box.column()
        col.use_property_split = True
        # the device switch itself lives at the top of render properties
        # now; this box keeps the per-stage toggles and the capability table
        if str(hs.render_device).upper() == 'GPU':
            from .gpu import capability as _cap
            from .gpu import device as _dev
            gcol = box.column()
            gcol.use_property_split = True
            gcol.prop(hs, 'gpu_shading')
            gcol.prop(hs, 'gpu_raster')
            gcol.prop(hs, 'gpu_hold_context')
            gcol.prop(hs, 'gpu_scissor')
            sub = box.column(align=True)
            sub.scale_y = 0.85
            sub.label(text=_dev.describe(), icon='INFO')
            sub.separator()
            for feat, support, why in _cap.summary():
                row = sub.row()
                if support == _cap.BOTH:
                    row.label(text=feat.replace('_', ' ').title(),
                              icon='CHECKMARK')
                elif support == _cap.NEVER:
                    row.active = False
                    row.label(text=feat.replace('_', ' ').title()
                              + " — CPU only, always", icon='X')
                else:
                    row.active = False
                    row.label(text=feat.replace('_', ' ').title()
                              + " — CPU for now", icon='TIME')
            note = box.row()
            note.active = False
            note.label(text="Unsupported work falls back automatically",
                       icon='INFO')
        col.separator()
        col.prop(hs, 'use_processes')
        sub = col.column()
        sub.active = hs.use_processes
        sub.prop(hs, 'process_count')
        note = box.row()
        note.active = False
        note.label(text="Speedup unverified; falls back if workers fail")

        if p is not None and p.strict_nodes:
            row = layout.row()
            row.active = False
            row.label(text="Strict node evaluation is on", icon='CHECKMARK')


#: R253: the scene menu(s) each Convert to Anime / Cartoon / Game block
#: draws above its scope buttons (HalcyonSettings props)
_CONVERT_CHOICE_PROPS = {
    'ANIME': ('convert_anime_style', 'convert_anime_compat'),
    'CARTOON': ('convert_cartoon_era',),
    'CONSOLE': ('convert_console',),
}


def _draw_convert_target(box, hal, target, label, icon, kinds):
    """R253: one Convert to <target> block -- the label, the scene's
    choice row and the three scope buttons on 'halcyon.convert_to_node'.
    The scene choices ride on the operator's string properties the way
    `model` rides on the master conversion; This Material reconverts
    (force) when the tree already holds the target node, as the master's
    own button does."""
    from .core.convert import TARGET_NODES
    col = box.column(align=True)
    col.label(text=label, icon=icon)
    row = col.row(align=True)
    for prop in _CONVERT_CHOICE_PROPS[target]:
        row.prop(hal, prop, text="")
    row = col.row(align=True)
    for scope, text, sicon in (('ACTIVE', "This Material", 'MATERIAL'),
                               ('SELECTED', "Selected", 'RESTRICT_SELECT_OFF'),
                               ('SCENE', "Scene", 'SCENE_DATA')):
        op = row.operator('halcyon.convert_to_node', text=text, icon=sicon)
        op.target = target
        op.scope = scope
        op.style = hal.convert_anime_style
        op.compat = hal.convert_anime_compat
        op.era = hal.convert_cartoon_era
        op.console = hal.convert_console
        op.force = bool(scope == 'ACTIVE' and TARGET_NODES[target] in kinds)
    if target == 'CONSOLE':
        # R253 (console presets): the active render preset's console_node
        # hint -- a fourth button converts this material to the machine,
        # type and options the preset names (the Console menu untouched)
        from .core.console import label_of
        from .presets.library import console_hint
        hint = console_hint(getattr(hal, 'preset', None))
        if hint:
            row = col.row(align=True)
            op = row.operator('halcyon.convert_to_node', text="From Preset",
                              icon='IMPORT')
            op.target = target
            op.scope = 'ACTIVE'
            op.style = hal.convert_anime_style
            op.compat = hal.convert_anime_compat
            op.era = hal.convert_cartoon_era
            op.console = str(hint['console'])
            op.from_preset = True
            op.force = bool(TARGET_NODES[target] in kinds)
            col.label(text=f"Preset: {label_of(hint)}")


class HALCYON_PT_material(HalcyonPanel, Panel):
    bl_label = "Halcyon Material"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        # An object with no material at all still needs this panel -- it is
        # where the slot list and the New button live. Requiring a material to
        # already exist made it impossible to create the first one from here.
        if context.engine != ENGINE:
            return False
        ob = context.object
        return (context.material is not None
                or (ob is not None and hasattr(ob, 'material_slots')))

    def draw(self, context):
        layout = self.layout
        ob = context.object
        mat = context.material

        if ob is not None and hasattr(ob, 'material_slots'):
            slots = ob.material_slots
            # always drawn, whatever the slot count: this is the only way to add
            # a material from this panel
            row = layout.row()
            row.template_list('HALCYON_UL_materials', '', ob, 'material_slots',
                              ob, 'active_material_index',
                              rows=min(max(len(slots), 2), 8))
            col = row.column(align=True)
            col.operator('object.material_slot_add', icon='ADD', text="")
            col.operator('object.material_slot_remove', icon='REMOVE', text="")

            slot = slots[ob.active_material_index] if len(slots) else None
            if slot is not None:
                layout.template_ID(slot, 'material', new='halcyon.material_new')
            else:
                layout.operator('object.material_slot_add',
                                text="New Material Slot", icon='ADD')

            # the edit-mode trio: put THIS material on the selected faces,
            # or grab every face already wearing it
            if slot is not None and getattr(ob, 'mode', '') == 'EDIT':
                sub = layout.row(align=True)
                sub.operator('object.material_slot_assign', text="Assign")
                sub.operator('object.material_slot_select', text="Select")
                sub.operator('object.material_slot_deselect', text="Deselect")

            if len(slots) > 1:
                n_conv = sum(1 for sl in slots if material_state(sl.material)[1])
                sub = layout.row()
                sub.active = False
                sub.label(text=f"{n_conv} of {len(slots)} slots converted")
            layout.separator()

        if mat is None:
            info = layout.column(align=True)
            info.active = False
            info.label(text="No material on this slot yet", icon='INFO')
            info.label(text="Use New above, then convert it")
            return
        hs = mat.halcyon

        # R253: the node kinds in the tree, read once -- the header and
        # the nine Convert to Anime / Cartoon / Game buttons consult it
        kinds = {n.bl_idname for n in mat.node_tree.nodes} \
            if (_uses_nodes(mat) and mat.node_tree) else set()
        has_master = bool(_uses_nodes(mat) and mat.node_tree and any(
            n.bl_idname in ('HALCYON_ShaderNode', 'HALCYON_BIMaterialNode',
                            'HALCYON_MaxStandardNode', 'HALCYON_MaxRaytraceNode',
                            'HALCYON_ConsoleShaderNode',
                            'HALCYON_AnimeShaderNode', 'HALCYON_CartoonNode')
            for n in mat.node_tree.nodes))
        box = layout.box()
        row = box.row()
        row.label(text="Halcyon Shader" if has_master else "Convert Material",
                  icon='CHECKMARK' if has_master else 'NODE_MATERIAL')
        hal = context.scene.halcyon
        det = box.column(align=True)
        det.prop(hal, 'convert_detection', text="Detection")
        if hal.convert_detection == 'SET':
            det.prop(hal, 'convert_model', text="")
        _model = 'AUTO' if hal.convert_detection == 'AUTO' \
            else (hal.convert_model or 'AUTO')
        col = box.column(align=True)
        op = col.operator('halcyon.convert_materials', text="Convert This Material",
                          icon='MATERIAL')
        op.scope = 'ACTIVE'
        op.force = has_master
        op.model = _model
        op = col.operator('halcyon.convert_materials',
                          text="Convert Selected Objects", icon='RESTRICT_SELECT_OFF')
        op.scope = 'SELECTED'
        op.model = _model
        op = col.operator('halcyon.convert_materials', text="Convert Whole Scene",
                          icon='SCENE_DATA')
        op.scope = 'SCENE'
        op.model = _model
        box.label(text="Textures are relinked, not discarded", icon='INFO')

        col = box.column(align=True)
        col.label(text="To Blender Internal:", icon='SHADING_SOLID')
        op = col.operator('halcyon.convert_to_bi', text="This Material",
                          icon='MATERIAL')
        op.scope = 'ACTIVE'
        op = col.operator('halcyon.convert_to_bi', text="Selected Objects",
                          icon='RESTRICT_SELECT_OFF')
        op.scope = 'SELECTED'
        op = col.operator('halcyon.convert_to_bi', text="Whole Scene",
                          icon='SCENE_DATA')
        op.scope = 'SCENE'

        # R253: the three other masters, each with the scene's choice
        # above its three scope buttons (one operator, a target enum)
        _draw_convert_target(box, hal, 'ANIME', "To Anime Shader:",
                             'IPO_CONSTANT', kinds)
        _draw_convert_target(box, hal, 'CARTOON', "To Cartoon Shader:",
                             'IPO_CONSTANT', kinds)
        _draw_convert_target(box, hal, 'CONSOLE', "To Game (Console):",
                             'SYSTEM', kinds)

        # R202: the template shelf moved to the Shader Editor's Add
        # menu (Add > Pre-Made > Bryce / Halcyon) -- a note points the
        # way for anyone who reaches for it here
        note = layout.row()
        note.active = False
        note.label(text="Templates: Shader Editor > Add > Pre-Made",
                   icon='PRESET')

        box = layout.box()
        box.label(text="Bake", icon='RENDER_STILL')
        col = box.column(align=True)
        op = col.operator('halcyon.bake_lightmap', text="Bake Lightmap",
                          icon='LIGHT_SUN')
        op.mode = 'COMBINED'
        op = col.operator('halcyon.bake_lightmap',
                          text="Bake Ambient Occlusion", icon='SHADING_RENDERED')
        op.mode = 'AO'
        box.label(text="Into the active UV layout, as a new image",
                  icon='INFO')

        layout.separator()
        # R208: hair geometry -- the strand convention switch
        layout.prop(hs, 'strand')
        row = layout.row(align=True)
        row.prop(hs, 'alpha_mode', text="Alpha")
        if hs.alpha_mode in ('CLIP', 'CLIP_BLEND'):
            row.prop(hs, 'alpha_clip', text="")
        # R251: the per-material blend equation (PS1 glow beside glass)
        row = layout.row(align=True)
        row.prop(hs, 'blend_mode', text="Blend")
        if hs.blend_mode == 'THIN_WALL':
            # R251 C095: Max's Thickness Offset rides the Blend row
            row.prop(hs, 'thin_wall_offset', text="")
        if hs.blend_mode == 'IMAGINE_FOG':
            # R251 C101: Imagine's Fog Length rides the Blend row
            row.prop(hs, 'fog_length', text="")
        # R251 C126: Blender 2.4x's Zoffs / ZInvert
        row = layout.row(align=True)
        row.prop(hs, 'z_offset')
        row.prop(hs, 'z_invert')
        # R219: shadow flags apply to EVERY material, node-shaded or
        # overridden -- they sat in the override column below, greyed
        # out for the node materials that needed them most (fur shells)
        row = layout.row(align=True)
        row.prop(hs, 'cast_shadow')
        row.prop(hs, 'receive_shadow')
        # R251 C134: the gel of the Tron printer's matte -- a flag for
        # every material, node-shaded or overridden
        layout.prop(hs, 'glow_gel')
        # R251 C020/C036: the material as an authored shadow volume
        layout.prop(hs, 'volume_role')
        row = layout.row(align=True)
        row.prop(hs, 'polygon_id')
        if hs.volume_role == 'DS_SHADOW':
            row.prop(hs, 'shadow_alpha')
        # R220: this material's say over the cartoon outline pass
        # R233: the cel or the painting
        row = layout.row(align=True)
        row.prop(hs, 'paint_mode', text="Paint Mode")
        row = layout.row(align=True)
        row.prop(hs, 'ink_mode', text="Ink")
        if hs.ink_mode != 'OFF':
            row = layout.row(align=True)
            row.prop(hs, 'ink_use_color', text="")
            sub = row.row(align=True)
            sub.active = hs.ink_use_color
            sub.prop(hs, 'ink_color', text="")
            row.prop(hs, 'ink_width')
            # R239: the Guilty Gear vertex-colour line control
            row = layout.row(align=True)
            row.prop(hs, 'ink_vc', text="Line Control")
        layout.prop(hs, 'use_override')
        if not hs.use_override:
            layout.label(text="Using this material's node tree", icon='NODETREE')
        layout.use_property_split = True
        col = layout.column()
        col.active = hs.use_override
        col.prop(hs, 'model')
        col.separator()
        col.prop(hs, 'diffuse')
        col.prop(hs, 'diffuse_level')
        col.prop(hs, 'specular')
        col.prop(hs, 'specular_level')
        col.prop(hs, 'glossiness')
        col.prop(hs, 'soften')
        col.separator()
        col.prop(hs, 'roughness')
        col.prop(hs, 'metallic')
        col.prop(hs, 'anisotropy')
        col.prop(hs, 'aniso_rotation')
        col.separator()
        col.prop(hs, 'ambient_level')
        col.prop(hs, 'emission')
        col.prop(hs, 'emission_level')
        col.prop(hs, 'opacity')
        col.prop(hs, 'ior')
        col.prop(hs, 'reflect_level')
        col.separator()
        row = col.row(align=True)
        row.prop(hs, 'two_sided')
        row.prop(hs, 'shadeless')
        col.prop(hs, 'wire')
        if hs.wire or hs.model == 'WIREFRAME':
            col.prop(hs, 'wire_size')

        # ---- Halo: BI's other material type, never gated by Override.
        # R253: the kit lives on the Halo node now. The panel shows the
        # node when there is one; the DEPRECATED legacy kit with a
        # convert button when a file still carries hs.halo without a
        # node; else the Add Halo Node button. The `halo` checkbox is
        # no longer drawn -- the panel path is creation-locked
        layout.separator()
        hcol = layout.column()
        from .export import halo_node_of as _halo_node_of
        _hnode = _halo_node_of(mat) if mat is not None else None
        if _hnode is not None:
            box = hcol.box()
            box.label(text=f"Halo node: {_hnode.name}", icon='PARTICLES')
            note = box.row()
            note.active = False
            note.label(text="Edit it in the Shader Editor; the mesh's "
                            "vertices glow, faces do not draw",
                       icon='INFO')
        elif not hs.halo:
            hcol.operator('halcyon.halo_node', text="Add Halo Node",
                          icon='PARTICLES')
        if _hnode is None and hs.halo:
            warn = hcol.box()
            warn.label(text="Legacy halo settings (deprecated) -- "
                            "convert to a Halo node", icon='ERROR')
            warn.operator('halcyon.halo_node', text="Convert to Halo Node",
                          icon='PARTICLES')
            sub = hcol.column()
            sub.prop(hs, 'halo_shape')
            if hs.halo_shape == 'IMAGE':
                sub.template_ID(hs, 'halo_image', open='image.open')
            row = sub.row(align=True)
            row.prop(hs, 'halo_aspect')
            row.prop(hs, 'halo_rotation')
            sub.prop(hs, 'halo_color')
            sub.prop(hs, 'halo_gradient')
            if hs.halo_gradient:
                row = sub.row(align=True)
                row.prop(hs, 'halo_gradient_type', text="")
                row.prop(hs, 'halo_gradient_noise')
                if hs.halo_gradient_noise > 0.0:
                    sub.prop(hs, 'halo_grad_noise_speed')
                ramp_node = None
                if mat is not None and mat.use_nodes and mat.node_tree:
                    ramp_node = mat.node_tree.nodes.get('__halo_ramp')
                if ramp_node is not None:
                    sub.template_color_ramp(ramp_node, 'color_ramp',
                                            expand=True)
                    op = sub.operator('halcyon.halo_ramp',
                                      text="Remove Ramp (use the two "
                                           "colours)", icon='X')
                    op.remove = True
                else:
                    sub.prop(hs, 'halo_color2')
                    op = sub.operator('halcyon.halo_ramp',
                                      text="Use a Colour Ramp instead",
                                      icon='COLOR')
                    op.remove = False
            row = sub.row(align=True)
            row.prop(hs, 'halo_noise')
            row.prop(hs, 'halo_noise_scale')
            if hs.halo_noise > 0.0:
                sub.prop(hs, 'halo_noise_speed')
            row = sub.row(align=True)
            row.prop(hs, 'halo_bolts')
            row.prop(hs, 'halo_bolt_width')
            if hs.halo_bolts:
                row = sub.row(align=True)
                row.prop(hs, 'halo_bolt_color', text="")
                row.prop(hs, 'halo_bolt_speed')
            row = sub.row(align=True)
            row.prop(hs, 'halo_rays')
            row.prop(hs, 'halo_ray_sharp')
            if hs.halo_rays:
                sub.prop(hs, 'halo_ray_color', text="Ray Colour")
            sub.prop(hs, 'halo_alpha')
            sub.prop(hs, 'halo_size')
            sub.prop(hs, 'halo_hardness')
            sub.prop(hs, 'halo_add')
            sub.prop(hs, 'halo_seed')
            row = sub.row(align=True)
            row.prop(hs, 'halo_rand_hue', text="Hue")
            row.prop(hs, 'halo_rand_sat', text="Sat")
            row.prop(hs, 'halo_rand_val', text="Val")
            row = sub.row(align=True)
            row.prop(hs, 'halo_hue_shift', text="Hue Shift")
            row.prop(hs, 'halo_sat_shift', text="Sat")
            row.prop(hs, 'halo_val_shift', text="Val")
            row = sub.row(align=True)
            row.prop(hs, 'halo_pulse')
            row.prop(hs, 'halo_flicker')
            if hs.halo_pulse > 0.0 or hs.halo_flicker > 0.0:
                row = sub.row(align=True)
                psub = row.row()
                psub.active = hs.halo_pulse > 0.0
                psub.prop(hs, 'halo_pulse_speed')
                fsub = row.row()
                fsub.active = hs.halo_flicker > 0.0
                fsub.prop(hs, 'halo_flicker_speed')
            row = sub.row(align=True)
            row.prop(hs, 'halo_spin')
            row.prop(hs, 'halo_anim_speed')
            row = sub.row(align=True)
            row.prop(hs, 'halo_rings')
            rsub = row.row()
            rsub.active = hs.halo_rings
            rsub.prop(hs, 'halo_ring_count', text="")
            if hs.halo_rings:
                sub.prop(hs, 'halo_ring_color')
                sub.prop(hs, 'halo_ring_width')
                sub.prop(hs, 'halo_rings_even')
            row = sub.row(align=True)
            row.prop(hs, 'halo_lines')
            lsub = row.row()
            lsub.active = hs.halo_lines
            lsub.prop(hs, 'halo_line_count', text="")
            if hs.halo_lines:
                sub.prop(hs, 'halo_line_color')
                sub.prop(hs, 'halo_line_width')
            row = sub.row(align=True)
            row.prop(hs, 'halo_star')
            ssub = row.row()
            ssub.active = hs.halo_star
            ssub.prop(hs, 'halo_star_tips', text="")
            row = sub.row(align=True)
            row.prop(hs, 'halo_xalpha')
            row.prop(hs, 'halo_soft')
            row = sub.row(align=True)
            row.prop(hs, 'halo_shaded')
            row.prop(hs, 'halo_puno')
            note = sub.row()
            note.active = False
            note.label(text="The mesh's vertices render as glows; "
                            "its faces do not draw", icon='INFO')


def scene_clock(scene):
    """Seconds of scene time on the frame the editor stands on, by the
    EXPORTER's rule (what a render of this frame writes to Scene.time):
    export.scene_time where the exporter carries the helper, else the
    expression export_scene evaluates. The panel must never keep a
    clock of its own -- a status line that disagrees with the render is
    worse than none."""
    from . import export as _ex
    fn = getattr(_ex, 'scene_time', None)
    if fn is not None:
        return float(fn(scene))
    return scene.frame_current / max(scene.render.fps, 1)


def light_style_status(hs, scene):
    """(text, icon) saying what the lamp's Light Style does on the
    current frame, or None for a steady lamp or without a scene to read
    the clock from (R254).

    A style is animated and a still shows ONE step of it: at Blender's
    frame 1 six of the eleven styles render exactly like Normal and
    three switch the lamp off, and nothing in the panel said which. The
    gain is core.lights.style_gain at scene_clock -- the number the
    render multiplies the Power by."""
    if str(getattr(hs, 'light_style', 'NORMAL') or 'NORMAL') == 'NORMAL' \
            or scene is None:
        return None
    try:
        from .core import lights as _LI
        t = scene_clock(scene)
        gain = float(_LI.style_gain(hs, t))
        step, steps = _LI.style_step(hs, t)
        frame = int(scene.frame_current)
    except Exception:                                           # noqa: BLE001
        return None
    if gain == 0.0:
        return (f"Animated: the lamp is DARK on frame {frame} "
                f"(step {step + 1} of {steps})", 'ERROR')
    return (f"Animated: Power x{gain:.2f} on frame {frame} "
            f"(step {step + 1} of {steps})", 'TIME')


#: R254: the distance dials each falloff law reads, as the Light panel's
#: rows -- (property, label; None = the property's own name). ONE table
#: for a law chosen on the lamp and for one arriving through Scene
#: Default; core/lights.attenuate and decay_law are the readers, and
#: tests/test_r254_falloff.py holds the two against each other (a dial
#: is drawn exactly when the law reads it). None, Inverse and Inverse
#: Square read no dial at all.
FALLOFF_ROWS = {
    'CUSTOM': (('decay_start', None), ('decay_end', None)),
    'BI_LINEAR': (('decay_end', "Distance"),),
    'BI_SQUARE': (('decay_end', "Distance"),),
    'BI_SLIDERS': (('decay_end', "Distance"), ('decay_ld1', None),
                   ('decay_ld2', None)),
    'GL_3TERM': (('decay_ld1', None), ('decay_ld2', None)),
    'POV_FADE_LINEAR': (('decay_end', None),),
    'POV_FADE_SQUARE': (('decay_end', None),),
    'GX_GENTLE': (('decay_end', None),),
    'GX_MEDIUM': (('decay_end', None),),
    'GX_STEEP': (('decay_end', None),),
    'NOMINAL_INVERSE': (('decay_end', "Nominal Distance"),),
    'NOMINAL_INV_SQUARE': (('decay_end', "Nominal Distance"),),
}


def light_falloff_in_use(hs, scene):
    """The falloff law a lamp runs: its own, or the render's Light
    Falloff Default while it is left on Scene Default (core/lights.
    resolved_decay's panel twin). Without a scene, Inverse Square --
    the render setting's own default."""
    mode = str(getattr(hs, 'decay', 'DEFAULT') or 'DEFAULT')
    if mode == 'DEFAULT':
        mode = str(getattr(getattr(scene, 'halcyon', None),
                           'light_falloff_default', None)
                   or 'INVERSE_SQUARE')
    return mode


#: R254: which slider softens a projected image, per lamp kind (the note
#: named "Angle/Radius" for every kind, an Area lamp has neither)
COOKIE_BLUR_NOTE = {
    'SUN': "The lamp's Angle softens the projection",
    'AREA': "Projection Blur softens the projection",
    'POINT': "The lamp's Radius softens the projection",
}


def spot_cone_notes(hs):
    """R254: (rows, notes) under a spot lamp's Cone Law -- the dials the
    law in use reads, and what it does NOT read of the Light panel's
    Blend (greyed there by the same rule). Blender Internal reads
    Blend, or the Hotspot while it is above zero; POV reads the Hotspot
    and the exponent; OpenGL the exponent; the GX functions nothing but
    the Spot Size. A Screen Spotlight has no cone at all."""
    law = str(getattr(hs, 'spot_law', 'BLENDER') or 'BLENDER')
    rows, notes = [], []
    if law in ('BLENDER', 'POV'):
        rows.append('hotspot')
    if law in ('GL11', 'POV'):
        rows.append('spot_exponent')
    if getattr(hs, 'screen_spot', False):
        notes.append("Screen Spotlight: no cone -- these dials are "
                     "not read")
    elif law == 'BLENDER':
        if float(getattr(hs, 'hotspot', 0.0) or 0.0) > 0.0:
            notes.append("Hotspot replaces Blend (Light panel)")
    else:
        notes.append("Blend (Light panel) is not read by this cone law")
        if law == 'POV':
            notes.append("Hotspot sets the soft edge")
    return rows, notes


def lamp_anchor_view(context, light):
    """Where the lamp's screen anchor sits in the render camera's view:
    (x, y, z) with x and y in frame fractions (0..1 inside the frame)
    and z > 0 in front of the camera -- a Sun's anchor is its place in
    the sky. None without a camera or an object (and in the tests)."""
    try:
        from bpy_extras import object_utils as _ou
        from mathutils import Vector as _V
        cam = context.scene.camera
        ob = context.object
        if cam is None or ob is None:
            return None
        if light.type == 'SUN':
            d = (ob.matrix_world.to_3x3()
                 @ _V((0.0, 0.0, -1.0))).normalized()
            pt = cam.matrix_world.translation - d * 1000.0
        else:
            pt = ob.matrix_world.translation
        co = _ou.world_to_camera_view(context.scene, cam, pt)
        return (float(co.x), float(co.y), float(co.z))
    except Exception:                                           # noqa: BLE001
        return None


def shaft_anchor_status(co):
    """R254: (text, icon, hint) for a Sun's Light Shafts given its
    anchor in the camera view (lamp_anchor_view), or None without one.
    The bounds are core/render.shaft_sources' own: behind the camera
    there is no source, nor beyond six half-frames (|ndc| > 6, a frame
    fraction outside -2.5 .. 3.5)."""
    if co is None:
        return None
    if co[2] <= 0.0:
        return ("Sun is BEHIND the render camera -- no shafts", 'ERROR',
                "Tilt the sun so it shines TOWARD the camera's view")
    if not (-2.5 <= co[0] <= 3.5 and -2.5 <= co[1] <= 3.5):
        return ("Sun is far outside the frame -- no shafts", 'ERROR',
                "Aim the camera nearer the sun's place in the sky")
    return ("Light Shafts converge on the sun's place in the sky",
            'CHECKMARK',
            "From pixels brighter than the render's Shaft Threshold")


def object_face_scale(ob):
    """|scale_x| x |scale_y| of an object's world matrix: the lengths of
    its first two columns, the two numbers export._native_light_options
    reads off an Area lamp's object. 1.0 for an object without a matrix
    (and for one too degenerate to measure)."""
    import math
    mw = getattr(ob, 'matrix_world', None)
    if mw is None:
        return 1.0
    try:
        rows = [[float(v) for v in row][:2] for row in list(mw)[:3]]
        nx = math.sqrt(sum(r[0] * r[0] for r in rows))
        ny = math.sqrt(sum(r[1] * r[1] for r in rows))
    except (TypeError, ValueError, IndexError):
        return 1.0
    return nx * ny


def area_watts_label(light, hs, ob=None):
    """What a Blender Internal Area lamp gives in Blender's watts, as
    the panel's one-line note (R254). Power x Distance^2 / 2 is the
    ratio of the 2.79 form factor to Cycles and EEVEE; Gamma off 1
    reshapes the field, so the number is then only a guide.

    A Blender Internal lamp keeps 2.79's gain under OBJECT SCALE (the
    exporter multiplies its energy by scale_x * scale_y to the power
    Gamma, and at Gamma 1 that is the whole of it), so the watts are
    those of the object the panel is drawn for: `ob`, the lamp's
    object, multiplies the number by object_face_scale. The note used
    to print the unscaled lamp's number for any scale -- a lamp scaled
    2 x 2 read 54 W where the matching lamp in watts is 216 W. Without
    an object (a pinned datablock, a test's stub) the number is the
    unscaled lamp's and the line says so."""
    from . import export as _EX
    try:
        w = _EX.area_blender_watts(float(getattr(light, 'energy', 0.0)),
                                   float(getattr(hs, 'decay_end', 25.0)),
                                   'BI')
    except (TypeError, ValueError):
        return ''
    if ob is None:
        tail = " at object scale 1"
    else:
        k = object_face_scale(ob)
        w *= k
        tail = "" if abs(k - 1.0) <= 1e-5 else f" (object scale x{k:.3g})"
    if abs(float(getattr(hs, 'area_gamma', 1.0) or 1.0) - 1.0) > 1e-6:
        return f"About {w:.4g} W in Blender's watts at Gamma 1" \
            + tail.replace(" at ", ", ")
    return f"Gives {w:.4g} W in Blender's watts" + tail


class HALCYON_PT_light_native(HalcyonPanel, Panel):
    """Blender's own Light options -- the ones Halcyon reads, and only
    those.

    R254: the stock panels were forced on (DATA_PT_light and
    DATA_PT_EEVEE_light, both titled Light) and drew rows the engine
    never read, beside rows Halcyon Light drew a second time. This
    panel owns the native rows instead, so a Blender release cannot put
    a dead control in front of the user: type; Temperature and Colour
    (the Tint while Temperature is on); Power or Strength, Exposure,
    Normalize; an Area lamp's power units; the size dial of each type;
    a Spot's Angle, Blend and Show Cone; Cast Shadow. Soft Falloff has
    no meaning here (a lamp lights from its centre) and is not drawn.
    Every lamp attribute is read through getattr: the test stub's lamps
    carry four fields.

    A row greys while the lamp's state leaves it unread, and the row
    under it says why: the size dial without a soft shadow, a projected
    image or Normalize off to read it (light_size_note); Cast Shadow on
    a lamp that casts nothing whatever the box says
    (light_no_shadow_reason); the cone and the size of an Ambient Only
    lamp. A lamp the last render's Light Limit left unlit says so at
    the top (light_limit_note)."""

    bl_label = "Light"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return (context.engine == ENGINE and context.light is not None)

    def draw(self, context):
        layout = self.layout
        light = context.light
        hs = getattr(light, 'halcyon', None)
        kind = str(getattr(light, 'type', 'POINT') or 'POINT')
        sh = getattr(getattr(context, 'scene', None), 'halcyon', None)
        # the lamp's own object, when the panel is drawn for one (a
        # pinned datablock has none): its scale, its ray visibility,
        # its name in the last render's Light Limit report
        ob = getattr(context, 'object', None)
        if ob is not None and getattr(ob, 'data', None) != light:
            ob = None
        # R254: an Ambient Only lamp is a flat level -- its colour and
        # its Power are read and nothing else of this panel is
        ambient = bool(getattr(hs, 'ambient_only', False))
        layout.row().prop(light, 'type', expand=True)
        layout.use_property_split = True
        unlit = light_limit_note(context, light)
        if unlit:
            note = layout.column(align=True)
            note.alert = True
            note.label(text=unlit[0], icon='ERROR')
            note.label(text=unlit[1], icon='BLANK1')

        col = layout.column()
        warm = bool(getattr(light, 'use_temperature', False))
        if hasattr(light, 'use_temperature'):
            heading = col.column(align=True, heading="Temperature")
            row = heading.row(align=True)
            row.prop(light, 'use_temperature', text="")
            sub = row.row()
            sub.active = warm
            sub.prop(light, 'temperature', text="")
        # the blackbody colour multiplies the Colour, which is then a tint
        col.prop(light, 'color', text="Tint" if warm else "Color")

        col = layout.column()
        col.prop(light, 'energy')
        if hasattr(light, 'exposure'):
            col.prop(light, 'exposure')
        if hasattr(light, 'normalize'):
            # (Blender divides a Sun's strength by its disc: at Angle 0
            # there is none, and the switch changes nothing --
            # export.bke_light_area returns 1)
            point_sun = kind == 'SUN' and not float(
                getattr(light, 'angle', 0.0) or 0.0) > 0.0
            row = col.row()
            row.active = not point_sun
            row.prop(light, 'normalize')
            if point_sun:
                note = col.row()
                note.active = False
                note.label(text="Angle is 0: Normalize has no disc to "
                                "divide by", icon='INFO')
        if kind == 'AREA' and hs is not None and hasattr(hs, 'area_power'):
            # what the Power above means. Under Blender Internal units
            # the form factor is normalised at Distance (la->dist), so
            # the dial is a gain: the note says what it comes to, for
            # the object the panel is drawn for (its scale is a gain
            # too). An ambient lamp's level is the Power as typed
            units = col.column()
            units.active = not ambient
            units.prop(hs, 'area_power')
            if str(hs.area_power) == 'BI':
                units.prop(hs, 'decay_end', text="Distance")
                note = units.row()
                note.active = False
                note.label(text=area_watts_label(light, hs, ob), icon='INFO')

        # R254: the size dial greys while nothing reads it -- no soft
        # shadow to shape (one Sample, no shadow at all, a planar one),
        # no projected image to blur, Normalize on -- and the row under
        # it says which. It used to be live in every state
        col = layout.column()
        why = light_size_note(light, hs, sh) if hs is not None else None
        size = col.column()
        size.active = why is None
        if kind in ('POINT', 'SPOT'):
            # softens the shadow; the lamp still lights from its centre
            size.prop(light, 'shadow_soft_size', text="Radius")
        elif kind == 'SUN':
            size.prop(light, 'angle')
        elif kind == 'AREA':
            size.prop(light, 'shape')
            sub = size.column(align=True)
            if str(getattr(light, 'shape', 'SQUARE')) in ('RECTANGLE',
                                                          'ELLIPSE'):
                sub.prop(light, 'size', text="Size X")
                sub.prop(light, 'size_y', text="Y")
            else:
                sub.prop(light, 'size')
        if why:
            note = col.row()
            note.active = False
            note.label(text=why, icon='INFO')
        if kind == 'SPOT':
            col = layout.column()
            cone = col.column()
            cone.active = not ambient
            cone.prop(light, 'spot_size', text="Angle")
            sub = cone.column()
            # Blend is Blender Internal's cone only, and only while
            # the Hotspot is 0: the other cone laws never read it, and
            # a Hotspot above zero replaces it (spot_cone_notes)
            sub.active = (str(getattr(hs, 'spot_law', 'BLENDER')
                              or 'BLENDER') == 'BLENDER'
                          and not float(getattr(hs, 'hotspot', 0.0)
                                        or 0.0) > 0.0
                          and not getattr(hs, 'screen_spot', False))
            sub.prop(light, 'spot_blend', text="Blend", slider=True)
            # (Blender's own viewport overlay: no render reads it)
            col.prop(light, 'show_cone')
            if getattr(light, 'use_square', False):
                # Blender's own Square flag (a 2.79 file opened
                # directly keeps it) renders as the Square cone; drawn
                # only while set, so nothing hidden shapes the beam
                sq = col.row()
                sq.active = not (ambient
                                 or getattr(hs, 'screen_spot', False))
                sq.prop(light, 'use_square', text="Square (Blender's)")

        # R254: Cast Shadow greys while it decides nothing -- the lamp
        # would cast no shadow with the box ticked (a hemi, a Screen
        # Spotlight, an Ambient Only lamp, its own Shadows menu on None,
        # the render's Shadows off or on None, a traced lamp with Ray
        # Shadows off) -- and the row under it says which
        col = layout.column()
        why = light_no_shadow_reason(light, hs, sh, cast=True) \
            if hs is not None else None
        row = col.row()
        row.active = why is None
        row.prop(light, 'use_shadow', text="Cast Shadow")
        if why:
            note = col.row()
            note.active = False
            note.label(text=why, icon='INFO')

        # Blender's Influence switches are honoured where they turn a
        # lobe OFF; each is drawn only while it does, so a default lamp
        # shows none and no hidden switch darkens one
        off = []
        if float(getattr(light, 'diffuse_factor', 1.0)) == 0.0:
            off.append((light, 'diffuse_factor', "Diffuse Factor"))
        if ob is not None and not getattr(ob, 'visible_diffuse', True):
            off.append((ob, 'visible_diffuse', "Diffuse Ray Visibility"))
        if float(getattr(light, 'specular_factor', 1.0)) == 0.0:
            off.append((light, 'specular_factor', "Glossy Factor"))
        if ob is not None and not getattr(ob, 'visible_glossy', True):
            off.append((ob, 'visible_glossy', "Glossy Ray Visibility"))
        if off:
            col = layout.column()
            note = col.row()
            note.active = False
            note.label(text="Blender's Influence switches a lobe off here",
                       icon='INFO')
            for owner, name, text in off:
                col.prop(owner, name, text=text)


class HALCYON_PT_light(HalcyonPanel, Panel):
    bl_label = "Halcyon Light"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return (context.engine == ENGINE and context.light is not None)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        light = context.light
        hs = light.halcyon
        # R254: three states in which the lamp reads only a few of its
        # dials; the rows it does not read grey, and a note beside the
        # switch says so. An Ambient Only lamp is a flat level: its
        # colour, its Power and its Light Style. A Screen Spotlight is
        # an ellipse on the screen: no falloff law, cone, shadow,
        # projection or caustics, and Only Shadow is not read on one.
        # An Only Shadow lamp lights nothing: no highlight, beam, shaft
        # or flare. Every row used to draw live in all three
        ambient = bool(hs.ambient_only)
        screen = light.type == 'SPOT' \
            and bool(getattr(hs, 'screen_spot', False))
        shadow_only = bool(hs.only_shadow) and not (ambient or screen)
        unlit = light_limit_note(context, light)
        if unlit:
            note = layout.column(align=True)
            note.alert = True
            note.label(text=unlit[0], icon='ERROR')
            note.label(text=unlit[1], icon='BLANK1')
        col = layout.column()
        # R254: Colour and Power are the Light panel's rows (above);
        # they were drawn here a second time
        # R253 light options: the lamp's second colour (GL_SPECULAR /
        # dcvSpecular) and Quake's lightstyle flicker. The colour tints
        # the lamp's highlight: greyed on a lamp that throws none
        spec = col.row()
        spec.active = not (ambient or screen or shadow_only
                           or hs.diffuse_only)
        spec.prop(hs, 'specular_color')
        col.prop(hs, 'light_style')
        sub = col.column()
        sub.active = hs.light_style != 'NORMAL'
        sub.prop(hs, 'light_style_rate')
        # R254: what the style does on THIS frame (a still shows one
        # step of it: most styles start on a full step, three on a dark
        # one), read off the exporter's clock
        style_now = light_style_status(hs, getattr(context, 'scene', None))
        if style_now:
            note = col.row()
            note.active = style_now[1] == 'ERROR'
            note.label(text=style_now[0], icon=style_now[1])
        col.separator()
        if light.type == 'AREA':
            # no decay menu for an area lamp: 2.79's lamp_get_visibility
            # skipped its falloff switch for LA_AREA, and so does the
            # engine -- distance speaks only through the form factor.
            # The BI pair instead: Distance (la->dist, the dist^2/A
            # normalisation) and Gamma (la->k, its pow shaping).
            # R254: Distance is drawn beside the Power it scales, in
            # the Light panel, and only under Blender Internal power
            # units -- a lamp in Blender's watts does not read it
            gam = col.row()
            gam.active = not ambient
            gam.prop(hs, 'area_gamma')
        elif light.type != 'SUN':
            # R254: no falloff rows on a Sun or a hemi -- a directional
            # lamp never reaches attenuate() on either road, so the menu
            # and its sliders changed no pixel there
            fall = col.column()
            fall.active = not (ambient or screen)
            fall.prop(hs, 'decay')
            # R254: the rows follow the law the lamp actually RUNS. A
            # lamp left on Scene Default reads its own distance dials
            # for whatever law the render chose, and used to draw none
            # of them (the panel preview and the tests draw without a
            # scene: Inverse Square, the render's own default)
            mode = light_falloff_in_use(hs, getattr(context, 'scene', None))
            if hs.decay == 'DEFAULT' and FALLOFF_ROWS.get(mode):
                note = fall.row()
                note.active = False
                note.label(text="This lamp's dials for the render's "
                                "falloff", icon='INFO')
            # R251 F013: the POV fade distance / GX ref_dist is Falloff
            # End; GL's kl/kq are the Lin/Quad sliders. R253 (D): Max's
            # R0 / LightWave's Range IS Falloff End. R254: the three
            # Blender Internal laws are scaled by it too (their
            # Distance) and drew it nowhere
            # (Blender Internal's two sliders are factors only while
            # above zero: with both at 0 the law is flat and its
            # Distance scales nothing, unless Sphere clips at it)
            flat = (mode == 'BI_SLIDERS' and not hs.bi_sphere
                    and not float(getattr(hs, 'decay_ld1', 0.0) or 0.0) > 0.0
                    and not float(getattr(hs, 'decay_ld2', 0.0) or 0.0) > 0.0)
            for name, text in FALLOFF_ROWS.get(mode, ()):
                if screen and name == 'decay_end':
                    # (a Screen Spotlight reads Falloff End as its
                    # depth: the live row is under its checkbox)
                    continue
                row = fall.row()
                row.active = not (flat and name == 'decay_end')
                if text:
                    row.prop(hs, name, text=text)
                else:
                    row.prop(hs, name)
            if flat and not (ambient or screen):
                note = fall.row()
                note.active = False
                note.label(text="Both sliders are 0: no falloff, Distance "
                                "is not read", icon='INFO')
            if mode.startswith('GX_'):
                fall.prop(hs, 'gx_ref_brite')
            # R254: Blender Internal's Sphere was exported and clipped
            # the lamp on every road with no row to see or clear it. The
            # laws that draw no distance of their own show the one the
            # Sphere clips at while it is on
            fall.prop(hs, 'bi_sphere')
            if hs.bi_sphere and not screen and not any(
                    n == 'decay_end' for n, _t in FALLOFF_ROWS.get(mode, ())):
                fall.prop(hs, 'decay_end', text="Sphere Distance")
            # R253 (E): 3ds Max's Near Attenuation fade-in (the far
            # pair is the Custom Range falloff); never on a Sun or
            # a hemi -- directional lamps carry no attenuation
            # (the fade-in exists while End is above Start: at End 0
            # no Start is read)
            near = fall.row()
            near.active = float(getattr(hs, 'decay_near_end', 0.0)
                                or 0.0) > 0.0
            near.prop(hs, 'decay_near_start')
            fall.prop(hs, 'decay_near_end')
        if light.type == 'SPOT':
            # R251 F012: the cone law, then the dials THAT law reads.
            # R254: Hotspot was drawn for every law and read by POV
            # alone; it is the Blender Internal law's inner angle now
            # and is drawn where it does something (the OpenGL and GX
            # laws have no inner angle), as the exponent always was
            cone = col.column()
            cone.active = not (ambient or screen)
            cone.prop(hs, 'spot_law')
            rows, notes = spot_cone_notes(hs)
            if 'hotspot' in rows:
                cone.prop(hs, 'hotspot')
            if 'spot_exponent' in rows:
                cone.prop(hs, 'spot_exponent')
            for text in notes:
                note = cone.row()
                note.active = False
                note.label(text=text, icon='INFO')
            # R253 (A): Blender Internal's Square cone
            cone.prop(hs, 'spot_square')
            # R251 F015: the Model 3 screen spotlight
            row = col.row()
            row.active = not ambient
            row.prop(hs, 'screen_spot')
            if screen and not ambient:
                # R254: the one distance the ellipse reads -- it is lit
                # at full strength from the camera's near clip to this
                # depth and fades past it (core/lights.screen_spot_lobe)
                # -- had no row unless the falloff law happened to draw
                # one. The rows the ellipse does not read grey
                col.prop(hs, 'decay_end', text="Depth (Falloff End)")
                note = col.column(align=True)
                note.active = False
                note.label(text="An ellipse on the screen, lit to this "
                                "depth:", icon='INFO')
                note.label(text="no falloff, cone, shadow, projection or "
                                "caustics", icon='BLANK1')
        col.separator()
        # The method that will RUN for this lamp is what the rows below
        # grey by: the lamp's own menu only decides under the render's
        # Per Light (None always opts the lamp out), a hemi sun casts
        # nothing, and the Shadows master switches all of it off. The
        # rows used to grey by the lamp's menu alone -- under render
        # Shadow Maps a lamp set to Ray Traced drew its live Clip
        # planes greyed, and under render Ray Traced the dead map rows
        # drew active
        sh = getattr(getattr(context, 'scene', None), 'halcyon', None)
        eff = light_shadow_method(light, hs, sh)
        # a lamp that would trace while the Ray Shadows master is off
        # casts nothing: its rows grey and one row says why
        sh_on, sh_method, sh_rays, sh_samples = render_shadow_state(sh)
        ray_off = eff == 'RAY' and not sh_rays
        # R254: the menu greys while no item of it would change what the
        # lamp casts -- a veto above it (the Shadows master, a hemi, a
        # Screen Spotlight, an Ambient Only lamp, Cast Shadow off, the
        # render's None) or a render that traces with Ray Shadows off
        # -- and the row under it says which. It used to stay live in
        # all of them
        veto = light_shadow_veto(light, hs, sh)
        cast_off = not getattr(light, 'use_shadow', True)
        menu = col.row()
        menu.active = (veto is None and not cast_off
                       and sh_method != 'NONE'
                       and not (sh_method == 'RAY' and not sh_rays))
        menu.prop(hs, 'shadow')
        if sh_method is None:
            pass
        elif veto:
            note = col.row()
            note.active = False
            note.label(text=veto, icon='INFO')
        elif cast_off:
            # Blender's own Shadow checkbox, drawn as Cast Shadow in
            # the Light panel, vetoes the lamp at export
            note = col.row()
            note.active = False
            note.label(text="Cast Shadow is off for this light "
                            "(Light panel)", icon='INFO')
        elif sh_method == 'NONE' or (
                sh_method != 'PER_LIGHT' and hs.shadow != 'NONE'
                and hs.shadow != sh_method):
            # the menu names a method the render's choice overrides:
            # say so the moment it happens, with the way out beside it
            note = col.column(align=True)
            note.active = False
            note.label(text="The render's Shadow Method is "
                            + shadow_method_label(sh_method) + ":",
                       icon='INFO')
            note.label(text="this menu is only read under Per Light",
                       icon='BLANK1')
            col.operator('halcyon.shadows_per_light',
                         text="Let Each Light Choose (Per Light)",
                         icon='LIGHT')
        if ray_off:
            note = col.row()
            note.alert = True
            note.label(text="Ray Shadows is off: this light casts nothing",
                       icon='ERROR')
        sub = col.column()
        sub.active = eff != 'NONE' and not ray_off
        if eff == 'PLANAR' and hasattr(sh, 'planar_plane_z'):
            # the one dial a planar lamp reads lives on the render
            # settings; under Per Light this is where it is reached
            sub.prop(sh, 'planar_plane_z')
        mapped = sub.column()
        mapped.active = eff == 'MAP'
        mapped.prop(hs, 'shadow_map_size')
        # R254: a Midpoint map compares inside the caster's thickness
        # and runs with a Bias of zero (core/lights.visibility), the
        # lamp's own or the render's: the dial greys, and says why
        midpoint = light_map_depth(hs, sh) == 'MIDPOINT'
        bias = mapped.row()
        bias.active = not midpoint
        bias.prop(hs, 'shadow_bias')
        mapped.prop(hs, 'shadow_map_depth')         # R251 C117
        if eff == 'MAP' and midpoint:
            note = mapped.row()
            note.active = False
            note.label(text="A Midpoint map needs no Bias: it is not read",
                       icon='INFO')
        if light.type in ('SPOT', 'POINT'):
            # R253 (F): BI's ClipSta / ClipEnd -- the map's planes
            clip = mapped.column()
            clip.prop(hs, 'shadow_clip_start')
            clip.prop(hs, 'shadow_clip_end')
            if hs.shadow_clip_start > 0.0 or hs.shadow_clip_end > 0.0:
                note = clip.row()
                note.active = False
                note.label(text="The map's near and far planes; "
                                "0 = automatic", icon='INFO')
        if hs.shadow_map_size > 0 or hs.shadow_bias > 0.0 \
                or hs.shadow_map_depth != 'INHERIT' \
                or hs.shadow_samples > 0:
            note = sub.row()
            note.active = False
            note.label(text="Overrides the render setting; 0 = inherit",
                       icon='INFO')
            sub.operator('halcyon.adopt_shadow_settings',
                         text="Use Render Shadow Settings",
                         icon='FILE_REFRESH').scope = 'ACTIVE'
        # R254: one Sample is one tap or one ray for every lamp -- a hard
        # edge that neither the Softness nor the lamp's size softens --
        # and a traced lamp of size 0 sends its one ray whatever Samples
        # says. Each row greys while it is not read, and one note says
        # why. The note
        # used to exist for a traced lamp only, so under Shadow Maps
        # the size dial did nothing with no word anywhere
        one = light_samples(hs, sh) <= 1
        sized = light_has_size(light)
        dial = light_size_dial(light)
        mapped = sub.column()
        mapped.active = eff == 'MAP' and not one
        mapped.prop(hs, 'shadow_softness')
        both = sub.column()
        both.active = eff == 'MAP' or (eff == 'RAY' and sized)
        both.prop(hs, 'shadow_samples')
        if ray_off or eff not in ('MAP', 'RAY'):
            pass
        elif eff == 'MAP' and one:
            note = sub.column(align=True)
            note.active = False
            note.label(text="Samples is 1: mapped shadows are hard,",
                       icon='INFO')
            note.label(text=("neither Softness nor the light's size "
                             "softens them"), icon='BLANK1')
        elif one and light.type == 'AREA':
            # the Size still shapes the lit field: only the shadow's
            # edge does not follow it
            note = sub.column(align=True)
            note.active = False
            note.label(text="Samples is 1: traced shadows are hard,",
                       icon='INFO')
            note.label(text="the Size does not soften them", icon='BLANK1')
        elif one and sized:
            # one ray goes to the lamp's centre: the size dial is dead
            note = sub.row()
            note.active = False
            note.label(text="Samples is 1: traced shadows are hard, "
                            "size is ignored", icon='INFO')
        elif eff == 'RAY' and not sized:
            note = sub.column(align=True)
            note.active = False
            note.label(text=dial + " is 0: traced shadows are hard,",
                       icon='INFO')
            note.label(text="Samples is not read", icon='BLANK1')
        sub.prop(hs, 'shadow_density')
        # (the colour is given back to the lamp's diffuse inside its
        # shadow, never to the highlight)
        row = sub.row()
        row.active = not hs.specular_only
        row.prop(hs, 'shadow_color')
        # R219: every lamp kind projects its cookie -- Spot through the
        # cone, Sun tiled, Point wrapped around, Area off its face
        col.separator()
        proj = col.column()
        proj.active = not (ambient or screen)
        proj.template_ID(hs, 'cookie', open='image.open')
        sub = proj.column()
        sub.active = hs.cookie is not None
        sub.prop(hs, 'cookie_strength')
        if light.type == 'SUN':
            sub.prop(hs, 'cookie_scale')
        sub.prop(hs, 'cookie_extend')
        sub.prop(hs, 'cookie_filter')
        # R253 (G): the slide's Offset / Tiling / Angle (3ds Max's
        # projector-map Coordinates rollout)
        sub.prop(hs, 'cookie_offset')
        sub.prop(hs, 'cookie_tile')
        sub.prop(hs, 'cookie_rotation')
        if light.type == 'AREA':
            # R254: the projection's focus blur reads the lamp's source
            # radius, which Blender's own panel draws for Point and Spot
            # lamps only -- an Area lamp's gel could not be softened, and
            # one converted from a Point was blurred by a value no panel
            # showed
            sub.prop(light, 'shadow_soft_size', text="Projection Blur")
        if hs.cookie is not None and not (ambient or screen):
            # (said only where an image is projected: on a Screen
            # Spotlight the Light panel says the Radius is not read)
            note = sub.row()
            note.active = False
            note.label(text=COOKIE_BLUR_NOTE.get(
                light.type, COOKIE_BLUR_NOTE['POINT']), icon='INFO')
        col.separator()
        # the contribution flags: none is read on an ambient lamp;
        # Diffuse Only changes nothing on a lamp that throws no
        # highlight to remove (Only Shadow, a Screen Spotlight)
        flags = col.column()
        flags.active = not ambient
        if screen or shadow_only:
            # (a row of its own to grey by: the pair shares one row,
            # which only greys whole)
            row = flags.row()
            row.active = False
            row.prop(hs, 'diffuse_only')
            flags.prop(hs, 'specular_only')
        else:
            row = flags.row(align=True)
            row.prop(hs, 'diffuse_only')
            row.prop(hs, 'specular_only')
        if hs.diffuse_only and hs.specular_only:
            # R254: the two boxes sit side by side and cancel each
            # other -- each removes the other's lobe
            note = col.row()
            note.label(text="Diffuse Only + Specular Only: this lamp "
                            "lights no surface", icon='ERROR')
        elif hs.specular_only and not ambient:
            # (the Shadow Colour and a hemi's Ground Colour tint the
            # lamp's DIFFUSE: rows a Specular Only lamp does not read)
            note = col.row()
            note.active = False
            note.label(text="Specular Only: no diffuse, the "
                            + ("Ground" if light.type == 'SUN' and hs.hemi
                               else "Shadow") + " Colour is not read",
                       icon='INFO')
        flags.prop(hs, 'negative')
        row = flags.row()
        row.active = not screen
        row.prop(hs, 'only_shadow')
        if shadow_only and (eff == 'NONE' or ray_off or hs.specular_only):
            # an Only Shadow lamp IS its shadow on the diffuse: with no
            # shadow to cast, or no diffuse to take away, nothing is
            # left of it (the tooltip's "it does nothing")
            note = col.row()
            note.alert = True
            note.label(text="Only Shadow, and no "
                            + ("shadow" if eff == 'NONE' or ray_off
                               else "diffuse")
                            + ": this lamp does nothing", icon='ERROR')
        elif shadow_only:
            note = col.row()
            note.active = False
            note.label(text="Lights nothing: no highlight, beam, shaft or "
                            "flare", icon='INFO')
        col.prop(hs, 'ambient_only')
        if hs.ambient_only:
            # R254: what Energy MEANS on an ambient lamp. The pool takes
            # colour x Energy as a flat level (1.0 = white), where every
            # other use of a Point lamp's Energy divides its watts by
            # 4 pi d^2 -- so the lamp's own Energy is drawn again here
            # under the name it answers to, in red once it whites out
            from .core import lights as _LIa
            level = _LIa.ambient_level(light)
            lvl = col.row()
            lvl.alert = level > _LIa.AMBIENT_BRIGHT
            lvl.prop(light, 'energy', text="Ambient Level")
            note = col.row()
            note.active = bool(lvl.alert)
            note.label(
                text=("A flat level, not watts: 1.0 = white ambient"
                      if not lvl.alert else
                      f"Level {level:.4g} whites out the frame: 1.0 = "
                      "white ambient"),
                icon='ERROR' if lvl.alert else 'INFO')
            note = col.row()
            note.active = False
            note.label(text="No direct light, shadow, beam or flare",
                       icon='BLANK1')
        if light.type == 'SUN':
            hemi = col.column()
            hemi.active = not ambient
            hemi.prop(hs, 'hemi')
            # R253 (C): the two-tone hemisphere's ground colour
            sub = hemi.column()
            sub.active = bool(hs.hemi) and not hs.specular_only
            sub.prop(hs, 'hemi_ground')
        # a lamp that lights no medium draws no beam, shaft or flare
        # (core/render._medium_lamps): its rows grey
        dark = ambient or shadow_only
        shs = getattr(getattr(context, 'scene', None), 'halcyon', None)
        vol = col.column()
        vol.active = not dark
        vol.prop(hs, 'volumetric')
        if light.type in ('SPOT', 'POINT', 'AREA'):
            # the in-air beam kinds; a SUN's volumetric drives the
            # screen-space shafts instead (no apex to march from)
            beams = shs is None or bool(getattr(shs, 'spot_cones', True))
            sub = vol.column()
            # (Beam Occlusion shadows the BEAM: nothing to shadow while
            # the render draws none -- the row under it says so)
            sub.active = hs.volumetric > 0.0 and beams
            sub.prop(hs, 'volumetric_occlusion')
            # R254: the beam is drawn only while the render's Volumetric
            # Lights switch is on (off by default, in a closed sub-panel
            # of Render > Lighting). The lamp panel said nothing: the
            # slider moved no pixel and nobody could tell why. The
            # switch itself sits here while it is the reason
            if hs.volumetric > 0.0 and not beams and not dark:
                warn = col.column(align=True)
                warn.label(text="No beam: Volumetric Lights is off in "
                                "Render > Lighting", icon='ERROR')
                warn.label(text="(the lamp throws Light Shafts only)",
                           icon='BLANK1')
                warn.prop(shs, 'spot_cones',
                          text="Enable Volumetric Lights (Render)")
        elif hs.volumetric > 0.0 and not dark:
            # R254: a Sun's Volumetric is the screen-space Light Shafts,
            # which converge on the sun's place in the sky -- nothing is
            # drawn with the sun behind the camera, and the panel never
            # said so. The same live answer the flare gets below
            status = shaft_anchor_status(lamp_anchor_view(context, light))
            if status:
                srow = col.row()
                srow.label(text=status[0], icon=status[1])
                hint = col.row()
                hint.active = False
                hint.label(text=status[2], icon='BLANK1')
        col.separator()
        flr = col.column()
        flr.active = not dark
        flr.prop(hs, 'flare')
        sub = flr.column()
        sub.active = hs.flare > 0.0
        sub.prop(hs, 'flare_scale')
        row = sub.row(align=True)
        row.prop(hs, 'flare_streaks')
        row.prop(hs, 'flare_rings')
        row.prop(hs, 'flare_ghosts')
        if hs.flare > 0.0 and not dark:
            note = sub.column()
            note.active = False
            note.label(text="Draws where THIS LAMP is visible in "
                            "frame, and fades", icon='INFO')
            note.label(text="as it hides. A Sun flares at its spot in "
                            "the sky.", icon='BLANK1')
            # R195: the live answer -- is the flare's anchor in the
            # render camera's frame RIGHT NOW? The field set the dial
            # and saw nothing; this line says why before a render does
            status = None
            co = lamp_anchor_view(context, light)
            if co is not None:
                if co[2] <= 0.0:
                    status = ("Anchor is BEHIND the render camera "
                              "-- no flare", 'ERROR')
                elif -0.2 <= co[0] <= 1.2 and -0.2 <= co[1] <= 1.2:
                    status = ("Anchor is in the render camera's "
                              "frame", 'CHECKMARK')
                else:
                    status = ("Anchor is OUTSIDE the render "
                              "camera's frame -- no flare", 'ERROR')
            if status:
                srow = sub.row()
                srow.label(text=status[0], icon=status[1])
                if light.type == 'SUN' and status[1] == 'ERROR':
                    hint = sub.row()
                    hint.active = False
                    hint.label(text="Tilt the sun so it shines TOWARD "
                                    "the camera's view", icon='BLANK1')
        if light.type in ('SPOT', 'SUN'):
            col.separator()
            # R254: the web rides the lamp's direct light, and a
            # projected image takes its place (core/render: "a real
            # cookie takes priority"): greyed without the one, and
            # under the other with a row that says so
            slide = hs.cookie is not None and not (ambient or screen)
            caus = col.column()
            caus.active = not (ambient or screen or slide)
            caus.prop(hs, 'caustics')
            sub = caus.column()
            sub.active = hs.caustics > 0.0
            sub.prop(hs, 'caustics_scale')
            sub.prop(hs, 'caustics_speed')
            if slide:
                note = col.row()
                note.active = False
                note.label(text="The projected image takes the place of "
                                "Caustics", icon='INFO')
        col.separator()
        link = col.column()
        link.active = not ambient
        link.prop(hs, 'exclude_collection')
        sub = link.column()
        sub.active = hs.exclude_collection is not None
        sub.prop(hs, 'exclude_mode')


class HALCYON_PT_wireframe(HalcyonPanel, Panel):
    """The wireframe controls, which had no panel at all until now."""

    bl_label = "Wireframe"
    bl_context = "render"
    bl_parent_id = 'HALCYON_PT_shading'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.prop(hs, 'wire_mode')
        sub = col.column()
        sub.active = hs.wire_mode in ('CREASE', 'BEAM')
        sub.prop(hs, 'wire_angle')
        # R251 (RAST-B): C063 Elite's dot distance, C055 the vector beam
        sub = col.column()
        sub.active = hs.wire_mode == 'ELITE'
        sub.prop(hs, 'wire_dot_distance')
        sub = col.column()
        sub.active = hs.wire_mode == 'BEAM'
        sub.prop(hs, 'beam_machine')
        sub.prop(hs, 'beam_sigma')
        col.separator()
        col.prop(hs, 'render_wire')
        sub = col.column()
        sub.active = hs.render_wire
        sub.prop(hs, 'wire_width')
        sub.prop(hs, 'wire_color')
        note = layout.column(align=True)
        note.active = False
        note.scale_y = 0.8
        for line in _wrap("All Edges draws every triangle edge, which is what "
                          "these renderers did -- and once triangles are a "
                          "couple of pixels across, every pixel is within a "
                          "pixel of an edge and the surface fills in solid. "
                          "That is arithmetic, not a setting. Creases & "
                          "Silhouette is the way out; each material's own Wire "
                          "Size sets the width.", 46):
            note.label(text=line)


class HALCYON_PT_outline(HalcyonPanel, Panel):
    bl_label = "Cartoon Outlines"
    bl_context = "render"
    bl_parent_id = 'HALCYON_PT_shading'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.halcyon, 'outline', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column()
        col.active = hs.outline
        col.prop(hs, 'outline_color')
        col.prop(hs, 'outline_width')
        col.prop(hs, 'outline_opacity')
        col.separator()
        col.prop(hs, 'outline_objects')
        col.prop(hs, 'outline_materials')
        col.prop(hs, 'outline_depth')
        sub = col.column()
        sub.active = hs.outline and hs.outline_depth
        sub.prop(hs, 'outline_depth_threshold')
        col.prop(hs, 'outline_normals')
        sub = col.column()
        sub.active = hs.outline and hs.outline_normals
        sub.prop(hs, 'outline_normal_angle')
        # R220: the artist's own marked edges as interior ink
        col.prop(hs, 'outline_marked')
        # R234: the inker's line -- three more sources
        row = col.row(align=True)
        row.prop(hs, 'outline_form')
        sub = row.row(align=True)
        sub.active = hs.outline and hs.outline_form
        sub.prop(hs, 'outline_form_threshold', text="")
        row = col.row(align=True)
        row.prop(hs, 'outline_shadow')
        sub = row.row(align=True)
        sub.active = hs.outline and (hs.outline_shadow or hs.ink_isophote > 0)
        sub.prop(hs, 'outline_shadow_level', text="")
        row = col.row(align=True)
        row.prop(hs, 'outline_tone')
        sub = row.row(align=True)
        sub.active = hs.outline and hs.outline_tone
        sub.prop(hs, 'outline_tone_threshold', text="")
        col.prop(hs, 'outline_over_sky')
        # R227: the ink style pack -- the box every dial of the
        # 40s-brush / 80s-trace contrast lives in
        box = layout.box()
        box.active = hs.outline
        box.label(text="Line Style", icon='RNDCURVE')
        bc = box.column()
        bc.prop(hs, 'ink_style')
        if hs.ink_style == 'PENCIL':
            row = bc.row(align=True)
            row.prop(hs, 'ink_pencil_strokes')
            row.prop(hs, 'ink_pencil_spread')
        bc.prop(hs, 'ink_reference_height')
        bc.prop(hs, 'ink_taper')
        bc.prop(hs, 'ink_interior_scale')
        bc.prop(hs, 'ink_shadow_side')
        row = bc.row(align=True)
        row.prop(hs, 'ink_weight_noise')
        row.prop(hs, 'ink_weight_scale')
        row = bc.row(align=True)
        row.prop(hs, 'ink_boil')
        row.prop(hs, 'ink_boil_fps')
        row.prop(hs, 'ink_boil_scale')
        bc.prop(hs, 'ink_grain')
        # R231: the drawn line -- ends, roughness, drift, gaps, texture
        row = bc.row(align=True)
        row.prop(hs, 'ink_end_taper')
        row.prop(hs, 'ink_end_length')
        row = bc.row(align=True)
        row.prop(hs, 'ink_roughness')
        row.prop(hs, 'ink_roughness_scale')
        row = bc.row(align=True)
        row.prop(hs, 'ink_drift')
        row.prop(hs, 'ink_gaps')
        row = bc.row(align=True)
        row.prop(hs, 'ink_texture', text="")
        if hs.ink_texture != 'SOLID':
            row.prop(hs, 'ink_texture_amount')
        # R234: the inker's line -- the light weight, the stroke road,
        # the anchor
        row = bc.row(align=True)
        row.prop(hs, 'ink_isophote')
        row.prop(hs, 'ink_isophote_range')
        row = bc.row(align=True)
        row.prop(hs, 'ink_smooth')
        row.prop(hs, 'ink_pressure')
        row.prop(hs, 'ink_overshoot')
        bc.prop(hs, 'ink_anchor')
        bc.prop(hs, 'ink_color_mode')
        if hs.ink_color_mode == 'FILL':
            bc.prop(hs, 'ink_fill_darken')
        elif hs.ink_color_mode == 'GRADIENT':
            bc.prop(hs, 'ink_color2')
            bc.prop(hs, 'ink_gradient')
        note = layout.column(align=True)
        note.active = False
        note.scale_y = 0.8
        for line in _wrap("Ink is drawn at the internal resolution: with "
                          "Supersample on, the line anti-aliases on the "
                          "way down. Width is internal pixels -- raise it "
                          "under heavy AA, or set True To Height. Any "
                          "Line Style dial off its default draws from a "
                          "distance field: anti-aliased, per-pixel "
                          "width; the defaults are the plain mask line.",
                          46):
            note.label(text=line)


# ------------------------------------------------------------- sky presets


def _sky_library_dir():
    from .properties import sky_library_dir
    return sky_library_dir()


def _user_skies():
    from .properties import user_skies
    return user_skies()


def sky_preset_items(self=None, context=None):
    from .properties import sky_preset_items as items
    return items(self, context)


class HALCYON_OT_sky_preset(Operator):
    """Load the selected sky onto this world"""

    bl_idname = 'halcyon.sky_preset'
    bl_label = "Apply Preset"
    bl_options = {'REGISTER', 'UNDO'}

    preset: StringProperty(
        name="Sky", default='',
        description="Leave empty to use whatever the World panel has selected")
    reset: BoolProperty(
        name="Reset First", default=True,
        description="Return every sky setting to its default before applying, "
                    "so nothing carries over from the last one")

    @classmethod
    def poll(cls, context):
        return context.world is not None

    def execute(self, context):
        from .presets import skies as SK
        hs = context.world.halcyon
        key = self.preset or getattr(hs, 'sky_preset', '') or ''
        if not key:
            self.report({'WARNING'}, "No sky selected")
            return {'CANCELLED'}
        if key.startswith('FILE:'):
            try:
                with open(key[5:], 'r', encoding='utf-8') as fh:
                    ok, msg = SK.loads(hs, fh.read(), reset=self.reset)
            except OSError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
        else:
            ok, msg = SK.apply_sky(hs, key, reset=self.reset)
        if not ok:
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}
        _poke_updated(context, context.world, context.scene)
        self.report({'INFO'}, f"Sky: {msg}")
        return {'FINISHED'}


class HALCYON_OT_sky_save(Operator):
    """Save this world's sky to a .halsky file"""

    bl_idname = 'halcyon.sky_save'
    bl_label = "Save Sky"

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.halsky", options={'HIDDEN'})
    to_library: BoolProperty(
        name="Add to Library", default=False,
        description="Save into Halcyon's own folder so it appears in the sky "
                    "list next to the built-in ones")
    sky_name: StringProperty(name="Name", default="My Sky")

    @classmethod
    def poll(cls, context):
        return context.world is not None

    def invoke(self, context, event):
        import os
        if self.to_library:
            return self.execute(context)
        if not self.filepath:
            self.filepath = (self.sky_name or 'sky') + '.halsky'
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        import os
        from .presets import skies as SK
        text = SK.dumps(context.world.halcyon, self.sky_name)
        path = self.filepath
        if self.to_library:
            folder = _sky_library_dir()
            if not folder:
                self.report({'ERROR'}, "Cannot reach the preset folder")
                return {'CANCELLED'}
            safe = ''.join(c for c in (self.sky_name or 'Sky')
                           if c.isalnum() or c in ' _-').strip() or 'Sky'
            path = os.path.join(folder, safe + '.halsky')
        if not path:
            self.report({'ERROR'}, "No file path")
            return {'CANCELLED'}
        if not path.lower().endswith('.halsky'):
            path += '.halsky'
        try:
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(text)
        except OSError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Saved {os.path.basename(path)}")
        return {'FINISHED'}


class HALCYON_OT_cube_load_six(Operator):
    """Fill the six cube-map slots from any one file of a skybox set"""

    # R253: pick ONE face file (unit1_rt.tga, posx.png, sky_right.jpg ...)
    # and the other five are found by their suffix; the convention is
    # set from the suffix family (core/sky.cube_set_from_path, bpy-free)
    bl_idname = 'halcyon.cube_load_six'
    bl_label = "Load Six Faces"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(
        default="*.tga;*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.exr;*.hdr;"
                "*.pcx;*.dds",
        options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return context.world is not None

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        import os

        from .core import sky as SKY
        if not self.filepath:
            self.report({'ERROR'}, "No file")
            return {'CANCELLED'}
        conv, paths = SKY.cube_set_from_path(self.filepath)
        if conv is None:
            self.report({'ERROR'}, str(paths))
            return {'CANCELLED'}
        hs = context.world.halcyon
        missing = []
        for slot, path in paths.items():
            if not os.path.isfile(path):
                missing.append(os.path.basename(path))
                continue
            try:
                img = bpy.data.images.load(path, check_existing=True)
            except RuntimeError as exc:
                missing.append(f'{os.path.basename(path)} ({exc})')
                continue
            setattr(hs, f'cube_image_{slot}', img)
        hs.cube_source = 'SIX'
        hs.cube_convention = conv
        if missing:
            self.report({'WARNING'},
                        f"{6 - len(missing)} of 6 faces loaded ({conv}); "
                        'not found: ' + ', '.join(missing))
        else:
            self.report({'INFO'}, f"Six faces loaded ({conv})")
        return {'FINISHED'}


class HALCYON_OT_sky_load(Operator):
    """Add a .halsky file to the preset list, without changing this sky"""

    bl_idname = 'halcyon.sky_load'
    bl_label = "Import Preset"
    bl_options = {'REGISTER'}

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.halsky", options={'HIDDEN'})
    select: BoolProperty(
        name="Select After Importing", default=True,
        description="Point the preset list at what was just imported. It is "
                    "still not applied until Apply Preset is pressed")

    @classmethod
    def poll(cls, context):
        return context.world is not None

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        import json
        import os
        import shutil

        from .presets import skies as SK
        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({'ERROR'}, "No file")
            return {'CANCELLED'}
        # read it before copying it: a file that is not a sky should be
        # refused at the door rather than landing in the library and failing
        # every time somebody picks it
        try:
            with open(self.filepath, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            self.report({'ERROR'}, f"Cannot read it: {exc}")
            return {'CANCELLED'}
        if not isinstance(data, dict) or data.get('format') != SK.FORMAT:
            self.report({'ERROR'}, "That is not a Halcyon sky file")
            return {'CANCELLED'}

        folder = _sky_library_dir()
        if not folder:
            self.report({'ERROR'}, "Cannot reach the preset folder")
            return {'CANCELLED'}
        name = os.path.basename(self.filepath)
        dest = os.path.join(folder, name)
        stem, ext = os.path.splitext(name)
        n = 2
        while os.path.exists(dest) and not os.path.samefile(
                self.filepath, dest):
            dest = os.path.join(folder, f'{stem} {n}{ext}')
            n += 1
        try:
            if os.path.abspath(dest) != os.path.abspath(self.filepath):
                shutil.copyfile(self.filepath, dest)
        except OSError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        if self.select:
            try:
                context.world.halcyon.sky_preset = 'FILE:' + dest
            except TypeError:
                pass          # the enum has not rebuilt yet; harmless
        self.report({'INFO'},
                    f"Added {os.path.splitext(os.path.basename(dest))[0]} "
                    f"to the preset list")
        return {'FINISHED'}


# ----------------------------------------------------------- water presets
#
# The same three operators as the sky library, against the other half of the
# World. They are deliberately not shared code: the file extensions, the
# folders and the field sets differ, and a generic version of this would be
# longer than both of them.


def _water_library_dir():
    from .properties import water_library_dir
    return water_library_dir()


def _user_waters():
    from .properties import user_waters
    return user_waters()


def water_preset_items(self=None, context=None):
    from .properties import water_preset_items as items
    return items(self, context)


class HALCYON_OT_water_preset(Operator):
    """Load the selected water onto this world's infinite plane"""

    bl_idname = 'halcyon.water_preset'
    bl_label = "Apply Preset"
    bl_options = {'REGISTER', 'UNDO'}

    preset: StringProperty(
        name="Water", default='',
        description="Leave empty to use whatever the World panel has selected")
    reset: BoolProperty(
        name="Reset First", default=True,
        description="Return every water setting to its default before "
                    "applying, so nothing carries over from the last one")

    @classmethod
    def poll(cls, context):
        return context.world is not None

    def execute(self, context):
        from .presets import waters as WA
        hs = context.world.halcyon
        key = self.preset or getattr(hs, 'water_preset', '') or ''
        if not key:
            self.report({'WARNING'}, "No water selected")
            return {'CANCELLED'}
        if key.startswith('FILE:'):
            try:
                with open(key[5:], 'r', encoding='utf-8') as fh:
                    ok, msg = WA.loads(hs, fh.read(), reset=self.reset)
            except OSError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
        else:
            ok, msg = WA.apply_water(hs, key, reset=self.reset)
        if not ok:
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}
        _poke_updated(context, context.world, context.scene)
        self.report({'INFO'}, f"Water: {msg}")
        return {'FINISHED'}


class HALCYON_OT_water_save(Operator):
    """Save this world's water to a .halwater file"""

    bl_idname = 'halcyon.water_save'
    bl_label = "Save Water"

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.halwater", options={'HIDDEN'})
    to_library: BoolProperty(
        name="Add to Library", default=False,
        description="Save into Halcyon's own folder so it appears in the "
                    "water list next to the built-in ones")
    water_name: StringProperty(name="Name", default="My Water")

    @classmethod
    def poll(cls, context):
        return context.world is not None

    def invoke(self, context, event):
        if self.to_library:
            return self.execute(context)
        if not self.filepath:
            self.filepath = (self.water_name or 'water') + '.halwater'
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        import os

        from .presets import waters as WA
        text = WA.dumps(context.world.halcyon, self.water_name)
        path = self.filepath
        if self.to_library:
            folder = _water_library_dir()
            if not folder:
                self.report({'ERROR'}, "Cannot reach the preset folder")
                return {'CANCELLED'}
            safe = ''.join(c for c in (self.water_name or 'Water')
                           if c.isalnum() or c in ' _-').strip() or 'Water'
            path = os.path.join(folder, safe + '.halwater')
        if not path:
            self.report({'ERROR'}, "No file path")
            return {'CANCELLED'}
        if not path.lower().endswith('.halwater'):
            path += '.halwater'
        try:
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(text)
        except OSError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Saved {os.path.basename(path)}")
        return {'FINISHED'}


class HALCYON_OT_water_load(Operator):
    """Add a .halwater file to the preset list, without changing this water"""

    bl_idname = 'halcyon.water_load'
    bl_label = "Import Preset"
    bl_options = {'REGISTER'}

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.halwater", options={'HIDDEN'})
    select: BoolProperty(
        name="Select After Importing", default=True,
        description="Point the preset list at what was just imported. It is "
                    "still not applied until Apply Preset is pressed")

    @classmethod
    def poll(cls, context):
        return context.world is not None

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        import json
        import os
        import shutil

        from .presets import waters as WA
        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({'ERROR'}, "No file")
            return {'CANCELLED'}
        # checked before it is copied, so a wrong pick leaves no trace
        try:
            with open(self.filepath, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            self.report({'ERROR'}, f"Cannot read it: {exc}")
            return {'CANCELLED'}
        if not isinstance(data, dict) or data.get('format') != WA.FORMAT:
            self.report({'ERROR'}, "That is not a Halcyon water file")
            return {'CANCELLED'}

        folder = _water_library_dir()
        if not folder:
            self.report({'ERROR'}, "Cannot reach the preset folder")
            return {'CANCELLED'}
        name = os.path.basename(self.filepath)
        dest = os.path.join(folder, name)
        stem, ext = os.path.splitext(name)
        n = 2
        while os.path.exists(dest) and not os.path.samefile(
                self.filepath, dest):
            dest = os.path.join(folder, f'{stem} {n}{ext}')
            n += 1
        try:
            if os.path.abspath(dest) != os.path.abspath(self.filepath):
                shutil.copyfile(self.filepath, dest)
        except OSError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        if self.select:
            try:
                context.world.halcyon.water_preset = 'FILE:' + dest
            except TypeError:
                pass          # the enum has not rebuilt yet; harmless
        self.report({'INFO'},
                    f"Added {os.path.splitext(os.path.basename(dest))[0]} "
                    f"to the preset list")
        return {'FINISHED'}


class HALCYON_PT_passes(HalcyonPanel, Panel):
    """The extra buffers written alongside the image, for the compositor."""

    bl_label = "Halcyon Passes"
    bl_context = "view_layer"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.scene.halcyon
        col = layout.column(heading="Data")
        col.prop(hs, 'pass_depth')
        col.prop(hs, 'pass_normal')
        col.prop(hs, 'pass_position')
        col.prop(hs, 'pass_uv')
        col.separator()
        col.prop(hs, 'pass_object_index')
        col.prop(hs, 'pass_material_index')
        col.prop(hs, 'pass_mist')
        # R253: the frame passes and the BI light split
        col = layout.column(heading="Frame")
        col.prop(hs, 'pass_environment')
        col.prop(hs, 'pass_beauty')
        col = layout.column(heading="Light")
        col.prop(hs, 'pass_diffuse')
        col.prop(hs, 'pass_specular')
        col.prop(hs, 'pass_ambient')
        col.prop(hs, 'pass_emission')
        col.prop(hs, 'pass_shadow')
        col.prop(hs, 'pass_ao')
        col.prop(hs, 'pass_color')
        col.separator()
        col.prop(hs, 'pass_lights')
        note = layout.column(align=True)
        note.active = False
        note.scale_y = 0.8
        for line in _wrap("Data passes (Depth to Mist) skip the display chain, "
                          "the palette and the dither; Env and Beauty are "
                          "linear colour. The Light passes shade the frame on "
                          "the CPU by name and sum to the Beauty (Diffuse + "
                          "Specular + Ambient + Emission). Blender's own "
                          "Passes panel stays hidden because Vector and "
                          "Denoising Data are not produced.", 46):
            note.label(text=line)
        if hs.use_processes:
            box = layout.box()
            box.scale_y = 0.8
            box.label(text="Worker Processes send back pixels, not buffers,",
                      icon='INFO')
            box.label(text="so a frame with passes on renders in-process.")


class HALCYON_PT_world(HalcyonPanel, Panel):
    bl_label = "Halcyon World"
    bl_context = "world"

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE and context.world is not None

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon

        # the library is Bryce's, and only means anything under Bryce's sky
        if hs.mode == 'BRYCE':
            box = layout.box()
            box.label(text="Sky Presets", icon='WORLD')
            # the browsable gallery: every built-in sky ships a rendered
            # thumbnail (drawn by the engine's own sky module), so the
            # picker is a wall of pictures rather than 300 names
            try:
                box.template_icon_view(hs, 'sky_preset', show_labels=True,
                                       scale=5.0)
            except Exception:                                   # noqa: BLE001
                pass
            box.prop(hs, 'sky_preset', text="")
            box.operator('halcyon.sky_preset', text="Apply Preset",
                         icon='CHECKMARK')
            row = box.row(align=True)
            op = row.operator('halcyon.sky_save', text="Save As...",
                              icon='FILE_TICK')
            op.to_library = False
            op = row.operator('halcyon.sky_save', text="Add to Library",
                              icon='ADD')
            op.to_library = True
            box.operator('halcyon.sky_load', text="Import Preset...",
                         icon='IMPORT')

        col = layout.column()
        col.prop(hs, 'mode')
        if hs.mode != 'NODES':
            col.prop(hs, 'strength')
            col.prop(hs, 'rotation')
        col.separator()

        m = hs.mode
        if m == 'SOLID':
            col.prop(hs, 'color')
        elif m == 'PAINTED':
            # R233: the painted backdrop
            col.prop(hs, 'paint_look')
            col.prop(hs, 'paint_angle')
            col.prop(hs, 'paint_seed')
            col.separator()
            col.prop(hs, 'horizon')
            col.prop(hs, 'zenith')
            col.prop(hs, 'gradient_falloff')
            col.prop(hs, 'blend_mode')
            col.prop(hs, 'horizon_height')
            box = layout.box()
            box.label(text="Brush", icon='COLOR')
            box.prop(hs, 'paint_streaks')
            box.prop(hs, 'paint_streak_scale')
            box.prop(hs, 'paint_streak_angle')
            row = box.row(align=True)
            row.prop(hs, 'paint_dabs')
            row.prop(hs, 'paint_dab_scale', text="Scale")
            box = layout.box()
            box.label(text="Clouds", icon='MOD_FLUIDSIM')
            box.prop(hs, 'paint_clouds')
            box.prop(hs, 'paint_cloud_scale')
            box.prop(hs, 'paint_cloud_softness')
            box.prop(hs, 'paint_cloud_height')
            box.prop(hs, 'paint_cloud_color')
            box.prop(hs, 'paint_cloud_shadow')
            box = layout.box()
            box.label(text="Board", icon='FILE_TEXT')
            box.prop(hs, 'paint_paper')
            box.prop(hs, 'paint_paper_scale')
            box.prop(hs, 'paint_wash')
        elif m in ('GRADIENT', 'BANDS', 'BRYCE'):
            if m == 'BRYCE':
                col.prop(hs, 'sky_mode')
                if hs.sky_mode == 'SOFT':
                    note = col.row()
                    note.active = False
                    note.label(text="Horizon comes from the Sun Glow Colour",
                               icon='INFO')
            col.prop(hs, 'horizon')
            if m == 'BRYCE':
                col.prop(hs, 'use_sky_mid')
                sub = col.column()
                sub.active = hs.use_sky_mid
                sub.prop(hs, 'sky_mid')
                sub.prop(hs, 'sky_mid_height')
            col.prop(hs, 'zenith')
            col.prop(hs, 'gradient_falloff')
            if m in ('GRADIENT', 'BANDS'):
                col.prop(hs, 'blend_mode')
                col.prop(hs, 'horizon_height')
            if m == 'BANDS':
                col.separator()
                col.prop(hs, 'band_count')
                col.prop(hs, 'band_softness')
        elif m == 'STARFIELD':
            col.prop(hs, 'color', text="Space")
            col.separator()
            col.prop(hs, 'star_density')
            col.prop(hs, 'star_brightness')
            col.prop(hs, 'star_size')
            col.prop(hs, 'star_twinkle')
            col.prop(hs, 'old_stars')
            col.separator()
            col.prop(hs, 'nebula')
            sub = col.column()
            sub.active = hs.nebula > 0.0
            sub.prop(hs, 'nebula_color')
            sub.prop(hs, 'nebula_scale')
            sub.prop(hs, 'nebula_detail')
        elif m == 'HDRI':
            col.template_ID(hs, 'env_image', open='image.open')
            col.prop(hs, 'env_mapping')
            col.prop(hs, 'env_filter')
            col.prop(hs, 'env_tint')
        elif m == 'PHYSICAL':
            col.prop(hs, 'turbidity')
            col.prop(hs, 'ground_albedo')
        elif m == 'CYLINDER':
            # R251 C056: Doom's cylinder sky rides the world's image slot
            col.template_ID(hs, 'env_image', open='image.open')
            col.prop(hs, 'sky_cylinder_repeats')
            col.prop(hs, 'sky_cylinder_mid')
        elif m == 'CUBEMAP':
            # R253: the skybox -- one packed image (riding env_image) or
            # six slots labelled in the convention's own words
            from .core.sky import CUBE_SLOT_LABELS
            col.prop(hs, 'cube_source')
            labels = CUBE_SLOT_LABELS.get(hs.cube_convention,
                                          CUBE_SLOT_LABELS['OPENGL'])
            if hs.cube_source == 'SIX':
                col.operator('halcyon.cube_load_six',
                             text="Load Six Faces...", icon='FILE_FOLDER')
                for i, slot in enumerate(('px', 'nx', 'py', 'ny', 'pz', 'nz')):
                    col.template_ID(hs, f'cube_image_{slot}',
                                    open='image.open', text=labels[i])
            else:
                col.template_ID(hs, 'env_image', open='image.open')
                col.prop(hs, 'cube_layout')
            col.prop(hs, 'cube_convention')
            col.prop(hs, 'cube_filter')
            col.prop(hs, 'env_tint')
            box = layout.box()
            box.label(text="Face Orientation")
            for i in range(6):
                row = box.row(align=True)
                row.prop(hs, 'cube_face_rot', index=i, text=labels[i])
                row.prop(hs, 'cube_face_flip', index=i, text="Mirror")
        elif m == 'LW_GRADIENT':
            # R251 C100: LightWave's Backdrop panel, top to bottom
            col.prop(hs, 'lw_zenith')
            col.prop(hs, 'lw_sky')
            col.prop(hs, 'lw_sky_squeeze')
            col.separator()
            col.prop(hs, 'lw_ground')
            col.prop(hs, 'lw_nadir')
            col.prop(hs, 'lw_ground_squeeze')

        if m in ('GRADIENT', 'BANDS', 'BRYCE', 'PHYSICAL', 'PAINTED',
                 'CYLINDER'):
            col.separator()
            col.prop(hs, 'show_ground')
            sub = col.column()
            sub.active = hs.show_ground
            sub.prop(hs, 'ground_color')

        col.separator()
        col.label(text="Ambient")
        col.prop(hs, 'ambient')
        col.prop(hs, 'ambient_level')
        col.separator()
        col.label(text="Exposure (Blender Internal)")
        row = col.row(align=True)
        row.prop(hs, 'exposure')
        row.prop(hs, 'exposure_range', text="Range")
        # R251 C038: the DS rear-plane depth bitmap (a Z pass the
        # z-buffer honours, tiled 1:1 with the DS's offset)
        col.separator()
        col.label(text="Backdrop Depth (Nintendo DS)")
        col.template_ID(hs, 'backdrop_depth_image', open='image.open')
        sub = col.column()
        sub.active = hs.backdrop_depth_image is not None
        row = sub.row(align=True)
        row.prop(hs, 'backdrop_offset_x')
        row.prop(hs, 'backdrop_offset_y')


class HALCYON_PT_world_clouds(HalcyonPanel, Panel):
    bl_label = "Clouds"
    bl_parent_id = 'HALCYON_PT_world'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return (context.engine == ENGINE and context.world is not None
                and context.world.halcyon.mode == 'BRYCE')

    def draw_header(self, context):
        self.layout.prop(context.world.halcyon, 'clouds', text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        col = layout.column()
        col.active = hs.clouds
        col.prop(hs, 'cloud_cover')
        col.prop(hs, 'cloud_density')
        col.prop(hs, 'cloud_scale')
        col.prop(hs, 'cloud_height')
        col.prop(hs, 'cloud_detail')
        col.prop(hs, 'cloud_softness')
        col.prop(hs, 'cloud_seed')
        col.separator()
        col.prop(hs, 'cloud_color')
        col.prop(hs, 'cloud_shadow')


class HALCYON_PT_world_weather(HalcyonPanel, Panel):
    """R200: the Weather overlay -- rain, snow, embers, ash falling in
    front of the picture, under any sky mode (it weathers the sky, it
    never replaces it)."""
    bl_label = "Weather"
    bl_parent_id = 'HALCYON_PT_world'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE and context.world is not None

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        hs = context.world.halcyon
        col = layout.column()
        col.prop(hs, 'weather')
        if str(hs.weather) == 'NONE':
            return
        col.prop(hs, 'weather_color')
        col.prop(hs, 'weather_opacity')
        col.separator()
        col.prop(hs, 'weather_density')
        col.prop(hs, 'weather_size')
        col.prop(hs, 'weather_layers')
        col.separator()
        col.prop(hs, 'weather_speed')
        col.prop(hs, 'weather_angle')
        col.prop(hs, 'weather_drift')
        if str(hs.weather) == 'RAIN':
            col.prop(hs, 'weather_streak')
        row = col.row(align=True)
        row.prop(hs, 'weather_glow')
        row.prop(hs, 'weather_flicker')
        col.prop(hs, 'weather_seed')
        if str(hs.weather) == 'RAIN':
            note = col.row()
            note.active = False
            note.label(text="Acid rain: pick a green colour",
                       icon='INFO')
        elif str(hs.weather) == 'EMBERS':
            note = col.row()
            note.active = False
            note.label(text="Set Angle to 180° so embers rise",
                       icon='INFO')


def _uses_nodes(mat):
    """Material.use_nodes without the 6.0 deprecation warning per redraw.

    The attribute is going away because it will always be true; until it
    does, honour it where it exists -- silently, because UI draw code runs
    every redraw and the warning flooded the console once per panel.
    """
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            return bool(getattr(mat, 'use_nodes', True))
    except Exception:                                           # noqa: BLE001
        return True


def _realtime_note(hs):
    """R255: the Performance panel's line on real-time navigation --
    what the rendered viewport's moving frames are drawn by, or why not
    (gpu/realtime.status; pure of the driver, a few dictionary reads)."""
    try:
        from .gpu import realtime
        return 'Real-time navigation: ' + realtime.status(hs)
    except Exception:                                           # noqa: BLE001
        return 'Real-time navigation: state unknown'


def _cpu_count():
    import os
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _wrap(text, width):
    words = text.split()
    lines, cur = [], ''
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + ' ' + w).strip()
    if cur:
        lines.append(cur)
    return lines


CLASSES = (
    HALCYON_OT_apply_preset, HALCYON_OT_set_resolution,
    HALCYON_OT_halo_ramp,
    HALCYON_OT_halo_node,                 # R253
    HALCYON_OT_adopt_shadow_settings,
    HALCYON_OT_shadows_per_light,
) + RESOLUTION_MENUS + (
    HALCYON_MT_resolutions, HALCYON_PT_output,
    HALCYON_OT_fix_view_transform,
    HALCYON_OT_sky_preset, HALCYON_OT_sky_save, HALCYON_OT_sky_load,
    HALCYON_OT_cube_load_six,            # R253
    HALCYON_OT_water_preset, HALCYON_OT_water_save, HALCYON_OT_water_load,
    HALCYON_UL_materials,
    HalcyonPreferences,
    HALCYON_PT_presets, HALCYON_PT_sampling, HALCYON_PT_geometry,
    HALCYON_PT_shading, HALCYON_PT_lighting, HALCYON_PT_spot_cones,
    HALCYON_PT_shadows, HALCYON_PT_ao, HALCYON_PT_radiosity,
    HALCYON_PT_raytrace, HALCYON_PT_textures, HALCYON_PT_transparency,
    HALCYON_PT_fog, HALCYON_PT_effects, HALCYON_PT_colour, HALCYON_PT_display,
    HALCYON_PT_crt, HALCYON_PT_composite, HALCYON_PT_film,
    HALCYON_PT_backgrounds, HALCYON_PT_jpeg,
    HALCYON_PT_performance, HALCYON_PT_debug,
    HALCYON_OT_clear_palette_cache,
    HALCYON_OT_diagnostics, HALCYON_PT_material,
    HALCYON_PT_light_native,              # R254: above Halcyon Light
    HALCYON_PT_light, HALCYON_PT_wireframe, HALCYON_PT_outline,
    HALCYON_PT_passes,
    HALCYON_PT_world, HALCYON_PT_world_sun,
    HALCYON_PT_world_light,
    HALCYON_PT_world_atmosphere, HALCYON_PT_world_cumulus,
    HALCYON_PT_world_stratus, HALCYON_PT_world_effects,
    HALCYON_PT_world_ground, HALCYON_PT_world_weather,
)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except Exception:                                       # noqa: BLE001
            pass
