#!/usr/bin/env python3
"""Render a .blend with Halcyon from the command line, in real Blender.

Two ways to run it; the arguments are the same:

    blender -b scene.blend --python blender_render.py -- --out shot.png --preset PSX
    python blender_render.py --blend scene.blend --out shot.png --preset PSX

The second needs a Python with Blender's module (`pip install bpy`).
With no .blend it builds a small demo scene (floor, ball, box, camera,
sun), which is the quick check that the add-on works here.

    --preset KEY         a render preset (python preset_dump.py lists them)
    --game               after --preset: Convert to Game > From Preset, whole scene
    --convert TARGET     HALCYON | BI | ANIME | CARTOON | CONSOLE, whole scene
    --set NAME=VALUE     any scene.halcyon property, after the preset
    --size WxH           Blender's render size (a preset sets its own)
    --frame N            the frame to render
    --turntable N        N stills round the scene's centre: OUT_0000.png ...
    --passes             write a multilayer EXR with the passes switched on by --set pass_*=true
    --save-blend PATH    save the scene as set up, to open in Blender afterwards

The add-on is used as installed (extension or legacy add-on) when it is
enabled or can be enabled; otherwise the source tree is registered
directly (found as hboot.py finds it: --repo, HALCYON_REPO, the folders
above this file or the current one).
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ENGINE = 'HALCYON_RENDER'
INSTALLED = ('bl_ext.user_default.halcyon_render', 'halcyon')


def ensure_addon(bpy, repo=None):
    """Make the engine available; returns how it was found."""
    if hasattr(bpy.types.Scene, 'halcyon'):
        return 'already enabled'
    import addon_utils
    for name in INSTALLED:
        try:
            addon_utils.enable(name, default_set=False)
        except Exception:                               # noqa: BLE001
            continue
        if hasattr(bpy.types.Scene, 'halcyon'):
            return f'enabled the installed add-on {name}'
    import hboot
    root = hboot.load(repo)
    import halcyon
    halcyon.register()
    return f'registered the source tree {root}'


def use_halcyon(bpy, scene):
    """Select the engine and the display it expects (view transform Raw:
    Halcyon writes display-referred pixels)."""
    scene.render.engine = ENGINE
    scene.view_settings.view_transform = 'Raw'


def set_value(group, name, text):
    if name not in group.bl_rna.properties:
        raise SystemExit(f'--set {name}: scene.halcyon has no such property '
                         f'(python halcyon_names.py find {name})')
    prop = group.bl_rna.properties[name]
    kind = prop.type
    if kind == 'BOOLEAN':
        value = text.lower() in ('true', '1', 'on')
    elif kind == 'INT':
        value = int(text)
    elif kind == 'FLOAT':
        value = tuple(float(x) for x in text.split(',')) if getattr(prop, 'array_length', 0) else float(text)
    else:
        value = text
    setattr(group, name, value)


def demo_scene(bpy):
    """A floor, a ball and a box under a sun, each on a Halcyon Shader."""
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    def shader(ob, colour, model='PHONG', gloss=25.0):
        bpy.context.view_layer.objects.active = ob
        bpy.ops.halcyon.material_new()
        node = next(n for n in ob.active_material.node_tree.nodes
                    if n.bl_idname == 'HALCYON_ShaderNode')
        node.model = model
        node.inputs['Diffuse Color'].default_value = (*colour, 1.0)
        node.inputs['Glossiness'].default_value = gloss

    bpy.ops.mesh.primitive_plane_add(size=20)
    shader(bpy.context.object, (0.55, 0.6, 0.5), 'LAMBERT')
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 1))
    bpy.ops.object.shade_smooth()
    shader(bpy.context.object, (0.9, 0.3, 0.15), 'PHONG', 40.0)
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(2.2, 0.5, 0.6))
    shader(bpy.context.object, (0.2, 0.4, 0.9), 'BLINN_PHONG')
    bpy.ops.object.camera_add(location=(6, -7, 4))
    cam = bpy.context.object
    cam.rotation_euler = (Vector((0, 0, 0.8)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam
    bpy.ops.object.light_add(type='SUN', rotation=(math.radians(50), 0, math.radians(30)))
    bpy.context.object.data.energy = 3.0
    scene.render.resolution_x, scene.render.resolution_y = 640, 480
    scene.render.resolution_percentage = 100
    return scene


def scene_centre(scene):
    from mathutils import Vector
    pts = [ob.matrix_world @ Vector(c) for ob in scene.objects
           if ob.type == 'MESH' and not ob.hide_render for c in ob.bound_box]
    if not pts:
        return Vector((0, 0, 0))
    lo = Vector(tuple(min(p[i] for p in pts) for i in range(3)))
    hi = Vector(tuple(max(p[i] for p in pts) for i in range(3)))
    return (lo + hi) * 0.5


def main(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--blend')
    ap.add_argument('--repo')
    ap.add_argument('--out', required=True)
    ap.add_argument('--preset')
    ap.add_argument('--game', action='store_true')
    ap.add_argument('--convert', choices=('HALCYON', 'BI', 'ANIME', 'CARTOON', 'CONSOLE'))
    ap.add_argument('--set', action='append', metavar='NAME=VALUE')
    ap.add_argument('--size')
    ap.add_argument('--frame', type=int)
    ap.add_argument('--turntable', type=int)
    ap.add_argument('--passes', action='store_true')
    ap.add_argument('--save-blend')
    a = ap.parse_args(argv)

    try:
        import bpy
    except ImportError:
        raise SystemExit('No bpy here. Run this inside Blender (blender -b file.blend '
                         '--python blender_render.py -- ...) or pip install bpy.')
    if a.blend:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    print('[blender_render] add-on:', ensure_addon(bpy, a.repo))
    made = not a.blend and not bpy.data.filepath
    scene = demo_scene(bpy) if made else bpy.context.scene
    use_halcyon(bpy, scene)
    hs = scene.halcyon
    if scene.camera is None:
        raise SystemExit('The scene has no camera.')

    if a.preset:
        if a.preset not in hs.bl_rna.properties['preset'].enum_items:
            raise SystemExit(f'no preset {a.preset!r} (python preset_dump.py lists them)')
        hs.preset = a.preset            # the menu: Convert to Game > From Preset reads it
        bpy.ops.halcyon.apply_preset()
    if a.size:
        w, h = a.size.lower().split('x')
        scene.render.resolution_x, scene.render.resolution_y = int(w), int(h)
        scene.render.resolution_percentage = 100
    for item in a.set or ():
        name, _, text = item.partition('=')
        set_value(hs, name.strip(), text.strip())
    if a.game:
        bpy.ops.halcyon.convert_to_node(target='CONSOLE', scope='SCENE', from_preset=True, force=True)
    if a.convert == 'HALCYON':
        bpy.ops.halcyon.convert_materials(scope='SCENE')
    elif a.convert == 'BI':
        bpy.ops.halcyon.convert_to_bi(scope='SCENE')
    elif a.convert:
        bpy.ops.halcyon.convert_to_node(
            target=a.convert, scope='SCENE', style=hs.convert_anime_style,
            compat=hs.convert_anime_compat, era=hs.convert_cartoon_era,
            console=hs.convert_console)
    if a.frame is not None:
        scene.frame_set(a.frame)

    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if a.passes:
        ims = scene.render.image_settings
        if hasattr(ims, 'media_type'):                  # Blender 5
            ims.media_type = 'MULTI_LAYER_IMAGE'
        ims.file_format = 'OPEN_EXR_MULTILAYER'
    written = []
    if a.turntable:
        from mathutils import Vector
        pivot = bpy.data.objects.new('HalcyonTurntable', None)
        scene.collection.objects.link(pivot)
        pivot.location = scene_centre(scene)
        cam = scene.camera
        bpy.context.view_layer.update()
        keep = cam.matrix_world.copy()
        cam.parent = pivot
        cam.matrix_world = keep
        stem, ext = os.path.splitext(out)
        for i in range(a.turntable):
            pivot.rotation_euler[2] = i * math.tau / a.turntable
            scene.render.filepath = f'{stem}_{i:04d}{ext}'
            bpy.ops.render.render(write_still=True)
            written.append(scene.render.filepath)
    else:
        scene.render.filepath = out
        bpy.ops.render.render(write_still=True)
        written.append(out)
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save_blend))
    r = scene.render
    print(f'[blender_render] {r.resolution_x}x{r.resolution_y} '
          f'device {hs.render_device} preset {a.preset or "-"}: wrote {len(written)} file(s), '
          f'first {written[0]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
