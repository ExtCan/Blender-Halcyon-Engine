# Working inside Blender with Python (`bpy`)

Read this before writing any `bpy` code for Halcyon. Every block marked
`# recipe:` was run in Blender 5.2.2 (the `bpy` module, background mode)
against Halcyon 1.92.0; `scripts/check_recipes.py` runs them all again.

## Contents

- Where the settings live
- The base scene (enable the add-on, select the engine, build, render)
- Materials: making one, reaching the master node
- Operators that need a context
- Reading the console
- Rendering: stills, animation, a turntable
- What a background Blender cannot do

## Where the settings live

| Path | What it holds |
| --- | --- |
| `scene.halcyon` | every render setting (the Render Properties panels) |
| `scene.render` | Blender's own: `engine`, `resolution_x/y`, `use_border`, `filepath` |
| `material.halcyon` | surface flags (shadows, alpha, ink); the legacy "Halcyon Shader" override |
| `light.halcyon` | the lamp's Halcyon dials, on the light datablock (`ob.data.halcyon`) |
| `world.halcyon` | the sky: `mode`, the Bryce dials, World Light, the cube map |
| a node in `material.node_tree` | the shading itself (`HALCYON_ShaderNode` and the others) |

Three traps:

- **Resolution is Blender's.** The frame is `scene.render.resolution_x/y`
  times `resolution_percentage`. `scene.halcyon.resolution_x/y` exist but
  the render does not read them in Blender; a preset copies its
  resolution into `scene.render` for you.
- **Colour, power and size of a lamp are Blender's** (`light.color`,
  `light.energy`, `light.shadow_soft_size`, `light.angle`, `light.size`,
  `light.spot_size`). `light.halcyon` adds what Blender has no dial for.
- **Do not read or write `world.halcyon.sky_preset` or
  `world.halcyon.water_preset`.** They are dynamic menus; reading one
  from a script returns `''` with an RNA warning. Apply a sky with the
  operator or the function shown in `worlds.md`.

Never guess a name. `python scripts/halcyon_names.py find <words>` prints
the property, enum values, default and range from the source;
`references/names.txt` is the same table for 1.92.0 when no source tree
is at hand.

## The base scene

This is the preamble every other `bpy` recipe in the skill starts from.
It enables the add-on however it is installed, selects the engine, sets
the display Halcyon expects and builds three objects, a camera and a sun.

```python
# recipe: bpy-base
import math, os, sys, tempfile
import bpy
from mathutils import Vector

# 1. the add-on: already enabled, installed but disabled, or a source tree
if not hasattr(bpy.types.Scene, 'halcyon'):
    import addon_utils
    for name in ('bl_ext.user_default.halcyon_render', 'halcyon'):
        try:
            addon_utils.enable(name, default_set=False)
        except Exception:
            pass
        if hasattr(bpy.types.Scene, 'halcyon'):
            break
if not hasattr(bpy.types.Scene, 'halcyon'):
    # not installed: register a clone of the add-on (HALCYON_REPO names it;
    # HALCYON_SKILL_SCRIPTS is this skill's scripts folder)
    sys.path.insert(0, os.environ['HALCYON_SKILL_SCRIPTS'])
    import hboot
    hboot.load()
    import halcyon
    halcyon.register()

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# 2. the engine, and the display it expects
scene.render.engine = 'HALCYON_RENDER'
scene.view_settings.view_transform = 'Raw'   # Halcyon writes display-referred pixels
hs = scene.halcyon

OUT = os.environ.get('HALCYON_OUT') or tempfile.mkdtemp(prefix='halcyon_')


def aim(ob, target):
    """Turn a camera or lamp so its -Z axis points at `target`."""
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat('-Z', 'Y').to_euler()


def master(mat, idname='HALCYON_ShaderNode'):
    """The material's master node of that type: the one wired into the
    Material Output when there are several (a conversion keeps the old
    ones, muted)."""
    found = [n for n in mat.node_tree.nodes if n.bl_idname == idname]
    live = [n for n in found if any(l.to_node.bl_idname == 'ShaderNodeOutputMaterial'
                                    for o in n.outputs for l in o.links)]
    return (live or found)[0]


def halcyon_material(ob, colour, model='PHONG'):
    """A new material on `ob`, born on the Halcyon Shader."""
    bpy.context.view_layer.objects.active = ob
    bpy.ops.halcyon.material_new()
    node = master(ob.active_material)
    node.model = model
    node.inputs['Diffuse Color'].default_value = (*colour, 1.0)
    return ob.active_material


def render(name):
    """F12 to OUT/name.png; returns the path."""
    scene.render.filepath = os.path.join(OUT, name + '.png')
    bpy.ops.render.render(write_still=True)
    return scene.render.filepath


# 3. a floor, a ball, a box, a camera, a sun
bpy.ops.mesh.primitive_plane_add(size=20)
floor = bpy.context.object
bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 1))
ball = bpy.context.object
bpy.ops.object.shade_smooth()
bpy.ops.mesh.primitive_cube_add(size=1.2, location=(2.2, 0.5, 0.6))
box = bpy.context.object
halcyon_material(floor, (0.55, 0.6, 0.5), 'LAMBERT')
halcyon_material(ball, (0.9, 0.3, 0.15), 'PHONG')
halcyon_material(box, (0.2, 0.4, 0.9), 'BLINN_PHONG')

bpy.ops.object.camera_add(location=(6, -7, 4))
cam = bpy.context.object
aim(cam, (0, 0, 0.8))
scene.camera = cam
bpy.ops.object.light_add(type='SUN', rotation=(math.radians(50), 0, math.radians(30)))
sun = bpy.context.object
sun.data.energy = 3.0

scene.render.resolution_x, scene.render.resolution_y = 320, 240
scene.render.resolution_percentage = 100
```

```python
# recipe: bpy
path = render('base')
assert os.path.getsize(path) > 1000
print('rendered', path)
```

Notes on the three steps:

- **Installed names.** As an extension (Blender 5.1+, *Get Extensions >
  Install from Disk*) the module is `bl_ext.user_default.halcyon_render`;
  as a legacy add-on (*Add-ons > Install*) it is `halcyon`. To install
  from a script: `bpy.ops.extensions.package_install_files(filepath=zip,
  repo='user_default', enable_on_install=True)` or
  `bpy.ops.preferences.addon_install(filepath=zip)` followed by
  `bpy.ops.preferences.addon_enable(module='halcyon')`. Both were run
  here against a zip of the tree.
- **View transform.** The add-on pins `Raw` itself when a render starts
  and offers `bpy.ops.halcyon.fix_view_transform()`; setting it up front
  keeps a saved file right. AgX, Filmic or Standard on top of Halcyon's
  pixels washes the picture grey.
- **`bpy.ops.halcyon.material_new()`** puts a new material in the active
  object's active slot with a `HALCYON_ShaderNode` wired to the Material
  Output. The same without an operator:
  `convert.convert_material(mat, keep_original=False, force=True)` from
  the add-on's `convert` module.

## Materials: reaching the master node

Shading lives on the node wired into Material Output > Surface. Set
menus as node properties and everything else through sockets by name:

```python
# recipe: bpy
node = master(ball.active_material)
node.model = 'COOK_TORRANCE'                     # the shading model menu
node.inputs['Specular Level'].default_value = 0.8
node.inputs['Roughness'].default_value = 0.25    # hidden sockets still take values
node.inputs['Self-Illumination'].default_value = (0.0, 0.0, 0.0, 1.0)
# link a texture exactly as in any Blender node tree
tree = ball.active_material.node_tree
tex = tree.nodes.new('ShaderNodeTexChecker')
tree.links.new(tex.outputs['Color'], node.inputs['Diffuse Color'])
render('material')
```

A socket that a model does not use is hidden, not removed, so writing to
it is safe. `shaders.md` lists the sockets and models of each master.

`material.halcyon.use_override` is the older panel road ("Halcyon
Shader" tick box): when True the node tree is ignored and the material
shades from `material.halcyon.model`, `.diffuse`, `.glossiness` and the
rest. Leave it False and use the node unless a file already relies on it.

## Operators that need a context

Run from a script, some operators fail their `poll()` because no editor
is under the mouse. What was found here, and the way round each:

| Operator | Problem in a script | Use instead |
| --- | --- | --- |
| `halcyon.sky_preset`, `halcyon.water_preset` | needs `context.world` | `with bpy.context.temp_override(world=world): ...` |
| `halcyon.material_template` | needs a node editor | `templates.build(mat, key)` from the add-on's `templates` module |
| `halcyon.compile_shader` | needs a node editor | `node.compile_source()` on the Coded Shader node |
| `halcyon.material_new`, `halcyon.convert_*` with scope `ACTIVE` | read the active object | set `bpy.context.view_layer.objects.active` first, or use scope `SCENE` |

The add-on's own modules are reached from the property group, whatever
the install name:

```python
# recipe: bpy
import importlib
pkg = type(scene.halcyon).__module__.rsplit('.', 1)[0]     # 'halcyon' or 'bl_ext.user_default.halcyon_render'
templates = importlib.import_module(pkg + '.templates')
key = sorted(templates.TEMPLATES)[0]
ok, msg = templates.build(box.active_material, key)
print(pkg, key, ok, msg)
assert ok
```

## Reading the console

Halcyon reports to the system console (stdout in background mode), each
line prefixed `[Halcyon]`. Read it after every render; it names what the
frame did not do:

- `[Halcyon] 1.92.0 rendering 320x240  pass=BEAUTY  wire=OFF`: the size
  actually rendered (after Pixel Scale) and the debug pass.
- `[Halcyon] shadows: one shadow texel spans several output pixels ...`:
  raise `hs.shadow_map_size` or the lamp's own `shadow_map_size`.
- `[Halcyon] fog: 100% of the covered frame sits at or past Fog End ...`:
  look at the picture. If distant surfaces are one colour, move
  `hs.fog_start` / `hs.fog_end` or set `hs.fog = False` (common after a
  console preset). Under the `PSX` preset the note also printed here on
  frames that were fine.
- `[Halcyon] world light: none -- ...`: World Light is on but this world
  has no sun to find; see `worlds.md`.
- `[Halcyon GPU] shading on the CPU: <reason>`: the GPU device fell back;
  see `troubleshooting.md`.
- `[Halcyon convert] <material>: ...`: what a conversion carried and what
  it had no equivalent for.

`bpy.ops.halcyon.diagnostics()` prints the whole scene as the engine
sees it (triangles, lamps, world mode, each material's resolved model
and node graph). Run it when a material or lamp does not do what its
panel says.

## Rendering: stills, animation, a turntable

```python
# recipe: bpy
# animation: Blender's own frame range and output path
scene.frame_start, scene.frame_end = 1, 3
scene.render.filepath = os.path.join(OUT, 'anim_')
bpy.ops.render.render(animation=True)
frames = sorted(f for f in os.listdir(OUT) if f.startswith('anim_'))
print(frames)
assert len(frames) == 3

# turntable: parent the camera to an empty at the subject and turn the empty
pivot = bpy.data.objects.new('Pivot', None)
scene.collection.objects.link(pivot)
pivot.location = (0, 0, 0.8)
bpy.context.view_layer.update()
keep = cam.matrix_world.copy()
cam.parent = pivot
cam.matrix_world = keep
for i in range(4):
    pivot.rotation_euler[2] = i * math.tau / 4
    render(f'turn_{i:02d}')
```

`scripts/blender_render.py` wraps all of this for the command line:
a `.blend` in, a preset or `--set` values, a still, a turntable or a
multilayer EXR out.

## What a background Blender cannot do

- **The GPU device.** `blender -b` and the `bpy` module have no GPU
  context; with `hs.render_device = 'GPU'` the frame is rendered on the
  CPU and the console says why. The picture is the CPU's, which is the
  reference.
- **The rendered viewport, Ctrl+B in a free view, panels and buttons.**
  They need a window. The properties behind them can still be set.
- **Anything in the changelog's "Only Blender can show" lists** needs a
  person at a running Blender with a real driver; say so rather than
  claiming it was checked.
