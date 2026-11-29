# Rendering without Blender (the pure-Python road)

Everything under `core/` and `shaders/` imports nothing from `bpy`, so
the CPU renderer, the shader compiler and the post chain run on a plain
Python with NumPy. Use this road for previews, batch stills, contact
sheets, checking what a setting does, and anything in a container with
no Blender. It renders the same frame the CPU device renders in Blender
for the same scene description; it does not read `.blend` files.

Blocks marked `# recipe:` were run on Python 3.13 with NumPy 2.5 against
Halcyon 1.92.0; `scripts/check_recipes.py headless` runs them again.

## Contents

- Making the package importable
- The quickest picture: `scripts/headless_render.py`
- The base: a scene of your own
- Settings, presets, post chain
- Lamps, worlds, materials and node graphs as data
- Passes, region, turntable
- Limits of this road

## Making the package importable

The add-on uses relative imports, so its folder must be imported as a
package named anything legal. A clone is usually called
`Blender-Halcyon-Engine`, which is not. Two ways:

- `scripts/hboot.py`: `hboot.load(path)` registers the tree as `halcyon`
  with no symlink. Without a path it uses `HALCYON_REPO`, then the
  current directory and the folders above it, then the add-on folder
  Blender installed. All the skill's scripts use it and take `--repo
  PATH`. This skill is not part of the add-on's repository: point the
  scripts at a clone (`git clone --branch 1.92
  https://github.com/ExtCan/Blender-Halcyon-Engine`) or at the installed
  add-on folder.
- The repository's own convention, used by its test suite and
  `docs-dev/readme-images/make_images.py`: a directory in which
  `halcyon` is the repository.

```bash
mkdir -p /tmp/hw && ln -sfn /path/to/Blender-Halcyon-Engine /tmp/hw/halcyon && cd /tmp/hw
python3 -m halcyon.tests.run_all                 # the whole suite, several minutes
python3 halcyon/docs-dev/readme-images/make_images.py --list
```

The suite is slow; do not run it to answer a question about one feature.

## The quickest picture

```bash
python scripts/headless_render.py --out demo.png
python scripts/headless_render.py --preset PSX --out psx.png
python scripts/headless_render.py --sheet PSX N64 DREAMCAST PSP --out consoles.png
python scripts/headless_render.py --size 640x480 --set shadow_samples=16 --set shadow_map_size=2048 --out soft.png
python scripts/headless_render.py --sky GOLDEN_HOUR --out sky.png
python scripts/headless_render.py --turntable 8 --out turn.png
```

It renders the test suite's demo scene (ball, box, checkered floor, a
sun and a point lamp). `--set NAME=VALUE` takes any `RenderSettings`
field, which carry the same names as `scene.halcyon.*`.

## The base: a scene of your own

```python
# recipe: headless-base
import os, sys, tempfile
sys.path.insert(0, os.environ.get('HALCYON_SKILL_SCRIPTS', 'scripts'))   # this skill's scripts folder
import hboot
hboot.load()                                   # the tree named by HALCYON_REPO becomes `halcyon`

import numpy as np
import headless_render as HR                   # render_frame, to_bytes, write_png, tile
from halcyon.core.scene import (Camera, ImageBuffer, Light, Material,
                                ObjectInfo, Scene, World)
from halcyon.core.settings import RenderSettings
from halcyon.tests import scenebuild as SB     # cube, sphere, torus, plane, look_at_matrix

OUT = os.environ.get('HALCYON_OUT') or tempfile.mkdtemp(prefix='halcyon_')


def settings(w=320, h=240, **kw):
    rs = RenderSettings()
    rs.resolution_x, rs.resolution_y = w, h
    rs.aa_samples = 2
    rs.threads = 0
    for k, v in kw.items():
        assert hasattr(rs, k), k               # a typo must not pass silently
        setattr(rs, k, v)
    return rs


def build(rs, lights=None, world=None):
    """A floor, a ball and a box. Mesh parts are (verts, normals, uvs,
    tris, material index, object index); SB._mesh_concat joins them."""
    mesh = SB._mesh_concat([
        SB.plane(z=0.0, size=20.0, mat=0, obj=0),
        SB.sphere(centre=(0, 0, 1.0), radius=1.0, segs=48, rings=32, mat=1, obj=1),
        SB.cube(centre=(2.2, 0.5, 0.6), size=1.2, mat=2, obj=2),
    ])
    mesh.smooth = mesh.obj_index == 1          # per-triangle smooth flag
    mats = [
        Material(name='Floor', index=0, model='LAMBERT', diffuse=(0.55, 0.6, 0.5), specular_level=0.0),
        Material(name='Ball', index=1, model='PHONG', diffuse=(0.9, 0.3, 0.15), specular_level=0.6, glossiness=40.0),
        Material(name='Box', index=2, model='BLINN_PHONG', diffuse=(0.2, 0.4, 0.9)),
    ]
    objs = [ObjectInfo(name=n, index=i, location=loc, matrix_world=np.eye(4, dtype=np.float32))
            for i, (n, loc) in enumerate((('Floor', (0, 0, 0)), ('Ball', (0, 0, 1)), ('Box', (2.2, 0.5, 0.6))))]
    if lights is None:
        lights = [Light(type='SUN', name='Key', direction=(-0.4, 0.5, -0.75),
                        color=(1.0, 0.97, 0.9), energy=3.0, shadow='MAP')]
    cam = Camera(matrix_world=SB.look_at_matrix((6, -7, 4), (0, 0, 0.8)), lens=50.0,
                 sensor=36.0, clip_start=0.1, clip_end=200.0)
    world = world or World(mode='GRADIENT', horizon=(0.86, 0.91, 0.97), zenith=(0.62, 0.76, 0.93),
                           ambient=(0.30, 0.33, 0.38))
    sc = Scene(mesh=mesh, materials=mats, objects=objs, lights=lights, camera=cam,
               world=world, settings=rs)
    sc.images = {}
    return sc


def shot(scene, rs, name):
    """Render, run the post chain, write OUT/name.png; returns the float frame."""
    frame = HR.render_frame(scene, rs)
    HR.write_png(os.path.join(OUT, name + '.png'), HR.to_bytes(frame))
    return frame
```

```python
# recipe: headless
rs = settings()
frame = shot(build(rs), rs, 'base')
print(frame.shape, frame.dtype, round(float(frame[..., :3].mean()), 4))
assert frame.shape == (240, 320, 4)
```

What the pieces are:

- `halcyon.core.render.render(scene, settings)` returns a float32
  `(h, w, 4)` array, **row 0 at the bottom**, linear and before the post
  chain. `halcyon.core.post.process(...)` is the palette, dither, CRT,
  signal and scale chain; `HR.render_frame` calls both the way
  `engine.py` does (it passes the frame's depth, shaft and flare sources
  from `scene.last_*`). Skip the post chain and a preset's colour depth,
  dither and Pixel Scale never happen.
- `R.clear_caches()` between unrelated scenes (`render_frame` does it).
- Directions: a `Light`'s `direction` is the way the light travels (a sun
  overhead is `(0, 0, -1)`). Energies follow Blender's units: a Sun's
  strength (about 1 to 6), a Point or Spot's watts (hundreds to
  thousands), an Area lamp's watts.
- `tests/` is part of a clone and of the release zip. An extension built
  with Blender's own `extension build` leaves `tests/` out, and
  `scenebuild` with it; build meshes by hand there (the tuple layout is
  in `build` above).

## Settings, presets, post chain

```python
# recipe: headless
from halcyon.presets.library import PRESETS, apply_preset

rs = settings()
apply_preset(rs, 'PSX')                 # resets every setting, then writes the preset
rs.output_scale = 'NONE'                # keep the machine's own pixels (320x240)
rs.threads = 0
scene = build(rs)
for m in scene.materials:
    m.model = None                      # no model of their own: the preset's Default Model shades them
scene.settings = rs
rs.fog_start, rs.fog_end = 12.0, 60.0   # the preset's fog is tuned for a small room
psx = shot(scene, rs, 'psx')
print(rs.resolution_x, rs.resolution_y, rs.default_model, rs.color_depth, rs.dither)
assert (rs.resolution_x, rs.resolution_y) == (320, 240) and rs.default_model == 'PS1_MODULATE'
assert len(PRESETS) == 121
```

`apply_preset` resets first, so apply the preset and then your own
values, never the other way round. A material that names a model keeps
it; `model=None` (or, in Blender, a material converted with *To Game*)
is what takes on the machine's light unit. `presets-consoles.md` has the
detail.

## Lamps, worlds, materials and node graphs as data

Lamp and world recipes are in `lights-shadows.md` and `worlds.md`; each
has a headless block. A node graph is a plain dict, the form the
exporter writes; `tests/scenebuild.py` (`demo_scene`,
`add_normal_mapped_ball`, `add_coded_floor`) and
`docs-dev/readme-images/make_images.py` are the working examples to copy
from. The minimum, an image into the Halcyon Shader:

```python
# recipe: headless
def sk(name, typ, default, link=None):
    return {'name': name, 'type': typ, 'default': default, 'link': link}

rs = settings()
scene = build(rs)
scene.images['checker'] = ImageBuffer(name='checker', pixels=SB.checker_image(64, squares=8))
scene.materials[0].graph = {'output': 'out', 'nodes': {
    'tex': {'id': 'tex', 'bl_idname': 'ShaderNodeTexImage',
            'props': {'image': 'checker', 'interpolation': 'Closest'},
            'inputs': [sk('Vector', 'VECTOR', [0, 0, 0])],
            'outputs': [{'name': 'Color', 'type': 'RGBA'}, {'name': 'Alpha', 'type': 'VALUE'}]},
    'hal': {'id': 'hal', 'bl_idname': 'HALCYON_ShaderNode',
            'props': {'model': 'LAMBERT', 'toon_steps': 2},
            'inputs': [sk('Diffuse Color', 'RGBA', [0.8, 0.8, 0.8, 1.0], ['tex', 0]),
                       sk('Diffuse Level', 'VALUE', 1.0), sk('Specular Level', 'VALUE', 0.0),
                       sk('Ambient', 'VALUE', 1.0), sk('Opacity', 'VALUE', 1.0)],
            'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
    'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
            'inputs': [sk('Surface', 'SHADER', None, ['hal', 0])], 'outputs': []}}}
textured = shot(scene, rs, 'textured')
plain = shot(build(rs), rs, 'plain')
assert float(np.abs(textured - plain).max()) > 0.1      # the checker is on the floor
```

A link is `[node id, output index]`. Sockets left out take the node's
defaults. Set `HALCYON_DEBUG=1` in the environment to make node
evaluation raise instead of falling back silently when a graph is wrong.

## Passes, region, turntable

```python
# recipe: headless
from halcyon.core import render as R

rs = settings(pass_diffuse=True, pass_specular=True, pass_ambient=True, pass_emission=True,
              pass_shadow=True, pass_mist=True, pass_lights=True)
scene = build(rs)
R.clear_caches()
combined = R.render(scene, rs)                  # the raw frame: passes are linear
P = scene.last_passes
print(sorted(P))
total = P['Diffuse'] + P['Spec'] + P['Ambient'] + P['Emit']
covered = P['Mist'][..., 0] < 1.0               # Mist is 1 at the sky
err = float(np.abs(total - combined[..., :3])[covered].max())
print('Diffuse + Spec + Ambient + Emit against Combined:', err)
assert err < 1e-4 and 'Light00' in P

# a render region: only the box is shaded
rs = settings(use_border=True, border_min_x=0.3, border_max_x=0.8, border_min_y=0.1, border_max_y=0.7)
region = shot(build(rs), rs, 'region')
assert float(region[:10, :10, :3].max()) == 0.0   # outside the box: empty

# a turntable: move the camera, keep everything else
tiles = []
for i in range(4):
    rs = settings()
    scene = build(rs)
    a = i * np.pi / 2
    eye = (6 * np.cos(a) + 7 * np.sin(a), 6 * np.sin(a) - 7 * np.cos(a), 4)
    scene.camera.matrix_world = SB.look_at_matrix(eye, (0, 0, 0.8))
    tiles.append(HR.to_bytes(HR.render_frame(scene, rs)))
HR.write_png(os.path.join(OUT, 'turntable.png'), HR.tile(tiles, 2))
```

## Limits of this road

- No `.blend` reading, no modifiers, no Blender node evaluation: the
  scene is whatever arrays and dicts you build.
- CPU only. The GPU road is tested headless through a simulator in the
  suite, which says nothing about a real driver.
- The converters (`convert.py`), templates, terrain operator and the
  panels are Blender-side. `core/geometry.terrain(...)` (see
  `terrain.md`) is the part of the terrain tool that runs here.
- Pictures from this road prove the engine's arithmetic, not the
  add-on's export of a real Blender scene. For that, run in Blender.
