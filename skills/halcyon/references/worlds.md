# Worlds: the sky, World Light, the infinite ground

Read this before setting up a sky or lighting a scene from it. The world
is `world.halcyon`; `mode` picks one of twelve sky types and the rest of
the group belongs to whichever is chosen.

## Contents

- The modes
- Bryce skies and the 303 presets
- World Light: the sky's own sun as the scene's lamp
- Physical, Sky Texture nodes, HDRI
- The Cube Map world
- Ambient, the ground plane, weather
- Headless equivalents

## The modes

`world.halcyon.mode`:

| Value | Sky | World Light finds a sun? |
| --- | --- | --- |
| `NODES` (default) | the world's node tree | only from a Sky Texture node |
| `SOLID` | one colour (`color`) | no |
| `GRADIENT` | `horizon` to `zenith`, optional `ground_color` | no |
| `BANDS` | the gradient in `band_count` flat steps | no |
| `STARFIELD` | stars, optional nebula | no |
| `BRYCE` | the Bryce Sky Lab: sun or moon, haze, fog, cumulus, stratus, rainbow, stars, comets | yes: `sun_elevation`, `sun_rotation` |
| `PHYSICAL` | Preetham sky (`turbidity`, `ground_albedo`) | yes |
| `HDRI` | `env_image` as equirect, mirror ball or screen | yes: the brightest region |
| `PAINTED` | the painted backdrop (`paint_look`) | no |
| `CYLINDER` | Doom's cylinder sky from `env_image` | no |
| `LW_GRADIENT` | LightWave's gradient backdrop | no |
| `CUBEMAP` | six faces, the 1990s skybox | yes: the brightest region |

A new world starts on `NODES`. Set the mode yourself: nothing else does.

## Bryce skies and the 303 presets

A sky preset writes the Bryce dials (and others) but **does not choose
the mode**. Set `mode = 'BRYCE'` as well, or the preset has no visible
effect. Two ways to apply one:

```python
# recipe: bpy
world = bpy.data.worlds.new('Sky')
scene.world = world
ws = world.halcyon

# the operator needs context.world
with bpy.context.temp_override(world=world):
    bpy.ops.halcyon.sky_preset(preset='GOLDEN_HOUR')
ws.mode = 'BRYCE'
print(ws.mode, round(ws.sun_elevation, 3), round(ws.sun_rotation, 3))
render('golden_hour')

# or the function behind it, with no context at all
import importlib
pkg = type(scene.halcyon).__module__.rsplit('.', 1)[0]
skies = importlib.import_module(pkg + '.presets.skies')
ok, label = skies.apply_sky(ws, 'CLEAR_BLUE')
ws.mode = 'BRYCE'
assert ok and ws.mode == 'BRYCE'
print(label, len(skies.SKIES))
render('clear_blue')
```

`python scripts/halcyon_names.py find sky golden` lists preset keys by
word; `skies.SKIES` holds all 303 with labels. Water presets work the
same way through `halcyon.water_preset` / `presets.waters.apply_water`
and switch on the infinite ocean ground.

Dials worth knowing on a Bryce sky: `sun_elevation` and `sun_rotation`
(radians; where the sun is), `celestial` (`SUN` or `MOON`), `moon_phase`,
`sun_color`, `sun_intensity`, `haze_density`, `fog_density`, `clouds`,
`cloud_cover`, `stratus`, `stars`, `rainbow`.

## World Light

`world.halcyon.world_light = True` turns the luminary the sky draws into
a real Sun lamp at render time: its direction from where the picture
shows it, its colour, a shadow. No lamp object is needed, and the scene
can have none.

| Property | Meaning |
| --- | --- |
| `world_light` | on / off (default off) |
| `world_light_strength` | multiplies the light |
| `world_light_shadow` | `MAP`, `RAY` or `NONE` |
| `world_light_shafts` | above 0: light shafts from the sky's sun |
| `world_light_find` | `DETECT` (search the sky) or `MANUAL` |
| `world_light_elevation`, `world_light_azimuth`, `world_light_color` | the manual direction and colour |

Rules and limits:

- It needs a world that has a sun (the table above). Otherwise the frame
  is unlit by it and the console prints, for example,
  `[Halcyon] world light: none -- a GRADIENT world has no sun or moon to light with`.
- The moon lights at a quarter of the sun's strength and follows its
  phase.
- It follows the world's `rotation` and `strength` and fades as the sun
  sets: a sun below the horizon lights nothing.
- The Light Limit never drops it, and it uses one of the slots: eight
  lamps at the default limit of 8 plus a World Light leave one lamp unlit.
- Its Sun is capped at an angle of 0.06 rad, so its shadow is fairly
  hard whatever the sky's `sun_size`.
- `MANUAL` is for an 8-bit sky whose sun cannot be found by brightness.

```python
# recipe: bpy
import numpy as np

def mean(path):
    img = bpy.data.images.load(path)
    m = float(np.array(img.pixels[:], np.float32).reshape(-1, 4)[:, :3].mean())
    bpy.data.images.remove(img)
    return m

world = bpy.data.worlds.new('Sky')
scene.world = world
ws = world.halcyon
with bpy.context.temp_override(world=world):
    bpy.ops.halcyon.sky_preset(preset='CLEAR_BLUE')
ws.mode = 'BRYCE'
ws.sun_rotation = 5.6
sun.hide_render = True                         # no lamps at all
hs.shadow_map_size, hs.shadow_samples = 2048, 8

ws.world_light = False
unlit = mean(render('world_light_off'))
ws.world_light = True
lit = mean(render('world_light_on'))
print('off', round(unlit, 4), 'on', round(lit, 4))
assert lit > unlit * 1.15

ws.world_light_shafts = 0.3                    # shafts from the sky's own sun
render('world_light_shafts')
```

## Physical, Sky Texture nodes, HDRI

- `PHYSICAL`: `sun_elevation`, `sun_rotation`, `turbidity`,
  `ground_albedo`. World Light works.
- `NODES`: the world's own node tree is evaluated (a Background fed by a
  colour or a Sky Texture rendered here). World Light needs a Sky Texture
  node in the tree to find a sun. A Coded Shader into Background > Color
  is a sky written in GLSL (`coded-shader.md`).
- `HDRI`: `env_image` (a Blender Image), `env_mapping` (`EQUIRECT`,
  `MIRRORBALL`, `SCREEN`), `env_filter`, `env_tint`, and the world's
  `rotation` and `strength`. World Light searches the image once for its
  brightest region.

```python
# recipe: bpy
import numpy as np
world = bpy.data.worlds.new('Env')
scene.world = world
ws = world.halcyon

# a small synthetic HDRI: blue above, brown below, one very bright spot
h = 64
env = np.zeros((h, 2 * h, 4), np.float32)
env[..., 3] = 1.0
env[h // 2:, :, :3] = (0.3, 0.5, 0.9)
env[:h // 2, :, :3] = (0.2, 0.15, 0.1)
env[50:54, 30:34, :3] = 200.0
img = bpy.data.images.new('env', 2 * h, h, float_buffer=True)
img.pixels.foreach_set(env.ravel())

ws.mode = 'HDRI'
ws.env_image = img
ws.env_mapping = 'EQUIRECT'
ws.world_light = True
sun.hide_render = True
render('hdri_world_light')

ws.mode = 'PHYSICAL'
ws.sun_elevation, ws.sun_rotation, ws.turbidity = 0.6, 5.6, 3.0
render('physical')
```

## The Cube Map world

`mode = 'CUBEMAP'`. One packed image or six files:

- `cube_source = 'SINGLE'`: `env_image` holds all six faces;
  `cube_layout` is `AUTO` (by aspect), `HCROSS`, `VCROSS`, `HSTRIP` (6:1)
  or `VSTRIP` (1:6).
- `cube_source = 'SIX'`: `cube_image_px`, `_nx`, `_py`, `_ny`, `_pz`,
  `_nz`; `cube_convention` is `OPENGL` (+X -X +Y -Y +Z -Z) or `QUAKE2`
  (rt lf up dn bk ft). `bpy.ops.halcyon.cube_load_six(filepath=...)`
  loads the other five from one file by suffix.
- `cube_filter`: `NEAREST` (the era's hard seams) or `BILINEAR`.
- `cube_face_rot` (quarter turns) and `cube_face_flip` per face, for a
  set that loads sideways.
- The world's `rotation`, `env_tint` and `strength` apply. Reflections
  see it. World Light finds its brightest region.

```python
# recipe: bpy
import numpy as np
world = bpy.data.worlds.new('Box')
scene.world = world
ws = world.halcyon
s = 64
strip = np.ones((s, 6 * s, 4), np.float32)
for i, c in enumerate(((1, .3, .3), (.3, 1, .3), (.3, .3, 1), (1, 1, .3), (1, .3, 1), (.3, 1, 1))):
    strip[:, i * s:(i + 1) * s, :3] = c
img = bpy.data.images.new('skybox', 6 * s, s, float_buffer=True)
img.pixels.foreach_set(strip.ravel())
ws.mode = 'CUBEMAP'
ws.cube_source = 'SINGLE'
ws.cube_layout = 'HSTRIP'
ws.cube_filter = 'BILINEAR'
ws.env_image = img
render('cubemap')
```

## Ambient, the ground plane, weather

- `ambient` (a colour) and `ambient_level`: the world's ambient light.
  With `scene.halcyon.global_ambient` this is all the fill a scene gets
  unless Ambient Occlusion or Radiosity is on. A scene lit by World Light
  alone usually wants an ambient around `(0.2, 0.22, 0.28)`.
- `ground_plane = True`: an infinite ground at `ground_height`, with
  `ground_mode` `SOLID`, `CHECKER`, `NOISE`, `TILES`, `DESERT`, `SNOW`,
  `LAVA`, `OCEAN`, `MATERIAL` or `MODE7`. It receives shadows.
- `weather`: `RAIN`, `SNOW`, `EMBERS`, `ASH` as a screen-space layer.

## Headless equivalents

`halcyon.core.scene.World` has the same field names. An image is an
`ImageBuffer` on `world.env_image` and in `scene.images`.

```python
# recipe: headless
from halcyon.presets import skies

world = World(mode='BRYCE')
ok, label = skies.apply_sky(world, 'GOLDEN_HOUR')
world.mode = 'BRYCE'                           # the preset does not set it
world.sun_rotation = 5.5
world.ambient = (0.20, 0.22, 0.28)
rs = settings(shadow_map_size=2048, shadow_samples=8)

world.world_light = False
off = shot(build(rs, lights=[], world=world), rs, 'sky_off')
world.world_light = True
on = shot(build(rs, lights=[], world=world), rs, 'sky_on')
print(label, float(off[..., :3].mean()), float(on[..., :3].mean()))
assert ok and float(on[..., :3].mean()) > float(off[..., :3].mean()) * 1.1
```
