# Lights and shadows

Read this before touching a lamp, a shadow setting, a beam or the Light
Limit. 1.92 audited every one of these; several dials changed meaning,
and the old habits (a high Softness to soften, any Samples value on a
lamp) now give a different picture. `troubleshooting.md` has the
symptoms; this file has the rules.

## Contents

- Which dial is where
- Shadows: method, Samples, Softness, a lamp's size
- Area lamps and Power Units
- Falloff, cone laws, Hotspot
- Volumetric Lights (beams), Light Shafts, caustics
- The Light Limit
- Light Styles and the other per-lamp options
- Headless equivalents

## Which dial is where

| What | Property |
| --- | --- |
| Colour, power | `light.color`, `light.energy` (Blender's) |
| Size of a Point or Spot | `light.shadow_soft_size` (Radius) |
| Size of a Sun | `light.angle` (radians) |
| Size of an Area lamp | `light.shape`, `light.size`, `light.size_y` |
| Spot cone | `light.spot_size` (radians), `light.spot_blend` |
| Shadows on or off, scene-wide | `scene.halcyon.shadows` |
| Shadow method, scene-wide | `scene.halcyon.shadow_default`: `NONE`, `MAP`, `RAY`, `PER_LIGHT`, `PLANAR` |
| Shadow method of one lamp | `light.halcyon.shadow`: `NONE`, `MAP`, `RAY`, `PLANAR` (read only under `PER_LIGHT`) |
| Samples, Softness, Map Size, Bias | `scene.halcyon.shadow_samples`, `.shadow_softness`, `.shadow_map_size`, `.shadow_bias`; the same four names on `light.halcyon` override per lamp |
| Traced shadows master switch | `scene.halcyon.ray_shadows` (independent of `scene.halcyon.raytrace`, which is reflections and refractions) |
| Light Limit | `scene.halcyon.max_lights`, `scene.halcyon.light_limit_mode` |

On `light.halcyon`, `shadow_samples`, `shadow_map_size` and `shadow_bias`
default to 0, which means "use the render's". `light.halcyon.shadow_softness`
multiplies the render's.

## Shadows: method, Samples, Softness, a lamp's size

The rules as of 1.92:

- **Samples 1 is a hard shadow for every lamp, on both methods.** A big
  lamp at Samples 1 casts the same hard shadow as a lamp of size 0.
- **A soft shadow comes from the lamp's size with Samples above 1.** Give
  the lamp a Radius, an Angle or an Area size; the penumbra then widens
  with the caster's distance from the receiver, as a real one does.
- **Under Shadow Maps, Samples is quality, not width**: 2 to 4 give one
  picture, 16 and above another. Use 16 for a clean penumbra.
- **Traced, Samples is rays per pixel** from a sized lamp. 4 rays give
  five grey levels; use 16 or more for a smooth edge.
- **Softness is a constant blur in shadow-map texels**, added to the
  lamp's own penumbra. It does nothing at Samples 1 and nothing to traced
  shadows. It no longer thins a shadow.
- **Map Size**: 512 by default. Raise to 2048 when the console prints
  `one shadow texel spans several output pixels`.
- Defaults: Shadow Maps, Map Size 512, Bias 0.02, Softness 1.0, Samples 4.

Starting values: `shadow_samples = 16`, `shadow_map_size = 2048`, lamp
Radius 0.25 to 0.5 for a Point or Spot a few units from the subject.

```python
# recipe: bpy
import numpy as np

def pixels(path):
    img = bpy.data.images.load(path)
    a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)
    bpy.data.images.remove(img)
    return a

# a soft shadow from a lamp with a size
sun.hide_render = True
bpy.ops.object.light_add(type='SPOT', location=(-4.6, -4.2, 9.0))
spot = bpy.context.object
aim(spot, (0.3, 0.4, 0.5))
spot.data.energy = 2600
spot.data.spot_size = 1.0
spot.data.spot_blend = 0.3
spot.data.shadow_soft_size = 0.5          # the lamp's Radius: this is what softens
hs.shadow_map_size = 2048

hs.shadow_samples = 1
hard = pixels(render('spot_samples_1'))
hs.shadow_samples = 16
soft = pixels(render('spot_samples_16'))
print('pixels that differ:', int((np.abs(hard - soft).max(axis=-1) > 0.02).sum()))
assert (np.abs(hard - soft).max(axis=-1) > 0.02).sum() > 50

# the same lamp by the other method: traced
hs.shadow_default = 'RAY'
traced = pixels(render('spot_traced'))
hs.shadows = False
unshadowed = pixels(render('spot_no_shadows'))
assert np.abs(traced - unshadowed).max() > 0.1      # traced shadows need no Ray Tracing switch
hs.shadows = True

# one lamp traced, the rest mapped: Per Light
hs.shadow_default = 'PER_LIGHT'
spot.data.halcyon.shadow = 'RAY'
render('spot_per_light')
```

Shadow Maps against Ray Traced: maps are the period method and cheap
once baked, but a map is baked again when its lamp or a caster moves and
has its own resolution; traced shadows are exact and have nothing to
bake. For a still, pick by look. Known limits of mapped shadows (very
large lamps capped, thin casters under wide lamps, two casters at
different depths sharing one penumbra) are in the changelog's "Not right
yet"; when a mapped penumbra looks wrong, try `RAY` before anything else.

`bpy.ops.halcyon.shadows_per_light()` switches the scene to Per Light;
`bpy.ops.halcyon.adopt_shadow_settings(scope=...)` resets lamps to the
render's values.

## Area lamps and Power Units

`light.halcyon.area_power` decides what an Area lamp's Power means:

- `WATTS` (default for a lamp created under 1.92): Blender's watts, as
  bright as the same lamp in EEVEE or Cycles.
- `BI`: Blender Internal's energy, normalised at the lamp's Distance, so
  brightness goes with Distance squared. At the factory Distance 25 the
  same number is 312.5 times brighter than in watts. Area lamps of a file
  saved by an older Halcyon are set to `BI` on load, so their light does
  not change, and the console names them.

So a new Area lamp needs watts: hundreds for a lamp a few units away,
where an old file used single digits.

```python
# recipe: bpy
import numpy as np

def mean(path):
    img = bpy.data.images.load(path)
    m = float(np.array(img.pixels[:], np.float32).reshape(-1, 4)[:, :3].mean())
    bpy.data.images.remove(img)
    return m

sun.hide_render = True
bpy.ops.object.light_add(type='AREA', location=(-3, -3, 5))
area = bpy.context.object
aim(area, (0, 0, 0.5))
area.data.shape = 'RECTANGLE'
area.data.size, area.data.size_y = 3.0, 1.5
area.data.energy = 600                       # watts
hs.shadow_samples, hs.shadow_map_size = 16, 2048
assert area.data.halcyon.area_power == 'WATTS'
watts = mean(render('area_watts'))
area.data.halcyon.area_power = 'BI'          # the same number on the old scale
bi = mean(render('area_bi'))
print('watts', round(watts, 3), 'BI', round(bi, 3))
assert bi > watts * 2                        # far brighter: 600 is a watts number
```

Scaling an Area lamp's object widens its shadow (Size times scale); in
watts the power does not grow with the scale. `light.halcyon.area_gamma`
is the lamp's Gamma dial.

## Falloff, cone laws, Hotspot

- `scene.halcyon.light_falloff_default` (default `INVERSE_SQUARE`) is the
  law for every lamp whose `light.halcyon.decay` is `DEFAULT`.
- `light.halcyon.decay`: `NONE`, `INVERSE`, `INVERSE_SQUARE`, `CUSTOM`
  (linear between `decay_start` and `decay_end`), the Blender Internal
  laws `BI_LINEAR`, `BI_SQUARE`, `BI_SLIDERS` (with `decay_ld1`,
  `decay_ld2`, `bi_sphere`), `GL_3TERM`, the POV-Ray and GameCube laws.
- **Falloff Start is read only under `CUSTOM`.** Under Inverse or Inverse
  Square it does nothing.
- `light.halcyon.spot_law`: `BLENDER` (default), `GL11`, `POV`, the `GX_*`
  laws. `light.halcyon.hotspot` (radians) holds the cone at full strength
  inside it; 0 is the plain cone.
- `light.halcyon.spot_square`: a square cone; `screen_spot`: the Model 3
  screen-space spotlight.

## Volumetric Lights (beams), Light Shafts, caustics

- Beams: `scene.halcyon.spot_cones = True` (the panel calls it Volumetric
  Lights) and `light.halcyon.volumetric` above 0 on a Spot, Point or Area
  lamp. `light.halcyon.volumetric_occlusion` lets objects cut their
  shadow out of the beam. Scene dials: `spot_cone_density` (Beam
  Density), `spot_cone_samples`, `spot_cone_falloff`, `spot_cone_reach`.
- **The beam's unit changed in 1.92**: at the same Volumetric and Beam
  Density a Spot or Point beam is 631.65 times dimmer than before. For a
  new scene start at Volumetric 2 to 4 on a lamp of a few thousand watts
  and trim with Beam Density. Files made before the update are rescaled
  on load and keep their beams.
- A Sun has no beam. Its `volumetric` drives the screen-space **Light
  Shafts** (`shaft_threshold`, `shaft_length`, `shaft_decay`,
  `shaft_samples` on `scene.halcyon`). A beam lamp throws shafts only
  while Volumetric Lights is off.
- Caustics: `light.halcyon.caustics` above 0 projects the pool-light web
  through the lamp; `caustics_scale` sizes it, `caustics_speed` animates.

```python
# recipe: bpy
import numpy as np

def mean(path):
    img = bpy.data.images.load(path)
    m = float(np.array(img.pixels[:], np.float32).reshape(-1, 4)[:, :3].mean())
    bpy.data.images.remove(img)
    return m

sun.hide_render = True
bpy.ops.object.light_add(type='SPOT', location=(-4.0, -3.4, 9.0))
spot = bpy.context.object
aim(spot, (0.2, 0.3, 0.6))
spot.data.energy = 2600
spot.data.spot_size = 0.7
plain = mean(render('spot_plain'))

hs.spot_cones = True                          # Render > Lighting > Volumetric Lights
spot.data.halcyon.volumetric = 4.0
spot.data.halcyon.volumetric_occlusion = True
beam = mean(render('spot_beam'))
print('plain', round(plain, 4), 'with beam', round(beam, 4))
assert beam > plain * 1.2

hs.spot_cones = False
spot.data.halcyon.volumetric = 0.0
spot.data.halcyon.caustics = 1.0
spot.data.halcyon.caustics_scale = 7.0
render('spot_caustics')
```

## The Light Limit

`scene.halcyon.max_lights` (default 8, 0 for unlimited) drops lamps
beyond the count, as fixed-function hardware did.
`scene.halcyon.light_limit_mode` picks the survivors: `BRIGHTEST` (the
most light delivered to the scene), `NEAREST` (to the camera; follows
it), `FIRST` (collection order, a console's fixed registers). Console
presets set small limits (PlayStation 3, N64 7, most arcade boards 1):
after a preset, a lamp that "does nothing" has usually been dropped. The
render's console report names the lamps left out. The World Light is
never dropped and uses one of the slots.

## Light Styles and the other per-lamp options

- `light.halcyon.light_style`: Quake's flicker and pulse tables
  (`FLICKER_A`, `SLOW_STRONG_PULSE`, `CANDLE_A`, `FAST_STROBE`, ...);
  `light_style_rate` is steps per second. They run off the scene's frame
  and real frame rate, so render different frames to see them.
- `negative`, `only_shadow`, `diffuse_only`, `specular_only`,
  `ambient_only`: as named. **Ambient Only removes the lamp's direct
  light, shadow and beam** and reads its Energy as a flat ambient level,
  not watts.
- `hemi`: Blender Internal's hemisphere lamp, with `hemi_ground`.
- `shadow_color`, `shadow_density`: tint and lighten the shadow.
- `cookie` (an Image), `cookie_scale`, `cookie_strength`: a projected
  texture (gobo).
- `exclude_collection` with `exclude_mode` `EXCLUDE` or `ONLY`: light
  linking.
- `flare`: a lens flare from the lamp.

```python
# recipe: bpy
import numpy as np

def mean(path):
    img = bpy.data.images.load(path)
    m = float(np.array(img.pixels[:], np.float32).reshape(-1, 4)[:, :3].mean())
    bpy.data.images.remove(img)
    return m

sun.data.halcyon.light_style = 'FAST_STROBE'
levels = []
for frame in (1, 2, 3, 4):
    scene.frame_set(frame)
    levels.append(round(mean(render(f'style_{frame}')), 3))
print(levels)
assert max(levels) - min(levels) > 0.02       # the lamp is on in some frames and off in others
```

## Headless equivalents

`halcyon.core.scene.Light` carries the same names without the
`light.halcyon` prefix, plus Blender's own as plain fields: `type`
(`SUN`, `POINT`, `SPOT`, `AREA`), `position`, `direction` (the way the
light travels), `color`, `energy`, `radius`, `spot_size`, `spot_blend`,
`area_size`, `area_shape`, `shadow` (`MAP`, `RAY`, `NONE`), `decay`,
`volumetric`, `caustics`, `light_style`.

```python
# recipe: headless
def lamp(**kw):
    d = dict(type='SPOT', position=(-4.6, -4.2, 9.0), direction=(4.9, 4.6, -8.5),
             energy=2600.0, spot_size=1.0, spot_blend=0.3, shadow='MAP',
             decay='INVERSE_SQUARE', color=(1.0, 0.96, 0.9))
    d.update(kw)
    return Light(**d)

rs = settings(shadow_samples=1, shadow_map_size=2048)
hard = shot(build(rs, [lamp(radius=0.5)]), rs, 'hard')
rs = settings(shadow_samples=16, shadow_map_size=2048)
soft = shot(build(rs, [lamp(radius=0.5)]), rs, 'soft')
assert (np.abs(hard - soft).max(axis=-1) > 0.02).sum() > 50

rs = settings(ray_shadows=True, shadow_samples=16)
shot(build(rs, [lamp(radius=0.5, shadow='RAY')]), rs, 'traced')

area = Light(type='AREA', position=(-3, -3, 5), direction=(3, 3, -4.5), energy=600.0,
             area_size=(3.0, 1.5), area_shape='RECTANGLE', shadow='MAP')
rs = settings(shadow_samples=16, shadow_map_size=2048)
shot(build(rs, [area]), rs, 'area')

rs = settings(spot_cones=True, shadow_map_size=1024)
beam = lamp(spot_size=0.7, volumetric=4.0, volumetric_occlusion=True)
with_beam = shot(build(rs, [beam]), rs, 'beam')
without = shot(build(rs, [lamp(spot_size=0.7)]), rs, 'no_beam')
assert float(with_beam[..., :3].mean()) > float(without[..., :3].mean()) * 1.2
```
