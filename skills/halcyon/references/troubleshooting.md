# Troubleshooting: symptom, cause, fix

Read this when a render does not look as expected, above all after
updating to 1.92, which changed what several lamp and shadow dials mean.
The causes come from the changelog's "What changes when you update" and
"Not right yet" sections and from running the cases in Blender 5.2.2;
entries marked *(reproduced)* were seen here.

First, always:

1. Read the console for `[Halcyon]` lines. Most problems are named there.
2. `bpy.ops.halcyon.diagnostics()` prints the scene as the engine sees
   it: lamps, world mode, each material's resolved model and graph.
3. Render on the CPU device before suspecting the engine: it is the
   reference.

## Contents

- Lamps and brightness
- Shadows
- Beams, shafts, caustics
- Materials
- Coded Shader
- Presets and consoles
- World and World Light
- The GPU device
- Colour and display
- Older files

## Lamps and brightness

**An Area lamp is suddenly very dim (or the frame is black).**
*(reproduced)* Cause: an Area lamp created under 1.92 reads its Power in
Blender's watts (`light.halcyon.area_power = 'WATTS'`). Before, every
Area lamp was on Blender Internal's scale, 312.5 times brighter for the
same number at the factory Distance 25. Fix: give it real watts
(hundreds for a lamp a few units away), or set `area_power = 'BI'` to
read the number the old way. Area lamps in a file saved by an older
Halcyon are switched to `BI` on load and do not change.

**An Area lamp from an old file got brighter or dimmer after I changed
it to another type and back.** Only lamps that are Area lamps when the
file arrives are sorted to `BI`; a lamp switched to Area afterwards is a
new lamp, in watts.

**A lamp lights nothing.** In order: the Light Limit dropped it
(`scene.halcyon.max_lights`, default 8, and much lower under console
presets; the console report names lamps left out; 0 is unlimited);
`light.halcyon.ambient_only` is ticked (that removes direct light,
shadow and beam); `only_shadow`; a light-linking collection
(`exclude_collection`) that holds no rendered object under `ONLY`.

**Which lamps are lit changed after updating.** With more lamps than the
Light Limit under `BRIGHTEST` or `NEAREST`, 1.92 ranks them by light
actually delivered. Raise `max_lights` (or 0) to light them all.

**A lamp with Falloff Start is no longer a white disc.** Falloff Start
is read only under `decay = 'CUSTOM'`. Under Inverse or Inverse Square it
is ignored now; the lamp renders as at Start 0.

**A spot's cone has a bright flat centre it did not have.** `hotspot`
is read now. Set `light.halcyon.hotspot = 0` for the plain cone.

**A lamp changed brightness or colour after updating, with no Halcyon
change.** Blender's own Exposure, Temperature and Normalize on the lamp
are read as of 1.92. Set them back to neutral for the old picture.

**An Ambient Only lamp blows the frame out.** Ambient Only reads the
lamp's Energy as a flat ambient level, not watts: an 800 W Point lamp
ticked Ambient Only is 800 times white. Use an Energy around 0.1 to 1.

## Shadows

**The shadow is hard although the lamp is big.** *(reproduced)* Samples
is 1. One Sample is one tap for every lamp on both methods. Set
`scene.halcyon.shadow_samples` to 16 (and check the lamp's own
`light.halcyon.shadow_samples`: 0 means "the render's", any other number
overrides it, and a stored 1 is a hard shadow for that lamp).

**The shadow is hard although Softness is high.** Softness does nothing
at Samples 1 and nothing to traced shadows. It is a constant blur in
map texels added to the lamp's own penumbra, not the source of softness.
Give the lamp a size and Samples above 1.

**A shadow that used to be thin is now wide (or the reverse).** Before
1.92 a high Softness ate the shadow; now it blurs it in place. Lower
`shadow_softness` towards 1, and use the lamp's size for softness.

**Raising Samples from 4 to 8 changes nothing.** Under Shadow Maps,
Samples is quality in two steps: 2 to 4 are one picture, 16 and above
another. Use 16.

**Blocky shadow edges.** The console says `one shadow texel spans
several output pixels`. Raise `scene.halcyon.shadow_map_size` (2048), or
the lamp's own.

**A soft mapped shadow looks wrong**: too narrow from a very large lamp,
steppy under a thin caster, one wide band where two objects at different
heights overlap, lumpy along a strip Area lamp. These are the known
limits of the per-receiver lookup ("Not right yet"). Fix:
`scene.halcyon.shadow_default = 'RAY'`, or `PER_LIGHT` with that lamp's
`light.halcyon.shadow = 'RAY'`.

**Traced soft shadows are grainy or banded.** Four rays give five grey
levels. Raise `shadow_samples` (16 to 32), or use an averaging mode
(`aa_mode = 'ACCUMULATE'`), which now averages the grain down.

**No traced shadows at all.** `scene.halcyon.ray_shadows` is off. It is
the master switch for traced shadows and is independent of `raytrace`.

**No shadows in a tiny scene, before 1.92; shadows there now.** In a
scene whose radius is under one unit the Bias is scaled by the radius
now, so mapped shadows appear where the default Bias had removed them.

**The World Light's shadow is harder than the sky's sun size suggests.**
Its Sun is capped at an angle of 0.06 rad.

## Beams, shafts, caustics

**A visible beam is about 600 times dimmer than expected** (or
invisible) in a scene set up under 1.92 with values from an older
tutorial or file. The beam is on the lamp's own scale now: at the same
Volumetric and Beam Density a Spot or Point beam is 631.65 times dimmer
than before. Fix: raise `light.halcyon.volumetric` (2 to 4 on a lamp of
a few thousand watts was enough here) and trim with
`scene.halcyon.spot_cone_density` (Beam Density, up to 100000). Files
made before the update are rescaled on load and keep their beams; the
console names the factor.

**No beam at all.** `scene.halcyon.spot_cones` (Volumetric Lights) is
off, or the lamp's `volumetric` is 0, or the lamp is a Sun (a Sun has no
beam: its Volumetric drives Light Shafts).

**A beam lamp no longer throws light shafts.** In a scene made under
1.92, a lamp draws either its beam (Volumetric Lights on) or shafts
(off), not both. Older files keep both through
`scene.halcyon.beam_lamp_shafts`.

**Caustics are brighter than before.** By 1.17 to 2.03 times depending
on the Caustics value; divide the lamp's Power to compensate.

**A 1000 W Point lamp's glow blows out.** Its range is 0 to 1 on the
Volumetric slider; use Beam Density as the trim.

## Materials

**A metal, glass or glossy surface is black with only a highlight.**
*(reproduced: a Principled BSDF at Metallic 1 rendered near black)*
Cause: a closure with no diffuse lobe (Glossy, Metallic, Principled at
Metallic 1 or Transmission 1, Glass, Refraction) is no longer lit as a
plastic fallback, and a glossy lobe carries no reflection in this
engine. Fix: convert the material
(`bpy.ops.halcyon.convert_materials(...)`: a metal becomes the `METAL`
model, glass becomes `BLINN`), which gave the ball its colour back here;
or use the Halcyon Shader's `Reflection` with `scene.halcyon.raytrace`.

**An Emission-only surface looks different from before.** It now renders
as exactly its emission colour, unlit; before it was that colour over a
lit default surface. It is not black: if it is, check Emission Strength
(a Blender 4+ material's default emission is white at strength 0).

**A Transparent or Holdout surface is black.** Under
`scene.halcyon.transparency = 'NONE'` alpha is forced to 1 and a
no-diffuse surface is black. Use `SORTED` (default) or `ABUFFER`.

**The Material tab's sliders do nothing.** `material.halcyon.use_override`
is off, so the node tree shades. Edit the node's sockets; or turn the
override on to shade from the panel fields (the tree is then ignored).

**A preset's look did not reach the materials.** A Halcyon Shader
material names its own model. Convert with *To Game* or set
`scene.halcyon.force_model` (`presets-consoles.md`).

**A procedural texture swims as the object moves.** It should not since
1.92 (Generated coordinates follow the object). If an old file relied on
the world-space box, `scene.halcyon.generated_space = 'WORLD'`.

```python
# recipe: bpy
import numpy as np

def ball_colour(path):
    img = bpy.data.images.load(path)
    a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)
    bpy.data.images.remove(img)
    return a[120:140, 110:130, :3].reshape(-1, 3).mean(0)     # a patch on the ball

metal = bpy.data.materials.new('Brass')
metal.use_nodes = True
b = metal.node_tree.nodes['Principled BSDF']
b.inputs['Base Color'].default_value = (0.9, 0.6, 0.2, 1.0)
b.inputs['Metallic'].default_value = 1.0
b.inputs['Roughness'].default_value = 0.3
ball.data.materials.clear()
ball.data.materials.append(metal)

before = ball_colour(render('metal_unconverted'))
bpy.context.view_layer.objects.active = ball
bpy.ops.halcyon.convert_materials(scope='ACTIVE')
after = ball_colour(render('metal_converted'))
print('unconverted', before.round(3), 'converted', after.round(3), master(metal).model)
assert before.max() < 0.2 and after.max() > 0.3 and master(metal).model == 'METAL'
```

## Coded Shader

**It renders black (zeros).** In order:

1. `node.error` is set: the source did not compile (an undeclared name,
   a wrong argument count, two vector widths combined). Nothing runs.
2. `node.warn` says `unknown input '<name>': bound to zero`: a misspelt
   or unsupported `in`. Use the names in `coded-shader.md`.
3. A Text is assigned and it is empty: the Text is the source even when
   empty, and the inline source is ignored. The error reads `the
   assigned Text '<name>' is empty -- nothing to compile, the outputs
   read zeros`. Put the source in the Text or clear `node.source`.
4. `in vec3 vBitangent;` reads zero with no warning.
5. The output is not linked to anything, or is linked into a socket the
   chosen model does not read.
6. A `uniform sampler2D` with no image bound (`coded-shader.md`: feed a
   `vec3` uniform from an Image Texture instead).

**Sockets did not appear or update.** They follow
`node.compile_source()` (the Compile button). Editing the Text does not
rebuild them.

**The shader's numbers changed after updating.** Integer division now
truncates (`7 / 2` is 3, was 3.5), and GLSL `==` on two vectors is one
bool for the whole vector. Write float literals for float division.

**It works on the CPU and not on the GPU** (or the frame falls back to
the CPU). A `mainImage` entry or a `main` with parameters is refused by
the GPU pass by name; an input declared by the renderer's internal key
(`in vec3 position;`) reads zero on the GPU. Use `void main()` and the
`v...` input names.

## Presets and consoles

See the table in `presets-consoles.md`: missing floor (polygon too big
or crossing the near plane), fog swallowing the distance, Pixel Scale
making the frame blockier than the machine, lamps dropped by the Light
Limit, shadows off, *From Preset* building the wrong machine because
`scene.halcyon.preset` was not set.

**My settings vanished when I applied a preset.** A preset resets every
render setting first. Apply the preset, then set your own.

## World and World Light

**A sky preset changed nothing.** The preset does not set the mode:
`world.halcyon.mode = 'BRYCE'`. *(reproduced)*

**World Light is on and nothing is lit.** *(reproduced)* The console
says why, for example `world light: none -- a GRADIENT world has no sun
or moon to light with` or `... the world node tree has no Sky Texture
node`. Use a world that has a sun (`worlds.md`), or
`world_light_find = 'MANUAL'`. Also: the sun is below the horizon
(`sun_elevation`). The Light Limit never drops the World Light; it takes
one of the slots, so with it on, one more of the scene's own lamps can
go unlit.

**Reading `world.halcyon.sky_preset` gives `''` and a warning.** It is a
dynamic menu; do not read or write it from scripts.

## The GPU device

**The console says the GPU fell back to the CPU.** Read the line: it
carries the reason.

- `[Halcyon]   no GPU available: the gpu module would not report a
  backend (...)` followed by `[Halcyon GPU] rasterising on the CPU: ...`
  and `[Halcyon GPU] shading on the CPU: ...`, and the render report
  `GPU shading could not run this frame; it shaded on the CPU -- <reason>`:
  there is no GPU context. *(reproduced)* This is every background render
  (`blender -b`, the `bpy` module). Nothing is wrong; the picture is the
  CPU's.
- A reason naming a feature (a light pass, a Bryce or painted sky, a
  world node graph beyond a plain Background, a caster mask on ray
  shadows, a `mainImage` coded shader, light linking over 64 runs of
  objects): that stage or frame ran on the CPU by design. The picture is
  right; only the speed differs. Remove the feature if GPU speed matters.
- `[Halcyon GPU] ...` lines about a shader that did not compile or a
  stage switched off after a trial: a driver problem. Ask the user for
  the *Run Self Test* report (`bpy.ops.halcyon.selftest()`, Debug panel,
  with Developer Options on in the add-on preferences) and render on the
  CPU meanwhile.

**The GPU picture differs from the CPU picture.** The CPU is the
reference. The 1.92 lighting work has not been verified on a hardware
GPU (`orientation.md`). Compare one frame on each device; if they
differ, use the CPU and report it with the self-test output.
`scene.halcyon.viewport_gpu = False` keeps the viewport on the CPU while
F12 uses the GPU, to tell a viewport-only driver problem apart.

**Setting the device to CPU did not untick the GPU stage toggles.**
By design: `gpu_raster`, `gpu_shading`, `gpu_post` are switched on by
choosing GPU and left alone by choosing CPU. Under the CPU device they
are not used.

## Colour and display

**The render is washed out, grey or too dark in Blender.** Blender's
view transform is being applied on top of Halcyon's display-referred
pixels. Set `scene.view_settings.view_transform = 'Raw'`
(`bpy.ops.halcyon.fix_view_transform()` does it; the engine also pins it
when a render starts).

**The saved file is the wrong size.** The size is
`scene.render.resolution_x/y` times `resolution_percentage`.
`scene.halcyon.resolution_x/y` are not read in Blender. Pixel Scale
changes the pixels rendered, not the file's size.

## Older files

- Area lamps keep their old brightness (set to `BI` on load, named on
  the console); their shadows change with the new size rules.
- Beams keep their brightness (Beam Density is multiplied on load); an
  old Beam Density above 158.3 is cut at the dial's 100000 and those
  beams are dimmer, with the factor on the console. Animated Beam
  Density or Volumetric keys are not rewritten: the console gives the
  factor they need.
- A lamp whose own Samples slider was ever moved keeps that stored
  number and now uses it (it was read by nothing before). A stored 1
  gives a hard shadow. Set `light.halcyon.shadow_samples = 0` to follow
  the render.
- Options that were dead and are read now: Falloff Start under Custom
  only, Hotspot, Exposure / Temperature / Normalize, Ambient Only, a BI
  Material's Light Group. Each is in its section above.
- Halo materials saved before 1.92 grow a Halo node on load.
- A file saved by 1.92 and opened in an older Halcyon draws its Spot and
  Point beams about 632 times brighter.
