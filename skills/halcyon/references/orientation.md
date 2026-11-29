# Orientation: what Halcyon is, where it runs, what is not proven

Read this first when the user is new to Halcyon, asks what it can do,
how to install it, or whether to use the GPU.

## What it is

Halcyon is a render engine add-on for Blender 5.1 and newer
(`bl_idname` `HALCYON_RENDER`, version 1.92.0 at the time of writing).
It is a scanline and ray tracing hybrid written from scratch in Python
and NumPy that reproduces how 1990s 3D software, consoles, arcade
boards, home computers, video equipment and cel animation actually drew
a frame: the shading models, the rasteriser's quirks (affine textures,
vertex snapping, painter's sorting), colour depth and palettes, dither,
fog tables, signal and tape, film stock. It is not a post filter over a
modern render.

What a user can ask for:

- a period look in one step (121 render presets, `presets-consoles.md`);
- classic shading on their own materials, or materials converted for
  them (`shaders.md`);
- real lamps with mapped or traced shadows, beams, caustics
  (`lights-shadows.md`);
- twelve kinds of sky, 303 sky presets, the sky's own sun as the light
  (`worlds.md`);
- a shader written in GLSL or HLSL (`coded-shader.md`);
- projection mapping, halos, terrains (`mapping.md`, `halo.md`,
  `terrain.md`);
- compositing passes and render regions (`passes.md`, `region.md`).

It also imports Blender 2.79-and-earlier files with their Blender
Internal materials (`bpy.ops.halcyon.append_legacy(filepath=...)`), which
the README calls the headline feature.

## Two devices, two roads

- **The CPU device** is the reference: every feature, deterministic
  (same scene and seed, same bytes). It needs only NumPy, which Blender
  ships.
- **The GPU device** runs the same picture through Blender's `gpu`
  module and falls back to the CPU per frame and stage with a console
  note when it cannot (`performance.md`).
- **Inside Blender** (`blender-python.md`): the add-on exports the scene
  and renders with either device.
- **Without Blender** (`headless.md`): `core/` and `shaders/` import no
  `bpy`, so the CPU renderer runs from plain Python on scene data you
  build. This is how the repository's 14,886-check test suite and its
  README pictures are made.

## Installing

1. Download `halcyon-<version>.zip` from the repository's Releases (the
   zip, not GitHub's source archive).
2. Blender 5.1+: Edit > Preferences > Get Extensions > the menu arrow >
   *Install from Disk...*, pick the zip. Or the legacy way: Preferences >
   Add-ons > *Install...*, pick the zip, tick **Halcyon Render Engine**.
3. Render Properties > Render Engine > **Halcyon**.
4. If Blender's view transform is not what Halcyon expects, the Display
   panel says so and offers a button. Halcyon writes display-referred
   pixels and pins the view transform to **Raw** when it renders.
5. Open the *Halcyon Presets* panel and load one. `VGA Mode 13h` or
   `PlayStation` show the character of the engine fastest.

From a script, both install routes and the engine selection are in
`blender-python.md`. From a source clone with no install,
`scripts/blender_render.py` and `scripts/hboot.py` register the tree
directly.

To check an install: `bpy.ops.halcyon.diagnostics()` prints the version
and how the engine sees the scene.

## The honest limits

Say these when they bear on what the user is doing; do not bury them.

- **No hardware GPU has verified the 1.92 lighting work.** The GPU road
  for the light audit (soft mapped shadows, the device's shadow-map bake,
  the new lamp options) was proven through a GLSL simulator, a strict
  GLSL front-end and Mesa's software drivers only. The rendered viewport
  on the GPU device was not driven. On a real card it may differ; the
  CPU frame is the reference and *Run Self Test* is how a user finds out.
- **"Only Blender can show".** The changelog's 1.92.0 entry has a section
  of that name: things the headless suite cannot prove and nobody ran in
  a live Blender for that release. Among them: the render region landing
  correctly in the Blender result under every crop and zoom state, the
  viewport's Ctrl+B, the Cube Map panel and loading a real Quake or
  Half-Life skybox the right way round, Generated coordinates staying
  glued under armatures, the converters' socket rebuilds in a live node
  editor, the Coded Shader's warning box, and integer division and
  matrices in a Coded Shader on a real driver. When the user is in one of
  these areas, say that it is unverified upstream and check the result
  with them.
- **What this skill's own testing covers.** Every recipe in these files
  ran in Blender 5.2.2 as the `bpy` module in background mode, on the
  CPU, against 1.92.0 (`verification.md`). That is real Blender, with
  real node trees and the add-on's real export, but it has no window: no
  viewport, no panels, no GPU.
- **Mapped shadows have known rough edges** (very large lamps, thin
  casters, two casters at different depths): the changelog's "Not right
  yet" list. Traced shadows are the fallback.
- **Speed.** It is NumPy. A 640x480 frame with supersampling and shadow
  maps takes seconds, not milliseconds; `performance.md` has the dials.
- **Not produced**: vector, Cryptomatte, ink and halo passes; `sampler3D`
  or cube samplers in Coded Shaders; path tracing or global illumination
  beyond the engine's radiosity and ambient occlusion.

## Where the truth is

In order: the source (`properties.py`, `nodes/shader_nodes.py`,
`presets/library.py`, `core/`), then `CHANGELOG.md`'s newest entry
(especially "What changes when you update" and "Not right yet"), then
`README.md`. Where the README and the code disagree, follow the code.
`scripts/halcyon_names.py` reads names from the source so you do not
have to.
