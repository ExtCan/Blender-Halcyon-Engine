# Halcyon 1.92.0: what is added, changed, fixed and removed

Summarised from the 1.92.0 entry of CHANGELOG.md on branch claude-cloud at 0459e6b (29 Nov 2026). Eight further branches are due to merge before the tag and are not covered here: six Coded Shader interpreter fixes (matrix with a scalar, HLSL mul with a scalar, vector == and !=, assignment-expression values, int-built float vectors at float32, arrays sized by named constants), Coded Shaders feeding volume nodes and the Anime bakes, and the CPU Area contour rebuild. The extra shadow-map bake speed work is held for a later version.

## Added

**World Light (World properties > Halcyon World > World Light)**
- **World Light** (off by default): the sun or moon the sky draws becomes a real Sun lamp at render time. It lights, casts shadows, makes Light Shafts and obeys the Light Limit, which never drops it.
- Which world types give a light:
  - Bryce: the sun, or the moon when Body is Moon. The moon's strength follows its phase: new moon 0, quarter 1/2, full 1.
  - Physical: the sun.
  - Nodes: the first Sky Texture node's sun. It is refused if that node's Vector input is linked.
  - HDRI and Cube Map: the brightest spot of the image, or Find: Manual, where you type Elevation, Azimuth and Colour.
  - Solid, Gradient, Bands, Starfield, Painted, Cylinder and LightWave Backdrop have no sun. The panel says so and no light is made.
- The automatic image search refuses by name, and points you at Manual, when nothing stands out from the sky or a second spot is just as bright (for example an 8-bit sky where sun and clouds both clip to white).
- It is added to any real lamps, and the panel says so if you already have a Sun lamp. It has its own Shadow choice (None / Shadow Map / Ray Traced), a Light Shafts amount and a Strength. Shadow softness follows the sun's size, capped at 0.06 rad.
- The light fades out as the sun crosses the horizon. Image and Manual suns are not cut at the horizon.
- World Light settings are not saved in sky presets or sky files, so picking a sky never switches it on or off.

**Lighting / shadows (The light audit)**
- **Power Units** on every Area lamp: *Blender Power (Watts)* (the default for new lamps) or *Blender Internal (Distance)*.
- **Ambient Level** row (red above 2.0), showing that an Ambient Only lamp's Energy is a flat level, not watts.
- Blender's own Exposure, Temperature and Normalize rows on lamps are now read.
- **Cast Shadow** is drawn for the first time.
- A Sphere row, **Projection Blur** on Area lamps, and **Depth (Falloff End)** on Screen Spotlights.
- Blender's own Square flag on a Spot, a Diffuse or Glossy factor of exactly 0, and lamp-object diffuse or glossy ray visibility are honoured. Each row is drawn only while it is in force.
- **Shafts From Beam Lamps** (Render > Lighting > Volumetric Lights): appears only in older files that drew beams. It keeps their old Light Shafts.
- **Hotspot** now works under the default cone law as the inner angle.
- Panels now say why a row is grey. Examples: "Samples is 1, shadows are hard", "Last render: 2 of 10 lamps not lit", and a red "this lamp was NOT LIT" line on a lamp the Light Limit dropped.
- Render > Lighting reports lamps left unlit by the Light Limit, and names the lamp the World Light displaces.
- A **Use Render Shadow Settings** style button sets the render to Per Light when a lamp's own method is overridden.
- The Debug panel names any running Blender job in red.

**Render region**
- Ctrl+B and Ctrl+Alt+B now work in Halcyon for F12 and the viewport, in both free view and camera view. Output tab > Render Region and Crop to Render Region are obeyed, with a status row beside them.
- **Camera Frame Only** (Performance panel, off by default): the rendered viewport draws only inside the camera frame.
- Panorama cameras and the Fuzz / Thin Wall blend render whole and are then cropped, with a console note.

**Cube Map world**
- New world type. Source: Single Image or Six Images. Layouts: Auto by Aspect, two crosses, two strips.
- **Load Six Faces...** finds the other five files from one. It understands OpenGL and Quake / Half-Life naming (rt, lf, up, dn, bk, ft).
- Convention, Filter (nearest or bilinear), Tint, and a **Face Orientation** box with a quarter-turn and Mirror per face. World Rotation and Strength apply. It reflects like HDRI.

**Generated coordinates**
- **Generated Space** (Render > Textures): OBJECT (default) or WORLD (the old behaviour).

**Convert to Anime / Cartoon / Game**
- The Material panel gets **To Anime Shader**, **To Cartoon Shader** and **To Game (Console)**. Each has This Material / Selected / Scene, plus a menu for anime Style and Compatibility, cartoon Era, or console machine.
- **From Preset** button: converts to the console machine of the active preset.
- Converting an existing Halcyon Shader, Anime, Cartoon, Blender Internal or Console material now carries its values by name.
- Converted cel materials show as "Anime <style>" / "Cartoon <era>" in the slot list.

**Compositing passes**
- 18 new passes with Blender Internal names, all off by default, in the Passes panel: Mist, Env, Beauty, Diffuse, Spec, Ambient, Emit, Shadow, AO, Color, and per-lamp Light00 to Light07.
- Diffuse + Spec + Ambient + Emit + Env adds up to the beauty.
- The light-component passes shade on the CPU.

**Halo node**
- New **Halo** shader node, with sockets for Color, Size, Alpha, Edge Color, Ramp, Fade Near/Far, Stretch and a second Glow layer.
- New options: falloff shapes, blend modes (Add Slider, Alpha Over, Additive, Screen), depth mode (Z-Buffer or Over Everything) and per-halo Size from attributes.
- The Material tab shows the node, or the old halo kit with a **Convert** button, or an **Add Halo Node** button. Old halo materials migrate on load.

**Mapping types**
- Projector node: 9 new modes (Cube Atlas, Equirectangular, Mirror Ball, Angular Map, Capped Cylinder, Screen, Reflection, World Normal, Tangent Space) plus a **Keep Aspect** option.
- New nodes: **Tri-Planar Coordinates**, **Tri-Planar Mix**, **Tri-Planar Texture**, **Object Projection** and **Hex Grid**.
- Image Texture's Sphere / Tube / Box projections now also work on the GPU.

**Light options (Halcyon Light panel)**
- **Square** spot; **Specular Color**; **Ground Color** for Hemi lamps.
- Two new falloffs, "Nominal Distance" laws (Falloff End becomes the Nominal Distance).
- **Near Attenuation Start / End**; **Shadow Clip Start / End**; **Projection Offset / Tiling / Angle**.
- **Light Style** (Quake-style flicker) with **Style Rate**.

**Terrain tool**
- New landforms: Picture (Heightmap), Archipelago, Badlands, River Valley.
- Erosion, smoothing, spikes, symmetry, terracing, fractal detail and edge controls. Divisions go up to 1024.
- Water plane, **Terrain From Image** in the Add menu, and an Object Properties > **Halcyon Terrain** panel to re-dial later.
- **Rebuild Terrain** (needed above 512 divisions) and **Export Heightmap**.

**Console render presets**
- 9 new presets: PSP, NAMCO_S22, SUPERFX, WII, NAOMI, RENDERWARE_PS2, RENDERWARE_GC, RENDERWARE_XBOX, GTA_PS2 (121 presets in all).
- New palette "Star Fox 16 (Super FX)".
- The presets panel shows "Game conversion: ..." for matching machines.

**Coded Shader and other additions**
- Names now cause real compile errors with line numbers, and wrong argument counts, vector-width mismatches and input-name warnings are reported.
- A Coded Shader in a World node tree now draws.
- Matrices, indexed array writes, array fields in structs and `mainImage` entry points now work.
- **Render job guard:** if the F12 job gets stuck, the Debug panel shows a red "job running" line.

## Changed

**What changes when you update (read this for existing files)**
- Mapped shadows: lamps with a size, at Samples above 1, now cast whole shadows whose edge widens with distance. Before, they shrank and split. This covers the startup Light (Radius 0.1), every Sun and every Area lamp. Point and Spot lamps from the Add menu have Radius 0 and don't change.
- At Samples 1 every shadow is hard, on both shadow methods. Size and Softness no longer shrink or soften it.
- A lamp of size 0 under Softness above 1 now gets a blurred shadow, not an eaten one. This affects eleven shipped presets.
- Small scenes (radius under one unit) now get mapped shadows back. A Spot wider than 109.6 degrees gets its shadow back.
- Traced shadows of sized lamps have less grain (same widths). Per Light with a lamp set to Ray Traced now casts a shadow. Density now applies to traced shadows.
- Area lamps: new ones are in watts, so they are 312.5 times less bright than the same number was at the default Distance 25.
- Area lamps in older Halcyon files stay on Blender Internal units and keep their light. Files with no sign of Halcyon open in watts.
- Scaling an Area lamp now changes its shadow softness (Size x scale). A side under 0.02 is treated as 0.02.
- Falloff Start left on Inverse or Inverse Square lamps is ignored, so the white disc is gone.
- Light Limit: with more lamps than the limit, a Sun is no longer dropped. Brightest and Nearest now pick differently and say which lamps are unlit. Raise the limit, or set 0, for every lamp.
- Hotspot above 0 on a default-law spot now shapes the cone. Set it to 0 for the old picture.
- Beams: a Spot or Point beam is 631.65 times dimmer at the same settings. An Area beam is scaled by Distance^2/(32 pi^2). Beam Density now runs 0 to 100000. A lamp's beam no longer also throws Light Shafts while Volumetric Lights is on.
- Older files keep their beams and shafts. A Beam Density above 158.3 is cut at 100000 and the console names the factor.
- Caustics lamps are brighter: x1.17 / 1.40 / 2.03 / 1.57 at Caustics 0.5 / 1 / 2 / 4. Divide Power by that factor for the old look. Caustic Scale above 8 now zooms a Spot's web.
- Exposure, Temperature and Normalize moves on a lamp now change its look. Set them back if they were left by accident.
- A Spot with non-uniform object scale now has a widened or elliptical cone. Light Styles and caustics now run at the true frame rate when the frame-rate base is not 1.
- Ambient Only lamps lose their direct light, shadow, beam, shaft, flare and fog. Untick the box to get the lamp back.
- Light Linking now reaches all instances, instancers and hair. A link to a collection with no rendered objects now lights nothing.
- A BI Material's Light Group now works in Blender (only that collection's lamps light the material). Clear it for the old picture.
- Fog, beams, shafts, flares, shaded halos and the Ground Plane now respect Negative, Only Shadow, Specular Only, Diffuse off and Ambient Only. The Light Meter node reads what a lamp gives a diffuse surface.
- Generated coordinates no longer slide when an object is moved, rotated or scaled. Switch Generated Space to WORLD for the old behaviour.
- Surfaces with no diffuse lobe (Emission, Glossy, Metallic, Glass) lose their lit-plastic fallback. A wired colour renders as emitted light. A Principled BSDF at Metallic 1 shows its highlight on black.
- Mixes by partial Fac lose the ambient of the non-diffuse share. A mix's shading model is now chosen once per material, not per pixel batch.
- A Coded Shader with an empty Text now renders zeros with a warning. Integer division in a Coded Shader now truncates (`1/2` is 0). Write `1.0/2.0` for a float result.
- A world whose node tree holds a Coded Shader was black and now draws the shader.
- Viewport drafts use coarser shadow maps while the view moves.
- Beam-lamp files saved by 1.92.0 and reopened in an older Halcyon draw Spot and Point beams 631.65 times brighter.

**Defaults and settings that moved**
- Lamp > Halcyon Light > **Samples**: default 4 became 0 (0 means the render's Samples, minimum 0). A lamp whose slider was ever moved keeps and now uses its stored count. **All Lights Use These Settings** also resets Samples and Map Depth.
- Samples under Shadow Maps is quality, not width (2 to 4 are one picture). Softness is now a constant blur that lamp size adds to. A file that used high Softness to thin a shadow gets a wide, whole one.
- Bias is scaled by scene radius in scenes under one unit.
- Lin / Quad slider maximum went from 1 to 100.
- Render > Lighting sub-panel **Spot Cones** is now **Volumetric Lights**.
- The Light tab has one **Light** panel. Colour and Power moved out of Halcyon Light. Ray Shadows and Ray Bias no longer depend on the Ray Tracing switch.
- The Cornell Box operator's lamp is now 10 W x Size^2 at its rest rotation, no longer turned to the ceiling.
- The shadow-map cache is limited by size (512 MB) and no longer empties itself.
- Presets: PSX and PSX_HIRES now use 3 lights, PS2 uses 3, N64 uses 7, all in FIRST mode. GAMECUBE, NDS, SEGA_MODEL2, SEGA_MODEL3, MEGA_DRIVE and D3D_RETAIL_1997 gain FIRST. JAGUAR uses JAGUAR_CRY and THREEDO uses THREEDO_PIXC. Saved scenes keep their settings. Re-applying these presets differs only with lots of lamps or Jaguar / 3DO materials.
- The Projector node's old four modes are unchanged, and Box still picks its face by coordinate.
- Several shadow-map tooltips were rewritten.

**Speed (measured on the engineers' machine, no hardware GPU available)**
- Two point lamps on 2048 maps, F12 in Blender: 4.1 s became 1.5 s (traced: 1.5 s). Cold frame 4.90 s became 1.64 s. A nudged lamp 2.45 s became 1.05 s. A moved small object 4.59 s became 0.99 s.
- Dragging a lamp in the rendered viewport, 2048 cube: draft 1.81 s became 0.39 s, but refine is 0.71 s. Traced shadows still win there.
- A sized lamp's first GPU draw compiles in a fraction of a second (Point lamp 68.4 s became 0.33 to 0.56 s, measured on a software driver).
- A lamp edit no longer recompiles the shaders. Light slider ticks run a lights-only update (0.39 to 0.57 ms against 43 to 83 ms). The Light Limit's per-frame cost dropped. Light Shafts are cheaper (1159 to 453 ms per source).
- F12 reuses cached meshes.

**The rendered viewport now follows**
- Hiding (H, the eye, Local View, the object-type filter), script and preset writes, keyframed Light Style and Caustics, repainted images and "Shoot On twos" holds.

## Fixed

- **Coded Shader:**
  - Socket rebuild survives undo, redo and File > Open.
  - A node with a Text assigned now draws that Text on the GPU, not the starter shader.
  - Same-named Coded Shaders in different trees no longer share one program.
  - Non-English node names work on the GPU.
  - Undeclared names are compile errors.
  - Fixed matrices, indexed writes, struct constructors and the comma operator.
  - World Coded Shaders work.
- **Bump:**
  - A Bump inside a node group, and a Bump fed by another Bump, no longer show seams at batch, band, region or layer edges.
  - A master shader in a node group now bumps from its Bump Height.
- **GPU/CPU agreement:**
  - Fixed small or distant Area lamps (grain), GPU HDRI sky rotating the wrong way, Scene Default / Custom Range falloff, Light Limit rank swaps and cookie edits.
  - Ambient lamp edits are now drawn on the GPU.
  - A colour wired straight into a shader socket now renders as Blender's implicit Emission, on both devices.
  - Fixed the "uniform not found" fallback to the CPU on Mesa drivers.
  - Sky twins now agree on any BLAS kernel.
  - Fixed redefinition of the shadow atlas.
- **Caches:**
  - Objects moved with cancelling offsets no longer render from stale caches. Fixed stale gobo / texture images, stale mapped shadows and stale GPU uploads.
  - F12 with Worker Processes now renders the scene in front of it.
- **Lights:**
  - Fixed mirrored Area lamps (they lit nothing), and light shafts, flare and caustics on Hemi lamps.
  - Screen Spotlights honour Specular Only and Diffuse off.
  - Fixed a Spot's cone shadow for wide angles.
  - Fixed Light Linking on instances.
  - Fixed Ray Traced Per Light shadows that vanished.
  - The Ground Plane now reads lamp flags. Fixed Seed above 542357 breaking GPU shaders.
- **Other:**
  - Fixed a crash on zero-scale objects.
  - Fixed Saturn half-transparent polygons.
  - Fixed PC fixed-function Texture Op (including the Modulate 4x crash from the 1.91 field log) and vertex-colour material sources dropping the texture.
  - Fixed Super FX / 3DO hidden highlights.
  - Model 2 / Model 3 highlights now survive migration.
  - A render job can no longer be parked by a full worker pipe. Undo and redo panels stay usable.
  - A regression refused every scene with an Area lamp on the GPU (it shaded on the CPU instead). It is fixed.
  - Fixed the render-region scramble.
  - Fixed the coarse-map note.
  - Fixed a Coded Shader plan failing.

## Removed

- **Coded Shader > Auto Compile** checkbox. It never did anything. Files that had it still load.
- The Material tab's **halo** checkbox is no longer drawn. The old halo kit stays as a deprecated fallback with a Convert button.
- **Soft Falloff** is no longer drawn on lamps, since it was never read.
- **Colour and Power** are no longer drawn in Halcyon Light (moved to the Light panel). Falloff rows are no longer drawn for Sun and Hemi lamps. Hotspot is no longer drawn for cone laws that don't use it.
- The duplicate second "Light" panel.
- Falloff Start is no longer read under Inverse and Inverse Square laws (only Custom Range).
- An Ambient Only lamp no longer gives direct light or a shadow.
- Nothing else is removed. No nodes or old file formats are dropped.

## Known not right yet

- No hardware GPU ever ran any of this. GPU results rest on simulation and a software driver, and the device shadow bake is switched off on the test driver.
- The first F12 with a sized mapped lamp may still be slow on a real card. The sized-lamp compile speed-up is measured only on software drivers.
- Shadow maps still lose to traced shadows in some cases: dragging a lamp in the viewport, the worker pool at 2048 cubes, and a nudged lamp over 885,000 triangles.
- Shadow maps: very large lamps have a capped penumbra, and thin casters can be skipped. Two casters at different depths share one penumbra. Long edges of strip Area lamps are lumpy at Samples 4. A 512 map over a huge ground loses detail.
- Leaving size 0 at Softness 1 is a small step in the shadow. A Light Group whose collection has no lamp lights the material with every lamp. A plain lamp's Shadow Colour does not tint its shadow on the Ground Plane.
- Cookie images multiply as stored (8-bit grey 128 halves the light), and their alpha is not read.
- A Point lamp's glow has little headroom: Volumetric 1 already puts 21% of the frame over white. Square spots keep round beams. Stereo uses the left eye for flares and shafts; Pano Parts drops them.
- Light Shafts in the rendered viewport are an approximation (only on refine frames).
- Beam Density above 158.3 in older files loses part of its beam. Animated Beam Density or Area Volumetric keys are not rewritten (the console gives the factor). A linked scene's beams cannot be fixed from the linking file.
- Ambient Only treats Energy as a flat level (800 W = 800x white).
- A widened Spot is slightly dimmer inside its cone than Blender's.
- World Light's Sun is still capped at an Angle of 0.06 rad.
- Not read at all: Custom Distance, Transmission and Volume Scatter factors, EEVEE shadow dials, Cycles' Spread, the lamp node tree and Blender's own Light Linking.
- Generated: a flat axis uses a clamp, and armature or shape-key deformation slightly changes the box.
- Quake 2 / Half-Life skyboxes need a real set in Blender to confirm they are not mirrored. 2048-pixel faces use about 403 MB.
- Image-based Image Editor / viewport updates for pixels written from a script, custom node properties written from a script, and image sequences do not follow in the viewport.
- Only Blender can show these, and they are untested in a live session:
  - Render region delivery and camera-frame alignment, with a possible 1-px drift.
  - The Cube Map, Halo node, mapping nodes, light panel layouts, terrain operator at 1024 divisions, water plane, Export Heightmap, and console preset resolution and pixel-aspect handling.
  - Convert buttons and undo.
  - The Coded Shader undo road.
  - The World Light panel and image search on real photographs.
  - Non-English node names on real drivers.
  - A Bump inside a group on a real file.
  - Integer division on a real GPU.
  - A Coded Shader in a world tree in a live session.
  - The test suite's frame checks hold on four measured CPU classes only. Other machines may fail those frame checks, not the renders.

*Headings checked: every ### and #### heading in the entry is covered above (World Light; light audit including Shadows, Speed, Laws, Blender's own options, Second review, What changes, Not right yet; R253 sections including the adversarial review and console re-read, and Only Blender can show).*