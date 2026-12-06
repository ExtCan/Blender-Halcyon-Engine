# R255 -- the rendered viewport navigates in real time

The user's report: "Run a few agents/robots (I can't remember what they're
called) to research, optimize, and attempt to make Halcyon run in real-time.
Not to mention, having a slightly complicated scene cripples the viewport
speed even at lowest resolution for viewport performance. I want this running
at full speed, full power, max res. I know it can be done. This is a render
engine that is based on the 90s/early 2000s. We can't be having this."

Two complaints, with two causes. *A slightly complicated scene crawls at the
lowest resolution*: a viewport frame paid a price that no resolution dial
lowers -- per object, per triangle, per material and lamp, per image -- and
the loop around the frame added its own. *Not real time at full resolution*:
every viewport frame, a draft under a moving camera included, was built the
way an F12 is. This round answers the first on both devices and the second on
Device: GPU.

A third finding followed from the second. The hardware road replays a frame
the graphics card shaded, and Blender's own default material -- the
Principled BSDF -- had no GLSL emitter: one such material sent the whole
frame to CPU shading, so the scenes people actually open could never arm.
Section 5 gives the node its emitter, and reports what testing it turned up:
blends of shader nodes that had been shading ANOTHER picture on the GPU
device since their emitters existed. Those are refused by name now.

**Roads checked, and the one that was not.** Everything here was measured
headless: the CPU road as the viewport worker calls it (`core/render.render`
then `preview._post`), and the GPU road through `tests/fakedevice` (the GLSL
front-end's simulator behind the driver's own rules). **Unlike R254 there is
no real-Blender column.** The session that did this work was not permitted to
run a Blender binary or to open an OpenGL context, and no machine with a
graphics card was attached to it. So the real-time road of section 2 has
never drawn on a driver, and it is built for exactly that: it tries itself
against the CPU's picture the first time it is used, audits itself at the
rests that follow, stands down when the machine does not keep up, and names
the reason on the console and in the Performance panel. What a real driver
can still say is listed under "Not proven, and what is left".

Machine: four cores shared with other jobs, Python 3.13, NumPy 2.5.3.
"HEAD" is 677ee36, the commit this branch starts from. Two scenes carry the
numbers: **S1**, the suite's demo scene (782 triangles, 3 materials), and
**S2**, the "slightly complicated" one: 150 objects, 40 materials, 189,708
triangles, 4 lamps on shadow maps, fog. Times are min / median in
milliseconds unless a line says otherwise.

On Device: CPU no picture changes, at F12 or in the viewport. On Device: GPU
the pictures at F12 and at rest change for two kinds of material and no
other (section 5): a Principled BSDF inside its fences shades on the card
where its frame shaded on the CPU, and a blend of shader nodes the pass's one
colour chain cannot carry shades on the CPU where it engaged and drew a
different picture. Three checks of an older test pinned the probe's bake for
two such blends; they are listed under "Pins changed".

## 1. What was measured before anything was changed

Four investigations ran side by side before a line was written: a profile of
the CPU road under a viewport frame, a dissection of the GPU road's frame at
the device boundary, a reading of Blender's `gpu` module for what an add-on
may draw and from which thread, and an audit of the viewport loop itself.

- **The CPU road, S2, a draft at 80 x 45** (Preview Scale 8 of a 1280 x 720
  region): about 700 ms, of which some 98 % does not depend on the frame's
  size. Ranked: `ShadeJob.object_bounds` 334-342 ms (a Python loop over the
  objects, each pass comparing every vertex of the scene with one object's
  index); `raster.fill_batched` 104 ms (a 2 x 2 candidate block and three edge
  functions for each of 190,000 triangles, fifty to a pixel); the shadow
  lookups of 40 materials x 4 lamps 96 ms; `lights.scene_bounds` and
  `softmap.stamp_scene` 18.7 ms EACH for the same box; `raster.project` 18 ms
  for screen positions the caller threw away; the four per-object tables 9.8
  ms, rebuilt for every batch.
- **A cache that emptied itself.** `render.prepare_textures` cleared its
  cache whenever a miss found more than 32 entries, so a scene with 34 images
  or more prepared EVERY texture again on EVERY frame: 182 ms a frame under a
  size clamp or mip chains, up to 1.1 s under sRGB decoding or a palette, at
  any resolution.
- **The GPU road, one refine of an orbit**: 10 crossings from the worker to
  the main thread, 3 returns of the whole frame to the CPU, 199 MB across the
  bus per frame at 1920 x 1080, and 46-67 ms of host NumPy at 640 x 360 (0.6
  to 0.8 s at 1920 x 1080) before the driver has drawn anything.
- **The loop.** A parked frame waited up to 30 ms for the redraw poll. The
  black-frame guard read every pixel of every parked frame through a
  reduction over the 3-long channel axis: 44-59 ms at 1280 x 720, 99-129 ms at
  1920 x 1080. `np.nan_to_num` ran over every parked frame: 15-18 ms and
  30-50 ms. And with Lock Camera to View every step of an orbit moves the
  camera OBJECT, which the update classifier read as an edit: a full
  re-export of every mesh, per step, for a picture drawn from the view's own
  matrices.

## 2. A moving view is redrawn by the hardware (Device: GPU)

- **What the user saw.** Orbit, pan or zoom the rendered viewport and the
  picture falls to coarse drafts, each of which takes as long as the scene is
  heavy, whatever the Preview Scale.
- **What was wrong.** Nothing was broken: a draft is a small F12. The CPU's
  fill rules decide the G-buffer, the arrays cross to the driver, the
  material passes draw, the picture is read back, the CPU stages and the
  black guard look at it. That is what holds a GPU-device F12 to the CPU
  device's picture, and it is a fixed price per frame.
- **What it does now.** A frame whose camera is the only thing that moved
  needs none of it. A whole-region refine on the driver is RECORDED at the
  device boundary (`device.record_begin` / `record_end`: every upload,
  target, draw and readback, in order). `gpu/realtime.arm` turns the record
  into a `Kit`, and while the view moves `Kit.draw(camera, out)` replays it:
  - the G-buffer comes from the hardware rasteriser: one draw of the scene's
    triangles (`device.draw_mesh`, a new door) into an RGBA32F target with
    the layout `gbuffer.pack_ids` gives the uploaded one, so every recorded
    pass reads it unchanged. The vertex stage is `core/raster`'s projection
    statement for statement (four row dot products, the vertex snap, the
    pixel-centre shift); the depth is written by the fragment stage, rounded
    to the frame's z-buffer steps as `raster.quantize_depth` rounds it;
  - every recorded draw is submitted again with the camera's uniforms
    replaced, and what follows the camera is made again by the functions the
    full frame calls (the plan's per-frame atlases, the sky pass, the vertex
    screen table, Painter's polygon order, the corner light of a vertex-rate
    material when the eye enters it);
  - the picture is not read back. One pixel of it is, which is the driver's
    way of saying the frame has executed; the screen is drawn from the target
    itself.
- **Where it runs.** On the MAIN thread, in a one-shot `bpy.app.timers` slice
  between two redraws (`Viewport._schedule_rt` -> `_rt_step`), never inside
  the draw callback, under a non-blocking take of the pipeline lock. A slice
  that finds a worker rendering, an F12 holding the driver, a kit the scene
  outgrew or a draw that failed hands the view to the standard road.
- **The frame at rest is the engine's picture, as before.** The refine runs
  the moment the view stops, replaces the moving picture, and is what the
  next kit is made from. A recorded refine is the same refine bit for bit;
  the one difference in what it does is that it draws the pass of every
  material, on screen or not (a pass with no pixel writes nothing).
- **The switch.** Render > Performance > **Real-Time Navigation**
  (`viewport_realtime`, on by default; a machine setting like the device:
  presets do not carry it and the CRTC fingerprint skips it). The line under
  it says what the road is doing: `needs Device set to GPU`, `ready -- arms
  when a frame finishes at rest`, `on -- 9 ms a moving frame; moving frames
  leave out glow`, `this frame navigates on drafts (<reason>)`, `off for
  this session (<reason>)`.

**What a motion frame costs the host** (the fake device: the CPU side only,
the driver's own time is the hardware's). Seven device calls on the main
thread. CPU preparation 1.4-1.7 ms on S1, 2.8-4.7 ms on a 15,600-triangle
scene of 40 materials, 5-12 ms at 246,000 triangles -- the same at 640 x 360
and at 1920 x 1080, since nothing in it is per pixel. Arming costs 45-72 ms
of host time and four full-frame readbacks, once per frame structure; a
structure that has agreed once in a session is not tried again.

**What it is not: exact.** The fill is the driver's, not `core/raster`'s. A
pixel on a silhouette or between two coincident surfaces may differ from the
refine that follows. The trial allows 2 % of pixels to name another triangle
and 2 % of the picture to differ by more than 0.03 (`IDS_SHARE`,
`TRIAL_SHARE`, `TRIAL_TOL`); past that the kit is not used.

### 2a. Frames the hardware does not redraw, by name

A frame the road cannot reproduce keeps the standard road, and the console
and the panel say which feature (`realtime._frame_refusal`, `_build`):

- see-through surfaces (their layers are sorted on the CPU; the first three
  material reasons are named), Screen Door transparency, a transparent film;
- ray-traced reflections, the environment composite, fog composited on the
  CPU or coloured from the backdrop, a sky drawn on the CPU;
- a render region or Camera Frame Only, supersampling, the Overdraw pass;
- Near Clip: Reject, the ordering table's polygon size limit, jittered sample
  positions, N64 coverage anti-aliasing, the backdrop depth clear, every
  depth encoding but the linear one, affine subdivision;
- a cel field (the cel shaders' screen shadow and depth rim are computed on
  the CPU from each frame's G-buffer), an ink outline, a wireframe;
- texture filtering by the CPU footprint field, CPU-decided texture LOD, the
  REYES sample field, a bump height evaluated on the CPU;
- any post stage that runs on the CPU and shapes the look (the error
  diffusion dithers, the NTSC, interlace and JPEG stages);
- **a frame that did not shade on the GPU at all**, with the planner's own
  reason appended: one material the frame pass cannot shade sends the whole
  frame to CPU shading (`'<name>': no GLSL emitter for a Principled BSDF with
  a linked Roughness`). Until this round the common one was any Principled
  BSDF at all; section 5 is about that. `Convert to Halcyon Shader` and
  `Convert to Anime / Cartoon / Game` turn a refused material into one that
  shades there.

Six additive glare stages are LEFT OUT of a motion frame instead, and said
once: depth of field, light shafts, glow, the star filter, lens flare, lamp
flares (`SKIPPABLE`). The refine brings them back.

On the demo scene 25 of 43 settings variants and 57 of the 121 presets arm
-- DEFAULT, DREAMCAST, SATURN, PSP, SNES, DOOM, QUAKE_SW, NAOMI and WIN95
among them. Refused by name: the painted-line cel presets, FLOYD dither, the
PlayStation family (PS2, PSX, PSX_HIRES, RENDERWARE_PS2, GTA_PS2: Near Clip:
Reject), the depth encodings (GAMECUBE / WII, XBOX, VOODOO), N64 coverage,
RENDERMAN. Of 83 armed variants compared with the standard road at the moved
camera, 72 are the same picture bit for bit in the simulator and 11 differ
only by a glare stage left out.

### 2b. What a failure is a verdict ON

A first-use trial that ends the road for the session at the first surprise
would have switched it off for everybody on the first unusual frame. Each
failure is remembered for what it is about (`realtime.trial`, `_calibrate`,
`refuse`; `device._STATE['realtime']`):

| what happened | remembered for | until |
| --- | --- | --- |
| the geometry pass itself fails on the driver | the session | Blender restarts or the driver resets |
| the hardware G-buffer agrees under no orientation | this frame structure; the session after three different structures while none has ever agreed | as above |
| the frame cannot be prepared (an exception before the driver is asked) | this frame structure | as above |
| under 5 % of the frame shows geometry and no orientation is known yet | nothing: the next refine asks again | -- |
| the replayed picture differs from the refine | this frame structure | as above |
| a motion frame needs more than 25 ms of CPU work, or the corner light follows the camera and costs that | this structure at this triangle count: a lighter scene tries again | as above |
| three motion frames in a row hold the interface for more than 200 ms | this structure at this pixel count: a smaller region or a larger Preview Scale arms again | as above |
| an audit at rest disagrees | this frame structure | as above |

The orientation (winding and Y direction) is found once, by trying four
candidates against the CPU's G-buffer; a frame that can tell them apart
corrects a guess made on one that could not. The corner-light probe of
vertex-rate materials borrows the images the refine made and stops at 600
ms.

### 2c. Lifetime

Nothing the screen may still show is destroyed on a readback's clock
(`device.retire_target`, `bury_screen`): a kit's targets return to the pool
or wait out the screen clock, leaving rendered view retires the kit and the
motion target, a driver reset ends every kit. Another viewport's worker that
finds the pipeline held by a slice waits it out (`RT_SLICE_WAIT`, 0.5 s)
instead of rendering that frame on the CPU. The picture and the rect it is
blitted to are read under one lock (`Viewport.blit_rect`).

## 3. The loop around the frame (both devices)

- **The redraw poll keeps two paces.** 30 ms while the viewport is idle, 2
  ms while a worker renders or a flag is up (`preview.poll_interval`): a
  finished frame is on screen within a pass of Blender's main loop instead
  of up to 30 ms later.
- **The black guard measures sooner.** The channel maximum is taken slice
  against slice (the same bits), and a frame past 200,000 pixels is sampled
  on a stride that divides the tile, so a tile is still 24 picture pixels:
  99.0 -> 2.2 ms at 1920 x 1080. Frames up to 640 x 360 are measured whole,
  bit for bit as before; on the sampled ones the black fraction holds to the
  third decimal (0.1664 against 0.1664 at 1280 x 720, 0.1667 against 0.1672
  at 1920 x 1080), against thresholds of 20 % and 50 %.
- **The parked frame is repaired only when it needs it.** One dot product
  says whether any value is NaN or infinite (`preview._scrubbed`); only a
  frame that fails pays `nan_to_num`. The copy stays.
- **A camera move is no export in the viewport.** `engine._classify_updates`
  is handed the parked export; when none of its materials holds a camera's
  frame (`export._camera_bound`: an Object Projection node that picked a
  camera, node groups walked), an update of a Camera or of a camera object
  is no update. Five steps of a locked-camera orbit: 0 exports, the scene
  version unchanged, and the real-time kit stays armed. What rides on the
  camera reports its own update and is classified as before; the frame hold's
  handler passes no export and keeps its rule.

## 4. The CPU road's fixed cost (both devices; all of the CPU device)

Each economy is the statement it replaces, bit for bit, behind a module
switch a test turns off and on.

- **Per-object bounds: one sort** (`render._object_bounds`). A stable sort
  of the vertices by owner and a segmented min / max, kept under the digest
  of the bytes it was measured from. 150 objects, 200,000 triangles: 568 ->
  22 ms cold, 3.1 ms held.
- **Triangles that cover no pixel centre never reach the sweep**
  (`raster.EMPTY_BOX_REJECT`, `_covers_no_centre`). At 40 x 22, 47,397 of
  48,783 triangles of the test's dense scene; the coverage plane cannot
  move, since it is written for written fragments only.
- **The bucketed sweep's edge functions are a row factor minus a column
  factor** (`raster.SWEEP_FACTORED`, the depth bake's arrangement), swept
  262,144 candidate pixels at a time instead of 4,000,000.
  `fill_batched` on S2 at 80 x 45: 104 -> 21.5 ms.
- **The clip positions alone** where `rasterize` asked `project` for screen
  positions it discarded: 18 -> 7.7 ms.
- **Three columns instead of a reduction over a 3-long axis**
  (`mathx.sum3`, `raster.CORNER_COLUMNS`, `raster.FETCH_CORNERS`): NumPy
  runs its inner loop once per ROW for such a reduction. This is the
  per-pixel part: S1's shade stage at 1280 x 720, 1471 -> 1028 ms.
  `mathx._sum3_probe` and `raster._fetch_probe` compare the shortcut with
  NumPy's own reduction on 842 adversarial rows at import, in five memory
  layouts and both float widths, and switch it off with a console line if
  this NumPy disagrees.
- **A shadow lookup's taps in one sweep** (`lights.LOOKUP_TAPS_AT_ONCE`):
  61.5 -> 34.7 ms on S2.
- **The mesh box is measured once per array** (`mathx.extent`: a memo of
  four entries on a weak reference and a content digest) and
  `softmap.stamp_scene` asks it: the shadow-map stage of a frame that bakes
  nothing, 40 -> 6 ms.
- **The per-object tables are built once per job**: 9.8 -> 5 ms.
- **The texture cache keeps the frame in hand** (`render.TEX_CACHE_STALE`):
  the images of the current frame never leave, and of the others the 32
  most recently used stay. A scene of 40 images prepares each once.

**Before and after, HEAD against this tree**, two alternating rounds of
three frames each on the shared machine (`min / median`, ms; the frame the
viewport worker renders, post included):

| scene | region | Preview Scale | frame | size | HEAD | this tree | faster |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S2 | 1280 x 720 | 8 | draft | 80 x 45 | 669 / 707 | 181 / 216 | 3.7x |
| S2 | 1280 x 720 | 8 | refine | 160 x 90 | 756 / 779 | 215 / 225 | 3.5x |
| S2 | 1280 x 720 | 4 | draft | 160 x 90 | 752 / 778 | 214 / 224 | 3.5x |
| S2 | 1280 x 720 | 4 | refine | 320 x 180 | 913 / 953 | 335 / 344 | 2.7x |
| S2 | 1280 x 720 | 1 | draft | 320 x 180 | 858 / 886 | 332 / 376 | 2.6x |
| S2 | 1280 x 720 | 1 | refine | 1280 x 720 | 3183 / 3565 | 1944 / 2069 | 1.6x |
| S2 | 1920 x 1080 | 8 | draft | 120 x 67 | 695 / 723 | 193 / 195 | 3.6x |
| S2 | 1920 x 1080 | 4 | refine | 480 x 270 | 1060 / 1084 | 492 / 496 | 2.2x |
| S2 | 1920 x 1080 | 1 | refine | 1920 x 1080 | 6639 / 6931 | 4210 / 4362 | 1.6x |
| S1 | 1280 x 720 | 8 | draft | 80 x 45 | 17 / 17 | 15 / 15 | 1.2x |
| S1 | 1280 x 720 | 4 | refine | 320 x 180 | 121 / 134 | 89 / 100 | 1.4x |
| S1 | 1280 x 720 | 1 | refine | 1280 x 720 | 1838 / 1991 | 1373 / 1396 | 1.3x |
| S1 | 1920 x 1080 | 1 | refine | 1920 x 1080 | 4011 / 4350 | 2554 / 2898 | 1.6x |

S2's stage timers at 80 x 45: shade 463 -> 112, rasterise 154 -> 55, shadow
maps 40 -> 6. The loop savings of section 3 are on top of these (they sit
outside the measured call). The texture-cache fix is not in this table: S2
has fewer than 34 images.

## 5. Blender's own materials on the card (Device: GPU)

### 5a. The Principled BSDF

`gpu/emit.EMITTERS` held an emitter for the Diffuse, Glossy, Metallic,
Transparent, Specular and Emission nodes and none for the Principled BSDF, so
the planner answered `no GLSL emitter for ShaderNodeBsdfPrincipled` and the
frame shaded on the CPU -- at F12 as in the viewport.

Nothing had to be ported. `core/nodeeval.n_principled` writes a DIFFUSE lobe
in the Base Color at weight `(1 - Metallic)(1 - Transmission)` and a GLOSSY
lobe at weight `max(Specular, Metallic)` whose colour runs from white to the
Base Color with Metallic; `closure_to_surface` folds them into the diffuse
and the specular slot; and the frame probe (`gpu/shade._probe_material`)
already bakes everything but ONE per-pixel colour for exactly that pair,
which is the road the Specular BSDF rides. What the pass owes is the Base
Color chain, and `e_bsdf_principled` emits it. At Metallic 1 no diffuse lobe
is left, the probe routes the one chain to the specular slot (the Metallic
BSDF's road), and a textured metal shades there too.

The probe holds its constancy rules on sixteen fragments. Whatever could put
another lobe, or a second per-pixel colour, where those sixteen do not look
is refused by the EMITTER, from the node's own sockets, by name:

| the node carries | why one chain is not enough |
| --- | --- |
| Transmission above 0, or linked | a GLASS lobe |
| Emission Strength above 0, or linked (with the 4.x sockets) | an EMISSION lobe beside the others |
| Alpha below 1, or linked | a TRANSPARENT lobe; the alpha's own roads are not wired to this node |
| a linked Metallic, Roughness, Specular or Anisotropic | a field the pass bakes as one number |
| a linked Normal | nothing emits a non-master node's normal chain (the probe says so first) |
| a linked Base Color under a Metallic strictly between 0 and 1 | the highlight's colour would follow the texture as well |
| a Metallic outside 0 to 1 | `n_principled` does not clamp it; the routed chain would not be the highlight's colour |

Measured on the simulator against the CPU device's frame, 64 x 48 (the
largest difference over the whole frame):

| look | engaged | apart |
| --- | --- | --- |
| as Blender adds it | yes | 5.0e-06 |
| every material of the scene | yes | 5.0e-06 |
| an image on Base Color | yes | 4.9e-06 |
| Roughness 0.15 / 0.9 | yes | 6.0e-07 |
| Specular 0 / 1 | yes | 6.0e-07 / 9.5e-06 |
| Metallic 0.4 / 1 over a plain colour | yes | 4.8e-06 / 8.8e-06 |
| Metallic 1 over an image | yes | 4.1e-06 |
| ray-traced shadows / no shadows | yes | 5.0e-06 |
| each row of the table above | no, by name | 0 (the CPU's frame, bit for bit) |

A scene whose three materials are Principled arms the real-time road, and
its moving frame is the standard road's at that camera (0.00 % of pixels
differ, `test_r1`).

### 5b. Blends of shader nodes

A Principled leaf under a Mix Shader was the first thing tried, and it did
not agree with the CPU. Neither did the nodes that had been there all along.

The frame pass carries ONE colour chain for a material. The emitters build it
by blending whatever colour each shader node under the Surface carries: by
the factor (`e_mix_shader`, the Max Blend / Double Sided / Top-Bottom /
Composite) or by addition (`e_add_shader`, the Max Shellac, a Composite layer
in Add mode). The CPU does something else: `closure_to_surface` sums each
lobe KIND's colour by its weight and divides by that kind's own weight total
(a master's colour joins the diffuse by its share). For one shader node the
two are the same thing. For master shaders alone they are the same by
construction. (With every side linked. An empty side is R256's:
`docs-dev/r256/empty-side.md`.) With one of Blender's own BSDF nodes among
the leaves they agree only when the blend weighs its sides to a total of one
and every such leaf is the slot's lobe at its full weight.

Engaged on Device: GPU and compared with the CPU device's frame, on HEAD
(96 x 72, the demo Ball, 339 object pixels where a count is not given):

| material | apart |
| --- | --- |
| Mix Shader (Glossy, Diffuse) at 0.5 | 0.454 on every pixel |
| ... behind a Reroute | 0.454 |
| Add Shader (Glossy, Diffuse) | 2.167 |
| Add Shader (Diffuse, Diffuse) | 1.136 |
| Add Shader (Glossy, Glossy) | 0.415 on 9 pixels (the highlight) |
| Mix Shader (Diffuse, Transparent), Transparency None or Screen Door | 0.536 |
| Mix Shader (Halcyon Shader, Transparent), the same two | 0.578 |
| Mix Shader (Halcyon Shader, Glossy) | 0.361 on 14 pixels |
| Add Shader (Halcyon Shader, Diffuse) | 1.250 |
| Max Blend / Composite Mix layer (Glossy, Diffuse) | 0.454 |
| Max Double Sided (Glossy, Diffuse) | 0.382 |
| Max Shellac / Composite Add layer (Diffuse, Diffuse) | 0.573 |
| Max Shellac / Composite Add layer (Halcyon Shader, Diffuse) | 0.795 |
| Max Composite, two Diffuse layers over an empty Base | 0.227 |
| Max Composite, one Add layer of a Diffuse at 0.5, empty Base | 0.401 |

and what a Principled leaf would have added the moment it had an emitter:
Mix (Principled at Metallic 0.5, Diffuse) 0.227, Mix (Principled at Metallic
1, Principled) 0.42, Mix (Principled, Glossy) 0.42, Add (Principled,
Principled) 1.32.

`gpu/material.lobe_route_block` reads the tree under the Surface -- through
Reroutes, Mix and Add Shaders and the five Max compounds
(`SHADER_COMPOSITORS`), told apart from colour chains by the evaluator's own
output cache -- and the probe refuses, by name, when the tree holds a Blender
BSDF leaf and:

- a compositor SUMS its sides (Add Shader, Max Shellac, a Composite layer in
  Add mode, any closure-taking node nobody listed);
- a side is empty while the tree holds more than one leaf (the empty side
  takes its share of the weight with it on the CPU);
- a leaf is not the slot's lobe (a Glossy or a Transparent in the diffuse
  slot, a Diffuse in the specular one), or a master shader stands beside a
  glossy lobe alone;
- a Principled leaf carries its diffuse at part weight (Metallic or
  Transmission above 0, or linked).

It is structural on purpose, like `emission_route_block`: a factor that reads
0 at the sixteen probed fragments is still a blend elsewhere on the surface.
A Mix Shader whose Fac is unlinked and pinned at 0 or 1 is the one side it
keeps. One leaf at the end of a chain of Max compounds with a single linked
side each is the single shader node, whatever weight it arrives at.

Every row of the table above is now the CPU's frame bit for bit, with the
blend and the node named. What shaded right on HEAD still engages, within
5e-06 of the CPU's frame at 96 x 72 (3.4e-05 in a glossy highlight at the
tests' 64 x 48): Mix of two Diffuse, of two Glossy, of Metallic and
Glossy, of Specular and Diffuse, of two masters, of a master and a Diffuse,
nested; Add of two masters; Mix at Fac 0 and at Fac 1; the Max Blend, Double
Sided, Top/Bottom and Composite Mix layers over Diffuse leaves or masters; a
lone node under a Max Blend or Shellac with the other side empty. A
Principled leaf joins them where it is the diffuse lobe at full weight: Mix
(Principled, Diffuse) 1.1e-06, Mix (Principled, Principled) 2.7e-06, Mix
(master, Principled) 2.9e-06, Max Blend (Principled, Principled) 2.7e-06.

An empty side of Blender's own Mix or Add Shader never drew: the emitter
tripped over the bare socket and the frame fell back with a Python error for
a reason (`float() argument must be ... not 'NoneType'`). Over a Blender BSDF
it has a name now; over master shaders alone it falls back as it did. (Since
R256 it shades on the driver there.)

**Found and not changed.** A Max Composite with an EMPTY BASE draws another
picture on Device: GPU with master shaders alone: two Mix layers of Halcyon
Shaders at Amount 0.5 are 0.361 from the CPU's frame (they agree at Amount
1), and one Add layer at Amount 0.5 is 1.204 from it -- the CPU normalises a
lone under-weight master to full strength, the chain scales it. That is the
Composite emitter's own arithmetic for a missing Base, outside this round's
rule (which acts only where a Blender BSDF is among the leaves), and it wants
its own fix and its own tests.

**It has them: R256**, `docs-dev/r256/empty-side.md` and
`tests/test_r256_empty_side.py`. Where a blend of master shaders has an empty
side the emitters write the CPU's own arithmetic over the lobes, and a weight
that can reach zero from pixel to pixel is refused by name.

## Neutrality

- **34 of 34 parked viewport frames are the same bits on HEAD and on this
  tree**: S1 and S2 as drafts and refines from 80 x 45 to 1280 x 720, and S2
  with identity matrices, ray-traced shadows, no shadows, back-face culling
  with a 16-bit depth buffer, the PlayStation dials, the A-buffer, 400
  objects and 8 lamps.
- Five looks x six switches, each economy off and on: the same frame
  (`test_o1`). The reject's dropped triangles draw nothing at five sizes
  (`test_o2`); the tap sweep is the tap loop (`test_o6`).
- A recorded refine is the unrecorded refine, bit for bit, and every door
  the record wraps is put back (`test_a1`).
- With Real-Time Navigation off, or on the CPU device, a moving view takes
  the draft road as before; the frame at rest is the same either way.
- Section 5 changes Device: GPU frames for the two kinds of material it
  names and no other: the rule returns before it looks at a graph whose
  Surface is one shader node, or whose leaves are master shaders alone
  (`test_q3`), and every blend that agreed with the CPU on HEAD still
  engages (`test_q2`).

## Pins changed

Three checks of `tests/test_r253_review.py`, all for the reason section 5b
gives. They called the frame probe on Mix Shader (Diffuse, Glossy) by a mask,
on Mix Shader (Diffuse, Glossy) at 0.5 and on Mix Shader (Halcyon Shader,
Glossy) at 0.5, and pinned what it BAKED (diffuse level 0 and ambient 0;
ambient 0.5) -- for passes whose picture was 0.36 to 0.45 from the CPU's.
The probe refuses those three by name now, and the checks say so; what each
was there to hold is still held on a graph that qualifies (a Glossy BSDF
alone bakes diffuse level 0 and ambient 0; a Principled BSDF at Metallic 0.5
bakes ambient 0.5).

`tests/test_render.py` gains one row (the new setting's proof in
`test_every_setting_does_what_it_says`); `tests/fakedevice.py` gains the
geometry door (`compile_mesh`, `mesh_batch`, `draw_mesh`, with
`mesh_refuse` and `mesh_quirk` hooks for a driver that refuses or draws
upside down).

`tests/test_r255_realtime.py`: 49 tests, 514 checks, sections A to O (the
record, the geometry door, the replay, refusals, the trial, the audit, the
viewport, lifetime, the loop, per-object bounds, the switch, the shaders, a
moving camera, verdicts, the CPU road). `tests/test_r255_principled.py`: 7
tests, 140 checks, sections P to R (the Principled BSDF and its fences, the
blends that refuse and the ones that still engage, a Principled scene on the
real-time road). Both registered in `tests/run_all.py`. The full suite on
this tree: the count and the result are in the CHANGELOG entry.

## Not proven, and what is left

- **No driver has drawn any of section 2.** What the first real card can
  still say, each of which the trial or the valve is there to catch: the
  driver's fill rule against the CPU's on shared edges; the precision left
  in a `gl_FragDepth` that is halved so that a surface past the far plane
  still beats the clear; the near clip by `min(c.z, c.w)`; whether
  `depth_write: ANY` and `no_perspective` are honoured by every backend
  (OpenGL, Vulkan, Metal); what forty full-screen passes cost at 1920 x 1080
  on a given card; whether a zero-delay timer really runs before the redraw
  it is meant to feed (if not, the picture is one redraw late, not wrong);
  and a snapped vertex on a triangle that crosses the near plane (the
  hardware clips after the snap, the CPU snaps after the clip).
- **What was checked without a driver.** The three bodies that only a real
  Blender runs -- `device._compile_mesh_miss`, `mesh_batch`'s build and
  `_draw_mesh_impl`; the fake device swaps all three doors whole -- were
  read call by call against Blender's own source for the `gpu` module
  (`source/blender/python/gpu/gpu_py_shader_create_info.cc`,
  `gpu_py_offscreen.cc`, `gpu_py_state.cc`, `gpu_py_framebuffer.cc` on
  `main`): `GPUStageInterfaceInfo(name)` and its `smooth`, `flat` and
  `no_perspective(type, name)`; `vertex_in(slot, type, name)` with `VEC3`
  and `VEC2`; `depth_write` and its `ANY`; `depth_test_set('LESS')`,
  `depth_mask_set` / `depth_mask_get`, `face_culling_set`,
  `front_facing_set(invert)` (true makes clockwise the front, which is what
  `front_cw` passes); `GPUFrameBuffer.clear(*, color, depth)` by keyword, on
  a bound framebuffer; and that a Python `GPUOffScreen` is created with a
  depth buffer, in `RGBA32F` where asked. Names, argument order and accepted
  values agree, and `test_l5` holds the three bodies to them: a stand-in
  `gpu` module that takes only what those files take, under which each of
  the four programs compiles, batches and draws, the clear runs with the
  depth mask open, and the depth test, the culling, the winding and the mask
  are put back -- after a draw that fails too. `gpu_extras`'
  `batch_for_shader` was not among the files read: the door calls it as the
  full-screen door always has (a primitive word, per-vertex rows by
  attribute name), with `TRIS` and float32 blocks, and with lists where a
  build refuses the blocks. That is a reading, not a run: it rules out a
  call Blender would refuse, not a driver that draws differently.
- **A Principled material outside its fences keeps a frame off the GPU.** A
  normal map, an alpha (cut-out leaves and hair cards), an emission, a
  metallic or roughness texture: each still shades on the CPU, and one such
  material takes the whole frame with it, so real-time navigation cannot arm
  for that scene until the material is converted. In the order they would
  pay: the normal chain of a non-master node, the alpha's punch-through road
  (`core/scene.clip_socket` already knows the node's Alpha socket), a second
  per-pixel chain for the highlight, the emission beside the other lobes.
- **The Principled emitter has run on the simulator only**, like the rest of
  this round. It emits one socket's chain into a pass that master shaders and
  the Specular BSDF already ride on drivers, which is the reason to expect
  no surprise and not a proof of none.
- **A Max Composite with an empty Base** draws another picture on Device: GPU
  with master shaders alone (5b, "Found and not changed"). Fixed in R256
  (`docs-dev/r256/empty-side.md`).
- **The CPU road does not reach real time at full size.** A 1920 x 1080
  refine is 2.6 to 4.4 s after this round, and what remains is per pixel in
  NumPy. On the CPU device the gain of this round is the fixed cost: a busy
  scene's drafts at about 5 a second where they were at 1.4.
- **The PlayStation presets need more than the near clip.** With
  whole-triangle rejection drawn by the hardware, PS2, RENDERWARE_PS2 and
  GTA_PS2 would next refuse on their framebuffer format, PSX and PSX_HIRES
  on the ordering table's size limit.
- **Vertex-rate, face-rate and Painter's presets arm on small scenes only.**
  Their per-frame CPU part (corner light, polygon order) passes the 25 ms
  budget at 15,600 and 246,000 triangles; the kit refuses by name with the
  triangle count.
- **Navigation, not editing.** Any edit, a frame change or a settings change
  drops the kit; the next refine at rest arms a new one. Dragging an object
  or playing an animation is drawn by the standard road.
- **One slice per redraw.** A motion frame is drawn for the newest view when
  the slice runs; the hardware's own time holds the interface for that long,
  which is what the 200 ms valve watches.

## Files

`gpu/realtime.py` (new), `gpu/device.py` (the frame record, the geometry
door, `retire_target`), `gpu/shade.py` (`plan_frame(hit_only=)`, the notes
and the mark, `VLIGHT_KEEP_BYTES`, the probe's call of the route rule),
`gpu/emit.py` (`e_bsdf_principled`), `gpu/material.py` (`lobe_route_block`,
`SHADER_COMPOSITORS`), `gpu/chain.py` (one note), `preview.py`
(the slice, arming, the poll, the guard, the scrub, `blit_rect`), `engine.py`
(`_classify_updates(parked)`, the blit), `export.py` (`_camera_bound`,
`object_is_camera`), `core/render.py` (`view_setup`, `_object_bounds`, the
texture cache, the per-object tables, the raster mark), `core/raster.py`,
`core/mathx.py`, `core/lights.py`, `core/softmap.py` (section 4),
`core/settings.py`, `core/signal_era.py`, `presets/library.py`,
`properties.py`, `ui.py` (the setting and its line),
`tests/test_r255_realtime.py` and `tests/test_r255_principled.py` (new),
`tests/fakedevice.py`, `tests/test_render.py`, `tests/test_r253_review.py`
(the three pins above), `tests/run_all.py`, this file.
