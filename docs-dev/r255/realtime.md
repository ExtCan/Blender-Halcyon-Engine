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

On Device: CPU no picture changes, at F12 or in the viewport, but for one
kind of material (section 6d, written last): a blend that holds a master
shader at zero weight, which was not the picture of the node it keeps. On
Device: GPU the pictures at F12 and at rest change for two kinds of
material and no other (section 5): a Principled BSDF inside its fences
shades on the card where its frame shaded on the CPU, and a blend of shader
nodes the pass's one colour chain cannot carry shades on the CPU where it
engaged and drew a different picture. Three checks of an older test pinned
the probe's bake for two such blends; they are listed under "Pins changed".
Section 6c, written after the two readings, adds a third kind: a material
in which a linked socket feeds a field the pass bakes shades on the CPU.
And the materials of 6d follow the CPU device on the card.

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
    to the frame's z-buffer steps by `raster.quantize_depth`'s own statement
    (`roundEven`) and scaled by a power of two that keeps the scene's
    farthest corner under the cleared depth (`realtime.depth_scale`; a half,
    unless an orthographic view reaches past twice its far distance);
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
- a render region or Camera Frame Only (never recorded: the viewport says
  it by `realtime.said_region` and keeps whatever kit it has for when the
  region goes), the Overdraw pass;
- Near Clip: Reject, the ordering table's polygon size limit, jittered sample
  positions, N64 coverage anti-aliasing, the backdrop depth clear, every
  depth encoding but the linear one, affine subdivision;
- a cel field (the cel shaders' screen shadow and depth rim are computed on
  the CPU from each frame's G-buffer), an ink outline, a wireframe;
- BI subsurface scattering (its scatter tree is built on the CPU from each
  frame's own camera), a RAISED near-clip margin (`clip_near_epsilon` above
  its default: the hardware clips at the near plane itself; a lowered one
  only moves the CPU's plane toward the hardware's);
- texture filtering by the CPU footprint field, CPU-decided texture LOD, the
  REYES sample field, a bump height evaluated on the CPU;
- any post stage that runs on the CPU and shapes the look, wherever it
  stands in the chain (the error-diffusion dithers, interlace, JPEG, lens
  distortion, a signal stage the chain itself sends to the CPU -- a
  composite signal with dot crawl; a plain composite runs on the driver and
  arms);
- GPU Shading switched off by its stage toggle;
- **a frame that did not shade on the GPU at all**, with the planner's own
  reason appended: one material the frame pass cannot shade sends the whole
  frame to CPU shading (`'<name>': no GLSL emitter for a Principled BSDF with
  a linked Roughness`). Until this round the common one was any Principled
  BSDF at all; section 5 is about that. `Convert to Halcyon Shader` and
  `Convert to Anime / Cartoon / Game` turn a refused material into one that
  shades there.

Two refusals are about ONE VIEW, not about the frame's structure:

- **a material with no GPU pass inside the view.** A material the frame pass
  cannot shade that was out of sight when the frame was planned is left
  unplanned, and the refine keeps its GPU. The kit keeps a box around each
  such material (`Kit.unplanned`); a motion frame whose view volume holds
  one of the boxes is handed back to the standard road with the planner's
  own reason, and a refine that already has one inside its view (hidden
  behind something) arms nothing;
- **a material out of view whose pass the hardware does not take.** A
  recorded refine draws the pass of every planned material; when one of the
  hidden ones refuses (a compile error of one driver), the frame is drawn
  once more with the passes on screen, keeps its GPU, and no kit is built
  from it (`gpu/shade.shade_frame`, the record's `hidden_refused`).

A third is a view with nothing in it: no pixel shows a surface, nothing was
shaded, and nothing is proven or remembered.

Five additive glare stages are LEFT OUT of a motion frame instead, and said
once, each by its name: light shafts, glow, the star filter, lens flare,
lamp flares. The refine brings them back. (`SKIPPABLE` lists depth of field
as well, which no viewport frame can name: the viewport's post call passes
no depth plane, so the rendered viewport draws no depth of field at rest or
moving, on either device, and did not before this round.)

A refusal that is about the scene state itself -- its settings and its
materials: see-through surfaces, Screen Door, a transparent film, Near Clip:
Reject, the ordering table's limit, jittered samples, N64 coverage, a raised
near-clip margin, subsurface scattering, fog from the backdrop, GPU Shading
off -- is a STANDING one (`realtime._Standing`). A recorded refine draws
the pass of every planned material, so the viewport stops recording such a
state's refines until the scene or a setting changes (`Viewport._rt_stand`)
and the panel keeps the reason. Everything a view or a turn can change (the
depth encoding falls back under an orthographic view, the adaptive palette
arms from its second frame, a material comes into sight) is asked again at
every rest.

On the demo scene 57 of the 121 presets arm -- DEFAULT, DREAMCAST, SATURN,
PSP, SNES, DOOM, QUAKE_SW, NAOMI and WIN95 among them (45 at the first
refine, the twelve adaptive-palette presets from their second). Refused by
name: the painted-line cel presets, FLOYD dither, the PlayStation family
(PS2, PSX, PSX_HIRES, RENDERWARE_PS2, GTA_PS2: Near Clip: Reject), the depth
encodings (GAMECUBE / WII, XBOX, VOODOO), N64 coverage, RENDERMAN. The suite
holds fifteen looks to the standard road's picture at a moved camera and
again from the far side of the scene, bit for bit in the simulator
(`test_c1`), and twenty-eight refusals to the words the panel shows
(`test_d1`).

### 2b. What a failure is a verdict ON

A first-use trial that ends the road for the session at the first surprise
would have switched it off for everybody on the first unusual frame. Each
failure is remembered for what it is about (`realtime.trial`, `_calibrate`,
`refuse`; `device._STATE['realtime']`):

| what happened | remembered for | until |
| --- | --- | --- |
| the driver refuses to compile the geometry pass or the present pass, or the geometry pass fails as it draws | the session | Blender restarts or the driver resets |
| the hardware G-buffer agrees under no orientation | this frame structure; the session after three different structures while none has ever agreed | as above |
| the frame cannot be prepared (an exception before the driver is asked) | this frame structure | as above |
| under 5 % of the frame shows geometry and no orientation is known yet | nothing: the next refine asks again | -- |
| the main thread did not pick the trial, the batch or an audit up in time (`MarshalTimeout`: a save, an undo, a modal operator held it) | nothing: the kit is not kept and the next refine asks again | -- |
| the refine that follows a move was refused by the GPU, or is a frame no kit is built from | nothing: the kit is released by that reason | -- |
| the replayed picture differs from the refine | this frame structure | as above |
| a motion frame needs more than 25 ms of CPU work (Painter's polygon order; the corner light of vertex- and face-rate materials, relit for each camera), or the triangle batch cannot be built | this structure at this triangle count: a lighter scene tries again | as above |
| three motion frames in a row hold the interface for more than 200 ms | this structure at this pixel count: a smaller region or a larger Preview Scale arms again | as above |
| an audit at rest disagrees | this frame structure | as above |

The orientation (winding and Y direction) is found once, by trying four
candidates against the CPU's G-buffer; a frame that can tell them apart
corrects a guess made on one that could not. What the corner light of
vertex- and face-rate materials costs a moving frame is measured at arming,
one relight a material by the function the full frame calls; the measure
stops the moment it passes the 25 ms budget, and at 600 ms altogether.

### 2c. Lifetime

Nothing the screen may still show is destroyed on a readback's clock
(`device.retire_target`, `bury_screen`): a kit's targets return to the pool
or wait out the screen clock, leaving rendered view retires the kit and the
motion target, a driver reset ends every kit. Another viewport's worker that
finds the pipeline held by a slice waits it out (`RT_SLICE_WAIT`, 0.5 s)
instead of rendering that frame on the CPU. The picture and the rect it is
blitted to are read under one lock (`Viewport.blit_rect`). What a motion
frame uploads for itself (Painter's polygon order, a per-frame atlas, the
corner light) is held until the frame's readback returns, and parks on the
screen clock when the frame stops before one.

## 3. The loop around the frame (both devices)

- **The redraw poll keeps two paces.** 30 ms while the viewport is idle, 2
  ms while a worker renders or a flag is up (`preview.poll_interval`): a
  finished frame is on screen within a pass of Blender's main loop instead
  of up to 30 ms later.
- **The black guard measures sooner.** The channel maximum is taken slice
  against slice instead of through a reduction over the 3-long channel axis,
  a band of 48 rows at a time through one reused buffer, and the flags are
  counted in integers: the same bits at every size (the fraction and every
  tile), min / median 43.6 / 47.5 -> 1.2 / 1.5 ms at 1280 x 720, 97.8 /
  113.1 -> 3.1 / 3.2 at 1920 x 1080, 393 / 414 -> 29 / 30 at 3840 x 2160.
  Every pixel is still read (section 6 says why a sampled measure did not
  stay).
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
  handler passes no export and keeps its rule. A scene with hair is not
  camera-free (every strand is exported as a ribbon turned to the scene
  camera) and keeps the export. And an update that exports nothing still
  moves the parked CLOCK when the frame stepped
  (`export.export_clock_into`: a shallow copy under a new scene version).

## 4. The CPU road's fixed cost (both devices; all of the CPU device)

Each economy is the statement it replaces, bit for bit. Six sit behind a
module switch a test turns off and on over five looks (`test_o1`: the
empty-box reject, the factored sweep, the corner columns, the three-term
fetch, the column sums, the shadow taps). The caches -- per-object bounds,
the mesh box, the textures -- have no switch and are held to the old
statements by tests of their own (`test_j1`, `test_o4`, `test_o3`,
`test_o8`). Two only stop computing what nothing read (the clip positions
alone, the per-object tables once per job): the statement that remains is
the one that was there.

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
  most recently used stay. A scene of 40 images prepares each once. (As it
  stands after sections 6 and 6b: each entry is tied to the array it was
  made from, a newer array of an image supersedes the older entries, and
  the conversions run outside the cache's lock, behind a mark per image
  that only a render needing that image waits for.)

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
construction while every socket is linked (their weights then total one or
more, and the CPU's un-normalised sum is the chain term for term; an empty
socket is the end of this section). With one of Blender's own BSDF nodes
among the leaves they agree only when the blend weighs its sides to a total
of one and every such leaf is the slot's lobe at its full weight.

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
An amount HELD at an end is no blend and is the one side it keeps (5c). One
leaf at the end of a chain of Max compounds with a single linked side each
is the single shader node at one constant weight.

Every row of the table above is now the CPU's frame bit for bit, with the
blend and the node named. The blends `test_q2` lists still engage, within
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
a reason (`float() argument must be ... not 'NoneType'`). It has a name now,
over a Blender BSDF and over master shaders alike, whatever the Fac holds:
the emitter writes both sides, so a Fac held at the end that keeps the
linked side is no exception (a Value node at 0 had brought the Python error
back for a round).

**Master shaders under an empty socket** (`_lobe_empty_block`; found by the
reading of the fixes, section 6b, all of it older than this release). The
CPU gives an empty side its share of the weight and NORMALISES what is left
-- a total below one is weighed back to full strength -- or scales the
colour by a total above one; the Max emitters hand a lone linked side
through as it stands and blend the rest as if the empty side took nothing.
Engaged on 1.92.0, on HEAD and on the tree with the first fixes (64 x 48,
the Ball's 152 pixels):

| master shaders alone | apart |
| --- | --- |
| Max Shellac (Base empty, a Halcyon Shader) at Color Blend 1.5 | 1.082 on every pixel (2.165 at 2.0; exact up to 1.0) |
| Max Composite, one Add layer at Amount 0.5 over an empty Base | 1.082 (exact at 1.0 and above) |
| Max Composite, two Mix layers at Amount 0.5 over an empty Base (96 x 72) | 0.361 |
| Add Shader (Max Blend at Mix Amount 1 (red, empty), blue) | 2.046 |
| Mix Shader at 0.5 of the same two | 0.962 |
| Max Blend at 0.5 (Max Shellac at 0.5 (red, blue), empty) | 0.720 |
| Max Composite (a master, an Add layer by Backfacing of Max Blend at 0.4 (a master, empty)) | 0.818 |
| Mix by a mask on 11 pixels (blue, Max Blend at Mix Amount 1 (red, empty)) | 1.981 on those 11 (refused only by the sample with the mask on 81) |
| the same tree from an older plan (96 x 72) | 2.822 on 176 pixels |
| Max Top/Bottom, Blend 0.4, over two Max Blends with an empty side each | 0.202 (1.028 with the mixing curve on) |

The rule, for a tree of master shaders alone: ONE shader node at the end of
a chain of compounds with one linked side each is that node at full
strength on both roads, unless a compound on the way scales it -- a Max
Shellac's empty Base above Color Blend 1, a Max Composite's lone Add layer
off Amount 1 (above 1 the two roads agreed while the node stood alone; it
is refused with the rest, because the rule does not follow a scale through
a chain: under a Max Blend the same layer at Amount 2 was 2.046 apart), a
Mix or Add Shader (whose emitter cannot write a bare side) -- and beside
OTHER shader nodes an empty side is refused whatever it holds. An empty
Shellac socket on a linked Base is not an empty side at
all: its weight is Color Blend, not a share, and the node is its Base
whatever Color Blend holds. Every row above is the CPU's frame bit for bit
now, by name; a lone node under a Max Blend at any amount, under a
Shellac's empty Base up to Color Blend 1, under a Composite's one Mix layer
or its one Add layer at exactly 1, and two levels of those, still engage
within 6.2e-06 (`test_q10`).

### 5c. Weights per pixel, amounts at an end, the decal's alpha

What section 6's reading found in 5a and 5b, as the rule now stands
(`gpu/material._shader_sides`, `_lobe_weight_block`, `_lobe_mismatch`,
`_held_constant`; `tests/test_r255_principled.py` p4, q4 to q11).

**The pass bakes every field but one colour, from sixteen fragments.** That
was the stated reason the Principled emitter refuses a linked Roughness
from its sockets. A blend weighed PER PIXEL is the same thing one level up:
two nodes that differ in Roughness under a mask are a Roughness per pixel.
The rule asked the leaves for their node type, Metallic and Transmission
only, so the probe's sample was the one guard, and the plan cache (no
camera in its signature) then served that bake to every later view:

| material, on the tree section 6 read | outcome |
| --- | --- |
| Mix by a mask on 11 of 152 pixels (Principled Specular 0, Principled Specular 1 Roughness 1) | engaged, 1.917 apart on 6 pixels |
| the same mask on 30 and on 81 pixels | refused by the probe (`specular_level varies across the frame`) |
| a mask on the +x half; a frame from -x, then the default camera | the second from the first one's plan: 2.241 on 117 pixels (alone it refuses) |
| the same two frames, two Halcyon Shaders | 2.223 on 117 pixels, also on 1.92.0 |
| Max Top/Bottom (Top = Principled, Bottom empty), Position 0.2 | engaged, 0.439 on 7 pixels: the node painted over the empty side |
| the same material at Position 0.5, 96 x 72: a frame from above, then the default camera | 1.479 on 102 pixels (0.626 on 18 at Position 0.2) |

A compositor weighs per pixel when its factor is linked to anything but a
Value node (Mix Shader Fac, Max Blend Mix Amount, Max Shellac Color Blend, a
live Max Composite layer's Amount), and always for a Max Top/Bottom (the
normal) and a Max Double Sided (the facing). Under each such compositor:

- no side may be empty (an empty side's share is a per-pixel LEVEL);
- every shader node, through Reroutes and inner compositors, must hand on
  the same lobes as the first but for the slot's colour: the same kinds in
  the same order, equal weights, equal parameters, compared on the nodes'
  own closures in the evaluator's cache. The colour of the slot's lobe is
  free (the chain carries it); so is what `closure_to_surface` never blends
  by weight -- a master's model, extras and normal (the heaviest lobe of the
  material's vote), a plain lobe's model, metallic, anisotropy, rotation,
  normal and IOR (the last of its kind): `UNBLENDED_MASTER`,
  `UNBLENDED_PLAIN`.

**A plan is valid for one vote.** What `closure_to_surface` names by the
heaviest master lobe, it names by a vote over the material's own surface
(`ShadeJob.lobe_rank`: up to 64 triangle centroids, by area) read through
the frame's own context -- its camera. That is one answer per material per
frame, and "a function of the scene alone" only where the weights do not
read the eye. A Max Double Sided weighs by `dot(Ng, -I)`; a factor may read
Layer Weight, Fresnel, Incoming, camera or window coordinates. There the
heavier side changes with the camera while `plan_frame` kept the model of
the frame that made the plan: Max Double Sided (Halcyon Phong, Halcyon
Toon) on the demo floor, planned from below and seen from above, 1.058
apart on all 2,671 pixels of it; on the Box, from straight above and then
along its diagonal, 1.449 on 942; a Mix by Layer Weight over the same pair
1.033 and 1.880 (on 1.92.0 too, with each view right alone). The rule's
first form had listed the model as free under every per-pixel weight; its
second refused such a material by name wherever the weight could read the
eye, which was right and took the whole frame to the CPU. What stands is
the third: what the vote names is part of what a cached plan is valid for.
`_plan_sig` holds `_vote_sig(job)` -- for each material
`material.lobe_vote_gate` names, the order of its master lobes by weight
(heaviest first, ties in closure order as the CPU's `max` takes them) and
whether a plain glossy side outvotes them; `None` for every other. A view
that votes otherwise is another plan, probed again, and both fit the cache
of eight. The real-time road asks the cache with `hit_only` at every moving
frame, so a move across a flip is handed back by name ("the frame plan is
gone"), the kit is kept for the views it was made for, and the refine at
rest on the other side arms a kit of its own (`test_r2`).

The gate is three conditions, each read from the node table: two or more
master nodes; a node that may weigh shader sides per pixel (a linked
factor, a Top/Bottom, a Double Sided, and any node nobody listed that takes
a shader in -- whether a factor reads the eye is not asked); and masters
that are not all the SAME PICKS. Two nodes of one type whose picks are
built from its properties alone (`SAME_PICKS_NODES`: the Halcyon, Cartoon
and the two Max nodes -- the Anime node bakes its extras from what is
linked to it), with equal properties and no linked Normal, name the same
model and Faceted flag whichever is the heavier: a red and a blue Phong
side under a Max Double Sided keep one plan for every view, and no vote is
read for them. A gated material costs one lobe vote a frame (0.9 ms on
this machine); over three materials that are not gated `_vote_sig` takes 7
to 45 microseconds beside a `_plan_sig` of 0.6 ms. A vote that cannot be
read (`lobe_rank` answers `None`: the CPU then votes batch by batch, which
no plan can follow) refuses the material by name. Plain lobes are not
touched by any of this: the last lobe of its kind wins, whatever anything
weighs.

**A blend is planned as the machine the CPU dispatches.** The model is not
only a formula: the CPU dispatches a material's shading RATE and its corner
COMBINE by `render.material_model`, the first master shader of the tree,
read without evaluating it (`_shade_all`, `combine.recombine`), while the
probe baked both from the closure's voted model. With the heavier master
second and the two models of another rate or combine, the pass was the
other machine: Mix at 0.8 of a Phong (first) and a Gouraud Halcyon Shader
0.769 apart on 146 pixels, a Flat (first) and a Phong one 1.100, a DS Decal
node and a PS1 node 0.616 on all 152, a DS Decal node and a Principled BSDF
0.946 (the first three on 1.92.0 too). `_probe_material` compares the two
and refuses by name; Phong with Toon and Lambert with Phong, one rate and
no combine, engage in either order (6.4e-06).

It applies to trees of master shaders alone too, which the rule used to
leave as they were. The refusal names the compositor, what differs and the
two nodes. Still on the card, within 6.4e-06 of the CPU's frame at the
tests' 64 x 48 (3.4e-05 for the glossy pair, in its highlight): a mask over
a red and a blue Principled, with an image on one, over two Halcyon
Shaders, over a Phong and a Toon one, over a Glossy and a Metallic BSDF, a
Top/Bottom of two Principled -- and from a second view, on the first
one's plan or, where the vote changed, on its own. One Halcyon Shader with the
mask on its own sockets carries Specular Level and Glossiness per pixel
(6e-07 to 1.9e-05) and is the way to keep such a look on the card.

**An amount held at an end is no blend.** `mix(a, b, 0)` is `a` and
`a + b * 0` is `a` on the driver, and the dropped side carries no weight on
the CPU. The rule knew that for a Mix Shader's unlinked Fac and nothing
else, and judged every Max compound by its structure whatever its amount:
28 of 450 random Principled-free trees that 1.92.0 drew within 3.4e-05
were refused. Held at an end now means unlinked, or fed by a Value node
through Reroutes (one number for the surface, by the node's type), for a
Mix Shader's Fac, a Max Blend's Mix Amount (the mixing curve off: with it
an amount of 0 is not a factor of 0), a Max Shellac's Color Blend at 0, a
Max Composite layer at Amount 0 and a Mix layer at Amount 1 (which is that
node's default). Fifteen of the 28 engage again, within 3.4e-05. The
thirteen that stay refused are linked factors that are constant in fact
and not by type, a Max Top/Bottom or Double Sided over nodes that differ
or with an empty side (right before only from views that show one side),
leaves of different kinds carrying one colour, one node on both sides
beside an empty side, and three whose held amount keeps an EMPTY socket
beside other nodes.

**The decal combines read the surface's alpha.** `DS_DECAL`, `DECAL_ALPHA`
and `N64_BLENDRGBA` take an alpha per pixel. On the CPU it is the albedo
pass's fourth channel, the surface's opacity after `_alpha_law`; the frame
pass handed them the colour chain's `.a`. A Principled whose Base Color is
an image with alpha 0.25 on its dark squares was 0.619 / 0.639 / 0.635 from
the CPU's frame on 73 pixels, a plain Base Color at alpha 0.3 0.556 on all
152; a Halcyon Shader the same, on 1.92.0 too; under Screen Door a Halcyon
Shader at Opacity 0.5 0.905, and an opaque one under the N64 noise pattern
0.857 on 12 pixels. In an opaque corner-rate pass the law answers 1.0 at
every pixel the pass shades, so the combine is handed 1.0; under Screen
Door it is handed the stipple's own bit, which the pass now computes before
the combine (`_stipple_alpha_lines`) and only writes at its tail. All of
those rows read 0.000 now, in four transparency modes and three stipple
patterns. Since the combine reads that bit, three older differences between
the pass's Screen Door chain and the CPU's corner-road alpha were closed
with it: a Clip+Blend material's alpha under the threshold is kept and
stippled (`cb_else`, as the layer branch has it: the CPU kept 69 pixels of
the Ball at Opacity 0.4, the driver none, at every rate); a corner-rate
pass applies no Alpha Threshold (the CPU's albedo pass has none; 50 pixels
at Opacity 0.3 under a threshold of 0.5); and the Model 3 node's alpha
levels (`alpha_steps`), which the albedo pass applies before the law and
nothing in `gpu/` reads, refuse by name under Screen Door below Opacity 1
(10 pixels at Opacity 0.26).

**A REYES Shading Rate at the corner rates.** With `shading_rate_area`
above 0 every opaque pass spliced `f = hal_reyes_snap(f)`, corner-rate
passes included; the CPU snaps the barycentrics on its pixel-rate road
alone (`_shade_interpolated` gets them as they are). Override Gouraud at
rate 4: 1.627 apart on 1,854 pixels; PS1 0.839 on 1,506; the Face rate
1.103 on 591, on 1.92.0 too. The splice is the pixel-rate pass's now.

**A compound with nothing wired into it** (a Max Blend, Shellac, Double
Sided, Top/Bottom or Composite just added) engaged and drew black where the
CPU draws the material's fallback surface, 1.924 apart on every pixel, on
1.92.0 as well. The probe asks the route rule for an EMPTY closure too, and
it answers by name.

Random trees, the driver road against the CPU device (the reviewers'
generator: 700 trees at default settings with seed 11, 700 at mixed
settings with seed 12 and 700 with seed 31): 739 engage within 1e-4 of the
CPU's frame, 1,361 are refused with the CPU's frame bit for bit, 0 engage
apart, 0 errors. On the tree section 6 read, 49 of the first 1,400 engaged
apart (up to 2.4); with the weight rule and the decal alpha alone, 41 still
did, every one a compound with nothing wired into it.

## 6. What a second reading found

The round was read again before it was called done: nine reviewers, one part
of the commit each (the kit, the device layer, the viewport loop, the
camera-move rule, the CPU economies, the GPU materials, the tests, the
documents, every call into Blender), each asked to SHOW a defect with a
script, and five more set to refute what they reported. Nothing was refuted.
What follows is what they showed, each fixed, each with the test that fails
on the tree they read (`tests/test_r255_realtime.py` section S and the rows
added to C, D, G, H, I, L, M, N and O).

**The kit (section 2).**

- **A material with no pass was drawn black.** A material the frame pass
  cannot shade, out of sight when the frame is planned, is left unplanned
  and the frame keeps its GPU; the replayed draw list had no pass for it,
  and its triangles were the cleared target's black (9.3 % of the frame in
  one run, 46.8 % in another), on every move, with the panel reading "on".
  The kit keeps a box around each such material; a view that could show one
  is handed back in the planner's words (`_box_in_view`), and a refine the
  GPU refused, by the frame's own mark on its record (`gpu_refused`),
  retires the kit (`_no_longer`).
- **The corner light was kept on the strength of one probe.** A vertex- or
  face-rate material's corner light was uploaded once when it came out the
  same at the resting camera and at one camera 0.37 rad away. Two-Sided
  Lighting turns a normal that faces away, and a highlight is zero from the
  dark side of its lobe: twenty of the twenty-five vertex- and face-rate
  presets that arm on the demo scene replayed the resting side's light from
  the far side (6.6 to 10.2 % of the frame), past both audits. Nothing in
  the tree can say that a material's light reads no eye, so none is kept:
  each is relit per frame by the function the full frame calls, about 2 ms a
  material plus 1.4 microseconds a triangle (5.5 ms on the demo scene, 21 ms
  at 15,374 triangles and 3 materials, 80 ms at 7,310 triangles and 40), and
  the 25 ms budget refuses by name past that. What would lift it is in "Not
  proven, and what is left".
- **BI subsurface scattering replayed the resting view's scatter tree**
  (1.4 to 9.7 % of the frame). Refused by name: rebuilding the tree is two
  CPU rasters and the shading of every covered pixel (43 ms at 80 x 60, 4.5 s
  at 1280 x 720).
- **Painter's polygon-order texture died before the frame's readback.** It
  was a local of the geometry pass, whose draw is only queued when it
  returns. It is held with the frame's other uploads until the read returns,
  parks on the screen clock when a frame stops before one, and the mesh door
  parks what it samples for every caller.
- **An orthographic view lost what lay past twice its far distance.** The
  depth was written halved, which reaches ndc z = 3: 167, 606 and 1,312 of
  the 1,616 covered pixels of the demo scene at Clip End 6, 4.5 and 3. The
  scale is the frame's own power of two (`depth_scale`), exact in a float
  depth buffer, and a half for every frame that was right before. The
  suite's stand-in now loses a fragment written at the cleared depth, as the
  hardware would.
- **The depth was rounded by `floor(x + 0.5)`**, a step off the CPU's
  round-half-to-even on four depths in ten at 24 bits. It is `roundEven`,
  `quantize_depth`'s own statement.
- **A raised `clip_near_epsilon` was dropped** (every pixel different at 1.0
  from a camera 0.45 from a wall). Refused by name; the default as Blender
  stores it (single precision) arms.
- **The triangle batch was keyed by a strided sum of its subset**, and so
  was the CPU road's G-buffer cache, which is older: hiding one small Alpha
  Clip piece and showing another kept both keys (15.1 % of a moving frame;
  693 of 4,800 pixels of a frame AT REST on Device: CPU). Both keys digest
  the subset.
- **A busy main thread was remembered as a verdict**: for the frame
  structure, or at the batch door for the session. A crossing that is not
  picked up in time now concludes nothing, anywhere in arming or auditing.
  A batch that cannot be built is a verdict on the scene's size, not on the
  session.
- **A hidden pass the driver refuses took the frame at rest off the GPU.**
  The frame is drawn once more with the passes on screen, the record says
  what no kit may be built from, and the plan is remembered so the next rest
  does not fail first.
- **Any render on another thread could overwrite the record's raster
  facts** (a material thumbnail, a second viewport shading on the CPU). The
  record listens to the thread that opened it.
- **A glare stage hid the CPU stages behind it.** The chain named a CPU
  stage only when it found the picture still on the driver, so Glow followed
  by an error-diffusion dither armed a kit whose moving frames had no display
  transform at all (3,921 of 4,800 pixels), and a second glare stage was
  left out unnamed. The chain lists every CPU stage it runs
  (`gpu/chain.Frame.cpu`).

**The loop (section 3).**

- **Coming back to the parked view left another view's hardware frame on
  screen** (2,113 of 4,800 pixels, at rest, until something else changed):
  a numpad view toggled away and back, a fly cancelled. `kick()` starts
  nothing on a view whose refine is parked, so the draw side decides which
  picture is this view's (`Viewport._parked_is_wanted`): a parked refine of
  the wanted view at this scene version always; any other parked frame of
  the wanted view unless the hardware frame is of this very view. Clearing
  the flag in `kick()` instead, the first fix tried, showed the parked view
  over the OTHER view inside the motion window.
- **The black guard's sampling read one phase of a periodic picture.** A
  1280 x 720 refine of the HERCULES preset measured 98 % black where its
  draft measured 44 %: every such refine was shaded again on the CPU, with
  the alarm line, and no kit was armed at that size. Every pixel is read
  again, in bands: as soon as the sampled measure at 1920 x 1080 and under,
  and exact.
- **Every hardware frame made the next refine a "very first GPU frame"**,
  so a view that is rightly black was shaded twice at every rest.
- **Hair ribbons kept facing where the camera had been** under the
  camera-move rule (519 of 30,000 pixels at rest, both devices), and **a
  frame step carried by a keyframed camera froze the scene clock** (Light
  Style, caustics, the time nodes; 1,913 of 19,200 pixels at rest). A scene
  with hair exports as before, also when the active camera is switched; the
  clock is re-parked on every update that exports nothing.
- **A render region was not said.** It is, in the panel and once on the
  console. Nor was GPU Shading switched off (it read as an empty view), and
  an ink outline was refused in a sampler's name.
- **A frame the road refuses for what its scene state is was recorded at
  every rest**, each hidden material's pass drawn for the same answer (six
  draws where the switch off drew four, on the smallest scene). Such a
  refusal is marked standing and the state is recorded once (section 2a).

**The CPU road (section 4).**

- **The empty-box reject chose the road a batch took.** It ran before the
  count that picks the loop or the sweep, and a dense mesh seen small was
  left under the loop's threshold: 540 of 4,800 pixels of a Painter's frame
  differed from 1.92.0's, and a decal lying on a floor in 112 of the 121
  presets. The count is taken before the reject.
- **A cached texture could be handed to another array at its address**,
  and two renders at once could lose a frame inside the cache. Each entry is
  tied to its array by a weak reference, a dead array's entry goes at once,
  and one render at a time is inside. The pixel cache keeps what fits in 768
  MB beyond 24 images, most recently read last, so a second export of a
  scene of 25 images or more reads nothing again. (Both as this reading
  left them; 6b has what the next one found in each: the lock is round the
  cache's dictionaries alone now, and the bound is applied between
  exports.)

**The materials (section 5).** Section 5c is the account: a blend weighed
per pixel engaged with one side's baked numbers and kept them for every
later view of the plan; a lone side under such a weight was painted over
the empty one; the decal combines read the colour chain's alpha; 28 of 450
exact blends were refused because only a Mix Shader's unlinked Fac counted
as held at an end. The fix's own fuzz then showed a fifth, older than the
round: a compound with nothing wired into it drew black.

**The tests.** Four checks could not fail and were rewritten (the far-plane
clamp and the depth rounding in `test_l1` / `test_l2`, the eviction clock in
`test_l5`, the camera mark in `test_m1`), each now failing the mutants the
reviewers used. Three of the four geometry programs were parsed by nothing:
the fake device hands both stages of every program to the GLSL front-end,
and `test_l6` runs them. `test_c1` compares from the far side of the scene
as well, and holds a look that binds the vertex screen table; `test_r1` and
`test_d3` compare to the bit; `device.reset()` is called (`test_h4`); the
wall-clock budgets of arming are out of the suite's way. `test_d1` held
eight refusals where the documents named over twenty, which is how two
names that keep no viewport frame on drafts stayed on the lists
(supersampling, which the viewport never does, and a plain composite signal,
which the driver runs): it holds twenty-six now, each by the words the panel
shows (twenty-eight after 6b).

## 6b. What reading the fixes found

The fixes of section 6 were read the same way before they were kept: nine
reviewers over the two fix commits (the kit, the device layer and the
shading plan, the viewport loop, the CPU road, the blend rule, the decal's
alpha, the tests twice, the documents), each asked to SHOW a defect with a
script. One more reader was set to refute the nineteen findings about
materials: it reproduced every one, refuted none as false, and called one
(the REYES snap) real but older than the fix and outside it. The second
readers for the other reviewers' findings did not run -- the session's
agents hit a usage limit -- so each of those findings was reproduced with
its reviewer's own script before it was fixed and again after; and the last
fixes of the CPU road (below) were written by one agent, whose own second
readers did not run either, and were read by this document's author alone.
That is less than section 6 had, and it is said here so that nobody takes
it for the same.

What they showed is below, each fixed, each with a test that fails without
its fix (`tests/test_r255_realtime.py` o10 to o12, s13 to s21 and l7 and
the rows added to d1, g2, i1, l6, n5, n7, o8, o9, s1 to s5, s8 and s9;
`tests/test_r255_principled.py` p4, q1, q4 to q11 and r2). Where a finding
was older than the release it says so.

**The kit.**

- **The box around a pass-less material refused too much.** It was taken
  over every triangle of the material, drawn or not: a part hidden by Alpha
  Clip at alpha 0, in no raster of either road, stopped the kit from arming
  ("a material with no GPU pass is inside the view") where HEAD armed and
  its moving frames were the standard road's to the pixel. The box is of the
  triangles the frame's raster draws (`_material_box(mesh, mi, subset)`).
- **... and too little.** Its margin was a tenth of the frame, and the
  vertex snap moves a vertex by up to half a grid step: at 80 x 60 with
  Snap Grid 13 a pass-less cube whose box corner projected just past the
  margin was snapped back inside, 6 pixels of black (16 at 81 x 60, grid
  16). The margin is per axis and counts the frame's own snap and lens
  shift in pixels (`_view_margin`).
- **A view the kit declines, met at an audit, was remembered for the
  session** as a verdict on the frame structure ("the replay failed"): the
  next rests, with the pass-less material out of view again, armed nothing.
  A declined view is this frame's business alone (`Kit.declined`,
  `_Declined`): the prior kit is released, the console says "this frame
  takes the standard road", and nothing is remembered.
- **An abandoned frame parked its uploads but not the sky pass's.** The
  sky's per-frame parameter texture was destroyed under the draws that
  sample it when a frame stopped before its readback. It parks with the
  rest (older than the fix; the fix had parked Painter's order texture and
  missed this one).
- **Coarse z-buffers.** `depth_scale` left 0.1 % under the cleared depth
  for a rounding that moves a depth by half a step: 3.3 % at 4 bits. An
  orthographic view at Z-Buffer Bits 4 wrote its farthest pixels AT the
  cleared depth (2 of 4,800 empty in the hardware G-buffer). The scale
  leaves room for half a step of the frame's own bit depth.

**The device layer.**

- **A busy main thread during one recorded refine was remembered as "a
  material out of view has no pass the hardware takes"**, for the scene,
  for the session: the retry after a hidden pass fails could not tell a
  driver's refusal from a crossing that was not picked up (a save, an undo,
  8 to 16 s). Only a refusal that begins with the driver's own words is
  remembered (`gpu/shade.shade_frame`); anything else marks the record
  `redrawn`, the frame says "the main thread was busy", and a kit that was
  armed stays.

**The loop.**

- **The fix for the parked view let a parked frame go by without an
  upload, and the parked texture was known by its ADDRESS.** `texture()`
  rebuilt its texture when `id(frame)` changed, sound for as long as every
  parked frame was uploaded before the next one parked. `kick()`'s re-show
  of the hardware frame ended that: a draft of another view, parked while
  the view was away, was never asked for; the frame behind the key was
  garbage, and the next refine could be allocated at its address. In 3 of
  67 such round trips the screen was handed the texture of a frame that no
  longer existed, at rest, until another frame parked (2,283 of 4,800
  pixels). The texture is tied to the frame itself by a weak reference
  (`_frame_ref`), which a recycled address cannot answer and which holds no
  frame alive: 67 round trips on the fixed tree, the upload skipped in
  every one, the address recycled in 4, a dead frame's texture in none.
- **At rest on the view the target holds, the screen kept another view's
  draft for as long as the refine took.** `kick()` said the hardware frame
  again only while moving; with a worker still busy inside the motion
  window the first kick that runs is the one at rest. It says it there too
  (older than the fix).
- **Chromatic Aberration alone was handed back as "'lens distortion' runs
  on the CPU".** One stage, two dials (`core/post`): it is named by the
  dial that is on, or by both.

**The CPU road (section 4).**

- **The texture lock was held through every conversion** -- the sRGB
  decode, the size clamp, the mips, DXT / CMPR / VQ. The first fix had put
  one lock round the whole of `prepare_textures` to keep two renders out of
  the cache's dictionaries; for as long as one render prepared cold
  textures every other render in the process stood at its own call, a
  material thumbnail of a scene with no image among them (which Blender
  joins on the main thread): six 1024-pixel images under the XBOX preset,
  a 128 x 128 thumbnail started 0.3 s in -- 260 ms on HEAD, 5.4 s on the
  first fix, 5.2 s of it that wait; 57.7 s of conversion under a VQ preset.
  The lock covers the dictionary work alone now (`_tex_claim`, `_tex_file`,
  `_tex_settle`). A render leaves a mark under each key it converts
  (`_TexFlight`) and a render that needs that very key waits for that mark
  and nothing else; a render converts everything it marked before it waits
  for anything, so nobody waited on is waiting; a mark comes down whichever
  way its conversion ends, and a waiter then converts for itself; nothing
  is waited on with the lock held. The thumbnail: 162 ms, 1 ms of it in its
  own call, done 4.2 s before the other render's preparation. Six renders
  at once for 20 s with failures injected into 205 of 9,143 conversions:
  1,718 preparations answered, no texture of the wrong array, nothing left
  waiting, no mark left standing (`test_o10`).
- **The punch-through memo did not know what its resolve reads** (older
  than the release; in the function the first fix rewrote). Its key held
  the triangles and the alpha chains by their nodes -- an image by its
  NAME -- so with a still camera a repainted alpha texture, a changed
  Alpha Threshold, a value changed inside a node group of the chain, a
  Texture Size Limit or an Object Info colour was served the previous
  cut-out: 3,273 and 1,572 of 19,200 pixels for the first two, at rest in
  the viewport and on a repeated F12, both devices. The key holds the
  global threshold, the prepared texture of every image the chains name
  (by address, tied to the object in the entry: `_clip_tied`), the dials
  every sample reads, the node groups' inner trees, and for a chain with
  an Object Info node or a Coded Shader the object table and the programs
  (`test_s19`).
- **Keys that read every few rows** (older). The first reading replaced
  three strided sums by digests; the same idiom stood in four more places.
  Device: GPU uploads an image, its mip atlas and its summed-area atlas
  under a sum of every 13th ROW: a stroke painted between the sampled rows
  kept the key, and every GPU frame drew the texels from before it (341 of
  4,800 pixels against the CPU device). The sky image's upload key and the
  Mode 7 map's key were two adlers of every 7th and 11th row (3,488 of
  4,800 pixels; the palettised map of both devices); the anime ramp bake
  was signed by rows 0 and 13 of a 16-row ramp (1,024 of 4,096 LUT
  texels, both devices); a light cookie on a lamp object that cannot hold
  its preparation key fell back on every 7th texel (2,882 of 4,800). Each
  key now ends in the exact digest of the pixels, taken ONCE per prepared
  texture and remembered on it (`mathx.held_digest`: about 0.3 ms a
  megabyte, so never per frame; the per-frame cost of the upload keys is
  what it was, 4 to 7 microseconds for a 64-pixel texture). The sampled
  sums stay beside it for an edit made in place (`test_s20`, `test_s21`).
- **Past its 768 MB the pixel cache served nothing** (the first fix's own
  bound). It evicted the least recently read image at every insert, and an
  export reads its images in the same order every time, so the image
  evicted was always the next one wanted: 49 images of 1024 pixels, or 13
  of 2048 among 25, were all read again on every export while the cache
  held 768 MB of them. Nothing leaves during an export now; the bound is
  applied where the next one begins (`compat.image_export_begins`), and
  what the export that just ended read stays whatever its size -- the
  exported scene holds those arrays itself. The same three scenes: every
  export after the first reads none (`test_o9`, which now has a real byte
  bound and a case where bytes and count disagree: two mutants that never
  evicted, or dropped everything, had passed it).
- **At the default texture settings a dead array's texture never died.**
  The prepared Texture IS the exported array there (no size limit, format,
  compression or decode), so the cache entry kept the array alive and the
  weak reference of the first fix never fell: 32 earlier frames of a movie
  texture, 2,048 MB for a 2048-pixel one, where 1.92.0 kept none. A newer
  array of the same image under the same settings supersedes the entries
  the frame in hand does not use (`test_o8`).
- **A Generated image made again was served as first read**, in every
  scene the cache now keeps (it had been true of scenes of 24 images or
  fewer all along): its type or colour changed frees and rebuilds the
  buffer, nothing is dirty and there is no file. The key holds what makes
  a Generated image, and the alpha mode (`test_o12`). Not shown here: that
  Blender leaves such an image clean; the stand-in behaves as Blender's
  source reads.
- **Two exports at once could drop an image from a scene.** The pixel
  cache's bookkeeping walked a dictionary another export was editing, the
  one `except` round the read and the bookkeeping turned that into `None`,
  and the exporter leaves an image without pixels out: 34 of 1,136
  overlapping cold exports in a stress run of the first fix (5 of 792 on
  HEAD). The bookkeeping is under a lock, never the read out of Blender,
  and pixels that were read are returned whatever the bookkeeping did
  (`test_o11`): 0 of 816.
- **Neutral, and not slower.** 363 frames (the 121 presets on three
  scenes) are the same bits as 1.92.0's on the final tree. A warm
  `prepare_textures` is 10 to 15 microseconds for 8 images and 45 for 40,
  as before; a warm `image_pixels` call 1.8 microseconds where it was 1.4;
  the memo's key 11 microseconds, as before.

**The materials (section 5).**

- **The vote follows the view.** Section 5c: what `closure_to_surface`
  names by the heaviest master lobe is one answer per material PER VIEW
  under a Max Double Sided or a factor that reads the eye, and the plan is
  made once. Max Double Sided (Phong, Toon) on the demo Box, planned from
  straight above and seen from the diagonal: 1.449 apart on 942 pixels; a
  Mix by Layer Weight over the same pair 1.033 and 1.880; on the floor from
  below then above 1.058 on 2,671. Older than the release; the rule's first
  form had named the model free under every per-pixel weight. What the
  vote names is part of what a cached plan is valid for now (`_vote_sig`),
  the material stays on the card, and a real-time move across the flip is
  handed back by name (`test_q8`, `test_r2`).
- **The CPU dispatches rate and combine by the FIRST master of the tree**
  and lights by the heaviest lobe; the probe baked all three from the
  heaviest. Mix at 0.7 of a Phong and a Gouraud Halcyon Shader: 0.723 on
  146 of the Ball's 152 pixels; with Flat 0.853 to 1.208; a Phong and a PS1
  one 1.403 on all 152 (5c has the node pairs). Older; refused by name.
- **Master shaders under an empty socket** (5b): 0.2 to 2.8 apart, older,
  refused by name where the two roads weigh differently.
- **Screen Door.** Three older differences between the pass's stipple and
  the CPU's corner-road alpha, found because the decal combines now read
  that bit: a Clip+Blend material under its threshold (the CPU kept 69
  pixels of the Ball, the driver none), an Alpha Threshold at the corner
  rates and under the console models (50 pixels), and the Model 3 node's
  alpha levels (10 pixels; refused by name). And a doubled declaration the
  fix's hoist could have left in a decal pass would have compiled on the
  simulator and on no driver: the pass's text is held, and compiled by the
  reference compiler where one is installed.
- **REYES Shading Rate at the corner rates** (5c): 0.76 to 1.63 apart on
  591 to 1,854 pixels, older; the snap is the pixel-rate pass's alone.
- **A Mix Shader with a bare socket and its Fac held at the end that keeps
  the linked side** fell back with a Python error text again (a Value node
  at 0), where HEAD named it. Both sockets must be linked for a held end.

**Tests that could not fail, and tests that failed at random.**

- Four statements the fix added to `gpu/realtime.py` could be taken out
  together with all 70 tests passing (half-built targets handed back; the
  far-plane margin of the box; a busy main thread at the trial's second
  measure; GPU Shading off as a standing refusal), and so could one of the
  two lines `core/post` gained to list its CPU stages (Glow in front of a
  film stage the driver refuses armed again, 1,533 of 4,800 pixels),
  `kick()`'s re-show of the hardware frame, and both resets of the black
  guard's flag (a guard that never compares again passed everything). Each
  has its row now, and each row fails its mutant.
- Of 98 mutants of the kit's and the loop's fixes, 20 survived their
  tests. The ones that could let a picture through have rows now: the box
  rule was held at its centre only (a kit that asked for the centre of the
  box drew 158 pixels of a pass-less material black at a frame edge:
  `test_s1`); the orthographic depth scale was drawn only where the
  resting camera's scale still fitted (kept from arming it lost every
  surface from three times the distance: `test_s9`); the clock was stepped
  by whole frames only (a subframe, or another frame rate, left it stale
  under a comparison of the frame number: `test_s8`); one standing refusal
  of eleven was tried, and the panel's line at an unrecorded rest was true
  without the call that says it (`test_s13`); "nothing left on the driver"
  asked about draws, which a build never makes, with three targets live
  (`test_n5`); Camera Frame Only, the other half of the region rule, was
  driven by nothing (`test_g2`). `test_n7` stood on a 50 ms sleep; its
  holder lets go when the worker has asked for the pipeline.
- **The suite's stand-in for the driver took texts no compiler takes.**
  `mesh_stage_programs` closed an unclosed `main` itself, and Halcyon's own
  GLSL front-end checks no types and no redeclared local: a vec2 assigned
  to a float, a float to an int, a write to a push constant compile there
  and compute the same numbers in NumPy. Seven defects of the geometry
  programs at once, four of them type errors, passed all 773 checks; on a
  card the program would not have compiled and real-time navigation would
  have been off for the session. The stand-in repairs nothing
  (`_main_body`); its door asks the Khronos reference compiler as well
  wherever one is on the machine (`mesh_frontend_error`); the four
  geometry programs and the present pass are held by a digest of the texts
  AS A COMPILER IS HANDED THEM, the interface's interpolation qualifiers
  included (hal_b declared flat, or the depth pair screen-linear, had
  changed nothing anything checked); the Painter's vertex tail is run
  under the scene's own projection with vertices past the far plane (under
  the identity it could lose its far clamp or its w); and the suite hands
  every pass text it generates to that compiler too (`test_l6`, `test_l7`,
  `test_p4`), with a note when none is installed.
- `test_s2` tagged textures by the length of a dictionary keyed on
  `id()`: a recycled address gave two textures one tag, and the check
  failed in 4 of 30 repetitions on an untouched tree. It counts.
- Seventy-seven mutants of the blend rule and the decal's alpha were run
  against their tests, and thirty-five survived. Twenty-two of them let a
  wrong picture through or sent an exact one to the CPU unseen (every
  lobe's colour free: 1.53 apart; a blended master field in the free set:
  1.82; the Mix Shader's held ends swapped: 0.48 on every pixel; a free key
  dropped; the empty side a Max Blend keeps; a full Mix layer's resets; the
  stipple's cutoff and its clip law in a decal pass): `test_q11` and the
  rows added to `test_p4` fail every one, and `test_q11` checks that no
  field `closure_to_surface` blends by weight is in the free set at all.
  One of those rows was itself vacuous as first written (two nodes under
  one id) and was caught by its own mutant. Thirteen are left, and decide
  nothing a frame reaches: a master's two python extras, a normal bent
  outside the master's socket (the probe refuses it first), a plain lobe's
  IOR (glass is refused first), a Composite's `varies` reset, a Value node
  with no value and a Reroute fed by nothing (the exporter writes
  neither), a colour's alpha, and a ray-hit twin of a decal pass (there is
  none: a hit pass lights per pixel, and `test_p4` holds that refusal).
- `test_p4`'s "the surface's own alpha reaches the combine" compared all
  four channels, and the pass writes the stipple bit into alpha whatever
  the combine reads. It compares the colour.

**The documents.** Numbers that did not re-measure, corrected where they
stood: "28 of 450 random blends that 1.92.0 drew to the last bit" (none
was bit-identical; within 3.4e-05), the Top/Bottom two-view row of 5c (it
was Position 0.5 at 96 x 72, under a row about Position 0.2), six figures
of "still on the card" that matched at no frame size, "a compound with
nothing linked at all was right from some views" (it was black from every
view), the Alpha Threshold limit (it holds under the console models at the
Pixel rate too), and a count of random trees that 5c said was in the
CHANGELOG and was not.

**Random trees, again.** The reviewers' first generator (5c): 2,100 trees,
739 engage within 1e-4, 1,361 refused bit for bit, 0 apart. A second
generator was written for this reading (amounts held at an end through
Value nodes and Reroutes, Composite layers in every order, per-pixel
factors over nodes equal but for a colour or an unblended pick, each tree
drawn again from a second view on the first view's plan): 1,080 trees,
506 engage within 1e-4, 572 are refused bit for bit, and 2 engage ONE
8-bit step (0.0039) from the CPU's frame -- a blended colour that sits
exactly on a half step of the texel under Decal by texel alpha at the Face
rate, the same on 1.92.0 (`Mix` at 0.5 of two Diffuse BSDFs in k/10
colours; nothing with colours off the boundary), which is the two
devices rounding a tie their own way and is listed under "Not proven". On the tree this reading began with, seven engaged apart (five of
them master shaders under an empty socket, up to 2.8).

## 6c. The item left open: a shader node's own linked socket

Sections 5c and 6b read BLENDS from the node tree, and "Not proven" kept
this: a leaf's own linked socket was still the probe's. This section closes
it. One author, no second reader: what stands in for one is said under "How
it is held".

**What was open, on the tree as it stood** (7c8c313). The pass carries one
colour chain and bakes every other field as one number per material, from
sixteen probed fragments (`_probe_material`). Where a field is fed through
a shader node's own socket by something those fragments read as one value,
the frame engaged with that value, and `plan_frame`'s cache, which holds no
camera, served the bake to every later view. The demo scene, the graph on
the Ball; the mask is x > t by position, on 11 of the Ball's 152 pixels at
t = -0.5 (and on none of the sixteen the probe draws) and on 81 at -0.9.

One view, 64 x 48, the mask at -0.5. Every row ENGAGED:

| the mask on | from the CPU device's frame |
|---|---|
| a Specular BSDF's Specular colour (Roughness 1) | 0.126 on 4 pixels |
| a Glossy BSDF's Roughness | 1.726 on 6 |
| a Specular BSDF's Emissive Color | 1.000 on 11 |
| Mix at 0.5 of two Halcyon Shaders: one's Specular Level | 0.025 on 2 |
| ... its Glossiness | 0.007 on 4 |
| ... its Self-Illumination | 0.500 on 11 |
| ... its Diffuse Level | 0.596 on 7 |
| one Halcyon Shader's Ambient | 0.110 on 11 |
| ... its Rim Amount | 0.166 on 10 |
| a Diffuse BSDF's Roughness under Override Oren-Nayar | 0.488 on 7 |
| ... under the default model | 0.000 |

Two views, 96 x 72, the mask at -0.9: the plan made from (-9, 0.2, 2),
where the mask does not show, and the default camera served from it:

| the mask on | from the CPU device's frame |
|---|---|
| a Specular BSDF's Specular colour (Roughness 1) | 1.705 on 56 pixels |
| Mix at 0.5 of two Halcyon Shaders: one's Specular Level | 0.821 on 46 |
| ... its Self-Illumination | 0.500 on 176 |
| one Halcyon Shader's Ambient | 0.110 on 176 |
| a Specular BSDF's Emissive Color | 1.000 on 176 |
| a Diffuse BSDF's Roughness under Override Oren-Nayar | 0.569 on 147 |

The first two are the reviewer's figures (1.705 on 56; 0.82 on 46),
reproduced. At Roughness 0.25 the Specular BSDF's highlight is not in
either view and the first row reads 0: the hole needs the field to show.

**The rule** (`gpu/shade._socket_block`, asked last by `_probe_material`
through `_socket_verdict`). Two questions, and the sample answers neither.

*Can the socket vary across the surface?* `gpu/material._can_vary` reads
what feeds it, through Reroutes (`_fed_from`): nothing, or a chain that
reads nothing of the surface, is one value; anything else can vary.
`SURFACE_BLIND_NODES` lists the 51 node types of such a chain: the Value
and the RGB node, the nine clock nodes, and the arithmetic of Blender and
of Halcyon (Math, Mix, Map Range, the ramps and curves, Separate and
Combine, Gate, Selector, Quantize, ...). A node of the list is one value
when everything linked INTO it is. `varying_feeds` walks the closures from
the Material Output and returns each data socket of a shader node that can
vary, by its SOURCE output, so that two sockets fed by one output are held
at one value.

*Which baked field does it land in?* No table says. `_unhidden_surface`
builds the CPU's own evaluator on a bare context of 64 points
(`UNHIDDEN_POINTS`), answers for each source before the evaluator is asked
(its cache is filled in: nothing upstream of a feed runs, no image is
sampled, no procedural), and runs what does decide it: each shader node's
own evaluator, and `closure_to_surface`. A source is sixteen values
(`UNHIDDEN_VALUES`: both ends, between, above one, below zero) in an order
of its own, a column per channel; the mesh's colour layer is one more
source where the mesh has one; the normals and the facing run through both
sides of a Max Top/Bottom and a Max Double Sided. A baked field that is
not one value over those 64 points (`_baked_names`: the probe's three
lists and the ambient level, less what the pass carries per pixel and the
routed chain, plus the colour under a routed chain) refuses. Two readings
are taken, the second with every source at other values that share none
with the first: a node that takes ONE number from a socket for a whole
batch (a cel key's Light Azimuth is its first fragment's) is one value at
every point of either reading and another in each. Which source to name is
found by changing one alone.

So the rule holds for every shader node under every property at once. A
socket its node does not read refuses nothing (a BI Material's Alpha with
the transparency panel off, an Anime Shader's Game Texture in Generic
mode); a field the pass computes per pixel refuses nothing (the colour
chain, a master shader's granted sockets when it feeds the Surface alone,
the routed chain of a Glossy BSDF or an Emission); the dropped side of a
blend held at an end refuses nothing; and a base colour that feeds another
field is read with it (a Max Standard material's glow under a percentage
Self-Illumination, its ambient level with the lock off).

The refusal names the node, the socket and the field:

    a Specular BSDF's Specular is linked to ShaderNodeTexImage, which can
    vary across the surface, and the frame pass bakes specular as one value
    for the material -- this material shades on the CPU exactly (Convert to
    Halcyon Shader carries the socket per pixel)

The last words are added for one of Blender's own nodes alone whose socket
`core/convert.SOURCES` moves to a Halcyon Shader socket. The colour layer
is named in its own words (`the mesh's colour layer, which a shader node of
this material reads, ...`), and what is left is a blend's weights or the
node's own reading of the normal, each called that. The rule runs after
every check the probe makes on its sample, so what sixteen fragments do
see keeps the words it had (`specular_level varies across the frame`), and
tests that pin those words hold.

**The idiom, and where it was widened.** The blend rule's `_held_constant`
calls an amount constant when it is unlinked or fed by a Value node. Taken
as it stands for sockets, that refused a feature: an Oscillator on a
Fresnel Color, which R216 re-probes each frame so that a baked colour
follows the clock (`tests/test_render.test_animated_bakes_refresh` failed
on the rule's first form). A clock is one value across the surface at any
one frame, and so is arithmetic over one-valued inputs; the surface that
hides nothing is read at the frame's own time, and the plan signature
already holds the clock for such a scene. `test_q14` holds each of the
listed evaluators to the claim from its source: every use of the evaluator
it is handed must be a read of one of the node's sockets, every use of the
shading context the clock or the batch size; ten surface-reading
evaluators fail the same guard, as they should. `_held_constant` itself,
and with it what the blend rule calls a constant amount, is unchanged.

**At the Vertex and Face rates the pass is handed its alpha and no more.**
A corner-rate pass (the two rates, Override Gouraud, every console model)
emits no lighting: `render.vertex_light_corners` lights the corners of
every triangle with the surface it evaluates there, and the pass
interpolates that light over the colour chain
(`render._shade_interpolated` on the CPU). What the CPU still does per
PIXEL is the albedo pass's alpha: the Opacity through the alpha law. So of
everything the probe bakes, such a pass reads the Opacity
(`_stipple_alpha_lines` under Screen Door; under Sorted and A-Buffer it
writes alpha 1.0 because the sample read an Opacity of one) and the
constant colour under a routed chain. `_corner_reads` says so, and the rule
asks about those fields alone. With the rule out, two views at 96 x 72,
Mix at 0.5 of two Halcyon Shaders with one socket of one by the mask:

| the socket | Vertex | Face | Override Gouraud | PS1 combine |
|---|---|---|---|---|
| Specular Level | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Self-Illumination | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Edge Opacity (one where the sample looks) under Screen Door, Sorted, A-Buffer | 0.0000 | 0.0000 | -- | 0.0000 |
| Opacity under Screen Door | 1.000 on 88 | 1.000 on 88 | 1.000 on 88 | 1.000 on 88 |
| Opacity (one where the sample looks) under Sorted, A-Buffer | 0.500 on 176 | 0.500 on 176 | -- | 0.500 on 176 |
| Opacity under Transparency None | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

and a Specular BSDF whose Specular colour is the mask, 0.0000 at each. The
rows that read 0.0000 stay on the card; the Opacity rows are refused by
name. (The Sorted and A-Buffer row is a material built by hand with the
see-through flag off. From Blender the exporter flags any linked Opacity,
such a material is drawn as layers, and those read 0.0000 from both views
before and after, at the Pixel and the Vertex rate.) The rule's first form
asked a corner-rate pass about every baked field, and refused all of the
first three rows: `test_q16` holds both directions.

**What changes, and what it costs.** On Device: CPU nothing. On Device:
GPU a material with such a link takes the CPU device's picture and the
CPU's shading time for the frame, from every view. That includes what was
right before by its data and not by its tree: a link that can vary by its
kind and is one value in fact (an image of one colour; arithmetic over a
texture that comes to a constant), and a Diffuse BSDF's linked Roughness
under a model that does not read it. A Value or an RGB node keeps such a
socket on the card; so does one Halcyon Shader with the link on its own
sockets. The cost of asking, on the demo scene: 0.55 to 2.2 ms for the
first probe of a material with a link or a blend (none for one shader node
with nothing linked on a mesh with no colour layer), 0.02 ms from the
memo after that (`_SOCKET_VERDICTS`, keyed by everything the answer reads:
the material by content, the colour layer, what the pass carries per
pixel, the routed chain, the rate's reads, and the clock for a tree that
holds one); a cold plan of the scene is 6.0 ms with the rule or without
once the answers are remembered (7.9 ms against 5.3 the first time).

**How it is held.**

- `tests/test_r255_principled.py`, `test_q12` to `test_q16`
  (234 checks). q12: frames, in the style of `test_q4` -- the
  mask the sixteen fragments miss, and a second view on the first view's
  plan -- for what is refused and for what stays. q13: the names. q14: the
  differential below, and the guard on `SURFACE_BLIND_NODES`. q15: the
  rule's edges one by one (sources, stand-ins, both sides of a Double
  Sided, the colour layer, the clock, the memo, the flat colour the
  refraction blend is handed, a tree that cannot be read). q16: the corner
  rates. On the tree as it stood (the tests copied onto 7c8c313) 44 checks
  fail: 40 as pictures (`engaged True, 1.705 apart on 56 pixels`), and
  q13, q14, q15 and the rule's own rows of q16 because the rule is not
  there to ask.
- **Mutants.** 42 changes to the rule, one at a time, each run against
  the five tests: nothing can vary; an RGB node or a clock varies; a blind
  node is one value whatever feeds it; no second reading, or one that
  shares values with the first; the frame or the colour layer held still;
  each of the probe's lists left unasked, the granted and the routed
  fields asked; the clock, the colour layer or the corner reads not handed
  on; a tree that cannot be read taken for a yes; blends not walked,
  Reroutes not seen through; no socket named, the converter always named;
  and fourteen of the corner-rate rule (nothing handed, the Opacity handed
  under Transparency None, the punch-through road excused or not, every
  baked field asked, the granted Opacity asked, one rate's answer served to
  the other, a tree that cannot be read refusing a pass that asked
  nothing). Every one fails at least one check.
- **The probe's own answer, shown everything.** For every socket its class
  declares -- the seven master shaders, alone and inside a Mix, under
  several sets of properties, and each of Blender's own BSDF nodes: 1,357
  sockets -- the socket is linked to something that varies in plain sight
  (a mask that reads 0.25 and 3.25, the image, a geometry vector), the
  frame probe is run on EVERY pixel of the Ball with the rule stubbed out,
  and the tree's answer is compared with the sample's. They agree on all
  but eight, where the tree refuses and the sample cannot: a cel key's
  Light Azimuth and Elevation on the Anime and the Cartoon Shader under
  the camera and the world frame, which those nodes take from the first
  fragment of a batch. (Pixel rate, Transparency None: at a corner rate the
  probe's own lists ask for more than the pass reads.)
- **Random trees.** The reviewers' two generators (5c, 6b) are not in the
  repository. A third was written and is: `tests/fuzz_r255_trees.py`, not
  part of `run_all`. Blender's seven shader nodes, Halcyon Shaders of
  several models and, one leaf in fifteen, another master shader with
  every socket its class declares; blends to three deep (Mix, Add, Max
  Blend with and without its curve, Shellac, Composite, Top/Bottom, Double
  Sided), amounts at an end more often than not or linked; a quarter of
  the sockets linked, to a Value node (bare, behind a Reroute, through a
  Math node), an RGB node, a clock, the mask on 11 or 81 pixels (or none,
  or all), the image or its alpha, Layer Weight, or arithmetic over a mask
  that comes to one number. Each material is flagged see-through as the
  exporter flags it, drawn on the Ball, the Box or the floor, and rendered
  on both devices from two views, the second on the first view's plan.
  Four runs of 700 trees, 5,600 frames, on 7c8c313 and on this tree
  (before / after):

  | run | engaged apart | engaged within 1e-4 | refused, the CPU's frame bit for bit |
  |---|---|---|---|
  | seed 11, default settings, links 0.25 | 10 / 3 | 784 / 693 | 606 / 704 |
  | seed 12, settings drawn, links 0.25 | 7 / 3 | 705 / 653 | 688 / 744 |
  | seed 31, settings drawn, links 0.25 | 7 / 2 | 695 / 646 | 698 / 752 |
  | seed 13, settings drawn, nothing linked | 4 / 4 | 792 / 792 | 604 / 604 |
  | all | 28 / 12 | 2,976 / 2,784 | 2,596 / 2,804 |

  No frame was refused with anything but the CPU's frame, and none raised.
  Frame by frame: the 16 that no longer engage apart each come from a tree
  with a link that can vary on a field the pass bakes -- a Metallic BSDF's
  Roughness by the mask 1.521 on 53 pixels, a Specular BSDF's Transparency
  1.000 on 81, a Glossy BSDF's Roughness under a Shellac 1.663 on 53, a
  mixed Halcyon Shader's Reflection 0.126 on 81, one Halcyon Shader's
  Ambient 0.108 on 81. Fifteen are refused by name now, and one is drawn
  right while its frame still engages: its material is see-through, the
  layer pass that had baked the sample (0.675 on 283 pixels of the Box) is
  refused by name, and the frame keeps its GPU. The 12 that still engage
  apart are the same 12 frames on 7c8c313, to the digit, and none comes
  from a link: ten hold a master shader at zero weight beside a Blender
  BSDF node, one mixes a Max Raytrace material with a Halcyon Shader under
  an Add Shader with a BI Material (0.087 on 30 pixels), one is a single
  pixel at Roughness 0 under Override Cook-Torrance (all below). The run
  with nothing linked is the same outcome for every frame on both trees.
  The cost is in the table as well: 193 frames that were within 1e-4 are
  refused, in 104 trees; every one of those trees holds a link that can
  vary by its kind, and in 63 of them every such link is one value in fact
  (a mask on none or all of the pixels, the alpha of the opaque test
  image, arithmetic that comes to one number: the generator draws those
  on purpose, to stand on the line).

**Found by that generator, older than this section, and not changed.**
Four things. None is about a linked socket; each is the same on 7c8c313.
The first -- a master shader at zero weight, which changed the CPU's
picture of the node beside it -- has a section of its own now, and is
closed there (6d). The three that stand:

- **A Brilliance of exactly 0** makes the diffuse term 1 whatever the
  cosine, and there the two devices part where a face is turned away from
  a lamp. One Halcyon Shader, every socket at its default but Brilliance
  0, on the demo Box from the side view at 64 x 48, where all 47 pixels of
  the Box are on a face turned away from both lamps (N.L about -0.7): the
  simulator's frame is 2.234 from the CPU's on 19 of them at the Pixel rate
  (on all 47 with shadows off) and 2.196 on 47 at the Vertex rate; none at
  the Face rate, from the front view, on the Ball, or at Brilliance 0.001.
  A master shader at zero weight reached it with no Brilliance socket in
  sight, which is how the generator met it: ten of the twelve frames it
  counted as engaged apart. It no longer does (6d), and the generator
  draws no Brilliance socket, so none of its frames shows this now. Not
  looked into further.
- **A Halcyon Shader mixed with a Max material.** Mix Shader (Halcyon
  Shader, Max Raytrace material), nothing linked, the Halcyon Shader first
  and at least as heavy (Fac 0.5 or less): from the side view the driver's
  frame is 0.68 to 0.81 from the CPU's on 41 pixels under Toon (0.385 with
  a Max Standard material), 0.005 to 0.008 on 14 to 17 pixels under Blinn,
  0.002 to 0.004 on 17 or 18 under Phong. From the front view, with the
  Max material first, or at Fac 0.51 and above, 0.00000. Not looked into.
- **A Roughness of exactly 0 under Override Cook-Torrance.** One Halcyon
  Shader, an image on its Diffuse Color, Roughness 0: one pixel of the
  Ball in the front view is 0.130 from the CPU's frame (0.260 at Specular
  Level 1); at 0.15, 0.25, 0.45 and 0.5, 0.00000. Not looked into.

## 6d. The item left open: a master shader at zero weight

Section 6c's generator found four older things and 6c left them. This
section closes the first. One author again, and no second reader: what
stands in for one is said under "How it is held". The tree as it stood is
bb58663.

**What was open.** `closure_to_surface` blends a master shader's fields by
its share of the master weight (`hmix`: each lobe's value times its weight
over the larger of the total and 1e-6), and where the total is nothing
every field came out 0, whatever its neutral value. The slots the master
branch goes on to mix with the plain side were put right by that mix. The
others were not. On the surface of Mix Shader at Fac 1 of (a Halcyon
Shader, a Diffuse BSDF), seventeen slots were not the Diffuse BSDF's own:
Brilliance 0 for 1, so that the diffuse term (`pow(cos, Brilliance)`)
stopped following the lamp; the IOR and the ray IOR 1 for the material's
1.45; the Fresnel and Rim powers 0 for 3; the Fresnel, rim, reflection,
sheen and specular colours black; Toon Size, Smooth and Steps 0; the
sheen roughness 0 for 0.3 and the kept refraction 0 for 1; the second
highlight's colour and glossiness 0. Beside a Glossy or a Metallic BSDF
the master's 0 also replaced what the glossy lobe itself had written
(metallic, anisotropy, rotation), and beside three plain lobes at once
the mix reached the ambient level another way than the plain branch does
(0.70 where a Diffuse, a Glossy and a Transparent lobe at 0.4 / 0.3 / 0.3
alone read 0.57, the diffuse share of what is covered).

That is the part 6c named. Putting the fields right showed the rest: a
master lobe at weight zero still NAMED everything that cannot blend. It
was the closure's heaviest master, being the only one, so its model shaded
the node the blend kept, its Faceted flag and its linked Normal bent that
node, and a plain glossy side then outvoted it with the glossy lobe's own
model where that node alone shades with the material's. And before any
closure is read, the tree's first master shader, wired or not, had named
the material's shading rate, wire carve and combine
(`render.material_model`, `nodeeval.first_in_trees`), a BI Material its
panels (`render.bi_node_props`), a cel master its dials and a DS node its
toon table.

64 x 48, Device: CPU, each tree against the picture of the node it keeps,
on the Ball unless another object is named. Every row is that node alone
now, bit for bit:

| Mix Shader at Fac 1 of | on bb58663 |
|---|---|
| (a Halcyon Shader, a Diffuse BSDF) | 1.674 on 136 of the Ball's 152 pixels; 1.180 on 527 of the Box's; 0.844 on 1,184 of the floor's |
| (a Halcyon Shader, a Principled BSDF) | the same three |
| (a Halcyon Shader, a Glossy or a Metallic BSDF) | 1.607 on 41 |
| (a Halcyon Shader, a Specular BSDF) | 1.674 on 136 |
| (an Anime Shader, a Diffuse BSDF) | 1.731 on 135 |
| (a BI Material, a Diffuse BSDF) | 1.538 on 152 |
| (a Cartoon Shader, a Diffuse BSDF) | 1.019 on 152 |
| (a Console Emulation Shader, a Diffuse BSDF) | 0.819 on 152 |
| (a Halcyon Shader set to Gouraud, to Flat, a Diffuse BSDF) | 1.674 on 146, 1.676 on 136 |
| (a Halcyon Shader set to Wireframe, to Constant, a Diffuse BSDF) | 1.019 on 152 |
| (a BI Material with Subsurface Scattering on, a Diffuse BSDF) | 1.300 on 152 |
| (a BI Material with Shadow > Cast off, a Diffuse BSDF) | 1.538 on 193: the Ball and the shadow it no longer cast |
| (a Max Standard material with Faceted, a Diffuse BSDF) | 0.375 on 135 |
| (a Toon Halcyon Shader, a Diffuse BSDF) at the Vertex rate, the Face rate, under Override PS1 | 1.610 on 146, 1.677 on 134, 0.847 on 123 |
| (a Gouraud Halcyon Shader, a Phong one), the Gouraud one first in the tree | 0.791 on 146 |
| (a Halcyon Shader with a linked Normal, a Phong one) | 2.256 on 140 |
| (a Console Emulation Shader, a Phong Halcyon Shader) | 1.899 on 152 |
| (an Anime Shader whose Screen Shadow reaches 4 pixels, one whose reaches 24) | 1.830 on 9 |
| (a Toon Halcyon Shader at Toon Size 0.9, a DS Toon node at 0.3) | 0.470 on 152 |
| (a Toon Halcyon Shader, nothing), against (a Diffuse BSDF, nothing) | 1.000 on 152: black at alpha 0 for black |

The first row is 6c's figure in another colour (1.454, 1.130 and 0.739
there, a green Diffuse BSDF; the tests use a warm one). With the fields
alone put right and the tree's first master still asked, a Gouraud Halcyon
Shader was 0.537 from the Diffuse BSDF on 146 pixels, a Flat one 1.072 on
135, a Wireframe one 1.421 on 263 of the Box's, a Console Emulation Shader
0.819 on all 152, a BI Material with Subsurface Scattering 0.447 on 152,
and the DS Toon node under a dropped Toon Halcyon Shader 0.905 on 31 (its
table was the dropped node's).

**A master lobe at zero weight contributes nothing, in two parts.**

*Per pixel.* A pixel no master lobe reaches -- their weights total 1e-6 or
less, the function's own bar for a weight -- is the surface its plain
lobes make alone. It is not derived a second way. The plain branch is one
piece now (`plain_slots`); a batch that holds such a pixel runs it on a
second surface, which starts where the first one stands (the material's
fallback, and what the plain lobes wrote in the lobe loop), and every
per-fragment slot of those pixels is taken from it. So is their normal:
the plain lobes' own or the surface's as it is, never a master's Normal or
its Faceted flag. A batch every pixel of which a master reaches computes
none of this.

*Per material.* "An amount held at an end is no blend" (5c) was true of
the pass and not of the CPU, which handed the dropped side on at weight
zero. It is the evaluator's reading too now. `nodeeval.dropped_inputs`
says from the tree, without evaluating anything, which side a blend drops:
a Mix Shader at Fac 1 its first Shader and at Fac 0 its second; a Max
Blend at Mix Amount 1 or 0, and with the mixing curve on where the amount
through the curve is an end and Lower and Upper are held too; a Max
Shellac at Color Blend 0 its Shellac; a Max Composite a layer at Amount 0
and, under a Mix layer at Amount 1, the Base and every layer before it.
"Held" is 5c's rule, moved into the evaluator and shared
(`nodeeval.held_amount`, which `gpu/material._held_constant` now calls):
unlinked, or a Value node behind Reroutes. A master lobe on a dropped side
is handed on under a kind of its own (`nodeeval.DROPPED`) that
`closure_to_surface` and `closure_rank` read past: it blends nothing,
names nothing, bends nothing and has no vote. It stays in the list so that
a blend which keeps nothing is still a closure whose lobes weigh nothing
-- black and opaque, as Mix Shader at Fac 1 of (a Diffuse BSDF, nothing)
always was -- and not the EMPTY closure, which is the material's fallback
surface. Only a master lobe is renamed; a plain lobe a blend drops goes on
at weight zero as it did (below).

**The questions asked of a tree before any closure exists** are answered
by the same reading. `first_in_trees` -- which master names the model, and
with it the shading rate, the wire carve, the wire width, a console's
combine and its options -- does not ask a node the tree drops
(`nodeeval.dropped_nodes`: wired to the output through dropped sides and
through nothing else; a node group on a dropped side goes with it, and a
blend inside a group drops its own side). Neither do `bi_node_props`
(Subsurface Scattering, the Shadow panel, the light group),
`celfield._node_of` (the cel dials) or `combine._master_node` (the DS toon
table). A node that is not wired at all answers as it always did: that is
the old question, and it keeps its old answer.

One function decides for the evaluators and for these, so the closure and
the dispatch do not name two master shaders for one material wherever the
tree shows the drop. The evaluator has the closures in hand and drops in
two places the tree cannot read, so it may drop more than the tree names,
never less. A Max Composite's Mix layer covers what is under it only if
its own closure is not empty (`n_mx_composite` passes over an empty
layer): the tree says "covers" only for a layer that is one shader node.
And a blend inside a node group whose sides come in through the group's
own sockets drops a master wired to such a socket, which the material's
tree does not see from outside: the closure is right there, and the node
still answers for the model (a Gouraud Halcyon Shader so wired beside a
Diffuse BSDF keeps the vertex rate, 0.537 on 146 pixels, as before).
`test_q19` holds each direction, and over 400 of the generator's trees
none of the master shaders the tree names as dropped hands a live lobe to
the Surface.

**What a live master still names.** A factor that is linked is not held,
whatever it reads: an image, a mask, arithmetic over a Value node that
comes to 1, a clock at its end. There the master lobe is live, the
per-pixel part gives every pixel it does not reach its plain lobes'
surface, and what cannot blend is one answer for the material as before:
the model and the extras by the vote, the rate and the combine by the
tree's first master shader. Under the mask at -0.9 as the Fac of Mix
Shader (a master shader, a Diffuse BSDF), the Ball's 152 pixels, 71 of
them the master's side of the mask and 81 the Diffuse BSDF's -- how many
are the master's picture alone, the Diffuse BSDF's alone and neither's,
bitwise, and how far the last are from the nearer:

| the master shader | on bb58663 | now |
|---|---|---|
| a Halcyon Shader at Phong, the material's own model, which Blender's nodes shade with | 71, 16 and 65 (1.177) | 71 and 81, bit for bit |
| ... the mask at -0.5 | 141, 4 and 7 (0.525) | 141 and 11 |
| ... with a Normal linked on it | 71, 11 and 70 (1.528) | 71 and 81; one of the 81 is a last bit away (2.4e-07), its normal being the batch's array there, which the shading normalises |
| ... set to Lambert, Blinn or Oren-Nayar | 71, 16 and 65 (1.177) | 71 and 81 |
| a Max Standard or a Max Raytrace material | 71 and 81 | 71 and 81 |
| a Halcyon Shader set to Toon | 71, 16 and 65 (1.177) | 71, 16 and 65 (0.603) |
| ... to Flat | 68, 16 and 68 (1.196) | 71, 16 and 65 (1.072) |
| ... to Gouraud | 54, 3 and 95 (0.936) | 62, 3 and 87 (0.537) |
| a Console Emulation Shader | 71, 0 and 81 (0.631) | 71, 0 and 81 (0.631) |
| an Anime Shader | 71, 16 and 65 (1.731) | 71, 0 and 81 (1.152) |
| a Cartoon Shader | 71, 0 and 81 (0.600) | 71, 0 and 81 (0.600) |
| a BI Material | 71, 0 and 81 (1.526) | 71, 0 and 81 (0.080) |

The rows from Toon down are the limit. The Diffuse BSDF's 81 pixels are
its own surface there, slot for slot, and they are lit the way the master
shader names for the material: through Toon's bands, per face, at the
vertex rate (where 9 of the Gouraud master's own 71 pixels are not its
picture alone either), through a console's combine, as a cel, by a BI
Material's own shaders. Under the Anime Shader 16 of them were the Diffuse
BSDF's picture before and none is now, and that is no loss: a Light
Response read as 0 had taken every lamp off those 81 pixels, which left
right only the ones no lamp reaches. In the rows above Toon every pixel
is one side's picture: those models light this Diffuse BSDF as Phong
does. A sampled vote cannot say that a master has no pixel anywhere (a
cut-out sprite on a quad has two triangles to vote with), and a batch
cannot say it for the material, so nothing here guesses it: only the tree
drops a master. What would lift the limit is a shading model per pixel
("Not proven").

**Device: GPU.** The frame probe bakes what `closure_to_surface` hands it,
and for each of these trees it now bakes what it bakes for the node alone
(`test_q17` compares the two bakes key by key, shown every pixel of the
Ball). Where a share of nothing read Brilliance 0 and a face was turned
away from the lamps, the driver road had left the CPU device as well --
ten of the twelve frames 6c's generator counted as engaged apart. The four
runs of 6c again, on bb58663 and on this tree (before / after):

| run | engaged apart | engaged within 1e-4 | refused, the CPU's frame bit for bit |
|---|---|---|---|
| seed 11, default settings, links 0.25 | 3 / 0 | 693 / 702 | 704 / 698 |
| seed 12, settings drawn, links 0.25 | 3 / 0 | 653 / 656 | 744 / 744 |
| seed 31, settings drawn, links 0.25 | 2 / 1 | 646 / 645 | 752 / 754 |
| seed 13, settings drawn, nothing linked | 4 / 1 | 792 / 795 | 604 / 604 |
| all | 12 / 2 | 2,784 / 2,798 | 2,804 / 2,800 |

Frame by frame, seventeen outcomes moved and every other frame kept its
own. Nine of the ten engage within 1e-4 (0.902 to 2.513 on 19 or 47
pixels of the Box before). The tenth, seed 31's tree 370 -- Mix Shader at
Fac 0 of (a Principled BSDF, an Add Shader of a Toon Halcyon Shader and a
Glossy BSDF whose Rotation is arithmetic over a mask) -- is refused from
both views now, by name and with the CPU's frame (its front view had
engaged within 1e-4): with the master gone the dropped Glossy BSDF is the
last glossy lobe, its Rotation is the surface's, and the socket rule says
so (`a Glossy BSDF's Rotation is linked to ShaderNodeMath, which can vary
across the surface, and the frame pass bakes aniso_rot as one value for
the material`). That is a plain lobe's doing: "Found here" below. Six
frames of three trees that were refused engage, each a master shader
dropped beside an empty socket (seed 11's trees 322, 378 and 693):
refused for the Edge Opacity a share of nothing read as 0, drawn black
and opaque on both devices now. The two frames left are 6c's other two
(seed 31's tree 154, seed 13's tree 328).

**What changes, and what does not.** Pictures on Device: CPU change for a
material in which a master lobe weighs nothing somewhere, and for no
other. The CPU frames of the generator's 2,800 trees from both views,
bb58663 against this tree: 5,171 of 5,600 are the same bits. Each of the
429 that are not is one of the 642 during which `closure_to_surface` was
handed master lobes that total 1e-6 or less at some point (a hook on
bb58663 counts them; in the other 213 nothing that was wrong reaches the
picture). The changes run from 7.45 on 6 pixels (seed 13's tree 685 from
the side: a Max Double Sided of a Metallic BSDF and a Top/Bottom of a
Halcyon Shader and a Transparent BSDF, at the Face rate) down to last
bits. On Device: GPU the same materials take what the CPU device now
draws, by a bake or by a refusal as the table has it. Nothing is computed
for a batch every pixel of which a master reaches, and a tree that holds
none of the four blends is not walked (`dropped_nodes` returns before it
looks at a link).

**What it costs.** One core, the collapse of 100,000 pixels of a Halcyon
Shader (as the Add menu makes it) beside a Diffuse BSDF, bb58663 against
this tree: 48 ms and 45 at weights of 0.55 and 0.45 everywhere; 48 and 61
with no master on 45 % of the pixels; 48 and 64 with none anywhere under a
linked factor. A batch that holds a pixel no master reaches pays for the
plain branch (4 ms) and for taking its slots (6 ms), and for the memory
both move. A 960 x 720 frame of the demo scene whose floor is Mix Shader
by the mask of (a Halcyon Shader, a Diffuse BSDF): 704 and 713 ms before,
791 and 792 after, two alternating runs; the same frame at Fac 0.5, and
under one Halcyon Shader, takes what it took (697 and 725 against 674 and
660; 685 and 692 against 693 and 684). Where the tree drops the master the
collapse is the plain branch alone: 50 ms and 20. The tree's question
(`material_model`) is 1.1 microseconds before and 1.5 to 1.9 after for a
tree with no blend, 7 to 11 for one with a blend; `bi_node_props` 0.3,
1.2 and 6 to 11.

**How it is held.**

- `tests/test_r255_principled.py`, `test_q17` to `test_q19`
  (174 checks). q17: frames -- the three objects, each of Blender's
  own nodes, each of the seven master shaders, the models that name a rate
  or a carve, the BI panels, seven settings, every blend that holds an
  end and what holds it, two master shaders, the driver road and its
  bake, and the generator's trees by hand on the Box from the side. q18:
  the mask in frames, then the collapse on closures -- every master
  shader's own lobe beside ten kinds of plain lobes, slot for slot and
  bitwise, where it weighs nothing and where it does not; the normal; a
  dropped lobe. q19: the rule's edges one by one, what the evaluators
  hand on, the questions asked of the tree, node groups, and the random
  trees. On bb58663 (the tests copied onto it) 83 of them fail as pictures
  or slots (`1.674 apart on 136 pixels`) and 22 hold; the other 69 are
  never reached, q18 stopping at its first dropped lobe and q19 at its
  first line, because the rule is not there to ask.
- **Mutants.** 50 changes to the fix, one at a time, each run against
  the three tests: a dropped lobe read as a lobe, or as a master again; no
  pixel absent, absent at another bar; the second surface started fresh,
  or left as the fallback; a slot left out, the colours left out, the
  slots taken everywhere or not at all; the normal not put back, put back
  everywhere, the surface's where a plain lobe has one; each of the four
  readers of the tree asking a dropped node; a node that is not wired
  dropped too, a node on both sides dropped, nothing dropped; each blend
  dropping the other side, at another amount, without its curve, with the
  curve's ends at their defaults; a number not the float32 the node
  computes with, a link read at its default, an unreadable socket read as
  1; a plain lobe renamed too; each evaluator dropping nothing, or under
  an Add layer; the curve not held at its end; a dropped lobe given a
  vote; the frame pass comparing it as a plain lobe, and its held rule its
  own again. Every one fails at least one check. (Six stood on the way
  there: a guard nothing could reach, which is gone; one that `test_q6`
  held and these three did not; and four that no check held. Each of
  those five fails a check of these three now.)
- The frames of the two paragraphs above: 5,600 on the driver road, 5,600
  on the CPU device before and after.
- `python3 -m halcyon.tests.run_all`: the count and the result are in the
  CHANGELOG entry. No pin changed.

**Found here, and not changed.** Two things, both older.

- **A Blender BSDF node a blend drops still hands on what is "the last of
  its kind".** A plain lobe's normal, a glossy lobe's metallic, anisotropy
  and rotation and a glass lobe's IOR are written by the last lobe that
  carries one, whatever it weighs (5c's `UNBLENDED_PLAIN`). Mix Shader at
  Fac 0 of (a Diffuse BSDF, a Diffuse BSDF with a linked Normal) is not
  the first one alone: 1.591 on 140 of the Ball's pixels, in either
  order, on both devices (the driver road refuses a normal bent outside a
  master's socket by name, and takes the CPU's frame). A dropped Glossy
  BSDF's linked Rotation refuses the frame the same way, which is the
  tenth tree above. The same on bb58663. The rule that drops a side
  would reach these, and was kept to the master shaders it was asked
  about.
- **Under a factor per pixel a material has one shading model**, the
  table's rows from Toon down.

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
- Section 5 changes Device: GPU frames for the kinds of material it names
  and no other. The rule returns before it looks at a graph whose Surface is
  one shader node; a tree of master shaders alone is asked two things,
  whether a compound has an empty socket the two roads weigh differently
  (5b) and whether a compositor weighs it per pixel over masters that
  differ (5c). The blends
  `test_q2` lists still engage. It is NOT true that every blend 1.92.0 drew
  right still does: 13 of 450 random trees that agreed by the luck of a view
  or of constant data now shade on the CPU (5c says which kinds), with the
  CPU's frame bit for bit.
- The decal combines' alpha (5c) changes Device: GPU frames under three
  shading models, master shaders included, toward the CPU device's frame.
- Section 6c changes Device: GPU frames for one more kind of material and
  no other: one in which a link that can vary feeds a field the pass bakes.
  A tree with no such link, no blend and no colour layer on its mesh is not
  read at all (`_socket_block` returns before an evaluator is built), and
  the generator's run with nothing linked -- 700 trees under drawn settings,
  corner rates among them -- is the same frame for frame on 7c8c313 and on
  this tree. It is NOT true that everything 7c8c313 drew right still shades
  on the card: 193 of the 4,200 frames of the linked runs were within 1e-4
  and are refused, each for a link that can vary by its kind.
- Section 6d changes Device: CPU frames, the first of this round to do so,
  for one kind of material and no other: one in which a master lobe weighs
  nothing somewhere. 5,171 of the 5,600 CPU frames of the generator's four
  runs are the same bits on bb58663 and on this tree, and each of the 429
  that are not is such a frame. A batch every pixel of which a master
  reaches computes nothing new, and a tree with none of the four blends
  that can hold an end is not walked. On Device: GPU those materials follow
  the CPU device, and seventeen of the 5,600 frames change outcome (6d's
  table): one that had engaged within 1e-4 is refused, for a plain lobe.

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

One check of `tests/test_render.py`
(`test_the_mix_shader_mixes_masters`): a Mix of two Halcyon Shaders that
differ in Rim Amount, driven by a checker, was pinned to the probe's wording
(`varies across the frame`). The route rule names it first now, from the
tree (`weighs its sides per pixel over shader nodes that differ in rim`),
and the check says so. The frame is refused either way.

`tests/test_render.py` gains one row (the new setting's proof in
`test_every_setting_does_what_it_says`); `tests/fakedevice.py` gains the
geometry door (`compile_mesh`, `mesh_batch`, `draw_mesh`, with
`mesh_refuse` and `mesh_quirk` hooks for a driver that refuses or draws
upside down).

`tests/test_r255_realtime.py`: 82 tests, 951 checks, sections A to O (the
record, the geometry door, the replay, refusals, the trial, the audit, the
viewport, lifetime, the loop, per-object bounds, the switch, the shaders, a
moving camera, verdicts, the CPU road) and S (what the two readings found).
`tests/test_r255_principled.py`: 25 tests, 779 checks, sections P to R (the
Principled BSDF and its fences, the blends that refuse and the ones that
still engage; in q12 to q16, a shader node's own linked socket; in q17 to
q19, a master shader at zero weight; a Principled scene and a two-sided
one on the real-time road). Section 6c changed no pin: what the sixteen
fragments do see is refused in the words it was. Section 6d changed none
either: every check that stood before it holds as it was written. Both
registered in `tests/run_all.py`. Where glslangValidator is on
the machine `test_l6`, `test_l7` and `test_p4` compile what they generate
with it, and the stand-in's shader door asks it; where it is not, they say
so in a note and hold the five fixed texts by digest. The full suite on
this tree: the count and the result are in the CHANGELOG entry.

## Not proven, and what is left

- **No driver has drawn any of section 2.** What the first real card can
  still say, each of which the trial or the valve is there to catch: the
  driver's fill rule against the CPU's on shared edges; the depth it writes
  (`gl_FragDepth`, scaled by a power of two so that a surface past the far
  plane still beats the clear: exact in the float depth buffer a Blender
  offscreen has, and one question a fixed-point one would answer
  differently); the near clip by `min(c.z, c.w)`; whether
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
- **What a real compiler says of the texts.** Halcyon's own GLSL front-end
  (`shaders/compiler`) checks names and grammar; it checks no types and no
  redeclared local, and `tests/fakedevice` used to close an unclosed
  `main` itself. The Khronos reference compiler (glslangValidator 15.1.0,
  `glslang-tools`; a front-end, no driver) was brought in for the second
  reading of the fix: the four geometry programs compile and link under
  OpenGL 4.30 rules and under Vulkan 4.50 rules (push constants as one
  block, explicit locations) with the declarations a CreateInfo generates
  (`fakedevice.mesh_glsl`); `PRESENT` compiles; and so do all 185 distinct
  full-screen pass texts the 121 presets generate on the demo scene plus
  five real-time tests, and the 63 of `test_r255_principled`. It refuses
  each of the broken variants the front-end lets through (a float
  initialising an int, `texelFetch` without its lod, a vec4 initialising a
  float). `test_l6` and `test_l7` ask it wherever it is on the PATH and
  hold the five fixed texts by digest (`GLSL_COMPILED`) where it is not;
  `test_p4` asks it of the decal passes. The full-screen texts were
  compiled as they are written, with their own declarations, not behind a
  CreateInfo's header; types and grammar are what that checks.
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
  with master shaders alone (5b, "Found and not changed").
- **A linked socket that is one value in fact shades on the CPU** (6c).
  The rule reads what a link can do from its kind. What would keep such a
  material on the card is a second chain per pixel for the field, not a
  finer reading of the tree: an image is one colour only by its pixels.
- **At the corner rates the probe's own lists still ask for more than the
  pass reads** (6c): a baked field the sixteen fragments SEE vary refuses a
  Vertex- or Face-rate material that the pass would have drawn right. The
  frame is right either way; relaxing it is a change to the probe's loops
  and was left.
- **A scene built by hand that leaves the see-through flag off.** The
  exporter flags any linked Opacity (`export._alpha_reason`), the split
  sends such a material to the layers, and the layer pass carries one
  master shader's Opacity per pixel. A `Material` built in Python without
  `has_alpha` stays in the opaque pass, which writes alpha 1.0 on the
  strength of the sample (`INERT_FIELDS`): one Halcyon Shader whose own
  Opacity is one wherever the sixteen fragments look and zero elsewhere
  engages, 1.000 from the CPU's frame on 176 pixels, under Sorted and
  A-Buffer, at the Pixel and the Vertex rate. The socket rule leaves it,
  since `per_pixel_fields` grants that socket; inside a blend it refuses.
- **Section 6c had one author and no second reader.** What stands in for
  one: 42 mutants, the differential over 1,357 sockets, and 5,600 frames of
  random trees on both trees.
- **Three things the generator found and nobody fixed** (6c): a
  Brilliance of exactly 0, a Halcyon Shader mixed with a Max material, a
  Roughness of exactly 0 under Cook-Torrance. (The fourth, a master
  shader at zero weight on the CPU, is 6d.)
- **Under a factor per pixel a material still has one shading model**
  (6d). A master shader that a LINKED factor gives no weight is not
  dropped: the tree cannot say that an image, a mask or a clock is at its
  end everywhere, and neither a sampled vote nor a batch can say it for
  the material. Its pixels are right and the other node's are that node's
  own surface, shaded with the model the vote names: under a Toon Halcyon
  Shader mixed with a Diffuse BSDF by a mask, 65 of the Diffuse BSDF's 81
  pixels of the Ball are lit through Toon, up to 0.603 from that node
  alone, and all 81 under a Console Emulation, an Anime or a Cartoon
  Shader or a BI Material (6d's table). What would lift it is a model per
  pixel: two passes of the light loop over a batch, a combine and a cel
  that take a mask, and a frame pass that carries two.
- **A Blender BSDF node a blend drops still hands on what is the last of
  its kind** (6d, "Found here"): its linked Normal bends the node the
  blend keeps, 1.591 on 140 pixels of the Ball. The rule that drops a
  master's side would reach it; it was kept to master shaders.
- **A blend inside a node group over shaders that come in through the
  group's sockets** (6d) drops a master in the closure and not in the
  questions asked of the tree: the node wired to that socket still names
  the shading rate (a Gouraud one, 0.537 on 146 pixels). Reading it would
  mean walking a group's inside for each of its sockets; no file in the
  suite is built that way.
- **Section 6d had one author and no second reader.** What stands in for
  one: 50 mutants, the CPU device's 5,600 frames of random trees before
  and after, and the driver road's 5,600.
- **Alpha Threshold at the corner rates.** The CPU's albedo pass applies
  `_alpha_law` without the threshold cutoff that its pixel road applies
  before the law, so at the Vertex and Face rates the threshold does
  nothing on the CPU. The frame pass applied the cutoff at every rate: a
  material whose Opacity was below the threshold was kept on the stipple's
  pixels by the CPU and dropped by the GPU (alpha 1.0 apart on 50 pixels of
  the demo Ball at Opacity 0.3, threshold 0.5, on 1.92.0 too). The pass
  follows the CPU's corner road now (`_stipple_alpha_lines(corner=True)`,
  `test_p4`). Whether that road should apply the cutoff is a question about
  the CPU's pictures, and was left.
- **The CPU road does not reach real time at full size.** A 1920 x 1080
  refine is 2.6 to 4.4 s after this round, and what remains is per pixel in
  NumPy. On the CPU device the gain of this round is the fixed cost: a busy
  scene's drafts at about 5 a second where they were at 1.4.
- **The PlayStation presets need more than the near clip.** With
  whole-triangle rejection drawn by the hardware, PS2, RENDERWARE_PS2 and
  GTA_PS2 would next refuse on their framebuffer format, PSX and PSX_HIRES
  on the ordering table's size limit.
- **Vertex-rate, face-rate and Painter's presets arm on small scenes only.**
  The corner light is relit for every moving frame, about 2 ms a material
  plus 1.4 microseconds a triangle (2.3 at face rate): real time up to about
  ten materials or 15,000 triangles, and a refusal by name with the triangle
  count past the 25 ms budget. What would lift it for MATTE materials is a
  bake of the light for each side of a normal and a choice per corner each
  frame (measured: 1.2 ms at 15,360 triangles). It needs the planner to say,
  by name, that nothing else in a material reads the eye -- the list of what
  does is long (the flip, every model's view term, sheen, rim and Fresnel,
  the cel family, fog, the material's own graph) and no such verdict exists
  yet. Painter's polygon order is a sort per frame and has no such shortcut.
- **After a real-time move the black guard has no neighbour to compare
  with.** A refine at rest that really came back black from the driver is
  then caught by the kit's audit of the same refine, not by the guard; the
  guard's comparisons resume with the next parked frame (`test_s18`).
- **The last round's fixes had fewer readers than the round itself.**
  Section 6b says who read what. The CPU road's last fixes -- conversions
  outside the texture lock, the memo's and the uploads' keys, the pixel
  cache's bound and lock -- rest on their author's tests, 30 mutants, a
  20-second stress run with injected failures and one reading of the
  diff; nobody else has yet tried to break them.
- **A quantising combine at an exact tie.** Under Decal by texel alpha at
  the Face rate a blended colour that sits exactly on a half step of the
  8-bit texel lands one step (0.0039) from the CPU's frame on the
  simulator: 2 of 1,080 random trees, the same on 1.92.0. The two roads
  round a tie their own way, and a driver's last bit is its own.
- **Two lines of the panel that lag the picture**, seen by the loop's
  reviewer and left: after a render border is cleared on the view the
  target holds, the line keeps "a render region" over a hardware frame
  until the refine at rest arms; and a region resized away and back inside
  the motion window shows the smaller draft of the same camera until the
  next draft parks.
- **The fill's small-batch loop is not its sweep's equal**, and is older
  than this round: it is not handed Painter's polygon key and it settles a
  depth tie against the buffer by another rule. Since section 6 the reject
  no longer changes which batches take it.
- **Navigation, not editing.** Any edit, a frame change or a settings change
  drops the kit; the next refine at rest arms a new one. Dragging an object
  or playing an animation is drawn by the standard road.
- **One slice per redraw.** A motion frame is drawn for the newest view when
  the slice runs; the hardware's own time holds the interface for that long,
  which is what the 200 ms valve watches.

## Files

`gpu/realtime.py` (new), `gpu/device.py` (the frame record and its owner
thread, the geometry door, `retire_target`), `gpu/shade.py`
(`plan_frame(hit_only=)`, the notes and the mark, the hidden-pass retry, the
probe's call of the route rule and its three refusals, `_vote_sig`, the
upload keys), `gpu/emit.py` (`e_bsdf_principled`),
`gpu/material.py` (`lobe_route_block` and its three halves,
`SHADER_COMPOSITORS`, `lobe_vote_gate`, the stipple's alpha lines),
`gpu/sky.py` and `core/sky.py` (one key each), `core/nodeeval.py` (the ramp
signature), `core/texture.py` (two slots), `gpu/chain.py`
(one note, the list of CPU stages), `gpu/ink.py` (two notes), `preview.py`
(the slice, arming, the poll, the guard, the scrub, `blit_rect`,
`_parked_is_wanted`), `engine.py` (`_classify_updates(parked)`, the blit, the
clock), `export.py` (`_camera_bound`, `object_is_camera`, `hair_eye`,
`export_clock_into`), `compat.py` (the pixel cache), `core/render.py`
(`view_setup`, `_object_bounds`, the texture cache, the per-object tables,
the raster mark, the G-buffer cache key), `core/raster.py`, `core/mathx.py`,
`core/lights.py`, `core/softmap.py` (section 4), `core/post.py` (the CPU
stage list), `core/settings.py`, `core/signal_era.py`, `presets/library.py`,
`properties.py`, `ui.py` (the setting and its line),
`tests/test_r255_realtime.py` and `tests/test_r255_principled.py` (new),
`tests/fakedevice.py`, `tests/test_render.py`, `tests/test_r253_review.py`
(the three pins above), `tests/run_all.py`, this file. Section 6c:
`gpu/material.py` (`SURFACE_BLIND_NODES`, `_fed_from`, `_can_vary`,
`varying_feeds`, `SHADER_NODE_LABELS`), `gpu/shade.py` (`_stand_in`,
`_unhidden_context`, `_unhidden_surface`, `_first_moved`, `_corner_reads`,
`_baked_names`, `_socket_block`, `_socket_verdict`, and the probe's call of
them), `tests/test_r255_principled.py` (q12 to q16),
`tests/fuzz_r255_trees.py` (new). Section 6d: `core/render.py`
(`closure_to_surface`: `plain_slots`, the pixels no master lobe reaches,
the dropped lobe; `closure_rank`'s note; `bi_node_props`),
`core/nodeeval.py` (`DROPPED`, `held_amount`, `dropped_inputs`,
`dropped_nodes`, `first_in_trees`, the Mix Shader and the three Max
blends that hold an end), `core/combine.py` (`_master_node`),
`core/celfield.py` (`_node_of`), `gpu/material.py` (`_held_constant` calls
the evaluator's rule; `_lobe_mismatch` reads a dropped lobe as the master
lobe it was), `tests/test_r255_principled.py` (q17 to q19),
`tests/fuzz_r255_trees.py` (its note on what a clean run is).
