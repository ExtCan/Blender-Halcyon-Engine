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

On Device: CPU two kinds of picture change, at F12 and in the viewport,
both at the Vertex and Face shading rates and under the console shading
models: a scene that sets an Alpha Threshold (section 6d, added after the
readings; no shipped preset sets a threshold), and a material with an
Edge Opacity, a Blender Internal Transparency Fresnel or Specular, Shadows
Only, Cast Only, an Object Color alpha or the Env hole blend mode (section
6e, which finishes what 6d began). On Device: GPU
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
at Opacity 0.3 under a threshold of 0.5 -- section 6d turns this one
round: the albedo pass was given the cutoff, and the pass has it at every
rate again); and the Model 3 node's alpha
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
  texture, 2,048 MB for a 2048-pixel one (1.92.0 held between none and 29,
  emptying its cache every thirty frames: section 6c's reading). A newer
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
  rates and under the console models (50 pixels; closed here from the
  driver's side, and in 6d from the CPU's, the other way), and the Model 3
  node's alpha levels (10 pixels; refused by name). And a doubled
  declaration the fix's hoist could have left in a decal pass would have
  compiled on the simulator and on no driver: the pass's text is held, and
  compiled by the reference compiler where one is installed.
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

## 6c. A third reading, and the first field tests

Two more readers took the fixes of 6b that nobody had read twice (the CPU
road's caches; the late changes to the materials and the viewport), each on
a frozen copy of the tree with scripts of its own: eighteen findings, three
of them major and all three older than this release (the punch-through
memo's key, the GPU plan's texture signature, the screen given another
view's draft). Fourteen are closed and four are not; the CHANGELOG's "What a
third reading found" lists each with its numbers and its test, and "Not
right yet" the four.

Then the pre-release met Blender and a graphics card for the first time,
on the owner's machine ("What the first field tests found"):

- a new default scene arms and reads `on -- 2ms a moving frame`;
- the first real scene (321,719 triangles at 2827 x 879, ray tracing on, a
  Bryce sky) is refused by name for its sky, with its ray-traced
  reflections behind that; rebuilt from its .blend for the suite's
  stand-ins it gives the same line, and arms with a plain sky and the
  reflections at 0;
- with the sky plain and ray tracing off the trial itself refused it:
  `the hardware G-buffer differs from the CPU's on 0.4% of pixels
  (barycentric gap 0.307)`. `_ids_share` held every pixel's barycentrics to
  0.02 by the frame's largest gap; a driver's sub-pixel vertex grid moves
  them by tenths across a triangle a few hundredths of a pixel wide. It now
  compares the surface POINT the two G-buffers name at every pixel both
  cover, within `POINT_PX` pixels' width at that depth plus `POINT_TOL` of
  the scene's size (`test_b1`). The same measure closes the three checks
  that failed on the macOS runners (a shared-edge tie is one surface
  point). With it the scene armed there: `on -- 15 ms a moving frame` at
  321,719 triangles and 2827 x 879.

The suite on this tree: 16,289 checks pass and the same 32 need the 1.89.0
zip (16,321 in all).

## 6d. The Alpha Threshold at every shading rate

"Not proven" (below) ended on a question the two readings had filed and
left: the CPU's corner road applied no Alpha Threshold, the frame pass had
been made to follow it, and "whether that road should apply the cutoff is a
question about the CPU's pictures". This section answers it. The cutoff
applies at every rate, on both devices.

**What was there.** `shade_batch`'s pixel road runs, in order: the clamped
Opacity, the Blender Internal node's two replacements, the hard cutoff
(`alpha >= threshold ? alpha : 0`), the Edge Opacity blend, then
`_alpha_law` (the punch-through clip, the Screen Door compare, Transparency
None). Its ALBEDO branch -- the per-pixel half of `_shade_interpolated`,
which every vertex- and face-rate material takes, and every console
shading model at any rate (`combine.rate_for_model`) -- ran the clamp, the
Model 3 alpha levels and the law. The demo Ball (152 pixels at 64 x 48) as
one Halcyon Shader at Opacity 0.3, Screen Door, Alpha Threshold 0.5; pixels
of the Ball the frame's alpha keeps:

| | 1.92.0 CPU | 1.92.0 driver | 6b CPU | 6b driver | now CPU | now driver |
| --- | --- | --- | --- | --- | --- | --- |
| Pixel rate | 0 | 0 | 0 | 0 | 0 | 0 |
| Vertex rate | 50 | 0 | 50 | 50 | 0 | 0 |
| Face rate | 50 | 0 | 50 | 50 | 0 | 0 |
| PS1 Modulate, scene at the Pixel rate | 50 | 0 | 50 | 50 | 0 | 0 |

(`driver` is the frame pass run by the simulator.) So 1.92.0's two devices
were alpha 1.0 apart on 50 pixels, section 6b made them agree on the CPU's
50, and they agree on 0 now. The other corner rows the tests hold -- a
Gouraud and a Flat material at the Pixel rate, the DS decal, the N64 blend
at the Face rate -- kept the same 50 on the tree of 6b and keep none now
(under the N64's noise pattern the Vertex and Face rows kept 46). An Alpha
Clip material at that Opacity with a Clip Threshold of 0.2 was drawn solid
at the corner rates, all 152 pixels, because the law forced 0.3 to 1.0
before anything asked about the render's threshold; it is gone.

**Why the corner road was the one in the wrong.** (1) The dial: "below this
a pixel is dropped outright", for every rate, and it was implemented in the
first place because a slider that does nothing is worse than none. (2) The
record: R253's review found that the albedo pass "returned its raw
fractional opacity: no punch-through clip, no Screen Door compare, no
Transparency None -- the pixel road's law alone", and factored the law
into `ShadeJob._alpha_law` for both roads. The cutoff stands just above
what was factored, with only the Edge Opacity blend between. (3) The
tree: a see-through material's layers shade through `_shade_chunked`, the
pixel road, at every rate, so under Sorted Blend and A-Buffer a Gouraud
material's layers were cut by the threshold all along; and the
punch-through z-pass cuts with it at every rate ("promoted visibility
must agree with the shaded alpha"). The opaque pass of the corner road
was the only place a fragment's existence did not ask the threshold. (4)
The machines: an alpha test is a
per-fragment operation after the texture is applied, on every one of them
that has it, and what a Gouraud or a flat polygon interpolates is its
light. `_shade_interpolated` says the same of itself: "alpha comes from
the PIXEL pass: a cut-out texture's edge is the one thing that must never
be interpolated between vertices".

**What was done.** `ShadeJob._alpha_cutoff(alpha, st)` is the pixel road's
statement, unchanged, with three callers: the pixel road, the albedo
branch, and `_promote_clip`'s fragment test (which had its own copy).
In the albedo branch it runs on the clamped Opacity, FIRST: before the
law, as on the pixel road, and before the Model 3 node's alpha levels. The
levels round the polygon's alpha to 32 steps on the corner road alone, so
the order decides two cases, and the rule taken is that the threshold
tests the Opacity the material was given -- the one number the pixel road,
the layers and the z-pass test -- so that a fragment is there on every
road or on none: Opacity 0.49 under a threshold of 0.5 rounds UP to the
step at 0.5 and is cut all the same (76 of 152 pixels kept before);
Opacity 0.512 under 0.51 rounds DOWN to 0.5 and stays, stippled at 0.5.
The three combines that read the albedo pass's alpha (`ALPHA_COMBINES`)
are handed 0 by a cut fragment: its frame is the frame at Opacity 0, bit
for bit, where it was up to 0.905 / 0.898 / 0.894 in rgb from that on the
50 kept pixels.

**The frame pass.** `_stipple_alpha_lines` lost its `corner` argument: the
chain is clamp, cutoff, punch-through law, stipple at every rate, in the
pass's tail and in the hoist a corner-rate decal combine reads. Every
Screen Door pass of the eight rows carries the one cutoff line between its
clamp and its stipple fetch, none carries it without a threshold, and
glslangValidator takes every pass text of those frames. Each row is the
CPU's frame (within 4.8e-07 at the corner rates, 6.4e-06 at the Pixel
rate, whose light the driver computes) and no pixel of the Ball is kept
by either device.

**Outside Screen Door.** A frame pass writes no alpha of its own there:
the readback sets 1.0 at every covered pixel and `base_alpha` hands a
decal combine `1.0`. Two gates make that true -- the Opacity is inert
(within 1e-4 of 1), or the material is on the punch-through road, whose
z-pass resolves it before shading -- and neither asks the cutoff. That
left one hole at the pixel rate, older than this round, and the albedo
branch's cutoff would have opened it at the corner rates: an Alpha Clip
material that the split leaves in the OPAQUE pass (not flagged
see-through, so the z-pass never tests it; `export._alpha_reason` flags
an Opacity that is linked or under 0.999, a scene built by hand may not)
at an Opacity between its Clip Threshold and the render's. The CPU's
alpha is 0 on the whole object and the pass wrote 1: 1.0 apart on 152
pixels at the Pixel rate under Sorted Blend and A-Buffer, on 1.92.0 too.
The probe now refuses, in the opaque pass of the two blended modes, a
material the split does not send through the z-pass whose probed Opacity
is under the threshold (`the material's Opacity is under the Alpha
Threshold in the opaque pass`): that material at every rate, and an
Opacity within the inert gate's 1e-4 of 1 under a threshold above it. A
see-through material is not asked -- its opaque pixels are the z-pass's,
cut by the same statement -- and under Transparency None nothing is.

**The plan signature.** The gate reads the see-through flag, and R78's
rule is that what a plan reads is in its signature: `_mat_sig` gained
`has_alpha`. Writing the test for that showed an older hole beside it. The
Clip Threshold is a literal of the Screen Door chain and was in no
signature: a material's Clip Threshold moved from 0.5 to 0.2 at Opacity
0.4 under a still scene was drawn by the plan of the first, and the driver
dropped all 152 pixels of the Ball where the CPU device draws it solid (on
1.92.0 too). It is in `_mat_sig` for the two alpha modes that read it; a
Blend material's two Clip Thresholds are still one plan.

**How it was checked.** A matrix was rendered on both devices before and
after: four transparency modes, ten rate and model rows, Opacity 0.3 / 0.6
/ 1.0, threshold 0 and 0.5, and for four of the rows the material also as
Alpha Clip, as Clip+Blend and flagged see-through -- 336 cases, 672
frames. Before, the two devices were apart in 2 cases (the Pixel-rate
Alpha Clip row under Sorted Blend and under A-Buffer, alpha 1.0); after,
in none. 44 cases moved, every one at Opacity 0.3 under the threshold: 18
under Screen Door, on both devices alike (the corner rows and their Alpha
Clip, Clip+Blend and flagged variants), and 26 under the two blended
modes -- 24 where a material left in the opaque pass on a corner row lost
its alpha, and the two Pixel-rate Alpha Clip rows, where only the driver's
frame moved, to the CPU's. Nothing moved under Transparency None, at
Opacity 0.6 or 1.0, or without a threshold.
`tests/test_r255_alpha_threshold.py` holds the above in 11 tests (A the
CPU device, B the GPU device, C outside Screen Door and the plan), each of
which fails on the tree of section 6b; seventeen mutants of the change --
the cutoff out of each road, after the levels, after the law, strict, the
pass's cutoff out at the corner rates or in the hoist or after its law,
the gate out, the gate asking see-through materials or the two modes it
does not belong to, strict, each signature field out or the Clip Threshold
in it for a Blend material -- each fail at least one of them.

**At the merge.** The base branch gained section 6c (the third reading and
the first field tests, `e9c8458`) while this one was up for review, and
both had been numbered 6c: this one is 6d. The two changes meet in
`core/render.py`, `gpu/shade.py`, `gpu/material.py` and
`tests/test_r255_principled.py` without touching the same statements, and
the merged code is the base's plus exactly this section's change. On the
merged tree `test_r255_alpha_threshold` passes its 221 checks,
`test_r255_principled` its 417 and `test_r255_realtime` its 1,016, the
seventeen mutants still each fail a test, and the whole suite stands at
16,510 checks passing with the same 32 needing the 1.89.0 zip
(16,542 in all). The count at the end of 6c is the tree before this
section.

## 6e. The rest of the alpha chain at every shading rate

6d answered for one statement and left the others under "Not proven": "the
rest of the pixel road's alpha chain at the corner rates", with a count for
each step and the remark that it "is more than one statement moved". This
section does it. The decision is 6d's -- these are per fragment at every
rate -- applied to every statement the pixel road runs on a fragment's
alpha.

**What was there.** `shade_batch`, after its lamps, ran in this order: the
clamped Opacity; the Blender Internal node's Transparency Fresnel, which
REPLACES the alpha by `fresnel_fac(N . V)`; its Transparency Specular
(`alpha = (1 - t) alpha + t`, t the specular the lamps accumulated times
the dial); the cutoff; the Edge Opacity blend (`(1 - |N . V|) ^ Fresnel
Power` toward the socket's value); `_alpha_law`; Shadows Only (the catcher:
rgb black, alpha the Opacity times the mean of the shadowing lamps' dark
fraction); Cast Only (alpha 0 for a camera ray); a discard mask; the
Blender Internal node's Object Color (rgb times the object's colour, and
alpha times its alpha under the Transparency panel); and, after the corner
light's own carry, the Env hole (rgb the world along the view ray, alpha
0). Its ALBEDO branch ran the clamp, the cutoff, the Model 3 alpha levels
and the law, and returned.

The demo Ball (152 pixels at 64 x 48), Device: CPU. Pixels of the frame's
alpha plane that differ between the Pixel rate and the Vertex rate, before
and now:

| the material's option | Screen Door | Transparency None | opaque pass, Sorted Blend / A-Buffer | now, all three |
| --- | --- | --- | --- | --- |
| Edge Opacity 0.1 (Halcyon Shader, Fresnel Power 3) | 9 | 0 | 151 | 0 |
| the same at Opacity 0.6 | 6 | 0 | 151 | 0 |
| Transparency Fresnel 2 | 66 | 0 | 152 | 0 |
| Transparency Specular 0.8 at Alpha 1 | 0 | 0 | 0 | 0 |
| Transparency Specular 0.8 at Alpha 0.3, the node's own highlight | 5 | 0 | 56 | 0 |
| Transparency Specular 1 at Alpha 0.3, Specular 2, Hardness 12 | 37 | 0 | 131 | 0 |
| Shadows Only | 136 | 136 | 136 | 0 |
| Cast Only | 152 | 152 | 152 | 0 |
| Object Color, Transparency on, the object's alpha 0.4 | 152 | 152 | 152 | 0 |
| an Env hole | 152 | 152 | 152 | 0 |

The other six corner rows of 6d -- the Face rate, a Gouraud and a Flat
material at the Pixel rate, PS1 Modulate and the DS decal there, the N64
blend at the Face rate -- gave the same counts: the corner road wrote one
alpha plane whatever the row. Three notes on the list this section
inherits. (1) Its "12 pixels" for Edge Opacity 0.1 is
reproduced at a Fresnel Power of 2; at the socket's default of 3 it is 9.
(2) Its Transparency Specular "showed no pixel" because it was tried at an
Alpha of 1, where the step is the identity; below 1 it moves pixels. (3)
It named neither the Object Color nor the Env hole, and it placed the
difference in "Screen Door's opaque pass and the alpha a hand-built
material writes in the opaque pass of the other two": the four steps
written AFTER the law -- the catcher, Cast Only, the object's alpha, the
hole -- differ under Transparency None as well. A Shadows Only floor at
the Vertex rate was an opaque black floor in every mode.

Two of the steps are a colour too. A hole's rgb at the corner rates was its
albedo times the sky its CORNERS saw, interpolated: 152 pixels of another
colour than the Pixel rate's, up to 0.92 apart at the Vertex rate and 1.54
at the Face rate. A catcher's black survived the plain product (a light of
zero times an albedo) and 17 of the 28 shading models that take the corner
road; the other eleven made a colour of it under Override Shader, since a
machine's combine is not a product:

| overridden model | rgb on the Ball, up to |
| --- | --- |
| DS highlight | 1.000 |
| Mega Drive shadow / highlight | 0.894 |
| decal by texel alpha, PSP add | 0.800 |
| N64 blend, DS toon, DS decal | 0.796, 0.794, 0.778 |
| Direct3D separate specular | 0.526 |
| Saturn add, PS2 highlight | 0.290, 0.263 |
| 3DO | 0.098 |

**Per fragment, and what that means for the lamps.** For the Fresnel, the
Edge blend, Cast Only, the object's alpha and the hole the pass has, or
can have, everything the statement reads at the pixel. Two statements read
the LAMPS, which the corner road asks at its corners only. The choice was
between interpolating what the corners saw and asking the lamps again at
the fragment, and it is the second, for the reason 6d gives and one
reason each. A catcher has nothing but its alpha: a floor of two triangles
that interpolated its four corners' shadow would catch nothing, at any
resolution. Transparency Specular is whether a fragment is there, decided
by the highlight AT it; the corners' highlight interpolated is the light
the polygon shows, which is the other thing. The consequence is said
plainly in the CHANGELOG: under Screen Door at a corner rate the kept
pixels follow the per-pixel highlight while the colour shows the corners'
one, as a cut-out's edge is sharp over interpolated light; and such a
material is lit twice. The highlight is the shading model's own (the
lamps are called with the model the material resolves to, as the pixel
road calls them), so a row with an overridden model is held to the pixel
road UNDER that model, not to the Pixel rate's frame: the tests send every
material down the pixel road by patching `combine.rate_for_model`
(`_pixel_road`), which for the Vertex and Face rates is the Pixel rate's
frame bit for bit and for a Gouraud material or a console combine is the
only pixel road there is.

**What was done.** `ShadeJob._alpha_chain(surf, ctx, st, extras, discard,
levels, bend)` is the pixel road's statements from the clamp to the
discard, verbatim and in order, returning the alpha and the catcher's
fragments. Both roads call it and `shade_batch` holds none of its
statements. Around it, four more pieces are one statement for both roads
where each road had, or would have needed, its own:

- `_bend`: the normal the lamps and the chain read -- the graph's, the
  face's under Normal Source: Face, a linked Displacement's bump. The
  albedo branch returned before it, so the two steps that read `N . V`
  would have read the interpolated normal. The chain is handed a `bend`
  it calls the moment a step reads one; the pixel road has bent already.
- `_lit`: the scatter-tree sample and the call of `light_surface`. The
  albedo pass comes through it for `extras` and drops the colour: the same
  call with the same arguments, so the same numbers at the same pixel (the
  sampling of soft shadows is keyed on the pixel, which the pass has).
- `_object_colour` and `_env_holes`: who is modulated and who is a hole,
  with the colour's half left to each caller.
- `_albedo_asks_lamps`: the albedo pass's own question, since asking is
  what the pixel rate costs. Never without a pixel (the Super FX plot
  reads an albedo at a face's centre and nobody reads that alpha); always
  for a catcher; for the highlight not under Transparency None, where the
  law forces the alpha after it, and not while every fragment's alpha is 1
  going in. That last rule leans on `(1 - t) * 1 + t == 1` in float32,
  which was checked for all 1,065,353,217 values of t in [0, 1] and holds
  for each (Sterbenz for t at or above a half; below it the rounding error
  of `1 - t` is at most a quarter ulp of 1, and the sum rounds back). The
  Blender Internal node's Transparency Specular is 1 by default, so
  without the rule an opaque material with the Transparency panel on is
  lit per pixel for nothing.

The Model 3 alpha levels are the one step that is the corner road's and
not the pixel road's. They stay where 6d put them -- after the cutoff --
and before the Edge blend: the option's own words are that it quantises
the material's Opacity to the header's 5-bit alpha, and the blend at the
silhouette is no part of that register. That the pixel road has none is as
found, and is listed below.

The colour of a catcher and of a hole needed a way out of the pass, which
returns an albedo and an alpha. `ShadeJob._final(ctx, mask, rgb)` marks, at
the batch's pixels, the fragments the pass has finished and their colour
(two frame-sized buffers, made by the first batch that needs them); and
`_shade_interpolated` writes those over its product or its combine, after
it has written the light passes, which therefore are what they were. The
albedo itself is not touched: the Color pass of a catcher is its albedo.

**Batches.** `_shade_interpolated` shades every corner-rate fragment's
albedo in one `_shade_chunked` call, whose chunks cut across materials;
the pixel road (`_shade_all`) shades one material per chunked call and,
when a material is cut or the frame is banded, builds a Bump node's
gradient fields first so that no chunk boundary cuts them. The albedo pass
evaluated Bump nodes all along and threw the normal away. With the normal
read, the cut shows: the demo Ball as a bumped Edge Opacity material under
a chunk floor of 32 fragments (four batches) had 8 of its 152 pixels at
another alpha than the Pixel rate's. So a material whose alpha may read
the bent normal or the lamps is dispatched as the pixel road dispatches
it: `_shade_material` is the pixel road's loop body, moved out and called
by both, and `ShadeJob.shade` skips the material in the shared call
(`rate_skip`). Which materials is read from the node tree before anything
is evaluated (`core/scene.alpha_reads_past_opacity`: an Edge Opacity
socket linked or off 1; a Transparency Fresnel or Specular linked or set,
under the Blender Internal node's Transparency panel; Shadows Only; node
groups included). The predicate decides batching only. Which statements
run is decided by the chain from the evaluated surface, so a material the
predicate misses is shaded by the same statements in the shared chunks,
and one it names needlessly costs its own call. Every other material's
fragments are in the shared chunks, cut exactly where they were.

**The frame pass.** Five of the seven options were refused by name before
this -- an Edge Opacity by the inert gate (outside Transparency None), a
catcher and Cast Only by the plan, an Object Color alpha and an Env hole by
the probe -- so on Device: GPU the frame was the CPU's, wrong at the
corner rates then and right now, with nothing to change on that side. The
Blender Internal node's two transparency dials were not refused, which is
the item "Not proven" kept beside this one, and they are one item more
than it knew:

| on the driver, against the CPU's pixel road | 1.92.0 | 6d | now |
| --- | --- | --- | --- |
| Transparency Fresnel 2, Screen Door, Pixel rate | 66 px, alpha 1.0 apart | the same | refused, the CPU's frame |
| ... Vertex rate | agrees with the CPU's corner road, which was 66 px from its own pixel road | the same | refused, the CPU's frame |
| Transparency Fresnel 2, opaque pass of Sorted Blend, Pixel rate | 152 px, up to 0.75 | the same | refused |
| Transparency Specular 1 at Alpha 0.3, wide highlight, Screen Door, Pixel rate | 37 px, alpha 1.0 apart | the same | refused |
| ... at the node's own highlight (Specular 0.5, Hardness 50) | 6 px | 6 px | refused |

(1.92.0 measured on the release tree with a probe of its own, no helper
newer than it.) The frame pass carries both terms in its transparent
LAYERS and nowhere else: its Screen Door chain stipples the Opacity, and
outside Screen Door it writes no alpha. Leaving the pass alone would have
turned a disagreement at the Pixel rate into one at every rate the moment
the CPU's corner road ran the chain. The probe refuses instead
(`the material's Transparency Fresnel replaces its alpha per pixel, and
the frame pass carries that term in its transparent layers alone`; the
same sentence for Transparency Specular turning its highlights opaque):
for a Fresnel off 0, and for a Transparency Specular above 0 under an
Opacity below 1 or over a Fresnel. Refused and not carried, because an
alpha per pixel under an ordered compare is the cliff the probe refuses a
linked Opacity for a few lines further down: the stipple keeps or drops a
pixel on the last bit of the alpha, and a driver's last bit is its own.
The gate is the camera pass's: not under Transparency None, where both
devices force the alpha; not for a layer or a hit pass; and in the blended
modes not for a material the split knows is see-through, whose fragments
are layers there -- under Screen Door there is no split and it is asked.
Everything the gate reads is in the plan's signature already (the graph's
sockets, the see-through flag, the transparency mode): a dial moved under
a still scene is a new plan, pinned by a test.

**How it was checked.**

- `tests/test_r255_alpha_chain.py`: 20 tests. A1 to A8, one per step:
  the Pixel rate's alpha plane to the bit at the seven corner rows of 6d
  (and for the lamps' steps the pixel road under each row's own model),
  the colour where the step has one, the modes it reaches, and pins of
  what did not move. A2 holds the bent normal three ways (Normal Source:
  Face, a Bump node, a linked Displacement) in the opaque pass of Sorted
  Blend, where the frame's alpha is the chain's own number on every pixel
  -- under Screen Door the stipple hid a normal that was another one on
  all 152. A9 holds the chain on made-up fragments, one statement to its
  place at a time. A10 holds that the statements stand once. A11 counts
  the albedo pass's calls of the lamps: once, at the Ball's own 152
  fragments, where a step needs them, never otherwise. A12 cuts the Ball
  into four batches. A13 to A16: the decal combines, a discard mask filed
  by hand, the light passes, and bands and supersampling (every band of a
  catcher, a hole and a bumped Edge Opacity is the whole frame's rows to
  the bit, at one sample a pixel and at four). B1 to B4: the frame pass refuses what it does
  not carry, both dials by name, a moved dial is a new plan, and a
  material out of the frame or met by a mirror's ray costs the frame
  nothing.
- On the tree of 6d: every one of the 20 fails -- 259 checks -- and each of
  the 150 checks marked "(unchanged)" passes. (Thirteen more pass there
  unmarked: three that only say the Ball is where the counts assume, and
  rows of a sweep that were right by their nature -- the Pixel rate's own
  row on Device: GPU, and two frames under the DS decal whose integers
  hid a refusal that was missing.)
- 102 mutants of the change (`core/render.py`, `core/scene.py`,
  `gpu/shade.py`), each run against this module and 6d's. 101 fail a
  check. Two of the 102 change no number a frame can hold, and are named
  for it: the discard written before Cast Only instead of after (both
  write zeros; it fails only the check that reads the chain's order from
  its text), and the gate asking layer passes too, which nothing fails (a
  layer is only ever probed for a material the split calls see-through, in
  a blended mode, which is the gate's own exemption; the word stays in the
  condition because that is where the rule is read). The first run of the
  set left seven standing, and each was a test that could not fail or a
  statement that did nothing: the Edge blend's exponent was never held off
  1; "Object Color without Transparency leaves the alpha" was checked as
  non-zero where it had to be 1; the predicate's linked Edge Opacity was
  tested on a socket that was also off 1; nothing held that a material
  which does not ask stays in the shared chunks; a reset of the finish
  before the pass was dead beside the one after it, and is gone; and the
  gate's "not for a hit pass" had no test at all (B4 is that test).
- Neutrality: 2,112 frames that use none of the options, the same bytes on
  the tree of 6d and on this one -- under "Neutrality" below.
- The whole suite, with glslangValidator 15.1 installed for this section
  (it was not on the machine for the baseline run of 6d's tree, which was
  16,384 passing and the same 32 failing): the count is in the CHANGELOG
  entry.

**At the merge.** The base branch gained section 6c, and with it the note
that closes 6d (`e9c8458`, merged there as `4537398`), while this section
was being written: it had been numbered 6d and is 6e. The two changes meet
in `core/render.py` and `gpu/shade.py` without touching the same
statements, and the merged code is the base's plus exactly this section's
change: in each of the seven code and test files it touches, the lines
added and removed against `4537398` are the lines added and removed against
`9d0e970`. On the merged tree `test_r255_alpha_chain` passes its 468 checks
and `test_r255_alpha_threshold` its 221 (under Python 3.13 with NumPy 2.5,
and under Python 3.11 with NumPy 2.4 as well), `test_r255_principled` its
417, `test_r255_realtime` its 1,016 and `test_r253_review` its 847; on
`4537398` itself the new module fails as it did on `9d0e970`, all 20 tests
and the same 259 checks; 101 of the 102 mutants fail a check and the one
that stood stands; the 2,112 frames of "Neutrality" were rendered again, on
`4537398` and on the merged tree, and are the same bytes; and the whole
suite stands at 16,978 checks passing with the same 32 needing the 1.89.0
zip (17,010 in all). The counts above this note are the tree before the
merge.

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
- Section 6d changes Device: CPU frames, the one place this round does: a
  material whose Opacity is under a set Alpha Threshold, on the corner
  road. With the threshold at 0 (the default, and every shipped preset)
  the statement is not reached and no frame moves; a material at or above
  the threshold is the frame without one, bit for bit, at every rate; the
  pixel road and the punch-through z-pass call the statement they had.
- Section 6e changes Device: CPU frames for a material that has one of its
  seven options, on the corner road, and Device: GPU frames by sending a
  Transparency Fresnel or Specular material to the CPU. Nothing else:
  **2,112 frames that use none of the options are the same bytes on the
  tree of 6d and on this one.** The demo scene under each of the 121
  presets at 96 x 72, and under every third with the Ball see-through and
  with it textured (203 frames); a matrix of the four transparency modes,
  the three rates, the material's own model and eleven overridden ones
  (Gouraud, Flat, PS1 Modulate, the three decals, the Saturn's add, the
  PS2 and Direct3D highlights, the Mega Drive, DS toon), and twelve
  materials -- opaque, see-through, flagged see-through, textured, bumped,
  a Blender Internal node with its panel off and on (Transparency Specular
  0), Alpha Clip, Clip+Blend, a Model 3 node with its alpha levels, a PS1
  node, no graph at all -- with an Alpha Threshold of 0.5 for three of them
  (1,680 frames); 19 frames at 320 x 240 and supersampled, which the pixel
  road and the albedo pass each cut into batches; and 105 frames on
  Device: GPU, 90 of which shade on the driver, with their verdicts. The
  pixel road's statements moved into `_alpha_chain`, `_bend`, `_lit`,
  `_object_colour`, `_env_holes` and `_shade_material` as they stood.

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
`tests/test_r255_principled.py`: 17 tests, 371 checks, sections P to R (the
Principled BSDF and its fences, the blends that refuse and the ones that
still engage, a Principled scene and a two-sided one on the real-time
road). `tests/test_r255_alpha_threshold.py` (section 6d): 11 tests, 221
checks where glslangValidator is installed (220 and a note where it is
not), sections A to C (the CPU device, the GPU device, outside Screen Door
and the plan). `test_p4` keeps its four Alpha Threshold rows -- they hold
that the two devices agree -- and its comment now says on what. All three
registered in `tests/run_all.py`. Where glslangValidator is on
the machine `test_l6`, `test_l7`, `test_p4` and `test_b2` compile what
they generate with it, and the stand-in's shader door asks it; where it is
not, they say so in a note and hold the five fixed texts by digest. The
full suite on this tree: the count and the result are in the CHANGELOG
entry.

Section 6e moved two pins of the code's STRUCTURE, each of which read
`shade_batch`'s text for a statement that now stands in `_alpha_chain`,
and neither of which lost what it holds. `test_corner_road_alpha_law` of
`tests/test_r253_review.py` counted two calls of `_alpha_law`, one a
road: it counts the chain's one call and `shade_batch`'s two calls of the
chain. `test_a6` of `tests/test_r255_alpha_threshold.py` read the cutoff's
place in each road: it reads its place in the chain (before the levels,
the Edge blend and the law), that each road runs the chain once, and that
neither tests the threshold on its own. `tests/test_r255_alpha_chain.py`
(section 6e): 20 tests, 468 checks, sections A (the CPU device) and B
(the GPU device); it generates no shader text, so it has nothing to hand
the reference compiler. Registered in `tests/run_all.py`.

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
- **A leaf's own linked socket is still the probe's.** 5c reads BLENDS from
  the tree. A Diffuse BSDF's linked Roughness, a Specular BSDF's linked
  Specular colour and a master shader's linked socket inside a blend (where
  no per-pixel chain is emitted for it) are still held to sixteen fragments,
  and `plan_frame`'s cache keeps the bake for later views. The structural
  answer is the Principled emitter's, per node: refuse the link from the
  socket, or carry it per pixel.
- **Alpha Threshold at the corner rates** was this list's question about
  the CPU's pictures; section 6d answers it, and it is not left.
- **The rest of the pixel road's alpha chain at the corner rates** and
  **Transparency Fresnel under Screen Door on Device: GPU** were this
  list's next two items; section 6e does the first and closes the second
  by the refusal it named, and neither is left.
- **The Model 3 alpha levels are the corner road's alone.** The chain's
  `levels` argument is the one statement of 6e's chain that only one road
  runs, and that is as found, not as decided: under Sorted Blend and
  A-Buffer a Model 3 material below Opacity 1 is see-through, its layers
  shade on the pixel road, and the demo Ball at Opacity 0.49 with the
  option on is the frame with it off (no pixel of 152 differs), where the
  level is 0.5 and 152 pixels differ from that. As old as the option
  (R252). It is the mirror of 6e -- a statement of the corner road the
  pixel road lacks -- and passing `levels=True` on the pixel road is the
  whole fix: the frame pass plans no layer for a console model (it lights
  per pixel and has no such formula), so those layers are the CPU's on
  both devices already. Left because it moves the blended modes' pictures,
  which nothing in this section touches.
- **The gates of 6e read the probe**, like the Alpha Threshold gate of 6d
  below and for the same reason: sixteen fragments. A LINKED Transparency
  Fresnel or Specular that reads 0 at all sixteen and something else
  elsewhere engages. Not a new kind of hole (the standing item above about
  a leaf's own linked socket), and the plan's signature holds the graph,
  so a dial that is moved re-plans.
- **A Blender Internal material with its Transparency panel on, under
  Screen Door, on Device: GPU.** Its Transparency Specular is 1 by default,
  so below an Alpha of 1 the gate of 6e refuses it and the frame shades on
  the CPU: correct, and a road such a scene did not take before. Carrying
  the two terms in `_stipple_alpha_lines` is three lines the layer branch
  already has, plus a per-pixel highlight the corner-rate pass does not
  compute; what it cannot have is the simulator's last bit on a driver,
  and under an ordered compare that bit is a pixel.
- **The light passes of a hole and of a catcher at the corner rates.** 6e
  finishes their BEAUTY and leaves the passes as they were. For an Env
  hole those are the corner road's product, its albedo times the sky its
  corners saw (the corner light pass writes the world into the hole's
  corners); the pixel road reports the lit surface behind the hole
  instead. Neither is a pass of the hole.
- **A material lit twice.** A catcher, and a Transparency Specular material
  that can turn a pixel opaque, pay the pixel rate's lamps for their alpha
  on top of the corner rate's for their colour. The lamps are asked
  through `light_surface` whole, colour and all, because one door is what
  keeps the two roads' numbers the same; a door that returned the side
  channels alone would be the second copy this section exists to remove.
- **The Alpha Threshold gate of 6d reads the probe.** Like the inert gate
  it stands behind, it asks the sixteen probed fragments: a linked Opacity
  that an export did not flag, reading at or above the threshold there
  and under it elsewhere, engages. Not a new kind of hole -- such a
  material's alpha was already off wherever its Opacity is not 1 -- and
  the standing one of the item above about a leaf's own linked socket.
- **A Coded Shader's `discard` does not reach the frame.** Found building
  a probe for the items above, and as old as the node: the compiler
  returns the discard mask and the Code node hands it on
  (`outs['__discard']`), but `shade_batch` and the frame probe look for
  it with `ev.cache.get('__discard')`, and the evaluator's cache is keyed
  by (node, output) alone. 142 of the Ball's 152 fragments discard in the
  program (`if (vUV.x > 0.5) discard;` feeding a Diffuse Color) and the
  CPU device's frame cuts the alpha of none; the probe's "the material
  discards fragments" refusal cannot fire for the same reason.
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
`SHADER_COMPOSITORS`, `lobe_vote_gate`, the stipple's alpha lines -- the
same at every rate since 6d),
`gpu/sky.py` and `core/sky.py` (one key each), `core/nodeeval.py` (the ramp
signature), `core/texture.py` (two slots), `gpu/chain.py`
(one note, the list of CPU stages), `gpu/ink.py` (two notes), `preview.py`
(the slice, arming, the poll, the guard, the scrub, `blit_rect`,
`_parked_is_wanted`), `engine.py` (`_classify_updates(parked)`, the blit, the
clock), `export.py` (`_camera_bound`, `object_is_camera`, `hair_eye`,
`export_clock_into`), `compat.py` (the pixel cache), `core/render.py`
(`view_setup`, `_object_bounds`, the texture cache, the per-object tables,
the raster mark, the G-buffer cache key, and for 6d `ShadeJob._alpha_cutoff`
with its three callers), `core/raster.py`, `core/mathx.py`,
`core/lights.py`, `core/softmap.py` (section 4), `core/post.py` (the CPU
stage list), `core/settings.py`, `core/signal_era.py`, `presets/library.py`,
`properties.py`, `ui.py` (the setting and its line),
`tests/test_r255_realtime.py`, `tests/test_r255_principled.py` and
`tests/test_r255_alpha_threshold.py` (new),
`tests/fakedevice.py`, `tests/test_render.py`, `tests/test_r253_review.py`
(the three pins above), `tests/run_all.py`, this file. For 6d,
`gpu/shade.py` also holds the probe's Alpha Threshold gate and the two
fields `_mat_sig` gained. For 6e: `core/render.py` (`ShadeJob._alpha_chain`,
`_bend`, `_sss_entry`, `_lit`, `_albedo_asks_lamps`, `_object_colour`,
`_env_holes`, `_final`, the albedo branch of `shade_batch`, `rate_skip` in
`shade`, `_shade_material` out of `_shade_all`, `_late_alpha_materials`
and the finish in `_shade_interpolated`), `core/scene.py`
(`alpha_reads_past_opacity`), `gpu/shade.py` (the probe's gate for the two
transparency dials), `tests/test_r255_alpha_chain.py` (new),
`tests/test_r255_alpha_threshold.py` and `tests/test_r253_review.py` (one
pin each, above), `tests/run_all.py`.
