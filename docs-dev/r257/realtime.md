# R257 -- the real-time road on a real driver

The request: "Create an offshoot branch of the real time branch and try to
finish the work." The real-time branch is R255 (1.93.0, "the rendered
viewport navigates in real time"), whose goal was the user's: "I want this
running at full speed, full power, max res". R255 ended on a list of what
it had not proven and what was left (`docs-dev/r255/realtime.md`, "Not
proven, and what is left"). Its first line was that no driver had drawn
the road. This round started there: it merged the two rounds that had
branched from R255 (R256's empty-side blends, filed under 1.93.0, and its
Principled maps, 1.94.0), drove the road on a driver, preset by preset,
and fixed what it found.

**Roads checked, and the one that was not.** This session had a Blender
5.3.1 binary and an X server with no graphics card: Xvfb, OpenGL 4.5 core
on Mesa's llvmpipe (LLVM 20.1.2, a software rasteriser, 256-bit vectors).
Every sweep number below comes from a real Blender running the add-on in a
real rendered viewport (a 1147 x 786 region at Preview Scale 4, so a kit
draws 286 x 196, where a run does not say otherwise), driven by a script
that applies a configuration, waits for the refine at rest, orbits the
view through eleven motion frames and parks it again (the parked refine
runs the audit). The probes and comparisons of sections 3g, 3j and 3k, and
Run Self Test's table of GPU stages, ran in the same Blender, by script.
No hardware driver was attached: what NVIDIA, AMD, Intel or Apple drivers
do with the same calls is still unmeasured, and the trial, the audits and
the slow valve are still what stands between such a driver and a wrong
picture. The headless suite (`tests/fakedevice`, the GLSL front-end's
simulator) carries everything the driver runs could not isolate.

Machine: four cores shared with other jobs, 15 GB of memory, Python 3.13 in
the suite, Blender's own Python in the viewport.

On Device: CPU no picture changes. On Device: GPU no picture at F12 or at
rest changes either, except where the GPU device drew another picture than
the CPU device. The round's review found two such cases: geometry sunk
below a Mode 7 floor, and a render region with the outline on (section 3g).
A third needs a driver that refuses a post stage one of its working
targets: five stages then drew over an old picture (section 3g). Two more
are OpenGL's, in the way Blender binds textures there. The GPU's ink drew 9
of the 15 inked presets wrong, 6 of them black (section 3j). The GPU's
rasteriser now and then read an earlier frame's triangle lists, or none
(section 3k). Every preset's final frame has the same bits before and after
this round, on both devices, in two runs (section "Neutrality"), on the
suite's fake driver. That driver binds samplers by name and keeps no cache
of its binds, so it never drew either OpenGL failure. What changes is which
frames the hardware redraws while the view moves, and how fast a
palette-cell frame draws.

## 1. The first run: Blender's startup scene never armed

- **What a user would have seen.** Open Blender, set the engine to Halcyon
  and the device to GPU, look through the rendered viewport and orbit: the
  view fell to drafts and stayed there. The Performance panel said `this
  frame navigates on drafts (only 1% of the frame shows geometry, too little
  to try the hardware against; a frame with more in view arms)`, at rest and
  after every orbit. Nothing in that scene arms the road.
- **What was wrong.** The trial learns the driver's orientation (which
  winding is front, whether the target is upside down) from the first frame
  it tries, and 1.93.0 waited for a frame where 5 % of the pixels show
  geometry (`COVER_MIN`). The startup cube is 1 % of a rendered viewport.
  The same rule measured every share against the whole frame, so a small
  object on a wide sky could have passed the trial with every one of its
  pixels on the wrong triangle, and a frame with a known orientation was
  asked nothing at all about its coverage.
- **What it does now.** Every share the trial and the audits take is taken
  twice: over the whole frame (`IDS_SHARE`, `TRIAL_SHARE`, as before) and
  over the pixels where the CPU's G-buffer shows a triangle (`COVER_SHARE`,
  5 %). A frame with fewer than 64 such pixels (`COVER_MIN_PX`) proves
  nothing and is nobody's verdict: the next refine asks again. The
  orientation is the first candidate on llvmpipe, `(front_cw=False,
  yflip=1)`, in every measurement this round took.
- **Measured.** The same scene armed at the first refine: two orbits, 60
  frames drawn by the hardware at 7 to 11 ms each (CPU preparation 1.7 to
  2.5 ms, the driver 5.7 to 8.3 ms), both audits passed at the rests that
  followed. Tests: `test_r257_realtime` B1 (a 2 % subject arms in a fresh
  session), B2 (a third of a small subject's pixels on the wrong triangle,
  under 2 % of the frame, is caught), B3 (the same for its shading).

## 2. Every preset on the driver

The library has 121 presets, DEFAULT among them. Each was applied in turn
in one Blender session through Apply Preset, which returns every Halcyon
setting to its default first. Blender's own defaults made a 122nd
configuration. Before each configuration the sweep also put every Halcyon
setting back to its default, and the film's transparency too: that is a
render setting, and the first sweep let one preset's transparent film leak
into the six configurations after it (four refused for it).

The scene is Blender's startup scene over an 8 m ground plane: the cube
with its default Principled material, the camera and the lamp. It is seen
from a view distance of 6, so the geometry covers 31,038 of the kit's
56,056 pixels. Each configuration runs the refine at rest (the trial),
eleven motion frames 4 degrees apart, and the park (the audit at the next
rest). The same sweep ran on the tree this round started from.

| | armed | still armed after the audit | refused |
|---|---|---|---|
| the tree this round started from (1.94.0) | 60 | 59 | 62 |
| this tree (1.95.0) | 78 | 78 | 44 |

Eighteen configurations arm on this tree that did not on the one it started
from: BLENDER_241, BLENDER_INTERNAL, GAMECUBE, LIGHTWAVE_56, MSX1, PAL_TV,
PS2, PSX, PSX_HIRES, RENDERWARE_GC, RENDERWARE_PS2, RENDERWARE_XBOX,
SGI_BROADCAST, SVIDEO, VOODOO, VOODOO2, WII and XBOX. None that armed there
refuses here, and all 78 stayed armed through the audit at the next rest;
on the tree before, C64 armed and then stood down, at 811 ms a moving
frame. The 44 that still refuse are under *Not proven, and what is left*,
each with the panel's reason.

The moving frames were timed in the first of the two whole sweeps with the
bind door (section 3k), on a machine doing nothing else, and the counts
above are that run's; the second ran beside a core kept busy and armed the
same 78. Taking each armed configuration's median moving frame, the 78 had
a median of 9.8 ms (CPU preparation 3.0 ms, the driver 6.8 ms) and a 90th
percentile of 24.8 ms. Seven were over the 25 ms budget at their median,
in ms: LIGHTSCAPE 26, ZX_SPECTRUM 29, PAL_TV 29, MSX1 33, BRYCE_STILL 37,
VIDEO_CD 38 and C64 134. No recorded moving frame (the last eight of each
orbit) reached the 200 ms valve, and none stood down.

At the viewport's full 1147 x 786 (Preview Scale 1), the moving frame
under Blender's defaults took 77 ms (21 ms at Preview Scale 2, 10 ms at
4), and those of DREAMCAST, GAMECUBE, PSX, SATURN, WIN95 and XBOX 49 to
77 ms, of which the CPU's preparation was 2 to 7 ms: at that size llvmpipe
fills about 900,000 pixels a pass on four CPU cores, which says nothing
about a card. On the sweep's heavy scene (the startup scene with sixty
spheres, cubes and tori added, 42,494 triangles), Blender's defaults,
QUAKE_SW and XBOX arm at 45 to 47 ms a moving frame on llvmpipe;
DREAMCAST, GAMECUBE, PSX, SATURN and WIN95 refuse by name, the corner
light costing 28 to 64 ms of CPU work a frame, and N64 for its coverage
anti-aliasing.

**What the driver answered from R255's list.**

- *The fill rule on shared edges.* Of 46 trial measurements in the first
  sweep, 43 found the hardware's triangle ids identical to the CPU's on
  every covered pixel (about 31,000 of 56,056) and 3 found one pixel apart
  (D3D_RETAIL_1997, GBA_MODE5, THREEDO). The final sweep took 61 such
  measurements on this tree: 53 identical, and 8 one pixel apart in about
  31,000 (the three above, and GAMECUBE, PSX, RENDERWARE_GC,
  RENDERWARE_XBOX and XBOX, all among the configurations this round
  armed). At the viewport's full size DREAMCAST, GAMECUBE, SATURN, WIN95
  and XBOX were 1 to 12 pixels apart in about 499,000 covered, and PSX 2
  in 117,074. The barycentrics agree to 7e-7 at the 99th percentile at
  286 x 196 and to 1.2e-6 at full size. All of this is Blender's startup
  scene. On the heavy scene of section 2 (42,494 triangles, 286 x 196) the
  ids were 35 pixels apart in 46,053 covered under Blender's defaults and
  QUAKE_SW, and 28 in 46,183 under XBOX, the barycentrics within 2.0e-5
  and 2.4e-4 (XBOX) at the 99th percentile; why was not looked into. Even
  35 pixels is far inside the trial's 2 %.
- *`depth_write: ANY`, `no_perspective`, a written depth halved for the far
  plane.* Honoured by OpenGL on llvmpipe: the ids pass, the screen-linear
  pass and the painter's pass all reproduced the CPU's G-buffer, and the
  depth encodings of section 3d rest on the written depth being exact.
- *What forty full-screen passes cost.* On llvmpipe, the timings above: at
  286 x 196 a median of 9.8 ms over the 78 armed configurations, seven of
  them past the 25 ms budget and C64 far past it (section 3e), none at the
  valve; at the full 1147 x 786, 49 to 77 ms.
- *Not measured:* 1920 x 1080 on any driver (llvmpipe is a CPU; its time at
  full size says nothing about a card), and whether the zero-delay timer
  runs before the redraw it feeds.
- *Not on the list:* the sweep's black-frame guards led to a flaw in
  Blender's own sampler binds on OpenGL, which made the GPU's ink wrong for
  9 of the 15 inked presets, at F12 too (section 3j). Refusals that gave
  no reason, in later sweeps, led to a second: Blender's cache of texture
  binds there now and then left the GPU's rasteriser reading an earlier
  frame's triangle lists, or none (section 3k).

## 3. What changed

### 3a. What a frame proves

Section 1. `gpu/realtime.py`: `COVER_MIN_PX`, `COVER_SHARE`,
`_ids_cover_share`, `_cover_share`, `_picture_verdict`; the trial's
orientation search ranks candidates by the covered share first, and the
`'view'` verdict counts pixels instead of a fraction of the frame.

### 3b. Half-way cases round to even

The vertex stage snapped a corner with `floor(s / grid + 0.5)` and the
fragment stage rounded a depth to the z-buffer's steps with
`floor(d * q + 0.5)`: half up. `core/raster` rounds both with `np.round`,
half to even, so a corner exactly half-way between two grid points went one
pixel apart, and a depth exactly half-way between two steps compared
against a different neighbour. Both are `roundEven` now. Tests: C1 (every
corner half-way between grid points, at grids of 0.5, 1 and 2 pixels,
through the vertex program itself), C2 (every depth half-way between steps
at 8, 12 and 16 bits). No driver measurement isolates it: the startup
scene puts no corner exactly half-way, and the lone pixels the sweeps
show are another thing, ties on edges two triangles share (section 2).

### 3c. Near Clip: Reject and the ordering table's size limit are drawn

- **What a user saw.** PSX, PSX_HIRES, PS2, GTA_PS2 and RENDERWARE_PS2
  navigated on drafts: `Near Clip: Reject (whole-triangle rejection)` and
  `the ordering table's polygon size limit` were refused by name.
- **What it does now.** Both drop WHOLE triangles by where the camera puts
  them. Which ones is decided per frame on the CPU by `core/raster`'s own
  functions (`frame_drops`): `reject_mask` itself for the rejection, and for
  the size limit the bounding box of what each triangle EMITS after the
  near and guard clips, snapped and shifted -- `_clip_to_screen` for a
  triangle no clipper touches (the same float32 statements, element for
  element) and `build_screen_tris` itself for the few that a clipper cuts.
  The verdicts ride to the vertex stage as a texture read by triangle id
  (`_TAIL_D`, two more programs, `HAL_RT_IDS_D` and `HAL_RT_LIN_D`); a
  dropped triangle leaves the clip volume whole, as the ordering table's far
  bucket does. A painter's frame folds the same verdicts into its order
  texture.
- **Measured.** On the driver PSX and PSX_HIRES arm (PSX: one pixel of
  30,988 on another triangle, shading exact, moving frames 11 to 25 ms,
  median 13, in section 2's run); the three PS2 presets moved on to their
  next refusal (section 3g). Tests: A1 (the drops are the camera raster's
  own on 4,000 random triangles of every kind -- in front, behind, across
  the near plane, beside and across the guard band, from a speck to a
  field -- at four pairs of snap (0, 1 or 2 pixels) and pixel centre (0 or
  0.5), under Reject, the size limit and both), A2 and A3 (a rejecting and
  a size-limited frame replay the frame at rest at four cameras, the drops
  counted), A4 (the six programs pass the driver's rules).

### 3d. The depth encodings are compared as codes

- **What a user saw.** The Xbox, GameCube, Wii and 3dfx looks (XBOX,
  RENDERWARE_XBOX, GAMECUBE, WII, RENDERWARE_GC, VOODOO, VOODOO2) refused by
  name: `the W_FIXED depth encoding`, `the GC_14E2 depth encoding`, `the
  VOODOO_W16 depth encoding`.
- **What it does now.** With an encoding, the z-buffer pass writes the
  encoding's CODE as its depth, so the hardware's depth test compares what
  `core/raster`'s fill compares. The code is the kernel road's own
  `hal_zkey` (`gpu/craster`, cut from its text by `_zkey_source`: one copy
  of the arithmetic for both GPU roads) of the fragment's NDC z and 1/w,
  under the camera's own near, range and steps (`Kit._zenc`, through
  `raster.encoding_uniforms`, with near and far derived from the projection
  exactly as `core/render` derives them, and an orthographic camera under a
  W encoding taking LINEAR by the render's own rule). The depth written is
  the integer times a power of two (`zk_scale`): exact in float32, every
  code below the clear's 1.0, and distinct codes stay distinct in a 24-bit
  unorm buffer wherever the codes fit 23 bits (N64_FLOAT18, VOODOO_W16,
  W_FIXED below 24 bits). Equal codes tie, and the depth test's LESS keeps
  the first-drawn, lowest triangle: the fill's own tie rule.
- **Measured.** Thirteen configurations on the driver, all armed: XBOX and
  RENDERWARE_XBOX whole, and GAMECUBE, WII, VOODOO, VOODOO2, RENDERWARE_GC
  with their framebuffer formats off (those were the next refusal, section
  3g), and the default scene under N64_FLOAT18, GC_14E2, GC_12E4, W_FIXED
  at 24 and at 10 bits, and VOODOO_W16. Moving frames 9 to 26 ms (medians
  11 to 19), CPU preparation and driver together. Tests: D1 (the pass's
  code against `raster.encode_depth` on 4,000 depths for every encoding:
  zero apart), D2 (a frame under each encoding replays the frame at rest
  at three cameras, every draw naming its encoding), D3 (the scale keeps
  codes apart and under the clear), D4 (orthographic takes LINEAR as the
  render does), D5 (a 10-bit W buffer, whose ties decide whole surfaces,
  replays its own ties at three cameras; LINEAR at 10 bits is another
  picture at each).

### 3e. The palette cells: one fetch per pixel

- **What a user saw.** In the round's first sweep, which ran the tree this
  round started from, C64 armed, then stood down: `a moving frame takes
  972 ms at 286x196 on this machine, which holds the interface` (690 to
  1,021 ms of driver time a frame). MSX1, the same cell stage, was refused
  on C64's verdict: a frame structure that stood down stays refused for
  the session.
- **What was wrong.** `CELLS_FIT` (gpu/stages_palette.py) fetched, perturbed
  and rounded every pixel of a cell inside the loop over the candidate
  colour sets, and fetched each set's colours inside the loop over the
  pixels: a C64 multicolour cell is 560 sets x 32 pixels x 6 fetches.
- **What it does now.** The cell's pixels are fetched, perturbed and
  rounded once, and each set's colours once per set. The same integers in
  the same sums: a reordering, not a change of the arithmetic (the stage
  is still validated EXACT).
- **Measured.** On the driver C64's moving frames now take 113 to 184 ms
  of driver time (117 to 188 ms with the CPU's preparation, the idle run
  of section 2), MSX1's 22 to 30 ms (25 to 34 ms whole) and ZX_SPECTRUM's
  23 to 32 ms (26 to 37 ms whole). All three arm and stay armed through
  the audits, all three past the 25 ms budget on llvmpipe at their median,
  and inside the 200 ms valve.

### 3f. NOISE at a bit depth is the level snap

- **What a user saw.** BLENDER_241 and BLENDER_INTERNAL refused: `colour
  depth (the NOISE dither runs on the CPU)`.
- **What was wrong.** Nothing on the GPU side: the CPU's NOISE at a bit
  depth (`post.reduce_depth` -> `DI.ordered_bits`) has no threshold map --
  `DI.threshold_map` knows `N64_NOISE` and the ordered matrices, not
  `NOISE` -- so it draws the plain level snap, bit for bit, on every bit
  depth. An older pin (`test_r251_post_palette`) called it a seeded stream
  that only the CPU could draw; the palette road's NOISE
  (`DI.noise_dither`, at 8 and 4 bits and the fixed palettes) is one, and
  is still refused by name.
- **What it does now.** `chain.quant_refusal` lets NOISE at a bit depth
  through to the QUANT stage, which draws the CPU's level table. Whether
  NOISE SHOULD draw noise at a bit depth is a question for the look, not for
  this round: changing it changes two presets' pictures on both devices.
  Tests: E1 (the CPU's NOISE is `snap_bits` to the bit at all six bit
  depths, and stays on the GPU at each), E2 (a NOISE frame at 16 bits arms
  and replays the frame at rest), and the changed pin.

### 3g. The framebuffer formats pack on the GPU

- **What a user saw.** Once the depth encodings drew, GAMECUBE, WII,
  RENDERWARE_GC, VOODOO and VOODOO2 were refused with `framebuffer format
  runs on the CPU`, and so were PS2, RENDERWARE_PS2 and GTA_PS2 once their
  near clip drew. A 16-bit buffer truncates the opaque frame too:
  `core/render` packed it on the CPU (`framebuffer_pack_frame`), which
  released the resident frame by name. On Device: GPU the post chain then
  started from an uploaded picture.
- **What it does now.** The `FB_PACK` stage (`gpu/stages_fb.py`) is
  `core/dither.fb_pack8` and `fb_dither_value` in GLSL, one statement per
  step of the CPU's: clamp, times 255, `roundEven` (np.round's half to
  even), the format's dither matrix indexed `[y][x]` (GC_RGBA6 always
  dithers; PS2 DIMX and the Voodoo 4x4 and 2x2 only with Dither on), the
  pack in integer shifts and clamps, and the 8-bit code back to a float
  through the CPU's own k / 255 table (`lut255`, a cached upload, which
  the frame record replays). Alpha passes through.
  `frame.framebuffer_pack` draws it over the resident frame, reads the
  packed frame back as the CPU's `img`, and installs the output as the
  resident frame, so the resolve, the post chain and the real-time road go
  on from it. A band or a region still packs its own rows on the CPU, and
  its release now gives the reason. The see-through composite's pack runs
  on the CPU too, inside the composite, and releases the frame as before
  (`transparency`, with no reason). A frame holding a NaN packs on the CPU
  as well, by name: the CPU converts a NaN to an integer the platform's
  way (x86 gives INT_MIN, which PS2_CT16 and the Voodoo formats turn into
  a near-white code; ARM gives 0), and the stage's clamp makes it 0. It is
  the one input on which the two are not the same bits; the round's
  verifier measured white against black on llvmpipe.
- **Measured.** In the simulator, bitwise the CPU's pack for all four
  formats, dither on and off. The test frames hold every 8-bit code, every
  half-step between two codes and the float32 on either side of it (where
  every format's steps turn), -0.0 and values past both ends out to the
  infinities and float32's largest magnitudes, at odd sizes. On the driver
  (llvmpipe, Blender 5.3.1) the same frames came out bitwise the CPU's pack
  in all 30 cases: five formats counting NONE, both dither settings, three
  sizes, alpha included. Run Self Test's new FB_PACK row reads `0.00000
  EXACT` there. The matrices are the first global `const int[N]` arrays in
  Halcyon's GLSL. llvmpipe and glslangValidator (at `#version 330` and `450
  core`) take them. A backend that refuses them makes the door refuse by
  name, and the CPU packs the same picture. Tests:
  `tests/test_r257_framebuffer.py`, 14 tests, 128 checks: the stage bitwise
  against the CPU's pack, the right way up, and its tables against
  `core/dither`'s; the door's pack, and every refusal by name with the
  resident frame untouched, a NaN among them; a frame staying resident
  through the pack, after the ink and before the resolve; the presets that
  ship a format; the CPU device never reaching the door; a CPU edit before
  the pack releasing the frame (below); a refused pack, and a frame holding
  a NaN, running on the CPU and saying why; the real-time road arming over
  the pack and replaying it, its moving frame the frame at rest bit for
  bit; and the registries, with the source's `roundEven` and its clamp
  pinned (the simulator runs `round` and `roundEven` alike, so only the
  source tells them apart).
- **What the round's verifier found.** The pack is a GPU door that
  replaces `img` with its readback, so it trusts the law R255 set: a
  frame still on the GPU equals `img`. One CPU stage broke the law, on
  the tree before this round too. `_plane_over_geometry`, a sky model's
  analytic ground plane drawn over geometry sunk below it (a Mode 7
  floor, say), repainted those pixels on the CPU and released nothing.
  With a format, the pack drew the frame without the plane: 331 pixels of
  the test scene were 0.88 off. With none, the post chain inherited the
  same stale frame. The plane releases the frame by name now (`ground
  plane over geometry`): the frame and the post picture are the CPU
  device's again, bitwise with any format.
- **What the round's audit of every door then found.** The same law,
  broken at `render()`'s exit, on the tree before this round too: a render
  region with the outline on. The region shades a context ring around its
  rect, and the exit cuts the ring away on the CPU (`_apply_region`). The
  target that held the shaded ring was released by name after the
  readback. The GPU ink then drew over the uploaded frame and kept its
  output, ring and lines included, and nothing released it before the cut.
  On the fake device, nine of eleven feature-matrix rows ended with a
  resident frame up to 1,812 pixels apart from the frame `render()`
  returned (64 x 48), and the post chain inherited it. With a glow, 1,259
  of the rect's 1,260 pixels were off by up to 0.2, and outside the rect
  (where the viewport's border mode blits the colour) up to 0.92. With no
  post stage at all, the outside was off by up to 1.0. The exit now
  releases the frame by name before the cut (`render region (the context
  ring is cut on the CPU)`), a no-op when nothing is resident. Tests:
  `tests/test_r257_resident.py`. Three of its five tests hold the law at
  the exit over the eleven rows with a region and the outline, the post
  picture inside and outside the rect with and without a glow, and the
  same law over the rows without a region. The first two fail on the tree
  before this round. The audit then ran law spies at every door and at the
  entry and exit of every CPU helper `render()` calls after shading, and
  drew each configuration on both devices and again with nothing kept
  resident: 2,279 configurations on the fake device (the feature matrix's
  313 rows as they ship, 307 of them under a 16-bit framebuffer, and all
  313 with the outline, Supersample 4 or the sample clamp; every preset;
  480 sky and ground rigs with geometry sunk below the floor; 119 feature
  rows at the doors). It dropped eight of the releases in turn, in memory,
  and the spies caught each drop wherever it could matter. They found one
  more instant, at the shading's install. The GPU road wrote a region
  frame's alpha plane over the whole frame (1 where a triangle covers, the
  film's alpha elsewhere), while a region's passes are scissored to its
  box and its target is cleared to zeros. Outside the box the target and
  the frame were apart in alpha (4,209 pixels on the audit's quarter
  region) until the region released the target, before any door read it,
  so no picture changed. The GPU road's frame was apart there from the CPU
  road's too, which writes nothing outside the box, until the exit's cut.
  The alpha plane is zero outside the box now, as both hold it. The fourth
  test holds the target equal to the frame at its install, alpha included,
  over the eleven rows with and without a region and the outline; it fails
  on the tree before on 20 of the 22 region rows (1,812 of the baseline's
  3,072 pixels). In 15 of the 2,279 configurations the GPU picture is more
  than 0.01 from the CPU's somewhere. All 15 draw the same with nothing
  kept resident, and the tree before this round draws them the same, to
  the digit ("Not proven, and what is left").
- **What the audit's fault injection found.** Older than the resident
  frame, in the post chain itself. NTSC, the matte glow, MPEG-1, the
  Voodoo filter and the tape take the frame's target off it before they
  make their working targets (their draws must not free it), and they
  returned None when anything after that failed, with the target still
  off. `core/post._gpu` then ran the CPU stage on the array the chain
  carries, which is the picture as it was before every GPU stage that had
  drawn since. One allocation made to fail inside the stage, on the fake
  device, put VIDEO_CD's post picture 6,910 of 6,912 pixels from the CPU
  device's (up to 0.44), VHS's 6,911 (up to 0.50), VOODOO's all 6,912 (up
  to 0.29) and PAL_TV's 6,910 (up to 0.36), and left the frame's target
  allocated with nothing holding it. The palette cells take the target off
  the same way and always put it back. A driver that refuses an
  allocation, short of memory say, is what would reach this. The five
  stages put the target back now (`gpu/chain.put_back`), and every stage
  that takes it off, the cells included, frees the working targets it made
  before the failure. The fifth test in `tests/test_r257_resident.py`
  makes one allocation fail inside each of the six stages, over a
  feature-matrix row that draws it on the GPU: the post picture is the CPU
  device's as closely as with no failure, and no target is left
  allocated. It fails on the tree before for all five (the NTSC row 1,073
  pixels off, up to 0.47; every one of them with the target left
  allocated).
- **Found and not changed.** Under VOODOO_565_4X4 at Supersample 4 the
  GPU post chain and the CPU post chain differ by one 8-bit step (1/255)
  on 5 pixels of the test frame, over the same `render()` frame. This is
  the same with FB_PACK switched off, so it is older than this round.
- **The PS2 family.** With the pack and the interlace (section 3h) on the
  GPU, PS2 and RENDERWARE_PS2 arm in the viewport: 13 and 11 ms a moving
  frame on the driver, at their median in section 2's run. The viewport
  draws at one sample with anti-aliasing off, so their edge smoothing
  never runs there. At F12 the frame still comes down at `edge smooth`,
  the PS2's edge anti-aliasing, which runs on the CPU as before. GTA_PS2's
  CRTC feedback is still refused in the viewport ("Not proven, and what is
  left").

### 3h. The interlace is a stage of the resident chain

- **What a user saw.** PAL_TV, SGI_BROADCAST and SVIDEO refused: `'interlace'
  runs on the CPU`; so did PS2 and RENDERWARE_PS2 once their framebuffer
  format was out of the way (the second peel on the driver).
- **What was wrong.** `post.process` ran `interlace` on the CPU on either
  device, so on the GPU road the chain read the frame back by name, ran the
  function on the array and uploaded the result for every stage after it.
- **What it does now.** The `INTERLACE` stage (`gpu/stages_interlace.py`,
  drawn through a `chain.interlace` door) is `post.interlace` in GLSL: for
  FIELDS the other field's rows take the array's previous row (the line
  below; row 0 keeps its own), for BLEND they are multiplied by 0.55 -- one
  float32 multiply, as numpy's in-place `*= 0.55` on a float32 frame is.
  The field is the CPU's own `frame % 2`, taken in Python (GLSL's `%` is
  undefined for a negative number); a fractional frame number keeps no
  row on either road. Graded EXACT, measured bitwise on llvmpipe at frames
  7, 8 and -3 and at an even and an odd height; Run Self Test measures
  both modes on yours (FIELDS at field 1, where row 0 keeps its own).
  The stage draws while the frame is on the GPU. A frame an earlier stage
  has already brought down -- the composite on VHS, CEL_VHS_80S and
  TOASTER, the CRTC's kept output on GTA_PS2 -- interlaces on the array,
  as before: going up for one stage would add a round trip the tree
  before this round did not pay (the round's verifier caught the first
  version doing exactly that).
- **Tests.** `tests/test_r257_interlace.py`, 6 tests, 90 checks: the stage
  against the function bit for bit (both modes, even, odd and negative
  frame numbers, rows that all differ, alpha through), the registries and
  both self-test rows, the door for every frame number, the chain (no
  readback, no upload, the CPU device's picture bit for bit; a refused
  stage reads back by name), every interlacing preset in the library with
  its chain's crossings pinned, and a frame with interlace on arming the
  real-time road. Of the ten presets that interlace, six cross the bus
  less than before (PS2, RENDERWARE_PS2, PAL_TV, SGI_BROADCAST, SVIDEO,
  RF_MODULATOR) and four the same; on the fake device all ten frames are
  the tree's before this round bit for bit, at two sizes and four frame
  numbers.

### 3i. The sample clamp at one sample

- **What a user saw.** LIGHTWAVE_56 refused: `sample clamp at 1 sample runs
  on the CPU`. LightWave's Limit Dynamic Range clips every sample at 1.0
  before the filter, the single pass too, and at one sample (every viewport
  frame) the clip ran on the CPU and released the resident frame.
- **What it does now.** `frame.resolve` takes one sample when the clamp is
  on: the RESOLVE stage's clamp variant at one tap of weight 1.0, which is
  `min(rgb, 1)` with the alpha untouched (the gamma-2 blend is inert at one
  sample on both devices). The numbers are the CPU's clip. One bit pattern
  is not: a -0.0 comes back +0.0, because the resolve's sum starts at zero.
  That pixel is the same number, and the final frames of section
  "Neutrality" carry the same bits. Its one-texel kernel is a cached
  upload, which the record replays; the readback is the clipped frame and
  the target stays resident for the post chain. Tests: `test_r257_realtime`
  F1 (at rest the clamp draws on the resident frame and nothing releases
  it, the picture is the CPU device's, and the frame arms and replays the
  frame at rest), and the changed pin in `test_r251_raster_wire`.

### 3j. The ink's samplers on OpenGL: uniform location 0

- **What a user saw.** On Device: GPU under OpenGL, the GPU drew the lines
  of 9 of the library's 15 inked presets wrong, at F12 and at rest.
  Measured on llvmpipe at the viewport's settings (286 x 196), against the
  CPU device:
  - Six rendered 100 % black: COMIC_PRINT, CEL_OVA_80S,
    CEL_ANIME_MOVIE_80S, CEL_DIGITAL_00S, CEL_ANIME_MODERN and
    CEL_FLAT_10S. The CPU's frames have no black pixel but COMIC_PRINT's
    6.5 %.
  - CEL_TV_70S had 54,442 of 56,056 pixels wrong (18 % black, against the
    CPU's 0.4 %).
  - The two inked on the plain road (end taper, weight noise and drift
    all off), NDS and CEL_VHS_80S, drew their lines at the wrong pixels:
    1,130 and 1,787 pixels apart.

  The other six draw their lines on the CPU, by name (an Isophote Weight,
  the stroke road), so the flaw never reached them. In the viewport,
  R255's black-frame guard caught four of the nine at every refine:
  COMIC_PRINT, CEL_ANIME_MODERN, CEL_DIGITAL_00S and CEL_FLAT_10S, 4 times
  each in the sweep before the guard, as on the tree this round started
  from, at 56 to 97 % black. It re-shaded each such frame on the CPU, so
  every refine paid for a frame on both devices. The other five showed the
  wrong picture: CEL_OVA_80S's and CEL_ANIME_MOVIE_80S's post chains lift
  their black frames off black, as CEL_TV_70S's does its partly black one,
  and NDS's and CEL_VHS_80S's frames were never black, only their lines
  misplaced. At F12 nothing catches a wrong frame.
- **What was wrong.** It was not the ink. Blender's
  `GPUShader.uniform_sampler` on the OpenGL backend binds the texture to
  the sampler's own unit and then writes that unit, with `glUniform1i`,
  into uniform LOCATION 0 of the linked program: `uniform_from_name`
  answers 0 for every sampler of a CreateInfo shader, whether it is active
  or compiled away. Location 0 is the program's first active uniform. That
  is a push constant if the pass has one, since Blender declares them
  ahead of the samplers, and the first sampler the linker kept if it has
  none. So every bind pointed that first sampler at the unit of the
  sampler bound after it. A pass that set nothing after its samplers drew
  with the last bound texture in its first sampler's place. An int push
  constant in location 0 held a sampler's unit until it was set again; a
  float one refuses the int write. The ink's seeds, mask, initial field,
  relaxation and end field set samplers and nothing else. On the driver
  the seeds read the face normals as triangle ids. The relaxation, whose
  first kept sampler is the dials texture, read its own field as its
  dials and wrote zeros, and zero is a line everywhere. Probes read back
  on llvmpipe, each sampler fed a texture holding its own index:
  - in declaration order, the first read the last bound texture;
  - in reverse order, every sampler read its own;
  - with two samplers compiled away, the first one KEPT read the last;
  - an int set before the binds read back the last unit;
  - the same int set after them read back its own value;
  - `shader.bind()` again changed nothing.

  The fake device binds by name, and so did every test, so none saw it.
  Rewriting the relaxation (constant arrays, unrolled loops, no tie
  rule, no early return, clamped fetches) changed nothing either; the
  per-pass readbacks found it.
- **What it does now.** Every CreateInfo pass with a sampler declares an
  int push constant first, `device.LOC0_GUARD` (`A0_hal_loc0`), and reads
  it in the first statement of its `main()` (`if (A0_hal_loc0 == 1048576)
  return;`), so the linker keeps it. The guard is location 0, the binds
  write their units into it, and every sampler and push constant keeps its
  own. Nothing sets it, and no unit ever equals the sentinel. This applies
  to all four builders: the full-screen stages, the passes built at render
  time (materials, the sky, the ink, the present pass), the compute
  kernels and the real-time mesh passes, both stages. Mesa numbers
  uniforms in declaration order (measured). The guard is also first by
  name, since `A0` sorts ahead of every letter and the underscore and every
  other uniform Halcyon declares starts with a lower-case letter. Its read
  is the first statement `main()` runs. So a driver that numbers by name
  or by first use also puts it at 0; that much is not measured. A
  `main()` quoted in a comment is never the one patched.
- **Measured on llvmpipe.** With the guard, the six-sampler probe read
  every texture right with any two compiled away. An int set before the
  binds kept its value. The relaxation matched its NumPy twin at every
  pixel (0 of 3072). COMIC_PRINT's GPU frame is the CPU's: 6.5 % black
  on both, at most 1.8e-6 apart. On the plain road (taper, noise and
  drift at zero) it is 10.1 % on both, 1.4e-6 apart. The post picture is
  the CPU's at all but 14 of 56,056 pixels, which are one level apart
  (0.12) on the GPU post chain itself. The CPU chain run on the GPU's
  frame gives the CPU's post picture bit for bit, and Run Self Test reads
  DISPLAY 0.00012 from the CPU on llvmpipe. Run Self Test's table is
  identical with the guard: every stage compiles and draws with the same
  numbers. Over the 15 inked presets, every GPU frame is now the CPU's
  within 4.7e-6, and every post picture within 0.004, except COMIC_PRINT's
  14 pixels. Built from the same tree with the guard taken out, the same
  nine were wrong as above. In the final sweep the four presets the guard
  used to catch stay on the GPU. The guard now fires 14 times in 14
  configurations, each at the first frame after a light look gave way to
  a dark one (COMIC_PRINT's own 44 % halftone among them). Before, it
  fired 29 times in 17.
- **Tests.** `tests/test_r257_loc0.py`, 6 tests, models the driver: a
  `gpu` module whose linker numbers the active uniforms (in declaration
  order, by name, or by name in either case) and whose `uniform_sampler`
  writes the unit into location 0.
  - A: the model gives the probes' measured answers.
  - B: the guard's read lands as `main()`'s first statement, at brace
    depth one, past a `main()` in a comment.
  - C: every builder declares the guard first where the pass samples, and
    not where it does not. Over 91 passes: the 40 full-screen stages, the
    8 ink passes, the sky, the present pass, 24 passes that feature-matrix
    renders compile, 11 compute kernels and the 6 mesh passes.
  - D: under every numbering, all 91 draw through the real doors with
    every sampler on its own texture and every push constant on its own
    value.
  - E: with the guard taken out, Mesa's numbering draws exactly 5 of the
    91 wrong: the seeds, the mask, the initial field, the relaxation and
    the end field, the passes the driver drew wrong. Numbered by name, 16
    would have been wrong.
  - F: the 74 guarded fragment passes compile in Halcyon's GLSL front-end.

  `test_r255_realtime`'s CreateInfo pin now holds the guard first in the
  painter's programs (section "Pins changed").

### 3k. The rasteriser's lists on OpenGL: Blender's texture-unit cache

- **What a user saw.** Now and then, on Device: GPU under OpenGL, the
  GPU's rasteriser drew a frame with part of its geometry missing, or all
  of it. A frame with no pixel covered never reached the GPU's shading, so
  the real-time road refused it and gave no reason: `the frame did not
  shade on the GPU`. Four of the round's last five full sweeps before the
  fix show it, at the same few presets:
  - in two, RENDERWARE_GC, RENDERWARE_PS2 and RENDERWARE_XBOX covered
    nothing and refused;
  - in a third, VGA_13H covered nothing at the draft or at the refine,
    where the CPU covers 31,038 of the refine's 56,056 pixels;
  - in that one and a fourth, RENDERWARE_GC's draft covered 4,094 pixels
    where a whole raster covers 7,761 (the preset armed anyway, from a
    whole refine).

  The fifth sweep showed nothing. Two of the round's three earlier full
  sweeps show it too, both of the tree this round started from: one
  refused RENDERWARE_GC with no reason given, and the other drew the same
  4,094-pixel draft there. The flaw is older than this round. A partial
  raster shows only where a sweep logs coverage or a preset's quantised
  depth prints its referral line, so these are the cases that were seen,
  not all there were. At F12 the rasteriser's textures die on the render
  thread, which has no context either, and nothing compares the raster
  with the CPU's. No F12 frame was seen drawn this way: that one can be is
  inferred from the mechanism.
- **What was wrong.** Not the rasteriser. Blender's OpenGL backend caches
  which texture each unit holds, and three of its rules meet (read in
  Blender's source: `gl_state.cc`, `gl_texture.cc`, `gl_context.cc`):
  - A bind is skipped when the texture's GL name and sampler state are
    the ones the cache holds for that unit (`GLStateManager::texture_bind`,
    "Eliminate redundant binds"). Halcyon's textures all keep the default
    sampler state, so for them the name decides.
  - A dying texture leaves the cache only if the thread that drops it has
    a GL context, and then only that context's cache. A plain upload
    (`device.upload`, not the cached one) is handed to the render's worker
    thread and dies there when the frame is done. The worker has no
    context, so the name stays in the main context's cache. The name goes
    on the orphan list.
  - The next context activation deletes the orphans, and Mesa hands the
    freed names out again, lowest first (`util_idalloc`, read in Mesa
    25.2's source; the driver here is 25.2.8). A later texture that draws
    a freed name and is bound to the unit that cached it looks like a
    redundant bind and is skipped. The unit keeps the texture it had, or
    none.

  The rasteriser uploads its corners, triangle lists and tile ranges
  every frame and binds them to units 0, 1 and 2. The lists and ranges
  read an earlier frame's, or zeros: no triangle in any tile. Unit 0
  mostly escaped, because creating a texture binds it to unit 0 and marks
  that unit for a rebind. The output images are bound afresh at every
  dispatch. Any pass with a sampler past unit 0 could read the same way.
  A probe on llvmpipe bound three textures, each holding its own number,
  to units 0, 1 and 2, then dropped them, while a second window forced
  activations. With the drops on a worker thread, 3 of 6 rounds read an
  earlier round's texture on unit 2. With the drops on the main thread,
  none did. The fake device keeps no cache, so no test could see it.
- **What it does now.** Every sampler bind goes through one door,
  `device.bind_sampler`. It binds the device's own 1 x 1 texture to the
  unit first and the real texture second. The 1 x 1 texture lives all
  session, and while it lives no other texture can carry its name, so the
  second bind is always a change the cache applies. That holds even when
  the 1 x 1 texture is made after worker drops and itself draws a freed
  name a unit's cache still holds, so that its own bind there is skipped.
  Nothing draws between the two binds, so a program only ever reads the
  real texture. `set_uniform` hands every sampler to the door, and the
  engine's blit of a parked frame binds through it too: that is every
  sampler bind in the add-on. The 1 x 1 texture is made at the first bind
  that needs it. A session with no `gpu` module, or one that cannot make
  the texture, binds as before. The device's reset gives it to the
  graveyard, which frees it on the main thread. The cost is one more bind
  call per sampler per draw.
- **Measured on llvmpipe.**
  - The probe with a texture of its own bound first, the door's
    technique, drops on the worker: 0 of 6 rounds wrong.
  - Halcyon's own rasteriser, run from a worker thread beside a second
    window and checked against the CPU's raster every round. Without the
    door, the first 17 rounds were right and all 23 after them were
    wrong. Every one of the 23 covered part of the frame. Twelve were at
    the 16-bit depth, where the rasteriser's referral check runs. It sent
    to the CPU the 8 whose fragile pixels were past its budget of 10 % of
    the covered ones (2,134 of 12,605 covered, where the CPU covers
    17,751, for one), and passed the other 4. The 11 at 24 bits met no
    check. Fifteen were handed on as good frames (5,453 pixels covered
    where the CPU covers 8,087, for one). With the door, 0 of 40 rounds
    were wrong, then 0 of 150 more, and every pixel's triangle was the
    CPU's in all 190.
  - The sweeps with the door: the whole sweep twice, on an idle machine
    and then beside a core kept busy, and the runs at full size and on the
    heavy scene, 262 configurations in all. None refused a frame with no
    reason given, and both whole sweeps armed the same 78. Every raster
    that printed a referral line covered what it covered in the runs where
    it was whole: in the two whole sweeps, 7,750 or 7,761 pixels at a
    draft of the startup scene and 30,921 to 31,074 at a refine; the runs
    at full size and on the heavy scene printed the counts their earlier
    runs did.
- **Tests.** `tests/test_r257_bindcache.py`, 5 tests, models Blender's
  state manager: names given out lowest first, as Mesa's are, the orphan
  list, a context per thread, a cache per context that skips a bind to the
  name it holds, the creation bind on unit 0, and the multi-bind at draw
  time.
  - A: the model gives the probe's pattern. With the drops on a worker
    and the orphans deleted by another context, units past 0 read an
    earlier round's texture, and unit 0 never does. Deleted in the
    binding context, they read nothing. With the drops on the main
    thread, every unit reads its own. The model makes units 1 and 2
    stale together, where the probe showed unit 2: the probe also made an
    output texture each round, which shifts the names its textures draw.
  - B: through `set_uniform`, every unit reads its own texture in 8 of 8
    rounds, in all four cases. So it does when the 1 x 1 texture is made
    only after a round's worker drops and draws a freed name a unit's
    cache still holds; the same names bound the plain way read wrong.
  - C: the door binds the 1 x 1 texture first and the real one last. The
    texture is made once and kept, its staging buffer goes to the
    graveyard, and it is never bound ahead of itself. With no `gpu`
    module, or one that cannot make it, the bind is the plain one and
    nothing is cached; the next module that can make it does. `reset()`
    gives it to the graveyard.
  - D: no file in the add-on (119 of them) calls `uniform_sampler`
    outside the door. The engine's blit, run against stand-ins, binds the
    1 x 1 texture, then the frame's, and only then draws.

  `test_r253_uniforms`' census of the uniform calls now counts the door
  as a second way in (section "Pins changed").

## Neutrality

The round claims that no picture changes at F12 or at rest, on either
device, but for the GPU device's pictures that were wrong (sections 3g, 3j
and 3k). Three runs test that claim.

- **Every preset, before and after.** The 121 presets (DEFAULT among them)
  were rendered with the tree this round started from (1.94.0: 1.93's
  branch with its two sibling rounds merged) and with this one: on the CPU
  device and on the GPU device's fake driver road, render and post chain in
  the engine's call shape. On the suite's textured demo scene at 96 x 72
  and one sample, 242 of 242 final frames carry the same bits. On the
  untextured demo scene with each preset's own sample count, capped at 4,
  242 of 242 again. These runs pass through every path this round touched
  on the still frame: the framebuffer pack (GAMECUBE, WII, VOODOO, the PS2
  family), the interlace (PAL_TV, SGI_BROADCAST, SVIDEO, the PS2 family),
  the clamp at one sample (LIGHTWAVE_56), NOISE at a bit depth
  (BLENDER_241, BLENDER_INTERNAL), and the palette cells (C64, MSX1,
  ZX_SPECTRUM).
- **The suite.** Every module that held the old behaviour passes with the
  pins listed below, and nothing else moved: the full suite fails the same
  32 checks it failed before, all of which need `halcyon-1.89.0.zip`
  beside the package. That zip is neither in the repository's history nor
  among its releases, so the pins that compare a frame with 1.89.0's
  engine do not run here. The runs above are this round's stand-in for
  them.
- **On the driver.** FB_PACK and INTERLACE are bitwise the CPU's on
  llvmpipe (sections 3g and 3h). So is CELLS after its reordering: Run
  Self Test's row reads `0 of 6144 pixels differ`. The location-0 guard
  (section 3j) leaves Run Self Test's whole table as it was, line for
  line, and makes the 15 inked presets' GPU frames the CPU's, to the
  shading twin's 4.7e-6. The bind door (section 3k) leaves all 41 lines
  of the table as they were again, and the 15 inked presets' comparison
  with the CPU as it was with the guard alone, to every printed digit.

The moving frames are where the pictures change, by design: a preset that
navigated on drafts now draws the moving view on the hardware. Every such
frame is held against the frame at rest by the trial and the audits, and
the sweep's numbers are in section 2.

## Pins changed

Each pin below held a behaviour this round changed on purpose; the old
check is quoted in a comment beside the new one.

- `tests/test_r255_realtime.py`
  - d1 named Near Clip: Reject and a console depth encoding among the frames
    the hardware cannot redraw. Both draw now (sections 3c and 3d), so d1
    names two frames that still refuse in their place: N64 coverage
    anti-aliasing and jittered sample positions.
  - l2 runs the z-buffer pass's fragment program in the simulator. Its
    header now declares the encoding uniforms (`ZENC_FLOATS`), and the
    check passes zeros: LINEAR, the case l2 holds. The encodings are D1 to
    D5.
  - l3 held `MESH_PROGRAMS` to exactly four programs. The two drop
    programs make six; l3 holds its four as a subset, and A4 holds all six
    to the driver's rules.
  - n3 put the camera far enough away that the scene covered under 5 % of
    the frame. The rule now counts pixels (64), so the camera moved further
    out until fewer than 64 pixels show geometry.
  - l5 held each mesh program's push constants to exactly its spec's. A
    program that samples (the painter's two) now declares the location-0
    guard first (section 3j). l5 holds the guard first, the spec's own
    after it, and the guard's read in both stages; the two that do not
    sample still declare their spec's alone.
- `tests/test_r251_post_palette.py`
  - NOISE at 16 bits was pinned as "a PCG stream, CPU by name". At a bit
    depth the CPU's NOISE is the level snap (section 3f), so the check now
    holds it on the QUANT stage. A fake-device row holds the frame bitwise,
    resident, with no readback. NOISE at 8 bits, the palette road, is
    still refused by name.
  - The VOODOO row held the frame coming down at 'framebuffer format' and
    uploading once. It is now resident through FB_PACK, with no upload.
  - The PS2 row held a readback by name at 'interlace'. INTERLACE draws
    now. The frame still comes down once, at 'edge smooth' (the PS2's edge
    smoothing runs on the CPU), and is uploaded once.
- `tests/test_r251_raster_wire.py`, test_c094: at one sample the clamp
  released the frame by name and clipped on the CPU. It now draws RESOLVE_C
  at one tap on the resident frame. The picture tolerance is the same
  (6e-6, the shading twin's), and nothing is released.
- `tests/test_r251_transparency.py`, test_c018: Transparency: None with
  PS2_CT16 left the GPU by name at 'framebuffer format'. The frame now
  stays resident through FB_PACK ('framebuffer' kept, nothing left), and
  is bitwise the CPU's frame as before.
- `tests/test_r253_review.py`: a pin held the text a shading pass's
  CreateInfo is handed to be exactly the stripped source. A pass that
  samples now opens main() with the location-0 guard's read (section 3j),
  so the pin holds the stripped source with that read added
  (`device.guard_location0`).
- `tests/test_r253_uniforms.py`: the census held that no file under
  `gpu/` calls a GPUShader `uniform_*` method directly, outside
  `set_uniform`. Samplers now go through `bind_sampler` (section 3k), so
  the census lets that function's two calls through as the door's own,
  and a new check holds `set_uniform` handing every sampler to it. Its
  `fake_gl` and `clean_device` put the door's 1 x 1 texture back on exit,
  as `tests/fakedevice.py`'s `installed_gl` now does.
- `tests/test_render.py`, test_gpu_post_resident: the list of
  `quant_refusal`'s refusals held a Blue Noise dither at the default 24
  bits. NOISE at a bit depth is the QUANT stage now (section 3f), so the
  row left the list for a check that it is the GPU stage. The palette
  road's NOISE, the list's 4-bit row, still refuses by name.

## Not proven, and what is left

- **No graphics card has drawn the road.** Everything in section 2 is
  llvmpipe, a real OpenGL that runs on the CPU. A card can still answer
  five questions. (1) Its fill rule against the CPU's on shared edges: on
  Blender's startup scene llvmpipe's agrees at 286 x 196 on every covered
  pixel, or on all but one, and at the full 1147 x 786 on all but 1 to 12
  in about 499,000; on the heavy scene at 286 x 196 its triangle ids were
  28 to 35 apart in about 46,000, which was not looked into. (2) Whether
  Vulkan and Metal honour a written depth and `no_perspective` as OpenGL
  did. (3) Whether they take FB_PACK's `const int[N]` arrays; if one does
  not, the pack refuses by name and the CPU packs. (4) What the passes
  cost at 1920 x 1080 on the card itself. (5) Whether the zero-delay timer
  runs before the redraw it feeds. The trial, the audits and the 200 ms
  valve stand where they stood.
- **What still navigates on drafts, on the driver sweep.** 44 of the 122
  configurations, each by the reason the panel gives:
  - an error-diffusion dither (FLOYD, ATKINSON, STUCKI) after the display
    stage, on the CPU by design (below): 12 (AMIGA_AGA, AMIGA_OCS,
    APPLE_IIGS, ATARI_ST, EGA, IMAGINE_3, MAC_1BIT, MSX2, NEXTSTEP,
    STUDIO_R4, TURBO_SILVER, VGA_13H)
  - the painted line of the cel and comic looks (misregister, bleed), drawn
    on the CPU: 10 (CEL_ANIME_MOVIE_80S, CEL_CINECOLOR_40S,
    CEL_FLEISCHER_41, CEL_MONO_30S, CEL_OVA_80S, CEL_TECHNICOLOR_40S,
    CEL_TV_70S, CEL_TWO_STRIP_30S, CEL_VHS_80S, COMIC_PRINT)
  - NTSC's dot crawl, which changes from frame to frame and keeps the
    composite on the CPU: 3 (RF_MODULATOR, TOASTER, VHS)
  - the GPU ink's depth seeds, uploaded from the CPU every frame: 3
    (CEL_ANIME_MODERN, CEL_FLAT_10S, NDS)
  - JPEG, on the CPU: 2 (CD_ROM_FMV, WEB_JPEG)
  - Screen Door transparency, decoded on the CPU: 2 (MEGA_DRIVE,
    SEGA_MODEL2)
  - a wireframe, drawn on the CPU: 2 (ATARI_VECTOR, ELITE_BBC)
  - the CRTC output, kept for the next frame's blend (below): 1 (GTA_PS2)
  - 1-bit thresholding, on the CPU: 1 (HERCULES)
  - a palette fitted row by row on the CPU (a median cut per line): 1
    (SPECTRUM_512)
  - the CRT's bloom, which has no GPU stage: 1 (VIRTUAL_BOY)
  - the film's rostrum softness, on the CPU: 1 (CEL_DIGITAL_00S)
  - N64 coverage anti-aliasing: 1 (N64)
  - a transparent film: 1 (WEB_PNG8)
  - an outline drawn on the CPU: 1 (CEL_SILENT_20S)
  - planar shadows, a mask over the read-back frame: 1 (MODEL1)
  - REYES shading, whose rate snaps the CPU G-buffer's barycentrics: 1
    (RENDERMAN)
- **GTA_PS2's CRTC feedback.** The CRTC output is kept for the next
  frame's RC2 blend (the motion-blur trails). A replayed frame has no
  frame before it of its own, so it would need a feedback texture carried
  from one moving frame to the next, and an answer to which frame a trail
  should show while the camera moves.
- **The PS2's edge smoothing.** With the pack and the interlace on the
  GPU, PS2 and RENDERWARE_PS2 arm in the viewport, where anti-aliasing is
  off. At F12 their frame still comes down at `edge smooth`, the PS2's
  edge anti-aliasing, which runs on the CPU.
- **Cut-outs and blended materials.** A frame with a cut-out or a blended
  material does not navigate in real time under Sorted or A-Buffer. The
  next step R256 named for the road, an alpha-tested geometry pass that
  would arm cut-outs, is still to take (`docs-dev/r256/principled.md`,
  "Not proven, and what is left"); this round's sweep ran the startup
  scene, which has neither.
- **R255's other items stand as they were.** The CPU road does not reach
  real time at full size; an edit, a frame change or a settings change
  drops the kit (navigation, not editing); one slice runs per redraw.
- **The error-diffusion dithers** (FLOYD, ATKINSON, STUCKI and their
  presets) stay on the CPU by design. Each pixel's error feeds the next,
  so a driver's gamma ulps would cascade across the frame.
- **The palette cells take 25 to 188 ms a moving frame on llvmpipe** (C64,
  MSX1, ZX_SPECTRUM): over the 25 ms budget, inside the 200 ms valve.
- **Vertex-rate, face-rate and Painter's looks on heavy scenes.** The
  corner light that follows the camera and the polygon order are still
  computed on the CPU for every moving frame. On the sweep's heavy scene
  (the startup scene with sixty spheres, cubes and tori added, 42,494
  triangles), Blender's defaults, QUAKE_SW and XBOX arm at 45 to 47 ms a
  moving frame on llvmpipe; DREAMCAST, GAMECUBE, PSX, SATURN and WIN95
  refuse by name, the corner light costing 28 to 64 ms of CPU work a
  frame, and N64 for its coverage anti-aliasing.
- **DISPLAY on llvmpipe.** Run Self Test reads 0.00012 at most (mean
  0.00000) for a stage graded EXACT. The same before this round; not
  investigated. COMIC_PRINT's GPU post chain, which draws DISPLAY and
  QUANT before the halftone, puts 14 of 56,056 pixels one level (0.12)
  from the CPU's post picture. The CPU chain run on the GPU's frame gives
  the CPU's picture bit for bit (section 3j).
- **The location-0 guard beyond Mesa.** Mesa numbers a program's uniforms
  in declaration order, and the guard is declared first. It is also first
  by name and the first statement of `main()`, so a driver that numbers by
  name or by first use would put it at location 0 as well, but no such
  driver was run. Nor was it run whether Blender's sampler binds on
  Vulkan and Metal write a uniform the same way. The guard is declared
  there too, where it costs one int push constant.
- **Found and not changed: VOODOO_565_4X4 at Supersample 4**, one 8-bit
  step on 5 pixels between the GPU and CPU post chains over the same
  frame (section 3g). Older than this round.
- **Found and not changed: 15 configurations where the fake device's
  GPU picture is not the CPU's.** The round's audit drew 2,279
  configurations on both devices (section 3g). In 15 of them some pixel
  is more than 0.01 apart, and the tree before this round draws each of
  the 15 with the same numbers, to the digit:
  - Summed Area texture filtering (3DS/Max): 1 pixel, by 0.28 (as it
    ships, with the outline, with the sample clamp, with a 16-bit
    framebuffer).
  - The RF modulator over composite: 4 or 5 pixels by 1/64 after the post
    chain, 13 with a 16-bit framebuffer.
  - VIDEO_CD: 50 of 6,912 pixels, by up to 0.053, after the post chain.
  - Affine mapping with subdivision at Supersample 4: 1 pixel of the
    render, by 0.02; the post picture is the CPU's.
  - A 16-bit framebuffer (PS2_CT16) over four rows: 41 pixels under
    D3D_SEPARATE_SPEC and under PCX_INTENSITY, 1 under N64_COMBINE and
    under the N64 3-point mip blend, each one 5-bit level (0.031) apart.
    At those pixels the shaded frames are 1.2e-7 apart under
    D3D_SEPARATE_SPEC and PCX_INTENSITY and 7.2e-6 under the mip blend,
    and under N64_COMBINE one 8-bit step (its combiner rounds to 8 bits);
    each is enough to put a value on the other side of a 5-bit level.
    FB_PACK packs the same frame the CPU packs, bit for bit: the GPU's
    frame packed on the CPU, with nothing kept resident, gives the same
    pixels.
- **Found and not changed: FIELDS under a render border.** `post.process`'s
  docstring counts the interlace among the stages whose pixels inside a
  border are the full frame's. FIELDS reads the row before, so at an odd
  frame the border's first row takes the black row outside it: on the CPU
  device at 160 x 120 with the region suite's border, row 24 of the rect
  differs from the full frame at frame 1 (frame 2 and BLEND agree). Older
  than this round; the INTERLACE stage does the same, bit for bit.
- **Found and not changed: the frame record after adaptive
  anti-aliasing.** The renders nested inside a frame (the adaptive
  refine, the accumulation) start a frame record of their own and clear
  the outer one, so after adaptive anti-aliasing `gpu/frame.LAST` holds
  the last refine pass's record: the post chain's line about why the
  frame was not kept, and the real-time road's reason, name that record,
  not the frame's. No picture changes (the audit's own note).
- **Seen once and not reproduced: the GPU Rasteriser did not return from
  one dispatch** for over five minutes, in one long driver session, after
  eleven cel-shaded presets had run in it. Its inputs were sane (a tile
  holds at most the scene's 14 triangles), and the same preset in a fresh
  session, and in every later run, returned at once. Section 3k's flaw is
  one candidate: a tile-range sampler left holding another pass's texture
  would read that texture's numbers as each tile's start and count. That
  is not proven.
- **Blender's texture-unit cache outside Halcyon's binds.** The door
  covers every sampler bind the add-on makes (section 3k). A texture that
  dies on a worker thread still leaves its name in Blender's cache, and a
  bind Blender makes for itself could meet a recycled one. None was seen,
  in a sweep or a probe. Freeing every upload on the main thread would
  narrow it but not end it: a texture freed there leaves only the cache
  of the context current then, and every GL context keeps its own (each
  window has one), so with more than one the door is still needed. The
  graveyard that frees GPU objects there is also emptied by the
  viewport's timer alone, which a session that only renders at F12 never
  starts. Blender's Vulkan and Metal backends were not read for the same
  hole; the door runs there too, for one more bind call per sampler.
- **NOISE at a bit depth draws no noise on either device.** Whether it
  should is a question for the look (section 3f). Changing it would change
  two presets' pictures on both devices, so this round left it alone.

## Files

- `gpu/realtime.py`: the coverage rule (`COVER_MIN_PX`, `COVER_SHARE`,
  `_ids_cover_share`, `_cover_share`, `_picture_verdict`, `_geometry`),
  `roundEven` in the vertex snap and the LINEAR depth, the per-frame drops
  (`frame_drops`, `_square`, `_TAIL_D`, `Kit._drops`, the two `_D`
  programs), the depth encodings (`_FRAG_Z`, `_zkey_source`, `ZENC_FLOATS`,
  `zk_scale`, `Kit._zenc`, `_wparams_of`), and the refusals they replace.
- `gpu/stages_palette.py`: `CELLS_FIT` fetches each pixel once.
- `gpu/chain.py`: `quant_refusal` lets NOISE at a bit depth through; the
  `interlace` door; `put_back`, and NTSC's failure path through it.
- `gpu/chain_codec.py` (the matte glow, MPEG-1), `gpu/chain_signal.py`
  (the Voodoo filter), `gpu/chain_tape.py` (the tape),
  `gpu/chain_palette.py` (the cells): a failure after the frame's target
  is set aside puts it back and frees the working targets.
- `gpu/frame.py`: `resolve` at one sample under the clamp;
  `framebuffer_pack` (a frame holding a NaN refused by name).
- `gpu/stages_fb.py` (new): the FB_PACK stage.
- `gpu/stages_interlace.py` (new): the INTERLACE stage.
- `gpu/stages.py`: both new stages registered.
- `gpu/capability.py`: the `interlace` row, and the framebuffer row's R257
  note (the driver's measurement, the NaN exception).
- `core/render.py`: the opaque frame's pack, and the clamp at one sample,
  are tried on the resident frame before the CPU; `_plane_over_geometry`
  releases the resident frame when it repaints; the exit releases it
  again, by name, before a render region's ring is cut; a region frame's
  alpha plane is zero outside the box on the GPU road, as on the CPU
  road.
- `gpu/device.py`: the location-0 guard (`LOC0_GUARD`, `guard_location0`)
  in all four CreateInfo builders; the bind door (`bind_sampler`, its
  1 x 1 texture `_unbind_texture`), `set_uniform`'s samplers through it,
  and `reset()` handing the texture to the graveyard.
- `engine.py`: the parked frame's blit binds through the door.
- `core/post.py`: the interlace goes through `_gpu` while the frame is on
  the GPU.
- `properties.py`: the GPU post tooltip no longer lists the interlace
  among the CPU's stages.
- `selftest.py`: FB_PACK and INTERLACE cases, and a FIELDS row, so Run
  Self Test measures the pack and both interlace modes on your driver.
- `tests/fakedevice.py`: a function the program's own source defines is
  not a uniform the CreateInfo must declare (`hal_zkey`); `installed_gl`
  puts the bind door's 1 x 1 texture back on exit.
- `tests/test_r257_realtime.py`, `tests/test_r257_framebuffer.py`,
  `tests/test_r257_interlace.py`, `tests/test_r257_resident.py`,
  `tests/test_r257_loc0.py`, `tests/test_r257_bindcache.py` (new),
  registered in `tests/run_all.py`.
- The pins listed above.
- `__init__.py`, `blender_manifest.toml`, `version.py`: 1.95.0.
- `CHANGELOG.md`, `README.md`, this file.
