# R255 -- Real-Time Navigation: the first run on a driver

Halcyon 1.93.0 (`claude/festive-bohr-8sj6bv`, 7c8c313) was written with
neither Blender nor a graphics card; its changelog says "No driver has drawn
the real-time road." This is the first run of that road in a real Blender,
through real drivers, with every step written down.

**It is not yet the run on a graphics card that was asked for.** The session
it was done in is a cloud container: it has no GPU (`/dev/dri` does not exist)
and no machine that has one could be reached from it. What a machine without a
card can do was done: Blender's own release builds, in a window on a virtual X
display, on Mesa's two software drivers -- llvmpipe behind Blender's OpenGL
backend and lavapipe behind its Vulkan backend. Read every line below with
that in mind:

- **What is drawn is a real driver's word.** A real GLSL compiler took the
  programs (Mesa's own under OpenGL, Blender's shaderc and then lavapipe's
  SPIR-V front end under Vulkan), Blender's own `gpu` module built the
  CreateInfos, the batches and the offscreens, a real rasteriser filled the
  triangles and tested the depth, and a real window ran the main loop, the
  timers and the redraws.
- **What it costs is not a card's.** llvmpipe rasterises on the CPU, here on
  four shared cores. N is recorded as asked and says nothing about a graphics
  card; the 200 ms valve and the 25 ms budget below fired in milliseconds of
  this machine.
- **OpenGL and Vulkan are two front ends over one rasteriser here.** Both Mesa
  drivers fill with the same llvmpipe core (two Mesa versions), so the two
  backends are two shader compilers and two Blender backends, not two fill
  rules. A second, independent rasteriser was looked for: SwiftShader is
  installed, has no `VK_KHR_xlib_surface`, and Blender stops at start-up on
  it.

The tool that produced every number is beside this file
(`first_driver_run.py`, its cases in `first_driver_run_cases.json`). Section 9
is the one command that repeats all of it on a machine with a card.

## In short

- **It arms.** On OpenGL and on Vulkan, in Blender 5.1.2, 5.2.6 and 5.3.1,
  behind the first refine at rest, with the first orientation tried
  (`front_cw` False, `yflip` 1.0). The panel line reads
  `on -- N ms a moving frame`. (23 of 43 cases on OpenGL and 23 of 43 cases on
  Vulkan armed at their first rest; every one that did not is a refusal the
  design names: section 5.)
- **No driver refused anything.** The four geometry programs and the present
  pass compile and draw on both backends; there is no compile log because
  there was no refusal.
- **A moving view is drawn at the resting frame's own size, by the hardware
  road, one frame a redraw** -- set by script, streamed, and through Blender's
  own orbit, pan and zoom operators. No draft parked while a kit was armed.
- **N, on a CPU rasteriser:** OpenGL 112 ms at 1280 x 720 and 248 ms at 1920 x
  1080; Vulkan 123 ms at 1280 x 720 and 264 ms at 1920 x 1080 (Preview Scale
  1), 14 and 16 ms at the default Preview Scale 4 (frames of 320 x 180). A
  full 1920 x 1080 frame is over the 200 ms valve here, which stood the kit
  down by name after three frames; Preview Scale 2 armed again. The CPU's own
  share is about 3 ms at every size. **None of this is a card's time.**
- **The moving frame is the frame at rest but for edge pixels.** At default
  settings they differ by more than 0.03 on 0.0003 to 0.0104 % of the frame,
  every such pixel one where the hardware named another triangle; where the
  triangle is the same, nothing is over tolerance.
- **The zero-delay timer does run before the redraw it feeds:** in 1,230 of
  1,230 moving frames the next redraw blitted that frame.
- **Step 5.** Orthographic, Painter's algorithm and a Principled BSDF scene
  arm. Shading Rate: Vertex and Face are refused on the six-material test
  scene by the 25 ms CPU budget, which is this machine's CPU (20 of 20
  sessions), and on three meshes arm in 16 of 20. The PlayStation family is
  refused by name and navigates on drafts as in 1.92.
- **Three things to look at** (section 8): Vertex Snapping moves what lies on
  a triangle that crosses the near plane by a fraction of a pixel between
  moving and resting (the changelog's open point, measured); a scene with
  coincident surfaces can fail the first-use trial and, three frame structures
  later, switch the road off for the session although the driver is not at
  fault; and scenes at the 25 ms budget arm in one session and not in the
  next.
- **Still owed: a graphics card.** N on real hardware, a hardware rasteriser's
  own ties, and Metal.

## 1. The machine, Blender, the drivers, the install

| | |
| --- | --- |
| host | a cloud container, Ubuntu 24.04.5, Linux 6.18.44, 4 cores of an Intel Xeon @ 2.10 GHz shared with other tenants, 16 GB; **no GPU** |
| display | Xvfb 21.1.12 (`:99`, 2200 x 1300 x 24, `-nocursor`, `-fbdir`: the screen's memory is a file the tool reads), no window manager, no vsync |
| OpenGL | Mesa 25.2.8 **llvmpipe** (LLVM 20.1.2, 256 bits): OpenGL 4.5 core, GLSL 4.50; Blender reports device type `SOFTWARE` |
| Vulkan | Mesa 26.0.8 **lavapipe** (llvmpipe, LLVM 20.1.2): Vulkan 1.4.335, `PHYSICAL_DEVICE_TYPE_CPU`, conformance 1.3.1.1 |
| Blender | official Linux builds from download.blender.org, SHA-256 checked: **5.3.1** (6dba84d904e6, every case), 5.2.6 LTS and 5.1.2 (ten cases each); started with `--factory-startup -noaudio --gpu-backend opengl --window-geometry 0 0 W H` (or `vulkan`) |
| add-on | `git archive` of 7c8c313 as `halcyon/`, installed with `preferences.addon_install` into `scripts/addons`, enabled with `preferences.addon_enable(module='halcyon')`; `version.version_string()` reads 1.93.0 in all three Blenders |
| scene | six meshes (a 20-unit floor, a ball, a box, a torus, a cone, Suzanne: 3,156 triangles), six Halcyon Shader materials (Lambert, Phong, Blinn-Phong), one Sun at 3.0; Engine: Halcyon, view transform Raw, Device: GPU, everything else at its default |
| view | the 3D viewport alone in the window (Toggle Fullscreen Area), so the region is the window: 1280 x 720 or 1920 x 1080; overlays and gizmos off; a free perspective view, 50 mm, 9 units from its pivot |

Every number below is from this host. The OpenGL cases had been run once
before, a week earlier, on another host of the same service (a Xeon @ 2.30
GHz), before the session was interrupted and restarted here; that set is kept
as a second sample and is named where it is used (sections 3 and 7, finding 3,
and the picture of the panel).

## 2. How a run goes

One Blender process a case. The tool builds the scene, switches the viewport
to Rendered, and drives everything from a `bpy.app.timers` callback, one step
a pass of Blender's main loop, so Blender's own redraws, the add-on's timers
and its worker thread run exactly as they do under a hand. It reads the
add-on's state between frames and prints it; the add-on's own lines appear in
the same console between the tool's.

- **At rest** means: the add-on has parked a full-size refine of the view the
  viewport asks for, and its worker is idle (arming is over).
- **A moving frame** is one `Kit.draw` (a `Viewport._rt_step`). **N** is what
  the kit measured for it, `gpu_ms + prep_ms`: the number the panel rounds
  into `on -- N ms a moving frame`.
- The view is moved three ways: **a step at a time** (set the view, wait until
  the picture of that view has been drawn and blitted, set the next: 16 + 8
  orbit steps of 3 degrees, 8 pan steps, 8 zoom steps), **as a stream** (a new
  view on every pass of the main loop for six seconds, as a mouse sends them),
  and with **simulated middle-mouse drags** through Blender's own
  `view3d.rotate`, `view3d.move` and `view3d.zoom`
  (`--enable-event-simulate`).
- **The comparison of step 3.** The moment a motion stops the tool reads the
  target the hardware frame is in (`Viewport._rt_out`, and the kit's G-buffer
  target) and the screen; when the refine of the same view has parked it takes
  the parked frame, the screen again, and the CPU's own G-buffer of that
  refine. So for one view there are the moving picture and the picture at rest
  as float arrays, the hardware's triangle and barycentrics per pixel against
  the CPU's, and the two screens.
- **The panel line** is the string `ui._realtime_note(scene.halcyon)` returns,
  which is the function the Performance panel draws from. The panel itself was
  photographed once (the picture in section 3).
- **Nothing of the add-on was changed.** Five functions were wrapped so that
  what they return is written down (`realtime._ids_share`, `_differ_share`,
  `arm`; `Viewport._rt_step`; `HalcyonRenderEngine.view_draw`); each wrapper
  hands the original's result back untouched. One case (`s_720_ps1_pure`) ran
  with nothing wrapped at all, and reached the same pictures.

**What ran:** 43 cases and 32 repeated sessions on OpenGL and 43 cases and 32
repeated sessions on Vulkan of Blender 5.3.1, and 40 sessions of 5.2.6 and
5.1.2: 190 Blender sessions. 190 ran their case to the end; 190 ended with
`Blender quit` and exit code 0. (One more repeat of 5 cases on OpenGL ran
while a check of the repository's own tests loaded the machine. Those 5 are
the cases at the 25 ms budget, so that repeat was set aside for the overlap
alone and run again; its sessions also ended in order.)

## 3. Step 2: it arms, and the picture follows the camera at full size

**The console of one session** (5.3.1, OpenGL, 1280 x 720 region, the default
Preview Scale 4), whole, as far as the add-on wrote it:

```
[Halcyon GPU] shadow bake: 1 map face(s) on the device; host 3 ms, upload 42 ms, dispatch 33 ms, read 1 ms
[Halcyon viewport] split (ms): plan 26, pack_upload 11, draw_read 12, composite 202, burst 4+7, COMPILE 3x 27, raster 37, gbuf MISS(first), export meshes 6x 5 (+0 cached) dirt 14u, marshal 22x exec 112 wait 58. Paste this line.
```

Before Rendered the panel line reads
`Real-time navigation: ready -- arms when a frame finishes at rest`. The kit
arms behind the first refine (building and trying the kit took OpenGL 0.1 s at
320 x 180, 0.6 s at 1280 x 720, 1.4 s at 1920 x 1080; Vulkan 0.1 s at 320 x
180, 0.7 s at 1280 x 720, 1.6 s at 1920 x 1080): at the first rest the line
reads `Real-time navigation: on -- N ms a moving frame`. That was so in every
armed case, on both backends, in all three Blenders; the orientation the trial
found was `(front_cw False, yflip 1.0)`, the first candidate, every time (and
it is a finding of the winding too: see `x_cull` in section 6).

![The Performance panel beside the rendered viewport](../../docs/r255_driver_panel.png)

*Blender 5.3.1, OpenGL, a 1920 x 1080 window at the default layout (the
viewport region is 1574 x 952 there and, at Preview Scale 4, the frame 393 x
238), after an orbit: the Performance panel as Blender draws it, found with
the Properties editor's own search. Taken on the earlier host.*

**What the trial measured at first use** (the wrapped functions; a kit is not
used past 2 %): on the default scene, at the four sizes, the hardware named
another triangle than the CPU's G-buffer on 0.0042 to 0.0123 % of pixels, a
largest barycentric gap of 0.0038 where the triangle is the same, and a
replayed picture more than 0.03 from the refine's on 0.0028 to 0.0085 % of
pixels. Over every session that armed, the largest share of pixels naming
another triangle at the trial was 0.08 % (`x_saturn`) -- but for the
coincident plane of finding 2, at 1.89 %.

**N, and what the screen got.**

| region | Preview Scale | frame | backend | N, a step at a time: median (min-max) ms | N, streamed: median (min-max) ms | of N, CPU preparation ms | hardware frames a second, streamed | the window's own redraw and swap ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1280 x 720 | 4 | 320 x 180 | OpenGL | 14 (13-19) | 14 (13-19) | 2.9 (2.6-4.7) | 17.5 | 36 |
| 1280 x 720 | 4 | 320 x 180 | Vulkan | 16 (13-20) | 17 (14-22) | 2.9 (2.6-4.4) | 14.6 | 45 |
| 1280 x 720 | 1 | 1280 x 720 | OpenGL | 112 (107-135) | 121 (111-148) | 2.9 (2.7-4.2) | 6.0 | 38 |
| 1280 x 720 | 1 | 1280 x 720 | Vulkan | 123 (113-153) | 132 (121-156) | 2.9 (2.7-6.0) | 5.4 | 47 |
| 1920 x 1080 | 4 | 480 x 270 | OpenGL | 23 (21-29) | 26 (23-33) | 3.0 (2.7-4.3) | 8.8 | 79 |
| 1920 x 1080 | 4 | 480 x 270 | Vulkan | 25 (22-33) | 28 (23-42) | 2.8 (2.6-4.1) | 7.7 | 98 |
| 1920 x 1080 | 2 | 960 x 540 | OpenGL | 67 (66-70) | 73 (68-84) | 2.9 (2.7-3.0) | 6.3 | (same window) |
| 1920 x 1080 | 2 | 960 x 540 | Vulkan | 84 (72-97) | 91 (72-112) | 3.2 (2.7-5.9) | 5.2 | (same window) |
| 1920 x 1080 | 1 | 1920 x 1080 | OpenGL | 248 (240-253) -- 3 frames, then the valve | no hardware frame | 3.1 (3.0-3.4) | 0 (drafts: 3.6 a second at 320x180) | 83 |
| 1920 x 1080 | 1 | 1920 x 1080 | Vulkan | 264 (258-297) -- 3 frames, then the valve | no hardware frame | 3.0 (2.8-3.1) | 0 (drafts: 3.0 a second at 320x180) | 100 |

**The other host.** The same OpenGL cases a week earlier, on a Xeon @ 2.30 GHz
of the same service: N = 12, 95, 20, 59 and 220 ms down the five OpenGL rows
(231, 212, 220 ms at 1920 x 1080 before the valve). Of the 55 views both hosts
reached by the same waited-for steps, 55 have the same count of pixels over
0.03 on the two; the count of pixels that are an 8-bit step apart moves by 0
to 2 from one CPU to the other. The pictures are the driver's; the
milliseconds are the machine's.

- **The picture follows the camera at the resting frame's own size.** While a
  kit was armed every step of every motion was drawn by the hardware road, at
  the refine's size, and no draft parked: OpenGL 1,568 hardware frames and 0
  drafts over 21 cases; Vulkan 1,472 hardware frames and 0 drafts over 21
  cases. With Real-Time Navigation off the same orbit is drawn as 320 x 180
  drafts of a 1280 x 720 refine and 160 x 90 drafts of a 320 x 180 one
  (`s_720_ps1_off`, `s_720_ps4_off`), which is 1.92's road. On Device: CPU the
  line reads `needs Device set to GPU`.
- **N is the driver's time.** The CPU's share of a moving frame was 2.9 ms in
  the median and 4.0 ms at the 95th percentile (832 frames at the pixel rate;
  the medians of the two backends are 2.9 and 2.9 ms), the same at every size
  from 320 x 180 to 1920 x 1080 as the write-up says it should be (nothing in
  it is per pixel); the rest is llvmpipe filling the frame on the CPU -- the
  geometry pass, nine recorded full-screen passes (six materials, the sky, the
  display transform, the colour depth) and the present pass, in RGBA32F --
  which is why N grows with the pixels here and why none of these N are a
  card's.
- **At 1920 x 1080 this machine sits on the 200 ms valve**, and the valve did
  what it was built for:
  - **OpenGL.** At the first rest the panel read `on -- 282 ms a moving frame`
    (the trial's replay: finding 4). The moving frames then took 248, 253, 240
    ms, and after the third in a row over 200 the kit was withdrawn:

    ```
    [Halcyon viewport] real-time navigation stopped: a moving frame takes 240 ms at 1920x1080 on this machine, which holds the interface; drafts leave it free
    ```

    The panel line became
    `this frame navigates on drafts (a moving frame takes 240 ms at 1920x1080 on this machine, which holds the interface; drafts leave it free)`,
    the remaining 13 steps of that orbit were drafts of 320x180 (as in 1.92;
    3.6 a second in the stream that followed), and each later rest at that
    size was refused from memory (the console says so once:
    `real-time navigation: this frame takes the standard road (...)`, with the
    same words). The verdict is kept for that pixel count alone (`slow`:
    2,073,600 pixels): with Preview Scale set to 2 in the same session (960 x
    540) the kit armed again at the next rest and drew at 67 ms.
  - **Vulkan.** The same, step for step: `on -- 389 ms a moving frame` at the
    first rest, moving frames of 297, 258, 264 ms, the same line with 264 ms
    in it, 13 drafts of 320x180 (3.0 a second in the stream), `slow` for
    2,073,600 pixels, and 84 ms a frame at Preview Scale 2.
- **The zero-delay timer runs before the redraw it feeds.** This was on the
  changelog's list of things only a real Blender could say. Measured with
  `view_draw` and `_rt_step` wrapped, over the 1,230 moving frames that were
  waited for (615 on OpenGL, 615 on Vulkan): in 1,230 of them the first redraw
  after the slice blitted that slice's own picture, a median 0.9 ms after the
  slice returned (largest 3.5 ms). Between setting the view and the slice
  there was exactly one redraw in 1,228 of them (the other 2, in `s_1080_ps1`
  on Vulkan at 1920 x 1080, where a step took 0.7 s and more, had two; both
  were blitted by the next redraw all the same). So the moving picture is not
  a redraw late. That one redraw is the one whose `view_draw` learns of the
  new view and asks for the slice; the slice begins a median 42 / 48 ms at
  1280 x 720 and 82 / 95 ms at 1920 x 1080 after it began (OpenGL / Vulkan),
  which is that redraw finishing and swapping on this driver (next item), not
  a wait. A view that is waited for therefore costs two redraws, and when
  views stream in on every pass of the loop each redraw shows the frame of the
  view before it: one hardware frame a redraw (6.0 frames and 6.2 redraws a
  second in the OpenGL stream at 1280 x 720).
- **On this driver the window costs more than the frame.** A redraw and swap
  of the Blender window alone (`wm.redraw_timer`, at rest) is OpenGL 36 to 41
  ms at 1280 x 720 and 79 to 83 ms at 1920 x 1080; Vulkan 44 to 48 ms at 1280
  x 720 and 98 to 100 ms at 1920 x 1080: llvmpipe draws Blender's whole
  interface on the CPU as well. That, not N, bounds the cadence at the small
  sizes, and it is why a streamed orbit shows fewer frames a second than 1000
  / N.

## 4. Step 3: a moving frame against the frame at rest

Same view, the moving picture read from the hardware's target the moment the
motion stopped, the picture at rest when its refine had parked.

| frame | backend | views compared | pixels where the hardware named another triangle | picture more than 0.03 apart | ... of them where the triangle is the same | same triangle, not equal (8-bit steps) | largest barycentric gap, same triangle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 320 x 180 | OpenGL | 4 | 5-11 (0.0087-0.0191%) | 1-6 | 0 | 1-5 | 0.0002 |
| 320 x 180 | Vulkan | 4 | 5-11 (0.0087-0.0191%) | 1-6 | 0 | 1-5 | 0.0002 |
| 480 x 270 | OpenGL | 4 | 10-16 (0.0077-0.0123%) | 4-6 | 0 | 6-14 | 0.0005 |
| 480 x 270 | Vulkan | 4 | 10-15 (0.0077-0.0116%) | 2-6 | 0 | 6-13 | 0.0005 |
| 960 x 540 | OpenGL | 2 | 35-45 (0.0068-0.0087%) | 8-23 | 0 | 17-34 | 0.0006 |
| 960 x 540 | Vulkan | 2 | 40-44 (0.0077-0.0085%) | 11-32 | 0 | 13-33 | 0.0003 |
| 1280 x 720 | OpenGL | 11 | 28-50 (0.0030-0.0054%) | 3-24 | 0 | 33-202 | 0.0035 |
| 1280 x 720 | Vulkan | 11 | 28-50 (0.0030-0.0054%) | 3-24 | 0 | 41-198 | 0.0035 |

(The 1280 x 720 rows are `s_720_ps1`, the same run with nothing wrapped and
the run driven by the mouse. The unwrapped run has pictures but no triangle
ids to set beside them, so the columns about triangles are of the other seven
views.)

- **No jump.** At default settings the two pictures differ by more than 0.03
  (the add-on's own tolerance) on OpenGL 0.0003 to 0.0104 % (1 to 24 pixels,
  the 17 views with triangle ids); Vulkan 0.0003 to 0.0104 % (1 to 32 pixels,
  the 17 views with triangle ids) of the frame, and **every one of those
  pixels is a pixel where the hardware named another triangle than the CPU**.
  Where both name the same triangle no pixel was more than 0.03 apart, in any
  view, on either backend.
- **Those pixels are edges.** OpenGL: of the 37, 46, 50, 43 such pixels of 4
  views at 1280 x 720, 31, 41, 43, 42 lie on an edge of one of the two
  triangles named (its smallest barycentric under 0.002) and 0, 2, 1, 1 on the
  outline of the geometry against the backdrop; Vulkan: of the 37, 46, 50, 44
  such pixels of 4 views at 1280 x 720, 31, 41, 43, 38 lie on an edge of one
  of the two triangles named (its smallest barycentric under 0.002) and 0, 2,
  1, 2 on the outline of the geometry against the backdrop. The few that are
  left are where two surfaces touch (the cone on the floor, the ball's foot):
  the same depth to within a z step. They are the driver's fill rule and the
  CPU's deciding a tie differently: by design, and the changelog's
  "silhouette" case.
- **A few pixels are one 8-bit step apart.** Where the triangle is the same
  the hardware's barycentrics differ from the CPU's in the seventh decimal
  (median 9e-8 on the floor, 1e-6 on the small triangles), and a handful of
  pixels land on the other side of an 8-bit rounding in the QUANT stage: 1 to
  65 pixels a view over 8 views, the largest 2 steps of 255 in one channel.
  Invisible, and far inside every tolerance.
- **The screens say the same.** Read from the X server's memory, the screen
  while moving and the screen at rest differ on the same handful of pixels at
  Preview Scale 1 (the column is in the tool's output); at Preview Scale 4
  each frame pixel is sixteen screen pixels, so the same few edges read as a
  few hundred.
- **The audits agree.** Each kit was audited at its first two rests after a
  motion; every audit of a default-settings case passed, with the same handful
  of pixels over tolerance.

![A moving frame, the frame at rest, and where they differ](../../docs/r255_driver_moving_rest.png)

*`s_720_ps1`, OpenGL, the view an orbit stopped at; a 640 x 360 part of the
1280 x 720 frame at its own pixels. Red: the hardware named another triangle
(each mark grown to 3 x 3 so that one pixel can be seen). Blue: the same
triangle, an 8-bit step apart.*

The five glare stages were looked at with Glow (`x_glow`): the kit arms, the
line reads `on -- N ms a moving frame; moving frames leave out glow`, the
console says
`real-time navigation: motion frames leave out glow (the frame at rest has them)`,
and the frame at rest differs from the moving one by the glow and by nothing
else over tolerance (OpenGL 19 to 27 pixels over 0.03, 0 of them on a same
triangle; 50 to 1911 pixels more than one 8-bit step apart; Vulkan 19 to 20
pixels over 0.03, 0 of them on a same triangle; 50 to 1933 pixels more than
one 8-bit step apart).

## 5. Step 4: what did not arm

**Nothing was refused by a driver.** `the driver refused the geometry pass`
and `the driver refused the present pass` were printed by no run: the four
geometry programs (`HAL_RT_IDS`, `HAL_RT_LIN`, `HAL_RT_IDS_P`, `HAL_RT_LIN_P`)
and `HAL_RT_PRESENT` compiled and drew on OpenGL and on Vulkan in every
Blender tried, so there is no compile log to show. Every frame that did not
arm was one of the designed fallbacks, named in the panel and on the console.
By the panel line at the first rest, one line of each kind as it was shown
(the numbers in it differ from case to case; section 10 has the console's):

- `off`  
  `s_720_ps1_off`, `s_720_ps4_off`
- `needs Device set to GPU`  
  `s_720_ps1_cpu`
- `this frame navigates on drafts (the corner light of 6 vertex-rate materials is relit for each camera and costs 32 ms of CPU work a frame at 3156 triangles (the budget is 25))`  
  `v_vertex`, `v_vertex_light` (OpenGL only), `v_face`, `x_dreamcast`,
  `x_psp`, `x_snes`, `x_saturn` (Vulkan only) -- in the first session of each;
  over the sessions of finding 3 the lighter of these go either way
- `this frame navigates on drafts (Near Clip: Reject (whole-triangle rejection))`  
  `v_psx`, `v_psx_game`, `v_psx_hires`, `v_ps2`, `v_renderware_ps2`,
  `v_gta_ps2`
- `this frame navigates on drafts (N64 coverage anti-aliasing)`  
  `x_n64`
- `this frame navigates on drafts (the GC_14E2 depth encoding)`  
  `x_gamecube`
- `this frame navigates on drafts (the hardware G-buffer differs from the CPU's on 13.4% of pixels (barycentric gap 0.004))`  
  `x_decal_big`, `x_decal_session`, `x_decal_dead`
- `this frame navigates on drafts (a moving frame takes 240 ms at 1920x1080 on this machine, which holds the interface; drafts leave it free)`  
  `s_1080_ps1`, after its first moving frames (it armed first: section 3)

## 6. Step 5: the variants

All at a 1280 x 720 region with Preview Scale 1 (frames of 1280 x 720), 16 + 8
steps and a six-second stream each.

| case | what | at the first rest | geometry programs | N ms, OpenGL: median (min-max) | N ms, Vulkan: median (min-max) | of N, CPU preparation ms | views compared, OpenGL: pixels over 0.03 (of them on a same triangle) | views compared, Vulkan: pixels over 0.03 (of them on a same triangle) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v_ortho` | an orthographic view | armed | IDS | 134 (122-183) | 140 (127-179) | 3.0 (2.5-7.4) | 6 (0), 1 (0), 6 (0), 5 (0) | 6 (0), 1 (0), 6 (0), 3 (0) |
| `v_vertex` | Shading Rate: Vertex | not armed: the 25 ms budget | -- | -- | -- | -- | -- | -- |
| `v_vertex_light` | ... on three meshes (974 triangles, 3 materials) | OpenGL: not armed: the 25 ms budget / Vulkan: armed | IDS | -- | 58 (55-68) | 13.9 (13.3-16.6) | -- | 5 (0), 9 (0), 5 (0) |
| `v_face` | Shading Rate: Face | not armed: the 25 ms budget | -- | -- | -- | -- | -- | -- |
| `v_face_light` | ... on three meshes | armed | IDS | 53 (50-61) | 58 (54-70) | 11.7 (10.8-15.4) | 13 (0), 11 (0), 14 (0) | 13 (0), 11 (0), 14 (0) |
| `v_painters` | Depth Method: Painter's algorithm | armed | IDS_P | 119 (110-141) | 125 (114-216) | 3.6 (3.3-10.6) | 3 (0), 8 (0), 1 (0) | 3 (0), 8 (0), 2 (0) |
| `v_principled` | Principled BSDF materials | armed | IDS | 113 (109-132) | 131 (123-182) | 2.7 (2.5-4.0) | 19 (0), 19 (0), 25 (0) | 19 (0), 19 (0), 21 (0) |
| `v_psx` | preset PlayStation | not armed: Near Clip: Reject | -- | -- | -- | -- | -- | -- |
| `v_psx_game` | ... with Convert to Game > From Preset | not armed: Near Clip: Reject | -- | -- | -- | -- | -- | -- |
| `v_psx_hires` | preset PlayStation high-res | not armed: Near Clip: Reject | -- | -- | -- | -- | -- | -- |
| `v_ps2` | preset PlayStation 2 | not armed: Near Clip: Reject | -- | -- | -- | -- | -- | -- |
| `v_renderware_ps2` | preset RenderWare on PlayStation 2 | not armed: Near Clip: Reject | -- | -- | -- | -- | -- | -- |
| `v_gta_ps2` | preset GTA-era PS2 | not armed: Near Clip: Reject | -- | -- | -- | -- | -- | -- |

- **An orthographic view arms** and compares like the perspective one. So does
  switching between the two in one session, with one thing to know: see
  finding 5.
- **Painter's algorithm arms on its own program** (`HAL_RT_IDS_P`: the polygon
  order as a texture fetched in the vertex stage, `gl_FragDepth` from it); the
  CPU's share is the sort, about 3 ms on this scene.
- **A Principled BSDF scene arms.** All six materials shade in one program on
  the card (the first refine compiles one shader where the Halcyon Shader
  scene compiles three) and the comparison is the Halcyon Shader scene's.
- **Shading Rate: Vertex and Face are a matter of the 25 ms budget**, which is
  a budget of this machine's CPU: on the six-material scene they were refused,
  by name, in 20 of 20 sessions; on three meshes (974 triangles, three
  materials) they armed in 16 of 20 and then compare like the rest. See
  finding 3.
- **The PlayStation family is refused by name and navigates on drafts, as in
  1.92**:
  `this frame navigates on drafts (Near Clip: Reject (whole-triangle rejection))`
  under PSX, PSX with Convert to Game, PSX high-res, PS2, RenderWare PS2 and
  GTA PS2, on both backends; drafts of 320 x 180 park while the view moves.

**Beyond the list**, because the four geometry programs carry more than the
default scene asks of them:

| case | what | at the first rest | geometry programs | N ms, OpenGL: median (min-max) | N ms, Vulkan: median (min-max) | of N, CPU preparation ms | views compared, OpenGL: pixels over 0.03 (of them on a same triangle) | views compared, Vulkan: pixels over 0.03 (of them on a same triangle) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `x_cull` | Backface Cull: the winding | armed | IDS | 109 (104-123) | 147 (122-170) | 3.0 (2.6-5.6) | 11 (0), 15 (0), 22 (0) | 11 (0), 15 (0), 11 (0) |
| `x_z16` | Z-Buffer Bits 16: the rounded depth | armed | IDS | 116 (106-160) | 134 (120-161) | 3.0 (2.7-4.6) | 23 (0), 46 (0), 54 (0) | 23 (0), 46 (0), 24 (0) |
| `x_texture` | a checker on the floor, perspective correct | armed | IDS | 112 (107-120) | 127 (117-157) | 2.9 (2.7-4.5) | 19 (0), 21 (2), 26 (1) | 19 (0), 21 (2), 16 (3) |
| `x_affine` | ... with Perspective Correction off (the no_perspective program) | armed | IDS, LIN | 118 (113-131) | 141 (124-189) | 2.9 (2.7-4.0) | 19 (0), 21 (2), 31 (2) | 19 (0), 21 (2), 23 (0) |
| `x_painters_affine` | ... and Painter's algorithm | armed | IDS_P, LIN_P | 126 (117-146) | 134 (124-151) | 3.7 (3.2-4.9) | 3 (0), 10 (2), 10 (0) | 3 (0), 10 (2), 10 (1) |
| `x_glow` | Glow: a stage moving frames leave out | armed | IDS | 114 (108-130) | 126 (114-178) | 2.9 (2.6-7.5) | 19 (0), 19 (0), 27 (0) | 19 (0), 19 (0), 20 (0) |
| `x_snap` | Vertex Snapping, 2 px grid; the floor crosses the near plane | armed | IDS | 118 (109-146) | 137 (122-175) | 3.0 (2.6-4.5) | 187 (21), 160 (13), 234 (4) | 187 (21), 160 (13), 152 (3) |
| `x_snap_far` | ... from far enough that nothing crosses the near plane | armed | IDS | 69 (66-82) | 83 (74-96) | 2.9 (2.6-4.2) | 85 (0), 97 (0), 149 (0) | 85 (0), 97 (0), 113 (0) |
| `x_saturn` | preset Saturn: Painter's, affine textures, culling, a 1 px vertex grid | OpenGL: armed / Vulkan: not armed: the 25 ms budget | IDS_P, LIN_P | 80 (74-99) | -- | 21.0 (19.3-28.0) | 308 (0), 383 (0), 595 (0) | -- |
| `x_snes` | preset SNES: Painter's, an adaptive 8-bit palette | not armed: the 25 ms budget | -- | -- | -- | -- | -- | -- |
| `x_dreamcast` | preset Dreamcast (vertex rate) | not armed: the 25 ms budget | -- | -- | -- | -- | -- | -- |
| `x_dreamcast_light` | ... on three meshes | armed | IDS | 59 (55-71) | 77 (64-91) | 15.3 (13.6-22.9) | 7 (1), 9 (0), 7 (0) | 7 (1), 9 (0), 8 (0) |
| `x_psp` | preset PSP (vertex rate, culling) | not armed: the 25 ms budget | -- | -- | -- | -- | -- | -- |
| `x_psp_light` | ... on three meshes | armed | IDS | 64 (53-102) | 71 (67-87) | 14.8 (13.5-22.5) | 3 (0), 6 (1), 2 (0) | 3 (0), 6 (1), 4 (2) |
| `x_n64` | preset N64: expected refused (coverage) | not armed: N64 coverage | -- | -- | -- | -- | -- | -- |
| `x_gamecube` | preset GameCube: expected refused (depth encoding) | not armed: the depth encoding | -- | -- | -- | -- | -- | -- |
| `x_decal` | a 2.6 unit plane lying in the floor's own plane (coincident surfaces) | armed | IDS | 125 (119-143) | 141 (124-182) | 3.1 (2.7-4.7) | 18043 (0), 5682 (0), 24700 (0) | 18043 (0), 5682 (0), 28095 (0) |
| `x_decal_big` | ... 7 units | not armed: the trial | -- | -- | -- | -- | -- | -- |

- **Backface Cull** arms with the first orientation, and here the trial can
  tell the winding (without culling it cannot): `front_cw False` is right on
  both backends. With the large coincident plane of finding 2 in view the four
  candidates read 5.9 %, 71.4 %, 88.5 %, 72.1 %.
- **A 16-bit z-buffer** (the `roundEven` path of the fragment stage) arms;
  ties between surfaces one z step apart fall the other way on a few dozen
  more pixels than at 24 bits.
- **`no_perspective` is honoured on both backends**: with Perspective
  Correction off the kit draws the screen-linear twin (`HAL_RT_LIN`), and the
  affine-mapped checker of the moving frame is the frame at rest's.
- **Where a same triangle is over tolerance at all** in these tables it is one
  or two pixels of a view, on a discontinuity of the shading itself: a
  checker's edge (`x_texture`, `x_affine`: barycentrics 1e-8 apart, the other
  square's colour) or a hard shadow's (`x_cull`).
- **Saturn** exercises the most in one frame -- Painter's, affine textures,
  culling and a 1 px vertex grid -- and arms where its CPU share is measured
  under the budget (finding 3); its differences are polygon edges on the
  snapped grid. **SNES, Dreamcast and PSP** sit on the same budget.
- **N64 and GameCube are refused by name** (`N64 coverage anti-aliasing`,
  `the GC_14E2 depth encoding`), as the write-up lists them.

## 7. Step 6: backends, and Blender versions

| Blender | backend | driver as Blender reports it | cases | armed, of the eight that should on any machine | orientation | geometry programs drawn | N at 1280 x 720 ms | preset Saturn (at the 25 ms budget: finding 3) | the PlayStation preset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5.1.2 (ec6e62d40fa9) | OPENGL | llvmpipe (LLVM 20.1.2, 256 bits), 4.5 (Core Profile) Mesa 25.2.8-0ubuntu0.24.04.5 | 10 | 8 of 8 | (False, 1.0) | IDS, IDS_P, LIN, LIN_P | 116 (109-163) | armed | `this frame navigates on drafts (Near Clip: Reject (whole-triangle rejection))` |
| 5.1.2 (ec6e62d40fa9) | VULKAN | llvmpipe (LLVM 20.1.2, 256 bits), llvmpipe Mesa 26.0.8-1ubuntu0.3 (LLVM 20.1.2) | 10 | 8 of 8 | (False, 1.0) | IDS, IDS_P, LIN, LIN_P | 123 (115-158) | armed | `this frame navigates on drafts (Near Clip: Reject (whole-triangle rejection))` |
| 5.2.6 LTS (7ff2de0bb2c1) | OPENGL | llvmpipe (LLVM 20.1.2, 256 bits), 4.5 (Core Profile) Mesa 25.2.8-0ubuntu0.24.04.5 | 10 | 8 of 8 | (False, 1.0) | IDS, IDS_P, LIN, LIN_P | 116 (109-130) | not armed: the 25 ms budget | `this frame navigates on drafts (Near Clip: Reject (whole-triangle rejection))` |
| 5.2.6 LTS (7ff2de0bb2c1) | VULKAN | llvmpipe (LLVM 20.1.2, 256 bits), llvmpipe Mesa 26.0.8-1ubuntu0.3 (LLVM 20.1.2) | 10 | 8 of 8 | (False, 1.0) | IDS, IDS_P, LIN, LIN_P | 123 (114-157) | not armed: the 25 ms budget | `this frame navigates on drafts (Near Clip: Reject (whole-triangle rejection))` |
| 5.3.1 (6dba84d904e6) | OPENGL | llvmpipe (LLVM 20.1.2, 256 bits), 4.5 (Core Profile) Mesa 25.2.8-0ubuntu0.24.04.5 | 10 | 8 of 8 | (False, 1.0) | IDS, IDS_P, LIN, LIN_P | 112 (107-135) | armed | `this frame navigates on drafts (Near Clip: Reject (whole-triangle rejection))` |
| 5.3.1 (6dba84d904e6) | VULKAN | llvmpipe (LLVM 20.1.2, 256 bits), llvmpipe Mesa 26.0.8-1ubuntu0.3 (LLVM 20.1.2) | 10 | 8 of 8 | (False, 1.0) | IDS, IDS_P, LIN, LIN_P | 123 (113-153) | not armed: the 25 ms budget | `this frame navigates on drafts (Near Clip: Reject (whole-triangle rejection))` |

The ten cases of this table are the ones run in all three Blenders (5.3.1 ran
all 43 on both backends). OpenGL and Vulkan, and the three Blenders, agree in
everything that was looked at: what arms -- but for the cases at the 25 ms
budget, which go either way from session to session on both (finding 3) -- the
orientation, the programs, the refusals and their words, and, because the
rasteriser behind both backends is llvmpipe, nearly to the pixel in the
comparisons (of the 53 views both reached by the same waited-for steps, 53
have the same count of pixels over 0.03 on the two backends, and 34 the same
count of pixels that are not equal at all). The very first session a machine
runs on each backend pays the shader compiler: the first refine's split line
read `COMPILE 3x 349` (ms) on OpenGL and `COMPILE 3x 1047` on Vulkan in the
first sessions of all (on the earlier host), and about 20 ms in every session
since, out of the drivers' shader caches on disk. What the Vulkan run adds is
that Blender's Vulkan backend takes the same CreateInfos (`depth_write: ANY`,
`no_perspective`, a `flat` interface, a sampler read in the vertex stage),
that a written depth and the power-of-two scale behave the same there, and
that the Y direction needs no flip on either. Metal could not be tried.

## 8. Findings

Numbered so that they can be answered one at a time. 1 to 3 are differences or
limits a user can meet; 4 to 7 are small.

**1. Vertex Snapping, where a triangle crosses the near plane: what lies on it
sits a fraction of a pixel elsewhere in a moving frame.** This is the
changelog's own open point ("the hardware clips after the snap, the CPU snaps
after the clip"), now measured.

- *Seen in* `x_snap`: Vertex Snapping on, Snap Grid 2 px, the default view, in
  which the 20-unit floor passes behind the camera. On the floor's two
  triangles the hardware's barycentrics differ from the CPU's by 1.4e-04 to
  1.8e-04 in the median over three views (2.5e-04 to 3.9e-04 at the 99th
  percentile) -- some 0.003 units on the surface, about half a pixel in this
  view -- where without the snap, and with it on every triangle that does not
  cross the near plane, they agree to between 1e-7 and 2e-6.
- *In the picture:* where both roads name the same triangle, 0.9 to 1.7 % of
  the frame is not equal (every shadow edge on the floor), 2,622 to 6,452
  pixels are more than one 8-bit step apart and 4 to 21 more than 0.03. The
  trial and both audits pass (0.02 % against 2 %), so the kit arms and nothing
  is said.
- *That the crossing is the cause:* `x_snap_far` is the same scene and
  settings from 30 units, where nothing crosses the near plane. The floor
  agrees to 9e-8 again and no pixel of a same triangle is more than one step
  apart (2 to 5 pixels not equal in a frame, 0 over one step).
- *Where it comes from, as far as it was read:*
  `core/raster.build_screen_tris` clips each triangle to the near plane and
  the guard band and THEN rounds every vertex of the clipped polygon to the
  grid, the new ones included; the vertex stage of `gpu/realtime._VERT` rounds
  the mesh's own vertices (none with `c.w` under 0.00001) and the driver clips
  afterwards.
- *By hand:* a floor larger than the view, a lamp that throws a shadow on it,
  Render > Geometry > Vertex Snapping with Snap Grid 2, Device: GPU; orbit,
  stop, and watch a shadow's edge on the floor as the frame rests.

![Vertex Snapping: the shadow edges on the floor](../../docs/r255_driver_snap.png)

*`x_snap`, OpenGL, a 640 x 360 part of the frame. Blue: the same triangle, not
equal (grown to 3 x 3). The red dots are edges on the 2 px grid.*

**2. Two coincident surfaces are settled differently by the two roads -- and
the first-use trial reads a scene's own z-fight as a hardware that draws
differently, up to switching the road off for the session.** The changelog
names coincident surfaces as a place a moving frame may differ. What it does
to the trial and the audits is new.

- *Seen in* `x_decal`: a 2.6-unit plane lying exactly in the floor's own
  plane, made after it. At rest the CPU's fill z-fights the two into a
  speckle; a moving frame z-fights them into bands. The pictures differ on 0.6
  to 3.0 % of the frame, depending on the view.
- *The 2 % limits then decide by the view.* With that small plane the trial
  passed at 1.89 % and the two audits at 1.96 % and 0.62 %; the next view
  compared was OpenGL 2.7 %; Vulkan 3.0 % apart and nobody was looking any
  more (a kit is audited at its first two rests). The same scene from a little
  nearer would have been refused at any of the three.
- *A larger one is refused* (`x_decal_big`, 7 units): the panel reads
  `this frame navigates on drafts (the hardware G-buffer differs from the CPU's on 13.4% of pixels (barycentric gap 0.004))`,
  and the console

  ```
  [Halcyon viewport] real-time navigation is off for this frame structure: the hardware G-buffer differs from the CPU's on 13.4% of pixels (barycentric gap 0.004). The standard road draws it
  ```

  All four orientations were tried: 13.4 %, 13.4 %, 87.7 %, 87.7 %.
- *Three such frame structures in a row end the session* (`x_decal_dead`: that
  scene; then Glow switched on; then Star Filter):

  ```
  [Halcyon viewport] real-time navigation is off for this session: the hardware G-buffer matched the CPU's on none of 3 different frames; the last: the hardware G-buffer differs from the CPU's on 15.9% of pixels (barycentric gap 0.000). The standard road draws every frame
  ```

  The plane was then hidden, which leaves the scene every other run arms on.
  The panel kept `off for this session (...)` and the view navigated on
  drafts; only a restart of Blender (or a driver reset) brings the road back.
  The rule behind it (`CALIBRATION_MISSES`: "past this many the driver is the
  suspect, not the frames") did not hold: the driver was not at fault.
- *The order of what is tried decides it.* In `x_decal_session` the third
  structure was Painter's algorithm, under which every polygon has one depth
  and the two roads agree (0.002 %): the trial passed, the orientation was
  learnt, the count of misses was cleared, and the same plane cost nothing
  more.
- *What would tell the two apart* (described, not done): the pixels at issue
  are the plane's own footprint -- in the first view compared, 18,070 of the
  18,106 pixels where the two roads name another triangle are pixels where one
  of them shows the plane and the other the floor -- which is where the CPU's
  own fill had two triangles at one depth. A trial that leaves such pixels out
  of its share, or that counts no miss toward the session when they explain
  the difference, would keep both the verdict on a driver that draws wrong and
  this scene's navigation.

![A plane lying in the floor's plane](../../docs/r255_driver_decal.png)

*`x_decal`, OpenGL, a 640 x 360 part of the frame: bands while moving, a
speckle at rest; red where the two name another triangle.*

**3. The 25 ms budget is this machine's CPU, it is asked once, at the first
rest, and a scene at its edge arms in one session and not in the next.**

- *Shading Rate: Vertex and Face.* On the six-material scene (3,156 triangles)
  the two rates were refused in 20 of 20 sessions, with a measure of 25 to 33
  ms. On three meshes (974 triangles, three materials) they armed in 16 of 20,
  and their moving frames then spend 11 to 21 ms of CPU each. A refusal reads

  ```
  [Halcyon viewport] real-time navigation: this frame takes the standard road (the corner light of 6 vertex-rate materials is relit for each camera and costs 32 ms of CPU work a frame at 3156 triangles (the budget is 25))
  ```

  The write-up's estimate (about 2 ms a material and 1.4 microseconds a
  triangle: 16 ms for the six-material scene, "real time up to about ten
  materials or 15,000 triangles") is not this CPU's.
- *Sessions, case by case.* Every case whose moving frame needs more than 10
  ms of CPU work, over all its sessions on this host (the presets cut the
  floor into a grid: 4,306 triangles):

  | case | armed, OpenGL (sessions) | armed, Vulkan (sessions) | the measure when refused, ms | CPU work of a moving frame when armed, ms |
  | --- | --- | --- | --- | --- |
  | Shading Rate: Vertex, six materials (`v_vertex`) | 0 of 5 | 0 of 5 | 25 to 33 | -- |
  | Shading Rate: Face, six materials (`v_face`) | 0 of 5 | 0 of 5 | 25 to 29 | -- |
  | Vertex, three meshes (`v_vertex_light`) | 3 of 5 | 4 of 5 | 25 to 30 | 13 to 19 |
  | Face, three meshes (`v_face_light`) | 4 of 5 | 5 of 5 | 26 | 11 to 21 |
  | preset Saturn (`x_saturn`) | 2 of 5 | 3 of 5 | 27 to 29 | 18 to 28 |
  | preset SNES (`x_snes`) | 3 of 5 | 0 of 5 | 25 to 30 | 19 to 32 |
  | preset Dreamcast (`x_dreamcast`) | 0 of 5 | 0 of 5 | 25 to 28 | -- |
  | preset PSP (`x_psp`) | 0 of 5 | 0 of 5 | 25 to 29 | -- |
  | Dreamcast, three meshes (`x_dreamcast_light`) | 1 of 1 | 1 of 1 | -- | 14 to 23 |
  | PSP, three meshes (`x_psp_light`) | 1 of 1 | 1 of 1 | -- | 13 to 22 |

  A refused scene is remembered for the session at its triangle count
  (`heavy`), so which of the two a user gets is decided once, at the first
  rest. On the faster host of a week earlier (OpenGL) the same cases armed in:
  Vertex on six materials 0 of 4, Saturn 4 of 4, SNES 2 of 3, Dreamcast 3 of
  4, PSP 1 of 4 sessions -- the edge moves with the CPU.
- *Two measures, each asked once, at the first rest.* While the kit is built
  `realtime._settle_vlight` relights each vertex-rate material once (on the
  worker, behind the refine) and refuses the kit when the sum passes 25 ms: 45
  of the 56 refusals of the table, one sample each, taken cold. A kit that
  passes is measured again by the trial, which draws a second moving frame
  when the first is over the budget and takes the smaller of the two
  (`a motion frame needs N ms of CPU work on the main thread`): the rest. The
  first can be well over what a moving frame then costs: a session of the
  three-mesh scene was refused with
  `the corner light of 2 vertex-rate materials is relit for each camera and costs 25 ms of CPU work a frame at 974 triangles (the budget is 25)`,
  where the sessions that armed spend 11 to 21 ms on the whole CPU share of
  every moving frame, all three materials included. On this machine the
  samples also share the cores with the driver, which is a CPU load itself
  (llvmpipe rasterises on all four); a card would leave them to it. The edge
  is there on any machine; where it lies, and how much it wanders, is this
  one's.
- *The budget is asked once.* A kit that passed is not measured again: armed
  kits of `x_saturn`, `x_snes` drew moving frames of up to 32 ms of CPU work
  and nothing withdrew them (the 200 ms valve looks at the whole frame, not at
  the CPU's share).
- *About the words.* Under Shading Rate: Face the line still says
  `vertex-rate materials`. The number of materials in it is how many had been
  measured when the budget was passed (3, 4, 5 or 6 for the one six-material
  scene, from session to session), not how many the scene has. And a measure
  that is over the budget by less than half a millisecond prints as the budget
  itself:
  `the corner light of 2 vertex-rate materials is relit for each camera and costs 25 ms of CPU work a frame at 974 triangles (the budget is 25)`.

**4. The number in the panel line is not always a moving frame's.**

- At the first rest the line already reads `on -- N ms a moving frame`, before
  anything has moved: N is the trial's replay, which reads whole frames back.
  At 1920 x 1080 it read OpenGL `on -- 282 ms a moving frame`; Vulkan
  `on -- 389 ms a moving frame` where the moving frames that followed took 240
  to 297 ms.
- After a kit is built again for a structure the session already trusts
  (another size, a setting changed and changed back) the line keeps the
  previous kit's last frame until something moves: at 960 x 540 it read OpenGL
  `on -- 240 ms a moving frame`; Vulkan `on -- 264 ms a moving frame`, the
  last 1920 x 1080 frame, and the first moving frame there took OpenGL 70 ms;
  Vulkan 97 ms.
- Both come from `realtime.LAST`: `frames` counts every `Kit._submit`, the
  trial's included, and arming a trusted structure leaves `prep_ms` and
  `gpu_ms` as they were. The first moving frame puts the line right.

**5. Switching between perspective and orthographic with a kit armed says
"stopped".** In `x_session` the first switch printed

```
[Halcyon viewport] real-time navigation stopped: the frame plan is gone (no cached plan covers this frame). The standard road draws the view
```

once; that transition was drawn by the standard road and the kit armed again
at the next rest (`on -- N ms a moving frame`, orthographic and back). It
works as built -- a kit is of one plan, and `plan_frame(hit_only=True)` has
none for the other projection -- but the line is the valve's wording for a
numpad key.

**6. A line a frame under quantised depth.** With the N64 or GameCube preset,
Z-Buffer Bits 16 or Vertex Snapping, the device's raster kernel prints

```
[Halcyon GPU] raster tie referral: 156 of 40983 covered pixels replayed with the CPU fill's arithmetic
```

for every frame it rasterises, drafts included: 44 lines in the 22 seconds of
`x_n64`. It is older than this round (`gpu/craster`'s "field instrument") and
no part of the real-time road; it shows here because these were the first long
viewport sessions on a driver.

**7. Small things, for the record.** Every session ended in an orderly quit
(`addon unregistered (clean shutdown)` in the add-on's fault log,
`Blender quit`, exit code 0) on both backends: 190 of 190 sessions. The
black-frame guard never fired (`guard 0` in every run). The add-on's own Run
Self Test has no real-time section yet, though `device.LAST_MESH` counts the
mesh passes drawn for one ("the field test and the suite read it"); the tool
beside this file is what such a section would do.

## 9. What the "Not right yet" list can say now, and what it still cannot

| the changelog's question | after this run |
| --- | --- |
| the fill rule against the CPU's on shared edges | measured on llvmpipe: 0.003 to 0.019 % of pixels name another triangle at default settings, all edge and depth ties; more on a vertex grid (finding 1's table). A hardware rasteriser follows the same top-left rule but breaks its own ties: **still to be seen on a card** |
| the depth it writes, scaled by a power of two | holds: no surface is lost to the clear in any view (perspective, orthographic, 24 and 16 bits); between coincident surfaces the two roads differ (finding 2) |
| a written depth and `no_perspective` on every backend | honoured on OpenGL and Vulkan; **Metal not tried** |
| what forty full-screen passes cost at 1920 x 1080 | **not answered**: the geometry pass, nine recorded passes and the present pass cost a CPU rasteriser OpenGL 248; Vulkan 264 ms here |
| whether the zero-delay timer runs before the redraw it feeds | it does: section 3 |
| the near clip by `min(c.z, c.w)` | holds: the floor crosses the near plane in every default view and its barycentrics agree to 9e-8 |
| a snapped vertex on a triangle that crosses the near plane | **differs**: finding 1 |
| the Principled emitter on a driver | compiles, shades and arms on both backends (`v_principled`) |

**To repeat all of this on a machine with a card** (the add-on installed,
Python 3 with nothing else needed):

```bash
python3 docs-dev/r255/first_driver_run.py --blender /path/to/blender --backend vulkan --out first-driver-run-out
```

It runs the 43 cases (about 18 minutes here), one Blender window each, writes
a `result.json`, a `console.log` and the compared pictures for each (what the
numbers of this report were taken from) and prints a summary;
`--cases s_720_ps1,s_1080_ps1` is the two-minute version, `--backend opengl`
(or `metal`) the other backends, `--list` the cases. On a monitor the redraws
wait for vsync, so read N (which the kit measures inside the frame) and not
the frames a second. What only that run can say: N on a card at 1280 x 720 and
1920 x 1080 and whether the valve stays quiet, that card's ties on shared
edges, findings 1 and 2 under its rasteriser, and Metal.

## 10. Every line the add-on printed

Every distinct line starting `[Halcyon` over all the sessions of 5.3.1 on both
backends: one example of each as it was printed (the numbers in it differ from
run to run), how often it was printed, and in which cases. The lines of the
real-time road first.

| the line, as it was printed once | times | in |
| --- | --- | --- |
| `[Halcyon viewport] real-time navigation is off for this frame structure: the hardware G-buffer differs from the CPU's on 13.4% of pixels (barycentric gap 0.004). The standard road draws it` | 10 | `x_decal_big`, `x_decal_session`, `x_decal_dead` |
| `[Halcyon viewport] real-time navigation is off for this session: the hardware G-buffer matched the CPU's on none of 3 different frames; the last: the hardware G-buffer differs from the CPU's on 15.9% of pixels (barycentric gap 0.000). The standard road draws every frame` | 2 | `x_decal_dead` |
| `[Halcyon viewport] real-time navigation stopped: a moving frame takes 240 ms at 1920x1080 on this machine, which holds the interface; drafts leave it free` | 2 | `s_1080_ps1` |
| `[Halcyon viewport] real-time navigation stopped: the frame plan is gone (no cached plan covers this frame). The standard road draws the view` | 2 | `x_session` |
| `[Halcyon viewport] real-time navigation: motion frames leave out glow (the frame at rest has them)` | 2 | `x_glow` |
| `[Halcyon viewport] real-time navigation: this frame takes the standard road (N64 coverage anti-aliasing)` | 2 | `x_n64` |
| `[Halcyon viewport] real-time navigation: this frame takes the standard road (Near Clip: Reject (whole-triangle rejection))` | 12 | `v_psx`, `v_psx_game`, `v_psx_hires`, `v_ps2`, `v_renderware_ps2`, `v_gta_ps2` |
| `[Halcyon viewport] real-time navigation: this frame takes the standard road (a motion frame needs 27 ms of CPU work on the main thread at 4306 triangles (the budget is 25))` | 11 | `v_face`, `x_dreamcast`, `x_psp`, `x_snes` |
| `[Halcyon viewport] real-time navigation: this frame takes the standard road (a moving frame takes 240 ms at 1920x1080 on this machine, which holds the interface; drafts leave it free)` | 2 | `s_1080_ps1` |
| `[Halcyon viewport] real-time navigation: this frame takes the standard road (the GC_14E2 depth encoding)` | 2 | `x_gamecube` |
| `[Halcyon viewport] real-time navigation: this frame takes the standard road (the corner light of 6 vertex-rate materials is relit for each camera and costs 26 ms of CPU work a frame at 3156 triangles (the budget is 25))` | 47 | `v_vertex`, `v_vertex_light`, `v_face`, `v_face_light`, `x_dreamcast`, `x_saturn` and 3 more |
| `[Halcyon viewport] real-time navigation: this frame takes the standard road (the hardware G-buffer differs from the CPU's on 13.4% of pixels (barycentric gap 0.004))` | 10 | `x_decal_big`, `x_decal_session`, `x_decal_dead` |
| `[Halcyon viewport] split (ms): gbuf MISS(first), export meshes 6x 5 (+0 cached) dirt 14u. Paste this line.` | 2 | `s_720_ps1_cpu` |
| `[Halcyon viewport] split (ms): plan 114, pack_upload 101, draw_read 260, composite 294, burst 4+255, COMPILE 3x 31, raster 288, gbuf MISS(first), export meshes 6x 5 (+0 cached) dirt 14u, marshal 22x exec 747 wait 123. Paste this line.` | 44 | `s_720_ps4`, `s_720_ps1`, `s_1080_ps4`, `s_1080_ps1`, `s_720_ps1_pure`, `s_720_ps1_off` and 16 more |
| `[Halcyon viewport] split (ms): plan 60, pack_upload 46, draw_read 112, composite 264, burst 4+107, COMPILE 3x 34, raster 154, gbuf off(painters), export meshes 6x 5 (+0 cached) dirt 14u, marshal 22x exec 401 wait 77. Paste this line.` | 4 | `v_painters`, `x_painters_affine` |
| `[Halcyon viewport] split (ms): plan 58, pack_upload 108, draw_read 54, composite 36, burst 0+53, raster 144, gbuf MISS(first), export meshes 6x 6 (+0 cached) dirt 14u, marshal 24x exec 291 wait 99. Paste this line.` | 74 | `v_vertex`, `v_vertex_light`, `v_face`, `v_face_light`, `v_ps2`, `v_renderware_ps2` and 7 more |
| `[Halcyon viewport] split (ms): plan 48, pack_upload 117, draw_read 53, composite 46, burst 0+51, raster 213, gbuf off(painters), export meshes 6x 6 (+0 cached) dirt 14u, marshal 21x exec 304 wait 68. Paste this line.` | 26 | `v_psx`, `v_psx_game`, `v_psx_hires`, `x_saturn`, `x_snes` |
| `[Halcyon GPU] post: the frame was not kept on the GPU (framebuffer format); uploaded once` | 8 | `v_ps2`, `v_renderware_ps2`, `v_gta_ps2`, `x_gamecube` |
| `[Halcyon GPU] raster tie referral: 267 of 40983 covered pixels replayed with the CPU fill's arithmetic` | 201 | `x_n64`, `x_gamecube`, `x_snap`, `x_snap_far`, `x_z16` |
| `[Halcyon GPU] shadow bake: 1 map face(s) on the device; host 3 ms, upload 88 ms, dispatch 36 ms, read 1 ms` | 96 | `s_720_ps4`, `s_720_ps1`, `s_1080_ps4`, `s_1080_ps1`, `s_720_ps1_pure`, `s_720_ps1_off` and 24 more |
| `[Halcyon convert] Material: Sony PlayStation / Gouraud, textured, 21 inputs carried (Toon Smooth has no console equivalent; Rim Light has no console equivalent)` | 12 | `v_psx_game` |

## Files

`docs-dev/r255/first_driver_run.py` (the tool: the runner outside Blender, one
case inside it), `docs-dev/r255/first_driver_run_cases.json` (the 43 cases),
`docs/r255_driver_panel.png`, `docs/r255_driver_moving_rest.png`,
`docs/r255_driver_snap.png`, `docs/r255_driver_decal.png` (the four pictures),
this file. No engine code was changed.
