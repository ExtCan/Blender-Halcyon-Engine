# Performance settings

Read this when a render is slow, or before choosing a device or turning
on Worker Processes.

## What costs time

- **Supersampling.** `aa_mode = 'SUPERSAMPLE'` with `aa_samples` 4
  renders 2 x 2 = 4 times the pixels, 9 renders 9 times; the console
  prints `internal resolution 1280x960 -- Samples 4 supersamples 2x2`.
  This is the first dial to check. `aa_mode` also has `EDGE`, `ADAPTIVE`
  and `ACCUMULATE`.
- **Shadow maps.** Each map is a rasterisation pass; a Point lamp bakes
  six. `shadow_map_size` 2048 costs 16 times 512. `cache_shadows`
  (default on) reuses maps while lamps and geometry hold still, which is
  most of the saving on an animation with static lighting.
- **Ray tracing**: `raytrace` (reflections, refractions, `ray_depth`),
  traced shadows with many `shadow_samples`, `ambient_occlusion`
  (`ao_samples`), `radiosity`, `reflection_blur_samples`.
- **Light passes** force CPU shading (`passes.md`).
- **Volumetric Lights and Light Shafts**: `spot_cone_samples`,
  `shaft_samples`.

## The dials

| Property | Default | What it does |
| --- | --- | --- |
| `output_scale` | `NONE` | Pixel Scale: render at 1/N and enlarge with nearest neighbour; `2X` costs a quarter, `4X` a sixteenth. Presets use it for the chunky look |
| `threads` | 1 | Shading threads. Measured neutral to slightly slower beyond 1, because NumPy holds the interpreter lock for small operations. Leave it |
| `use_processes` | False | **Worker Processes**: split the frame across separate Python processes. This is the setting that actually parallelises the CPU road |
| `process_count` | 0 | How many workers; 0 is one per core |
| `fast_background` | True | Evaluate the world once per output pixel rather than per supersample |
| `progressive` | True | Deliver coarse-to-fine passes while rendering |
| `preview_scale` | 4 | The rendered viewport draws at 1/N |
| `orbit_scale` | 0 (auto) | Pixel size for viewport frames while the view moves |
| `viewport_camera_frame` | False | In camera view, shade only inside the camera frame |
| `viewport_gpu` | True | Let the viewport use the GPU device when the device is GPU |
| `show_stats` | False | Print the per-stage timing table to the console |

Worker Processes pay off on large frames and heavy shading; on a small
frame the start-up of the pool costs more than it saves (here a 320x240
frame took longer with two workers than without). Workers that cannot
start fall back to rendering in Blender and the console says why.
Presets do not change `threads`, `use_processes`, `process_count`,
`preview_scale`, `progressive`, `seed` or the device.

Without Blender, `threads = 0` in a `RenderSettings` lets the core
choose; the skill's headless recipes set it.

## CPU or GPU

`scene.halcyon.render_device`: `CPU` (default) or `GPU`.

- **CPU**: every feature works. It is the reference picture.
- **GPU**: rasterisation, shading, the sky, the ink, the resolve and the
  post chain run through Blender's `gpu` module. Setting the device to
  GPU also switches on the three stage toggles `gpu_raster`,
  `gpu_shading`, `gpu_post`. Anything the GPU road cannot do falls back
  to the CPU **per frame and per stage**, with the reason on the console
  (`[Halcyon GPU] shading on the CPU: <reason>`). The result is meant to
  be the CPU's picture either way.

What to tell a user, plainly:

- The GPU road is proven against the CPU by a simulator and by Mesa's
  software drivers. **No hardware GPU has verified the 1.92 lighting
  work**, and the device's shadow-map bake has not run on one. If a GPU
  frame looks wrong, render it on the CPU and compare; the CPU is right
  by definition.
- A background Blender (`blender -b`, the `bpy` module) has no GPU
  context: a GPU-device render there is a CPU render with a console note.
- Things that send a frame or a stage back to the CPU, each named on the
  console: a caster mask on ray shadows, the Bryce and painted skies,
  world node graphs beyond a plain Background node (the Device tooltip's
  own list), any light pass, a `mainImage` Coded Shader, and light
  linking over 64 separate runs of objects.
- `bpy.ops.halcyon.selftest()` (Debug panel, needs Developer Options in
  the add-on preferences) renders a feature matrix on the user's own
  driver and copies a report to the clipboard. Ask for that report when
  a GPU problem is reported; it needs a real Blender window.

## A sensible order when a render is slow

1. Read the console: supersampling factor, shadow map notes, which
   stages took the time (`show_stats = True` for the table).
2. Drop `aa_samples`, or use `aa_mode = 'EDGE'`.
3. Lower `shadow_map_size`, or the count of shadow-casting lamps
   (`light.halcyon.shadow = 'NONE'` on fills under `PER_LIGHT`).
4. For previews use `output_scale` or a smaller `scene.render` size.
5. For a big CPU frame, `use_processes = True`.
6. Try `render_device = 'GPU'` in a windowed Blender, and compare one
   frame with the CPU's before trusting it.

```python
# recipe: bpy
import time

def timed(name):
    t = time.time()
    render(name)
    return time.time() - t

scene.render.resolution_x, scene.render.resolution_y = 640, 480
hs.aa_mode, hs.aa_samples = 'SUPERSAMPLE', 4
slow = timed('aa4')
hs.aa_samples = 1
fast = timed('aa1')
print(f'Samples 4: {slow:.2f}s   Samples 1: {fast:.2f}s')

hs.output_scale = '2X'                       # a quarter of the pixels, same file size
render('pixel_scale_2x')
hs.output_scale = 'NONE'

hs.use_processes, hs.process_count = True, 2 # Worker Processes
render('workers')
hs.use_processes = False

hs.render_device = 'GPU'                     # in background mode: falls back, and says so
assert hs.gpu_raster and hs.gpu_shading and hs.gpu_post
render('gpu_device')
hs.render_device = 'CPU'
```
