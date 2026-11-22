# R254 lights-core: the lamp list's readers (the second review's findings)

Work-package key `lights-core`, forked from 31aa3f1 (branch claude-cloud
after the bake-speed and soft-search merges). The integrator owns
CHANGELOG.md / README.md / the version stamps and `tests/run_all.py`; the
fragment at the end is in the changelog's voice. Findings covered, from the
second review of the merged light round: CL-1, CL-2, CL-3, CL-4, CL-5 (lens
code-lights), S2 and S5 (lens speed, reproduced here first), S1's test, and
panels-2 (lens panels). Every finding was reproduced on the fork point
before a line was changed; one did not reproduce as written (CL-3 in real
Blender, see its section) and is said so.

Trees: **old** = the frozen tree from before the light round (87489e1,
`<scratch>/snap`), **base** = the fork point 31aa3f1
(`<scratch>/wt/lights-core/basepkg`), **new** = this branch. The probes are
in `<scratch>/wt/lights-core/` and take `TREE=old|base|new`; their outputs
are in its `out/`. The machine was shared and loaded (load average 5 to 20
while the numbers below were taken); every timing is the best of several
runs, taken as back-to-back runs alternating the trees, and the load is
quoted beside it.

## What changed, per finding

### 1. CL-2 + S2: the Light Limit measured the whole mesh on every selection

**What the user saw.** A scene with more lamps than the Light Limit (the
factory 8) on a heavy mesh got slower everywhere a lamp list is read: every
CPU frame, and every GPU plan including the plan-cache hits a lamp drag in
the viewport is made of. On a 491,000-vertex floor with eleven lamps a warm
CPU frame paid 84 ms and a warm GPU plan 70 ms (of 127) for choosing which
eight lamps are lit; before the light round that choice cost 0.2 ms.

**What was wrong.** `core/lights.py limit_reference` (the falloff package's
reference for Brightest / Nearest) ran `v.min(axis=0)` and `v.max(axis=0)`
over every vertex on every call, and `frame_lights` called it on every
selection under a binding limit: four times per CPU frame (the light loop's
ShadeJob, the BVH decision, the ground, the shafts / flares), three per GPU
plan (`gpu/shade._selection_sig`, the texel repack). An axis-0 reduction
over an (N, 3) array is NumPy's slow path: 21 ms per call at 491k vertices,
42 ms at 1.0M. Nearest paid it too although it reads only the camera.

**What it does now.**
- `core/lights._limit_mesh_part` measures the mesh once per vertex ARRAY and
  remembers `(grid, guard, centre)` on the mesh against the array it read
  (`mesh._limit_ref = (verts, part)`, compared with `is`, the
  `cookie_fingerprint` idiom: a held reference, so a reused address cannot
  answer). A new array -- every export makes one -- is measured on sight.
- The bounds are taken per column from a contiguous copy of the column: the
  same floats, 1.1 ms at 491k vertices and 2.4 ms at 1.0M
  (`bounds_bench.py`: axis-0 21.2 / 42.2 ms, strided columns 2.3 / 4.7 ms,
  column copies 1.1 / 2.4 ms; a crc32 of the same bytes, which the shadow
  and BVH keys already pay per frame, is 1.2 / 2.4 ms).
- `limit_reference(scene)` returns that part plus the eye, and the eye is
  read from the camera on every call (a moved camera is never remembered).
- `render()` calls `LI.forget_limit_reference(scene)` once per frame, next
  to `refresh_cookie_fingerprints`: that is what notices a vertex array a
  script edited IN PLACE. So a frame over the limit under Brightest measures
  once; `core/parallel.render_parallel`'s parent does the same before its
  `shaft_sources`.
- Nearest asks `frame_lights`' reference for the eye alone
  (`_FrameReference.eye` -> `limit_eye`): with a camera no vertex is read
  and nothing is remembered. Without a camera the eye is the bounds' centre,
  from the same memo.
- The memoised arrays are read-only (they are shared by every selection of
  the frame).

**Which pictures change.** None. The lamps chosen are the same objects in
the same order: `tests/test_r254_lights_core.py test_a` compares
`frame_lights` with the fork point's selection (kept verbatim in the test)
on 600 random scenes x 5 states (first asked, asked again, the camera
moved, the mesh replaced by a new array, an edit in place plus the frame's
forget) under Brightest, Nearest and First: 0 of 3000 selections differ,
with the limit binding in 307 scenes (102 / 106 / 99 per mode), World Light
marks, ambient lamps, float64 and Fortran-ordered vertex arrays included;
and `limit_reference` itself returns the same grid, guard and eye bit for
bit on 200 more. Frames: `neutral.py`, 180 hashes of over- and under-limit
frames (CPU frame, GPU twin, fragment text), 0 differ against the fork
point.

**How it was proven.** `limit_bench.py <quads> ` (a bumpy grid floor, one
Sun and ten Point lamps, 160x120, every cache warm; the reference
measurement and the selection entry are wrapped and counted; CPU frame best
of 3, GPU plan = `ShadeJob` + `plan_frame` on a warm plan cache, best of 5).
See "The numbers" for the table at 491k and 1.0M vertices. The test module
proves the count without a clock: on the fork point a frame's five
reference calls build five grids, here one (`test_c`); under Nearest the
fork point makes eight reference calls for a frame and a plan, here none.

**S1** (the quadratic loop in `core/render.shaft_sources`) was already
fixed on the fork point by the integrator; `test_d` is its test: forty
volumetric lamps over Light Limit 8 make ONE `frame_lights` call, no
volumetric lamp makes none.

### 2. CL-1: the Ground Plane ignored Negative, Only Shadow, Specular Only and Diffuse off

**What the user saw.** A lamp ticked Negative darkened every object and
BRIGHTENED the infinite Ground Plane under it. An Only Shadow lamp lit the
ground like a plain lamp and its shadow did not fall on the ground. A
Specular Only lamp, or one with Diffuse off (Halcyon's switch, Blender's
Diffuse factor 0, or the lamp object's Diffuse ray visibility), lit the
ground too. All four are "general options that do not work properly" on the
one surface most scenes with a Ground Plane show most of.

**What was wrong.** `core/render.py _make_ground_light` (the callback the
Ground Plane asks for its irradiance; handed over by `_stash_ground_light`)
added every lamp of the frame with a plus sign and read no flag. The flags
package fixed the other readers of the lamp list (volumes, beams, shafts,
flares, the halo, the light meter) and left this one. It was the same on
the old tree.

**What it does now.** The mesh loop's diffuse rule (`light_surface`), as
the verifier's corrected text specifies:
- a lamp with no diffuse lobe (`affect_diffuse` off, or `specular_only`)
  gives the ground nothing;
- a Negative lamp's term is subtracted, with no floor (the mesh has none
  either: a clamp made ground and mesh differ, -0.379 against -0.387);
- an Only Shadow lamp adds nothing and subtracts what it would have given
  where its shadow falls, `rad * ndl / pi * (1 - vis)`, with the lamp's
  Shadow Colour let through as `(1 - vis) * (1 - colour)`;
- a plain lamp runs the statement it ran (`acc += rad * (ndl * vis *
  inv_pi)`), so a frame without a flag lamp is bitwise.

Two details the first proposal got wrong, kept right here: the no-callback
test stays on the frame's WHOLE lamp list (a floor whose only lamp gives it
no diffuse light goes dark like a mesh; it does not fall back to the
self-lit flat look, which was 0.80 against the mesh's 0.04), and a skipped
lamp keeps its place in the list -- a lamp's index is its identity in the
soft-shadow jitter (`sample_xy=(spx, spy, li)`), so filtering the list
would have renumbered the lamps after it and moved their penumbra noise on
the ground (`teeth_renumber.py`: max |d| 0.092 with a filtered list, 0 as
committed).

**Which pictures change.** Every frame with a Ground Plane (Scene Lighting
above 0; not Ocean, not the Mode 7 floor, which never took the callback)
AND a lamp that is Negative, Only Shadow, Specular Only or without a
diffuse lobe. The ground under such a lamp changes by the lamp's whole
contribution. In real Blender 5.2.2 (the sheet's scene: a 0.8 grey ground
under a Sun reads 0.379; a 900 W Spot above it):

| second lamp | fork point: slab / ground | this branch: slab / ground |
|---|---|---|
| plain (reference), in the open | +0.378 / +0.376 | +0.378 / +0.376 |
| Negative, in the open | -0.361 / **+0.376** | -0.361 / -0.361 |
| Only Shadow, in the open | 0.000 / **+0.376** | 0.000 / 0.000 |
| Only Shadow, in its shadow of the cube | -0.379 / **0.000** | -0.379 / -0.379 |
| Specular Only, in the open | 0.000 / **+0.376** | 0.000 / 0.000 |

(the slab is a grey mesh lying on the ground beside the measured ground
point, mirrored about the lamp; -0.379 is "down to black".) Whole frames of
that scene, this branch against the fork point, 480x360 float: the Sun
alone and the plain Spot are bitwise; Negative moves 19,178 of 172,800
pixels (max |d| 0.867), Only Shadow 19,626 (0.494), Specular Only 18,869
(0.490) -- the lamp's pool on the ground half, nothing on the slab half.
Every other frame is bitwise: `test_g` renders five plain lamps (Sun, sized Spot, Area,
sized Point, Hemi) over a Ground Plane under Shadow Maps and Ray Traced at
1 and 4 Samples through the old callback (kept verbatim in the test) and
through the new one and compares with `np.array_equal`; `neutral.py` adds
40 hashes of random plain-lamp ground frames (32 CPU, 8 through the GPU
device), 0 differ against the fork point.

**How it was proven.** Headless (`ground_probe.py`, the verifier's scene
pointed at each tree; `out/ground_base.txt`, `out/ground_new.txt`): a
top-down camera, a grey mesh half-floor at x > 0 and the grey Ground Plane
at x < 0, every lamp on the x = 0 plane. On the fork point the ground takes
+0.3129 from a Spot whatever its flags (mesh: -0.3128 Negative, 0 Only
Shadow / Specular Only / Diffuse off, -0.3497 in the Only Shadow lamp's
shadow); here every row equals the mesh to 1e-4 under Shadow Maps and Ray
Traced, Spot and Area: Negative -0.3128 / -0.3129, Only Shadow in its
shadow -0.3497 / -0.3498, Negative + Only Shadow +0.3497 / +0.3498, Area
Only Shadow -0.4319 / -0.4319, the only lamp Specular Only 0.0427 / 0.0427,
the only lamp Only Shadow in its shadow -0.3071 / -0.3071. Tests `test_e`
(38 rows), `test_f`, `test_g`, `test_h` (GPU device), `test_hb` (rendered
viewport). Real Blender: `bl_ground_flags.py` on both trees, the table
above, and the sheet
`<scratch>/wt/lights-core/out/ground_flags_before_after.png`.

### 3. CL-4: the Light Limit report said nothing when the World Light took a slot

**What the user saw.** Eight lamps at the factory Light Limit of 8, then
World Light switched on: one lamp stopped lighting the scene and nothing
said so -- no console line, no render warning, no note in Render >
Lighting. In real Blender on the fork point, hiding `Bulb0` changed no
pixel (max |d| 0.0; the other seven: 0.33 to 0.42) and the remembered
report was `{}`.

**What was wrong.** `engine.py` took `core/lights.limit_report` on the
exported lamp list right after the export; `core/worldlight.sync` (which
appends the world's light) ran only inside `render()`. The report found
eight lamps under a limit of 8; the frame then lit seven and the World
Light (`select_lights` keeps it and gives the lamps the slots left).

**What it does now.** `engine._join_world_light(scene, settings)` runs the
sync right after the export, before anything on that side reads the lamps
(the report, the pool gates, the pool's parent). It is render()'s own step
and idempotent; `prepare_textures` is cached per image, so an image world
pays nothing twice. The report then says (real Blender, this branch):

    [Halcyon] Light Limit 8 (Brightest): 1 of 8 lamps are not lit (Bulb0); the World Light holds one of the 8 slots. Raise Light Limit in Render Properties > Lighting, or set it to 0 for no limit

with the same line as the render's Warning, and Render > Lighting draws
"Last render: 1 of 8 lamps not lit" / "Bulb0" / "The World Light holds one
slot". `limit_report` counts the LAMPS (the World Light is not one of the
eight the user made; the verifier's emulation printed "1 of 9") and
`LAST_LIMIT_REPORT` gains `'world_light': 1` only in that case, so a report
without a World Light is the dict it was.

**Which pictures change.** None (the frame already lit seven lamps and the
World Light). **Proof:** `test_j` (the engine's two steps on a fake scene:
the frame's lamps, the line, the remembered dict, no report without the
World Light, and the order of the calls in `_render_body`);
`bl_worldlight.py` section A on both trees (`out/wl/log_base.txt`,
`log_new.txt`).

### 4. CL-3: a pooled F12 and the World Light's shafts

**What was reported.** With Worker Processes on, a World Light with Light
Shafts came out without its shafts: the pool's parent derives the shaft
anchors from its own scene's lamps, and the World Light joined the list
only in the workers' copy.

**What reproduced.** Not the report as written. On the fork point the
bake-speed package's `render.prebake_shadows` runs in the parent before the
upload and carries the sync, so the parent's list has the World Light:
real Blender 5.2.2, World Light with Light Shafts 1, 320x240, Worker
Processes 2 against in-process, two F12s in a row: max |d| 0.0000, 0 of
76800 pixels moved, on the fork point and on this branch alike (shafts on
against off: 0.3452). What does reproduce is the seam underneath: the
prebake is skipped when the pool already holds the scene key (`scene_key ==
pool._scene_key`), and then the parent's fresh scene has no World Light.
Headless (`worldlight_seams.py`, a fresh scene per frame as an F12 exports
one, the same key twice): fork point, second frame -- parent lamps `[]`,
sources `[]`, the finished picture off by 0.3412 over 7281 of 76800 pixels;
this branch -- `['World Light']`, the in-process sources, 0 pixels.

**What it does now.** Two places, each sufficient for its road: the
engine's join (finding 3) puts the World Light on the list before the pool
is called at all, and `core/parallel.render_parallel` runs the same sync on
the parent's scene right before `shaft_sources` (with the per-frame forget
of the Light Limit's memo), for callers that are not the engine. The
workers' payload is what it was (the sync sits after the bands return).

**Which pictures change.** Only a pooled frame rendered under a scene key
the pool already holds, with a World Light throwing shafts: it gets them.
**Proof:** `test_i` (two pooled frames of fresh scenes under one key; the
second fails on the fork point), `neutral.py` (16 hashes of World Light
frames, sources, post and pooled frames, 0 differ), `bl_worldlight.py`
section C.

### 5. panels-2: "Last render: N of M lamps not lit" followed the user into other scenes and files

**What the user saw.** After an F12 of a scene over the limit, Render >
Lighting showed the note -- an ERROR icon, a count and lamp names -- in
every other scene and every other file opened in the session whose Light
Limit and Mode matched (the factory 8 / Brightest, most of the time),
including files that were never rendered and have no such lamps. Real
Blender, fork point: ten lamps rendered in file A; a never-rendered scene
"Blank" of A and a two-lamp file B opened afterwards both drew
`['Last render: 2 of 10 lamps not lit', 'Bulb8, Bulb9']`.

**What was wrong.** `core/lights.LAST_LIMIT_REPORT` is one module global
and `ui.HALCYON_PT_lighting.draw` compared only `max_lights` and `mode`.

**What it does now.** `engine._light_limit_report` stamps the remembered
report with the rendered scene's `session_uid` (one integer per scene per
load, the same on the original and the evaluated scene, new when the file
is opened again; the scene's name where there is no such attribute), and
the panel draws the note only when the stamp is this scene's. A report
without a stamp is still drawn (a script's own
`limit_report(remember=True)`, and the falloff module's panel test), and
the stamp is written by the engine, not inside `core/lights.limit_report`,
whose dict the falloff test compares exactly; an empty report gets no
stamp. Real Blender, this branch: the rendered scene draws its note,
"Blank" and file B draw none, and file A reopened and rendered again draws
it (stamp 604 = the scene's new session_uid 604).

**Which pictures change.** None. **Proof:** `test_k` (stamped for another
scene, for this scene, by name, unstamped, limit changed), `test_j` (the
engine writes the stamp; `limit_report` does not), `bl_worldlight.py`
section B on both trees.

### 6. CL-5: an Area lamp whose axes are None crashed the frame under Shadow Maps

**What the user saw.** Only a script sees it (`Light()` defaults both axes
and the exporter always writes them): a hand-built Area lamp with
`area_x = area_y = None` rendered on the old tree and raised `ValueError:
matmul: Input operand 0 does not have enough dimensions` from
`core/softmap.rect_axes` at more than one Sample on the merged tree.

**What was wrong.** `core/softmap.py lamp_shape` read
`getattr(light, 'area_x', (1, 0, 0))`; the attribute is present and None,
so the rectangle was built from a 0-d NaN array. `lights.area_corners`
tests for None.

**What it does now.** The axes default as `area_corners` defaults them and
a one-element Size reads as a square, as `lights.area_lit_sides` reads it.
A lamp with both axes set takes the same floats (30 hashes of Area frames,
twins and fragment text in `neutral.py`, 0 differ).

**Which pictures change.** None that rendered. `area_none.py`: Shadow Maps
at 4 Samples, axes None -- old ok (mean 1.34341), fork point ValueError,
this branch ok and bitwise the default-axes frame (max |d| 0); a
one-element Size, which raised on the old tree and the fork point, renders
and equals the square. **Not fixed:** under Ray Traced the same lamp raises
`IndexError` in `lights._soft_ray` on all three trees (the ray road's
function, and the old tree did the same). **Proof:** `test_l`, with the
GPU twin (max |CPU - GPU| 4.9e-06).

### 7. S5: export_light was 2.4 times slower per Area lamp

**What the user saw.** Nothing visible on its own: 3 ms more per lights-only
viewport tick with 200 lamps. Measured because it sits on the path that
runs once per lamp per slider tick.

**What was measured** (`bl_export_light.py`, real Blender 5.2.2, 50 lamps
of a kind, best of 40 loops, three alternating runs per tree at load 4.6 to
5.5; microseconds per lamp):

| lamp | old | fork point | this branch |
|---|---|---|---|
| Point | 23.8 - 24.4 | 25.1 - 25.4 | 25.0 - 25.1 |
| Sun | 24.1 - 24.5 | 25.3 | 25.6 - 25.8 |
| Spot | 24.3 - 25.0 | 31.0 - 31.3 | 28.4 - 28.8 |
| Spot, scaled object | 24.2 - 24.9 | 33.7 - 39.6 | 30.8 - 31.2 |
| Area | 26.4 - 27.2 | 63.6 - 65.0 | 34.0 - 36.4 |
| Area, scaled object | 26.4 - 27.3 | 66.2 - 67.6 | 39.3 - 40.4 |

**What was wrong.** `export.py`: `export_light`, `bke_light_area`,
`spot_scale_fold` and `_native_light_options` each asked
`np.linalg.norm` for the same matrix columns -- six calls per Area lamp,
five per Spot, 2.5 us each in Blender's Python -- and the mirrored-lamp
test of `_native_light_options` ran `np.cross` on two 3-vectors, which
alone is 19.6 us (`bl_micro.py`): half of what the Area export had come to
cost, and not in the finding's text.

**What it does now.** `export._Columns` takes each column length once per
lamp with the very same `np.linalg.norm` call and is handed to the three
helpers (each builds its own when called alone); `export._face_flipped`
takes `np.cross`'s float32 products by component and then the same `np.dot`
on the same operands, so the sign is the same on every machine (no
reliance on a BLAS matching scalar arithmetic). A Point or a Sun runs the
two calls it always ran.

**Which pictures change.** None: every exported field of 300 lamps (50 per
kind, 100 under non-uniform and mirrored object scale, Area lamps under
both power units, Normalize off on some) is bitwise the fork point's
(`export_compare.py out/export_base.json out/export_new.json`: 22,200
fields, floats compared as exact hex, 0 differ). **What did not improve:**
an Area lamp is still 35 us against 26 on the old tree and a Spot 28.5
against 24.3: the two lengths the Size fold needs, the mirrored test (now
about 2 us) and the cone fold's third length are work the old tree did not
do. **Proof:** `test_m` (call counts: Area 2 lengths and no cross, Spot 3,
Point and Sun 2; `_face_flipped` against the old expression on 4000 random
matrices; the values against the formulas), `tests/test_r254_native.py`
green.

## The numbers

### CL-2: the Light Limit's cost (`limit_bench.py`, `table.py`)

One Sun + ten Point lamps (11 lamps, Light Limit 8), 160x120, warm. "measure"
is `limit_reference` (absent on the old tree), "selection" the entry every
reader calls (`frame_lights`; `select_lights` on the old tree), calls x
total milliseconds. The GPU plan is `ShadeJob` + `plan_frame` on a warm plan
cache.

491,425 vertices (load 5.4 / 9.7 / 8.7 for old / fork point / this branch):

| tree, mode | CPU frame | measure per frame | selection per frame | warm GPU plan | measure per plan | selection per plan |
|---|---|---|---|---|---|---|
| old, Brightest | 150 ms | - | x2 0.18 ms | 51.8 ms | - | x3 0.22 ms |
| old, Nearest | 303 ms | - | x2 0.26 ms | 56.2 ms | - | x3 0.24 ms |
| fork point, Brightest | 275 ms | x4 84.2 ms | x4 85.3 ms | 126.7 ms | x3 70.2 ms | x3 71.2 ms |
| fork point, Nearest | 356 ms | x4 105.3 ms | x4 105.6 ms | 173.9 ms | x3 88.7 ms | x3 88.9 ms |
| this branch, Brightest | 197 ms | x4 2.6 ms (one measurement) | x4 3.7 ms | 52.1 ms | x3 0.01 ms | x3 0.77 ms |
| this branch, Nearest | 205 ms | x0 | x4 0.30 ms | 51.4 ms | x0 | x3 0.15 ms |
| any tree, limit off | 163 - 372 ms | x0 | 0.01 - 0.03 ms | 52 - 55 ms | x0 | 0.01 - 0.02 ms |

A second pair at 491,425 vertices, taken later at load 13: fork point 153 /
125 ms of measuring per frame (Brightest / Nearest) and 86 / 95 ms per
plan; this branch 2.5 ms / none per frame and 0.02 ms / none per plan. The
fork point's figures move with the load; this branch's do not.

1,002,025 vertices (load 10.0 / 19.8 / 17.7 for old / fork point / this
branch; the machine was at its busiest here, and every figure of the last
two is two to four times what a quiet machine gives -- unloaded, the bounds
alone are 42 ms per call on the fork point and 2.4 ms on this branch,
`bounds_bench.py`):

| tree, mode | CPU frame | measure per frame | selection per frame | warm GPU plan | measure per plan | selection per plan |
|---|---|---|---|---|---|---|
| old, Brightest | 453 ms | - | x2 1.5 ms | 208.8 ms | - | x3 0.28 ms |
| old, Nearest | 481 ms | - | x2 0.21 ms | 215.5 ms | - | x3 0.24 ms |
| fork point, Brightest | 1014 ms | x4 353.7 ms | x4 355.3 ms | 284.1 ms | x3 173.9 ms | x3 174.9 ms |
| fork point, Nearest | 739 ms | x4 266.6 ms | x4 266.9 ms | 356.3 ms | x3 199.6 ms | x3 199.8 ms |
| this branch, Brightest | 694 ms | x4 9.7 ms (one measurement) | x4 10.8 ms | 223.4 ms | x3 0.03 ms | x3 0.79 ms |
| this branch, Nearest | 691 ms | x0 | x4 0.31 ms | 221.5 ms | x0 | x3 0.18 ms |
| any tree, limit off | 462 - 797 ms | x0 | 0.01 - 0.05 ms | 110 - 313 ms | x0 | 0.01 - 0.02 ms |

What is left on this branch under Brightest: one measurement per frame (the
per-frame forget) and the ranking itself, 0.26 ms per selection for ten
lamps at 27 points -- the falloff package's delivered-light ranking, which
the old tree's raw `energy * colour` sort did not do. It is not remembered:
it depends on every lamp's position, power, colour and law. The frame times
in the table are best-of-3 on a loaded machine and say little beyond their
order of magnitude; the selection's own milliseconds are the measurement.

### S5: see the table in section 7.

### Neutrality (`neutral.py`, fork point against this branch)

266 hashes, 0 differ: limit 180 (18 random lamp sets of 6 to 20 lamps of
every kind, Light Limit 8 / 4 / 0 under the three modes: CPU frame, GPU
twin's frame, fragment text), ground 40, area 30, world 16. No refusal in
the set. Export: 22,200 fields of 300 lamps, 0 differ.

## The GPU road

- No emitted GLSL changed: the fragment text of 70 planned frames
  (`neutral.py`: 60 limit, 10 area) hashes the same on both trees. The
  strict front-end gate was run on this branch all the same
  (`halcyon.tests.glsl_strict` with glslang): every shader compiles under
  strict GLSL 4.30, 561 distinct texts.
- The Light Limit's selection is the one `LI.frame_lights` for both roads,
  as before; the plan's selection signature is unchanged, a lamp edit in an
  over-limit scene is still a plan-cache hit, and that hit no longer scans
  the mesh (warm plan 127 -> 52 ms at 491k vertices).
- The Ground Plane's light has NO GLSL twin and needs none: `gpu/sky.refusal`
  refuses every analytic ground by name ("the infinite ground plane is lit
  and traced on the CPU"; the Mode 7 floor, which the device draws, never
  takes the lighting callback), and the CPU draws the ground after the
  device shaded the meshes, through the same callback. `test_h` renders a
  GPU-device frame through the fake device: the refusal by name, the device
  engaged, the ground's pixels bitwise the CPU frame's, the mesh within
  6.6e-07, the Negative lamp darkening both.
- CL-5's None-axes Area lamp plans and simulates (max |CPU - GPU| 4.9e-06).
- Real Blender's GPU device was not exercised (llvmpipe falls back to the
  CPU for most passes here); the GPU claims above rest on the simulator
  twin and the fake device.

Roads checked per fix: CL-1 CPU F12 (headless and real Blender), GPU device
(fake device), rendered viewport (`test_hb`, the refine). CL-2 CPU frame
and GPU plan. CL-3 / CL-4 / panels-2 are F12-side (engine.py, the pool):
real Blender on the CPU. S5 the export, real Blender.

## Limits, and what was not done

- **CL-3 in real Blender.** A first pooled F12 was already right on the
  fork point (0 pixels); the independent check then reproduced the loss
  from F12 whenever the pool's scene key repeated (0.5961 over 13,216 of
  76,800 pixels on the fork point, 0 on this branch). The key itself was
  the older defect behind it: `engine.py` keyed the pool's kept scene on
  `id(depsgraph)`, Blender hands each F12 a fresh wrapper whose address is
  reused, and the workers then rendered an EARLIER F12's scene (37 of 40
  pooled F12s with an in-process F12 between them). The integrator closed
  it at the merge: an F12 passes no key
  (`tests/test_r254_integration.py` test_d).
- **One measurement per frame remains** under Brightest (2.6 ms at 491k
  vertices), because an array edited in place must be noticed and nothing
  cheaper than a pass over the bytes can tell. An in-place edit between two
  selections OUTSIDE render() (a script calling `frame_lights` itself) is
  seen at the next render() or `forget_limit_reference`.
- **A plain lamp's Shadow Colour does not tint its shadow on the Ground
  Plane** (measured: mesh +0.0939 in the shadow, ground 0.0000), and **a
  Hemi lamp's ground colour does not reach it** (mesh 0.1587, ground
  0.1528). Both are older than this round and outside the finding; fixing
  either changes frames that carry no contribution flag, which this
  package's acceptance pins bitwise. The first is one line in
  `_make_ground_light` (`vis + colour * (1 - vis)` in the plain branch).
  `ground_leftovers.py`.
- **CL-5 under Ray Traced** still raises for None axes (see section 6).
- **S5**: Area 35 us against the old tree's 26, Spot 28.5 against 24.3.
- The Light Limit report is the F12's; a viewport frame reports nothing, as
  before.

## Pins changed

None. No existing assertion was edited. `tests/test_r254_falloff.py`'s
exact compare of `LAST_LIMIT_REPORT` (no World Light: four keys) and its
panel test (an unstamped report is drawn) pass unchanged.

## Tests

`tests/test_r254_lights_core.py` (new; `python3 -m
halcyon.tests.test_r254_lights_core`, 118 checks, 15 s at load 16). Every
test fails on the fork point except the pins named so:

- `test_a` the same lamps in the same order, 3000 selections; the reference
  bit for bit (pin of the selection; the forget call makes it fail on the
  fork point).
- `test_b` one grid object per vertex array; a new array; an edit in place
  and the forget; render() forgets; the camera is read fresh; read-only.
- `test_c` a frame and a GPU plan (cold and a plan-cache hit) measure once;
  Nearest never; at the limit nothing is measured or remembered.
- `test_d` S1: one selection per `shaft_sources` call (passes on the fork
  point, where the integrator's fix already is).
- `test_e`, `test_f` the Ground Plane under every flag, both shadow
  methods, Spot and Area, the Shadow Colour of an Only Shadow lamp, the
  floor whose only lamp gives no diffuse.
- `test_g` frames without a flag lamp bitwise through the old callback;
  a skipped lamp does not renumber the lamps after it.
- `test_h` the GPU device, `test_hb` the rendered viewport.
- `test_i` two pooled frames under one scene key keep the World Light's
  shafts.
- `test_j` the F12's report sees the World Light, names the lamp, is
  stamped; `core/lights.limit_report` does not stamp.
- `test_k` the note is drawn for the rendered scene only.
- `test_l` the Area lamp with None axes, CPU and GPU twin.
- `test_m` export call counts, `_face_flipped`, the values.

Existing modules run whole on this branch, all green (no FAIL line, exit
0): `test_r254_falloff`, `test_r254_flags`, `test_r254_world_light`,
`test_r254_native`, `test_r254_viewport`, `test_r254_integration`,
`test_r253_light_options` (the acceptance list), `test_r254_spot_beam`,
`test_r254_map_soft`, `test_r254_soft_search`, `test_r254_bake_speed`,
`test_r254_map_gpu`, `test_r254_ray_road`, `test_r253_region`,
`test_r253_console_presets`, `test_r252_console`, `test_r253_review` and the
strict GLSL gate. `test_r251_lighting_lamps`, `test_r251_shadow` and
`test_r251_material` fail only their "the 1.89.0 zip is beside the
package" lines, which are the suite's known baseline on claude-cloud (the
zip is not in the checkout); every other check of theirs passes. Of
`test_render`: `test_ground_lighting`, `test_infinite_ground`,
`test_ground_types_rework`, `test_the_infinite_plane_now_has_authority`,
`test_worker_pool`, `test_light_sizes_actually_work`,
`test_light_texel_cache`, `test_gobo_every_lamp_kind`,
`test_rich_worlds_reflect_via_the_cpu_composite`,
`test_max_shelf_completion`,
`test_env_reflection_and_inert_opacity_on_the_gpu`. The full suite was not
run (the integrator runs it after the merge).

## Files

- `core/lights.py`: `_limit_mesh_part`, `forget_limit_reference`,
  `limit_eye`, `limit_reference`, `select_lights` (the eye-only branch),
  `_FrameReference`, `frame_lights`, `limit_report` (the World Light is not
  counted; `'world_light'`).
- `core/render.py`: `_make_ground_light`, `_stash_ground_light` (docstring),
  one call in `render()` (`LI.forget_limit_reference(scene)`).
- `core/parallel.py`: the sync and the forget before `shaft_sources`.
- `core/softmap.py`: `lamp_shape`.
- `engine.py`: `_join_world_light`, `_light_limit_report`, their two calls
  in `_render_body`.
- `ui.py`: `HALCYON_PT_lighting.draw` (the stamp test, the World Light row).
- `export.py`: `_Columns`, `_face_flipped`, `bke_light_area`,
  `spot_scale_fold`, `export_light`, and three statements of
  `_native_light_options` (see the merge notes).
- `tests/test_r254_lights_core.py` (new), `docs-dev/r254/lights-core.md`.

## Merge notes

- claude-cloud moved while this package was built (f959f6d, the Coded
  Shader merge: `shaders/`, `gpu/glsl_shading.py`, `tests/test_shaders.py`,
  CHANGELOG.md). No file in common with this branch; `git merge-tree` of
  the two is clean. The branch was not rebased or merged (house rule).
- Register `tests/test_r254_lights_core.py` in `tests/run_all.py`.
- `core/render.py render()` gained ONE line after
  `LI.refresh_cookie_fingerprints(...)`. Everything else in that file is
  inside `_make_ground_light` / `_stash_ground_light`.
- `export._native_light_options` is not in this package's list of owned
  functions, but S5 cannot be fixed without it: it gained an optional
  trailing `cols=None` parameter, its two helper calls pass `cols`, the
  mirrored-lamp test calls `_face_flipped`, and the Blender Internal gain
  reads `cols(0), cols(1)`. If another package edited those statements,
  take theirs and re-apply the four one-line substitutions.
- `LAST_LIMIT_REPORT` may now carry `'world_light'` (from
  `limit_report`) and `'scene'` (from the engine). Readers that compare
  the dict exactly on a scene without a World Light and without the engine
  see the four keys they saw.
- The review's text asked for the ground rows in `tests/test_r254_flags.py`
  and the report rows in `tests/test_r254_falloff.py`; this package's
  deliverable is its own module, so they are in
  `tests/test_r254_lights_core.py` and those two modules are untouched.
- `mesh._limit_ref` is a new private attribute on `MeshData` instances
  (a tuple holding the vertex array and three small values). It pickles
  with the mesh without copying the vertices (the same array object).

## CHANGELOG fragment

#### The lamp list's readers: the Ground Plane's flags, the Light Limit's cost and its report (second review)

- **What was reported.** "I think some of the general options just don't
  work properly." The second review of the merged light round found the
  last reader of the lamp list that ignored the contribution flags, and
  three places where the Light Limit was slow, silent or said too much.
- **The Ground Plane reads a lamp's flags.** A Negative lamp brightened the
  infinite Ground Plane it should darken; an Only Shadow lamp lit it and
  its shadow never fell on it; a Specular Only lamp, or one with Diffuse
  off, lit it like a plain lamp -- while a mesh lying on the same ground
  did the right thing beside it. `core/render._make_ground_light` added
  every lamp with a plus sign. It now applies the mesh loop's diffuse rule:
  nothing from a lamp without a diffuse lobe, a Negative lamp subtracts, an
  Only Shadow lamp takes away what it would have given where its shadow
  falls (its Shadow Colour let through). In Blender, a grey ground at 0.379
  under a Sun: a Negative Spot moved it by +0.376 and now moves it by
  -0.361, the mesh's own -0.361. A floor whose only lamp gives it no diffuse
  light goes dark like a mesh instead of falling back to the self-lit look.
  The same on the GPU device (the ground is drawn on the CPU there, by
  name) and in the rendered viewport. *Changes pictures:* a Ground Plane
  under a Negative, Only Shadow, Specular Only or Diffuse-off lamp; every
  other frame is bitwise.
- **The Light Limit no longer re-measures the mesh.** With more lamps than
  the limit (the factory 8), every reader of the lamp list scanned every
  vertex to rank the lamps: four times per CPU frame and three per GPU
  plan, plan-cache hits included -- 84 ms a frame and 70 ms a plan on a
  491,000-vertex floor, against 0.2 ms before the limit learned to measure
  the scene. The bounds are now measured once per vertex array and
  remembered on the mesh (2.6 ms per frame, nothing per plan), the camera
  is still read fresh, and Nearest reads the camera alone. The lamps chosen
  are the same objects in the same order (3000 random selections against
  the old code).
- **The Light Limit names the lamp the World Light displaces.** Eight lamps
  at the limit of 8 plus a World Light left one lamp unlit and nothing said
  so: the F12 took its report before the World Light had joined the lamp
  list. It joins right after the export now, and the console, the render's
  warning and Render > Lighting say "1 of 8 lamps are not lit (Bulb0); the
  World Light holds one of the 8 slots".
- **The Lighting panel's note belongs to the scene that was rendered.**
  "Last render: N of M lamps not lit", with lamp names, used to show in
  every scene and every file of the session whose limit and mode matched.
  The report is stamped with the rendered scene and drawn there only.
- **Smaller.** A pooled frame rendered under a scene key the worker pool
  already holds keeps the World Light's shafts (the parent syncs its lamp
  list before deriving the anchors; a first pooled frame was already
  right). A hand-built Area lamp whose axes are None renders under Shadow
  Maps again (`core/softmap.lamp_shape`; it raised at more than one Sample).
  A lamp's export takes each matrix column length once and no longer runs
  `np.cross` per Area lamp: 64 -> 35 microseconds per Area lamp, 31 -> 28.5
  per Spot, every exported value bitwise.
- **Not done.** A plain lamp's Shadow Colour and a Hemi's ground colour
  still do not reach the Ground Plane (measured, older than this round).
  Under Brightest one measurement of the mesh per frame remains (it is what
  notices a vertex array edited in place).
- **Files.** `core/lights.py`, `core/render.py`, `core/parallel.py`,
  `core/softmap.py`, `engine.py`, `ui.py`, `export.py`,
  `tests/test_r254_lights_core.py`.
