# R254 bake-residue: what was left of "Shadow map is slower than ray traced shadows"

Work-package key `bake-residue`, forked from claude-cloud at 31aa3f1 (the
bake-speed and soft-search packages merged). The integrator owns
CHANGELOG.md / README.md / the version stamps; the fragment below is in
their house voice. The bake-speed package made the cold frame faster than
traced and left a list of places where the map road still lost; the
soft-search package then added a reach pyramid that a sized lamp's lookup
builds per map. Nobody had measured the two together. This package
measures them, takes what the profile shows, and says plainly what is
still slower.

Every number in this file was measured on this tree against 31aa3f1
("before"), same machine, the two trees back to back and alternating --
frozen copies: `<scratch>/wt/bake-residue/base/` (31aa3f1), `c2/` (commit
cc1a663, on which the timings and the real-Blender runs were taken) and
`c3/` (af30c84, the final code: c2 with the kept seam plan stored per
face, on which the bitwise comparisons and the tests were run again). The
probes are in `<scratch>/wt/bake-residue/work/`, the real-Blender scripts
in its `bl/`, outputs in `out/`, `logs/` and `bl/out/`. The machine has
four cores and was shared with other engineers throughout; the load is
quoted with each table.

## CHANGELOG fragment

<!-- write_changelog -->
### Shadow maps: the lamp drag, the lamps nothing reads, the worker pool (R254)

- **What was reported.** "Shadow map is slower than ray traced shadows."
  The first pass at it made a cold mapped frame faster than the traced
  one and left a list: a lamp dragged on a large map still paid a bake a
  step, a lamp with a size paid its map's reach pyramid again on top, a
  frame with a BVH still baked maps nothing read, and Worker Processes
  copied every map down every pipe. On the 55,000-triangle test scene,
  one lamp nudged on a 2048 cube: the bake 0.65 -> 0.30 s, a sized lamp's
  pyramid 0.27 -> 0.12 s. In Blender 5.2.2 (F12, 640x480, a 65,000-
  triangle sphere on a floor, CPU device) the nudged frame 1.15 -> 0.84 s
  against 0.9 s traced, and with Radius 0.3 1.41 -> 1.16 s against 2.1 s
  traced. Four worker processes, two 2048 cubes, a cold frame: 6.8 ->
  3.3 s on a busy machine. No picture changes: every map, every pyramid
  and every frame is bit for bit what it was.
- **The depth fill tests fewer texels, in long runs** (`core/raster.
  depth_fragments`, `depth_classes`, `_large_strips`). The small
  triangles of a map were swept in boxes rounded up to powers of two --
  8.5 candidate texels per fragment -- as broadcasts whose inner loop was
  one box wide, a dozen texels, where the loop's start-up costs more than
  its values; a large triangle tested every texel of its bounding box.
  Now the triangles of a sweep lie along the last axis (each pass one
  long run), the boxes come in four sizes per octave, three negation
  passes and two mask passes are gone, and a large triangle's strip spans
  only the columns that can hold a fragment of it -- a bound that follows
  from float32 rounding being monotonic, with no geometric margin to get
  wrong. One lamp's fill at 2048: a point lamp's cube 543 -> 211 ms, a
  spot 269 -> 116 ms, a sun 175 -> 54 ms; at 512: 82 -> 39 ms. A built
  map's depths are linearised in blocks of rows (a 2048 face was eight
  passes over 16 MB).
- **A sized lamp's pyramid is built from kept geometry** (`core/softmap.
  _seam_plan`, `_pool_blocks`). The reach pyramid of a cube continues
  each face across its seams, and working out where every tile past an
  edge lands on the neighbouring face was most of the build -- float64
  over four grids of tile corners, for every pyramid, though it is the
  same for every cube of one size wherever the lamp stands. It is
  computed once per size and kept (3 MB at 2048); a build gathers through
  it. The first pooling walks each face once, depths and heights
  together, in blocks that stay in cache. A dragged sized lamp builds a
  2048 cube's pyramid in 0.12 s instead of 0.27 to 0.36 s.
- **A lamp nothing reads gets no map on a frame with a BVH either**
  (`gpu/shade._shadow_meta`, `core/lights.map_roles`). A Screen
  Spotlight, and a lamp at Power 0, in black or with no lobe left, were
  spared their map only on frames without a BVH: with ambient occlusion,
  ray tracing, radiosity or one Ray Traced lamp under Per Light the GPU
  plan read a missing map as a request for traced shadows. It answers "no
  shadow term" for such a lamp now, before the ray fallback, so the map
  is not baked -- one to six rasterisations per lamp edit -- and the frame
  is neither traced for a lamp that casts nothing nor, under an object
  with Cast Shadow off, refused.
- **Worker Processes share the maps instead of copying them**
  (`core/parallel.SharedMaps`, `core/worker`). The parent baked once, but
  the maps rode inside the scene's pickle: 154 MB for two 2048 cubes,
  written down four pipes and unpickled four times, and each worker then
  built its own pyramids. They are placed in one shared-memory segment
  now, the pyramids with them, and each worker maps it (Python 3.13's
  `shared_memory` without a resource tracker; the parent releases the
  segment as soon as every worker has answered, a worker when its next
  scene arrives). The upload of that frame: 2.5 -> 0.33 s. If the segment
  cannot be made or mapped -- no room in `/dev/shm`, which is asked
  before a byte is written, an older Python, a worker's refusal -- the
  console says so once ("[Halcyon] worker pool: the shadow maps could not
  be shared with the workers (...)") and the maps go down the pipes as
  before, for the rest of the session.
- **Where a shadow map is still slower than a traced shadow.** A map is
  baked whenever its lamp moves and a traced shadow is not, so the gap is
  widest where the picture is smallest. In the rendered viewport on the
  CPU device a DRAFT (131x86) after a lamp nudge still costs 0.3 to 0.5 s
  under Shadow Maps against 0.06 to 0.2 s traced on a 65,000-triangle
  scene, whatever the Map Size: its cube is bound by the triangles (the
  clipper and the per-triangle set-up, a quarter of a second), not by the
  texels this release made cheaper. The refine that follows gained (a
  2048 cube: 1.4 -> 1.0 s) and is still three times the traced refine. At
  rest, and in every F12 row measured -- cold, lamp nudged, size dragged,
  object moved, at 512 and at 2048 -- the mapped frame is the faster one,
  two to seven times for a lamp with a size.
- **Neutral.** No picture changes. The acceptance scenes of the four
  shadow-map test modules, recorded on both trees: 404 CPU frames, 97
  simulated GPU frames and 244 pyramids identical, 3869 of 3876 maps
  identical and seven that are no longer baked (the lamps nothing reads).
  Blender 5.2.2 F12, a lamp nudged on a 2048 cube with and without a
  size: 24 of 24 frames are the same arrays.
<!-- /write_changelog -->

## Fix by fix

### 1. The depth fill (`core/raster.depth_fragments`, `_large_strips`, `depth_classes`)

*What the user saw.* Dragging a lamp under Shadow Maps is slower than
dragging it under Ray Traced: a moved lamp is a new map whatever is cached,
and at 2048 the bake was most of each step.

*What was wrong.* On a 2048 cube of the 55,000-triangle scene the fill was
543 ms of the 630 ms bake (serial), and 420 ms of it was the SMALL
triangles:

- the buckets swept each triangle's box rounded up to powers of two (a
  9 x 9 box as 16 x 16), 8.5 candidate texels per fragment;
- every per-texel pass was a broadcast of a (triangles, rows, 1) factor
  against a (triangles, 1, columns) one, which NumPy runs as an inner loop
  over the LAST axis -- a dozen texels long for a small triangle, where the
  loop's start-up costs more than its values: 39 ns per candidate over 19
  passes;
- a large triangle tested every texel of its bounding box (the two halves
  of a floor quad each swept the whole face).

*What it does now.* The same fragments with the same z, found with less
work:

- **Triangles last.** A sweep's planes are (rows, columns, triangles)
  whenever it holds more triangles than its box is wide, so each pass is
  one long contiguous run; a sweep of a few wide triangles keeps the old
  layout. The fragments are gathered through one flat index.
- **Fewer passes.** The window `EDGE_WOBBLE * (|p| + |c|)` of a positive
  triangle is negative: the two factors are negated before they are added
  (a sign never moves a rounding), so the three passes that negated the
  product are gone; the two passes that masked the texels beyond a
  triangle's own box run only when a class is larger than a member's box,
  on the bool plane.
- **Finer size classes** (`depth_classes`): every box side up to 8, then
  four steps per octave (10, 12, 14, 16, 20, 24 ..) instead of powers of
  two; a class too thin to earn a sweep of its own (under 16,384 candidate
  texels) falls back to its power-of-two class. Which class a triangle is
  swept in, and how many share a sweep, changes no fragment: a candidate's
  edge functions, window and z are float32 operations on its own triangle
  and its own texel centre whatever stands beside it in the arrays.
- **A large triangle's strip spans the columns it can touch.** Each test
  is `p - c >= EDGE_WOBBLE * -(|p| + |c|)` with `p` a row factor and `c` a
  column factor, and every operation in it is a correctly rounded float32
  one, hence monotonic: over a strip's rows the left side is never above
  `max(p) - c` and the right side never under `EDGE_WOBBLE * -(max|p| +
  |c|)`. A column where that pair fails for one edge has no texel inside
  in any row of the strip. The strip's planes run from the first to the
  last column that passes all three edges -- a bound by rounding
  monotonicity alone, with no geometric margin to argue about (needles
  included); a strip with no such column is skipped.
- `rasterize_depth` marks the empty texels with `np.putmask`.

*Which pictures change.* None. Every plane is bitwise the fork point's.

*How it was proven.* `work/n1_raster_eq.py` loads the fork point's
`core/raster.py` beside this one in one process: 480 planes (the timing
scene's maps for every kind at 64 .. 2048, CLASSIC, MIDPOINT, both culls;
adversarial soups: needles, slivers with a tip of a millionth of a radian,
triangles through the guard band and the near plane, six decades of
sizes, texel-aligned strips, degenerate and coincident triangles, NaN and
infinite corners, odd and non-square targets), 0 differ.
`tests/test_r254_bake_residue.py` a holds 252 planes of the acceptance
scene against the fork point's fragment generator (copied into the test
as `_fp_depth_fragments`) AND against the G-buffer road's zndc, 96 soup
planes, the dials (1 to a million candidates a sweep, both layouts, thin
classes on and off), the strip windows against the whole-box strips (306
strips: nothing lost, 261 narrower) and a frame rendered through the fork
point's fill. Counters (`raster.DEPTH_WORK`): the acceptance scene's
buckets test 20.7 M candidate texels where the power-of-two boxes tested
27.8 M (0.74), its large strips 3.8 M texels of the boxes' 7.5 M (0.51).

*Measured.* One lamp's map of the 55,000-triangle scene, the fill alone
(serial, the clipper's output reused; `work/p4_fill.py`, load 6): a POINT
2048 cube 543 -> 211 ms (its large triangles 120 -> 49), POINT 512 82 ->
39 ms, SPOT 2048 269 -> 116 ms, SUN 2048 175 -> 54 ms. The whole bake of
one nudged lamp as shipped -- keys, clipper, fill, the built map, in the
bake's threads -- and the pyramid a sized lamp then builds
(`work/p2_bake.py`, the two trees alternating, load 4.0 to 4.4):

| lamp, map | bake, before | bake, after | pyramid, before | pyramid, after |
|---|---|---|---|---|
| POINT 2048 | 653 to 693 ms | 303 to 374 ms | 268 to 359 ms | 122 to 129 ms |
| POINT 512 | 111 ms | 79 ms | 11.4 ms | 7.7 ms |
| SPOT 2048 | 281 ms | 135 ms | 17.1 ms | 11.7 ms |
| SPOT 512 | 72 ms | 47 ms | 1.2 ms | 1.4 ms |
| SUN 2048 | 166 ms | 81 ms | 30.1 ms | 12.3 ms |
| SUN 512 | 55 ms | 36 ms | 1.2 ms | 1.1 ms |

On the real viewport script's mesh (a floor, a 65,000-triangle sphere, a
box; `work/p10_vpmesh.py`, serial, load 7 to 8) a cube at 1024, the
draft's size: clipper 110 -> 74 ms, fill 223 -> 68 ms, the built maps 83
-> 14 ms; at 2048: 131 -> 112, 536 -> 306, 263 -> 110 ms. There the
triangles are two to five texels across and the floor's two triangles are
most of the fill.

*Measured and not taken.*

- **A run of columns certainly inside.** The same monotonic bound turned
  round gives the columns whose texels are inside in EVERY row of a strip;
  they need no window and no test. It halves the texels a strip tests
  (0.51 -> 0.25 of the boxes in the acceptance scene) and moved the large
  triangles of a 2048 cube from 48 to 57 ms to 39 to 59 ms over three
  alternating pairs: inside the noise, for three runs of columns per strip
  instead of one. Dropped (bitwise in the 480-plane harness while it was
  in).
- **The clip positions' matrix product.** Under load this machine's
  OpenBLAS spends 8 to 24 ms in each `(N, 4) @ (4, 4)` product of
  `clip_positions` (its threads waiting on busy cores; six per cube), and
  0.27 ms for the same rows in chunks of 4096. Chunks are NOT bitwise the
  whole product: a chunk's trailing row goes through another kernel and
  rounds otherwise (4097 rows in chunks of 4096: the last row differs by
  1.4e-7 relative). The product is left alone. What it costs on a quiet
  machine was not measured; every bake number in this file carries it,
  on both trees.

### 2. A depth plane is linearised in blocks (`core/lights.ShadowMap._linearise`)

*What was wrong.* A built map turns its NDC plane into depths in eight
whole-plane passes; a 2048 face is 16 MB per pass, 17 to 24 ms a face (60
ms of a three-face cube's bake once the fill had shrunk).

*What it does now.* The same statements over blocks of rows (65,536
texels): every texel is its own arithmetic, so the plane is byte for byte
the one-piece one. A lookup's own depths (one long row of points) take the
statements as they were.

*Which pictures change.* None. *Proof.* Test b: perspective, ortho and a
far plane a hair past the near one, CLASSIC and MIDPOINT, with +-1, zeros
and infinities in the plane -- `tobytes()` equal to the fork point's
statements; no statement sees more than two blocks of texels (the fork
point: 360,000 at a 600 map).

### 3. The reach pyramid's build (`core/softmap._seam_plan`, `_pool_blocks`, `_height_rows`, `_dilate3`)

*What the user saw.* A lamp WITH a size, dragged: every step is a new map,
and its first lookup builds the map's reach pyramid again -- 0.15 to 0.36 s
per 2048 cube on top of the bake, by the machine's load (465 ms in line at
a load of 15), which the bake-speed numbers never included.

*What was wrong.* Three things, by the line profile (`work/p9_pyr.py`):

- **The seam ring** (60 % of a cube's build). `_seam_grids` works out, for
  every tile past a face's edge, which tiles of the neighbouring face its
  image covers and the largest divisor over it: float64 arithmetic over
  four (6, K + 1, J + 1) grids of tile corners, about eighty passes each.
  None of it depends on a depth -- it is the geometry of six faces at
  right angles, a size and a ring, identical for every cube of that size
  wherever its lamp stands -- and it was recomputed for every pyramid.
- **Two walks over each face, and a 16 MB temporary each.** The depth part
  pooled the face; the height part first built the whole plane of minus
  heights (three passes over 16 MB at 2048, after `np.abs(depth).max()`
  had made a fourth 16 MB temporary to find one number) and then pooled
  that.
- **The 3 x 3 minimum** took eight passes per level.

*What it does now.*

- `_seam_plan(axes, n, size, ring)` runs the fork point's statements ONCE
  per size and set of face axes and keeps what they give -- per direction
  the neighbour of each face, the tile (or box of tiles) under each ring
  tile's image, the divisor -- in `_SEAM_PLANS` (three sizes kept: a
  draft's, a refine's, an F12's; 3.3 MB at 2048, 13 MB at 4096, the
  indices as int16, each face's with the axis it is constant along
  collapsed). A build gathers through the plan: a fancy read per face and
  one division per direction. The indices and divisors are the very
  arrays the old statements gave, so the ring is the same floats. (The "separable
  formulation" the soft-search write-up proposes would cut the geometry to
  about a third; keeping it removes it from every build after the first,
  with no new arithmetic to prove.)
- `_pool_blocks` walks each face once, 64 texel rows at a time: the depth
  block is pooled as it stands and the minus heights are computed FROM the
  block in hand (`_height_rows`) and pooled, both in cache. Every tile
  cell is the minimum of the same texels taken in the same order. The
  largest |depth| is one of the two ends of the plane's range.
- `_dilate3` takes three rows, then three columns of that: four passes.

*Which pictures change.* None: every pyramid is byte for byte the fork
point's. *Proof.* `work/n6_pyr_eq.py` (the fork point's `core/softmap.py`
loaded beside this one): 148 pyramids -- cubes and flat maps at 64 ..
2048, odd sizes, perspective and ortho, MIDPOINT, a lamp inside a sphere,
a wide Spot's cube and a far lamp (blank faces), noise planes -- compared
by `tobytes()`, 0 differ. Test c holds 46 of them against the fork
point's builders copied into the test (`_fp__build_pyramid` and its
helpers), each helper against its own fork-point statement, and counts
(`softmap.PYR_WORK`): four cubes of one size, their lamp at four places,
compute ONE seam geometry (the fork point: four); a sized lamp nudged four
times through `render()` builds four pyramids from one geometry, each
frame the frame through the fork point's builder; a build takes no whole
plane of heights.

*Measured.* The table under fix 1 has the build as shipped (the first
pooling in threads): a 2048 cube 268 to 359 -> 122 to 129 ms, a 2048 Sun
map 30 -> 12 ms. In line on the machine at load 15 (`work/p9_pyr.py`): 465
-> 190 ms for the 2048 cube. The first cube of a size in a process still
computes the geometry (`work/p13_pyr_first.py`, load 5 to 6): 205 to 278
ms for the first 2048 cube, 132 to 153 ms for every later one; 12 to 16
and 8 ms at 512. The kept plan is 0.22 MB at 512, 3.3 MB at 2048, 13 MB
at 4096.

### 4. A promised map is "no shadow term" on a frame with a BVH too (`gpu/shade._shadow_meta`, `core/lights.map_roles`)

*What the user saw.* Nothing in the picture; time. A frame with a BVH --
ambient occlusion, ray tracing, radiosity, or a single Ray Traced lamp
under Per Light -- still baked a map for every Screen Spotlight and every
lamp that adds no light (Power 0, a black colour, no lobe left): one to
six rasterisations each, per lamp edit, for texels nothing read.

*What was wrong.* `map_roles` deferred such a lamp only on a frame without
a BVH (`alone`), because `gpu/shade._shadow_meta` read a frame lamp
without a map as a request for traced shadows whenever a BVH existed, and
refused the whole frame under a caster mask.

*What it does now.* `_shadow_meta` answers `(None, None, None)` -- no
shadow term -- for a lamp whose map is only promised (`LI.map_deferred`),
before the ray fallback. `map_roles` drops `alone`: the rule is the same
with a BVH and without. `render._build_shadows` no longer writes
`st._shadow_untraced` (nothing reads it; the `traced` argument stays for
its callers). The CPU road needed nothing: `visibility` bakes a promised
map on its first lookup and never traced for one.

*Which pictures change.* None. Fewer maps are baked; frames are bitwise.

*How it was proven.* Test d, eight cases (a Screen Spotlight, a Power 0
lamp, a black lamp, a lamp with no lobe; each with ambient occlusion on
and beside a traced lamp under Per Light): the CPU frame is the frame
with every map baked (`np.array_equal`), the lamp ends the frame with no
map and its promise intact, fewer faces are rasterised (6 / 7, 6 / 12, 0
/ 1, 0 / 6); its shadow meta is `(None, None, None)`, and with the
promise ignored the same call returns the traced meta -- rays for a lamp
that casts none; four of the frames are also planned and simulated: bit
for bit the simulated frame with every map baked, 1e-6 from the CPU
frame. Under a caster mask (an object with Cast Shadow off) the frame
plans, where the plan that ignores the promise refuses it ("light 'SS': a
material or object opts out of shadow casting; ray shadows honour the
caster mask on the CPU"). The ground plane under a Screen Spotlight, with
ambient occlusion on, still gets that lamp's shadow: its first lookup
bakes the promised map. One pin of the bake-speed tests held the old
behaviour and was changed (below).

### 5. The worker pool hands its maps over in shared memory (`core/parallel.SharedMaps`, `core/worker`)

*What the user saw.* With Worker Processes on (off by default), a cold
frame with 2048 point-lamp maps was slower than the same frame traced:
3.48 s against 1.45 s in the bake-speed table.

*What was wrong.* The parent baked once, but the maps travelled inside
the scene's pickle: 154 MB for the two 2048 cubes of the timing scene
(seven faces with casters, two blank planes, 3 MB of scene), written down
four pipes and unpickled four times; and every worker then built its own
reach pyramid for every sized lamp.

*What it does now.* The depth planes, and the pyramids -- which the parent
now builds once for the lamps whose lookup reads one
(`lights.build_map_pyramids`) -- are copied into ONE
`multiprocessing.shared_memory` segment, and the scene's pickle carries a
reference in place of each array (pickle's persistent ids; a blank plane
is a reference to "the blank plane of this size", which every process has
of its own). A worker maps the segment and its maps are read-only views
into it. Everything else about the hand-over is as it was: the lamps
carry their maps and keys, a worker parks them
(`lights.adopt_shadow_maps`).

*Lifetime.* The parent creates the segment, holds it while the workers
receive the scene, and closes and unlinks it in a `finally` as soon as
every worker has answered -- cancel and failure included. A worker that
answered holds its own mapping. A worker unmaps when the next scene
arrives (the maps parked in its cache go first), or when it exits; a
mapping something still holds a view of is kept for the next try.

*Windows* (which this machine cannot run; read from CPython 3.13's
`Lib/multiprocessing/shared_memory.py`):

- creation is `CreateFileMapping` on the page file plus an `mmap` of the
  name; the commit is charged at creation, so "no room" is an `OSError`
  there and then -- the fallback;
- `unlink()` does nothing on Windows: a named mapping lives exactly as
  long as some process holds a handle to it. The parent's handle is what
  keeps the NAME alive until the workers have opened it, and the parent
  closes only after every worker has answered, so the order above is the
  one Windows needs; after that the workers' own handles keep the memory;
- attaching is `OpenFileMapping` (a `FileNotFoundError` if the name is
  gone), then `mmap.mmap(-1, size, tagname=name)` -- which would CREATE a
  fresh zeroed block if the name vanished between the two calls. The
  parent holding its handle rules that out, and it is checked anyway: the
  segment starts with a magic and a random token the pickle repeats, and a
  worker that mapped anything else refuses the scene;
- no resource tracker exists on Windows; on POSIX both sides pass
  `track=False` (the workers are not multiprocessing children, and a
  tracker would unlink the segment under the parent or warn of leaks).
  That argument exists from Python 3.13, which Blender 5.2 ships; on an
  older Python the maps stay on the pipes, by name.

*Linux* has the sharp edge instead: the segment is a file on a tmpfs
(`/dev/shm`), which hands out pages on first WRITE and answers a full
filesystem with a bus error, not an exception -- a container's default
`/dev/shm` is 64 MB. The parent asks before it writes a byte: `statvfs`
must show room for the set twice over, and `posix_fallocate` then takes
every page (a clean `ENOSPC` if it cannot).

*Fallback.* Any failure -- an older Python, the room check, the OS
refusing the segment, a worker that cannot map it or finds the wrong
token -- is named once on the console ("[Halcyon] worker pool: the shadow
maps could not be shared with the workers (...); they are sent through
the pipes for the rest of this session, as before") and the scene is sent
again with the maps inside, the fork point's road, for that frame and the
rest of the session. A worker now answers a message it cannot unpickle as
an error instead of ending (the stream is still in step: the message
arrived whole), so a refused segment costs one extra upload, not the pool.
`parallel.SHARE_MAPS = False` switches the sharing off.

*Not covered.* If Blender is killed in the second between creating the
segment and unlinking it, a POSIX system keeps `/dev/shm/psm_*` until
reboot (Windows frees it with the last handle). The set of maps the
parent bakes is still bounded at 1 GB (`POOL_MAP_BYTES`): the fallback
must fit one 32-bit message.

*Which pictures change.* None. *Proof.* Test e: the segment holds every
plane and pyramid block once and the pickle shrinks by them (407,200 ->
100,104 bytes at 96 maps); a worker's side reads the same bytes as
read-only views, renders its band with no map rasterised and no pyramid
built, bitwise the in-process rows; the parent's release (twice) leaves
the worker's views valid and the name gone; the worker unmaps on the next
scene with nothing left waiting; a wrong token is an answer, not a dead
worker; a refused segment and a `/dev/shm` without room each say so once
and return to the pipes. Then the real pool, two processes: the frame
through shared maps is bitwise the in-process frame, a second scene
replaces the first, a worker that refuses the segment still gets its
frame out of the pool through the pipes, and the session stays there.
`/dev/shm` is empty after the test.

*Measured.* A cold pooled frame, four workers, two point lamps on 2048
cubes, 640x480 (`work/t4_pool.py`; the machine at load 10 to 12, so every
figure is long -- the three rows of a block were taken one after another):

| | frame | the parent (bake, pyramids) | upload | bands |
|---|---|---|---|---|
| size 0, before | 6.84 s | 2.73 s | 2.52 s | 1.59 s |
| size 0, after | 3.31 s | 1.25 s | 0.33 s | 1.73 s |
| size 0, after, `SHARE_MAPS` off | 5.53 s | 1.23 s | 2.37 s | 1.93 s |
| Radius 0.3, before | 10.01 s | 2.68 s | 2.05 s | 5.28 s |
| Radius 0.3, after | 4.06 s | 1.70 s | 0.48 s | 1.89 s |
| Radius 0.3, after, `SHARE_MAPS` off | 4.27 s | 0.93 s | 1.40 s | 1.95 s |

The upload is what the sharing removes: 2.5 -> 0.33 s here. What crosses
(`work/p14_payload.py`): the pickle with the maps inside is 154.3 MB;
with references it is 3.28 MB, beside a segment of 117 MB (156 MB with
the two pyramids) that the parent makes and fills in 0.1 to 0.2 s and no
worker copies. (The second commit's message says 200 MB: that was the
twelve faces counted whole, blank ones included.) For sized lamps most of
the gain over the fork point is the faster
pyramid in every worker (bands 5.28 -> 1.95 s with the sharing off);
building the two pyramids once in the parent and sharing them is then
worth another 0.2 s of that frame, no more: four workers built theirs side
by side. The timing tables below have the pooled frame for every kind.

## The numbers

### Frames, CPU road, map against traced, before and after (`work/tm_table.py`, `tm_all.sh`, `tm_print.py`)

The scene of `shadow_perf_probe.py` (a floor and six 9,000-triangle
spheres) plus a 1,000-triangle ball: 56,322 triangles, two lamps of a
kind, 640x480 unless the row says otherwise. Seconds per frame; in
brackets the frame's 'shadow maps' stage and, after a comma, the pyramid
build inside its shading (a sized lamp's first lookup of a new map).

- *cold*: every cache empty; for the traced road the first cold frame
  builds its tree and *cold, tree on disk* is the same frame again.
- *lamp nudged*: one lamp moves, everything else warm.
- *size dragged*: one lamp's size steps (a size edit bakes nothing: the
  size is in no map's key).
- *object moved*: the ball moves; its first step, then later steps.
- *viewport draft, 160x120*: a draft of the frame as `preview.py` makes
  it (its maps divided by `lights.draft_map_divisor` at four times the
  refine's pixels, the Softness with them), the lamp nudged per frame.
- *viewport nudge*: the lamp nudged as the rendered viewport does it -- a
  131x86 draft (the divisor at twice the pixels) and then a 262x173
  refine, the pair.
- *worker pool (4), cold*: four worker processes, the pool running, a
  cold frame with new lamp poses.

"before" is 31aa3f1, "after" this package (the frozen copy `c2`, commit
cc1a663: the code of the final commit but for how the kept seam plan is
stored), "traced" the same frames under Ray Traced on the new tree (the
traced road is the same code on both). Per configuration the two trees
ran back to back, base first, and the whole set was run more than once;
each cell is the fastest any run saw, the frame and its stages each on
their own. The header of each table says how many runs and the load at
their ends. Read the brackets before the frames: a frame's shading is
the same code on both trees and moves by tens of percent between runs
(the *warm* rows).

<!-- tables -->

**POINT, 512 maps, size 0** (3 runs a tree; load at their ends 5.7 to 8.1; traced at 5.1 to 5.6)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 0.94 (0.23) | 1.04 (0.19) | 0.9 | 2.60 | 0.40 |
| cold, tree on disk |  |  |  | 2.04 |  |
| warm | 0.53 | 0.56 | 1.0 | 2.01 | 0.28 |
| lamp nudged | 0.64 (0.09) | 0.61 (0.07) | 1.1 | 1.88 | 0.32 |
| object moved, first step | 0.99 (0.25) | 0.90 (0.20) | 1.1 | 2.42 | 0.37 |
| object moved, next steps | 0.74 (0.03) | 0.74 (0.03) | 1.0 | 2.30 | 0.32 |
| viewport draft, 160x120 | 0.13 (0.09) | 0.11 (0.07) | 1.2 | 0.10 | 1.04 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.21 (0.10) | 0.18 (0.07) | 1.2 | 0.32 | 0.58 |
| worker pool (4), cold | 1.12 | 0.76 | 1.5 | 1.03 | 0.73 |

**POINT, 512 maps, Radius 0.3, Samples 4** (3 runs a tree; load at their ends 5.7 to 8.1; traced at 5.1 to 5.6)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 1.20 (0.22, 0.02) | 1.28 (0.20, 0.02) | 0.9 | 5.85 | 0.22 |
| cold, tree on disk |  |  |  | 5.45 |  |
| warm | 0.84 | 0.89 | 0.9 | 5.45 | 0.16 |
| lamp nudged | 0.97 (0.10, 0.01) | 0.95 (0.08, 0.01) | 1.0 | 5.41 | 0.17 |
| size dragged | 0.84 | 0.85 (0.01) | 1.0 | 5.49 | 0.16 |
| object moved, first step | 1.37 (0.22, 0.03) | 1.20 (0.16, 0.02) | 1.1 | 5.60 | 0.21 |
| object moved, next steps | 1.12 (0.03, 0.03) | 1.09 (0.03, 0.02) | 1.0 | 5.76 | 0.19 |
| viewport draft, 160x120 | 0.19 (0.10, 0.01) | 0.15 (0.07, 0.01) | 1.3 | 0.32 | 0.47 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.32 (0.08, 0.01) | 0.29 (0.08, 0.01) | 1.1 | 1.06 | 0.28 |
| worker pool (4), cold | 0.94 | 0.76 | 1.2 | 3.31 | 0.23 |

**POINT, 2048 maps, size 0** (3 runs a tree; load at their ends 6.3 to 10.7; traced at 5.1 to 5.6)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 1.51 (0.84) | 1.45 (0.73) | 1.0 | 2.60 | 0.56 |
| cold, tree on disk |  |  |  | 2.04 |  |
| warm | 0.46 | 0.54 | 0.8 | 2.01 | 0.27 |
| lamp nudged | 1.02 (0.53) | 0.89 (0.34) | 1.1 | 1.88 | 0.48 |
| object moved, first step | 2.07 (1.43) | 1.77 (1.08) | 1.2 | 2.42 | 0.73 |
| object moved, next steps | 0.80 (0.17) | 0.84 (0.16) | 1.0 | 2.30 | 0.37 |
| viewport draft, 160x120 | 0.15 (0.11) | 0.11 (0.07) | 1.3 | 0.10 | 1.08 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.91 (0.80) | 0.61 (0.49) | 1.5 | 0.32 | 1.89 |
| worker pool (4), cold | 3.51 | 1.89 | 1.9 | 1.03 | 1.83 |

**POINT, 2048 maps, Radius 0.3, Samples 4** (3 runs a tree; load at their ends 6.3 to 10.7; traced at 5.1 to 5.6)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 2.85 (1.30, 0.55) | 2.11 (0.74, 0.28) | 1.4 | 5.85 | 0.36 |
| cold, tree on disk |  |  |  | 5.45 |  |
| warm | 0.82 | 0.81 | 1.0 | 5.45 | 0.15 |
| lamp nudged | 1.67 (0.59, 0.22) | 1.34 (0.31, 0.17) | 1.2 | 5.41 | 0.25 |
| size dragged | 0.81 | 0.89 | 0.9 | 5.49 | 0.16 |
| object moved, first step | 3.05 (1.48, 0.54) | 2.33 (0.95, 0.28) | 1.3 | 5.60 | 0.42 |
| object moved, next steps | 1.60 (0.12, 0.45) | 1.38 (0.11, 0.24) | 1.2 | 5.76 | 0.24 |
| viewport draft, 160x120 | 0.20 (0.10, 0.02) | 0.17 (0.08, 0.01) | 1.2 | 0.32 | 0.53 |
| viewport nudge: 131x86 draft + 262x173 refine | 1.34 (0.88, 0.26) | 0.82 (0.42, 0.19) | 1.6 | 1.06 | 0.77 |
| worker pool (4), cold | 5.58 | 2.40 | 2.3 | 3.31 | 0.73 |

**SPOT, 512 maps, size 0** (3 runs a tree; load at their ends 5.2 to 8.1; traced at 5.8 to 5.9)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 1.12 (0.17) | 0.85 (0.09) | 1.3 | 2.46 | 0.35 |
| cold, tree on disk |  |  |  | 1.98 |  |
| warm | 0.78 | 0.54 | 1.5 | 1.68 | 0.32 |
| lamp nudged | 0.88 (0.07) | 0.54 (0.04) | 1.6 | 1.70 | 0.32 |
| object moved, first step | 1.40 (0.18) | 0.84 (0.11) | 1.7 | 2.52 | 0.34 |
| object moved, next steps | 0.82 (0.01) | 0.67 (0.01) | 1.2 | 2.57 | 0.26 |
| viewport draft, 160x120 | 0.10 (0.06) | 0.07 (0.04) | 1.3 | 0.10 | 0.72 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.16 (0.06) | 0.14 (0.04) | 1.2 | 0.34 | 0.41 |
| worker pool (4), cold | 0.67 | 0.56 | 1.2 | 0.83 | 0.67 |

**SPOT, 512 maps, Radius 0.3, Samples 4** (3 runs a tree; load at their ends 5.2 to 8.1; traced at 5.8 to 5.9)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 1.11 (0.11) | 0.99 (0.10) | 1.1 | 5.96 | 0.17 |
| cold, tree on disk |  |  |  | 5.76 |  |
| warm | 0.72 | 0.70 | 1.0 | 5.67 | 0.12 |
| lamp nudged | 0.76 (0.06) | 1.06 (0.04) | 0.7 | 5.57 | 0.19 |
| size dragged | 0.68 | 0.75 | 0.9 | 5.58 | 0.13 |
| object moved, first step | 1.19 (0.12) | 1.00 (0.11) | 1.2 | 5.74 | 0.17 |
| object moved, next steps | 1.03 (0.01) | 0.94 (0.01) | 1.1 | 5.58 | 0.17 |
| viewport draft, 160x120 | 0.11 (0.06) | 0.10 (0.04) | 1.2 | 0.31 | 0.31 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.25 (0.07) | 0.21 (0.05) | 1.2 | 1.06 | 0.20 |
| worker pool (4), cold | 1.29 | 0.75 | 1.7 | 4.54 | 0.17 |

**SPOT, 2048 maps, size 0** (3 runs a tree; load at their ends 4.9 to 8.7; traced at 5.8 to 5.9)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 1.24 (0.48) | 0.99 (0.31) | 1.3 | 2.46 | 0.40 |
| cold, tree on disk |  |  |  | 1.98 |  |
| warm | 0.54 | 0.51 | 1.1 | 1.68 | 0.30 |
| lamp nudged | 0.79 (0.30) | 0.69 (0.13) | 1.1 | 1.70 | 0.40 |
| object moved, first step | 1.55 (0.86) | 1.20 (0.40) | 1.3 | 2.52 | 0.48 |
| object moved, next steps | 0.80 (0.15) | 0.79 (0.07) | 1.0 | 2.57 | 0.31 |
| viewport draft, 160x120 | 0.10 (0.06) | 0.08 (0.04) | 1.2 | 0.10 | 0.77 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.48 (0.38) | 0.30 (0.20) | 1.6 | 0.34 | 0.88 |
| worker pool (4), cold | 1.10 | 0.91 | 1.2 | 0.83 | 1.09 |

**SPOT, 2048 maps, Radius 0.3, Samples 4** (3 runs a tree; load at their ends 4.9 to 8.7; traced at 5.8 to 5.9)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 1.39 (0.46, 0.04) | 1.34 (0.36, 0.03) | 1.0 | 5.96 | 0.22 |
| cold, tree on disk |  |  |  | 5.76 |  |
| warm | 0.69 | 1.00 | 0.7 | 5.67 | 0.18 |
| lamp nudged | 0.97 (0.26, 0.02) | 1.14 (0.14, 0.02) | 0.8 | 5.57 | 0.20 |
| size dragged | 0.70 | 1.07 | 0.7 | 5.58 | 0.19 |
| object moved, first step | 1.54 (0.58, 0.06) | 1.52 (0.42, 0.03) | 1.0 | 5.74 | 0.26 |
| object moved, next steps | 1.15 (0.10, 0.05) | 1.14 (0.07, 0.03) | 1.0 | 5.58 | 0.21 |
| viewport draft, 160x120 | 0.13 (0.06) | 0.10 (0.04) | 1.3 | 0.31 | 0.32 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.58 (0.37, 0.03) | 0.38 (0.20, 0.02) | 1.5 | 1.06 | 0.36 |
| worker pool (4), cold | 1.54 | 1.44 | 1.1 | 4.54 | 0.32 |

**SUN, 512 maps, size 0** (3 runs a tree; load at their ends 4.2 to 8.2; traced at 4.0 to 5.5)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 1.20 (0.11) | 0.75 (0.06) | 1.6 | 2.02 | 0.37 |
| cold, tree on disk |  |  |  | 1.42 |  |
| warm | 0.87 | 0.47 | 1.9 | 1.21 | 0.39 |
| lamp nudged | 0.96 (0.06) | 0.57 (0.03) | 1.7 | 1.17 | 0.49 |
| object moved, first step | 1.22 (0.12) | 0.77 (0.07) | 1.6 | 1.70 | 0.45 |
| object moved, next steps | 0.85 (0.01) | 0.67 (0.01) | 1.3 | 1.77 | 0.38 |
| viewport draft, 160x120 | 0.08 (0.05) | 0.07 (0.03) | 1.1 | 0.08 | 0.83 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.14 (0.05) | 0.13 (0.04) | 1.1 | 0.29 | 0.44 |
| worker pool (4), cold | 0.53 | 0.72 | 0.7 | 1.06 | 0.68 |

**SUN, 512 maps, Angle 0.05, Samples 4** (3 runs a tree; load at their ends 4.2 to 8.2; traced at 4.0 to 5.5)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 0.84 (0.08) | 1.21 (0.07, 0.01) | 0.7 | 4.17 | 0.29 |
| cold, tree on disk |  |  |  | 4.16 |  |
| warm | 0.57 | 0.98 | 0.6 | 3.98 | 0.25 |
| lamp nudged | 0.60 (0.05) | 0.82 (0.03) | 0.7 | 3.75 | 0.22 |
| size dragged | 0.55 | 1.06 | 0.5 | 3.94 | 0.27 |
| object moved, first step | 0.85 (0.07) | 1.52 (0.07) | 0.6 | 3.93 | 0.39 |
| object moved, next steps | 0.72 (0.01) | 1.11 (0.01) | 0.6 | 3.90 | 0.28 |
| viewport draft, 160x120 | 0.10 (0.05) | 0.07 (0.03) | 1.3 | 0.25 | 0.30 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.18 (0.05) | 0.17 (0.04) | 1.1 | 0.82 | 0.20 |
| worker pool (4), cold | 0.44 | 1.02 | 0.4 | 2.48 | 0.41 |

**SUN, 2048 maps, size 0** (3 runs a tree; load at their ends 4.0 to 9.3; traced at 4.0 to 5.5)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 0.85 (0.21) | 0.85 (0.19) | 1.0 | 2.02 | 0.42 |
| cold, tree on disk |  |  |  | 1.42 |  |
| warm | 0.46 | 0.46 | 1.0 | 1.21 | 0.38 |
| lamp nudged | 0.56 (0.14) | 0.54 (0.08) | 1.0 | 1.17 | 0.46 |
| object moved, first step | 0.99 (0.32) | 0.88 (0.18) | 1.1 | 1.70 | 0.52 |
| object moved, next steps | 0.70 (0.07) | 0.71 (0.05) | 1.0 | 1.77 | 0.40 |
| viewport draft, 160x120 | 0.08 (0.05) | 0.06 (0.03) | 1.3 | 0.08 | 0.76 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.31 (0.22) | 0.23 (0.12) | 1.4 | 0.29 | 0.78 |
| worker pool (4), cold | 0.74 | 0.53 | 1.4 | 1.06 | 0.50 |

**SUN, 2048 maps, Angle 0.05, Samples 4** (3 runs a tree; load at their ends 4.0 to 9.3; traced at 4.0 to 5.5)

| frame | maps, before | maps, after | x | traced | after / traced |
|---|---|---|---|---|---|
| cold | 1.01 (0.19, 0.10) | 0.93 (0.17, 0.03) | 1.1 | 4.17 | 0.22 |
| cold, tree on disk |  |  |  | 4.16 |  |
| warm | 0.56 | 0.55 | 1.0 | 3.98 | 0.14 |
| lamp nudged | 0.74 (0.15, 0.02) | 0.66 (0.08, 0.02) | 1.1 | 3.75 | 0.17 |
| size dragged | 0.57 | 0.59 | 1.0 | 3.94 | 0.15 |
| object moved, first step | 1.06 (0.27, 0.05) | 1.06 (0.24, 0.04) | 1.0 | 3.93 | 0.27 |
| object moved, next steps | 1.00 (0.16, 0.06) | 0.87 (0.06, 0.03) | 1.1 | 3.90 | 0.22 |
| viewport draft, 160x120 | 0.09 (0.05) | 0.08 (0.03) | 1.2 | 0.25 | 0.31 |
| viewport nudge: 131x86 draft + 262x173 refine | 0.39 (0.22, 0.04) | 0.27 (0.12, 0.02) | 1.5 | 0.82 | 0.33 |
| worker pool (4), cold | 1.03 | 1.24 | 0.8 | 2.48 | 0.50 |

<!-- /tables -->

## Real Blender 5.2.2

F12 through the add-on, background mode, CPU device, 640x480
(`bl/run_nudge.sh`, `bl/bl_nudge.py`: the bake-speed viewport scene -- a
floor, a 65,000-triangle sphere, a box -- and ONE point lamp on a 2048
cube; per configuration one frame to warm everything, then the lamp moves
0.05 and the frame is rendered again, five times; the two trees
alternating, twice each; load 4.3 to 5.4; Blender's own NumPy 2.3.4 on
Python 3.13.13). The engine's own line for a lamp-nudged frame, and the
fastest of the five frames in each of the two runs with the bake and the
pyramid build timed inside them:

| lamp nudged, 2048 cube | before | after |
|---|---|---|
| size 0, the engine's line | `1.2s -- top stages: shade 0.6s, shadow maps 0.5s, export scene (Blender side) 0.1s` (its fastest; the other four: 1.4 to 1.5 s with `shadow maps 0.7s` to `0.9s`) | `0.8s -- top stages: shade 0.5s, shadow maps 0.3s, export scene (Blender side) 0.1s` (the others: 0.9 to 1.1 s, `shadow maps 0.3s` to `0.4s`) |
| size 0, fastest frame (bake) | 1.15 / 1.22 s (0.544 / 0.515) | 0.89 / 0.84 s (0.245 / 0.245) |
| Radius 0.3, the engine's line | `1.5s -- top stages: shade 0.8s, shadow maps 0.6s, export scene (Blender side) 0.1s` (the others: 1.7 to 1.9 s) | `1.2s -- top stages: shade 0.8s, shadow maps 0.3s, export scene (Blender side) 0.1s` (the others: 1.3 to 1.4 s) |
| Radius 0.3, fastest frame (bake, pyramid) | 1.41 / 1.51 s (0.442 / 0.548, 0.278 / 0.295) | 1.16 / 1.22 s (0.303 / 0.316, 0.149 / 0.183) |
| Ray Traced, size 0 | 1.02 / 0.93 s (`0.9s -- top stages: shade 0.8s, ...`) | 0.90 / 0.94 s |
| Ray Traced, Radius 0.3 | 2.19 / 2.34 s (`2.4s -- top stages: shade 2.2s, ...`) | 2.09 / 2.12 s |

(The pyramid is built by the first lookup, so the engine counts it under
`shade`.) A nudged size-0 lamp on a 2048 cube was a quarter slower than
the traced frame in real Blender and is now level with it or just under;
a sized one was already faster than traced and is a fifth faster again.
The 24 frames (warm and five nudges, Shadow Maps and Ray Traced, size 0
and sized) are the same arrays through both trees (`bl/cmp_nudge.py`: 24
of 24; the first sitting's 16 of 16 as well).

The rendered viewport, CPU device, a window under xvfb (Mesa llvmpipe
draws the window on the same four cores), the bake-speed package's own
script (`bl/run_viewport.sh`: the same scene; the lamp is nudged six
times under Shadow Maps and six under Ray Traced; drafts are 131x86,
refines 262x173). Mean seconds per draft / per refine, the bake's share
in brackets, one run a tree, load 5 to 8:

| lamp, map | Shadow Maps, before | Shadow Maps, after | Ray Traced (both runs) |
|---|---|---|---|
| POINT 2048, size 0 | 0.62 (0.54) / 1.40 (1.26) | 0.52 (0.45) / 1.00 (0.86) | 0.16 to 0.20 / 0.31 to 0.36 |
| POINT 2048, Radius 0.3 | 0.37 (0.26) / 1.06 (0.67) | 0.39 (0.28) / 0.84 (0.54) | 0.14 to 0.18 / 0.34 |
| SPOT 2048, size 0 | 0.34 (0.30) / 0.51 (0.42) | 0.32 (0.25) / 0.41 (0.33) | 0.13 to 0.14 / 0.23 to 0.26 |
| POINT 512, size 0 | 0.26 (0.22) / 0.14 (0.02) | 0.30 (0.25) / 0.23 (0.02) | 0.06 to 0.09 / 0.15 to 0.16 |

The refine at 2048 gains (its bake 1.26 -> 0.86 s, 0.67 -> 0.54 s, 0.42 ->
0.33 s); the DRAFT does not. A draft's cube on that mesh is bound by its
triangles, a quarter of a second at 512 and at 1024 alike, and that did
not move: see Limits. (The POINT 512 row is the same code on both trees
but for the fill; its refines, which bake nothing, read 0.14 and 0.23 s:
that is the machine.) The moved box of the same script: the viewport
frame after the move is the frame of a session with every cache cleared,
0 pixels differ, on both trees and in all four runs.

## Which pictures change

None. This package changes how texels are found, where the pyramid's
geometry comes from, which maps are baked at all and how they reach a
worker; every map, every pyramid and every frame is the fork point's.

- `work/n4_record.py` runs a test module of one tree and records a digest
  of every depth plane a `ShadowMap` is built with (with its frame), every
  pyramid `softmap` builds, every frame `render()` returns and every frame
  the GPU simulator returns; `n5_reccmp.py` compares the multisets. On the
  four acceptance modules (`test_r254_bake_speed`, `test_r254_soft_search`,
  `test_r254_map_soft`, `test_r254_map_gpu`), the fork point against this
  package: 404 of 404 CPU frames, 97 of 97 simulated frames and 244 of 244
  pyramids identical; 3869 of 3876 maps identical and 7 that exist only
  before -- the six faces of a dark lamp and the one map of a Screen
  Spotlight on the two ambient-occlusion frames of the bake-speed test c,
  which nothing read (fix 4).
- Real Blender F12, a lamp nudged on a 2048 cube, size 0 and sized, Shadow Maps and Ray
  Traced: 24 of 24 frames are the same arrays through both trees.

## Limits, as measured

<!-- limits -->
Where the map road is still slower than the traced road, and why. The
figures are this file's own tables.

- **A viewport draft after a lamp nudge** (the rendered viewport, CPU
  device, a 65,000-triangle scene): 0.52 s against 0.16 to 0.20 s traced
  for a point lamp on a 2048 map, 0.39 against 0.14 to 0.18 with a
  Radius, 0.32 against 0.13 to 0.14 for a spot, 0.30 against 0.06 to 0.09
  for a point lamp on a 512 map. Before: 0.62, 0.37, 0.34, 0.26 -- the
  draft did not gain. A draft's cube is a quarter of a second on that
  mesh at 512 and at 1024 alike: the clip positions of every vertex six
  times, the clipper's set-up of each triangle it keeps (about a
  microsecond a triangle in NumPy), the buckets' bookkeeping. This
  package made the TEXELS cheaper; a draft's maps are already small
  (`draft_map_divisor`) and its cost is the triangles'. A traced draft of
  11,000 pixels is nearly free. This is the reporter's sentence, and on
  the CPU device it still holds for this gesture.
- **The refine after it, at 2048**: 1.00 s against 0.31 to 0.36 s traced
  for a point lamp (before 1.40), 0.84 against 0.34 with a Radius (1.06),
  0.41 against 0.23 to 0.26 for a spot (0.51). A 2048 cube is 25 million
  texels for a picture of 45,000 pixels; the fill is now about 9 ns a
  texel it tests and the floor alone covers a whole face.
- **The same gesture headless** (the tables' "viewport nudge" row, the
  55,000-triangle scene, a draft and a refine per nudge): size 0: POINT
  512 0.18 s against 0.32 s traced (before 0.21); POINT 2048 0.61 s
  against 0.32 s traced (before 0.91); SPOT 512 0.14 s against 0.34 s
  traced (before 0.16); SPOT 2048 0.30 s against 0.34 s traced (before
  0.48); SUN 512 0.13 s against 0.29 s traced (before 0.14); SUN 2048 0.23
  s against 0.29 s traced (before 0.31). With a size: POINT 512 0.29 s
  against 1.06 s traced (before 0.32); POINT 2048 0.82 s against 1.06 s
  traced (before 1.34); SPOT 512 0.21 s against 1.06 s traced (before
  0.25); SPOT 2048 0.38 s against 1.06 s traced (before 0.58); SUN 512
  0.17 s against 0.82 s traced (before 0.18); SUN 2048 0.27 s against 0.82
  s traced (before 0.39). The 512 maps and the sized lamps are ahead of
  the traced pair; a size-0 point lamp on a 2048 cube is not.
- **A 160x120 draft** (the tables' draft row): level with the traced
  draft, a few hundredths of a second either way (size 0: POINT 512 0.11 s
  against 0.10 s traced (before 0.13); POINT 2048 0.11 s against 0.10 s
  traced (before 0.15); SPOT 512 0.07 s against 0.10 s traced (before
  0.10); SPOT 2048 0.08 s against 0.10 s traced (before 0.10); SUN 512
  0.07 s against 0.08 s traced (before 0.08); SUN 2048 0.06 s against 0.08
  s traced (before 0.08)).
- **The worker pool, a cold frame at 2048**: size 0: POINT 2048 1.89 s
  against 1.03 s traced (before 3.51); SPOT 2048 0.91 s against 0.83 s
  traced (before 1.10); SUN 2048 0.53 s against 1.06 s traced (before
  0.74). With a size: POINT 2048 2.40 s against 3.31 s traced (before
  5.58); SPOT 2048 1.44 s against 4.54 s traced (before 1.54); SUN 2048
  1.24 s against 2.48 s traced (before 1.03). Two size-0 point lamps are
  still behind the traced pool frame: four workers divide a traced frame
  between them, while the mapped one waits for the parent to bake both
  cubes alone (1.2 s of the 3.3 s in the breakdown under fix 5) before any
  band starts, and the bands then have little left to divide. With a size
  the mapped pool frame is ahead, as every sized row is.
- **The first frame an object moves** still costs about two later ones
  (the static layer and the moved layer are both baked); it is under the
  traced frame in every table (at 2048, size 0: POINT 2048 1.77 s against
  2.42 s traced (before 2.07); SPOT 2048 1.20 s against 2.52 s traced
  (before 1.55); SUN 2048 0.88 s against 1.70 s traced (before 0.99)). A
  sized lamp also rebuilds its whole pyramid for every step of a moved
  object, although a small object changes a few tiles of one or two faces:
  0.24 s of the 1.38 s (before: 0.45 of 1.60; two point lamps) of each
  later step at 2048. The first pooling of a face that did not change
  could be kept with the face; not done.
- **A high-poly scene on a small map** is mostly as the bake-speed
  write-up left it: the time is the clipper's and the per-triangle set-up,
  which this package does not touch. One lamp's bake at 885,000 triangles
  on a 512 map (`work/p16_highpoly.py`, the machine at load 11 to 12): a
  point lamp's cube 3.04 -> 2.28 s, a spot's map 1.48 -> 1.15 s. A nudged
  lamp there still costs about a traced frame (2.5 and 2.1 s in the
  bake-speed table).
- **The GPU device.** Nothing here was measured on a GPU: there a traced
  shadow never leaves the shader, and a CLASSIC map is baked by the
  device's depth kernel behind its first-use trial (bake-speed). What this
  package changes for such a frame is the fill of every face the device
  leaves to the CPU (under 512 x 512 texels, or under 16 texels a
  triangle), of every promised map, and the pyramid.
- **These numbers were taken on a shared four-core machine at a load of 4
  to 12.** Identical code differs by a factor of two between runs there
  (the tables' warm rows, which bake nothing on either tree); the tables
  merge each row to the fastest of the runs, the stage columns are
  steadier than the frames, and the micro-timings under fix 1 (alternating
  pairs at load 4) and the real-Blender pairs are the figures to trust.
  Under load the machine's OpenBLAS also spends 8 to 24 ms in each of a
  cube's six clip-position products, on both trees.
<!-- /limits -->

## Not done

- **The pyramid in the bake's thread pool.** The first pooling of a face
  could run in the thread that just filled it, and the pyramids of several
  lamps side by side. Measured after the fixes above the whole build is
  0.15 to 0.18 s of a 1.2 s frame in real Blender (a Radius 0.3 lamp nudged
  on a 2048 cube) of a sized 2048 cube's nudge; the pooling is the part that
  would overlap. Not attempted: the pyramid is built by the first lookup,
  from a shading thread, and moving it means the bake deciding which lamps
  will take the per-receiver lookup -- for one lamp at a time (a drag) it
  saves little.
- **The clipper's share at high triangle counts.** At 885,000 triangles a
  512 map's bake is the clipper and the per-triangle setup (bake-speed's
  host table: 2.3 s of 2.9 s for a cube); `build_screen_tris` also builds
  barycentric weights the depth bake never reads. Six faces of a cube
  share nothing bitwise-safe there (each face's clip positions are its
  own matrix product). Not touched: on the 55,000-triangle scene the
  front half is 27 ms of a cube's bake.
- **The fragments.** After the sweep's passes shrank, gathering and
  writing the fragments is about half of the small-triangle fill. A dense
  resolve for mid-sized triangles was not tried.
- **Maps above 1 GB in the pool** still bake in every worker.
- **No GPU hardware**, as before: the device bake's gain on a driver is
  not measured, and nothing in this package touches it (a device frame
  bakes its CLASSIC maps on the device; the faces the device leaves to the
  fill, and every promised map, are baked by the faster fill).

## Pins changed

| test | old assertion | new assertion | why |
|---|---|---|---|
| `tests/test_r254_bake_speed.py` `test_c_maps_are_baked_for_the_lamps_something_reads` | `check(f'{label} on a frame with a BVH (ambient occlusion on) keeps its map; the frame is the every-map frame', ma == [True, True] and na == nb and np.array_equal(a, b))` | `check(f'{label} on a frame with a BVH (ambient occlusion on) bakes no map for it either; the frame is the every-map frame', ma == [True, False] and na < nb and np.array_equal(a, b))` | the pin held the limit bake-speed documented (a frame with a BVH keeps the maps of its dark lamps and Screen Spotlights); fix 4 removes it. The frame equality is unchanged. |

No other pin moved; no test was removed.

## Tests

`tests/test_r254_bake_residue.py` (`python -m
halcyon.tests.test_r254_bake_residue`), five functions, shaped like
`test_r253_light_options`. It carries the fork point's fill generator and
pyramid builders as `_fp_*` (generated from the frozen tree by
`work/mk_ref.py`: the function sources verbatim but for their names), so
"bitwise the fork point's" is checked inside the suite.

- a: the fill -- planes against the fork point's generator and the
  G-buffer road, the counters, the classes, the dials, the soups, the
  strip windows, a frame.
- b: the linearisation in blocks.
- c: the pyramid -- byte for byte, the helpers, one seam geometry per
  size, the bounded set of kept geometries, the drag through `render()`.
- d: a promised map with a BVH, both roads, the caster mask, the ground
  plane.
- e: the shared hand-over -- the segment, a worker's side, the lifetime,
  the refusals, the real pool and its fallback.

<!-- tests_run -->
Run on the frozen copy of the final code (`work/final_accept.sh`,
`work/accept.sh`; logs in `logs/`):
`test_r254_bake_residue` 74 ok, 0 failures; the four named functions
of `test_render` 35 ok; the recordings of the four acceptance modules
against the fork point's as under "Which pictures change" (every test
function of those modules passing on both trees). The new module on the
fork point (the test file alone dropped into the frozen 31aa3f1 tree,
`logs/residue_on_fork_point.log`): 24 failures, every function fails --
a, c and e stop at the work counter the fork point does not have, b
fails by value (a statement of the linearisation sees 360,000 texels at
once), d fails 20 checks by value (the map is baked, the meta is a map's,
the plan that "ignores the promise" has none to ignore).

On the commit before the last (the same code but for how the kept seam
plan is stored), every module that must stay green, one after another
(`logs/accept_c2.log`): test_r254_bake_residue 74 ok; test_r254_bake_speed
134; test_r254_soft_search 117; test_r254_map_soft 168; test_r254_map_gpu
146; test_r254_flags 137; test_r254_falloff 154; test_r254_ray_road 211;
test_r254_spot_beam 114; test_r254_native 222; test_r254_viewport 124;
test_r254_world_light 188; test_r254_integration 26;
test_r253_light_options 195; test_r251_shadow 156 and its one failure,
the 1.89.0 zip pin of the baseline list; in test_render,
`test_high_poly_shadow_maps_build_in_parallel_and_exact`,
`test_light_sizes_actually_work`, `test_worker_pool` and
`test_deferred_shading_carries_the_shadows`: 35 ok, 0 failures. The
strict GLSL gate (no emitted text is edited; a promised map only removes
a function from a frame): "every shader compiles under strict GLSL 4.30
(561 distinct texts)". The full suite was not run (the integrator's).
<!-- /tests_run -->

## Files

- `core/raster.py`: `DEPTH_BATCH_PX`, `DEPTH_CLASS_MIN_PX`, `DEPTH_WORK`,
  `_fine_class`, `depth_classes`, `_large_strips`, the small-triangle
  half of `depth_fragments`, one statement of `rasterize_depth`. Nothing
  above the depth-only section is touched.
- `core/lights.py`: `_LINEARISE_BLOCK` and `ShadowMap._linearise`;
  `map_roles` (the `alone` condition is gone); `map_reads_pyramid`,
  `build_map_pyramids`. The lookup, the cache and the Light Limit
  functions are not touched.
- `core/softmap.py`, the pyramid's build only: `_POOL_TILE_ROWS`,
  `_pool_rows`, `_pool_blocks`, `_pool_first`, `_dilate3`, `_seam_grids`,
  `_seam_plan`, `_thin`, `_SEAM_PLANS`, `PYR_WORK`, `_neg_heights`,
  `_height_rows`, four lines of `_build_pyramid`. `map_pyramid`,
  `pyr_layout`, `_reach_min` and the lookup are as they were.
- `gpu/shade.py`: the early return in `_shadow_meta` (eleven lines with
  their comment).
- `core/render.py`: `_build_shadows` no longer writes
  `st._shadow_untraced` (two comments, one statement).
- `core/parallel.py`: the shared hand-over (`SharedMaps`, `share_maps`,
  `_shm_room`, `_share_off`, `SHARE_MAPS`, `SHARE_WORK`), `Pool.upload` /
  `_send_scene`, the pyramids in `render_parallel`'s prebake. The lamp
  list sync before `shaft_sources` is not touched.
- `core/worker.py`: `_Unpickler`, `_attach`, `_loads`,
  `_release_segments`; `_read` answers an unreadable message.
- `tests/test_r254_bake_residue.py` (new), `tests/test_r254_bake_speed.py`
  (one pin).
- `docs-dev/r254/bake-residue.md`.

## Merge notes

- `tests/run_all.py`: add `test_r254_bake_residue`.
- **For the engineer rewriting the emitted text of `gpu/softmap.py` and
  the lookup in `core/softmap.py`:** nothing of the lookup is edited.
  `softmap._build_pyramid` keeps its name and is still called through the
  module (`tests/test_r254_soft_search.py` patches it to count); the
  blocks it returns are byte for byte the fork point's, and `pyr_layout`
  is untouched. `_neg_heights(face)` still returns the whole plane (the
  soft-search test j calls it); the build itself goes through
  `_height_rows`.
- **`gpu/shade._shadow_meta`** gained one early return right after `sm =
  getattr(light, 'shadow_map', None)`; if that function is being edited
  in another branch, the hunk is self-contained and must stay BEFORE the
  ray fallback.
- **`core/lights.py`**: the edits are in `ShadowMap._linearise`,
  `map_roles` and two new functions after `adopt_shadow_maps`; nothing in
  the Light Limit functions.
- **`core/parallel.py`**: the edits are in `Pool.upload` (split into
  `upload` and `_send_scene`) and three lines of the prebake block in
  `render_parallel`; the lamp-list sync before `shaft_sources` further
  down is not touched.
- A pyramid built in the pool's parent is parked on the cached map, so a
  later in-process frame of the same lamps finds it there.
- The counters (`raster.DEPTH_WORK`, `softmap.PYR_WORK`,
  `parallel.SHARE_WORK`) are plain dicts for tests and probes; nothing in
  the engine reads them.
