# R254 shader-size: what a sized lamp's mapped shadow costs a driver to compile

Work-package key `shader-size`, forked from 31aa3f1 (branch claude-cloud
after the bake-speed and soft-search merges). Findings covered: the second
review's G1 (high, lens code-gpu-export, CONFIRMED) and gpu-parity-3 (low,
lens gpu-parity, MODIFIED) -- one root cause. The integrator owns
CHANGELOG.md / README.md / the version stamps; the fragment below is in
their house voice. Both findings were reproduced on the fork point first
(they are worse there than on the reviewed tree f4e373e: the soft-search
package added a second pair of filter calls). Every number below was
measured on this tree against the fork point on the same machine. The
machine was shared (load average 4 to 22 while this was measured), so every
timing names its load and the timings that decide something were taken
back to back, alternating the trees. **No hardware GPU was available**: the
driver numbers are Mesa 25.2.8 llvmpipe (LLVM 20.1.2) under xvfb, Blender
5.2.2, `--gpu-backend opengl`. There is no Vulkan driver on the machine
either, so Blender's Vulkan backend did not run. The probes are in
`<scratch>/wt/shader-size/` (`splan.py`, `scap.py`, `scmp.py`, `stable.py`,
`sperlamp.py`, `sglslang.py`, `srun.py` + `sblc.py`, `sperf.sh` +
`sperf.py`, `sframes.py`, `svariants.sh`, `szero.sh`, `sforeign.py`,
`stests.sh`) and their outputs in its `out/`.

## CHANGELOG fragment

### Sized lamps under Shadow Maps: the GPU device compiles the pass in a fraction of a second, not a minute (R254)

- **What was reported.** "Shadow map is slower than ray traced shadows"
  (a GPU render device, the rendered viewport). With the per-receiver
  penumbra of this round a Point or Area lamp that has a size made every
  material pass take tens of seconds and gigabytes to COMPILE on the GPU
  device. Measured here on the software driver: the first F12 of one sized
  Point lamp over three materials drew for 68 seconds (the same lamp at
  size 0: 0.12 s; traced: 0.19 s), one pass of six such lamps took 57
  seconds and 4.4 GB, and eight at Samples 16 passed 3.5 GB still
  compiling. Every material is its own pass, on the main thread.
- **What was wrong.** A GLSL compiler inlines every call, so what it
  compiles is the text with every function pasted into each place that
  calls it. `gpu/softmap.shadow_function` wrote the blocker search and the
  filter tap by tap (13 and 16 blocks at Samples 4, 33 and 64 at 16),
  named a cube map's six faces in an `if` ladder inside the texel lookup
  (18 fetches a copy), and called the search twice and the filter four
  times: 282 copies of the cube-face lookup per lamp at Samples 4, 1,090
  at Samples 16. One sized Point lamp put 5,822 texel fetches in a pass
  where the same lamp at size 0 has 152; eight at Samples 16 put 175,030
  in 419 KB of text.
- **What it does now.** The same arithmetic in the same order, written
  once. A tap is a trip of a counted loop over a constant table; a cube
  face is an index computed from the face (its rows are consecutive texels
  of the lamp's block in `hal_lights`); the search and the probe are two
  rounds of one loop and the lattices that cross-fade four trips of
  another, so the search, the filter and the texel lookup have one call
  site each; and the loops start at a zero read from the lamp's texels, so
  no compiler can write them out again. The lookup takes the lamp's
  offsets as arguments, so lamps of one structure (kind, map size, tap
  count) share one set of functions: the second to eighth like lamp is a
  three-line function. One sized Point lamp: 148 fetches after inlining
  (fewer than the lamp at size 0); eight at Samples 16: 358, in 76 KB --
  less text and fewer fetches than eight Point lamps of size 0.
- **Measured** (Blender 5.2.2, Device GPU, OpenGL on Mesa llvmpipe -- no
  hardware GPU was at hand, so a hardware driver's compiler is unmeasured;
  160 x 120, three materials, Samples 4, cold driver, back to back): the
  first draw of a sized Point lamp 68.4 s -> 0.33 to 0.56 s, an Area lamp
  79.3 s -> 0.20 to 0.28 s, a Spot 4.3 s -> 0.15 s, a Sun 4.0 s -> 0.15
  to 0.22 s; the Point lamp at size 0 (0.11 to 0.23 s), the traced one
  (0.17 to 0.24 s) and warm frames (4 to 8 ms) as before. One pass of six
  sized Point lamps: 56.7 s and 4.4 GB to compile -> 1.2 s and 1.1 GB;
  eight at Samples 16: 1.1 s and 1.1 GB (before: 3.5 GB after 24 seconds,
  still compiling).
- **Which pictures change.** None. The simulator twin's frames are bitwise
  the frames of the tree before on fifteen lamp rigs and on every frame
  the map-soft, map-gpu and soft-search tests simulate, on both value
  roads; on the driver the frames of the six lamps above are bitwise the
  frames the old text drew; the CPU road is untouched. A lamp of size 0
  keeps its shadow text byte for byte.
- **Costs and limits.** A pass still holds one copy of the lookup per
  sized lamp once the driver has inlined it (27 fetches for a Point lamp,
  17 for a Spot or Sun); what sharing saves is text the driver parses, not
  code it generates. On the literal value road (the plan's fallback,
  `SHADOW_TEXELS` off) the values are in the text: nothing is shared and
  the loops start at a constant. A sized Point lamp's first draw is still
  about twice a traced one's on this driver (0.35 s against 0.17 s). The
  per-fragment cost at run time is the texel fetches it was.

## What the user saw, what was wrong, what it does now

**The report** behind the round: "Fix the lights so that changing the size
of the lights actually works. The lights don't get softer/harder with
size", and "Shadow map is slower than ray traced shadows" on an RTX 5060 Ti
under Blender 5.2 -- most likely the GPU render device and the rendered
viewport. The earlier packages made the size shape a mapped shadow
(map-soft, map-gpu, soft-search). Their GLSL, though, was what the second
review's G1 and gpu-parity-3 found: on the GPU device a pass with a sized
Point or Area lamp took tens of seconds and gigabytes to compile, so the
first frame after any change of lamp STRUCTURE or of the material set (not
of a lamp value: those ride texels) froze Blender on the main thread, and
a large enough rig never drew at all.

**What was wrong** -- `gpu/softmap.py: shadow_function`, reached from
`gpu/material.py: _shadow_function` for every mapped lamp whose meta
carries `'soft'`:

| in the text | per lamp at Samples 4 (16) | after inlining |
|---|---|---|
| `hal_sm_find`: one block per search tap | 13 (33) calls of `hal_sm_blk` | x 2 calls of `hal_sm_find` |
| `hal_sm_flt`: one block per filter tap | 16 (64) calls of `hal_sm_tap`, each four texels written out | x 4 calls of `hal_sm_flt` |
| `hal_sm_occ` (cube maps): `if (g == 0..5)` | 18 `hal_ltex` fetches + 2 of the pack | 2 x 13 + 4 x 16 x 4 = 282 copies (1,090) |
| `hal_shadow_vis`: `if (face == 0..5)` | 42 `hal_ltex` fetches (54 for an Area lamp) | once |
| the tightening steps of the reach | 5 blocks, each a call of `hal_sm_near` | 5 copies of the pyramid query |

and all of it once per lamp: eight like lamps were eight copies of ten to
twenty kilobytes that differed in a few integers.

**What it does now** -- `gpu/softmap.py: _lookup` (the functions),
`shadow_function` (a lamp's text) and `shared_sets` (which lamps share);
`gpu/material.py: assemble_frame` (the loop that writes the shadow
functions asks `shared_sets`):

1. *A tap is a trip.* `const vec2 hal_sm_ts<k>[B + 1]` and
   `hal_sm_tf<k>[F]` hold the unit taps (`softmap.search_table` /
   `filter_table`, the float32 constants both roads read); `hal_sm_find`
   and `hal_sm_flt` run one counted loop each, with the statements a
   block had: on the texel road `pa = pad * ta` stays a statement of its
   own ahead of the add (the pad and the Softness are texels, so a drag is
   still a plan-cache hit); on the literal road the tables are `vec4` and
   carry the float32 products beside the taps.
2. *A face is an index.* `int gb = mb + 9 + g * 9; sg = hal_ltex(gb).xyz;
   ...` in the cube-face lookup, and the same for the face's four rows,
   three axes and an Area lamp's two half-axes in the lookup itself; the
   face's cell of the pack is spelled in floats (`floor((f + 0.5) / 3)`:
   whole numbers, exact, and no rounding of the divide can move the row).
   On the literal road the per-face values are `const` tables
   (`hal_sm_rw`, `hal_sm_ax`, `hal_sm_re`) indexed the same way.
3. *One call site each.* The search at the cap and the probe at the
   footprint the search's own casters give are two rounds of one loop
   (`for (ri ...) if (rnd == ri) ...`: a round runs where the round
   before left the fragment undecided); the lattices are four trips of
   another (the stride, the stride finer across a strip's short side, and
   the same two at the stride above, each trip only where its weight is
   not zero); a filter tap's four texels are two trips of two; the
   tightening steps are the trips of a fourth loop. A pass holds TWO
   copies of the cube-face lookup per sized lamp.
4. *A loop stays a loop.* On the texel road every loop of the lookup
   starts at `zk = (hal_m3.x < 0.0) ? 1 : 0`: the search pad is the
   Softness plus 2, so `zk` is 0 at run time and no compiler can know it
   (a compare and not a conversion of the texel, so whatever a texel
   could ever hold the first trip is 0 or 1 and every loop is bounded).
   A compiler that sees a constant trip count may write the loop out trip
   by trip -- which is the text rules 1 and 3 took away (four lattices of
   64 taps of four texels are 1,024 copies of the texel lookup again). The
   one driver at hand unrolls in part, and the measured effect is under
   "The loops' first trip" below. The literal road has no texel to read
   and keeps the constant 0.
5. *Lamps of one structure share one lookup.* On the texel road the
   lookup is `hal_sm_vis<k>(P, N, L, int mb, float voff)`: `mb` is the
   lamp's first tail texel in `hal_lights`, `voff` the first row of its
   band of the depth pack. `hal_shadow_vis<i>(P, N, L)` is a call of it
   with the lamp's two numbers. `softmap.shared_sets(shadows, tail)`
   returns, per pass, the lamps whose lookup an EARLIER lamp already
   wrote; it decides by comparing the lookups' texts under one name, so
   whatever the emitter bakes keeps two lamps apart without a list to
   keep in step with it.

**The plan signature rules hold.** A value baked into text must be in the
signature, a value that rides a texel must not be. Nothing new is baked:
the shared lookup's text holds the map's size and grid, the projection,
the face count, the lamp's shape kind, the tap counts and unit taps and
the midpoint rule -- `gpu/shade._shadow_struct`'s tuple -- and the two
numbers a caller passes are layout (`material.light_tail_layout`, the
pack's row offsets), which follow from the ordered list of those tuples
and were baked before as well. Every lamp VALUE still rides `hal_lights`.
`tests/test_r254_shader_size.py` test_d holds it: lamps share exactly when
`_shadow_struct` is the same for them, and radius, position, Softness, Bias
and Density of a lamp leave every pass text as it was.

## Which pictures change

None, on either road, on either value road.

- CPU road: not touched (`core/softmap.py` is the reference and has no
  change).
- GPU road, the simulator twin against the fork point, bitwise
  (`np.array_equal`), `splan.py` + `scmp.py frames` (80 x 60, three
  materials, 128 px maps): 15 rigs x 2 value roads, 0 pixels differ --
  2 POINT r0; 1 SPOT r0; 1 SPOT r0.1; 1 SUN 0.03; 1 POINT r0.1; 2 POINT
  r0.1; 1 AREA 0.25; 6 POINT r0.25 (all Samples 4); 1, 3 POINT r0.1 and
  8 POINT r0.25 and 8 SPOT r0.3 at Samples 16; SUN 0.03 + SPOT 0.2 + AREA
  0.5 + POINT 0.15 at Samples 9; 1 POINT r0 under Softness 2; 2 AREA
  strips 1.5 x 0.1 + 1 AREA 0.4.
- The acceptance scenes: every frame the three modules simulate, recorded
  in call order on both trees (`scap.py`, `scmp.py cap`): map-soft 16 of
  16 bitwise, map-gpu 38 of 38, soft-search 36 of 36 on the texel road;
  on the literal road, held for every plan of the run (`LITERAL=1`), 16
  of 16, 38 of 38 and 34 of 34 (the module simulates two frames fewer
  there). The literal frames were recorded at commit d4b8a99; the two
  commits after it move no byte of the literal road's text (`stable.py
  c_lit e_lit`: the fifteen rigs' passes are identical).
- CPU against twin: the bars the modules hold are the ones they held
  (5e-4, 6e-3 for an Area lamp's own lighting term); on the rigs above the
  largest |twin - CPU| is 3.1e-6 for Point / Spot / Sun rigs, 3.6e-3 for
  the Area lamp (its form factor, with shadows off the same) -- the fork
  point's numbers to the digit.
- Real driver (llvmpipe), `sperf.py` + `sframes.py`: the GPU-device frame
  of the sized POINT, AREA, SPOT and SUN lamp, of the size-0 POINT lamp
  and of the traced POINT lamp is bitwise the frame the fork point's text
  drew, and the CPU-device frames are bitwise too. GPU against CPU device:
  POINT 0, SUN 0, size-0 POINT 0, traced POINT 0, AREA and SPOT 0.0039 at
  the largest pixel (0 of 19,200 pixels over 6e-3) -- the same on both
  trees.
- A size-0 lamp: the pass text is byte-identical on the three trees
  (`stable.py`: "identical text" for 1 SPOT r0, 2 POINT r0, 6 POINT r0 and
  8 POINT r0 at Samples 16, both roads), and `_shadow_function`'s text for
  a size-0 lamp is pinned by digest (test_f).

## The numbers

### Static: fetch sites after inlining / bytes of the largest material pass (`splan.py`, `stable.py`)

Three materials, 128 px maps, scene default Shadow Maps. "a" is the first
commit of this package (the review's proposed fix as written: loops and
the indexed fetch); "now" adds one call site each, the shared lookups and
the loops' first trip.

Texel road (the default):

| rig | fork: sites | fork: bytes | a: sites | a: bytes | now: sites | now: bytes |
|---|---:|---:|---:|---:|---:|---:|
| 1 SPOT r0 S4 (size 0) | 136 | 57,233 | 136 | 57,233 | 136 | 57,233 |
| 2 POINT r0 S4 (size 0) | 186 | 63,428 | 186 | 63,428 | 186 | 63,428 |
| 6 POINT r0 S4 (size 0) | 322 | 83,575 | 322 | 83,575 | 322 | 83,575 |
| 8 POINT r0 S16 (size 0) | 486 | 124,941 | 486 | 124,941 | 486 | 124,941 |
| 1 SPOT r0.1 S4 | 431 | 73,535 | 167 | 66,877 | 142 | 65,115 |
| 1 SUN 0.03 S4 | 428 | 72,272 | 164 | 65,614 | 139 | 63,966 |
| 1 POINT r0.1 S4 | 5,822 | 77,916 | 237 | 68,501 | 148 | 66,918 |
| 2 POINT r0.1 S4 | 11,526 | 102,484 | 356 | 83,591 | 178 | 67,914 |
| 1 AREA 0.25 S4 | 5,839 | 79,604 | 244 | 69,875 | 155 | 68,240 |
| 6 POINT r0.25 S4 | 34,342 | 200,925 | 832 | 144,006 | 298 | 71,905 |
| 1 POINT r0.1 S16 | 21,982 | 99,038 | 237 | 70,751 | 148 | 69,160 |
| 3 POINT r0.1 S16 | 65,710 | 190,450 | 475 | 105,449 | 208 | 71,154 |
| 8 POINT r0.25 S16 | 175,030 | 419,107 | 1,070 | 192,220 | 358 | 76,147 |
| 8 SPOT r0.3 S16 | 9,086 | 375,340 | 510 | 179,260 | 310 | 77,019 |
| SUN 0.03 + SPOT 0.2 + AREA 0.5 + POINT 0.15 S9 | 26,110 | 175,155 | 458 | 114,243 | 230 | 107,505 |
| 1 POINT r0, Softness 2, S4 | 5,822 | 77,916 | 237 | 68,501 | 148 | 66,918 |
| 2 AREA strip 1.5 x 0.1 + 1 AREA 0.4 S4 | 17,281 | 132,186 | 496 | 102,831 | 229 | 72,782 |

The four size-0 rigs are the same TEXT on all three trees. The same lamp
at size 0 (1 POINT r0 S4): 152 sites, 58,409 bytes. Per further like sized
lamp: 5,704 sites and 24,568 bytes before, 30 sites and 996 bytes now (the
three-line function is 94 bytes of them; the rest is the lamp's own block
of the light loop, not this package's). Under one lamp's own
`hal_shadow_vis<i>` after inlining (`sperlamp.py`): a sized POINT 5,701
fetch sites -> 27, an AREA 5,713 -> 29, a SPOT at Samples 16 1,114 -> 17;
a size-0 POINT lamp has 31.

Literal road (`gpu/shade.SHADOW_TEXELS` off; nothing is shared there):

| rig | fork: sites | fork: bytes | now: sites | now: bytes |
|---|---:|---:|---:|---:|
| 2 POINT r0 S4 (size 0) | 132 | 63,775 | 132 | 63,775 |
| 1 SPOT r0.1 S4 | 414 | 72,142 | 130 | 65,623 |
| 1 SUN 0.03 S4 | 410 | 70,803 | 126 | 64,393 |
| 1 POINT r0.1 S4 | 692 | 76,847 | 128 | 68,320 |
| 1 AREA 0.25 S4 | 695 | 78,906 | 131 | 70,275 |
| 6 POINT r0.25 S4 | 3,562 | 194,481 | 178 | 143,247 |
| 8 POINT r0.25 S16 | 17,638 | 383,876 | 198 | 205,546 |
| 8 SPOT r0.3 S16 | 8,950 | 337,668 | 214 | 183,689 |
| SUN + SPOT + AREA + POINT S9 | 3,849 | 165,420 | 161 | 114,739 |

### glslang (`sglslang.py`; the strict front-end, built without its optimiser)

Wall time and peak resident memory of `glslang -S frag` (parse and check)
and of `glslang -G` (SPIR-V out), better of two runs alternating the
trees, load average 8 (process start alone is about 0.05 s and 30 MB):

| largest pass of | fork: check | fork: SPIR-V | now: check | now: SPIR-V |
|---|---|---|---|---|
| 6 POINT r0.25 S4 | 0.11 s, 45 MB | 0.13 s, 54 MB | 0.07 s, 30 MB | 0.08 s, 32 MB |
| 8 POINT r0.25 S16 (the largest) | 0.22 s, 71 MB | 0.33 s, 91 MB | 0.06 s, 30 MB | 0.07 s, 32 MB |
| 8 POINT r0.25 S16, literal road (load 15) | 0.33 s, 66 MB | 0.55 s, 84 MB | 0.23 s, 44 MB | 0.32 s, 50 MB |

glslang does not inline, so it was never where the time went: this is the
cost of the TEXT (the part sharing saves). The strict gate
(`python3 -m halcyon.tests.glsl_strict`, both value roads, with a new rig
of six sized lamps of four structures in `check_mapped_shadows`, so that
two callers of one shared lookup are compiled there): "every shader
compiles under strict GLSL 4.30 (567 distinct texts)", exit 0 (561 texts
before the new rig).

### The driver: one pass, cold (`srun.py` + `sblc.py`)

One material pass per Blender process, handed over by the registered
add-on's own `gpu/device.preflight` + `_compile_dynamic_miss`, Mesa's
shader cache off; compile + link time and the process's peak resident
memory (Blender alone is 0.89 GB). Back to back, load average 9 to 12:

| largest pass of | now | fork | now |
|---|---|---|---|
| 1 POINT r0.1 S4 | 0.25 s, 946 MB | 5.39 s, 1,512 MB | 0.14 s, 946 MB |
| 6 POINT r0.25 S4 | 1.30 s, 1,065 MB | 56.68 s, 4,426 MB | 1.19 s, 1,065 MB |
| 8 POINT r0.25 S16 | 1.13 s, 1,114 MB | stopped by the watchdog at 3,500 MB after 24 s, still compiling (load 14.5) | |
| 8 SPOT r0.3 S16 | 0.85 s, 1,104 MB | | |
| SUN + SPOT + AREA + POINT S9 | 0.43 s, 1,031 MB | | |

and the same number of lamps at size 0 in the same run, as the yardstick:
2 POINT r0 S4 0.17 s, 960 MB; 6 POINT r0 S4 0.56 s, 1,040 MB; 8 POINT r0
S16 0.65 s, 1,093 MB. A pass of sized lamps compiles in about twice the
time of the same lamps at size 0, in the same memory. (Earlier, at load
average 5: the fork's 1 POINT r0.1 S4 4.37 s / 1,522 MB and 6 POINT r0.25
S4 30.75 s / 4,424 MB.)

### Real Blender, the first F12 on the GPU device (`sperf.sh`, `sperf.py`)

The second reviewer's scene (a floor, a leaning slab, a cone; three
Diffuse materials; 160 x 120; Samples 4), Device GPU, one lamp, a fresh
EMPTY Mesa cache directory per run and the cache switched off besides
(`MESA_SHADER_CACHE_DISABLE`), each case cold, then warm, then on the CPU
device. The add-on's own `draw+read` line of the cold frame, in ms; four
runs back to back, load average 6.7 to 9.1:

| lamp | now | now | fork | now | now, last commit |
|---|---:|---:|---:|---:|---:|
| POINT radius 0.5, Shadow Maps | 328 | 361 | 68,411 | 561 | 687 |
| AREA disk 1.5, Shadow Maps | 198 | 210 | 79,301 | 282 | 404 |
| SPOT radius 0.5, Shadow Maps | 156 | 144 | 4,281 | 155 | 461 |
| SUN angle 0.1, Shadow Maps | 163 | 147 | 4,010 | 216 | 304 |
| POINT radius 0, Shadow Maps | 109 | 105 | 123 | 233 | 209 |
| POINT radius 0.5, Ray Traced | 169 | 167 | 186 | 244 | 358 |

(The last column is the tree as committed -- the first trip as a compare,
see "The loops' first trip" -- measured while the test list ran beside it:
its yardsticks, the size-0 and the traced lamp, are twice their quiet
values too. The last two "now" columns show how far the machine's load
moves a number; the fork's are not in doubt at any load.)

`shader compile` (the add-on's own line, the compiles of the frame): POINT
2 x 2,710 ms before, 2 x 148 to 241 ms now. Warm frames: 4 to 8 ms for
every mapped lamp on both trees, 17 to 22 ms for the traced one -- once
compiled, the mapped sized shadow is the cheaper of the two here. The
frames are in `out/shader_size_before_after.png` (`ssheet.py`): six lamps,
the fork's GPU frame, this tree's, the CPU device's, and their difference,
which is black. The same comparison under a heavier load (17 to 18.6: this tree,
the fork, this tree, before the loops' first trip was moved): POINT 1,284
/ 166,076 / 1,482 ms, AREA 930 / 202,320 ms, SPOT 558 / 8,123 / 640 ms,
SUN 456 / 7,985 / 660 ms. And the first measurement of all (load 4.1):
the fork's POINT 71,759 ms, AREA 72,118 ms, SPOT 4,438 ms, SUN 3,866 ms.

### Why one call site, and the review's two opinions about it (`svariants.sh`)

The two reviews disagreed: the first asked for `hal_sm_find` / `hal_sm_flt`
to be called once from `hal_shadow_vis`; the second measured, on the
reviewed tree and with the five functions alone in a bare shader, that a
two-round loop was SLOWER to generate code for than two call sites (7.7 to
8.3 s against 5.2 s) and said to leave the calls alone. On this tree the
filter has four call sites, not two, and the measurement that counts is
the pass the add-on hands over, so each fold was built behind a switch and
measured through the real add-on (cold first draw, ms; POINT / SPOT sized,
load average 7.5 to 9; the switches are gone from the tree):

| what is folded into one call site | POINT | SPOT |
|---|---:|---:|
| nothing more than commit "a" (loops, indexed faces) plus the shared lookup | 1,985 | 504 |
| N: the tightening steps | 2,066 | 504 |
| T + N: a tap's four texels | 1,571 | 344 |
| F + T + N: the search and the probe | 1,968 | 523 |
| F + L + N: the search, the lattices | 1,161 | 292 |
| L + N: the lattices | 602 | 270 |
| L + T + N | 512 | 251 |
| F + L + T + N (what is in the tree) | 501 to 518 | 246 to 365 |

Then L + T + N, F + L + T + N and L + T twice each, alternating, load
average 5.5 to 6.6 (POINT / AREA / SPOT / SUN, ms): L + T + N 521 / 392 /
212 / 279 and 518 / 475 / 228 / 212; F + L + T + N 516 / 416 / 220 / 218
and 489 / 374 / 218 / 224; L + T 585 / 407 / 246 / 219 and 538 / 392 / 229
/ 221.

Read honestly: the lattices (L) are the fold that matters (2.0 s to
0.6 s), a tap's texels (T) the second (0.6 to 0.5 s); the search's two
rounds (F) and the tightening loop (N) are within the noise once L and T
are in, and F without T was slower -- which is what the second reviewer
saw. F and N are in the tree because they cost nothing measurable here
and take a copy of the search and four of the pyramid query out of what a
compiler inlines; if a hardware driver shows the opposite, F is one `for`
and one `if` to write back as two calls.

### The loops' first trip (`szero.sh`, `srun.py`)

Constant 0 against the zero read from the lamp's texels (rule 4),
alternating, load average 15 to 17.

Compile + link of one pass (s): 6 POINT r0.25 S4 2.35 / 1.99 constant
against 1.88 / 1.68 read; 8 POINT r0.25 S16 2.83 / 2.77 against 2.24 /
2.46; 1 POINT r0.1 S4 0.49 / 0.43 against 0.30 / 0.37.

First F12 at 640 x 480, cold draw then four warm frames (ms):

| | cold POINT | warm POINT | cold SPOT | warm SPOT |
|---|---:|---|---:|---|
| constant | 1,608 | 194, 229, 215, 207 | 1,001 | 190, 271, 202, 301 |
| read | 1,091 | 229, 146, 183, 200 | 592 | 214, 163, 185, 200 |
| constant | 1,208 | 143, 154, 151, 153 | 574 | 153, 126, 122, 140 |
| read | 830 | 118, 159, 173, 162 | 362 | 237, 110, 174, 113 |

Compile and link 16 to 25 % shorter, the cold draw about 30 % shorter,
warm frames the same within their own scatter. (That was the first trip
as `int(min(pad, 0.0))`; the tree has the compare `(pad < 0.0) ? 1 : 0`,
which bounds the loop whatever the texel holds. The two forms, compile
and link alternating at load 7: 1 POINT r0.1 S4 0.16 / 0.14 s against
0.15 / 0.23 s, 6 POINT r0.25 S4 1.04 / 0.75 against 0.57 / 0.57, 8 POINT
r0.25 S16 0.86 / 0.78 against 0.85 / 1.33 -- no difference.) What it is
FOR is the
compiler this machine does not have: one that writes constant loops out
in full would otherwise compile the 1,024 copies again. (At 640 x 480 one
pixel of 307,200 of the SPOT frame is 0.0157 from the CPU device's, with
either first trip. It is the fork point's pixel: the fork's GPU frame at
640 x 480 is bitwise both of these, `sframes.py fork640 zero_z`.)

## Not done, and why

- **One copy of the lookup per sized lamp after inlining.** The pass's
  light loop is written out lamp by lamp (`gpu/material`'s light block:
  each lamp's kind, decay law and flags are structure there), and each
  block calls its own `hal_shadow_vis<i>`; GLSL has no call that survives
  inlining. Eight like lamps are eight copies of 27 fetches. Making it one
  would take a real loop over the lamps of one structure in the light
  block, which is not this package's text (and another engineer's Area
  code sits in it this round).
- **The literal road shares nothing and its loops start at a constant.**
  Its values are in the text, so two lamps' lookups differ, and it has no
  texel to read a zero from; it has the loops, the indexed faces and the
  single call sites (8 POINT S16: 17,638 -> 198 sites, 384 KB -> 206 KB).
  It is the plan's fallback switch, off by default.
- **The size-0 lamp's own text** (the constant lookup of
  `material._shadow_function`: a six-way face ladder of 24 fetches and its
  PCF taps written out) is as it was -- 31 fetch sites a cube lamp, a
  tenth of a second on the driver -- and the brief says its text must not
  move. Eight of them at Samples 16 are now a LARGER pass than eight sized
  lamps (486 sites and 125 KB against 358 and 76 KB).
- **A hardware driver, and Vulkan.** Unmeasured: there is neither here.
  llvmpipe's compile is Mesa's GLSL and NIR passes plus LLVM; a hardware
  driver's compiler differs in everything but the fact that it inlines.
  The global `const` arrays and counted loops are plain desktop GLSL
  (glslang 4.30 core accepts every pass and writes SPIR-V for it; the
  passes' colour bands already use array constructors).
- **A sized Point lamp's first draw is still twice a traced one's** on
  this driver (0.33 to 0.56 s against 0.17 to 0.24 s; a Spot or Sun is
  level with it). What is left is the pass itself -- 57 KB of material
  text compile in 0.1 s with a size-0 lamp.

## Pins changed

- `tests/test_r254_soft_search.py` test_e_the_gpu_twin, "the text reads
  the pyramid through one function, at most SEARCH_STEPS times, and
  branches on what it finds".
  Old: `src.count('if (near < lim && more > 0.5) {') == (SM.SEARCH_STEPS -
  1) * src.count('float hal_sm_near0(')` (the step written out five times).
  New: `src.count('for (int sn = 1 + zk; sn < 6; sn++) {\n    if (near <
  lim && more > 0.5) {') == src.count('if (near < lim && more > 0.5) {')
  == src.count('float hal_sm_near0(')` (the step is the body of one loop
  of SEARCH_STEPS - 1 trips, once per text). Why: five copies of the block
  were five inlined copies of the pyramid query; the law the test states
  (one function, at most SEARCH_STEPS reads, a branch on the result) is
  unchanged and the frames it compares are bitwise the same.

No other existing test changed. `tests/glsl_strict.py` (the gate tool, not
a suite member) gained one rig in `check_mapped_shadows`.

## Tests

`tests/test_r254_shader_size.py` (new; not registered in run_all.py -- the
integrator does that): 93 checks in seven tests, 43 s here at load 8. On
the fork point (`sforeign.py basepkg`, which loads this file under the
other tree's package) tests a, b and c fail with 49 failed checks and the
numbers above (152 -> 5,822 sites; 282 copies of the cube-face lookup; no
loop to write out), d fails and e raises (there is no `shared_sets`);
tests f and g pass on both trees, as a neutrality pin and a parity check
should.

    a  the text is bounded: fetch sites after inlining and bytes, per
       sized lamp, per further like lamp, per pass, at any Samples
    b  one call site each; two copies of the cube-face lookup per lamp;
       seven loops, none starting at a constant on the texel road
    c  the loops ARE the unrolled text: the frame of the pass is bitwise
       the frame of the same pass with every loop of the lookup written
       out trip by trip by the test (three rigs, both value roads), and
       the texel road's frame is the literal road's
    d  lamps of one structure share one lookup, others do not, a value
       never decides it, and what decides it is `_shadow_struct`
    e  sharing moves no bit (against each lamp writing its own lookup,
       and against the literal road), and it is the CPU picture
    f  a size-0 lamp's shadow text is the bytes it was (sha256, both
       roads, cube and single map)
    g  the twin shades the CPU frame on three mixed rigs; the pre-flight
       and (with HALCYON_GLSLANG) the strict front-end take every pass of
       both value roads

Run on this tree (`stests.sh`, with HALCYON_GLSLANG set):

| module | checks ok | FAIL |
|---|---:|---:|
| test_r254_shader_size (new) | 93 | 0 |
| test_r254_soft_search | 117 | 0 |
| test_r254_map_soft | 169 | 0 |
| test_r254_map_gpu | 146 | 0 |
| test_r254_integration | 26 | 0 |
| test_r254_ray_road | 212 | 0 |
| test_r254_flags | 138 | 0 |
| test_r254_falloff | 155 | 0 |
| test_r254_spot_beam | 115 | 0 |
| test_r254_native | 225 | 0 |
| test_r254_viewport | 124 | 0 |
| test_r254_world_light | 188 | 0 |
| test_r254_bake_speed | 134 | 0 |
| test_r253_light_options | 195 | 0 |
| test_r251_shadow | 156 | 1 (baseline: "the 1.89.0 zip is beside the package") |

test_render: test_light_sizes_actually_work,
test_soft_shadows_and_ao_shade_on_the_gpu,
test_deferred_shading_carries_the_shadows and
test_every_feature_survives_the_device_switch, 0 failures each;
test_r253_review test_shadow_atlas_sampler_is_declared_once_per_pass, 0
failures; the strict gate as above. The full suite was not run here (the
integrator runs it after the merge).

## Files

- `gpu/softmap.py`: `_lookup` (was the body of `shadow_function`),
  `shadow_function(i, meta, mb=None, owner=None)`, `shared_sets`.
- `gpu/material.py`: `assemble_frame` (the loop that writes the shadow
  functions asks `shared_sets`; the call `_shadow_function(i, smeta,
  consts)` is where it was), a comment in `_shadow_function`. `map_texels`
  and the `hal_lights` layout are untouched.
- `tests/test_r254_shader_size.py` (new), `tests/test_r254_soft_search.py`
  (the one pin above), `tests/glsl_strict.py` (one rig),
  `docs-dev/r254/shader-size.md`.
- Not touched: `gpu/shade.py` (`_shadow_meta`, `_shadow_struct`, the plan
  signature), `gpu/material._area_function`, `core/softmap.py`.

## Notes for the merge

- `gpu/material.py` changes in two places only: the loop over `shadows`
  in `assemble_frame` (about line 5560) and a comment inside
  `_shadow_function`'s `meta.get('soft')` branch.
- The names a sized lamp's text defines changed: `hal_sm_vis<k>` is new,
  `hal_sm_ts<k>` / `hal_sm_tf<k>` (and on the literal road `hal_sm_rw<k>`,
  `hal_sm_ax<k>`, `hal_sm_re<k>`) are global `const` arrays, and on the
  texel road `hal_shadow_vis<i>` of a sized lamp is a three-line function.
  A test that reads a sized lamp's text by name should look for
  `hal_sm_blk0` / `hal_sm_near0` (still there for lamp 0) or
  `hal_sm_vis`.
- The sized lookup reads one more thing from `hal_lights` than its
  values: the loops' first trip, `h3.x < 0 ? 1 : 0` -- the search pad
  must stay a value that is never negative (it is Softness + SEARCH_PAD).
- `softmap.shadow_function` keeps its three-argument form (`i, meta, mb`)
  and still returns a whole, self-contained text for one lamp; `owner` is
  only passed by the assembler.
- tests/run_all.py: add `test_r254_shader_size` (under a minute).

## The independent check (added at the merge)

A second engineer re-checked the package before the release and every claim
held (66 simulator frames bitwise against the fork point on both value roads;
the sharing rule on a dozen cases chosen to break it). That check also ran the
passes on Blender's Vulkan backend over Mesa's software driver (lavapipe),
which this write-up says did not exist on the machine: the cold first draw of
a sized Area lamp 179.3 s -> 0.63 s, a sized Point lamp 0.61 s, eight Point
lamps at Samples 16 in 3.4 s, frames within one 8-bit code of the CPU device.
The release hardware named in README.md runs Blender's Vulkan backend on an
NVIDIA card; that vendor's compiler has not seen this text. The risks that
could not be proven here, and what would show each on hardware:

- the driver unrolls the loops despite their runtime start: the first F12
  with one sized Point lamp under Shadow Maps is slow; the console line
  `[Halcyon GPU] shade split: ... draw+read N ms ...; shader compile` shows
  both numbers (they should be well under a second);
- a fault in constant arrays indexed by a loop counter (new to this GPU
  road): a GPU frame differs from Device CPU only inside the penumbrae of
  sized lamps while hard shadows match. The fallback would be to carry the
  unit taps as texels of `hal_lights`;
- warm-frame speed: the taps are real loops now; compare the second F12's
  draw+read with 1.91.
