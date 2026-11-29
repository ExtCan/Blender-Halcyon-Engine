# R254 area-contour: a small or distant Area lamp on the GPU road

Work-package key `area-contour`, forked from f959f6d (claude-cloud after the
bake-speed and soft-search merges). Findings of the second review covered:
`gpu-parity-1` (medium, verdict MODIFIED) and `gpu-parity-2` (low,
CONFIRMED). The integrator owns CHANGELOG.md / README.md / the version
stamps; the fragment at the end is in their house voice. Both findings were
reproduced on the fork point first; every number below was measured on this
tree against it, same machine (4 shared cores, load average 5 to 8
throughout). The probes are in `<scratch>/wt/area-contour/` (`p_*.py`
headless, `vb_*.py` through real Blender) and their outputs in `out/` there.

**One thing to read first.** The package brief describes the fix as "the arc
from the chord without asin while the chord is short, and the far-field limit
when the face is small against its distance", with a constant riding a free
`hal_lights` channel. That is the FIRST reviewer's proposal. The verdict on
gpu-parity-1 is MODIFIED, and the verifier's corrected text replaces it with
a different fix, because the proposal leaves strips wrong (its far-field test
reads the longer side while the error follows the shorter: ELLIPSE 1 x 0.02
at 60 units 1.6%, RECTANGLE / ELLIPSE 4 x 0.02 at 200 units 1.8% / 4.5%) and
needs two new values a lamp. What is built here is the corrected text: the
EDGE FORM. It has **no far-field switch, takes no `hal_lights` channel and
changes no signature**; `LIGHT_TEXEL_STRIDE` is 16 as it was, texels 0-15 and
both tails are untouched. Where the acceptance list asks for "no step at
either switch-over", there is one switch in this form (series to acos, at an
arc of 23.6 degrees); it is swept below, and the whole range out to 2000
units is tabulated to show there is no second one.

## 1. gpu-parity-2: the simulator's asin was exact, so the suite's proof passed where a driver failed it

- **What the user saw.** Nothing directly: this is why the next item reached
  them. `tests/test_r254_ray_road.test_f_area_lamp_of_size_zero` said "the
  GLSL twin is within 1% of the CPU everywhere" for a Size 0 Area lamp, and
  real OpenGL then drew that lamp 8 codes off over a quarter of the frame.
- **What was wrong** (`shaders/builtins.asin` / `acos`, as the twin proofs use
  them). The simulator computes asin and acos with NumPy, correctly rounded. A
  GLSL driver does not: Mesa's GLSL front end (and the classic vendor formula
  it descends from, Abramowitz & Stegun 4.4.45) builds
  `asin(x) = sign(x) * (pi/2 - sqrt(1 - |x|) * P(|x|))` with a cubic P, and
  acos as pi/2 minus the same form with other coefficients, all in float32.
  The result is good to an ABSOLUTE 3.9e-4 (asin) / 1.6e-4 (acos), and near
  zero asin is the difference of two numbers close to pi/2, so its relative
  error grows as 1.2e-7 / x: 1e-3 at x = 1e-4, 1e-2 at x = 1e-5. Arithmetic
  that differences such results passes against NumPy and fails on the driver.
- **What it does now.** `tests/fakedevice.driver_trig()`, a context manager
  beside `installed_gl`, swaps `shaders.builtins.asin` and `acos` for
  `fakedevice.driver_asin` / `driver_acos` (those formulas, float32 step by
  step, Mesa's coefficients) and puts the exact ones back on exit, also when
  the block raises. A compiled program looks its builtins up when it runs, so
  a plan compiled before the block takes the swap too (pinned by a test). No
  hook in `shaders/builtins.py` was needed; that file is unchanged.
  `test_f_area_lamp_of_size_zero` now runs each of its twin checks twice,
  exact and under `driver_trig()`.
- **Is the formula what a driver computes?** Measured, not assumed:
  `vb_trig.py` draws asin(x) and acos(x) per fragment into an RGBA32F target
  in real Blender 5.2.2 on OpenGL (llvmpipe, Mesa 25.2.8), over the whole
  domain and down to x = 1e-5, and compares with `driver_asin` / `driver_acos`
  imported from this tree: max |driver - formula| 1.19e-7 (asin) and 2.38e-7
  (acos), a rounding step or two at pi/2, and the driver's own error against
  float64 is 3.90e-4 / 1.56e-4, the formula's (`out/vb_trig.log`). The
  user's card is an RTX 5060 Ti, which is not on this machine; its asin
  need not be Mesa's, but the fix below does not depend on which formula a
  driver uses (no asin or acos sees a small argument any more).
- **acos too, and the other sites.** The finding says the Stokes contour is
  the only emitted asin / acos whose result is differenced. Confirmed two
  ways. By reading every emitted site: `gpu/glsl_shading.py` (Oren-Nayar's
  two angles into sin * tan, the Toon bands, Blinn's and Ward's highlight
  angle, Strauss, the two 3ds Max models), `gpu/procedural.py` (two gradient
  shapes), `gpu/emit.py` (the Math node's own Arcsine / Arccosine, sphere and
  fisheye mappings), `gpu/material.py` (the fisheye sky, a point lamp
  cookie's latitude, POV's metallic Fresnel): each takes the value directly.
  And by measurement (`p_census.py`, `out/census.txt`): 26 frames (all 22
  master shading models on the rig, the cookie and area feature scenes, a
  point lamp with a cookie) simulated exact and under `driver_trig()`; each
  frame's shaders hold 48 to 60 `acos(` calls, 7 frames move at all, the
  largest by 0.13 codes (Toon, at its band edges), none has a pixel past
  6e-3. So the swap covers acos as well, and nothing else needed fixing.
- **Pictures that change.** None (test tooling).
- **Proof.** `p_testgap.py`: the suite's own function, in process. On the
  fork point's contour: 0 failing checks exact (SQUARE 0: 0.0021, DISK 0:
  0.0066), 4 failing under the driver's functions (SQUARE 0 / 1e-5 / 0.001:
  0.0354, DISK 0: 0.1004; RECTANGLE 1 x 0 passes at 0.0007) -- the verifier's
  numbers to the digit. On this tree: 0 and 0, worst 0.0001.
  `test_r254_area_contour.test_a_driver_precision_instrument` pins the
  instrument itself: the 3.9e-4 / 1.6e-4 absolute bands, the loss of relative
  precision for arguments of 3e-5 to 3e-4, bitwise use by a program compiled
  before the block, restoration after it and after an exception.

## 2. gpu-parity-1: a small or distant Area lamp is drawn wrong on the GPU device

- **What the user saw.** With Device = GPU, an Area lamp that is small
  against its distance -- Size 0 (Blender lets it be typed; it lights as its
  0.02 minimum) or a few centimetres across, anywhere from a few units away,
  or an ordinary small lamp far away -- lights the scene with grain:
  pixels up to 197 codes off on a floor the CPU device draws smooth. The
  sheet shows it:
  `<scratch>/wt/area-contour/out/area_contour_before_after.png`.
- **What was wrong** (`gpu/material.py: _area_function`). The Stokes contour
  sums, over the face's edges, the arc between the two corners times the
  normal's projection on the edge plane's normal. The emitted line took the
  arc as `2.0 * asin(clamp(0.5 * length(av_a - av_b), 0.0, 1.0))` and the
  plane normal as `cross(av_a, av_b)`, with `av_c = normalize(P - corner_c)`
  in float32. Seen from far away the corners' unit vectors agree in every
  digit but the last few, so the chord and the cross product are differences
  of nearly equal float32 numbers; and the terms, each of order side /
  distance, cancel to (side / distance)^2. Error against the CPU's float64
  contour: about 2.3e-8 (rectangle) to 6e-8 (round) x (distance / shortest
  side)^2 with a correctly rounded asin. A driver's asin then turns each
  small arc into noise by itself (item 1): about 1e-4 x distance / side on
  top. The arithmetic predates the round (the verifier's `v_old.py`: the
  old tree gives the same numbers for sides of 0.02 and more); what the
  round added was the 0.02 clamp with a claim that it bounds the error, and
  GPU passes that engage on more drivers.
- **What it does now.** No unit vector is ever subtracted from another. With
  `q = P - hp`, the corner offsets `o_c` (the texels or literals the function
  already had: `hax` / `hay` sums for a rectangle, the polygon's offsets for a
  round shape) and `u_c = q - o_c`:

      e          = o_b - o_a                      the exact edge vector
      u_a x u_b  = cross(e, u_a)                  (u_b = u_a - e)
      sin(arc)   = |u_a x u_b| / (|u_a| |u_b|)
      cos(arc)   = dot(u_a, u_b) / (|u_a| |u_b|)
      arc        = sin * (1 + s2 * (1/6 + s2 * (3/40 + ...)))   s2 = sin^2,
                   while sin < AREA_ARC_SERIES (0.4) and cos > 0
                 = acos(clamp(cos, -1, 1))                      otherwise
      fac       += arc * dot(-N, u_a x u_b) / |u_a x u_b|

  Everything after the loop (the front test, dist^2 / A, both sides, the
  Gamma pow) is the text it was. The series is asin's Taylor terms through
  x^13 (`AREA_ARC_POLY`), which is the arc to float32 rounding up to the
  switch (1.2e-7 of it; the verifier's four-term series switched at 0.5 is
  2.6e-5 off there and would leave a small step). No asin is emitted at
  all, and acos only sees arcs past 23.6 degrees.
- **Two departures from the verifier's text, both measured.**
  (a) One cross product an edge instead of two: the text had
  `cross(e, q) - cross(e, o_a)`; `cross(e, u_a)` is the same value in real
  arithmetic, `u_a` is already there for the lengths, and it is never the
  less exact (q - o_a rounds to an ulp of its own result when the point is
  near the corner). `p_variants.py` against an extended-precision truth: the
  acceptance grid 0.0406% of the peak for both; Size 0 at 100 units 0.082 /
  0.096 against 0.102 / 0.081 (square / disc); strips at 200 units 0.171 /
  0.128 against 0.154 / 0.141; 240 random lamps worst 0.41 against 0.26.
  Rounding luck either way. Both forms were run through real OpenGL: all
  twelve frames of the table within one code with each.
  (b) Six series terms and a switch at 0.4 instead of four and 0.5, for the
  step (section "No step at the switch").
- **What is left, honestly.** Float32 rounding of the edge terms: about
  2e-7 x distance / shortest side of the lamp's peak, linear where it was
  quadratic. Against the extended-precision truth (`p_far.py`,
  `out/far.txt`), % of the peak, lit patch:

  | lamp | distance / shortest side | CPU float64 | GPU before (exact / driver asin) | GPU now |
  |---|---|---|---|---|
  | SQUARE Size 0 at 6 | 300 | 0.0000 | 0.18 / 1.2 | 0.0043 |
  | SQUARE Size 0 at 40 | 2 000 | 0.0002 | 12 / 69 | 0.041 |
  | SQUARE Size 0 at 100 | 5 000 | 0.0042 | 71 / 378 | 0.10 |
  | SQUARE Size 0 at 300 | 15 000 | 0.072 | 640 / 2455 | 0.35 |
  | SQUARE Size 0 at 600 | 30 000 | 0.72 | unusable | 0.59 |
  | SQUARE Size 0 at 1000 | 50 000 | 2.5 | unusable | 0.99 |
  | DISK Size 0 at 40 | 2 000 | 0.0028 | 24 / 111 | 0.026 |
  | DISK Size 0 at 100 | 5 000 | 0.043 | 218 / 736 | 0.081 |
  | DISK Size 0 at 300 | 15 000 | 1.5 | unusable | 0.32 |
  | DISK Size 0 at 600 | 30 000 | 13 | unusable | 0.63 |
  | SQUARE 1 at 1000 | 1 000 | 0.0000 | 3.7 / 13 | 0.019 |
  | RECTANGLE 4 x 0.02 at 200 | 10 000 | 0.0001 | 1.5 / 15 | 0.15 |
  | RECTANGLE 4 x 0.02 at 2000 | 100 000 | 0.065 | 140 / 659 | 1.3 |

  The GPU road now reaches the 6e-3 bar at a ratio of about 30 000: a Size 0
  lamp 600 units away, a 1-unit lamp 30 000 units away. It is the same with
  either asin (the last two columns of `out/far.txt` are equal on every far
  row).
- **Found on the way, not fixed (not this package's file).** The table's
  third column: `core/lights.area_inp`, the CPU reference, has its own
  horizon. It takes acos of the dot of two float64 unit vectors, which loses
  1.1e-16 / arc^2, and its terms cancel the same way: about 3e-16 (square) to
  4e-15 (disc) x (distance / side)^3 of the peak. That is 3e-5 or less out to
  a ratio of 2 000, 0.004% to 0.04% at 5 000, and 1% at 13 000 (disc) to
  34 000 (square): a Size 0 disc 260 units away. Past a ratio of about
  10 000 (disc) to 30 000 (square) the CPU frame is the LESS exact of the
  two roads (DISK Size 0 at 600 units: CPU 13% off the truth, GPU 0.63%).
  The same edge form in float64 would remove it (the truth column of
  `p_far.py` is exactly that, in extended precision). Left alone because
  `core/lights.py`'s arithmetic is outside this package and every CPU
  picture would move in the last bits; the parity proofs above stay inside
  the range where the reference is good to 0.05%.
  **Since fixed (`area-cpu.md`).** `lights.area_stokes` is that edge form
  in float64: 5e-11 of the peak at a ratio of 100 000, the CPU the more
  exact road at every ratio, ordinary CPU frames bitwise where they were.
- **Pictures that change.** Every GPU-device frame with an Area lamp, and
  only those. A lamp that was drawn wrong (past the 6e-3 bar from a side
  / distance of roughly 1/300 for a disc and 1/500 for a square in the
  simulator, and from 1/100 to 1/150 with a driver's asin) now matches the
  CPU device. An ordinary lamp moves by rounding: tree against tree in
  the simulator (`p_neutral.py`, `out/neutral.txt`, frames scaled to a top of
  0.8) SQUARE 1 at 6 units, DISK 1.5 at 6, RECTANGLE 1 x 0.4 at 3, ELLIPSE
  2 x 0.7 at 5, SQUARE 4 at 2.5, DISK 6 at 2 and SQUARE 1 at 6 under Gamma 2:
  0.0000 to 0.0003 codes; SQUARE 0.5 at 10: 0.0015 codes; DISK 0.5 at 20
  (side / distance 1/40): 0.017 codes, which is the old contour's own error
  leaving. CPU-device frames do not change (`core/lights.py` differs in
  comment lines only; the sheet's CPU frames of the two trees are 0.00 codes
  apart). A frame without an Area lamp emits the same shader text, packs the
  same `hal_lights` row and simulates the same frame, bitwise, with shadows
  off, mapped and traced; with an Area lamp the `hal_lights` row is bitwise
  too and the shader text differs inside `hal_area_inp` only (the same
  probe).

### The acceptance grid: the twin against the CPU

`p_grid.py base|new` (`out/grid_base.txt`, `out/grid_new.txt`): the emitter's
own text through the repository's GLSL front end against
`core/lights.area_inp`, front and back sides. Three receiver sets a lamp --
lit (a floor patch and a wall), grazing (normals 80 to 89.9 degrees off the
lamp) and horizon (the receiver's horizon plane cuts THROUGH the lamp's face,
so part of it is below) -- all scaled by the lit set's peak. BI's contour is
not clipped at the horizon, it is the signed integral and `max(fac, 0)`
after it, on both roads; the edge form keeps that sum term for term, so
there is no clip to break and the horizon column shows it. Cells: worst of
the three sets, % of the lit peak, before -> after; bold = over the bar.

Exact asin / acos (the simulator as it was):

| lamp | 1 unit | 6 units | 20 units | 40 units |
|---|---|---|---|---|
| DISK Size 0 (0.02) | 0.017 -> 0.0006 | 0.49 -> 0.0033 | **6.3** -> 0.018 | **28** -> 0.035 |
| DISK 0.1 | 0.0005 -> 0.0001 | 0.022 -> 0.0009 | 0.27 -> 0.0031 | **1.1** -> 0.0070 |
| DISK 0.25 | 0.0001 -> 0.0000 | 0.0031 -> 0.0003 | 0.043 -> 0.0014 | 0.19 -> 0.0027 |
| DISK 1 | 0.0000 -> 0.0000 | 0.0002 -> 0.0001 | 0.0027 -> 0.0004 | 0.013 -> 0.0007 |
| SQUARE Size 0 (0.02) | 0.0066 -> 0.0008 | 0.18 -> 0.0043 | **2.5** -> 0.021 | **12** -> 0.045 |
| SQUARE 0.1 | 0.0003 -> 0.0002 | 0.0078 -> 0.0009 | 0.11 -> 0.0044 | 0.48 -> 0.0096 |
| SQUARE 0.25 | 0.0001 -> 0.0001 | 0.0013 -> 0.0004 | 0.015 -> 0.0020 | 0.085 -> 0.0048 |
| SQUARE 1 | 0.0000 -> 0.0000 | 0.0001 -> 0.0001 | 0.0011 -> 0.0004 | 0.0046 -> 0.0011 |
| RECTANGLE 0.1 x 0.04 | 0.0007 -> 0.0004 | 0.018 -> 0.0024 | 0.24 -> 0.0090 | **1.1** -> 0.018 |
| RECTANGLE 0.25 x 0.1 | 0.0001 -> 0.0001 | 0.0031 -> 0.0009 | 0.041 -> 0.0039 | 0.17 -> 0.0099 |
| RECTANGLE 1 x 0.4 | 0.0000 -> 0.0001 | 0.0002 -> 0.0003 | 0.0027 -> 0.0010 | 0.011 -> 0.0019 |
| ELLIPSE 0.1 x 0.04 | 0.0013 -> 0.0002 | 0.056 -> 0.0015 | **0.67** -> 0.0079 | **3.5** -> 0.019 |
| ELLIPSE 0.25 x 0.1 | 0.0003 -> 0.0001 | 0.0065 -> 0.0008 | 0.13 -> 0.0027 | 0.52 -> 0.0060 |
| ELLIPSE 1 x 0.4 | 0.0000 -> 0.0000 | 0.0005 -> 0.0002 | 0.0078 -> 0.0007 | 0.033 -> 0.0015 |

A driver's asin / acos (`fakedevice.driver_trig()`):

| lamp | 1 unit | 6 units | 20 units | 40 units |
|---|---|---|---|---|
| DISK Size 0 (0.02) | 0.13 -> 0.0006 | **4.1** -> 0.0033 | **29** -> 0.018 | **147** -> 0.035 |
| DISK 0.1 | 0.0057 -> 0.0001 | 0.17 -> 0.0009 | **2.8** -> 0.0031 | **8.9** -> 0.0070 |
| DISK 0.25 | 0.0056 -> 0.0000 | 0.028 -> 0.0003 | 0.49 -> 0.0014 | **2.3** -> 0.0027 |
| DISK 1 | 0.0069 -> 0.0000 | 0.0056 -> 0.0001 | 0.027 -> 0.0004 | 0.15 -> 0.0007 |
| SQUARE Size 0 (0.02) | 0.058 -> 0.0008 | **1.7** -> 0.0043 | **19** -> 0.021 | **91** -> 0.045 |
| SQUARE 0.1 | 0.0082 -> 0.0002 | 0.068 -> 0.0009 | **0.84** -> 0.0044 | **4.9** -> 0.0096 |
| SQUARE 0.25 | 0.0080 -> 0.0001 | 0.011 -> 0.0004 | 0.16 -> 0.0020 | **0.76** -> 0.0048 |
| SQUARE 1 | 0.037 -> 0.014 | 0.0069 -> 0.0001 | 0.010 -> 0.0004 | 0.051 -> 0.0011 |
| RECTANGLE 0.1 x 0.04 | 0.0081 -> 0.0004 | 0.15 -> 0.0024 | **2.4** -> 0.0090 | **9.0** -> 0.018 |
| RECTANGLE 0.25 x 0.1 | 0.0068 -> 0.0001 | 0.029 -> 0.0009 | 0.35 -> 0.0039 | **1.7** -> 0.0099 |
| RECTANGLE 1 x 0.4 | 0.025 -> 0.022 | 0.0075 -> 0.0003 | 0.027 -> 0.0010 | 0.12 -> 0.0019 |
| ELLIPSE 0.1 x 0.04 | 0.015 -> 0.0002 | 0.52 -> 0.0015 | **6.7** -> 0.0079 | **17** -> 0.019 |
| ELLIPSE 0.25 x 0.1 | 0.0046 -> 0.0001 | 0.073 -> 0.0008 | **1.1** -> 0.0027 | **5.0** -> 0.0060 |
| ELLIPSE 1 x 0.4 | 0.0074 -> 0.0000 | 0.0063 -> 0.0002 | 0.066 -> 0.0007 | 0.29 -> 0.0015 |

Size 0 and Size 0.02 are the same lamp (the clamp), and a Size 0 RECTANGLE /
ELLIPSE is the Size 0 SQUARE / DISK, so the grid's 80 rows hold 64 distinct
lamps; the tables print each once. Worst row: 28% -> 0.045% (exact), 147% ->
0.045% (driver). Rows at or over the 6e-3 bar, of the 80: 20 -> 0 (exact),
37 -> 0 (driver). Per receiver set, after: lit 0.041, grazing 0.045, horizon
0.037. The two rows that keep a visible driver figure (SQUARE 1 and
RECTANGLE 1 x 0.4 at 1 unit, 0.014% and 0.022%) are the near field, where
the edges subtend large arcs and the driver's acos is used; its 1.6e-4
replaces the asin's 3.9e-4 there, so those improve too.

Random lamps (`p_random.py`, `out/random.txt`): 240 lamps -- four shapes,
sides 0.005 to 10, 0.3 to 200 units away, any roll, Gamma 1 / 0.5 / 2 -- x
2080 receivers (the lit patch plus 400 random points with random normals
around the lamp: near field, behind it, back-facing). Worst % of the case's
peak: 23 (exact) / 229 (driver) -> 0.26 / 0.47; cases at or over 0.6%: 23 /
49 -> 0 / 0; no non-finite value. **What did not improve:** with the exact
asin, a sliver seen from the near field is a few times LESS exact than
before, though far under the bar -- the worst is ELLIPSE 4.43 x 0.02 at 0.9
units under Gamma 0.5, 0.004% -> 0.029% (acos of a cosine near 0.9 carries
about 3e-7 of the arc where the chord form carried 6e-8, and a sliver
cancels it up); with a driver's functions the same case goes 0.66% -> 0.47%.

### Whole frames through the plan (the texel road)

`tests/test_r254_area_contour.test_d_frames_through_the_plan`: the rig's
frame (floor, box, glossy ball, 96x72) on the CPU and through `plan_frame` +
`simulate`, the lamp's face riding `hal_lights`, the frame exposed to a top
of 0.8 so a difference reads in codes. max |GLSL - CPU| over covered pixels,
codes, exact / driver:

| lamp | before | now |
|---|---|---|
| SQUARE Size 0 at 6 | 0.21 / 1.38 | 0.00 / 0.00 |
| DISK Size 0 at 6 | 0.46 / 3.80 | 0.00 / 0.00 |
| SQUARE Size 0 at 20 | 3.44 / 19.6 | 0.02 / 0.02 |
| DISK Size 0 at 20 | 9.30 / 36.6 | 0.02 / 0.02 |
| SQUARE Size 0 at 40 | 17.4 / 76.2 | 0.05 / 0.05 |
| DISK Size 0 at 40 | 39.9 / 190 | 0.03 / 0.03 |
| DISK 0.1 at 40 | 2.00 / 8.35 | 0.01 / 0.01 |
| DISK 0.25 at 40 | 0.24 / 2.35 | 0.00 / 0.00 |
| RECTANGLE 1 x 0 at 60 | 0.91 / 4.18 | 0.07 / 0.07 |
| ELLIPSE 1 x 0 at 60 | 2.83 / 15.7 | 0.05 / 0.05 |
| SQUARE 1 at 6 | 0.00 / 0.01 | 0.00 / 0.00 |
| DISK 1.5 at 6 | 0.00 / 0.01 | 0.00 / 0.00 |
| RECTANGLE 1 x 0.4 at 3 | 0.00 / 0.04 | 0.00 / 0.02 |

(The "before" column is this tree's test with only `_area_function` taken
from the fork point: `out/frames_table.md`; the same swap under the whole
module is `p_old_fails.py`, `out/old_fails.txt`.)

### Real Blender, real OpenGL

`vb_area.py` through `run_bl.sh`: Blender 5.2.2 with a UI under xvfb, OpenGL
on Mesa llvmpipe, the add-on loaded from the fork point's tree and from this
one. One Area lamp, no shadow, F12 at 160x120 with Device = CPU and Device =
GPU; the verifier's scene and exposure search (the CPU frame's top is 0.68
to 0.80, nothing clips). GPU shading engaged on every GPU frame of both runs
(36 `shade split` lines each, no fallback line). max |GPU - CPU| in codes,
and pixels of 19 200 past 6e-3:

| lamp | 6 units | 20 units | 40 units |
|---|---|---|---|
| DISK Size 0, before | 8 codes, 4548 px | 51 codes, 9534 px | 197 codes, 10702 px |
| DISK Size 0, now | 1 code, 0 px | 1 code, 0 px | 1 code, 0 px |
| DISK 0.1, before | 1 code, 0 px | 4 codes, 1169 px | 12 codes, 5700 px |
| DISK 0.1, now | 1 code, 0 px | 1 code, 0 px | 1 code, 0 px |
| DISK 0.25, before | 1 code, 0 px | 1 code, 0 px | 3 codes, 222 px |
| DISK 0.25, now | 0 codes | 1 code, 0 px | 1 code, 0 px |
| SQUARE Size 0, before | 3 codes, 1055 px | 23 codes, 8626 px | 103 codes, 9297 px |
| SQUARE Size 0, now | 1 code, 0 px | 1 code, 0 px | 1 code, 0 px |

The "before" row is the verifier's table to the code. Both devices deliver
this F12 frame on the 8-bit grid, so one code is the smallest difference
that can show (a rounding flip at a code boundary): now 0 to 260 pixels of
19 200 sit one code apart (mean difference 0.000 to 0.014 codes), where
before the mean was up to 16.8 codes. The sheet for the user,
`<scratch>/wt/area-contour/out/area_contour_before_after.png`
(`make_sheet.py`), shows six of these: the CPU frame, the GPU frame before
and after, and |GPU - CPU| x16 before and after.

### No step at the switch

There is one branch: an edge's arc is the series while its sine is under 0.4
and its cosine positive, acos otherwise. `p_seam.py` (`out/seam.txt`) walks a
receiver away from a SQUARE of Size 1 along its axis in steps of 0.001 units;
the four edges change branch together at 2.343 units.

| distance | branch | GLSL / CPU - 1, exact | driver | dGLSL / dCPU - 1, exact | driver |
|---|---|---|---|---|---|
| 2.340 | acos | +5.4e-07 | -8.2e-06 | -2.9e-04 | -3.8e-04 |
| 2.341 | acos | +0.0e+00 | -9.2e-06 | +6.7e-04 | +1.2e-03 |
| 2.342 | acos | +1.5e-07 | -8.9e-06 | -1.9e-04 | -2.9e-04 |
| 2.343 | series | +7.7e-08 | +7.7e-08 | +9.6e-05 | -1.1e-02 |
| 2.344 | series | +3.9e-07 | +3.9e-07 | -3.8e-04 | -3.8e-04 |
| 2.345 | series | +2.3e-07 | +2.3e-07 | +1.9e-04 | +1.9e-04 |

With the exact functions the error and the derivative pass through the
switch inside their own rounding noise: step (mean of 8 samples after - 8
before) 8.8e-8 of the value, 0.00002 codes at a frame top of 0.8. With the
driver's acos there is a step of 8.8e-6 of the value, 0.0018 codes -- it is
the driver's own acos error on the acos side (which happens to pass through
zero near that arc for Mesa's formula; an acos good to 1.6e-4 anywhere bounds
the step at 4e-4 of one edge's term), and it shows as one sample of the
derivative, 1.1% of the slope over 0.001 units. Growing the lamp under a
still receiver crosses the same switch at Size 1.00 with a step of 8.7e-8
(exact) / 1.2e-6 (driver); a DISK's edges cross one after another beside its
rim with 3.1e-8 / 4.5e-7 (`test_e_no_step_at_the_switch`). There is no
second switch: section 3 of `out/seam.txt` tabulates 0.5 to 2000 units along
the axis for Size 1 and Size 0, and the error only drifts with distance /
side (Size 0: 1e-6 at 5 units, 2e-5 at 30 to 60, 4e-4 at 340, 5e-3 at
2000; on the axis the CPU's float64 contour stays at 1e-7 throughout, its
loss shows off the axis).

### Speed

`vb_perf.py` / `run_perf.sh`: real Blender on llvmpipe, 800x600, three DISK
lamps and a SQUARE, Device = GPU, the add-on's own `draw+read` time a
frame, six warm frames a launch, the trees in turn (never two at once).
Other engineers' jobs share the four cores, so two runs are quoted and
neither resolves a difference:

- run 1 (load average 6.1 to 6.7; fork point, the two-cross form, this
  tree; three rounds): best warm frame 74.6 / 74.1 / 71.2 ms, medians 90 /
  97 / 106 ms, the last pulled up by one slow round (115 to 157 ms where
  the same tree's other two rounds ran 71 to 124);
- run 2 (load 5.1 rising to 7.8; fork point against this tree, four
  rounds): a round's median 219 / 218, 240 / 261, 245 / 221, 190 / 148 ms.

No sign of a slowdown, and nothing finer can be said from this machine. The
emitted text holds one length a corner and a cross, a length, two dots, two
divides and a six-term polynomial an edge, against a normalize a corner and
a cross, two lengths and a dot an edge before; acos replaces asin one for
one. The first draw of a new shader text, once a machine (Mesa keeps the
compiled code on disk): 436 ms before, 540 ms now, one sample each at load
6.5. Not measured: the user's card.

## 3. The claims

- `core/lights.py`, the comment at `AREA_MIN_SIDE` (comment lines only): it
  said "at 0.02 the GPU twin is within 0.3% of the CPU". It now says what the
  clamp bounds (the face) and what it does not (the float32 error of a
  contour, which follows distance / side), with the old twin's numbers (0.2%
  to 0.5% in the simulator at 6 units only, 12% to 28% at 40, 1.7% to 4.1%
  at 6 units with a driver's asin and 3 / 8 codes on real OpenGL) and the new
  ones (0.004% at 6 units, 0.04% at 40, either asin).
- `docs-dev/r254/ray-road.md` section 6 gains a "Correction" entry: its GLSL
  figures were simulator figures at 6 units; the real-driver numbers; that
  the CPU half stands; where the GPU half is now proven.
- `gpu/material._area_function`'s docstring paragraph on 2 * asin(|a - b| /
  2) is rewritten for the edge form.

## Tests

`tests/test_r254_area_contour.py` (new; 7 tests, 74 checks, 22 s; the
integrator registers it in `tests/run_all.py`):

- `test_a_driver_precision_instrument` -- item 1.
- `test_b_contour_grid` -- the 80-row grid x three receiver sets x both
  precisions: every row under 6e-3, the worst under 0.1%.
- `test_c_distant_lamps_and_strips` -- Size 0 at 100 units, strips at 60 and
  200, under 0.3%; the residual's law (under 4e-7 of the peak a unit of
  distance / shortest side; measured 2.1e-7); Gamma 0.5 and 2.
- `test_d_frames_through_the_plan` -- thirteen frames x both precisions,
  under half a code.
- `test_e_no_step_at_the_switch` -- the series' accuracy, the emitted
  polynomial, the three sweeps.
- `test_f_degenerate_receivers` -- on a corner, on an edge, at the face's
  centre, in its plane, behind it, a hair in front, ten thousand units away:
  finite under both precisions; behind the lamp exactly 0.
- `test_g_neutrality` -- no asin and no normalize in the emitted function,
  one guarded acos an edge; nothing of the contour in a frame without an
  Area lamp; the row is still sixteen texels.

On the fork point's contour (this tree's tests, simulator and instrument;
only `_area_function` swapped back) 33 of the 74 checks fail.

Changed pin, one: `tests/test_r254_ray_road.py`
`test_f_area_lamp_of_size_zero`. Old: one check a case, `'{label}: the GLSL
twin is within 1% of the CPU everywhere'`, with the simulator's exact asin.
New: the same check, then again as `'... with a driver's asin / acos'`
inside `fakedevice.driver_trig()` (and the plan check gains the same suffix).
Why: gpu-parity-2. On the fork point's contour four of the five new checks
fail (0.0354 x 3, 0.1004). Nothing was removed.

Run green on this tree: `test_r254_area_contour`, `test_r254_ray_road`,
`test_r254_native`, `test_r254_map_soft`, `test_r254_integration`,
`test_r253_light_options`, `test_r254_map_gpu` (216 + 222 + 168 + 26 + 195
+ 146 checks, none failing), `test_render.test_area_form_factor` and
`test_area_lamp_shapes`; the strict GLSL gate ("every shader compiles under
strict GLSL 4.30 (561 distinct texts)", its scenes include rectangle and
disc Area lamps). The full suite was not run (the integrator's).

## For the integrator

- Files: `gpu/material.py` (`_area_function`, the two constants
  `AREA_ARC_SERIES` / `AREA_ARC_POLY` above it), `tests/fakedevice.py`
  (appended block: `driver_asin`, `driver_acos`, `driver_trig`),
  `tests/test_r254_ray_road.py` (two imports, the twin check of test_f in a
  two-pass loop), `tests/test_r254_area_contour.py` (new), `core/lights.py`
  (comment at `AREA_MIN_SIDE`), `docs-dev/r254/ray-road.md` (section 6),
  this file.
- Not touched: `gpu/softmap.py`, `gpu/material._shadow_function`,
  `core/lights.py`'s arithmetic, `shaders/builtins.py`, the `hal_lights`
  layout, any signature. The other engineer's rewrite of the mapped lookup
  meets this package only if it moves lines near `_area_function`.
- `tests/run_all.py` needs the new module registered.
- Emitted names new in a frame with an Area lamp, all local to
  `hal_area_inp{i}`: `ao{c}`, `au{c}`, `al{c}`, `aq`, `ae`, `aw`, `asn`,
  `acs`, `as2`, `aang`; gone: `av{c}`.

## CHANGELOG fragment

### A small or distant Area lamp on the GPU device (R254)

- **What was reported.** "Fix the lights so that changing the size of the
  lights actually works", on a machine whose render device is the GPU. The
  second review of the round's lighting found that an Area lamp turned down
  to a small Size -- or any small lamp far from what it lights -- was drawn
  with grain on the GPU device: a Size 0 disc 8 codes off the CPU device's
  frame at 6 units, 51 at 20, 197 at 40, measured through the add-on on real
  OpenGL.
- **What was wrong.** `gpu/material._area_function` took each arc of the
  lamp's outline as `2 * asin` of half the distance between two normalised
  float32 corner vectors. Far from a small face those vectors agree in all
  but their last digits and the outline's terms cancel to (side /
  distance)^2, so the error grew as (distance / side)^2; and a GLSL driver
  computes asin as pi/2 minus a polynomial, good to an absolute 4e-4, which
  is no precision at all for an arc of 1e-4. The 0.02 minimum side of this
  round was said to bound the error; it bounds the face, and held in the
  simulator at 6 units only.
- **What it does now.** Each edge is taken from the exact edge vector
  between two corner offsets: the cross product for the edge plane and the
  arc's sine, the dot product for its cosine, the arc from asin's own series
  while the sine is under 0.4 and from acos past it. No asin of a small
  number is left for a driver to round. Against the CPU device's frame, over
  disc, square, rectangle and ellipse at Size 0 to 1 from 1 to 40 units,
  lit, at grazing angles and with the lamp across the receiver's horizon:
  worst 0.045% of the lamp's peak (was 28%, and 147% with a driver's asin).
  On real OpenGL (Blender 5.2.2, Mesa llvmpipe) a Size 0 disc, a Size 0
  square and discs of 0.1 and 0.25 at 6, 20 and 40 units are all within one
  code of the CPU device, where they were up to 197 off. No new texel, no
  signature change; an ordinary Area lamp moves by under 0.002 codes, a
  frame without an Area lamp is the same shader text and the same picture
  bitwise, and CPU-device frames do not move.
- **The limit that remains.** Float32 rounding, about 2e-7 x distance /
  shortest side of the lamp's peak: 0.1% for a Size 0 lamp 100 units away,
  the 6e-3 bar at about 600 units.
- **The simulator learned a driver's asin and acos.**
  `tests/fakedevice.driver_trig()` runs any twin proof with the formulas a
  GLSL driver computes (measured equal to llvmpipe's to 2.4e-7). The Size 0
  proof of `tests/test_r254_ray_road.py` passed with NumPy's exact asin and
  fails by 3.5% to 10% under it on the old contour; it now runs under both.
  Every other emitted asin / acos takes its value directly: 26 frames moved
  by at most 0.13 codes under the driver's functions.
- **Corrected.** The comment at `core/lights.AREA_MIN_SIDE` and section 6 of
  `docs-dev/r254/ray-road.md` no longer say the clamp keeps the GPU twin
  within 0.3%.
- **Files.** `gpu/material.py` (`_area_function`), `tests/fakedevice.py`
  (`driver_trig`), `tests/test_r254_area_contour.py` (new),
  `tests/test_r254_ray_road.py` (test_f under both precisions),
  `core/lights.py` (a comment), `docs-dev/r254/ray-road.md`,
  `docs-dev/r254/area-contour.md`.
