# R254 area-cpu: a small or distant Area lamp on the CPU road

Work-package key `area-cpu`, forked from 2eeb421 (claude-cloud after the
area-contour merge). It closes the item `area-contour.md` left under "Found
on the way, not fixed": the CPU road's Area form factor, the reference the
GPU twin is proven against, lost precision when the lamp's face is tiny
against its distance. The integrator owns CHANGELOG.md / README.md / the
version stamps and `tests/run_all.py`; the fragment at the end is in their
house voice. Every number below was measured on this tree against the fork
point, same machine (4 shared cores). The probes are in `<scratch>/probes/`
(`variants.py`, `far.py`, `neutral.py`, `grain.py`, `mutants.py`,
`speed.py`; all headless) and their outputs in `<scratch>/out/`.

**Not verified here:** real Blender. This container has no Blender binary.
The change is NumPy arithmetic inside `core/lights.py`, reached by the same
`render.render` the add-on calls, and the GPU side is untouched text; but
no F12 was pressed.

## 1. What was wrong

- **What the user saw.** With Device = CPU, an Area lamp that is very small
  against its distance lit the scene with grain. A Size 0 disc (Blender lets
  it be typed; it lights as its 0.02 minimum) 600 units away, the rig's
  frame exposed to a top of 0.8 (`grain.py`): a pixel 2.8 codes off on
  average and up to 17, neighbouring pixels 5.0 codes apart where the same
  frame under a clean lamp has 1.2. At 300 units: 0.34 codes on average, 1.6
  at most. Nearer than a ratio of a few thousand nothing was visible -- but
  past it the CPU frame, the reference of every twin proof, was the less
  exact of the two roads.
- **What was wrong** (`core/lights.py: area_inp`). The Stokes contour was
  BI's `area_lamp_energy`, verbatim, in float64: the vectors from the
  receiver to the face's corners normalised, each edge's arc taken as
  `np.arccos(dot(a, b))` and its plane normal as the normalised
  `cross(a, b)`, `arc * dot(-N, normal)` summed over the edges. The acos of
  a near-1 dot sheds about 1.1e-16 / arc^2 of the arc, and the contour's
  terms -- each of order side / distance -- cancel to (side / distance)^2.
  Against the same sum in extended precision, as a share of a lit patch's
  peak: 3e-16 (square) to 4e-15 (disc) x (distance / shortest side)^3.
  Re-measured here (`far.py`, the area-contour patch of 1680 receivers,
  np.longdouble): 1.9e-6 / 2.9e-5 (square / disc) at a ratio of 2 000,
  0.003% / 0.05% at 5 000, 1.1% for a Size 0 disc 260 units away (13 000),
  0.7% / 11% at 30 000, 28% / 370% at 100 000. (`area-contour.md` has 13%
  for the disc at 600 units from its own probe; this patch gives 11%, and
  8.8% on the every-seventh-receiver subset the suite uses.) BI ran this in
  doubles because of that acos; doubles only moved the horizon out.
- **Why it mattered now.** `gpu/material._area_function` was rebuilt in the
  area-contour package to take each edge from the exact edge vector; its
  float32 error is about 2e-7 x distance / shortest side, linear. On this
  patch the two curves cross at a ratio of about 7 000 (disc) and 27 000
  (square); `area-contour.md` put it at roughly 10 000 and 30 000.

## 2. What it does now

`core/lights.area_stokes(light, P, N)` (new, public: the contour sum itself,
float64, before dist^2 / A, the front test and Gamma) holds the same edge
form the twin has, in float64. With `q = P - pos`, the corner offsets
`o_c = corner_c - pos` (`area_corners`, as before) and `u_c = q - o_c`:

    e    = o_b - o_a                         the exact edge vector
    cr   = cross(e, u_a)                     = u_a x u_b  (u_b = u_a - e)
    arc  = atan2(|cr|, dot(u_a, u_b))
    fac += arc * dot(-N, cr) / |cr|

`area_inp` calls it and then runs the text it always ran: `dist^2 / A`,
the front test (`dot(P - pos, direction) >= 0`), both sides from the sign
of one sum, the Gamma pow, the float32 cast. No unit vector is subtracted
from another and no acos sees a near-1 argument, so every term is good to
a few ulps of itself and what is left is the rounding of the sum.

It is BI's sum, term for term -- the same polygon (`area_corners`' float64
corners; `corner - pos` is exact wherever the position dwarfs the face, by
Sterbenz), the same edges in the same order, the same `vn = -N` -- reached
by a different arithmetic. "Verbatim" is no longer the word for the CPU
contour, and the docstrings say so (section 5). The C's arithmetic is kept,
verbatim, as `tests/test_r254_area_cpu._c_stokes`: it is what "the same
sum" means, and what the new form is held equal to wherever the old one is
good.

### The forms that were evaluated

`variants.py`: six float64 contours against the extended-precision sum
(np.longdouble; lit patch of 1680 receivers; share of the lit peak, worst
receiver).

| lamp | ratio | the C's arithmetic | **q, offsets, atan2** | asin / acos split | absolute corners | two crosses | offsets without pos |
|---|---|---|---|---|---|---|---|
| SQUARE 1 at 6 | 6 | 4.5e-14 | **9.6e-16** | 1.2e-15 | 9.6e-16 | 9.0e-16 | 1.3e-15 |
| SQUARE Size 0 at 600 | 30 000 | 7.2e-03 | **9.2e-12** | 1.2e-11 | 9.2e-12 | 1.1e-11 | 1.0e-11 |
| SQUARE Size 0 at 2000 | 100 000 | 2.8e-01 | **3.3e-11** | 4.0e-11 | 3.3e-11 | 3.1e-11 | 3.0e-11 |
| DISK Size 0 at 600 | 30 000 | 1.1e-01 | **8.6e-12** | 9.1e-12 | 8.6e-12 | 9.4e-12 | 9.4e-12 |
| DISK Size 0 at 2000 | 100 000 | 3.7e+00 | **2.8e-11** | 4.0e-11 | 2.8e-11 | 3.2e-11 | 2.9e-11 |
| SQUARE 1 at 100 000 | 100 000 | 2.6e-01 | **4.9e-11** | 4.4e-11 | 4.9e-11 | 4.0e-11 | 4.4e-11 |
| RECTANGLE 1 x 0.4 at 100 000 | 250 000 | 1.2e+00 | **7.9e-11** | 7.3e-11 | 7.9e-11 | 8.3e-11 | 1.1e-10 |
| ELLIPSE 1 x 0.4 at 100 000 | 250 000 | 1.7e+01 | **5.1e-11** | 6.1e-11 | 5.1e-11 | 5.5e-11 | 5.7e-11 |

- *q, offsets, atan2* is the form of the brief and the one built.
- *asin / acos split*: the twin's branch (asin of the sine under 0.4, acos
  past it) with NumPy's own asin. No more exact, and it has a switch.
- *absolute corners*: `u_c = P - corner_c`, `e = corner_b - corner_a`, no
  position at all. The same numbers to the printed digit (the subtractions
  are exact either way).
- *two crosses*: `cross(e, q) - cross(e, o_a)`, the second reviewer's text
  for the twin.
- *offsets without pos*: the half-axes summed directly, never through an
  absolute corner. A slightly different polygon (by an ulp of the
  position), measured against its own truth.

All five edge forms are the same to rounding luck; none is ever worse than
1.1e-10 where the C's arithmetic is a quarter of the peak to seventeen
peaks off. Chosen: the brief's form, because it is the twin's construction
line for line (`aq`, `ao{c}`, `au{c}`, `ae`, `cross(ae, au{a})`), with
atan2 where the twin has a series and acos: float64 has an atan2 that is
good at every angle, so the CPU needs no switch, no series constant and no
clamp on a cosine. The polygon is the one `area_corners` always described,
so the truth of the sum did not move with the fix.

### What is left, honestly

Rounding of the terms: 3e-16 to 5e-16 x distance / shortest side of the
lamp's peak, linear where the C's arithmetic was cubic. `far.py`: the whole
1680-receiver patch against np.longdouble; the last column is the emitted
GLSL through the repository's front end against the same truth.

| lamp | distance / shortest side | CPU before | CPU now | GLSL twin (exact / driver asin) |
|---|---|---|---|---|
| SQUARE Size 0 at 6 | 300 | 3.7e-07% | 4.9e-14 | 0.0043% / 0.0043% |
| SQUARE Size 0 at 40 | 2 000 | 0.00019% | 6.2e-13 | 0.041% / 0.041% |
| SQUARE Size 0 at 100 | 5 000 | 0.0027% | 2.0e-12 | 0.10% / 0.10% |
| SQUARE Size 0 at 300 | 15 000 | 0.10% | 4.6e-12 | 0.35% / 0.35% |
| SQUARE Size 0 at 600 | 30 000 | 0.72% | 9.2e-12 | 0.59% / 0.59% |
| SQUARE Size 0 at 1000 | 50 000 | 2.6% | 1.7e-11 | 0.99% / 0.99% |
| SQUARE Size 0 at 2000 | 100 000 | 28% | 3.3e-11 | 1.6% / 1.6% |
| DISK Size 0 at 40 | 2 000 | 0.0029% | 5.2e-13 | 0.026% / 0.026% |
| DISK Size 0 at 100 | 5 000 | 0.050% | 1.4e-12 | 0.081% / 0.081% |
| DISK Size 0 at 260 | 13 000 | 1.1% | 4.9e-12 | 0.33% / 0.33% |
| DISK Size 0 at 600 | 30 000 | 11% | 8.6e-12 | 0.63% / 0.63% |
| DISK Size 0 at 1000 | 50 000 | 42% | 1.6e-11 | 0.80% / 0.80% |
| DISK Size 0 at 2000 | 100 000 | 370% | 2.8e-11 | 1.9% / 1.9% |
| RECTANGLE 0.05 x 0.02 at 2000 | 100 000 | 5.0% | 2.8e-11 | 1.5% / 1.5% |
| ELLIPSE 0.05 x 0.02 at 2000 | 100 000 | 81% | 2.5e-11 | 1.5% / 1.5% |
| SQUARE 1 at 6 | 6 | 4.5e-12% | 9.6e-16 | 0.00009% / 0.00009% |
| SQUARE 1 at 1000 | 1 000 | 0.000023% | 2.8e-13 | 0.019% / 0.019% |
| SQUARE 1 at 100 000 | 100 000 | 26% | 4.9e-11 | 2.2% / 2.2% |
| DISK 1 at 100 000 | 100 000 | 430% | 3.0e-11 | 2.0% / 2.0% |
| RECTANGLE 1 x 0.4 at 40 000 | 100 000 | 6.2% | 2.3e-11 | 1.6% / 1.6% |
| ELLIPSE 1 x 0.4 at 40 000 | 100 000 | 140% | 2.2e-11 | 1.4% / 1.4% |
| RECTANGLE 4 x 0.02 at 200 | 10 000 | 0.000077% | 2.7e-12 | 0.15% / 0.15% |
| RECTANGLE 4 x 0.02 at 2000 | 100 000 | 0.061% | 2.4e-11 | 1.3% / 1.3% |
| ELLIPSE 4 x 0.02 at 2000 | 100 000 | 0.027% | 2.5e-11 | 1.2% / 1.2% |

("CPU before" and the twin's columns are percentages; "CPU now" is a plain
share of the peak, since as a percentage it would print as zero.) The
done bar -- within 1e-9 of the extended-precision sum out to a ratio of
100 000 for the four shapes -- is met with a factor of twenty to spare:
worst 4.9e-11. The twin's columns reproduce `area-contour.md`'s "GPU now"
to the digit, and the CPU is now the more exact road at every ratio, by
eight orders of magnitude at the far end. Two things the table shows that
the cube law does not: a strip's old error was far smaller than its
shortest side suggests (0.06% at a ratio of 100 000: its long edges
subtend large arcs), and a 0.05 x 0.02 rectangle sat between the square
and the strip.

What it does not fix, because it is not arithmetic: the receivers are
float32 points and the lamp's corners sit on an ulp of the lamp's position
(1e-16 x |position|; a relative 1e-11 of the face at a ratio of 100 000).
Both are the same inputs the truth is given. And a receiver exactly ON an
edge of the face (a lamp flush with a mesh) is a singular point of the
contour itself -- its limit depends on the side it is approached from --
where this arithmetic, like the C's, returns a finite and arbitrary value;
on a corner the two edges that meet there drop out exactly, as before.

With the 0.02 clamp lifted in a probe, a face of 1e-6 at 6 units (a ratio
of six million) is drawn to 7e-10 of its peak, where the C's arithmetic is
six hundred thousand peaks off. The clamp is not lifted: `A` still divides,
the float32 twin's error at a given distance still grows as the face
shrinks, and both roads must light one face.

## 3. Pictures that change

Every CPU-device frame with an Area lamp may move in its last bits, and
only those; a frame without an Area lamp never reaches the changed lines.

- **Ordinary lamps: rounding, and mostly not even that.** Tree against
  tree (`neutral.py`, fork point's `area_inp` and frames against this
  tree's). `area_inp`'s float32 values over lit, grazing and horizon
  receivers, both sides, 8160 values a lamp: SQUARE 1 at 6 units,
  RECTANGLE 1 x 0.4 at 3, ELLIPSE 2 x 0.7 at 5, SQUARE 4 at 2.5, DISK 6 at
  2, SQUARE 1 at 6 under Gamma 2 and under Gamma 0.5: **bitwise equal**;
  DISK 1.5 at 6: 1 value moves, by one float32 step (6.4e-10 of the peak);
  SQUARE 0.5 at 10: 8 values, 1.1e-11 of the peak. Whole 96x72 CPU frames
  of the same lamps (27 648 float32 values each), and the demo scene under
  a 2 x 1 square and ellipse panel with and without traced soft shadows
  (thirteen frames): twelve bitwise equal, three values one float32 step
  apart in the thirteenth (Gamma 2). In codes at a frame top of 0.8:
  0.000000.
- **Small or distant lamps: by what the C's arithmetic was off by.**
  Frames, codes at a top of 0.8: DISK 0.5 at 20 units 0.00001, DISK 0.1 at
  6 0.00001, Size 0 at 6 units 0.00001, Size 0 at 20 0.00004 (square) /
  0.0004 (disc), Size 0 at 40 0.0002 / 0.004, strips 1 x 0 at 60 0.00003,
  Size 0 at 100 0.003 / 0.06. Nothing a user could have seen moves. Then
  the old horizon: DISK Size 0 at 300 units 1.6 codes, at 600 units 16.8
  codes -- that is the grain leaving. The suite shows which side was wrong:
  the Size 0 disc at 600 units now draws the 1-unit disc's frame (the far
  field does not depend on the size) within 0.0002 codes, where the C's
  arithmetic drew it 16.9 codes off.
- **Other readers of `area_inp`.** The Ground Plane (`core/render.py`) and
  the Light Limit's ranking (`lights.limit_strength`'s Area branch) read the
  same function and move by the same last bits. The ranking is a
  selection: two lamps whose weights tie to 1e-7 could in principle swap.
  None of the suite's Light Limit checks moved.
- **The GPU road.** No emitted text, texel or signature changed
  (`gpu/material.py` is not in the diff). What changes is what it is
  compared WITH: past the old horizon the twin's distance from the CPU is
  now the twin's own float32 rounding (DISK Size 0 at 600 units: 0.63% of
  the peak, was 10% and it was the CPU).
- **Speed.** `speed.py`, best of 7 on 200 000 receivers with the suite
  running beside it (load 2.5): SQUARE 122 ms before, 85 ms now; DISK 462
  ms before, 321 ms now -- 0.7x. On a 4096-receiver batch 1.74 / 1.24 ms
  and 6.94 / 5.03 ms. One normalise a corner and one an edge are gone; an
  atan2 replaces an acos.

## 4. The pins

No assertion had to change. Checked on the fork point and on this tree,
same machine:

| module | checks, fork point | checks, this tree |
|---|---|---|
| `tests/test_r254_area_contour.py` | 74 ok | 74 ok |
| `tests/test_r254_ray_road.py` (test_e, test_f among them) | 216 ok | 216 ok |
| `tests/test_r254_native.py` | 222 ok | 222 ok |
| `tests/test_r254_integration.py` | 29 ok | 29 ok |
| `tests/test_r253_light_options.py` | 195 ok | 195 ok |
| `tests/test_r254_lights_core.py` | 118 ok | 118 ok |
| `tests/test_r254_map_soft.py` | 168 ok | 168 ok |
| `tests/test_r254_map_gpu.py` | 146 ok | 146 ok |
| `test_render.test_area_form_factor`, `test_area_lamp_shapes` | 26 ok | 26 ok |

- `test_area_form_factor`: `abs(inp - 76.5325) < 1e-2` (the compiled C)
  prints 76.5322 on both trees -- the same float32. `== 0.0` behind the
  lamp's plane and for the edge-on panel still hold exactly (an in-plane
  receiver's cross products keep an exact zero where the normal has its
  one, in either arithmetic); `np.allclose(bk, f2) and bk[0] == 0.0` and
  the bitwise Toon check hold. Every printed figure of the two tests is
  the same on both trees.
- `test_r254_area_contour.py` compares the emitted GLSL with `area_inp`
  under exact and driver-precision asin / acos: all 74 checks pass on both
  trees, and of its printed figures three move, in the last digit, each
  printed under both precisions (six lines: the residual's law 2.06e-07 ->
  2.05e-07; the DISK Size 0 frames at 20 and 40 units 0.000062 -> 0.000061
  and 0.000127 -> 0.000126). The other modules' logs are identical line
  for line, timings aside.
- The full suite on both trees: see "Tests".

## 5. The claims

- `core/lights.py`, the comment at `AREA_MIN_SIDE` (comment lines only): it
  pointed at `area-contour.md` for "this float64 contour's own, much
  farther horizon". It now carries a "Correction" paragraph: the horizon
  (the cube law, 1% at 13 000 to 34 000, a tenth of the peak for a Size 0
  disc at 600 units), that `area_stokes` takes each arc from the exact
  edge vector too, the new law, and why the clamp stays although the
  float64 contour no longer needs it for its own precision. Its first
  paragraph, which described the contour in the present tense ("sums the
  arc angles between unit vectors"), is put in the past.
- `core/lights.area_inp`'s docstring: "shadeoutput.c area_lamp_energy,
  verbatim" and "The rectangle shapes run BI's four corners bitwise" are
  no longer true of the arithmetic and are reworded (the C's sum, each
  term from the exact edge vector; BI's four corners in its order).
- `tests/test_render.py`, docstrings only: `test_area_form_factor`'s
  "BI's area lamp energy, verbatim" gains a sentence on the R254
  arithmetic; `test_area_lamp_shapes`' "the rectangle shapes are bitwise
  the compiled-C road" becomes "still the compiled C's number", which is
  what its check (`abs(sq - 76.5325) < 1e-2`) holds. No assertion in that
  file is touched.
- `docs-dev/r254/area-contour.md`, "Found on the way, not fixed": a
  "Since fixed" sentence pointing here.

## Tests

`tests/test_r254_area_cpu.py` (new; 7 tests, 68 checks, 5 s; the
integrator registers it in `tests/run_all.py`):

- `test_a_the_instrument` -- the reference: the same sum (the same
  polygon, receivers and terms) in Python's `decimal` at fifty digits, with
  its own atan (halving, then the series) pinned against pi to 48 digits
  and `math.atan`. `decimal` and not np.longdouble because np.longdouble
  is a plain double on Windows and on Apple silicon, where a longdouble
  "truth" would pass anything; where it IS wider (x86 Linux, this
  machine) the module also runs the whole 1680-receiver patch through it
  and holds the two instruments together (1.3e-14 of the peak at a ratio
  of 100 000).
- `test_b_contour_to_100000` -- the done bar: four shapes at a shortest
  side of 0.02 from 6 to 2000 units, ordinary lamps and strips at a ratio
  of 100 000, grazing normals and a horizon through the face: within 1e-9
  of the lit peak (worst 4.9e-11); `area_inp` itself is the truth's energy
  to one float32 step; the C's arithmetic is 4% to 373% off at 2000 units.
- `test_c_the_law` -- under 2e-15 of the peak a unit of distance /
  shortest side (measured 3.1e-16); the C's arithmetic followed the cube
  (error / ratio^3 within a factor of 4 a shape from 2000 to 30 000:
  SQUARE 1.5e-16 to 2.4e-16, DISK 3.2e-15 to 4.0e-15); a Size 0 disc at
  260 and 600 units; the face with its clamp lifted.
- `test_d_ordinary_lamps_are_todays` -- nine ordinary lamps' energies and
  seven whole CPU frames against the C's arithmetic put back under
  `area_inp`: no value more than one float32 step away, fewer than one in
  a thousand moved (9 of 73 440 and 3 of 193 536); a Size 0 disc at 40
  units moves 0.004 codes; at 600 units it draws the 1-unit disc's frame.
- `test_e_the_twin_past_the_old_horizon` -- the emitted GLSL against the
  CPU from a ratio of 15 000 to 100 000 under both precisions: the twin's
  float32 law (under 4e-7 a unit of ratio; measured 2.3e-7) holds all the
  way; a Size 0 disc at 600 units 0.63% apart where the C's arithmetic
  held the roads 10% apart; the area-contour grid's 40-unit column moves
  by 0.0007% of the peak.
- `test_f_degenerate_receivers` -- on a corner (the two edges that meet
  there drop out, as when the C normalised a zero vector), at the face's
  centre (|sum| = 2 pi |N . normal|), in the plane beside it (0), behind
  it (exactly 0), just inside an edge (an arc near a half turn), ten
  thousand units away: finite, and the decimal sum's. The edge-on panel
  of `test_render` is exactly 0.
- `test_g_what_did_not_move` -- the compiled C's 0.122452 and the 76.5322
  float32; `area_inp` is bitwise the tail applied to `area_stokes`, the
  back side is bitwise the front through the flipped normal, Gamma 0.5 and
  2; the polygon and the clamp.

Does it bite? `mutants.py`: with the C's arithmetic under `area_inp` (the
fork point's behaviour) 17 of the 68 checks fail. Fifteen mutations of
`area_stokes`' own source -- the cross of the two corner vectors instead of
the exact edge, acos or asin for the arc, atan2's arguments swapped, a
wrong dot, the normal not flipped, the edge backwards, a corner's sign, the
closing edge dropped, float32 offsets, float32 q, no guard on a zero cross,
the wrong normalisation, a term 1e-8 too large, an edge counted twice --
are all caught (7 to 41 failing checks each).

The full suite (`python3 -m halcyon.tests.run_all`, which does not run the
new module until it is registered), fork point against this tree, the two
runs side by side on this machine (2121 s each): **14 141 checks pass and
32 fail on both trees, the same 32 lines.** Every one of the 32 is a "the
1.89.0 zip is beside the package" check: the previous release's zip, which
the identity pins load, is not in this container. The two logs were then
compared line for line. Timings, thread ids and the print order of Python
sets aside, the only figures that differ anywhere in the suite are the
three of `test_r254_area_contour.py` listed under "The pins". No frame
digest, no Light Limit check and no other module's printed value moved.

## For the integrator

- Files: `core/lights.py` (`area_stokes` new, `area_inp` calls it; the
  comment at `AREA_MIN_SIDE`), `tests/test_r254_area_cpu.py` (new),
  `tests/test_render.py` (two docstrings), `docs-dev/r254/area-contour.md`
  (one sentence), this file.
- Not touched: `gpu/material.py` and everything else under `gpu/`,
  `lights.area_corners` / `area_lit_sides` / `area_emit_area`, the tail of
  `area_inp`, any signature. `area_inp(light, P, N, want_back=False)`
  returns what it returned.
- `tests/run_all.py` needs the new module registered (done since: see "At
  the merge").
- New public name: `lights.area_stokes`.

## At the merge (1.92)

The brief left CHANGELOG.md and `tests/run_all.py` to the integrator. On
2026-11-29 the user decided the package ships in 1.92 and told this session
to finish it itself, so on the branch:

- `origin/claude-cloud` at 0459e6b (shader-size, old-files, the light audit's
  changelog and README text) is merged in: no conflict, nothing merged by
  hand (`tests/test_render.py` changed on both sides, in different places).
- `tests/run_all.py` runs the module last, as "R254 AREA CPU".
- CHANGELOG.md, the 1.92.0 entry: the item "A small or distant Area lamp on
  the CPU device" in the second review's list, after the GPU one, and a line
  under "What changes when you update". The version is unchanged. The
  fragment below is the longer text it was cut from.
- On the merged tree: `test_r254_area_cpu` 68, `test_r254_area_contour` 74,
  `test_r254_integration` 29 and `test_r253_review` 748 checks, none
  failing; one full `run_all` (2273 s, alone on the machine): 14 427 checks
  pass and 32 fail, the same 32 lines as on 2eeb421, every one the missing
  1.89.0 zip. The new module ran inside it and passed.

## CHANGELOG fragment

### A small or distant Area lamp on the CPU device (R254)

- **What was found.** The second review's GPU fix measured the CPU device
  on the way: its Area form factor, the reference every GPU proof is held
  to, was itself wrong for a face tiny against its distance. Under 0.003%
  of the lamp's peak out to a distance of 2 000 shortest sides, 1% at
  13 000 (disc) to 34 000 (square), 11% for a Size 0 disc 600 units away
  -- 17 codes of grain on a floor.
- **What was wrong.** `core/lights.area_inp` ran BI's `area_lamp_energy`
  verbatim: acos of the dot of two normalised corner vectors. The acos of
  a number that close to 1 loses the arc, the outline's terms cancel to
  (side / distance)^2, and the error grew as the cube of distance / side.
  BI ran it in doubles for this reason; doubles only moved the horizon.
- **What it does now.** `lights.area_stokes` takes each edge from the
  exact edge vector between two corner offsets, as the GPU twin has since
  the entry above: the cross product for the edge plane, atan2 of its
  length and the dot product for the arc. It is the same sum over the same
  polygon. Against that sum carried at fifty digits, for square, disc,
  rectangle and ellipse out to a distance of 100 000 shortest sides: worst
  5e-11 of the lamp's peak (was 28% to 370%). What is left is 3e-16 to
  5e-16 x distance / shortest side.
- **What moves.** An ordinary Area lamp's CPU frame is the frame it was:
  bitwise in twelve of thirteen test frames, three values one float32
  step apart in the thirteenth. A Size 0 lamp 40 units away moves by 0.004 codes.
  Only past the old horizon does a picture change, and there it was noise.
  The GPU road's text is untouched; past a ratio of 10 000 it is now
  compared with a reference better than itself. The contour is 30% faster.
- **Pins.** None changed: the compiled-C pin (76.5325), the exact zeros of
  `tests/test_render.py`, and the 1168 checks of the eight light modules
  pass as they did. The full suite is 14 141 passing checks on both trees,
  with the same 32 failing for the missing 1.89.0 zip.
- **Corrected.** The comment at `core/lights.AREA_MIN_SIDE` and
  `docs-dev/r254/area-contour.md` no longer leave the float64 contour's
  horizon open; `area_inp` and two test docstrings no longer call its
  arithmetic "verbatim" / "bitwise" the C's.
- **Not verified.** Real Blender (no binary in the container that did
  this).
- **Files.** `core/lights.py` (`area_stokes`, `area_inp`),
  `tests/test_r254_area_cpu.py` (new), `tests/test_render.py` (two
  docstrings), `docs-dev/r254/area-contour.md`, `docs-dev/r254/area-cpu.md`.
