# R258 -- an Area lamp's form factor on the GPU road, in the CPU's arithmetic

The brief: "Find why Halcyon's GPU device does not draw the CPU device's
picture for an **Area lamp's own lighting term**, and either make it the
CPU's arithmetic or decide (and document) that it stays a stated
tolerance." It gives the measurement (the demo scene at 96 x 72 under one
2 x 1 Area lamp, shadows off: 0.0012 from the CPU's frame, 35 of 4,263
covered pixels past 1e-4), says where the suite tolerates it (the AREA bars
of `test_r254_map_soft.py` and `test_render.py`'s "soft-area rays"), and
guesses at "an ill-conditioned step ... computed in a different order or
form on the two roads".

**The finding.** There is no such step. The two roads compute one formula,
statement for statement; the CPU computes it in float64 and casts the
finished energy to float32, the card walked it in float32. Every statement
of the contour rounds, each by a few float32 steps of a term the size of
the arc, and the lamp's Distance^2 / A and Power then multiply the sum: by
6,056 in the suite's rig. Rounding ONE statement to float32 and leaving
the rest in float64 never gives more than 60% of the gap; ten statements
each give over 5% of it (section 1). So no reordering closes it, and no
guard.

**The decision: it is made the CPU's arithmetic.** The contour now runs in
double-float32 on the card: every number of it is two float32, a high word
and the rounding error the high word left, kept exact by sums and products
the compiler must not reorder (`precise`). The float32 it hands the shaders
is the float32 `core/lights.area_inp` casts to: on all 4,263 pixels of the
brief's frame, both sides, and on 126,339 of 126,340 lit values of R254's
acceptance grid (the other is the next float32). The brief's frame is 0
from the CPU's frame, on every covered pixel. The AREA bars are the bar of
every other lamp kind, 1e-4.

**Found by looking for the pins, and fixed with it:** under an Area lamp
the Translucent light model's line of the GLSL dispatch read `N.L` where
the CPU reads the lamp's form factor. That is a statement in another form
on the two roads, and it was 62 from the CPU's frame on every lit pixel
(section 7).

**What ran where.** No Blender and no graphics card were available, as in
the last three rounds. This round did have a driver's compiler, though:
Mesa 25.2.8's llvmpipe is installed on the machine, and the contour's text,
then whole material passes, were compiled and drawn by it through a small
GLX runner (appendix), with no Blender in between. So there are three
grades of statement below and each is marked:

- **simulator**: the strict GLSL front end and its NumPy float32 machine
  (`tests/fakedevice`, `gpu/shade.simulate`), which is what the suite runs;
- **llvmpipe**: OpenGL 4.5 core on Mesa 25.2.8, LLVM 20.1.2, a software
  rasteriser. A real GLSL compiler and a real optimiser (NIR), not a
  hardware driver, and not driven through Blender's `gpu` module;
- **not run**: any hardware card, Blender's Vulkan and Metal backends, the
  add-on inside Blender.

Machine: four cores, Python 3.13.18, NumPy 2.5.3. "HEAD" is 38d6922
(1.94.1, R257). Frames are the suite's demo scene (Floor, Ball, Box) at
96 x 72 unless a line says otherwise; "apart" is the largest difference of
any channel of any covered pixel between the CPU device's frame and the
GPU road's.

## 1. Where the two roads part

The worst pixel of the brief's frame is (40, 40), on the ball: the CPU
frame holds 30.09521 there and the simulated frame 30.096418. Both roads'
values at that pixel, and over the frame (simulator; the pass's own values
were read by rewriting its last statement, the CPU's by wrapping
`lights.area_inp` and `shading.evaluate`):

| value | differs on (of 4,263 covered pixels) | at most |
| --- | --- | --- |
| the position `P` | 0 | |
| the shading normal `N` | 0 | |
| the direction to the lamp's centre `L` | 0 | |
| the view vector `V` | 1,259 | one float32 step (section 9: not the lamp's) |
| **the form factor**, `hal_area_inp` against `lights.area_inp` | **2,846** | 7.5e-05 of the value, 1.35e-04 absolute |
| the diffuse term (Lambert and Phong: it IS the form factor) | 2,846 | the same |

At (40, 40) the form factor is 1.54826128 on the CPU and 1.54832375 on the
card, 4.0e-05 of it apart, and the frame value is that times the lamp's
radiance and the ball's colour. With the position and the normal the same
bits (R257), the form factor is the first value that differs and everything
after it is the form factor's difference carried along: handing the pass
the CPU's own form factor through a texture put the five frames tried
within 1.5e-05 of the CPU's.

Inside the form factor, three things it could have been, and is not:

- **Not the simulator.** A NumPy float32 walk of the emitted statements
  (`tests/test_r258_area_double._walk_r254`) is the simulator's value, bit
  for bit, on every receiver.
- **Not the form.** The same statements in float64, with the float32 lamp
  the texels carry, are `lights.area_stokes` to 5.6e-16. R254 gave the two
  roads one edge form; they still have it.
- **Not one statement.** The contour sum `fac` of the float32 walk is
  4.3e-07 from the float64 sum at worst (2.1e-08 on average). Rounding one
  statement to float32 and leaving the rest in float64:

  | the one statement in float32 | largest change of `fac` |
  | --- | --- |
  | `al = length(au)`, the corner distances | 2.1e-07 |
  | `aw = al_a * al_b` | 1.2e-07 |
  | `dot(au_a, au_b)` | 1.1e-07 |
  | `dot(au, au)` under the length | 1.1e-07 |
  | `acs = dot / aw`, the arc's cosine | 1.1e-07 |
  | `fac += ...` | 4.6e-08 |
  | the arc (series or acos) | 3.9e-08 |
  | `acl = length(acr)` | 3.6e-08 |
  | `dot(avn, acr) / acl` | 3.5e-08 |
  | `aang * (...)` | 3.0e-08 |
  | `acr = cross(ae, au)` | 2.9e-08 |
  | `asn = acl / aw`, `dot(avn, acr)` | 2.8e-08 each |
  | `au = aq - ao`, `aq = P - hp` | 2.5e-08, 2.1e-08 |
  | all of them | 4.0e-07 |

  The largest is half the gap and four more are a quarter of it each. They
  are what float32 does to numbers of order one: the largest arc of the
  frame is 0.5 radians, a float32 step of it is 6e-08, and the gap is seven
  of those. The edges whose arc passes 23.6 degrees take the arc from the
  cosine (`acos`), where a step of the cosine is 2.5 steps of the arc, which
  is why the cosine's own inputs lead the table; but a float32 walk with no
  acos in it (this round's kit with its low words dropped, test H) is still
  8.6e-08 of the sum out, a step and a half.

**Why it shows.** `fac` is a number under 0.24 in this frame and it is not
what the frame holds. `area_inp` multiplies it by Distance^2 / A (25^2 / 2 =
312.5), the lamp loop by Power / 4 pi (71.6) and the surface by its colour
over pi: 6,056 in all for the ball's red channel. 4.3e-07 of the sum is
2.6e-03 of a frame value, and the frame's 1.2e-03 is that at the pixels
that are not clamped. The pixels past 1e-4 are the ones where the sum is
small against its terms (the lamp near the receiver's horizon), which is
also why their membership changed with the last bit of what the term was
handed (R257's section 7): it is rounding, with nothing to latch on to.

**On a driver it was wider** (llvmpipe). The edges past 23.6 degrees asked
the driver for `acos`, and Mesa's is good to an absolute 1.6e-4 (R254's
`area-contour.md` measured it). HEAD's text through Mesa's compiler:

| frame | HEAD, simulator | HEAD, llvmpipe |
| --- | --- | --- |
| the brief: 2 x 1, shadows off | 1.21e-03 (35 pixels past 1e-4) | 1.53e-02 (53) |
| a 2 x 0.1 strip | 5.42e-03 (134) | 3.08e-02 (134) |
| a square of 0.5 | 1.39e-03 (93) | 8.6e-04 (102) |
| a disc of 1.5 | 3.1e-04 (14) | 3.5e-04 (15) |
| an ellipse 2 x 0.7 | 4.7e-04 (28) | 8.9e-04 (39) |
| Gamma 2 | 7.5e-04 (150) | 4.69e-02 (207) |
| 2 x 1 with traced soft shadows | 1.21e-03 (46) | 1.53e-02 (62) |
| a point lamp, for scale | 3.5e-06 (0) | 4.8e-06 (0) |

So the suite's bar of 6e-3 did not hold on that driver for a lamp this
near; the form factor alone was 1.1e-04 of the lamp's peak from the CPU's
there, against 1.8e-06 in the simulator.

## 2. What the choices were

- **Reorder or guard a statement.** There is none to reorder (section 1).
- **A stated tolerance.** It would have had to be a law, not a number: the
  gap is a few float32 steps of the contour's terms times the lamp's
  Distance^2 / A and Power, so no fixed bar is right for two rigs, and on a
  driver the law would have to carry its acos besides. The suite's 6e-3
  was sixty times every other lamp's bar and still not the driver's.
- **The CPU's values as a per-pixel field**, uploaded and fetched, the way
  the uv gradients and the LOD fields travel. Exact on any driver, and the
  wrong trade: the contour would run on the CPU for every covered pixel of
  every frame (85 ms a rectangle and 320 ms a disc per 200,000 receivers,
  R254's `area-cpu.md`), once more per layer and per ray-hit pass, and the
  normal a bump or normal map bends exists only in the shader.
- **float64 on the card.** GLSL's `double` is not on every backend Blender
  has, and GLSL has no arctangent of a double anywhere.
- **Double-float32.** A float32 cannot hold the float64 sum; two can hold
  48 of its 53 bits. The error-free transformations (Knuth's two-sum,
  Dekker's product over Veltkamp's split) need nothing of the driver but
  correctly rounded +, - and *, which GLSL specifies, and a compiler that
  does not fold `(a + b) - a` into `b`, which is what `precise` forbids.
  **Built.** Whether a real compiler keeps them was the open question, and
  Mesa's does: section 5.

## 3. What was built

**`gpu/material.py`.** The emitted contour is `lights.area_stokes`' loop
body and `lights.area_inp`'s tail, with every number a pair `vec2(hi, lo)`:

    q    = P - position                        (hal_area_q)
    u_c  = q - o_c           for the corner OFFSETS o_c
    cr   = cross(o_b - o_a, u_a)
    arc  = atan2(|cr|, dot(u_a, u_b))          (hal_dd_atan2)
    fac += arc * dot(-N, cr) / |cr|            (hal_area_term)
    front test, fac * dist^2 / A, both sides   (hal_area_close)

- **The kit** (`area_kit`, emitted once a pass ahead of the lamps'
  functions): `hal_dd_two`, `hal_dd_fast` and `hal_dd_prod` return a sum or
  a product of two float32 as a pair, exactly; `hal_dd_add`, `_sub`, `_mul`,
  `_mulf`, `_div` and `_sqrt` work on pairs. The division and the square
  root ask the driver for a first guess and correct it with an exact
  residual, so it does not matter how the driver rounds them: with every
  division and square root of the kit put 2.5 ULP out, the most GLSL
  allows a driver, the brief's lamp and a disc are still the CPU's float32
  at every receiver (at 80 ULP out, five values in 3,360 move one step).
  `hal_dd_atan2` is the kit's own arctangent: the nearest of seventeen
  table entries `atan(k / 16)`, each a pair, and the series of what is
  left (under 1 / 32). **No asin, acos or atan of a driver is called, and
  no normalize, length, dot or cross**: 13 functions and one table, 6.0 KB
  of text, in which the driver's own functions are one `sqrt` and four `/`
  (three first guesses, and the table's index).
- **Every float and vec2 local of the kit is `precise`** (but the table's
  index and the facing flag). The low words are rounding errors: a compiler
  that simplifies the arithmetic that produced them loses them.
- **The lamp's numbers as pairs** (`area_dd_values`): the float64 position,
  facing direction, Distance^2 / A and corner offsets
  (`area_corners - position`, the subtraction `area_stokes` opens with),
  each split into the float32 nearest it and a float32 of what that left.
  The high words of the first three are texels 0 and 1 of the lamp, which
  do not move. The low words and the corners ride the lamp's tail block of
  `hal_lights` (`area_face_texels`: 2 head texels, K corners' high words, K
  low words; K is 4, or 16 for a round shape; the block was a rectangle's
  two float32 half-axes or a round shape's sixteen float32 offsets).
- **The texel road** (the plan): one more function a pass, `hal_area_tx(P,
  N, lamp texel, tail block, corner count)`, whatever the number of Area
  lamps; a lamp's own text is three lines around a call of it. Its loop
  over the corners starts at a zero read from the block, so a compiler that
  writes out loops of a known trip count does not write this one out
  sixteen times (gpu/softmap's rule). Moving, turning or resizing the lamp,
  or dragging its Distance, re-uploads texels and compiles nothing, as
  before; the shape and whether Gamma has a pow are structure, as before.
- **The literal road** (no tail: a direct call, or `SHADOW_TEXELS` off):
  the same words as two constant tables and a loop in the lamp's function.
- **What is left to the driver: one statement.** A lamp whose Gamma is not
  1 raises its energy with `pow`. The CPU raises the float64 and casts; the
  card raises the float32. A lamp at Gamma 1 (the default) emits no pow.

**`gpu/glsl_shading.py`**: the Translucent model's line (section 7).

**`selftest.py`** (runs in Blender, on the user's driver; here it ran on
the fake device and, with llvmpipe behind the device calls, on Mesa): a new
section, "AREA LAMP FORM FACTOR". It draws the contour alone for three
lamps over 3,072 receivers that come from two textures, so no normalize, no
interpolation and no shading sits between the driver and the number, and
counts the lit values that are the CPU's float32. It is the field
instrument for the one thing no headless run can say about a hardware
driver: whether its compiler keeps the pairs.

**`core/lights.py`**: two comments (the note at `AREA_MIN_SIDE` and
`area_stokes`' docstring described the twin's float32 law). No statement.

## 4. Measured: the simulator

**The kit** (`test_b_the_kit`), against exact rationals and a 50-digit
decimal: `hal_dd_two` and `hal_dd_prod` exact on 1,500 pairs over six
decades (and on sums of operands 2^30 apart); add and sub 5.8e-15 of the
operands; mul 8.7e-15, mulf 6.0e-15, div 1.9e-14, sqrt 6.6e-15 of the
result; the arctangent 1.6e-14 absolute over 1,608 points (all four
octants, every knot of the table, both swaps) and 8.7e-15 of a small angle.
2^-44 is 5.7e-14.

**The contour.** The pair the kit sums, before the cast, against the sum
at fifty digits: 2.5e-15 (float64: 6.8e-17; the float32 walk: 4e-07). After
the cast, against `lights.area_inp`, in float32 steps, over lit values (a
value that is zero on both roads says nothing and is not counted):

| receivers | values | the CPU's bits | the next float32 | further |
| --- | --- | --- | --- | --- |
| seven lamps of the brief's rig (2 x 1, strip, 0.5, disc, ellipse, Size 0, a turned lamp at a position no float32 holds), 3,360 each, both value roads | 23,520 | **23,520** | 0 | 0 |
| ...R254's float32 text on the same | 23,520 | 1,630 | | |
| R254's acceptance grid, lit: 4 shapes x 5 sizes x 4 distances (1 to 40 units) | 126,340 | 126,339 | 1 | 0 |
| ten lamps 5,000 to 100,000 shortest sides away, lit | 16,800 | 16,783 | 17 | 0 |
| Gamma 0.5 / Gamma 2 (the pow) | 3,360 each | 2,541 / 1,599 | 819 / 1,692 | 0 / 69 |

Over the grid's grazing and horizon sets too, no value of any row is a
float32 step of the lamp's lit peak from the CPU's (worst 3.1e-08 of the
peak; R254 held the grid to 0.1% and measured 0.045%), and none is at
100,000 shortest sides (7.3e-08; R254's float32 text: 0.1% to 2.2%). The
series / acos switch R254 swept for a step is gone; the same sweeps cross
88 and 84 knots of the arctangent's table and both of its swaps and the
value is the CPU's float32 the whole way.

**Frames** through the plan, shadows off, traced at 1, 4, 8 and 16 samples
and mapped (`test_d_the_frames_of_the_brief`, and the sweep of section 6):

| frame | HEAD | this tree |
| --- | --- | --- |
| the brief: 2 x 1, shadows off | 1.21e-03, 35 pixels past 1e-4 | **0, no covered pixel differs** |
| ...traced soft shadows | 1.21e-03, 44 | 0 |
| ...mapped | 1.21e-03, 46 | 0 |
| a 2 x 0.1 strip, shadows off / traced x4 | 5.42e-03, 134 / 460 pixels | 0 |
| a square of 0.5 | 1.39e-03, 93 | 0 |
| a disc of 1.5 | 3.1e-04, 14 | 0 |
| an ellipse 2 x 0.7, traced | 4.7e-04, 38 | 0 |
| Size 0 | 3.17e-02, 164 | 0 |
| a Size 0 lamp 40 units away | 1.42e-01, 464 | 3.8e-06 |
| a turned lamp at a position no float32 holds | 5.5e-04, 47 | 0 |
| translucency 0.5 (the back side of the contour) | 1.21e-03, 35 | 0 |
| Gamma 2 / Gamma 0.5 (the pow) | 7.5e-04, 150 / 4.8e-04, 23 | 1.5e-05 / 3.4e-05, none past 1e-4 |
| `test_r254_map_soft`'s "AREA size (2.0, 0.1)" | 0.002254 | 0.000000 |
| ...its "AREA size 0.5" and its disc | 0.000488, 0.000198 | 0.000000 |
| `test_render`'s "soft-area rays" | 0.001209 | 0.000000 |

## 5. Measured: a driver's compiler (llvmpipe)

The emitter's own text, compiled by Mesa and drawn over the brief's 4,263
receivers (the position and the normal from two float textures), against
`lights.area_inp`:

| text | receivers both of whose sides are the CPU's bits, of 4,263 | largest, of the lamp's peak |
| --- | --- | --- |
| this tree, as emitted: rectangle, strip, disc, ellipse, Size 0, a turned lamp at a position no float32 holds | **all, on all six** | 0 |
| the same with every `precise` taken out | 476 of 4,263 (the brief's lamp) | 5.7e-07 |
| HEAD's float32 text | 208 | 1.09e-04 |
| Gamma 2 / Gamma 0.5 (Mesa's pow) | 2,129 / 1,518 | 8.9e-08 / 2.2e-07 |

Three things in that table. Mesa's compiler honours `precise` and the
pairs come out as the simulator's and the CPU's. Without `precise` its
optimiser does what the kit forbids, and the result is a float32 walk
again. And that walk, the worst case of this text on a driver that ignores
`precise`, is still two hundred times nearer the CPU than HEAD's text on
the same driver, because it asks the driver for no acos.

Whole frames, the plan's own passes with their textures and uniforms bound
as the simulator binds them (`gpu/shade.simulate`'s inputs, the texel
road):

| frame | HEAD, llvmpipe | this tree, llvmpipe |
| --- | --- | --- |
| the brief: 2 x 1, shadows off | 1.53e-02, 53 pixels past 1e-4 | **2.9e-05, none** |
| a 2 x 0.1 strip | 3.08e-02, 134 | 2.9e-05, none |
| a square of 0.5 | 8.6e-04, 102 | 2.9e-05, none |
| a disc of 1.5 | 3.5e-04, 15 | 3.1e-05, none |
| an ellipse 2 x 0.7 | 8.9e-04, 39 | 2.9e-05, none |
| Gamma 2 | 4.69e-02, 207 | 3.1e-05, none |
| 2 x 1 with traced soft shadows | 1.53e-02, 62 | 3.1e-05, none |
| Size 0 | 2.76e-02, 163 | 3.1e-05, none |
| a turned lamp at a position no float32 holds | 5.3e-04, 52 | 3.1e-05, none |
| two Area lamps, a rectangle and a disc (one contour, two corner counts) | 1.69e-02, 114 | 7.6e-05, none |
| the Translucent model, translucency 0.5, a panel / a disc (section 7) | 62.4, 3,059 / 62.5, 3,060 | 2.9e-05 / 3.1e-05, none |
| a point lamp | 4.8e-06 | 4.8e-06 |

What the 3e-05 is, was looked for and found (section 9): the normal. On
that driver `normalize()` is not the simulator's quotient by a square
root, the pass's `N` is one or two float32 steps from the CPU's on 248 of
4,263 pixels, and the form factor follows it on 177 of them. With `N`'s two
normalisations written out as the simulator's statements (a probe, not
shipped), `N` is the CPU's on every pixel **and so is the form factor,
inside the plan's own pass, on the texel road, on that driver**, and the
frame is 7.6e-06 from the CPU's.

The Self Test's new section, its own code with llvmpipe behind the device
calls, prints `3072 of 3072 values are the CPU's float32` for the rectangle
and the disc and `3071 of 3072 ..., 1 one step beside it` for the Size 0
lamp forty units away: the fake device's figures. With `precise` removed
from the text it prints 280, 382 and 0 of 3,072 and says the driver does
not keep the low words.

## 6. The sweep

To see how wide the cause reached and whether the change costs anything
elsewhere, 170 Area-lamp looks were rendered on both devices on both trees
(simulator): seven shapes (2 x 1, a 2 x 0.1 strip, squares of 0.5 and 3, a
disc, an ellipse, Size 0) with shadows off, mapped and traced at 1, 4, 8
and 16 samples; every one of the 59 light models under the brief's lamp
and under a disc; and ten others (Gamma 0.5 and 2, a translucency, two
Area lamps, a negative Area lamp beside a sun, Specular Only, Diffuse
Only, a turned lamp off the float32 grid, a Size 0 lamp 40 units away, a
point lamp as the control).

Two looks are not counted: this harness compares the shading passes alone
and the Wireframe model's picture is drawn by a stage after them
(`render.apply_wireframe`). They read the same 0.72 on both trees, and the
same again with a point lamp or a sun in the Area lamp's place; the
feature matrix holds that model through the device switch.

| of the other 168 | HEAD | this tree |
| --- | --- | --- |
| CPU-device frames that are the same bits on both trees | | **all 170** |
| shaded on the GPU road (SUPERFX_PLOT's two refuse by name) | 166 | 166 |
| frames with a pixel past 1e-4 from the CPU's | 101 (12,548 pixels) | **2 (5 pixels)** |
| widest | 62.5 | 4.3e-04 |
| frames that are exactly the CPU's frame | 52 | 123 |
| ...within 1e-6 | 54 | 125 |
| ...within 1e-5 | 62 | 144 |
| ...within 1e-4 | 65 | 164 |
| frames farther from the CPU's than on HEAD | | none |

All 42 shape-and-shadow looks were past 1e-4 on HEAD (the 52 exact frames
are the console models that light at the corners, on the CPU for both
devices); all 42 are exactly the CPU's frame now. The two left past 1e-4
are a negative Area lamp beside a sun (2 pixels, 4.3e-04) and an Area lamp
at Specular Only (3 pixels, 2.5e-04): highlight pixels, and not the lamp's
term (section 9).

## 7. Found on the way, and fixed: the Translucent model

The sweep's widest frame on both trees was the Translucent light model
under an Area lamp: 62.4 from the CPU's frame on 3,059 of 4,263 pixels,
every lit pixel. With a point lamp or a sun the same material is exact.

`core/shading.evaluate` computes that model as `max(ndl_d, 0) + max(back_d,
0) * translucency`, where `ndl_d` and `back_d` are the cosine and its
flipped twin the lamp loop hands it: for an Area lamp, the form factor,
front and back. The GLSL dispatch's line read

    d = hal_diffuse_lambert(ndl)
        + max(-ndl, 0.0) * clamp(s.translucency, 0.0, 1.0);

with `ndl = dot(n, l)`: the cosine to the lamp's centre, whatever the lamp.
So on the card a Translucent surface under an Area lamp was lit as by a
point at the lamp's centre, without the lamp's Distance^2 / A. It reads
`ndl_d` and `back_d` now. For every other lamp kind those are `N.L` and
`-N.L` (`hal_evaluate` hands over the dot the function takes, bit for bit),
so nothing else moves: a Translucent material under a point lamp, a sun and
a spot draws bitwise the frame the old line drew. Under an Area lamp at
translucency 0 and 0.5, a rectangle and a disc, the frame is exactly the
CPU's. This is the "statement in another form on the two roads" the brief
expected; it was in one model's line, not in the contour.

It is one line of the shared dispatch, so every material pass's text
changes by four characters and a two-line comment.

## 8. What it costs

- **Text.** The demo scene's pass under one rectangular Area lamp:
  56,626 bytes on HEAD, 61,095 on this tree. Under a round one: 62,851 and
  61,096, which shrank (sixteen written-out edges became one loop). The
  kit is 6.0 KB and the shared contour 0.8 KB, once a pass however many
  Area lamps; a lamp's own text is 95 bytes where it was 2.5 KB for a
  rectangle and 8.8 KB for a round shape. (148 bytes of every pass, with
  or without an Area lamp, are the Translucent line and its comment.)
  `hal_lights` is 8 texels wider per rectangular Area lamp and 18 per
  round one.
- **A driver's compile** (llvmpipe, one process, the suite running beside
  it): the contour alone compiles and links in 5 to 6 ms where HEAD's took
  2 to 3; its first draw (LLVM's code generation) 100 to 125 ms where
  HEAD's took 56 to 106.
- **The arithmetic** (llvmpipe, 512 x 512, warm, four threads): 38 ns a
  pixel for a rectangle and 142 ns for a round shape, where HEAD's float32
  contour took 2 and 6: about twenty times the float32 arithmetic, which is
  what pairs cost. One edge is some 900 float32 operations. Against the
  rest of a lit pixel that is the order of the lamp's own traced shadow.
  **Not measured on hardware.** On a software driver at full size it is
  real time lost (a 1920 x 1080 frame: 80 ms a rectangle, 0.3 s a round
  lamp, by these figures); the real-time road's 200 ms valve stands down
  by name where a card does not keep up, as for any heavy frame.
- **The simulator**: the 170-look sweep took 190 s on HEAD and 239 s on
  this tree, and the suite 1,643 s and 1,770 s: the new module is some 70 s
  of that, and `tests/test_r254_area_contour.py`, which walks its grid
  under both precisions, most of the rest (86 s alone on this tree).

## 9. Found and not changed

- **The view vector is one float32 step from the CPU's on a third of the
  pixels** (1,259 of 4,263 in the brief's frame), in the simulator, for
  every lamp kind. The CPU normalises it twice (`ctx.I = normalize(P -
  eye)`, then `V = -normalize(ctx.I)` in `light_surface`); the pass writes
  `normalize(hal_eye - P)` once. It is what is left of a point lamp's frame
  (3.5e-06, 12 pixels) and of the highlights in this round's frames: two
  Area lamps 6.5e-05, an Area lamp beside a point lamp and a sun 4.6e-05,
  and the sweep's two frames past 1e-4 (a negative Area lamp beside a sun,
  2 pixels at 4.3e-04; Specular Only, 3 pixels at 2.5e-04: a highlight
  under a lamp of Power 900 multiplies the step by thousands). With `V`
  normalised twice in the pass's text (a probe) every one of those frames
  is exactly the CPU's frame, the point lamp's included. Not changed here:
  it is every pass's text and every lamp's last bits, not an Area lamp's
  term, and the node chains read the same variable where the CPU hands
  them the once-normalised vector, so each reader of `V` has to be matched
  to its CPU twin first. It is the next item of this kind.
- **A driver's `normalize()` is its own.** On llvmpipe the pass's `N` is
  one or two float32 steps from the CPU's on 248 of 4,263 pixels, `V` on
  2,640 and `L` on 584, and an Area lamp's frame is 3e-05 from the CPU's
  for it (a point lamp's 5e-06). Section 5 has the probe that shows it is
  the normal and nothing of the contour. Written out as a quotient by a
  square root under `precise` the bits come back on that driver; whether
  they would on a card whose division or square root is not correctly
  rounded is a question the kit could answer (its division and root are
  corrected), at a price. Not this round's.
- **Gamma.** The one statement of the Area term that is the driver's:
  `pow`. Within three float32 steps of the CPU's in the simulator and on
  Mesa; a frame under Gamma 2 is 1.5e-05 from the CPU's.
- **A receiver so near the line through an edge that the cross product
  there is under 1e-19** squares to less than a float32 holds: the kit
  sees no edge plane and drops the term, where float64 still has one. The
  contour is singular on that line on both roads (`area_stokes`'
  docstring) and no receiver of the suite is there; a receiver exactly on
  it gives an exact zero on both.

## 10. The suite and the pins

The full suite was run on HEAD and on this tree and the two logs were
compared check by check, figures included.

| run | pass | fail | time |
| --- | --- | --- | --- |
| HEAD | 15,990 | 32 | 1,643 s |
| this tree as committed | 16,122 | the same 32 lines | 1,770 s |

The 32 are one check in 32 places, "the 1.89.0 zip is beside the package"
(see Neutrality). Of HEAD's 16,022 checks, 15,961 are in this tree's log
under the same name, and **not one of them changed its verdict**. The
figure printed beside 125 of those moved:

| | checks |
| --- | --- |
| to exactly zero (every one a row of an Area lamp) | 37 |
| smaller | 10 |
| a number of bytes or a text offset, larger, inside its bar | 16 |
| a figure that is larger (the two below) | 2 |
| a version string, a pass's name, a timing, a set's order, a thread id, a temporary path | 60 |

The sixteen sizes are the kit's text in passes that light an Area lamp and
148 bytes in every pass (the Translucent line and its comment). The two
larger figures:

- `test_r253_light_options`, "gobo AREA CLIP CLOSEST transformed": 0.000145
  to 0.000149 (its bar: no pixel past 0.01). The lamp's term is exact in
  that frame; what the row holds is section 9's view vector on a highlight
  pixel and the cookie lookup's own last bits, under a frame whose peak is
  64. Its sibling "gobo AREA BILINEAR CLIP" went the other way, 0.000153 to
  0.000103. (The same rig without a cookie reads 1.7e-04 on one pixel, and
  exactly 0 with the view vector normalised twice.)
- `test_r254_area_cpu`, "at 40 units the twin's figures move by under
  0.006% of the peak": 0.0007% to 0.0029%. The figure is the difference
  between the twin's distance from this contour and its distance from the
  C's arithmetic; the first is zero now, so what is left is the C's own
  error at 40 units. The bar stands.

The 61 checks of HEAD that are not in this tree's log by name are the
re-pinned ones (a check's name carries its bar): 56 of
`test_r254_area_contour`, 3 of `test_r254_area_cpu`, one of
`test_r254_ray_road`, one of `test_r254_shader_size`. This tree's log has
193 that HEAD's has not: their 59 replacements (section E of area-contour
is 10 checks where it was 12), one added to `test_r254_map_gpu`, and the
new module's 133.

**Pins changed, each because the reason it was set for is gone:**

- `tests/test_r254_map_soft.py`, `test_j_the_gpu_twin`: `bar = 6e-3 if kind
  == 'AREA' else 1e-4` is `bar = 1e-4`. The three AREA rows read 0.000488,
  0.002254 and 0.000198; they read 0.000000.
- `tests/test_render.py`, `test_light_sizes_actually_work`: the parity bar
  of the three sized-lamp frames was 6e-3, which "soft-area rays" needed
  (0.001209). It is 1e-4; the three read 0.000004, 0.000000, 0.000003.
- `tests/test_r254_area_contour.py`. The module measured the float32
  contour's rounding, so nearly every bar in it held a share of the lamp's
  peak: the grid 6e-3 and 0.1% (measured 0.045%), distant lamps and strips
  0.3% and a law of 4e-7 of the peak per unit of distance / shortest side,
  Gamma 1e-3, whole frames 2e-3 (half a code), a receiver a hair in front
  of the face 2e-3 under a driver's acos. Each is now a float32 step of the
  peak (2^-23), the law 1e-10 per unit (measured 1.4e-11), the frames 1e-5.
  Section E walked the series / acos switch, which no longer exists: it
  walks the knots of the kit's arctangent and holds the value to a float32
  step along the whole sweep (its bars were 1e-6 and 4e-5). Section G
  pinned the text ("one guarded acos an edge", four sums of two half-axis
  literals): it pins the new text. `_contour` prepends the kit.
- `tests/test_r254_area_cpu.py`, `test_e`: "under 4e-7 of the peak per
  unit of distance / shortest side (the twin's float32 law)" and "within
  1.2% of the peak" at 600 units are "within a float32 step of the peak".
- `tests/test_r254_ray_road.py`: the Size 0 check read the rectangle's
  half-axis out of `vec3 hax = vec3(...)`; it reads the four corners of the
  table (0.01 sqrt(2) from the centre).
- `tests/test_r254_map_gpu.py`: an Area lamp's tail block was `32:34`, two
  texels in three channels; it is `32:42`, the block `area_face_texels`
  describes, in four. And one check is added where a workaround stood: a
  Size 0 Area lamp under Softness was judged by its shadow term alone,
  each road's frame over its own unshadowed frame, "because its own
  LIGHTING term differs between the roads". The frame itself is held now
  (0.000519 on HEAD's engine, 0.000000 here).
- `tests/test_r254_shader_size.py`: the one pin made LOOSER. "An AREA lamp
  the same" held a sized Area lamp's pass to 12,000 bytes above the size-0
  pass (11,154 measured). The form factor's text is 4.3 KB more than the
  float32 contour it replaces: the pass is 15,475 bytes above the size-0
  pass, and the byte bar is 16,500. The fetch-site bar beside it stands
  (155 sites, now 158).

With this tree's tests on HEAD's engine the re-pinned checks fail as they
should: the three AREA rows of map-soft (0.000488, 0.002254, 0.000198),
"soft-area rays" (0.001209), the tail block, the Size 0 lamp's frame
(0.000519).

**New:** `tests/test_r258_area_double.py`, 9 tests, 133 checks, registered
in `tests/run_all.py`. On HEAD's engine every one of the nine raises (the
kit is not there); the checks of section A that need nothing new (the
float32 walk is not the CPU's, is the simulator's, is one formula with the
CPU's, has no one statement at fault) pass on both trees, which is what
they are for.

- A, the cause, as live checks: section 1's four statements, on 3,360
  receivers.
- B, the kit against exact rationals and a 50-digit decimal.
- C, the contour against `area_inp` in float32 steps: seven lamps on both
  value roads, the pair before the cast against fifty digits, the grid, far
  lamps, Gamma.
- D, the frames: the brief's with R254's text put back (0.001209 and 35
  pixels, the brief's measurement), then eleven frames and the map-soft row
  at 1e-4.
- E, the texels: the pairs are the CPU's float64 to 2^-47, the high words
  are texels 0 and 1, the tail block's layout; moved, turned, resized and
  Distance-dragged lamps are plan-cache hits with the same text; a shape or
  a Gamma is a new plan.
- F, the text: thirteen functions and a table; none of sixteen driver
  functions in it; every float and vec2 local `precise`; one kit and one
  shared contour in a pass under two Area lamps; the device's pre-flight;
  nothing in a frame without an Area lamp.
- G, degenerate receivers.
- H, what `precise` is for: the kit with its three low words zeroed (a
  compiler that folds them away) is a float32 walk again, 3.6e-07 of the
  peak; `fakedevice.driver_trig()` moves no value of the contour where it
  put R254's text 7.9e-05 of the peak out; a division and a square root
  2.5 ULP out move no value either; each low word of the lamp is needed;
  the Self Test's section on the fake device.
- I, the Translucent model: exact under an Area lamp, 62 with the old line
  put back, bitwise unchanged under a point lamp, a sun and a spot.

## Neutrality

- **Device: CPU does not move.** `core/lights.py` changes in two comments.
  The 170 CPU-device frames of the sweep are the same bits on both trees.
- **Device: GPU, a frame without an Area lamp:** the same picture, bitwise
  (the Translucent line's operands are the same numbers for every other
  lamp); its shader text differs in that one line, so its passes compile
  once more after the update.
- **Device: GPU, a frame with an Area lamp:** the lamp's form factor
  changes in its last bits, to the CPU's; under the Translucent model the
  picture changes outright (section 7).
- **`hal_lights`** is 8 texels wider per rectangular Area lamp and 18 per
  round one. Texels 0 to 15 of every lamp are the bytes they were.
- No setting is new, no file changes meaning, no frame that shaded on the
  card is refused or the reverse.
- The 1.89.0 identity pins did not run on either tree: they need
  `halcyon-1.89.0.zip` beside the package, which is not in the repository
  and was not on this machine. Each says so loudly: those are the 32
  failing checks of both runs.

## Not proven, and what is left

- **No hardware driver has compiled this.** Mesa's compiler honours
  `precise` and its +, - and * are correctly rounded; NVIDIA's, AMD's and
  Intel's compilers and Blender's Vulkan road (GLSL to SPIR-V, where
  `precise` becomes NoContraction) have not seen the text. (Mesa's own
  hardware drivers share the front end and the optimiser that ran here,
  not their back ends, and no back end of theirs ran.) If one of them
  drops the low words the lamp is drawn in the float32 class (5e-07 of its
  peak for an ordinary lamp, without the driver's acos), which is nearer
  the CPU than 1.94.1 was on Mesa; the Self Test's new section says which
  it is, and that line is the report to ask for. Blender's Metal backend
  has not run any of this engine's `precise` text.
- **Blender itself did not run.** The passes were handed to Mesa by a
  runner that binds what `gpu/shade.simulate` binds; `gpu/device`'s
  CreateInfo road, its declaration stripping and the upload of the wider
  `hal_lights` row were exercised on the fake device only.
- **The cost on hardware** is not measured (section 8).
- **The view vector and a driver's normalize** are open (section 9).

## Appendix: the GLX runner

How the llvmpipe figures were made, for whoever needs the next ones. Two
files, as they ran; neither is part of the add-on or of the suite (the
suite must run where there is no driver). The first is a GLX pbuffer
context on Xvfb over ctypes, with no bindings and no headers: the driver
compiles a fragment, float textures go in, an RGBA32F target comes out.
The second hands it a plan's material passes with what
`gpu/shade.simulate` binds. Run as `xvfb-run -a python3 probe.py` with the
repository importable as `halcyon`; `glGetString(GL_RENDERER)` must say
what it ran on (here `llvmpipe (LLVM 20.1.2, 256 bits)`, `4.5 (Core
Profile) Mesa 25.2.8`). Rows are bottom first on both sides, so the
readback is the simulator's array without a flip. One trap is marked in
the text: creating a texture binds it to the active unit, so all of a
draw's textures are created before any is bound.

`glrun.py`:

    """A headless OpenGL runner over ctypes (GLX pbuffer on Xvfb, Mesa): compiles
    a fragment shader with the driver's own compiler, binds float textures and
    uniforms, draws a full-screen triangle into an RGBA32F target and reads it
    back. No Blender: this is the driver's GLSL compiler and rasteriser alone."""
    import ctypes as C
    import ctypes.util
    import numpy as np

    X = C.CDLL('libX11.so.6')
    GL = C.CDLL('libGL.so.1')

    X.XOpenDisplay.restype = C.c_void_p
    X.XOpenDisplay.argtypes = [C.c_char_p]
    GL.glXChooseFBConfig.restype = C.POINTER(C.c_void_p)
    GL.glXChooseFBConfig.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int)]
    GL.glXGetProcAddress.restype = C.c_void_p
    GL.glXGetProcAddress.argtypes = [C.c_char_p]
    GL.glXCreatePbuffer.restype = C.c_ulong
    GL.glXCreatePbuffer.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_int)]
    GL.glXMakeContextCurrent.restype = C.c_int
    GL.glXMakeContextCurrent.argtypes = [C.c_void_p, C.c_ulong, C.c_ulong, C.c_void_p]
    GL.glGetString.restype = C.c_char_p
    GL.glGetString.argtypes = [C.c_uint]

    GLX_DRAWABLE_TYPE, GLX_PBUFFER_BIT, GLX_RENDER_TYPE, GLX_RGBA_BIT = 0x8010, 0x0004, 0x8011, 0x0001
    GLX_PBUFFER_WIDTH, GLX_PBUFFER_HEIGHT = 0x8041, 0x8040
    GLX_CONTEXT_MAJOR, GLX_CONTEXT_MINOR, GLX_CONTEXT_PROFILE, GLX_CORE = 0x2091, 0x2092, 0x9126, 0x0001

    _state = {}


    def fn(name, restype, *argtypes):
        addr = GL.glXGetProcAddress(name.encode())
        if not addr:
            raise RuntimeError('no ' + name)
        return C.CFUNCTYPE(restype, *argtypes)(addr)


    def context(major=4, minor=5):
        if 'ctx' in _state:
            return _state
        dpy = X.XOpenDisplay(None)
        if not dpy:
            raise RuntimeError('no X display (run under xvfb-run)')
        att = (C.c_int * 5)(GLX_DRAWABLE_TYPE, GLX_PBUFFER_BIT, GLX_RENDER_TYPE, GLX_RGBA_BIT, 0)
        nfb = C.c_int(0)
        fbs = GL.glXChooseFBConfig(dpy, 0, att, C.byref(nfb))
        if not fbs or nfb.value == 0:
            raise RuntimeError('no fbconfig')
        create = fn('glXCreateContextAttribsARB', C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.POINTER(C.c_int))
        catt = (C.c_int * 7)(GLX_CONTEXT_MAJOR, major, GLX_CONTEXT_MINOR, minor, GLX_CONTEXT_PROFILE, GLX_CORE, 0)
        ctx = create(dpy, fbs[0], None, 1, catt)
        if not ctx:
            raise RuntimeError('no context')
        patt = (C.c_int * 5)(GLX_PBUFFER_WIDTH, 16, GLX_PBUFFER_HEIGHT, 16, 0)
        pb = GL.glXCreatePbuffer(dpy, fbs[0], patt)
        if not GL.glXMakeContextCurrent(dpy, pb, pb, ctx):
            raise RuntimeError('make current failed')
        _state.update(dpy=dpy, ctx=ctx, pb=pb)
        _state['version'] = GL.glGetString(0x1F02).decode()
        _state['renderer'] = GL.glGetString(0x1F01).decode()
        _state['glsl'] = GL.glGetString(0x8B8C).decode()
        return _state


    _F = {}


    def g(name, restype, *argtypes):
        if name not in _F:
            _F[name] = fn(name, restype, *argtypes)
        return _F[name]


    GLuint, GLint, GLenum, GLsizei, GLfloat = C.c_uint, C.c_int, C.c_uint, C.c_int, C.c_float


    def compile_shader(kind, src):
        sh = g('glCreateShader', GLuint, GLenum)(kind)
        b = src.encode()
        arr = (C.c_char_p * 1)(b)
        ln = (GLint * 1)(len(b))
        g('glShaderSource', None, GLuint, GLsizei, C.POINTER(C.c_char_p), C.POINTER(GLint))(sh, 1, arr, ln)
        g('glCompileShader', None, GLuint)(sh)
        ok = GLint(0)
        g('glGetShaderiv', None, GLuint, GLenum, C.POINTER(GLint))(sh, 0x8B81, C.byref(ok))
        if not ok.value:
            buf = C.create_string_buffer(65536)
            g('glGetShaderInfoLog', None, GLuint, GLsizei, C.POINTER(GLsizei), C.c_char_p)(sh, 65536, None, buf)
            raise RuntimeError('compile: ' + buf.value.decode(errors='replace'))
        return sh


    VS = '''#version 430 core
    out vec2 vUV;
    void main()
    {
        vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
        vUV = p;
        gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    }
    '''


    def program(fs_src, header='#version 430 core\n'):
        context()
        vs = compile_shader(0x8B31, VS)
        fs = compile_shader(0x8B30, header + fs_src)
        pr = g('glCreateProgram', GLuint)()
        g('glAttachShader', None, GLuint, GLuint)(pr, vs)
        g('glAttachShader', None, GLuint, GLuint)(pr, fs)
        g('glLinkProgram', None, GLuint)(pr)
        ok = GLint(0)
        g('glGetProgramiv', None, GLuint, GLenum, C.POINTER(GLint))(pr, 0x8B82, C.byref(ok))
        if not ok.value:
            buf = C.create_string_buffer(65536)
            g('glGetProgramInfoLog', None, GLuint, GLsizei, C.POINTER(GLsizei), C.c_char_p)(pr, 65536, None, buf)
            raise RuntimeError('link: ' + buf.value.decode(errors='replace'))
        return pr


    def texture(arr):
        """A float32 array as a NEAREST, clamped texture: (H, W) R32F, (H, W, 4) RGBA32F."""
        a = np.ascontiguousarray(np.asarray(arr, np.float32))
        tex = GLuint(0)
        g('glGenTextures', None, GLsizei, C.POINTER(GLuint))(1, C.byref(tex))
        g('glBindTexture', None, GLenum, GLuint)(0x0DE1, tex.value)
        if a.ndim == 2:
            ifmt, fmt = 0x822E, 0x1903
            h, w = a.shape
        else:
            if a.shape[2] == 3:
                a = np.ascontiguousarray(np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float32)], 2))
            ifmt, fmt = 0x8814, 0x1908
            h, w = a.shape[:2]
        g('glPixelStorei', None, GLenum, GLint)(0x0CF5, 1)
        g('glTexImage2D', None, GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, C.c_void_p)(
            0x0DE1, 0, ifmt, w, h, 0, fmt, 0x1406, a.ctypes.data_as(C.c_void_p))
        tp = g('glTexParameteri', None, GLenum, GLenum, GLint)
        tp(0x0DE1, 0x2801, 0x2600); tp(0x0DE1, 0x2800, 0x2600)
        tp(0x0DE1, 0x2802, 0x812F); tp(0x0DE1, 0x2803, 0x812F)
        return tex.value


    def draw(pr, w, h, textures=None, uniforms=None):
        """Draw one full-screen triangle with `pr` into a fresh (h, w) RGBA32F
        target; returns the (h, w, 4) float32 readback (row 0 = bottom, as GL)."""
        fbo = GLuint(0)
        g('glGenFramebuffers', None, GLsizei, C.POINTER(GLuint))(1, C.byref(fbo))
        g('glBindFramebuffer', None, GLenum, GLuint)(0x8D40, fbo.value)
        tgt = texture(np.zeros((h, w, 4), np.float32))
        g('glFramebufferTexture2D', None, GLenum, GLenum, GLenum, GLuint, GLint)(0x8D40, 0x8CE0, 0x0DE1, tgt, 0)
        st = g('glCheckFramebufferStatus', GLenum, GLenum)(0x8D40)
        if st != 0x8CD5:
            raise RuntimeError(f'fbo incomplete {st:#x}')
        g('glViewport', None, GLint, GLint, GLsizei, GLsizei)(0, 0, w, h)
        g('glUseProgram', None, GLuint)(pr)
        loc = g('glGetUniformLocation', GLint, GLuint, C.c_char_p)
        # create every texture first (creating one binds it to the active unit)
        made = []
        for name, arr in (textures or {}).items():
            l = loc(pr, name.encode())
            if l < 0:
                continue
            made.append((l, texture(arr) if not isinstance(arr, int) else arr))
        for unit, (l, t) in enumerate(made):
            g('glActiveTexture', None, GLenum)(0x84C0 + unit)
            g('glBindTexture', None, GLenum, GLuint)(0x0DE1, t)
            g('glUniform1i', None, GLint, GLint)(l, unit)
        g('glActiveTexture', None, GLenum)(0x84C0 + len(made))
        for name, v in (uniforms or {}).items():
            l = loc(pr, name.encode())
            if l < 0:
                continue
            v = np.atleast_1d(np.asarray(v, np.float32))
            if v.size == 1:
                g('glUniform1f', None, GLint, GLfloat)(l, float(v[0]))
            elif v.size == 2:
                g('glUniform2f', None, GLint, GLfloat, GLfloat)(l, *map(float, v))
            elif v.size == 3:
                g('glUniform3f', None, GLint, GLfloat, GLfloat, GLfloat)(l, *map(float, v))
            else:
                g('glUniform4f', None, GLint, GLfloat, GLfloat, GLfloat, GLfloat)(l, *map(float, v[:4]))
        vao = GLuint(0)
        g('glGenVertexArrays', None, GLsizei, C.POINTER(GLuint))(1, C.byref(vao))
        g('glBindVertexArray', None, GLuint)(vao.value)
        g('glDisable', None, GLenum)(0x0BE2)
        g('glDrawArrays', None, GLenum, GLint, GLsizei)(0x0004, 0, 3)
        out = np.zeros((h, w, 4), np.float32)
        g('glReadBuffer', None, GLenum)(0x8CE0)
        g('glClampColor', None, GLenum, GLenum)(0x891C, 0)
        g('glReadPixels', None, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, C.c_void_p)(
            0, 0, w, h, 0x1908, 0x1406, out.ctypes.data_as(C.c_void_p))
        err = g('glGetError', GLenum)()
        if err:
            raise RuntimeError(f'GL error {err:#x}')
        return out

`glsim.py`:

    """gpu/shade.simulate's material passes on a real driver (Mesa llvmpipe through
    glrun): the SAME pass sources and the SAME packed textures and uniforms the
    simulator hands its front end, compiled by the driver's GLSL compiler and
    drawn into an RGBA32F target. Primary frame only (no sweeps, fog readback or
    sky): what is compared is the covered pixels of the material passes."""
    import numpy as np
    import glrun as G
    from halcyon.gpu import shade as GSH
    from halcyon.core.texture import Texture


    def gl_frame(job, gbuf, passes, atlases, patch=None, stats=None):
        h, w = gbuf.tri.shape
        ids, attrs, side, tris, tside = GSH._textures(job, gbuf)
        tex = {'hal_gb_ids': ids, 'hal_gb_attrs': attrs, 'hal_gb_tris': tris}
        for sname, entry in (atlases or {}).items():
            if sname.startswith('__'):
                continue
            tex[sname] = np.asarray(entry[1]())
        out = np.zeros((h, w, 3), np.float32)
        hit = np.zeros((h, w), bool)
        import time
        for mat_id, name, src, binds in passes:
            if binds.get('prepasses') or binds.get('textures') or binds.get('textures_mip') \
                    or binds.get('textures_sat') or binds.get('textures_lod') or binds.get('needs_uvgrad') \
                    or binds.get('needs_wirescreen') or binds.get('vlight'):
                raise RuntimeError(f"'{name}' needs a binding this runner does not make")
            if patch is not None:
                src = patch(src)
            t = time.time()
            pr = G.program(src)
            tc = time.time() - t
            uni = {'hal_attr_side': float(side), 'hal_slot_count': 4.0, 'hal_tri_side': float(tside),
                   'hal_eye': np.asarray(job.eye, np.float32), 'hal_time': float(getattr(job.scene, 'time', 0.0)),
                   'hal_frame': float(getattr(job.scene, 'frame', 0)), 'hal_spass': float(GSH._sample_pass(job)),
                   'hal_mrow': float(binds.get('mat_row', 0))}
            for cn, cv in GSH._cam_uniforms(job).items():
                uni[cn] = np.asarray(cv, np.float32)
            t = time.time()
            got = G.draw(pr, w, h, tex, uni)
            td = time.time() - t
            if stats is not None:
                stats.append((name, len(src), tc, td))
            keep = got[:, :, 3] > 0.5
            out[keep] = got[:, :, :3][keep]
            hit |= keep
        return out, hit

A probe is then the suite's own recipe with one more line:

    passes, why, atlases = GSH.plan_frame(job, g)
    img, _hit = GSH.simulate(job, g, passes, atlases)      # the simulator
    drv, _hit = glsim.gl_frame(job, g, passes, atlases)    # the driver

and a contour alone is `GM.area_kit(c) + GM._area_function(0, lamp, c)`
with a `main` that reads `P` and `N` from two float textures at
`ivec2(gl_FragCoord.xy)`.

## Files

`gpu/material.py` (`AREA_DD_ATAN`, `AREA_TAIL_HEAD`, `_dd_split`,
`_dd_lit`, `area_dd_values`, `_area_kit_text`, `AREA_TX_TEXT`, `area_kit`,
`_area_function`; `light_tail_layout`, `area_face_texels`,
`pack_light_texels`; the assembler's call of the kit; the layout comment),
`gpu/glsl_shading.py` (the Translucent line and the note above
`DISPATCH`), `selftest.py` (`area_form_factor`, registered in the
operator), `core/lights.py` (two comments), `tests/test_r258_area_double.py`
(new), `tests/test_r254_area_contour.py`, `tests/test_r254_area_cpu.py`,
`tests/test_r254_map_gpu.py`, `tests/test_r254_map_soft.py`,
`tests/test_r254_ray_road.py`, `tests/test_r254_shader_size.py`,
`tests/test_render.py` (the pins of section 10), `tests/run_all.py`,
`version.py`, `__init__.py`, `blender_manifest.toml`, `README.md`,
`ROADMAP.md`, `CHANGELOG.md`, this file.
