# R257 -- the GPU device interpolates with the rasteriser's own third barycentric

The brief: "Decide, and if right implement, that Halcyon's GPU device
interpolates with the rasteriser's **stored third barycentric** instead of
one rebuilt as `1 - b0 - b1`." It names three divergences that share the
cause (sections 8 and 9 of `docs-dev/r256/principled.md`), says why the
change is not one line (the layout is a contract between
`gpu/gbuffer.pack_ids`, the compute kernel of `gpu/craster.py` and the
real-time road's geometry pass), and asks that every pin on those last bits
be found first.

**The decision: it is right, and it is done.** The device now reads the
three barycentrics the rasteriser stored, on every road that produces them.
The three divergences are gone (the widest of their frames is 1.8e-06 from
the CPU's, the bar is 1e-4). A wider sweep found the same three kinds on
118 of 501 looks, and none of those has a pixel past the bar now (section
5). On the way a second cause of the same last bit turned up in the compute
kernel, one statement, and is fixed with it (section 3).

**Roads checked, and the one that was not.** Everything here was measured
headless: the CPU device through `core/render.render`, the GPU device
through `tests/fakedevice` (the strict GLSL front-end's simulator, float32,
behind the driver's own rules), the compute kernel through
`gpu/craster.simulate_raster`, which runs the kernel's own text in the same
front-end. **No Blender and no graphics card were available. Not one line of
this round has run on a driver, hardware or software.** What that leaves
open is under "Not proven, and what is left".

Machine: Linux on x86-64, four cores, Python 3.13.18, NumPy 2.5.3. The
repository's CI then ran the suite on Linux, Windows and macOS (arm64), and
what macOS found is section 8. "HEAD" is ca3bb01 (1.94.0, R256), the commit
this branch starts from. Frames are the suite's
demo scene (Floor, Ball, Box) at 64 x 48 unless a line says otherwise, and
"apart" is the largest difference of any channel of any pixel between the
CPU device's frame and the GPU road's.

## 1. What was wrong

The passes of the GPU device read one texture for the geometry under a
pixel, `ids = (b0, b1, b2, triangle)`, and interpolate every attribute as
`a * b0 + b * b1 + c * b2`: position, normal, uv, painted colour. The CPU's
shading does the same sum with the three barycentrics its rasteriser stored
(`core/raster.fill`: `b = p0 * bw0 + p1 * bw1 + p2 * bw2`).

The texture's third channel was not that `b2`. `pack_ids` wrote
`1 - b0 - b1`, and in float32 that is a different number:

| frame | covered pixels | stored `b2` is not `1 - b0 - b1` | at most |
| --- | --- | --- | --- |
| 64 x 48 | 1,890 | 1,429 | 1.3e-07 |
| 96 x 72 | 4,263 | 3,315 | 1.2e-07 |
| 160 x 120 | 11,844 | 9,050 | 1.2e-07 |

Three covered pixels in four. On those pixels everything the device
interpolated sat a last bit beside the CPU's: the position the pass
rebuilds differed from the CPU's on 1,275 of the 1,890 pixels (by 9.5e-07
at most), the normal on 519. Nothing shows a last bit until something
downstream turns it into a decision:

- **A texel edge.** R256 found three pixels up to 1.4 apart under Vertex
  Snapping with an image texture and guessed at a texel border without
  looking. It is one. Snapped corners put pixel centres on exact fractions
  of a triangle, and at each of the three pixels one uv coordinate lands on
  the edge of a texel of the 64 x 64 checker:

  | pixel | stored `b2` | rebuilt | the uv coordinate | texel, stored | texel, rebuilt |
  | --- | --- | --- | --- | --- | --- |
  | (24, 20) | 0.50143415 | 0.5014342 | v: 0.24999999 / 0.25 | row 15 | row 16 |
  | (21, 31) | 0.50120205 | 0.5012021 | u: 0.74999994 / 0.75 | column 47 | column 48 |
  | (29, 32) | 0.0 | -5.96e-08 | u: 0.0 / -2.5e-09 | column 0 | column 63 (wrapped) |

  The third row is the plainest: the pixel sits on a triangle's edge, the
  stored weight is exactly zero, and the subtraction gives a negative one.
- **A rounding to 8 bits.** The combines that shade at the corners and
  round their texel to 8 bits turn the last bit of an interpolated value
  into a whole step (0.0039) wherever the value sits on a rounding edge:
  a filtered texel under JAGUAR_CRY, DECAL_ALPHA, N64_BLENDRGBA,
  PS1_MODULATE or SATURN_ADD, and R256's painted Metallic over a Base Color
  of 0.3 (0.3 x 255 = 76.5).

The fog suite had counted the same residue since 1.90.0 and named whose it
was: "the fragment's P is the CPU's P within one ULP -- the residue is
pack_ids' third barycentric 1-x-y versus the rasteriser's own z (counted;
the raster pack's line to close)". `ROADMAP.md` carried it as an open item
of the raster pack. This round closes that line.

## 2. Why the answer is yes

1. **It is the CPU's own number.** The house rule is that the GPU device
   draws the CPU device's picture. The CPU interpolates with the stored
   three; a device that interpolates with another third cannot be the same
   bits except by accident.
2. **Every other producer of the layout already carried the stored value.**
   The screen-linear set (`pack_ids_lin`, whose docstring gives the reason:
   "all three, no recomputation: the warp must be the CPU's warp bit for
   bit at the interpolation inputs"), the transparent layers
   (`gpu/shade._fragment_ids`) and the ray hits (`_secondary_ids`) hand the
   passes three numbers as their source computed them. So do the slices of
   the device that run on the CPU (the material evaluator, the ray context,
   the uv-gradient fields), which read `gbuf.bary` whole. The opaque
   frame's pack was the one place that rebuilt.
3. **The channel is free.** The texture already has the third float. No
   format, no upload, no fetch and no line of any pass's GLSL changes: the
   passes read `ids.rgb` as before.
4. **Nothing reads the old value for what it was.** No pass reads the
   barycentrics of a texel whose triangle id is negative, and no pass
   relies on the three summing to exactly one (the stored three sum to one
   within 1.2e-07).
5. **The measurements agree**: sections 4 to 7. Nothing in the sweep got
   worse by more than float noise. In the suite no check changed its
   verdict; 28 printed figures rose inside their bars, 13 of them rows of
   the Area lamp, whose own term is not the CPU's bits on either tree, and
   they are looked at in section 7.

The cost is what the brief says it is: the last bits of every frame the GPU
device draws move. In the sweep of section 5, 387 of 501 GPU-device frames
are different bits than on HEAD. They are closer to the CPU's or the same
distance within noise, and Device: CPU does not move at all.

## 3. What changed

One layout, three writers and two readers. They move together.

**`gpu/gbuffer.py`.** `pack_ids` copies `gbuf.bary` into the first three
channels, as `pack_ids_lin` always has for the screen-linear set.
`cpu_reconstruct`, the CPU mirror of the G-buffer reader, reads the stored
third too. A texel no triangle covers now carries the G-buffer's own zeros
there, `(0, 0, 0, -1)`, where the rebuilt form wrote `z = 1`; that is also
what the compute kernel and the real-time road's clear have always written,
so the three agree on empty texels for the first time.

**`gpu/craster.py`, the compute kernel.** Two statements of
`hal_raster_resolve`:

- `ids = vec4(b.x, b.y, b.z, ba.w)`, where the third was
  `1.0 - b.x - b.y`. `aux.z` still carries `b.z`, where `gbuffer_into` has
  always read it, so nothing downstream of the readback changes shape.
- `l2 = e2f * inv_area`, with `inv_area = 1.0 / ar`, where it was
  `l2 = e2f / ar`. This is the second cause. The comment above the line
  said "the CPU's way: e2*inv_area", and the fill and the kernel's own
  pixel walk both multiply by the reciprocal; the resolve divided. A
  quotient and a product by the reciprocal are not the same float32
  result, and `invw` carries the difference into all three barycentrics:

  | frame | covered | kernel differs from the fill, perspective set (b0 / b1 / b2) | screen-linear set | after |
  | --- | --- | --- | --- | --- |
  | 64 x 48 | 1,890 | 379 (120 / 122 / 279) | 452 | 0 and 0 |
  | 96 x 72 | 4,263 | 491 (173 / 167 / 353) | 586 | 0 and 0 |
  | 160 x 120 | 11,844 | 2,352 (670 / 678 / 1,808) | 2,812 | 0 and 0 |

  So the kernel's comment "byte for byte what pack_ids packs", and the
  brief's "carries the CPU's own third barycentric in aux", were true to
  one float step and not to the bit. It matters for the decision: on a
  driver with the compute rasteriser on, the G-buffer the passes read is
  the kernel's, read back. With `pack_ids` fixed and this line left, that
  road would still have interpolated one step beside the CPU on a fifth of
  the covered pixels. With both, the kernel's ids image is byte for byte
  `pack_ids` of the CPU fill's own G-buffer in the simulator, empty texels
  included, and so is every one of the 23 kernel-against-fill comparisons
  the suite already made (demo scene, both cull modes, mixed winding, exact
  depth ties, near-plane clipping, the depth encodings, Painter's, jitter):
  each measured 1.19e-07 (one 5.96e-08) under a bar of 1e-5, and each
  measures 0 now. That is on x86-64; on arm64 two of the 23 are one float
  step apart on clipped triangles, for a reason in the CPU fill itself
  (section 8).
- The tie referral's replay (`raster_into_gbuffer`) patched `ids.xy`,
  `ids.w` and `aux` at a replayed pixel. It patches `ids.z` too.
- `simulate_raster` takes `images=`, a dict that receives the kernel's
  outputs as the driver's images hold them. The tuple it returns never
  showed `ids.z`, so there was no way to hold the ids image against the
  pack.

**`gpu/realtime.py`, the real-time road.** Its geometry pass let the
hardware interpolate a one-hot corner vector and wrote
`vec4(hal_b.x, hal_b.y, 1.0 - hal_b.x - hal_b.y, id)`. It writes
`vec4(hal_b, id)`: the interpolant's third component is the hardware's own
third barycentric, the analogue of the stored one. The two passes (the
perspective set and the screen-linear set) now differ in the interface
qualifier alone. `simulate_mesh_pass`, the fake device's twin of the pass,
hands over `gb.bary` verbatim, which is what keeps a replayed frame the
standard road's bit for bit (`test_r255_realtime`, `test_c1`).

**`selftest.py`** (runs in Blender, on the user's driver; not run here). The
compute section compared the kernel's ids image with a third rebuilt from
the fill's G-buffer. It compares with the G-buffer's own three, and prints
one more line: on how many covered pixels the driver's barycentrics differ
from `fill()` in any bit. That count is the field instrument for what this
round could only run in the simulator.

Not changed: no GLSL of any pass (`gpu/gbuffer.GLSL` is the same text, so
no pass's source, hash or size moves), no texture format, no setting, no
file's meaning, nothing under `core/`.

## 4. The three cases

`tests/test_r257_barycentric.py`, section F. HEAD is the tree before this
round, same script, same machine.

| case | HEAD | this tree |
| --- | --- | --- |
| Vertex Snapping, an image texture: Halcyon Shader, Diffuse BSDF, Principled BSDF | 1.39 apart on 3 pixels, all three | 1.8e-06, 1.2e-07, 1.4e-06 |
| ... a Principled BSDF with its maps | 1.10 on 3 pixels | 1.7e-06 |
| ... whole-pixel vertices (Subpixel Precision: Integer), no snapping | 1.39 on 3 pixels | 1.8e-06 |
| ... Vertex Snapping under fog | 0.47 on 3 pixels | 6.6e-07 |
| a filtered texture under a corner-rate combine: 8 models, Bilinear and Trilinear (16 frames) | 14 frames carry a step: 0.0039 on 1 or 2 pixels, SATURN_ADD 0.032, SEGA_MODEL3 0.031 | 0 on all 16 |
| a Principled Metallic on a painted layer's Alpha, PS1_MODULATE, 14 painted layers | 7 layers carry an 8-bit step | 0 on all 14 |
| ... N64_COMBINE, 14 painted layers | 8 layers | 0 on all 14 |

Every frame shades on the driver's road on both trees (`engaged`).

## 5. The sweep

The three cases are three looks. To see how wide the cause reached, and
whether the change costs anything elsewhere, 501 looks were rendered on
both devices on both trees: every one of the 59 light models, two filters
(Nearest, Bilinear), snapping off and on, on a Halcyon Shader with an image
(236 frames); seventeen other dials on the same material (Trilinear,
N64 3-point, Shading Rate Vertex and Face, REYES rates 4 and 16 with and
without snapping, affine texturing, the subpixel precisions, snap grids 2
and 4, a 16-bit z-buffer, fog); a Diffuse BSDF, a Principled BSDF and a
Principled BSDF with its maps under both filters and snapping (12); and the
painted-Metallic material under every model on four painted layers (236).

| | HEAD | this tree |
| --- | --- | --- |
| CPU-device frames that are the same bits on both trees | | **501 of 501** |
| GPU-device frames with a pixel past 1e-4 from the CPU's | 118 (255 pixels) | **0** |
| widest GPU-device frame | 1.69 | 4.8e-06 |
| GPU-device frames at exactly 0 from the CPU's | 109 | 225 |
| ... within 1e-6 | 230 | 413 |
| ... within 1e-5 | 303 | 501 |
| frames refused by name (SUPERFX_PLOT, DS_FIXED with the painted layer), the CPU's bits | 12 | 12 |

The 118 are the brief's three kinds, wider than its lists:

- Vertex Snapping with a Nearest image: **57 of the 59 models** on a Halcyon
  Shader (3 pixels each, up to 1.69), the Diffuse BSDF, the Principled BSDF
  with and without its maps, the fogged frame, and whole-pixel vertices
  without snapping.
- A Bilinear texture under a corner-rate combine: **16 models**, not five
  (DECAL_ALPHA, GX_LIGHT, JAGUAR_CRY, N64_BLENDRGBA, N64_COMBINE, N64_SHADE,
  PS1_MODULATE, PS2_HIGHLIGHT, the three RENDERWARE models, S22_MODULATE,
  SATURN_ADD, SEGA_MODEL2, SEGA_MODEL3, THREEDO_PIXC), and two more with
  snapping on.
- The painted Metallic: **12 models**, not two (ADD8_COMBINE, DECAL_ALPHA,
  JAGUAR_CRY, N64_BLENDRGBA, N64_COMBINE, N64_SHADE, PS1_MODULATE,
  PS2_HIGHLIGHT, the three RENDERWARE models, S22_MODULATE), 38 frames.

No frame of the sweep is farther from the CPU's by more than float noise:
eleven frames' widest gap grew, each by one or two float steps (the largest
from 4.8e-07 to 6.0e-07, flat-shaded models), and 387 of the 501 GPU-device
frames are different bits than on HEAD.

Frames that were inside the bar came closer too: N64 3-point filtering
6.2e-05 to 8.3e-07, Trilinear 1.5e-05 to 8.3e-07, affine texturing 6.4e-06
to 9.5e-07, a 16-bit z-buffer 6.4e-06 to 9.5e-07.

The REYES rates were in the sweep because `core/reyes` floors a product of
the third barycentric on both devices, so a last bit could pick another
cell. No frame showed one: the four REYES frames are 1.9e-06 from the CPU's
on both trees.

## 6. The fog suite, which had the residue pinned

`tests/test_r251_lighting_fog.py` measures the device's fog against the
CPU's on the pass's own numbers. On this tree:

| what | HEAD | this tree |
| --- | --- | --- |
| the fragment's P against the CPU's P (96 x 72) | 2,969 of 4,263 pixels differ, 9.5e-07 at most | **0 of 4,263** |
| the pass's fog depth against the CPU's | 1.9e-06 | **0** |
| the frame with fog in the pass against the CPU's fog over the same shading, the 15 rows of smooth fog curves | 1.5e-07 to 2.6e-06 | **0 on every row** |

The rows whose fog quantises were bitwise already (the rounding absorbed
the bit); the smooth ones sat under a bar of 4e-6 that the suite called the
"P-ULP bar". That bar is 0.0 now (section 7).

## 7. What moved in the suite, and the pins

The full suite was run on HEAD and on this tree and the two logs were
compared check by check, figures included, so that a pin whose number moved
is found whether or not it failed.

| run | pass | fail |
| --- | --- | --- |
| HEAD | 15,933 | 32 |
| this tree's engine, HEAD's tests | 15,933 | the same 32 |
| this tree as committed (the pins below, the new module, section 8's restatement) | 15,992 | the same 32 |

The 32 are one check in 32 places, "the 1.89.0 zip is beside the package"
(see Neutrality). With the engine changed and no test touched, **no check
changed its verdict**, and the figure printed beside 768 checks moved:

| | checks |
| --- | --- |
| every figure that moved is smaller | 723 |
| ... of which to exactly zero | 232 |
| a figure is larger, inside its bar | 28 |
| only the order of a printed set, or a timing | 17 |

The largest that came down, beside the fog rows of section 6 and the
kernel rows of section 3:

- A summed-area texture at 1:1 boxes had **one pixel 0.28 from the CPU's**
  that its test allowed by name ("a uv ULP of the frame pass flips a
  one-texel box"), and a frame with two such images one at 0.14. Both
  frames are 6.0e-06.
- N64 3-point filtering with mips and sharpening: 4.5e-03 (bar 6e-3) to
  6.0e-06. N64_COMBINE at the vertex rate: one 8-bit step, 3.9e-03, to 0.
- Procedural textures' twins: Tiles 1.9e-03 to 1.2e-06, Perlin Marble
  1.2e-04 to 1.1e-06, Charcoal in View space 0.00024 to 0.00000 (as
  printed).
- Mapped soft shadows of POINT, SPOT and SUN lamps: all ten rows read
  0.000000 (nine sat at 1e-06 to 1.0e-04).
- The console light units and presets ("the simulator frame is the CPU
  frame"): 26 of 29 rows from 1.8e-07 to 2.6e-05 down to 0.

**Pins changed, each because the reason it was set for is gone:**

- `tests/test_r251_lighting_fog.py`. `P_ULP_BAR` was 4e-6, "the one-ULP P of
  pack_ids' 1-x-y"; it is 0.0, and the checks that read it say "bitwise".
  `test_f000_fog_depth_is_the_cpus` held the fragment's P within 2e-6 of
  the CPU's and counted the residue; it now requires zero differing pixels,
  and still prints where a rebuilt third would differ (3,315 pixels).
  `SMOOTH_ROWS`, the list of rows that needed the bar, is gone.
- `tests/test_render.py`, `test_the_compute_rasteriser_is_fill`. "bary to
  the ulp" (`< 1e-5`) is "bary bit for bit" (`== 0`) on its six scenes. The
  reconstruction block assembled a kernel ids image by hand with a rebuilt
  third; it takes the kernel's own images through the new door, requires
  the rebuilt G-buffer's barycentrics to be the fill's bits (was `< 1e-5`),
  and adds one check: the ids image is what `pack_ids` packs from it.
- `tests/test_r251_raster.py`, `_twin`. "barycentrics agree to the ulp
  (< 1e-5)" is "the fill's bit for bit" on the 17 kernel twins of the
  raster pack.
- Both of those "bit for bit" pins are stated by one helper,
  `tests/test_render._kernel_is_fill`, which holds a machine whose NumPy
  fuses the batched fill's sum to the bits off the clipped triangles and
  to two float steps on them (section 8). On x86-64 it is the bits
  everywhere, and the checks read as above.
- `tests/test_r251_texture.py`. Two allowances made for this cause are
  withdrawn: `frame_bar(..., allow_px=1)` on the summed-area frame ("all
  but at most 1 texel-edge pixel(s)") holds every pixel to the bar, and so
  does the two-image frame ("up to one texel-edge pixel").
- `tests/test_r254_map_soft.py`, `test_j_the_gpu_twin`. The bar for lamps
  other than Area is 1e-4 again. R254's soft search had raised it to 5e-4
  for a receiver on a tile border "on the road whose position differs in
  its last bits"; the position no longer does.

Every one of these is a pin made tighter. None was loosened, and none was
changed to make a failing check pass: before the edits above the changed
tree failed nothing HEAD did not.

**New:** `tests/test_r257_barycentric.py`, 10 tests, 58 checks, registered
in `tests/run_all.py`. On HEAD every one of the ten fails (36 failing
checks): P the pack and its readers, F the frames of section 4, K the
kernel (its ids image against the pack byte for byte, at defaults and under
snapping at 16 bits; the screen-linear image; a referral replay whose
marked pixels the stand-in driver wrecks first), T the real-time road (the
geometry pass's text run by the front-end; the fake hardware picture's
empty texels and third channel against the packed ids; and the twin's
picture, called directly, against the pack of its own fill byte for byte).

**Figures that rose, each inside its bar.** 28. Fifteen are small moves on
values under 2.5e-05 (the largest: a Smoke material's twin from 1.8e-05 to
2.2e-05). Thirteen belong to one family, the Area lamp, and those are the
ones to look at. The largest: `test_render`'s "soft-area rays: GPU shades
the CPU picture" (bar 6e-3) from 0.00058 to 0.00121, and
`test_r254_map_soft`'s "AREA size (2.0, 0.1)" (bar 6e-3) from 0.00198 to
0.00225.

That family was never the CPU's bits, and the cause is not the
barycentric: it is the Area lamp's own lighting term, which the two roads
do not compute to the same bits (the suite says so where it sets that bar:
"an AREA lamp's own lighting term differs by up to 3e-3 between the roads
with shadows off"). Checked here on the configuration of the first row: with
its shadows OFF the frame is 0.00051 from the CPU's on HEAD (27 pixels past
1e-4) and 0.00121 on this tree (35 pixels); a sized POINT lamp with the same
ray shadows is 3e-06 on both. So the ray walk agrees, and the lamp's term
disagrees at a few dozen ill-conditioned pixels whose membership changes
with the last bit of what it is handed. As a family it did not move away
from the CPU: of the 37 Area-lamp rows whose figure moved, 24 are smaller
and 13 larger (AREA size 0.5 from 0.00114 to 0.00049, an Area disk from
0.00077 to 0.00020, four lamp kinds at once from 0.00085 to 0.00042), and
over eight further Area-lamp configurations with ray shadows (1 to 16
samples, sizes 0.5 and 3) the pixels past 1e-4 are 443 on HEAD and 454 on
this tree and the summed gap 0.197 and 0.193. The term's own disagreement
is older than this round and is listed below.

## 8. What the first CI run found: arm64

The suite above ran on one machine. Pushed, it ran on six: Linux, Windows
and macOS, two Pythons each. Linux agreed with section 7 on both (the same
32 lines, NumPy 2.4.6 and 2.5.5). macOS, the only arm64 machine, failed
five checks that `main` does not fail there. Two were R255's and failed the
same way in that round's own macOS run, before this round existed
(`test_r255_realtime`: "triangle for triangle, barycentric for barycentric",
gap 9.3e-05, and the vertex-snap row of the replay). Three were this
round's, and each was a pin of mine that said more than is true on that
machine:

**The CPU fill has two forms of one sum, and arm64 rounds them apart.** The
loop fill writes a fragment's barycentrics as the sequential statement
`p0 * a + p1 * b + p2 * c`, and so does the kernel. `fill_batched` writes
the same sum as `np.einsum('nk,nkc->nc', P, bwt)`. On x86-64 NumPy's einsum
multiplies and then adds; an arm64 build fuses the two. With one-hot corner
weights every product is exact and the two forms are the same bits on any
machine. With fractional weights, which only a triangle the near plane
clipped has, the fused sum is one float step beside the sequential one.
That was shown here without an arm64 machine, by running the same six
frames with the fill's einsum replaced by a fused one:

| frame of `test_the_compute_rasteriser_is_fill` | clipped triangles (their pixels) | kernel against fill, einsum as on x86-64 | einsum fused | macOS, as CI printed it |
| --- | --- | --- | --- | --- |
| the demo scene | 1 (5,655) | 0 | 0 | 0 |
| back-face culling | 1 (5,655) | 0 | 0 | 0 |
| front-face culling | 1 (0) | 0 | 0 | 0 |
| mixed winding | 1 (5,655) | 0 | **5.96e-08 on 303 pixels** | **5.96e-08** |
| exact depth ties | 0 | 0 | 0 | 0 |
| near-plane clipped geometry | 10 (11,799) | 0 | **5.96e-08 on 934 pixels** | **5.96e-08** |

Every differing pixel is on a clipped triangle, in both frames. So the two
pins that failed ("mixed winding: bary bit for bit", "near-plane clipped
geometry: bary bit for bit") were wrong to ask for the bits there: on that
machine the CPU rasteriser's own two paths are a step apart on those
pixels, and the kernel sides with the loop. The pins now state the law for
both kinds of machine (`tests/test_render._kernel_is_fill`): the bits
wherever this NumPy's einsum is the sequential statement, which a probe
decides the way `core/raster._fetch_probe` decides its shortcut; elsewhere
the bits on every pixel off the clipped triangles, and two float steps on
them. The same helper states the kernel checks of the new module and the
17 twins of the raster pack, which happened to pass on macOS and were no
better founded. Run under the fused stand-in, all of them pass with the
second wording; on x86-64 they read "bit for bit" as before.

**`core/raster.py` is not changed.** Writing `fill_batched`'s sum as the
statement would make the CPU device's two paths agree on arm64 and would
move Device: CPU pictures there, which this round must not do; and the
einsum is on the fill's hot path. It is listed below.

**The third was a claim that was R255's to make.** The new module compared
the fake hardware picture of a recorded frame with the refine's packed ids
byte for byte. The twin projects the batch's un-indexed vertex array and
the refine the mesh's; on x86-64 the two projections are the same bits, on
arm64 they are not (910 texels differ), which is what R255's own check
measures as its gap of 9.3e-05. That part is not this round's and is not
this round's to pin. What is this round's, and holds on any machine, is now
what the test says: the empty texels are the same four numbers in both
pictures, the third channel is the fill's own, and (a new test, `t3`) the
twin called directly hands over byte for byte what `pack_ids` packs from
the G-buffer its own fill made. The count of covered texels that are the
packed bits is printed (all of them on x86-64).

Nothing was skipped or loosened to get there: on x86-64 every one of these
checks asks for exactly what it asked before, and on arm64 each asks for
the most that is true.

What ran where: Linux (Python 3.11 with NumPy 2.4.6, 3.13 with 2.5.5) and
Windows (3.13) fail exactly what `main` fails there and nothing of this
branch's; the ten new tests pass on all of them, and the kernel checks
read "bit for bit" there. The restated checks were run on x86-64 as it is
and under the fused stand-in, and then on arm64 by the macOS jobs of the
commit that carries them, on both Pythons: the probe took the fused law
(31 checks), all ten new tests pass, and the two frames print what the
stand-in predicted, 5.96e-08 on 303 pixels (mixed winding) and on 966
(near-plane clipped geometry; the stand-in had 934), none of them off a
clipped triangle. The other 29 kernel rows are 0 there. Against the
refine, 2,048 of the twin's 2,958 covered texels are the packed bits on
arm64, and all of them on x86-64. What macOS still fails that `main` does
not is the two R255 checks above; one check `main` fails there (the
resolve over the resident frame, within 6e-6) passes on this branch.

On Windows with Python 3.11 the suite does not finish on this branch: the
job runs until GitHub cancels it at six hours. It does the same on R255's
own branch, whose first commit this one carries, and finishes in 23
minutes on `main`. In R255's cancelled run the log stops in
`tests/test_render.py`, in the halo test after "Bolt Colour recolours the
bolts on their own". Not this round's, and not looked into here.

## 9. Found and not changed

- **An Area lamp's own lighting term on the driver's road** differs from
  the CPU's by up to 2.3e-03 on one or two covered pixels in a hundred
  (section 7), with shadows on or off. The cause is in the term, not in
  what it is handed: the position and the normal are the CPU's bits now.
  Inside the suite's bar (6e-3), and known to the suite; not this round's.
- **The five other divergences of R256's section 8** read the same on both
  trees: Radiosity at Shading Rate Vertex (0.095 on 386 pixels) and Face
  (0.129 on 561), ambient occlusion at Shading Rate Vertex (0.032 on 50),
  Normal Source: Face at Shading Rate Vertex (0.59 on 65) and under
  SEGA_MODEL3 (0.59 on 29), an image with an alpha channel on a Halcyon
  Shader's Diffuse Color under the three decal combines (0.84 to 0.87 on
  152), a vector output in a scalar socket (0.51 on 135). None shares this
  cause.
- **`hal_raster_resolve` still declares `float l2 = 1.0 - l0 - l1;`** before
  it assigns the product. The value is dead; the line is left so that the
  kernel's text changes in the two statements that matter and nowhere else.
- **On arm64 the CPU rasteriser's batched path stores a clipped triangle's
  barycentrics one float step from its loop path's** (section 8): NumPy's
  einsum fuses there. It is the CPU device's picture on that machine and it
  is older than this round. Whether the two paths should be one statement
  is a decision about Device: CPU on arm64.
- **Two checks of `test_r255_realtime` fail on macOS** in this branch as in
  R255's own run (section 8). The fake device's twin of the geometry pass
  and the refine project differently shaped vertex arrays, and an arm64
  BLAS does not give the two the same last bits.
- **On Windows with Python 3.11 the suite does not finish**, since R255
  (section 8). With Python 3.13 it does.

## Neutrality

- **Device: CPU does not move.** Nothing under `core/` is touched, and the
  501 CPU-device frames of the sweep are the same bits on both trees.
- **Device: GPU moves in its last bits on most frames**, toward the CPU's
  frame or by float noise (section 5). No frame that shaded on the card is
  refused now and none that was refused shades.
- The 1.89.0 identity pins of the R251 modules did not run on either tree:
  they need `halcyon-1.89.0.zip` beside the package, which is not in the
  repository and was not on this machine. Each says so loudly: those are
  the 32 failing checks of both runs, the same 32 that earlier rounds'
  write-ups record.

## Not proven, and what is left

- **Nothing here has run on a driver.** In the simulator the kernel's
  barycentrics are the fill's bits and the passes interpolate as the CPU
  does. A driver's compiler decides its own last bits: it may contract a
  multiply and an add, and it may turn `e * (1 / a)` into `e / a` or the
  reverse. The barycentrics a card stores are then its own to within a
  step, as they always were, and the self-test's new line prints on how
  many pixels. What the change does on a card, by the text the card
  compiles, is narrower and still worth having: the passes interpolate
  with the three numbers the rasteriser stored, whichever rasteriser that
  was, and no longer with a third that no rasteriser computed.
- **The real-time road on hardware** writes the hardware's third
  interpolant. Its three weights sum to one only as closely as the card
  interpolates, where the rebuilt third forced the sum. The road is a
  preview, held to its trial and audit bars (a barycentric gap of 0.02
  against the CPU's G-buffer; a pixel counts as different at 0.03 of a
  channel), which are unchanged; on the fake device its picture is the
  packed ids byte for byte.
- **The two statements of the kernel are new text for a driver**, of the
  kind it already compiles there (a product by a reciprocal, a vector's
  third component). No stage, image or uniform is new.
- **Blender's exporter was not run**, as in R256: the graphs are written the
  way `export.py` writes them.

## Files

`gpu/gbuffer.py` (`pack_ids`, `cpu_reconstruct`), `gpu/craster.py`
(`hal_raster_resolve`: the ids image and the third screen weight;
`simulate_raster`'s `images=`; the referral's patch; `gbuffer_into`'s
docstring), `gpu/realtime.py` (`_BARY`, `simulate_mesh_pass`),
`selftest.py` (the compute section's comparison and its new line),
`tests/test_r257_barycentric.py` (new), `tests/test_r251_lighting_fog.py`,
`tests/test_r251_raster.py`, `tests/test_r251_texture.py`,
`tests/test_r254_map_soft.py`, `tests/test_render.py` (the pins of section
7), `tests/run_all.py`, `version.py`, `__init__.py`,
`blender_manifest.toml`, `README.md`, `ROADMAP.md`, `CHANGELOG.md`, this
file.
