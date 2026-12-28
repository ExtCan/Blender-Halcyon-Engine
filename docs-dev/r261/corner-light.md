# R261 -- the corner light of a vertex- or face-rate pass is the CPU road's

The brief: "Make Halcyon's GPU device draw the CPU device's picture, or
refuse by name, in three cases where it engages today and draws another
picture. All were measured in 1.94.0's testing (R256) with Halcyon Shaders
on the simulator; they are older than that release." The three: **Radiosity**
at Shading Rate Vertex or Face or under a light model that shades at the
corners (0.027 to 0.13 from the CPU's frame on 32 to 561 pixels); **ambient
occlusion** at those rates (0.009 to 0.085 on 14 to 253 pixels); **Normal
Source: Face** at Shading Rate Vertex or under a corner-rate model (0.15 to
0.59 on 43 to 65 pixels; Shading Rate Face agrees). "The pixel rate agrees in
all three." And where to look: "Find which term each device applies at the
corners and which at the pixel."

The answer to that question is that no term is applied at a different place.
Both devices apply all three at the corners, and on both devices it is the
CPU that computes them. They differed in WHICH corners were lit together,
and a corner's light turned out not to be a function of the corner alone
(section 2). One cause for all three cases. The GPU device now makes the CPU
device's own corner-light call (section 3), and all three draw the CPU's
picture: engaged, at most 4.8e-07 apart, and 0 apart under the four
corner-rate models the finding names (section 4). Nothing is refused that
engaged before, with one exception that was found on the way and is a
different fault (section 5d).

The same cause reached further than the three cases, and those are drawn
right by the same change (section 5). One part of it is inside the CPU
device itself and is NOT changed (section 9a).

**Roads checked, and the one that was not.** Everything here was measured
headless: the CPU device through `core/render.render`, the GPU device
through `tests/fakedevice` -- the strict GLSL front-end's simulator behind
the driver's own rules -- and the real-time road through the same stand-in.
**No Blender and no graphics card were available to this round. Not one line
of it has run on a driver, hardware or software.** What that leaves open is
small this time and is said under "Not proven, and what is left": this round
changes no shader source. The pass, its uniforms and its textures are the
ones 1.94.0 compiles; one texture carries other numbers.

Machine: four cores shared with other jobs, Python 3.13.18, NumPy 2.5.3.
"HEAD" is 2c9d709 (1.94.0, `claude/zen-bohr-8oxibk`), the commit this branch
starts from. Frames are the suite's demo scene at 64 x 48 (Floor, Ball, Box;
a Halcyon Shader on the Ball unless a line says otherwise), "apart" is the
largest difference of any channel of any pixel between the CPU device's
frame and the GPU road's, and "pixels" counts those more than 1e-4 apart.
The bar is `TOL = 1e-4`, `tests/test_r256_principled.py`'s.

A note on the number: 1.95.0 to 1.98.0 (R257 to R260) are taken by the
real-time rounds on `claude/awesome-turing-5mjhf6`, which stands on the same
1.94.0. This round is stamped 1.99.0 (R261) so the two lines meet without
renaming anything; it does not contain those four releases.

## 1. Which device applies which term where

A material shades at a corner rate when Shading Rate is Vertex or Face, or
when its light model says so (`core/combine.rate_for_model`,
`render.RATE_FOR_MODEL`: Gouraud, Flat, and most of the console machines).
Since R66 that is a split, the fixed-function `texel x vertex colour`:

| half | CPU device (`core/render._shade_interpolated`) | GPU device (`gpu/material.assemble_frame`, `vertex_rate`) |
| --- | --- | --- |
| LIGHT: the whole of `light_surface` over a white surface -- the lamps and their shadows, ambient, **ambient occlusion**, **the radiosity gather**, the environment, traced rays -- with the shading normal `shade_batch` chose (**Normal Source: Face**, a master's Faceted, a flat face) | at the corners, by `shade_vertex_rate` (`rate_mode = 'LIGHT'`) | **the same function, on the CPU**: the pass emits no light loop, no shadow, no occlusion, no gather, no environment (`ao_spec = None if (vertex_rate or shadeless)`); it fetches three corner colours from a texture (`hal_vlight`) the CPU filled |
| the interpolation to the pixel | `c0*b0 + c1*b1 + c2*b2`, or the face's one colour | the same sum from the G-buffer's barycentrics |
| ALBEDO and alpha | per pixel (`rate_mode = 'ALBEDO'`) | per pixel, the pass's own colour chain |
| the combine | `light * albedo`, or the period combine (`combine.recombine`) | the same statements as GLSL (`gpu/combine.recombine_lines`) |

So there is no term one device applies at the corners and the other at the
pixel. The pixel halves agreed already (a plain corner-rate frame is 4.8e-07
apart on HEAD). What differed was the texture's contents: the corner
colours themselves.

How they were made, on HEAD, for one frame of the demo scene at Shading Rate
Vertex (`test_m1` records every corner-light run of a frame):

| road | runs | triangles lit |
| --- | --- | --- |
| CPU device | 1 | the 130 the frame shows, all three materials together |
| GPU device | 3, one a material (`render.vertex_light_corners`) | 2, 768 and 12: every triangle of the Floor, the Ball and the Box |

## 2. The cause: a corner's light is not always the corner's own

Lighting 782 triangles instead of 130 would be waste and nothing more if
each corner's light depended on that corner only. Two things make it depend
on the run.

### 2a. The job's sequential random stream

Every sampled effect of the engine draws from a hash of the PIXEL it shades
(`core/patterns.sample_u`), so that a picture does not change with chunks,
threads, bands or the order anything is shaded in. A corner has no pixel
(`ctx.px` is None in `shade_vertex_rate`). There, four readers fall back to
the job's one generator, `ShadeJob.rng = np.random.default_rng(seed)`, and
draw from it in the order they are called:

| reader | where | what it draws without a pixel |
| --- | --- | --- |
| the radiosity gather | `render.radiosity_gather` | two numbers a corner a sample |
| ambient occlusion | `render.ambient_occlusion` | two numbers a corner a sample |
| a soft traced shadow | `lights.visibility` | two numbers a sample, the same for every corner of the call |
| a blurred reflection | `ShadeJob._blurred_reflection` | two numbers a corner a sample |

Which corner gets which numbers is therefore the order and the size of the
call. The CPU road's call and the GPU road's three calls hand the same
vertex different numbers. That is cases one and two: the difference between
the devices was sampling noise of the same statistics, 0.009 to 0.13 on the
pixels around every corner whose numbers moved.

(The interpolated radiosity field, Gather Spacing above 1, is not used at a
corner either: `light_surface` reads it only where `ctx.px` is not None, so
a corner gathers directly at any spacing.)

### 2b. The vertex's owner

`shade_vertex_rate` lights a shared vertex ONCE, through one of the
triangles of the call that hold it: the last written (`owner[vi] =
tri_subset`, corner slot by corner slot, and within a slot the last triangle
of the call). Whatever that triangle alone carries goes into the vertex's
light for every triangle around it:

- its **face normal**, where the shading normal is the face's: Normal
  Source: Face (`ctx.N = ctx.Ng`), a flat-shaded face (`attributes` puts
  `Ng` in place of the vertex normal where `smooth` is False), a master's
  Faceted;
- its **material**, where two materials at the same rate share a vertex.

The CPU road's owner is chosen among the triangles IN VIEW; the GPU road's
was chosen among every triangle of the material. Around a silhouette those
are different triangles with different normals. That is case three: a few
dozen pixels, far apart (up to 0.59). At Shading Rate Face every face is its
own owner, which is why that rate agreed.

### 2c. So the CPU's picture is the view's

One consequence is not a defect of either device but should be said: with
occlusion or a gather at a corner rate, the CPU device's corner noise is a
function of which triangles the frame shows. It changes when the camera
moves. That is what the CPU device draws, so it is what the GPU device
draws now (section 6 is the real-time road's answer to it, and section 9a
its other side).

## 3. The fix: the CPU road's own call

`core/render.frame_corner_light(job, tri_idx, st)` is the LIGHT half of
`_shade_all` and `_shade_interpolated`, statement for statement: the frame's
shaded fragments, the rate table, `('VERTEX', 'FACE')` in that order, one
`shade_vertex_rate` call a rate over `np.unique` of the fragments'
triangles, on the job's own stream. It returns the corner rows in
`vertex_light_corners`' layout and which triangles it lit.

`gpu/shade._frame_vlight` calls it once a frame and hands every vertex- or
face-rate pass its material's rows. `shade_frame` and its headless twin
`simulate` take that instead of one `_vlight_image` a pass.

Four things had to be true for "the same call" to mean the same numbers:

1. **The same fragments.** `render()` computes `covered` -- the G-buffer's
   mask, less what an adaptive anti-aliasing pass does not flag and what a
   render region leaves out -- and the CPU road shades exactly those. It now
   hands `covered` to `shade_frame(..., covered=covered)`. A refine pass and
   a region frame light their own triangles on both devices (`test_m3`,
   `test_m4`).
2. **The same rates.** `_shade_all` builds its rate table inline, and it is
   left exactly as it stood. `render.material_rates` restates its three
   statements for the road that cannot run `_shade_all`, and `test_m9` holds
   the two to one answer: each of the 59 light models, named by a Halcyon
   Shader, by the material's override and by Force Model, at the three scene
   rates (531 tables), compared with where `_shade_all` actually sends the
   material. (A first cut moved the table into the function for both to
   call. R253's review pins, in source, that `_shade_all` itself asks
   `material_model`; the pin was right to hold, and the CPU road is better
   left untouched than tidied.) See 5d for what reading one table uncovered.
3. **The same stream.** `_shade_all` shades the pixel-rate fragments FIRST.
   That would matter if they drew from the job's stream; they do not: every
   pixel-rate fragment carries its pixel, and a traced hit carries its
   spawning pixel's (`trace(..., sample_xy=...)`), so all four readers of 2a
   take their hash branch. The ALBEDO half and the combine never light. So
   the first corner run finds the stream as the job made it, on both roads.
   `test_m2` pins it on a frame of three rates with occlusion, a gather and
   soft traced shadows all on: the CPU road's Vertex run starts from
   `default_rng(seed)`'s own state, its Face run from where the Vertex run
   left it, and the GPU road makes the same two runs from the same two
   states.
4. **The same chunks.** Past 16,384 corners and with more than one thread a
   corner run is cut into chunks and each chunk draws from a generator of
   its own (`seed + 7919 * chunk`). The call is the same call, so the chunks
   are the same chunks (`test_m8`, with the chunk floor lowered).

Two more things follow from lighting on the job's own stream:

- **A frame that refuses after the corners were lit.** `shade_frame` can
  still refuse past that point (a driver that rejects a pass, for one). The
  CPU then shades the frame, and it must be the CPU device's frame bit for
  bit -- but the stream had moved. On HEAD it was not: 0.031 to 0.15 from
  the CPU device's frame (`test_m5`). `render()` now puts the stream back
  where it stood when the GPU road refuses.
- **A frame that engages** leaves the stream where the CPU road's corner
  runs would have left it, so whatever the CPU shades afterwards (a
  see-through layer at a corner rate) draws the numbers it draws on the CPU
  device.

`vertex_light_corners` and `_vlight_image` are untouched: the light of every
triangle of one material is still what a real-time motion frame needs
(section 6), and `tests/test_r251_material.py` holds it to 1.89.0's bits
where that release's zip is beside the package.

## 4. The three cases

A Halcyon Shader (Phong) on the Ball. "HEAD" and "now" are apart / pixels;
every frame engaged on both trees.

| | | HEAD | now |
| --- | --- | --- | --- |
| Radiosity | the pixel rate | 6.4e-06 / 0 | 6.4e-06 / 0 |
| | Shading Rate Vertex | 0.095 / 386 | 4.8e-07 / 0 |
| | Shading Rate Face | 0.129 / 561 | 2.4e-07 / 0 |
| | SEGA_MODEL3 | 0.078 / 31 | 0 |
| | S22_MODULATE | 0.110 / 166 | 0 |
| | SATURN_ADD | 0.032 / 96 | 0 |
| | RENDERWARE_PC | 0.106 / 50 | 0 |
| Ambient occlusion | the pixel rate | 6.4e-06 / 0 | 6.4e-06 / 0 |
| | Shading Rate Vertex | 0.032 / 50 | 4.8e-07 / 0 |
| | Shading Rate Face | 0.069 / 250 | 2.4e-07 / 0 |
| | SEGA_MODEL3 | 0.031 / 19 | 0 |
| | S22_MODULATE | 0.031 / 28 | 0 |
| | SATURN_ADD | 0.032 / 17 | 0 |
| | RENDERWARE_PC | 0.035 / 38 | 0 |
| Normal Source: Face | the pixel rate | 9.5e-07 / 0 | 9.5e-07 / 0 |
| | Shading Rate Vertex | 0.589 / 65 | 4.8e-07 / 0 |
| | Shading Rate Face | 2.4e-07 / 0 | 2.4e-07 / 0 |
| | SEGA_MODEL3 | 0.588 / 29 | 0 |
| | S22_MODULATE | 0.596 / 59 | 0 |
| | SATURN_ADD | 0.290 / 51 | 0 |
| | RENDERWARE_PC | 0.588 / 37 | 0 |
| All three together | Shading Rate Vertex | 0.602 / 401 | 4.8e-07 / 0 |
| | Shading Rate Face | 0.129 / 563 | 2.4e-07 / 0 |
| | SEGA_MODEL3 | 0.604 / 42 | 0 |
| | S22_MODULATE | 0.612 / 192 | 0 |
| | SATURN_ADD | 0.290 / 128 | 0 |
| | RENDERWARE_PC | 0.600 / 57 | 0 |

The four models round their light to the machine's bits, so equal corner
numbers are equal frames there. What is left at the two plain rates (4.8e-07
and 2.4e-07) is the interpolation in float32 on both sides, the seam a
corner-rate frame always had.

The brief's script, on this tree:

```
{'radiosity': True} True 6.4e-06 0
{'radiosity': True, 'shading_rate': 'VERTEX'} True 4.8e-07 0
{'radiosity': True, 'shading_rate': 'FACE'} True 2.4e-07 0
{'ambient_occlusion': True} True 6.4e-06 0
{'ambient_occlusion': True, 'shading_rate': 'VERTEX'} True 4.8e-07 0
{'ambient_occlusion': True, 'shading_rate': 'FACE'} True 2.4e-07 0
{'normal_source': 'FACE'} True 9.5e-07 0
{'normal_source': 'FACE', 'shading_rate': 'VERTEX'} True 4.8e-07 0
{'normal_source': 'FACE', 'shading_rate': 'FACE'} True 2.4e-07 0
```

## 5. The same cause, elsewhere

Everything in this section engaged on HEAD and drew another picture; none of
it is in section 8 of R256's write-up. Each was found by asking what else
reads the stream or the owner, then measured.

### 5a. Other readers of the owner

| what | HEAD | now |
| --- | --- | --- |
| a Faceted Halcyon Shader, Shading Rate Vertex | 0.589 / 65 | 4.8e-07 |
| ... under Force Model Gouraud | 0.589 / 65 | 4.8e-07 |
| flat-shaded faces on shared vertices, Shading Rate Vertex | 0.589 / 65 | 4.8e-07 |
| ... under PS1_MODULATE | 0.596 / 58 | 0 |
| two light models sharing their vertices (every other triangle of the Ball is Lambert), Shading Rate Vertex | 0.257 / 14 | 4.8e-07 |

The exporter writes a vertex per polygon corner (`export._mesh_arrays`), so
in a Blender scene a vertex is shared only by the triangles of ONE polygon:
there the owner can differ only inside a quad or an n-gon, and it matters
where such a polygon is not flat. The suite's own scenes share vertices
freely, which is where the three cases were measured.

### 5b. Other readers of the stream

| what | HEAD | now |
| --- | --- | --- |
| soft traced shadows and occlusion, Shading Rate Vertex | 0.680 / 90 | 4.8e-07 |
| ... Shading Rate Face | 0.619 / 222 | 2.4e-07 |
| occlusion, Force Model Gouraud / Flat / N64_COMBINE | 0.032 / 50, 0.069 / 250, 0.035 / 38 | 4.8e-07, 2.4e-07, 0 |
| radiosity, the same three | 0.095 / 386, 0.129 / 561, 0.106 / 49 | 4.8e-07, 2.4e-07, 0 |
| occlusion at Shading Rate Vertex, another seed (5) | 0.059 / 52 | 4.8e-07 |

A soft traced shadow ALONE agreed on HEAD and agrees now: its draws are one
pair a sample, the same for every corner, so they do not depend on how many
corners a call holds. Beside the occlusion they shift with it, and the
shadows of the two devices then fell in different places (0.68).

A blurred reflection at a corner needs ray tracing, and a ray-traced frame
with a corner-rate material refuses on both trees for its own reason (`a hit
pass lights per pixel`), with the CPU's frame.

### 5c. Other fragment sets

| what | HEAD | now |
| --- | --- | --- |
| three rates in one frame (Floor pixel, Ball Gouraud, Box Flat), occlusion | 0.034 / 59 | 4.8e-07 |
| ... radiosity | 0.098 / 573 | 4.8e-07 |
| adaptive anti-aliasing (3 samples), occlusion at Shading Rate Vertex | 0.026 / 65 | 4.8e-07 |
| ... radiosity at Shading Rate Face | 0.099 / 578 | 2.4e-07 |
| a render region, occlusion at Shading Rate Vertex | 0.032 / 50 | 3.6e-07 |
| ... Normal Source: Face under SATURN_ADD | 0.290 / 51 | 0 |
| a camera that looks away from most of the scene, occlusion and radiosity, Shading Rate Vertex | 0.016 / 2485 | 4.8e-07 |
| ... Shading Rate Face | 0.058 / 2485 | 2.4e-07 |
| a see-through Box under Sorted, A-Buffer, Screen Door and None, occlusion, both rates (8 frames) | 0.032 to 0.069 / 27 to 250 | 2.4e-07 at most |

### 5d. A pass at another rate than the CPU's

Making both roads read one rate table showed that they had not. The planner
reads a pass's rate off the model its probe's CLOSURE names
(`gpu/shade._probe_material`); `_shade_all` reads it off
`render.material_model`. They are the same for every material that names its
model in one place. A material-level model override (`use_override`) over a
node that names another model splits them: with Gouraud over a Phong Halcyon
Shader the CPU lights the corners with the Phong formula, the pass lit every
pixel, and the frame engaged **0.81** from the CPU's on 146 pixels.

That is a different fault from the three cases, and it is fenced, not drawn:
`gpu/shade._corner_rates_why` compares every pass with the CPU's table before
anything is lit, and a disagreement refuses by name --

```
'P1' shades at the VERTEX rate on the CPU and its pass was built for the
PIXEL rate (the model its closure names is not the model the material
names: a material override over a node of another model does that)
```

-- with the frame the CPU's bit for bit (`test_m6`). The override alone (no
node to disagree with) engages and agrees as before. The fence is also what
keeps the new corner light honest: it is lit by the CPU's table, and a pass
built for another rate would fetch rows nobody lit.

## 6. Real time

The real-time road (R255) replays a finished frame under a moving camera.
Its G-buffer is the hardware's and is drawn AFTER the corner light is
uploaded, so a motion frame cannot know which triangles are in view when it
lights the corners. It lights every triangle of each material
(`_vlight_image`), as before.

That is the standard road's light wherever a corner's light is the corner's
own, and it is another picture where the light follows the view (2c). So:

- **A recorded refine leaves both on its record.** The frame draws the
  CPU road's light; for the record it also runs `_vlight_image` a material,
  from a FORK of the job's stream (`render.rng_fork`), so recording a frame
  does not move a bit of it. The note carries the whole-material image --
  what the kit's probe compares with a moved camera's, as it did -- and the
  largest distance between the two over the corners the frame lit
  (`gpu/shade._vlight_gap`).
- **The kit reads that distance** (`gpu/realtime._view_bound_vlight`). Past
  `VLIGHT_VIEW_TOL = 1e-4`, the suite's own bar for a frame, the frame is
  declined by name and the standard road draws the motion:

  ```
  the corner light of 'Ball' depends on which triangles are in view (0.08
  from the light of the whole material): ambient occlusion, radiosity, a
  soft traced shadow or a face's own normal at a vertex or face rate is lit
  for the triangles a frame shows, and a motion frame's are the hardware's
  to decide
  ```

- **An armed kit asks again at every refine** (`realtime.arm`): a light that
  follows the view shows at the camera that hides a triangle, which need not
  be the one the kit was armed at.

| viewport scene (80 x 60) | HEAD | now |
| --- | --- | --- |
| plain, Shading Rate Vertex or Face | arms; its moving frame is the standard road's (0.00 % of pixels differ) | the same; the distance on the record is 0 |
| occlusion, Shading Rate Vertex | the refine 0.039 from the CPU device's; declined as `the corner light of 1 vertex-rate material follows the camera and costs 33 ms of CPU work a frame ... (the budget is 25)` | the refine is the CPU device's; declined by the name above (0.08) |
| radiosity, Shading Rate Face | the refine 0.17 from the CPU device's; the same budget line (61 ms) | the CPU device's; declined by name (0.2) |
| Normal Source: Face on shared vertices, Shading Rate Vertex | the refine 0.35 from the CPU device's; **armed** | the CPU device's; declined by name (0.8) |

On HEAD the first two were declined too, for a reason that was not theirs:
their light does not follow the camera, the probe's two images differed
because the stream stood elsewhere, and whether the kit armed then depended
on the measured milliseconds. The third armed and replayed a light that was
no frame's.

A record past its byte bound (`VLIGHT_KEEP_BYTES`, 128 MB of corner light)
holds no image and no distance. That is no verdict: the probe lights both
cameras itself, as on HEAD, and the trial and the audits have the frame
(`test_r4`).

What this costs: a recorded refine of a corner-rate scene lights the
triangles in view once and every triangle once, where HEAD lit every
triangle once. An F12, and any frame that is not recorded, lights the
triangles in view only (130 of the demo scene's 782).

## 7. The sweep

240 random frames, each rendered on both devices, on HEAD and on this tree
(the script and its two logs are not in the repository; the cases are below
and `tests/test_r261_corner_light.py` holds every kind of them).

A case draws its rate -- Shading Rate Vertex or Face (100 cases), one of 27
corner-rate light models as Force Model (108 cases, 25 of the models), or
the pixel rate (32) -- and then: Radiosity (106, 28 of them at Gather
Spacing 1), ambient occlusion (110), Normal Source: Face (89), fog (40),
seed 7 (28), adaptive anti-aliasing (22) or none (34), a render region (23),
four threads (24); a Halcyon Shader on the Ball (146), a Faceted one (30) or
the scene's own three materials (64); and any of five changes to the scene:
the Ball's faces flat (39), every other triangle of the Ball under a second
light model (33), soft traced shadows (35), a Gouraud override on the Ball
and a Flat one on the Box (43), a Gouraud override on the Box (35).

| | HEAD | now |
| --- | --- | --- |
| frames that engage another picture than the CPU device's | **165 of 240**: 0.0039 to 1.24 apart, on 1 to 1,778 of 3,072 pixels | **1 of 240**: one 8-bit step on one pixel (below) |
| frames that engage | 237 | 228 |
| frames that refuse, with the CPU's frame bit for bit | 3 (the Super FX palette gate) | 12: those 3, and 9 by 5d's name |
| widest engaged frame, the one below aside | | 1.3e-05 (227 frames) |

Of the 165: 136 had occlusion or a gather, 94 a face's own normal (Normal
Source: Face, a Faceted shader or the flat Ball), 23 two materials on a
vertex, 60 a model override -- alone or together; 17 had occlusion and
nothing else of these, 13 a face normal, 12 radiosity. Six were "pixel-rate"
cases whose overrides put a material at a corner rate.

**The one frame left.** N64_SHADE with a gather, occlusion, soft traced
shadows and the Ball's faces flat: 0.52 on 69 pixels on HEAD, 0.0039 on one
pixel of the Floor now. It is not this cause. The corner runs of the two
roads were recorded for that frame: the same triangles and the same corner
colours, bit for bit. At that pixel the interpolated light is exactly
251.5 / 255 with the rasteriser's stored third barycentric (0.3828618) and
251.49998 with the one the GPU device rebuilds as `1 - b0 - b1` (0.38286173),
and N64_SHADE rounds: 252 against 251. That is section 9 of R256's write-up
(one 8-bit step under the combines that round, open, its own round), which
a corner-rate frame can meet wherever an interpolated light lands on a
half step.

The sweep ran on the tree as it stood before the rate table went back into
`_shade_all` (section 3, item 2) and before the comments were last edited.
Its first 60 cases were run again on the final commit: the same digests, CPU
and GPU, and the same verdicts.

## 8. Neutrality

- **Device: CPU, 240 of 240 sweep frames are the same bits on HEAD and on
  this tree**, and so are the 20 CPU frames of the see-through and camera
  cases of 5c (their digests were compared).
- **The CPU road is not touched.** `_shade_all`, `_shade_interpolated`,
  `shade_vertex_rate`, `vertex_light_corners`, `_shade_chunked`,
  `light_surface` and the two samplers are 1.94.0's text, to the letter
  (compared function by function). `core/render.py` differs from HEAD in
  three places: two blocks of new functions nothing on the CPU road calls,
  and the GPU branch of `render()` -- the stream's state kept before the
  GPU road is tried and put back when it refuses, and `covered` handed
  over -- which runs on Device: GPU only.
- **Device: GPU frames that were the CPU's already do not move.** Of the
  sweep's frames, 72 engaged within 1e-4 on HEAD and engage now: all 72 are
  the same bits on both trees. Where a corner's light is the corner's own,
  the light of the triangles in view IS the light of the whole material at
  those corners (`test_m7`: 0 apart), and the rows that changed from light
  to zero belong to triangles no pixel shows.
- **What moves on purpose:** the 164 sweep frames that engaged another
  picture (now the CPU's, or refused by 5d's name with the CPU's bits); a
  frame the driver refuses after the corners were lit (now the CPU's bits);
  the real-time road's verdicts of section 6.

## 9. Found and not changed

### 9a. The CPU device's own corner light depends on how the frame is cut

The cause of section 2 is not a GPU matter. On the CPU device the same two
things make the corner light a function of the call, and the CPU device has
more than one way to make the call:

| the CPU device against itself, on HEAD | apart / pixels |
| --- | --- |
| the whole frame against three bands (`render(..., band=)`, what Worker Processes does), plain Shading Rate Vertex | 0 |
| ... occlusion at Shading Rate Vertex | 0.034 / 43 |
| ... radiosity at Shading Rate Face | 0.136 / 1426 |
| ... Normal Source: Face at Shading Rate Vertex | 0.166 / 12 |
| ... occlusion at the pixel rate | 0 |
| one thread against four with the corner run cut into chunks, occlusion at Shading Rate Vertex | 0.046 |

Each band lights the corners its own rows show, from a stream of its own;
each chunk draws its own numbers. The brief's rule is that Device: CPU
pictures do not change, so none of this is touched. It bounds what "the
CPU's picture" means above: **the GPU device draws the picture the CPU
device draws in one process**, which is the frame a refused GPU frame falls
back to. A CPU render split over Worker Processes is a slightly different
picture in exactly these three cases, as it was.

The way out would be to give a corner a random stream of its own (a hash of
the vertex or the face, as a pixel has a hash of its position) and an owner
that does not depend on the call. That makes the corner light a function of
the corner, ends the dependence on bands, chunks and the camera at once, and
lets the real-time road keep such scenes -- and it changes every CPU picture
with occlusion or a gather at a corner rate. It is the house's decision, not
this round's.

### 9b. The four other rows of R256's section 8

Vertex snapping with an image texture; a filtered texture under a
corner-rate combine; a Halcyon Shader's image alpha under the three decal
combines; a vector output wired into a scalar socket. None is this cause and
none was touched. (The first two share section 9 of that write-up's cause,
the rebuilt third barycentric.)

### 9c. The real-time road declines, it does not draw

Section 6: a scene with occlusion or a gather at a corner rate, or a face's
own normal on shared vertices at the vertex rate, navigates on drafts. Two of
the three did so on HEAD.

## Pins changed

None. Every check of HEAD's suite gives the verdict it gave.

`tests/test_r261_corner_light.py` is new: 22 tests, 107 checks, sections
K (the three cases), S (the same cause), M (the mechanism), R (real time);
registered in `tests/run_all.py`. On HEAD every one of the 22 fails (71 of
its checks; the 30 that pass there are the lines marked held, the checks
that a frame engaged at all, and the CPU road's own run order).

The full suite on the finished tree (`python3 -m halcyon.tests.run_all`, four
shared cores, 61 minutes): 16,072 checks, of which 16,040 pass and 32 fail.
All 32 are the pins that need `halcyon-1.89.0.zip` beside the package, which
this machine does not have; the same 32 fail on HEAD, whose suite is
15,965 checks. The difference is this file's 107, and the 32 failing lines
are the same 32 lines. (Counted as lines of the log that open with a
verdict, as the rounds before counted. The real-time module prints from two
threads: in an earlier run of this round one passing check's line landed
behind another thread's and the count read one short. The final run's is
whole.)

The first cut of this round did fail one pin of R253's review
(`test_master_inside_a_group_names_the_model_and_the_rate`: `_shade_all`
must itself call `material_model`), by moving the rate table out of
`_shade_all`. The table went back; see section 3, item 2.

## Beside the other branches

Measured on 2026-12-27, for whoever merges:

- `claude/awesome-turing-5mjhf6` (1.98.0, R257 to R260, on the same 1.94.0).
  This round's code applies to it cleanly: `core/render.py`, `gpu/shade.py`
  and `gpu/realtime.py` without a conflict, `tests/run_all.py` with the one
  both add their modules at. On that tree, in a scratch copy and not
  pushed: this file's 22 tests pass (107 checks), and so do its
  `test_r255_realtime` (49 tests) and `test_r257_realtime` (17). Nothing
  those four rounds changed touches the corner light.
- `claude/stoic-meitner-vasu0l` (the 1.93.0 line, "a corner light is made
  once for each side of its normal", the same day). It reworks the same two
  places for the real-time road -- the record's corner light and the probe
  -- and this round's `gpu/shade.py` and `gpu/realtime.py` conflict with it
  (`core/render.py` applies). Its verdict reads the frame's settings where
  this round's measures the light; the two answer different questions (does
  the light read the eye; does it read the view) and both are wanted. That
  merge is a decision, not a mechanical one.

## Not proven, and what is left

- **Nothing here has run on a driver.** This round is the least exposed to
  one of any since the GPU device exists: no GLSL changed, no uniform, no
  texture format or size, no draw. `hal_vlight` is the same texture with
  other numbers in it, and rows the frame does not show are zero where they
  held light nobody fetched. The real-time road's new refusal is a
  comparison of two CPU arrays.
- **"The CPU's picture" is the one-process picture** (9a).
- **The pixel-rate claim of section 3 is an argument and a pin, not a
  proof for code not yet written.** Anything that later lights a
  pixel-rate fragment without its pixel would move the stream before the
  corner runs on the CPU road and not on the GPU road. `test_m2` fails the
  day that happens.
- **The real-time verdict is measured at the refine's camera.** A light
  that follows the view only at other cameras (an owner that differs only
  where a triangle is hidden) arms and is caught at the next refine, which
  asks again; between the two the motion frames show the whole-material
  light. The audits compare pictures there as before.
- **A record past 128 MB of corner light** (about 2.8 million triangles) has
  no verdict and behaves as on HEAD.
- **Blender's exporter was not run.** Its meshes share vertices only inside
  a polygon (5a), so the owner half of this should be rarer in a real scene
  than in the suite's; the stream half is the same anywhere.

## Files

- `core/render.py` -- `material_rates`, `_frag_rates` (the table
  `_shade_all` builds inline, restated); `frame_corner_light`; `rng_fork`;
  the GPU branch of `render()` hands `covered` over and restores the job's
  stream when the GPU road refuses. No function of the CPU road changed.
- `gpu/shade.py` -- `_corner_rates_why`, `_own_rows`, `_frame_vlight`,
  `_vlight_gap`; `shade_frame` and `simulate` take `covered`, check the
  rates, light the frame once; a recorded frame's whole-material light and
  its distance.
- `gpu/realtime.py` -- `VLIGHT_VIEW_TOL`, `_view_bound_vlight`; `_build` and
  `arm` ask it.
- `tests/test_r261_corner_light.py` -- new; `tests/run_all.py` runs it.
- `CHANGELOG.md`, `README.md`, `version.py`, `__init__.py`,
  `blender_manifest.toml` -- 1.99.0.
