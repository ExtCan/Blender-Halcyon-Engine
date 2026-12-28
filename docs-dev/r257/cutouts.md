# R257 -- alpha cut-outs navigate in real time

The brief: "Let a frame with **alpha cut-outs** arm Halcyon's Real-Time
Navigation. Since 1.94.0 (R256) a Principled BSDF's cut-out (Alpha Mode:
Clip) shades on the GPU device at F12 and at rest, but `gpu/realtime.py`
still declines the frame while the view moves, by name: `see-through
surfaces (...): their layers are sorted on the CPU`. A Halcyon Shader's
cut-out is declined the same way. The holes are decided by an alpha-tested
raster on the CPU (`core/render.py` `_promote_clip`; `core/scene.py`
`clip_road`, `material_see_through`, `clip_socket`), and the hardware
G-buffer draw the real-time road replays has no alpha test."

What to build: "An alpha test in the hardware geometry pass for materials on
the clip road, so the recorded passes read a G-buffer whose holes are the
ones `_promote_clip` would cut at the new camera: the alpha chain the layer
pass already emits (`gpu/material.py`), the material's Clip Threshold and
the global Alpha Threshold, per fragment with `discard`. For a Principled
BSDF test the value the shading law tests (`core/scene.py`
`principled_shaded_alpha`). Blended (Alpha Mode: Blend) materials are layers
sorted on the CPU: keep those declined by name unless the road can draw them
exactly."

This round builds that pass and nothing beside it. A frame whose see-through
surfaces are all cut-outs arms; a frame that holds one blended layer is
declined as before, and the line that declines it now names the layers and
not the cut-outs next to them. Two differences were found in the pass and
removed: one while it was being tested (section 2g), and one by an
independent review of its first version, which drew a pass per material
(section 2h). The CPU device and the GPU device's frames at F12 and at rest
do not change (section 6).

**Roads checked, and the one that was not.** Everything here was measured
headless: the standard road through `core/render.render` and `post.process`
the way the viewport worker runs a refine, and the real-time road through
`tests/fakedevice`. For the cut-out pass the fake does three things (section
4): it hands `core/raster` the hardware's own inputs for the coverage, the
depth and the barycentrics; it runs the pass's own fragment GLSL through
Halcyon's strict front-end for every fragment the rasteriser offers, and
takes its `discard`; and it resolves what is left on the CPU's depth rules,
as it does for the ids pass, while holding the depth the stage itself wrote
to those rules on every draw. **No Blender and no graphics card
were available to this round, as to R255 and R256. Not one line of it has
run on a driver, hardware or software.** What that leaves open is under "Not
proven, and what is left", and it is more than in R256: this is a new kind
of pass, not more text in an existing one. One judge beyond the simulator
did read the new shaders, as text: glslang 15.1.0, the Khronos reference
compiler, compiled and linked every geometry program (section 5, "The strict
gate"). A compile, not a draw.

Machine: four cores, Python 3.13.18, NumPy 2.5.3. "HEAD" is ca3bb01
(1.94.0), the commit this branch starts from. Frames are 80 x 60
(`tests/test_r255_realtime`'s size), the refine at `CAM_A` and the moving
frame at `CAM_B`. "The same bits" means `numpy.array_equal` on the RGB of
the kit's moving frame and of the standard road's frame at that camera.

## 1. Why the frame was declined, and what the stage says now

`core/render.py` rasterises the opaque triangles, then hands the see-through
ones to `_clip_partition`, which splits them by `core/scene.clip_road`:

- a **punch-through** material (Alpha Mode Clip or Clip+Blend with an alpha
  that is one liftable chain, or Alpha Mode Blend whose chain provably says 0
  or 1) goes to `_promote_clip`: an alpha-tested raster against the opaque
  depth, whose survivors are written INTO the G-buffer and shade once, with
  every other opaque pixel;
- everything else is a **layer**: fragment lists, sorted and composited on
  the CPU.

The real-time road reads the frame's `'raster'` mark, which is written
before the partition and carries `see_through`, the count of ALL see-through
triangles. Any cut-out made it non-zero, and `_frame_refusal` declined the
frame.

The partition now leaves a second mark while a frame is being recorded,
`'clip'` (`core/render._clip_mark`):

| key | what it says |
| --- | --- |
| `tris` | the triangles `_promote_clip` rasterised with its alpha test (None when there were none) |
| `plans` | material index -> (kind, surface node, socket name or constant, Clip Threshold): `_clip_partition`'s own plans |
| `alpha_threshold` | the global Alpha Threshold the test applies first |
| `blend` | how many triangles stayed on the blend road |
| `blend_names` | the names of the materials they belong to |
| `refused` | Clip materials whose alpha could not be lifted, with the stage's reason |

Nothing is marked when no record is open (one list read), and the mark is
written whether the stage's memo hit or missed.

`_frame_refusal` then reads:

| the frame holds | verdict |
| --- | --- |
| no see-through triangle | as before |
| a triangle on the blend road (`blend` > 0) | `see-through surfaces (<blend_names>): their layers are sorted on the CPU` |
| cut-outs only, Depth Method: Painter's | `cut-outs under Painter's algorithm (...)` |
| cut-outs only, affine texturing | cannot happen: the stage refuses every plan under affine texturing, so they are layers and take the row above; a fence is kept for the day it can |
| cut-outs only, otherwise | on to the cut-out plans (section 2) |

What is on the blend road and therefore still declined: Alpha Mode Blend
with an alpha that is not provably binary; a constant Opacity below one;
Clip+Blend (its triangles are in both sets, so `blend` is not zero); a Clip
material whose alpha `clip_socket` cannot lift (Edge Opacity, a Surface that
is not one shader node); every cut-out under affine texturing. The line is
R255's sentence. Before this round it listed the first three see-through
materials of the frame; it now lists the first three that are layers.

## 2. The cut-out pass

### 2a. Where it draws

`Kit._raster` draws the opaque triangles as before (`HAL_RT_IDS`, cleared
target, the frame's cull state). Then it draws every punch-through triangle
that has a fragment to offer, of every material, in ONE more draw into the
SAME target with `state = {'cull': 'NONE', 'keep': True}`: no clear of
colour or depth, the depth test LESS against what the opaque pass left, the
depth mask open. Culling is off whatever the frame culls, because
`_promote_clip` rasterises with `cull='NONE'`.

The draw has one program and one batch. The batch holds the triangles of the
clip set in ascending id order, whatever material each wears, with the ids
pass's two attributes (position; triangle id and corner). The order is part
of the picture: section 2h. When the frame has no opaque triangle at all
(every surface a cut-out) the first pass is its clear and nothing else: no
batch of no vertices is asked of the driver.

### 2b. The fragment stage

The vertex stage is the ids pass's, byte for byte. The fragment stage, for
the test scene under a global Alpha Threshold of 0.4 with its "Leaves" at a
Clip Threshold of 0.3 (three tested materials, three more drawn whole):

```glsl
// hal_fetch_attr, hal_interp, hal_interp4, hal_tri_data: gpu/gbuffer.GLSL's
// hal_fetch_hal_cut_tex0/1, hal_sample_hal_cut_tex0/1:
//     material._texture_sampler's
void main()
{
    float hal_tri = floor(hal_tid + 0.5);
    vec3 hal_bc = hal_b;
    float hal_mat = hal_tri_data(hal_tri).x;
    if (abs(hal_mat - 1.0) < 0.5) {            // Leaves: a Principled BSDF
        vec2 hal_uv = hal_interp(hal_tri, hal_bc, 2).xy;
        vec3 _v1 = vec3(hal_uv, 0.0);
        vec4 _v2 = hal_sample_hal_cut_tex0( _v1.xy);
        float _v3 = _v2.a;
        float _v4 = _v3;
        float hal_cut = _v4;
        if (isnan(hal_cut)) {
            discard;
        }
        float hal_pa = clamp(hal_cut, 0.0, 1.0);
        float hal_pw = max(1.0 - hal_pa, 0.0);
        hal_cut = clamp(1.0 - hal_pw, 0.0, 1.0);
        hal_cut = (hal_cut >= 0.400000006) ? hal_cut : 0.0;
        if (!(hal_cut >= 0.300000012)) {
            discard;
        }
    }
    else if (abs(hal_mat - 2.0) < 0.5) {       // Crate: a Halcyon Shader
        vec2 hal_uv = hal_interp(hal_tri, hal_bc, 2).xy;
        vec3 _v1 = vec3(hal_uv, 0.0);
        vec4 _v2 = hal_sample_hal_cut_tex1( _v1.xy);
        float _v3 = _v2.a;
        float _v4 = _v3;
        float hal_cut = _v4;
        hal_cut = (hal_cut >= 0.400000006) ? hal_cut : 0.0;
        if (!(hal_cut >= 0.5)) {
            discard;
        }
    }
    else if (abs(hal_mat - 5.0) < 0.5) {       // Card: a Principled BSDF
        ...                 // (Leaves' statements on Crate's image: tex1)
    }
    float d = hal_zw.x / hal_zw.y * 0.5 + 0.5;
    if (hal_zq > 0.0) {
        d = floor(d * hal_zq + 0.5) / hal_zq;
    }
    d = d - (abs(d * 2.0 - 1.0) * 1.99999999e-06 + 5.00000006e-08);
    gl_FragDepth = clamp(d * 0.5, 0.0, 1.0);
    Color = vec4(hal_b.x, hal_b.y, 1.0 - hal_b.x - hal_b.y, hal_tri);
}
```

(The comments are this page's; the text carries none.) Five parts: what the
fragment is (`hal_tri`, `hal_bc`); whose it is (`hal_mat`, the first channel
of the triangle's texel, `gbuffer.pack_tri_data`); that material's alpha
(2c) and the clip stage's tests on it (2d); the depth and the texel (2f).
The texel is the ids pass's own, so every recorded pass reads the target
unchanged. This is the shape of `_promote_clip`'s own fragment test, which
loops `for mi, plan in plans: idx = mat_f == mi` over the fragments it is
handed.

- A material whose alpha is a constant that passes has no arm: its
  fragments fall through and are written whole (2e).
- With one tested material and nothing drawn whole there is no selection:
  the stage is that material's statements and tests, and the triangle texel
  is not read for it.
- The image samplers are named for the frame (`hal_cut_tex0`, ...), not for
  the material: two materials that sample one image through one filter and
  wrap share a sampler and its functions. In the test scene three tested
  materials bind two images. A function several materials call (a pattern
  library, the per-object tables) is in the text once.

The CreateInfo is the ids pass's plus what the text reads: `hal_gb_attrs`
with `hal_attr_side` and `hal_slot_count` where an attribute is
interpolated, `hal_gb_tris` with `hal_tri_side` where the triangle's texel
is read, and the chains' images. On the test scene the push constants are
100 bytes, under the 128 every backend guarantees. The program's name is
`HAL_RT_CUT_` and ten hex digits of a SHA-1 of the fragment text; a pass
that tests nothing is `HAL_RT_CUT`.

### 2c. The alpha: `material.assemble_cutout`

`core/scene.clip_socket` names the one chain the clip stage evaluates: the
Opacity socket of a Halcyon Shader or the Alpha socket of a Principled BSDF
that the Surface reads directly. `assemble_cutout(graph, node, sockname,
consts, textures, programs)` emits that chain with the `Emitter` every pass
of the frame is emitted by, and returns the function texts it calls as
separate units (so a pass of several materials writes each once), the image
samplers with their fetch and filter functions, and the statements that end
in `float hal_cut = ...;`.

The socket is bound to a float by `_value_socket`, which is R256's `scalar`
of `_principled_block`, lifted out statement for statement so that both read
a scalar socket by one rule: a vector output wired in refuses by name (the
evaluator reads the mean of its components, `Emitter.cast` their luminance),
and so does an output the graph declares a number for which the emitter
hands a colour. No clamp and no threshold: the value is the one
`ev.input(node, sockname, VALUE)` reads.

What a chain may read of its fragment, and the statement that declares it:

| the chain reads | declared as |
| --- | --- |
| `hal_uv`, `hal_uv2` | `hal_interp(hal_tri, hal_bc, 2).xy`, `hal_interp4(hal_tri, hal_bc, 2).zw` |
| `hal_P` | `hal_interp(hal_tri, hal_bc, 0)` |
| `hal_N` | `normalize(normalize(hal_interp(hal_tri, hal_bc, 1)))` |
| `hal_vcol` | `hal_interp4(hal_tri, hal_bc, 3)` |
| `hal_generated`, `hal_object` | `_generated_frame` / `_object_frame`'s own lines and per-object tables, keyed by `td.y` |
| `td` (the triangle's texel: a per-object value) | `hal_tri_data(hal_tri)` |
| `f.tri`, `f.bary` (the Wireframe node in world units) | a two-member record holding `hal_tri` and `hal_bc` |
| an image | `material._texture_sampler`'s functions, the frame pass's own arithmetic, with the image the frame pass uploaded |

These are the frame pass's expressions (`hal_read_gbuffer` and the prelude
of `assemble_frame`'s main) through the frame pass's functions:
`gpu/gbuffer.ATTR_FNS` and `TRI_FNS` are slices of `gbuffer.GLSL`, taken at
import, not a second copy. The constants the chain is emitted under
(`gpu/shade.chain_consts`: the texture dials, the per-object tables, what
the mesh carries) are the expressions `plan_frame` writes into its `consts`;
`test_b5` holds all 24 keys to that dict's values on a real plan.

What it refuses, each by name:

| the chain | reason given |
| --- | --- |
| reads Window coordinates, or anything through `vUV` | `its alpha chain reads the screen position` |
| reads a per-frame scalar (a pattern that moves with the clock) | `its alpha chain reads a per-frame value (hal_time)` |
| holds a Bump | `a Bump node in its alpha chain (the height pre-pass is a screen pass)` |
| holds a coded shader | `a coded shader in its alpha chain (...)` |
| samples an image the clip stage filters by its screen footprint (Trilinear, Summed-Area, the mip level roads, on a raw flat UV lookup) | `the TRILINEAR footprint of the image in its alpha chain (...)` |
| reads an engine table, the tangent, another member of the frame's fragment record | named |
| holds a node without an emitter, or a vector wired into the socket | the Emitter's own words |

The footprint rule is the CPU's: `_promote_clip` builds its shading context
with the pixel, so under a footprint filter a raw UV lookup reads a mip
footprint there, a field a geometry pass does not carry. An image behind a
LINKED Vector samples the top level on the CPU too, and is carried.

Two more walls stand in `realtime.cut_refusal` before any driver is asked,
for whatever the list above did not foresee: a name of the `hal_` namespace
the text reads and nothing declares or defines (said with what it is, where
known: `the view direction (hal_V)`, `the eye's position (hal_eye)`, `the
per-triangle table (...)`, `the corners' screen positions
(hal_vscreen_fetch)`), and a text Halcyon's own front-end will not compile
(the wall `device.compile_dynamic` keeps for every generated pass since
R253). A redefinition and a sampler count past the driver's are refused
there too. Each material's test is put to those walls on its own first, so
a chain a geometry pass cannot carry is declined by the material's name;
then the frame's whole program is, where it is more than one material's.

### 2d. The tests

`core/render._promote_clip`'s fragment test, and the statements the stage
writes for it (`realtime.cut_test_lines`):

| the clip stage (float32) | the fragment stage |
| --- | --- |
| `a = ev.input(node, sock, VALUE)` | `float hal_cut = <the chain>;` |
| Principled BSDF: `a = principled_shaded_alpha(a)`, which is `clip(1 - clip(1 - clip(a, 0, 1), 0, None), 0, 1)` | `float hal_pa = clamp(hal_cut, 0.0, 1.0);` `float hal_pw = max(1.0 - hal_pa, 0.0);` `hal_cut = clamp(1.0 - hal_pw, 0.0, 1.0);` |
| `if st.alpha_threshold > 0: a = where(a >= st.alpha_threshold, a, 0)` | `hal_cut = (hal_cut >= T) ? hal_cut : 0.0;` (emitted only when the threshold is above 0) |
| `keep = a >= float32(max(alpha_clip, 1e-6))` | `if (!(hal_cut >= C)) { discard; }` |

`T` and `C` are written with nine significant digits, which read back as the
same float32. A NaN fails every compare on the CPU and is kept by none; the
stage's last test is written as `!(x >= C)` for that reason, and the
Principled branch discards a NaN before its clamps, whose result for a NaN
GLSL leaves to the driver.

Measured (`test_b2`): for Clip Thresholds 0.2, 0.4, 0.5, 0.7, each with an
Alpha Threshold of 0 and of 0.3, for both nodes, the stage's verdict on
20,006 alphas (0 to 1 in steps of 1/20000, the two thresholds themselves, a
NaN, -1 and 2) is the NumPy statements' verdict on every one. R256's corner
is among them: Alpha 0.2 at Clip Threshold 0.2 is not there on a Principled
BSDF and is there on a Halcyon Shader.

### 2e. A constant alpha

A socket that is not linked (or a material without a node tree) has one
alpha. `realtime.cut_keeps_constant` runs the stage's statements on that one
float32 when the kit is built: the material's triangles are in the pass and
drawn whole (no arm of the program is theirs), or they are not in the
batch. A pass of such materials alone is `HAL_RT_CUT`, a program that tests
nothing and binds nothing beyond the ids pass's constants. In the test
scene a global Alpha Threshold of 0.75 takes Bead (Alpha 0.7) and Plain
(Opacity 0.6) out this way, as it takes them out of the CPU's G-buffer. A
material `core/scene.material_is_absent` already removed from both passes (a
constant below its own Clip Threshold) never reaches the stage.

### 2f. The depth

The clip stage rasterises into a depth buffer seeded with
`raster.abuf_depth_limit(D) = D + |D| * 4e-6 + 1e-7` of the opaque depth
`D`, so a cut-out at depth `z` is kept over an opaque surface where
`z < limit(D)` (a shell lying on a skin, a card on a floor), and between two
cut-outs the nearer wins, ties to the lowest triangle id.

The hardware has one depth buffer and one LESS test. The opaque pass writes
`g(d) = d / 2` with `d = z / 2 + 1 / 2` rounded to the frame's z steps
(R255). The cut-out stage rounds `d` by the same statements and writes

    d' = d - (|2d - 1| * 2e-6 + 5e-8)        g(d')

which is the limit's two constants halved with the range
(`realtime.cut_limit`), taken at the fragment's own depth. Against an opaque
texel LESS then reads `z - tol(z) < D`, the clip stage's test with the
tolerance evaluated at `z` instead of `D`; where the test is close the two
differ by the tolerance of the tolerance, 1.6e-11. Against another cut-out
both sides carry the offset and the order is the surfaces' own.

Measured (`test_b3`), 6,000 opaque depths over the range, most near ndc 1,
each with a candidate from three tolerances (or three z steps, where a step
is wider) in front to three behind, both stages run through the front-end
and compared on the depths they wrote:

| z steps | wrong, more than 3e-7 from the limit | within 3e-7 of the limit: went the other way | ON the surface | four tolerances behind | cut-out order kept |
| --- | --- | --- | --- | --- | --- |
| 32 bits (no rounding) | 0 | 18 of 274 | all kept | none kept | yes |
| 24 bits | 0 | 17 of 305 | all kept | none kept | yes |
| 16 bits | 0 | 0 of 13 | all kept | none kept | yes |

3e-7 is `realtime.CUT_BAND`: the stage rounds `d` and `d` minus its offset
(half a float32 step of `d` each, 6e-8 of z), the opaque stage rounds its
own `d`, and `core/raster` rounds the limit twice; 2.4e-7 at the outside,
1.8e-7 the largest measured. The fake holds every cut-out draw of the suite
to that width (section 4).

**What the rounding is, step by step.** The band is not noise spread over
it. Asked where exactly the two verdicts part (600,000 opaque depths, a
cut-out placed step by step around the last one the CPU keeps):

| z steps | where the stage's verdict is not the CPU's |
| --- | --- |
| 16 bits | nowhere: the tolerance is an eighth of a z step, and both keep the cut-out at the surface's own step and drop it one step behind. Every one of the 65,536 steps was tried for a cut-out ON a surface: the stage drops it at one, step 0, the near plane itself (its depth cannot be written nearer than zero) |
| 24 bits | at ONE step, the last the CPU tolerates (the 32nd behind the surface at the median depth, up to the 34th): the stage drops that fragment at 36.3 % of the depths. At the first step the CPU drops, the stage keeps it at 0.12 %. Two or more steps to either side: 0 of 600,000 |
| 32 bits (no steps) | within 3e-7 of the limit, 10.7 % of the decisions; the farthest 1.8e-7 from it |

The 24-bit row is two float32 formats meeting: the CPU computes its limit in
ndc z, where a float32 near one has half a 24-bit step to round to, and the
stage subtracts in `d = z / 2 + 1 / 2`, where it has a whole one. So the
card's tolerance comes out one z step shorter than the CPU's at about a
third of all depths, and never more than one. A step is also what the ids
pass is off the CPU by at 24 bits since R255: its rounding statement,
`floor(d * hal_zq + 0.5) / hal_zq`, is float32 too, and lands on
`core/raster.quantize_depth`'s step for a third of the depths beyond twice
the near plane and one step farther for the rest (99.8 % at 16 bits; R255's
own `test_l2` allows it 1e-6 at 24). That is R255's statement and is not
changed here; it is why a step at 24 bits is below what this road can
promise on a card, and why the suite's fake stands on the CPU's z steps for
both passes.

What it is in a picture: a cut-out that lies BEHIND an opaque surface by
exactly the tolerance. Two surfaces that cross do not hold a pixel there (a
z step is far below a pixel's depth range). A decal on a wall under vertex
snap does: the snapped quad and the snapped wall are no longer one plane,
their depths differ by tens of steps across the decal, and where the decal
falls behind by the last tolerated step the fringe pixel can go the other
way. In the test scene under vertex snap that is 1 pixel of 4,800
(`test_a4`).

### 2g. Which barycentrics (found here, and fixed)

The ids texel stores two barycentrics and the third rebuilt as
`1 - b0 - b1` (`gbuffer.pack_ids`), and the frame passes interpolate with
that triple. The first version of the stage did the same. The clip stage
interpolates with the three the rasteriser computed (`ShadeJob.context` is
handed the fill's own `b`). The two triples differ by one float32 step in
the third weight, which is a different TEXEL exactly where an interpolated
coordinate sits on a texel edge. Under vertex snap (grid 2) pixel centres
land on triangle edges, the test ball's v coordinate is a multiple of 1/16
along such an edge and its image is 16 texels high: two pixels of 4,800 took
the neighbouring texel's alpha and went the other way from the CPU's.

The stage now interpolates with `hal_b` itself, the rasteriser's triple, and
writes the texel with the rebuilt third as before. Under vertex snap the
moving frame is the same bits. This is the cause R256 named for its own
one-step case (its section 9), met from the other side; the frame passes are
not changed here.

### 2h. One pass, not a pass a material (found by review, and rebuilt)

The first version of this round drew a pass for each punch-through
material, in material order, each with a program and a batch of its own. An
independent review of it found what that order does at a tie.

`core/raster` gives a pixel that two fragments reach at ONE depth to the
lowest triangle id, whatever the two wear. Under a LESS test the hardware
keeps the first drawn of equals. Inside one material's batch, in ascending
id, the two rules are one. Across two passes the tie went to the material
drawn first, the lower material INDEX, and material order is not triangle
order: an object that comes earlier in the scene may wear a later material.

Ties between cut-outs are not rare. Two decals on one plane tie at any z
bits wherever they overlap, and at 16 bits any two cut-out layers inside one
z step do (about 0.4 m at 50 m with the near plane at 0.1). The reviewer's
scene, two overlapping cards on one plane whose triangles are in the
opposite order to their materials: the first version armed and its
G-buffer at the other camera held the wrong card on 60 of 4,800 pixels at
16 z bits, 18 at 24 and 6 at 32. The trial does not fence that: it refuses
above 2 % at the camera the kit is first armed at, and a trusted structure
is not tried again. It was a deterministic difference the simulator
reproduces, so by the rule of the house it had to be drawn right or
declined.

It is drawn right. The pass is ONE draw of every punch-through triangle in
ascending id, by one program that selects the test by the triangle's
material (2b). The first drawn of equals is then the lowest triangle id
by construction, across materials as inside one. `test_a7`: two cards on
one plane, drawn whole and tested per fragment, at 16 and at 24 z bits;
three cards whose two materials' triangles interleave; two cards 3 mm apart
at 16 z bits (inside one step). Each is the same bits as the standard
road's frame, with the same triangle on every pixel of the G-buffer.

What it costs: every image of every cut-out of a frame is bound in one
stage, and a pass binds as many textures as the driver says
(`device.max_fragment_samplers`: sixteen at the least, the limit every
frame pass is planned under), the attribute atlas and the triangle texel
among them. Images are shared between materials (2b); past the limit the
frame is declined by name, `the cut-out pass of N materials binds M
textures in one pass, the driver K` (`test_c4`), and navigates on drafts as
it did before this round. A change to one material's threshold or chain is
a new text for the one program.

The review also found the first version's batch cache growing without bound
(a group of per-material batches that was never evicted while the mesh
stood: 151 batches held after 50 edits of a threshold). The group is gone
with the per-material batches (section 3). And it asked for a frame with no
opaque triangle not to build a batch of no vertices (2a).

## 3. The door

**`device.draw_mesh`, state `keep`.** `_draw_mesh_impl` cleared colour and
depth at every call. With `keep` it clears neither; everything else it sets
and puts back is as before (LESS, the depth mask, the culling, the winding,
no blending, no scissor).

**A pass without a batch.** `draw_mesh(shader, None, ...)` is the clear and
nothing else: no program is bound, no constant set, nothing drawn. The ids
pass of a frame whose every surface is a cut-out is that.

**`device.mesh_batch` is R255's, unchanged.** It holds `MESH_BATCH_MAX` (4)
batches and parks the least recently used. A frame with cut-outs asks for
two (the opaque triangles; every cut-out triangle). A cut-out program is
another text after each edit of a threshold or a chain, so each such edit
asks for one new batch of the cut-out triangles; the ids batch is used at
every arming and stays, the batches of earlier texts leave in turn
(`test_d3`: twelve edits, never more than four held).

**What was read, and what was not.** The three bodies only a real Blender
runs were read by R255 against Blender's `gpu` source, and `test_d3` holds
what this round changes in them to that reading with R255's stand-in `gpu`
module: the test scene's cut-out program and the pass of constants compile
through `_compile_mesh_miss` with every push constant and sampler declared
once; a `keep` pass issues no `clear`, draws under LESS with the mask open
and unculled, sets every constant and binds every sampler, and puts the
state back; a pass without `keep` still clears first; a pass without a
batch clears and draws nothing. For this round four files were read on
Blender's `main` branch:

- `source/blender/gpu/intern/gpu_framebuffer.cc`: `GPU_offscreen_create`
  makes the depth attachment only when asked, as
  `SFLOAT_32_DEPTH_UINT_8` (a 32-bit float depth); `GPU_offscreen_bind`
  pushes the previous framebuffer and binds, and clears nothing;
- `source/blender/python/gpu/gpu_py_offscreen.cc`: the Python `GPUOffScreen`
  always asks for the depth attachment and for no clear, and its `bind()`
  calls `GPU_offscreen_bind`;
- `source/blender/python/gpu/gpu_py_batch.cc` and
  `scripts/modules/gpu_extras/batch.py`: `batch_for_shader` asks the shader
  for its attribute names and types and nothing else, and `draw(shader)`
  sets the shader on the batch.

So what the ids pass left in the colour and the depth of an offscreen is
there at the next bind, as far as those wrappers go. NOT read: the backends'
own framebuffer bind (`FrameBuffer::bind` and what OpenGL, Vulkan and Metal
do with the attachments' load actions when no clear was asked). That is a
reading, not a run.

**A driver's verdicts.** What each failure is a verdict on:

| what happens | verdict | on |
| --- | --- | --- |
| a material's test does not pass `cut_refusal` | `cut-out '<material>': its alpha test <why>` | the frame; nothing is asked of the driver |
| the frame's program does not (more textures than a pass binds) | `the cut-out pass of N materials <why>` | the frame; nothing is asked of the driver |
| the driver refuses the cut-out program | `the cut-out pass (<tested materials>): the driver refused its program (...)` | the frame; `device.compile_mesh` remembers the key and does not hand it over twice |
| the cut-out pass raises when it is drawn | `the cut-out pass failed (...)` | the frame structure (the ids pass drew: not the session) |
| the pass draws other holes than the CPU's | `the hardware G-buffer differs from the CPU's on N% of pixels` (R255's trial) | the frame structure |
| the ids pass itself is refused or fails | R255's: the session |

The frame's structure name (`kit.sig`, which the session's verdicts are kept
under) gains one part when there are cut-outs, the program's name and each
material's (index, tested or whole), and is the five-part name it was when
there are none.

## 4. The fake device's twin

`tests/fakedevice.Device.draw_mesh` keeps, per target, what a driver would
hold after a mesh pass: the picture, per pixel the depth the rasteriser
kept, and per pixel the depth the fragment stage WROTE from it (for the ids
pass, the stage's own statements on that depth; the clear's 1 where nothing
drew).

For the pass with `keep`, `realtime.simulate_cut_pass`:

1. hands `core/raster.rasterize` the batch's own float32 positions, the
   draw's matrix rows, grid, pixel shift, z steps and cull state, with no
   depth test, and collects every fragment (pixel, triangle, depth,
   barycentrics). A batch that is not in ascending triangle id is refused;
2. runs the pass's fragment text through Halcyon's GLSL front-end over all
   of them at once (`run_cut_fragment`), with the draw's own push constants
   and textures, each fragment at its own depth (which arrives already on
   the frame's z steps, so the text's own rounding statement is switched
   off for the run). It takes the lanes the text did not `discard`, checks
   that the texel written for each is the one the ids pass would write, and
   reads the depth the text wrote;
3. resolves on the CPU's rules, `_promote_clip`'s: a fragment is kept where
   its depth is under `abuf_depth_limit` of the held one, the nearest wins,
   and of two at one depth the first in the batch;
4. runs the HARDWARE's order beside that: each fragment's written depth
   against the written depth the ids pass left, LESS, the smallest written
   depth winning, the first drawn of equals. Wherever the two orders give a
   pixel to different triangles, the fragments have to be within `CUT_BAND`
   of the limit or of each other; if not, the draw fails by name (`the
   depth the stage writes decides N fragments otherwise than the tolerant
   limit`). The pixels where they differ inside the band are counted;
5. writes the winners of step 3 into what the target holds.

A pass on top of a target no mesh pass has just drawn, one whose samplers or
constants are not all set, or one drawn under another orientation than the
pass before it, is refused, as a driver would draw garbage. The fake's
`compile_mesh` learned what a fragment stage with functions of its own
needs: a name the text itself defines is the text's; a name it defines that
the CreateInfo also declares, or any `uniform` / `in` / `out` line, is a
redeclaration and is refused.

**What this proves and what it does not.** The coverage, the depth and the
barycentrics are the CPU rasteriser's, as for every pass of the real-time
road on the fake: the driver's fill is not modelled. The alpha IS the
stage's own text, statement by statement, in float32. The depth of the
picture stands on the CPU's z steps and the CPU's limit, as the ids pass
does on the fake (R255: "the z steps are the CPU rasteriser's"); the
stage's own depth is not taken on trust for that, it is held to the limit
on every fragment of every draw, outside the float32 band of section 2f.
`test_b6` is the control: a stage with no offset, one with the offset the
wrong way, and one with a thousand tolerances each fail the first frame
that has a cut-out near a surface, by what the depth did (`dropped by its
own depth`, `kept by its own depth`), and the trial refuses the kit.

What the band holds in the suite's frames: 0 pixels in every look of section
5 but two. The test scene under vertex snap has 1 (section 2f). Two cards on
one plane at 32 z bits have 9: with no z steps, which of two coplanar
surfaces is nearer at a pixel is float32 noise of the interpolation, the
CPU's on the fake and a card's own on a card, for opaque surfaces as for
these.

## 5. Measured

**The frame** (`test_a1` to `test_a6`). The test scene, "the garden", has
eight materials on eight objects: Floor (opaque); Leaves (a ball, a
Principled BSDF, an image whose alpha takes every value); Crate (a box, a
Halcyon Shader, an image's 0-or-1 alpha on Opacity); Bead (a Principled BSDF
at a constant Alpha 0.7); Block (a Halcyon Shader at a constant Opacity
0.8); Card (a quad lying exactly on the floor's plane, a Principled BSDF,
the 0-or-1 image); Ghost (a Principled BSDF at Alpha 0.3: absent); Plain (no
node tree, Opacity 0.6). All Alpha: Clip at 0.5. The demo scene (floor,
ball, box) carries the single-material looks.

| look | arms | moving frame against the standard road's |
| --- | --- | --- |
| the garden, Transparency: Sorted | yes: one cut-out pass, 6 materials (3 tested, 3 whole) | the same bits |
| the garden, Transparency: A-Buffer | yes, the same pass | the same bits |
| Clip Threshold 0.2, 0.8 on Leaves and Crate | yes | the same bits |
| Alpha Threshold 0.75 (Sorted, A-Buffer) | yes, 4 materials (Bead and Plain are gone, on both roads) | the same bits |
| Alpha Threshold 0.3 under Clip Threshold 0.6 | yes | the same bits |
| two Principled cut-outs (R256's `test_r2` scene) | yes | the same bits |
| a Linear-filtered image on both nodes | yes | the same bits |
| the N64's three-point filter | yes | the same bits |
| a painted layer's alpha (Color Attribute) on both nodes | yes | the same bits |
| Math nodes over the image; a binary alpha on a Blend material | yes | the same bits |
| Generated, Object, UV coordinates behind the alpha | yes | the same bits |
| six pattern nodes, Blender's Checker, a per-object value, a wire mesh | yes | the same bits |
| backface culling, a 16-bit and a 32-bit z-buffer, vertex snap, the Direct3D pixel centre, fog, Shading Rate Vertex and Face, ray-traced shadows, ordered dither at 15 bits | yes | the same bits |
| two cards on one plane, materials against the triangle order: drawn whole and tested, at 16 and 24 z bits; three cards, the materials interleaved; two cards 3 mm apart at 16 bits; two on one plane at 32 bits (2h) | yes | the same bits |
| every surface of the demo scene a cut-out (no opaque triangle) | yes: the ids pass is its clear, one batch | the same bits |
| the card sunk 5 mm UNDER the floor | yes | the same bits; the card is in the pass and on no pixel |

44 looks in all. For each: the moving frame is the same bits as the standard
road's frame at the other camera (`numpy.array_equal`, not a share), the
hardware G-buffer holds the same triangle and the same barycentrics as the
CPU's on every pixel, and one ids draw is followed by one cut-out draw. In
the garden the G-buffer at the other camera holds every cut-out with a
surface and not the absent one, and 141 pixels of the card lying on the
floor: the tolerant limit, through the kit. Against the same frame under
Transparency: None (every surface solid) 13.6 % of the pixels differ, so the
holes are in the picture that is being compared. The viewport loop
(`test_e1`) adds two: a moving view over the garden under Sorted and under
A-Buffer is a slice drawn by the kit, and at rest the refine that replaces
it is the same bits.

**Fragment for fragment** (`test_b1`). The refine's camera is not the test:
the standard road is rendered at the other camera with a spy on
`raster.rasterize` that records every question the clip stage's own test was
asked (triangle, barycentrics) and its answer, and the kit's ONE fragment
stage is handed the same fragments, of every material at once: it finds
each fragment's own test itself.

| look | fragments the clip stage was asked | the stage's verdict differs on | kept by both |
| --- | --- | --- | --- |
| the garden | 3,756 | 0 | 2,560 |
| under an Alpha Threshold of 0.75 | 2,936 | 0 | 1,582 |
| Clip Thresholds 0.2 and 0.8 | 3,756 | 0 | 2,150 |
| Linear-filtered images | 3,756 | 0 | 2,438 |

**A sweep of what an alpha can be made of.** Every pattern node the engine
has (34, from `nodes/pattern_nodes.SPECS`) and ten of Blender's and
Halcyon's other nodes, each behind a Greater Than on the ball's Alpha, the
kit's moving frame against the standard road's:

| result | nodes |
| --- | --- |
| arms, the same bits (34) | Marble, Wood, Granite, Dents, Crackle, Weave, Scratches, Tiles, Spiral, Noise, Gradient, Cells, FurTufts, Bozo, Agate, Leopard, Onion, Bumps, Wrinkles, Brick, Hatching, Scribble, Stipple, Charcoal, PaintStrokes, Wash, Paper; Blender's Checker, Gradient, Wave, Magic; Hair Info; Random Per Object; Wireframe (world units) |
| declined: a per-frame value (6) | Plasma, Ripples, Starfield, Caustics, Water (`hal_time`), Static (`hal_frame`) |
| declined: the view (4) | MatcapUV, Layer Weight, Fresnel (`hal_V`), Geometry's Backfacing (`hal_eye`) |

No look raised, and none drew another picture. Three of the 34 say little
at this threshold: Magic and Hair Info keep no pixel of the ball on either
road, Scratches one. (Wireframe in pixels and Geometry's Random Per Island
are declined by the names of the tables they read; `test_a6` pins a subset
of all of this.)

**The strict gate.** `tests/glsl_strict.py` (a tool, not a suite member:
it needs glslang) had no geometry pass in it; R255's four ids programs had
been judged by the simulator alone. `check_realtime` now compiles each
geometry program as the unit the device's CreateInfo makes of it -- the
vertex inputs by slot, the interface by its interpolation, the push
constants as uniforms, the samplers by index, one colour out,
`layout(depth_any) out float gl_FragDepth` -- and LINKS the two stages.
glslang 15.1.0 accepts all 44 as desktop GLSL 4.30: the four ids programs,
the pass of constants, and 39 generated cut-out programs, one a scene (the
garden under its thresholds and three filters, two cards on one plane, a
frame with no opaque surface, a painted layer, every pattern node, Checker,
a per-object value, the Wireframe node; seven more scenes are declined by
name and build no program). The whole gate passes on this tree with 611
distinct texts, 567 on HEAD, and every other verdict line is HEAD's. As a
check of the check, glslang refuses the same unit with an undeclared name,
with `main` defined twice, and with an interface member the two stages type
differently (it lets through a fragment input the vertex stage never
writes, as GLSL does).

**Cost.** Building the garden's cut-out pass as text (three chains, the
walls for each and for the whole) takes 7 ms the first time and 1 ms after;
a moving frame's CPU side is 1.3 to 1.5 ms with the pass and 1.4 to 1.5 ms
on the same scene under Transparency: None without it. The pass adds
nothing per pixel on the CPU. What it costs a card was not measurable here:
one more draw of the cut-out triangles, a few texture fetches a fragment,
and a branch on the material where more than one is tested.

## 6. Neutrality

- **117 frames are the same bits on HEAD and on this tree**: 39 looks (the
  demo scene under thirteen settings; the garden and R256's two-cut-out
  scene under ten each, the four Transparency modes among them; blended and
  mapped scenes under Sorted and A-Buffer), each as the GPU device's frame
  at rest at two cameras and as the CPU device's frame. In all 39 the GLSL
  of the frame passes is the same text (one SHA-1 over the plan's sources),
  which is what `_value_socket`'s lifting had to leave alone.
- `tests/test_r255_realtime.py` (49 tests, 514 checks) and
  `tests/test_r255_principled.py` pass unchanged;
  `tests/test_r256_principled.py` (33 tests) passes with the one pin of
  section 7. A frame without cut-outs carries no clip mark, builds no
  cut-out pass, keeps its five-part structure name and draws one ids pass a
  frame (`test_f1`).
- The clip mark is built only while a frame is being recorded: a frame
  nobody arms from pays nothing for it (`test_f2`, by counting the calls).
- With Real-Time Navigation off, on Device: CPU, or at F12, nothing of this
  round runs.

## 7. Pins changed

- `tests/test_r256_principled.py`, `test_r2`: the line R256 pinned for this
  day. Cut-outs under Transparency: Sorted were declined as `see-through
  surfaces`; they arm now, under Sorted and A-Buffer, and the test says so.
  The decline line stays pinned in that test on a blended alpha, with the
  material's name.
- `tests/fakedevice.py`: `compile_mesh` accepts a stage with functions of
  its own and refuses a redeclaration; `mesh_refuse` may be a callable that
  answers per program name; `draw_mesh` runs a `keep` pass through
  `simulate_cut_pass`, holds the target's depths between the two passes,
  counts the band's pixels draw by draw, and takes a pass without a batch
  as its clear.
- `tests/test_r257_cutouts.py` is new: 25 tests in sections A to F, 620
  checks. Every one of the tests fails on HEAD (run there with this file
  beside HEAD's own engine and test support: 84 failed checks, at least one
  in each test; section A's by the old decline line).
- `tests/glsl_strict.py` (the optional gate) gains `check_realtime`,
  `mesh_unit` and `link_sources`.

## 8. Not proven, and what is left

- **No driver has drawn the cut-out pass.** Beyond what R255 listed for the
  ids pass, what the first real card can still say, each of which the trial
  compares with the CPU's G-buffer before a moving frame is shown:
  - *the depth at the tolerance's edge* (section 2f, which has the
    numbers). At 24 z bits the card's tolerance is one z step shorter than
    the CPU's at about a third of the depths: a cut-out lying behind a
    surface by exactly the last tolerated step is kept by the CPU and
    dropped by the stage's float32. With no z steps the same holds within
    3e-7 of the limit. At 16 bits the two agree at every step but the near
    plane's own. And the offset is smallest where ndc z passes through
    zero, a thin shell around twice the near-plane distance (ndc z within
    0.035 of zero is 1.93 to 2.07 near-plane distances): one to two float32
    steps there, so a cut-out lying exactly on an opaque surface that close
    to the camera may lose the pixel on a card whose depth attachment has
    fewer bits than Blender's `main` gives it (a 32-bit float).
  - *the z steps themselves at 22 to 24 bits.* The ids pass's rounding
    statement is float32 and lands one step from `quantize_depth`'s for
    most depths at 24 bits (section 2f). It is R255's, both passes use it,
    and the two therefore agree with each other; neither is the CPU's to
    the step there. Not changed in this round: it is the opaque pass's
    statement. `roundEven(d * hal_zq) / hal_zq` is `quantize_depth`'s own
    `np.round` (the post stages already write their rounding that way), a
    one-statement change to both stages and a tightening of R255's
    `test_l2`; it belongs to a round of its own, with the opaque pass's
    tests in front of it.
  - *the fill at a hole's edge.* A hole's edge is a silhouette, and the
    hardware's interpolated barycentrics are not the CPU's to the bit: where
    a coordinate sits on a texel edge (2g) the card decides.
  - *`discard` with a written depth, a branch on a value read from a
    texture*, and whether every backend keeps the depth attachment's
    contents between two binds (section 3: read, not run).
  - *what the pass costs*: one more draw of the cut-out triangles with a
    few texture fetches per fragment. No number.
- **More cut-out images than one pass binds.** The materials of a frame
  share one program (2h): past the driver's texture limit (sixteen at the
  least), the attribute atlas and the triangle texel among them, the frame
  navigates on drafts, by name. Two programs would need a rule for which
  triangles go in which without breaking the tie rule of 2h. Not done.
- **Two cut-outs on one plane with no z steps (32 bits)**, and any two
  surfaces there: which is nearer at a pixel is the rounding of the
  interpolation, the CPU's or the card's. As for opaque surfaces since
  R255.
- **Blended layers.** A frame with one blended material navigates on drafts.
  Drawing layers exactly would mean the CPU's sort and its capped fragment
  lists on the card.
- **Cut-outs under Painter's algorithm.** The pass draws ranks there; the
  limit could be folded into the rank table per frame on the CPU. Not done.
- **Cut-outs under affine texturing** are layers on the CPU too (the stage
  refuses them), so this is the row above.
- **An image filtered by its footprint in the alpha chain**, and the chains
  of section 2c's refusal table: each is a frame on drafts, by name.
- **A material whose triangles carry an index no plan claims** draws nothing
  in the stage and nothing here; not tested beyond the code path.
- **Blender's exporter was not run.** The test materials are written the way
  `export.py` writes them: Alpha Mode and Clip Threshold as Material fields,
  `has_alpha` as the attribute it adds.

## Files

`gpu/realtime.py` (the cut-out pass: `cut_program`, `cut_test_lines`,
`cut_keeps_constant`, `cut_refusal`, `cut_fragment_source`, `_cut_plans`,
`_arm_cuts`, the kit's draw, `_frame_refusal`, the `'cut'` verdict, the
twin `simulate_cut_pass`, `run_cut_fragment`, `written_depth`,
`simulate_clear` and `CUT_BAND`), `gpu/material.py` (`assemble_cutout`,
`_value_socket`), `gpu/gbuffer.py` (`ATTR_FNS`, `TRI_FNS`), `gpu/shade.py`
(`chain_consts`), `gpu/device.py` (`draw_mesh`'s `keep`, and a pass without
a batch), `core/render.py` (the clip mark), `properties.py` (the Real-Time
Navigation tooltip), `tests/test_r257_cutouts.py` (new),
`tests/fakedevice.py`, `tests/test_r256_principled.py` (the pin above),
`tests/glsl_strict.py` (the geometry passes in the strict gate),
`tests/run_all.py`, this file.
