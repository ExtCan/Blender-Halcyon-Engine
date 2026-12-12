# R256 -- a blend of master shaders with an empty side

The report: "In the Halcyon render engine add-on (this repository), a **Max
Composite** material (`HALCYON_MaxCompositeNode`) whose **Base** socket is
unlinked draws a different picture on **Device: GPU** than on **Device: CPU**
when its layers are master shaders (Halcyon Shader nodes). The project's rule
is that the GPU device draws the CPU device's picture or refuses the material
by name and shades it on the CPU; "a different picture is the worst outcome
there is". Make this case obey the rule."

R255 found this while testing blends of Blender's own BSDF nodes, measured two
cases and left it alone (`docs-dev/r255/realtime.md`, 5b, "Found and not
changed"): its rule acts only where a Blender BSDF node is among the leaves.
This round is the fix. The Composite's missing Base turned out to be one face
of something wider -- the same lost weight sat under every blend of master
shaders with an empty side -- and one part of it no colour chain can carry.
So the answer has two halves: the emitters carry the weights where a chain can
(section 2), and the route rule refuses by name where it cannot (section 3).

**Roads checked.** As in R255, everything here was measured headless: the CPU
device's frame against the driver road's through `tests/fakedevice` (the GLSL
front-end's simulator behind the driver's own rules), on the demo scene's
Ball. Neither Blender nor a graphics card was available to this round.
"Apart" is the largest difference of any channel of any pixel. Frames are
96 x 72 unless a size is given; the Ball covers 339 pixels of that. The
masters are Halcyon Shaders that differ in colour (red, blue, green).

## 1. What was wrong

For master shaders the CPU builds a material's colour in
`render.closure_to_surface`, the master branch. Every master shader node is
ONE lobe of the master kind at weight one; the blend nodes above it multiply
that weight down the tree (`nodeeval.n_mix_shader`, `_mx_weighted`,
`n_mx_composite`); and the surface is

    W      = the sum of the lobes' weights
    colour = sum(colour_i * w_i / max(W, 1e-6)),  times W where W > 1.000001

-- each lobe's colour by its SHARE of the total, and the total's own scale
where it passes one (the sum an Add makes). Every other parameter -- the
levels, the highlight, the opacity -- is the same share-weighted mix, without
the scale.

The frame pass carries ONE colour chain for a material, and the blend
emitters wrote the weighted SUM into it: `mix(a, b, f)`, `a + b`,
`base + top * k`. That is the CPU's colour exactly as long as W is at least
one, and W is at least one as long as every side of every blend under the
Surface is linked. (R255's write-up calls the two "the same by construction"
for master shaders. They are, with every side linked.)

An EMPTY side takes its share of the weight with it on the CPU. The emitters
let such a side drop out and handed the other one on at full weight
(`_mx_mix_chains(em, None, layer, a)` is `layer`). That is the CPU's answer
for one node alone -- a lone lobe is all of the share there is, at any
weight -- and stops being it the moment a second lobe is weighed against the
first:

- **Max Composite, an empty Base, two Mix layers at Amount 0.5.** CPU: the
  first layer keeps weight 0.5 and the second halves it: weights 0.25 and
  0.5, a third of the first and two thirds of the second. Driver: the first
  layer arrived whole, so half of each.
- **Max Composite, an empty Base, one Add layer at Amount 0.5.** CPU: one lobe
  at weight 0.5 is the whole surface, at full strength. Driver:
  `layer * min(amt, 2.0)`, half strength.
- **Max Shellac with an empty Base** above Color Blend 1: the CPU's surface is
  the Shellac side times the factor; the driver dropped the factor.
- **A blend one of whose sides is a blend with an empty side.** The inner
  blend arrives at part weight on the CPU and arrived whole on the driver.
- **A blend with nothing linked to it** emitted a constant black; the CPU
  shades the material's own fallback surface.
- **Blender's own Mix Shader and Add Shader** never got that far: their
  emitters tripped over the bare socket and the frame fell back to the CPU
  with a Python error for a reason (`float() argument must be a string or a
  real number, not 'NoneType'`).

Engaged on Device: GPU and compared with the CPU device's frame, on the tree
before this round. A Max Composite with an empty Base, by its layers and
their Amount ("agrees" is within 3.3e-06):

| layers | 0.25 | 0.5 | 1 | 1.5 |
| --- | --- | --- | --- | --- |
| two Mix layers | 0.696 | 0.361 | agrees | agrees |
| one Add layer | 1.704 | 1.136 | agrees | agrees |
| two Add layers | 0.662 | agrees | agrees | agrees |
| a Mix layer, then an Add layer | 1.079 | 1.136 | agrees | agrees |
| an Add layer, then a Mix layer | 0.832 | 0.421 | agrees | agrees |
| one Mix layer (one node alone) | agrees | agrees | agrees | agrees |
| a linked Base under one or two Mix layers | agrees | agrees | agrees | agrees |

Every figure is on all 339 pixels. The Add layer's 1.136 is the red Halcyon
Shader; a blue or a white one is 1.204 apart, the figure R255 wrote down.

And the same weight, lost elsewhere:

| material | apart |
| --- | --- |
| Max Shellac (nothing, master) at Color Blend 1.5 | 1.136 |
| Max Blend (Max Blend (master, nothing), master) | 0.361 |
| Mix Shader (Max Blend (master, nothing), master) | 0.361 |
| Add Shader, or Max Shellac, over the same two | 1.136 |
| Max Composite with that Max Blend for its Base, or for a Mix layer over a linked Base | 0.361 |
| Max Composite (an empty Base, two Mix layers) whose first layer is a Max Composite with an empty Base | 0.650 |
| Max Blend (Max Double Sided (master, nothing) at Translucency 0.3, master) | 0.191 |
| Max Blend (Max Top/Bottom (master, nothing), master) | 0.638 on 177 pixels |
| Max Composite, a linked Base under a Mix layer that is a Max Blend of nothing | 1.136 |
| two Mix layers over an empty Base, lit at the vertices / at the faces | 0.430 / 0.401 |
| ... the first / the second Amount driven by an image | 0.691 / 0.287 |
| a Max compound with nothing linked to it (each of the five) | 1.926, black |
| a Mix Shader or an Add Shader with a bare socket, over masters | the CPU's frame, for a Python error |

## 2. The emitters carry the weights (`gpu/emit.py`)

Where a blend of master shaders alone has an empty socket anywhere under it,
its emitter now writes what the CPU computes, lobe by lobe
(`_lobes_by_share`): the weights the evaluators multiply down the tree, their
total, each lobe's colour by its share, the total's scale past one. For two
Mix layers at 0.5 over an empty Base:

    vec4 _v1 = vec4(1, 0.1, 0.1, 1);          // the first layer's chain
    float _v2 = max(0.5, 0.0);
    float _v3 = min(_v2, 1.0);                // its Amount
    vec4 _v4 = vec4(0.1, 0.1, 1, 1);          // the second layer's chain
    float _v5 = max(0.5, 0.0);
    float _v6 = min(_v5, 1.0);                // its Amount
    float _v7 = 1.0 - _v6;
    float _v8 = _v3 * _v7;                    // the first lobe's weight
    float _v9 = _v8 + _v6;                    // W
    float _v10 = max(_v9, 1e-6);
    float _v11 = _v8 / _v10;
    vec4 _v12 = _v1 * _v11;
    float _v13 = _v6 / _v10;
    vec4 _v14 = _v4 * _v13;
    vec4 _v15 = _v12 + _v14;
    float _v16 = (_v9 > 1.000001) ? _v9 : 1.0;
    vec4 _v17 = vec4(_v15.rgb * _v16, _v15.a);

One operation a statement, in the order `closure_to_surface` takes them
(`wsum`, `norm_w`, `hmix`, `over`). The alpha is the share-weighted one and
takes no scale: the CPU's opacity is an `hmix` like every other parameter,
and the albedo pass hands that to the decal combines.

- **Which trees.** `_blend_by_share` reads the tree under the blend through
  the R255 rule's own function (`material._shader_sides`, so the emitters and
  the rule cannot disagree about what a side is): a socket the blend emitters
  read stands empty somewhere under it, and every leaf is one of the seven
  master shaders (`MASTER_NODES`: the nodes whose closure is one lobe of the
  master kind at weight one, the seven `material.master_node` knows).
- **Seven blends, one reading.** Each blend node has a reading of its lobes
  that is its evaluator, term for term (`_BLEND_TERMS`): the Mix Shader
  (`a * (1 - fac)`, `b * fac`), the Add Shader, the Max Blend (through its
  curve), Double Sided (the facing weight), Top/Bottom, Shellac
  (`Base * 1`, `Shellac * k`) and the Composite's fold, which skips a layer
  with no lobe before it reads that layer's Amount, as `n_mx_composite` does.
  A blend that feeds two others is read once; one that feeds itself is
  refused by name.
- **A Mix Shader's reading takes both sockets, whatever its Fac.**
  `n_mix_shader` keeps the side a pinned Fac drops IN the closure, at weight
  zero, and a closure of such lobes is still a layer to the Max Composite
  above it (`if not len(layer)`), whose Amount then weighs everything under
  it down. The first cut of this round read a pinned Mix Shader as the one
  side it keeps, the way the route rule does, and lost that layer; a
  Composite with a linked Base under a Mix layer by a mask, the layer a Mix
  Shader pinned onto its empty side, would have engaged with the Base at
  full weight on the pixels where the CPU leaves it none. It is refused by
  name now (section 3), and `test_d1` and `test_d2` hold it.
- **Everything else keeps its text.** With every side linked the sum IS the
  colour, and those trees emit the GLSL they emitted: 41 graphs compared with
  the tree before this round, byte for byte -- one node; fully linked blends
  of masters through every one of the seven nodes, nested, pinned, with a
  skipped layer; every blend over Blender's own BSDF nodes that R255's table
  holds, empty sides included; the emission slot's reading of a bare socket;
  a chain marked for the texel lifter. With a Blender BSDF node among the
  leaves the R255 rule grants or refuses the frame as before.

## 3. A weight that reaches zero is refused by name (`gpu/material.py`)

By share, the colour is right at every weight above the CPU's own floor. What
no colour chain carries is the rest of the surface at weight ZERO: there
`closure_to_surface` divides by its floor, not by the total, so the surface
has no level, no highlight and no opacity left -- and the frame pass bakes
those once for the material, from sixteen fragments
(`shade._probe_material`). Where the weight is zero on every pixel the baked
values are zero too and the frame agrees. Where it is zero on SOME pixels the
probe refuses the frame if a fragment lands on one ("diffuse_level varies
across the frame"), and draws another picture if none does. On the tree
before this round:

| material | apart |
| --- | --- |
| Max Blend (master, nothing), its Mix Amount a mask on 18 of the Ball's 339 pixels | 1.693 on those 18 |
| Max Composite, an empty Base, one Mix layer (or one Add layer) whose Amount is that mask, Transparency None | 1.693 on 18 |
| Max Shellac (nothing, master), its Color Blend that mask, Transparency None | 1.693 on 18 |
| Max Double Sided (master, nothing) at Translucency 0, 72 of the Ball's faces stored facing away | 1.693 on 15 |

(The last one drew the CPU's picture on the Ball as it is: every face of it
looks at the camera. With 216 faces turned the probe lands on one and the
frame was refused already.) Section 2's emitters alone do not close this:
they make the colour right, and the baked level is what is wrong. Measured on
the way, with those emitters and without the rule below, the Composite's row
was still 1.693 apart.

`lobe_route_block` now reads the weight TOTAL from the tree
(`_weight_reach`), by the evaluators' own laws: a shader node is one lobe at
weight one, an empty socket is no lobe, and a blend re-weighs its sides by a
factor that is a number where its socket is free and anything in its range,
pixel by pixel, where something is linked to it. A Max Double Sided's factor
moves with the face and a Top/Bottom's with the normal, whatever their
sockets hold. It returns the least the total can be at a pixel, whether the
total can differ between two pixels, and whether the closure holds a lobe at
all. A tree of master shaders is refused when the total can change from pixel
to pixel AND can come under `WEIGHT_FLOOR` (1e-5, ten times the CPU's
divisor):

    'P1': a Max Blend material with an empty side leaves its shader nodes a
    weight that changes from pixel to pixel and can reach zero: there the
    CPU's surface has no level, highlight or opacity left, and the frame pass
    bakes those once for the material -- this material shades on the CPU
    exactly (with every side linked it shades on the driver)

It is structural on purpose, like the R255 rule beside it: a link is a link.
A factor driven by an image that never reads 0 is refused with the rest, and
that frame was right before (see "What changes road").

What stays on the driver, because the total cannot reach zero: every tree
whose factors are numbers (the table of section 1); a factor that moves
between two sides that are both linked; a Max Double Sided with one side at a
Translucency strictly between 0 and 1 (the total is t or 1 - t, by the face);
two Mix layers over an empty Base with either Amount driven by an image (the
other layer holds the total up).

**A blend no shader node reaches** has no colour to write at all, and is
refused by name by its emitter:

    'P1': no GLSL emitter for a Max Composite material with no shader node on
    a side that carries weight (the frame pass has no colour chain to write
    for it) -- this material shades on the CPU exactly

That is a compound with nothing linked to it, a Composite whose one layer is
such a compound, and a Mix Shader pinned onto its empty side.

## 4. Measured after

- **The Max Composite's table.** All 28 cells of section 1 -- the 20 with an
  empty Base under two layers or an Add layer, the 8 that were right -- shade
  on the driver within 3.2e-06 of the CPU's frame.
- **The second table.** Every row down to the image-driven Amounts shades on
  the driver within 3.2e-06 (4.8e-07 and 2.4e-07 at the vertices and the
  faces). The compounds with nothing linked to them are refused by name and
  the frame is the CPU's bit for bit. A Mix Shader or an Add Shader with a
  bare socket over masters shades on the driver, within 3.1e-06.
- **Section 3's table**: refused by name, the CPU's frame bit for bit.
- **Random trees.** 400 seeded blends of Halcyon Shaders -- all seven blend
  nodes, up to three deep, a socket left empty about one time in four, a
  factor driven by an image or a mask one time in five, three shading rates,
  Transparency None or the default: 299 shade on the driver within 3.9e-06,
  101 are refused by name with the CPU's frame bit for bit, none is anything
  else. The first 200 of the same trees on the tree before this round: 28
  engaged with another picture (0.21 to 2.28 apart) and 38 fell back with
  the Python error.

## Neutrality

- **Device: CPU: no picture changes.** Nothing under `core/` is touched.
- **Device: GPU, a tree with every side linked, or with a Blender BSDF node
  among its leaves: the same GLSL**, byte for byte (the 41 graphs of
  section 2), so the same frames.
- `tests/test_r255_principled.py` passes as it stood: its 7 tests hold every
  blend R255 refuses and every one it lets through.

## What changes road (Device: GPU only)

- **A picture changes where the driver's was not the CPU's**: a blend of
  master shaders with an empty side whose factors are numbers (section 1's
  tables) now draws the CPU device's picture, on the driver as before.
- **A Mix Shader or an Add Shader with a bare socket over master shaders**
  shades on the driver where it fell back with a Python error. Same picture,
  the driver's speed.
- **A blend no shader node reaches** is refused by name where it drew black
  on the driver.
- **A weight that can reach zero from pixel to pixel** is refused by name and
  shades on the CPU where it engaged: one master under a Max Blend, a Max
  Composite with an empty Base, a Max Shellac with an empty Base or a Mix
  Shader, with the factor LINKED; a Max Double Sided with one side at
  Translucency 0 or 1 (or a linked Translucency). Those frames were right
  wherever the weight never reached zero in the picture -- an image that
  never reads 0, an object none of whose faces look away -- and 1.69 apart
  on the pixels where it did and the probe had missed them. They take the
  CPU's shading time for the frame now. A Max Top/Bottom with one side
  linked was refused already on most frames (the probe finds the half that
  has no weight); it is refused by this rule now, in these words.

## Found and not changed

- **One Blender BSDF node under a blend with an empty side whose factor
  moves** draws another picture when the probe misses the place. R255 lets
  one leaf at the end of a chain of single-linked compounds through as "the
  single shader node, whatever weight it arrives at", and for a constant
  weight that holds (the probe bakes the level). Under a factor that moves it
  is the hazard of section 3 for a lobe that is not a master's: Max Blend
  (Diffuse BSDF, nothing), or a Max Composite's Mix layer of a Diffuse BSDF
  over an empty Base, by the mask on 18 pixels: engaged, 1.178 apart on those
  18, on this tree and on the one before it. `_weight_reach` could carry the
  rule to those trees; this round's is for master shaders, and R255's tests
  pin what its rule lets through.
- **A Mix Shader pinned onto its linked side, the other socket bare, over one
  Blender BSDF node** (Mix Shader (Diffuse BSDF, nothing) at Fac 0) still
  falls back with the Python error: the CPU's picture, without a name. Over
  master shaders the same node shades on the driver now.
- **A Max Double Sided lit at the vertices differs on a few silhouette
  pixels when its two sides differ in a lit parameter** (Diffuse Level,
  Specular Level, Glossiness): Max Double Sided (master, master) at Shading
  Rate: Vertex, 8 pixels of 6,912 up to 0.086 apart, with every side linked,
  on this tree and on the one before it (the same GLSL). The vertex road
  gives each vertex the face normal of an "owner" triangle, and the two
  devices choose that triangle from different sets (the CPU from the visible
  triangles, the driver road from all of the material's), so a vertex on the
  silhouette can face the camera on one and away on the other. Two sides
  that differ in colour alone agree. This round did not cause it and does
  not fix it; it does let a few more trees reach it -- one with a bare Mix
  or Add Shader socket above such a Double Sided used to fall back with the
  Python error and now shades on the driver, 8 pixels up to 0.080 apart.
- **A per-pixel blend of master shaders that differ in a baked parameter**
  rests on the probe as it always did, with every side linked too: sixteen
  fragments decide whether the level or the highlight "varies across the
  frame".

## Tests

`tests/test_r256_empty_side.py` (new, registered in `tests/run_all.py`): 10
tests, 220 checks, sections A to E, at the R255 module's 64 x 48 and its
tolerance (1e-4; the widest engaged case measures 6.9e-06).

- **A** the Max Composite's table at Amounts 0.25, 0.5, 1 and 1.5, and the
  driver's frame against the same weights spelled with every side linked
  (two Mix layers at 0.5 over an empty Base are a Mix Shader at Fac 2/3).
- **B** what was right keeps its road, and the emitters' text: no share
  arithmetic where every side is linked or a Blender BSDF is a leaf.
- **C** the other blends with an empty side; a blend no shader node reaches,
  refused by name, the frame the CPU's bit for bit.
- **D** the weight rule: section 3's table refused by name, the Ball with a
  cap of its faces turned away, `_weight_reach` and the rule on forty trees,
  and what stays on the driver.
- **E** forty of the random trees: the CPU's frame, or a refusal by name.

On the tree before this round 9 of the 10 tests fail (82 checks); the tenth
is B's first, which holds on both. The full suite on this tree fails what it
failed before and nothing else: the 32 checks that need `halcyon-1.89.0.zip`
beside the package.

## Files

`gpu/emit.py` (`MASTER_NODES`, `_blend_by_share`, `_lobes_by_share`, the
seven readings in `_BLEND_TERMS`, the factor lines of the Max Blend, Double
Sided and Top/Bottom as functions of their own, the two lines at the head of
each blend emitter), `gpu/material.py` (`_weight_reach` and its helpers,
`WEIGHT_FLOOR`, the master-shader branch of `lobe_route_block`),
`tests/test_r256_empty_side.py` (new), `tests/run_all.py`, `CHANGELOG.md`,
`README.md` (GPU support, Known limitations, the tests and the suite's
size), `docs-dev/r255/realtime.md` (four pointers here), this file.
