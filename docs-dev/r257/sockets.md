# R257 -- two sockets the GPU device read another value from

The brief: "Fix, or fence by name, two places where Halcyon's GPU device
engages and draws another picture than the CPU device because a socket reads
a different value. Both are with Halcyon Shaders and older than 1.94.0
(R256), which fixed the first for Blender's own BSDF nodes and refuses the
second for a Principled BSDF. Measured on the simulator only."

1. **The alpha the decal combines read.** Under Force Model DS_DECAL,
   DECAL_ALPHA or N64_BLENDRGBA, a Halcyon Shader whose Diffuse Color reads
   an image with an alpha channel was 0.79 to 0.82 from the CPU's frame on
   152 pixels of the test object. The Console shader types built on a
   texture's alpha were to be measured first.
2. **A vector output wired into a number socket.** A Halcyon Shader with
   Diffuse Level fed by Texture Coordinate's UV was 0.51 from the CPU's
   frame; "Vector Math's Value output under a vector operation is the same
   case".

Both are fixed. Each turned out to be wider than the look that found it,
so most of this file is the measuring: the first sits in the pass that all
seven master-family shaders share, the second in the one conversion under
every number socket of every node. Measuring them found four more things
in the same two places (2c, 2g, 2i, 2j): three are part of the fix, and the
fourth -- Vector Math's Multiply Add, an operation the CPU device did not
have -- was first fenced by name and then, on the answer "Fix Multiply
Add", taught to the CPU device (2i). What was measured and NOT changed is
section 3.

**Roads checked, and the one that was not.** Everything here was measured
headless: the CPU device through `core/render.render`, and the GPU device
through `tests/fakedevice` -- the strict GLSL front-end's simulator behind
the driver's own rules. **No Blender and no graphics card were available to
this round, as to R255 and R256. Not one line of it has run on a driver,
hardware or software.** What that leaves open is under "Not proven, and what
is left".

Machine: four cores, Python 3.13.18, NumPy 2.5.3. "HEAD" is ca3bb01
(1.94.0), the tip of `claude/zen-bohr-8oxibk`, which was not merged when
this round began (main stood two commits behind it); this branch starts
there. Frames are the suite's demo scene at 64 x 48 (Floor, Ball, Box; the
material under test on the Ball), and "apart" is the largest difference of
any channel of any pixel between the CPU device's frame and the GPU road's.
The bar is `TOL = 1e-4`, the one `tests/test_r255_principled.py` set. Every
before-and-after pair below is the same script run on a checkout of HEAD
and on this tree.

On Device: CPU one picture changes, and it was asked for: a material whose
Vector Math node is set to Multiply Add (2i). One statement of
`core/nodeeval.py` is new and nothing else under `core/` is touched. On
Device: GPU the pictures change for the looks of sections 1 and 2, to the
CPU device's.

## 1. The alpha the decal combines read

### 1a. The two readings

Three combine models join the texel and the lit colour by an alpha
(`core/combine.ALPHA_COMBINES`): DS_DECAL (GBATEK's polygon mode 1),
DECAL_ALPHA (the PSP's and the Dreamcast's decal) and N64_BLENDRGBA
(G_CC_BLENDRGBA). They run at the corner rates: the CPU lights the
triangle's corners over white, shades albedo and alpha per pixel, and
`core/combine.recombine` joins the two, reading the alpha as `alb[:, 3]`.

**On the CPU** that fourth channel is written by the albedo pass
(`core/render.ShadeJob.shade_batch`, `rate_mode == 'ALBEDO'`):

```python
alb = np.asarray(surf.diffuse, np.float32)
_op = np.clip(surf.opacity, 0.0, 1.0)          # stepped where alpha_steps is set
_op = self._alpha_law(np.asarray(_op, np.float32), surf, ctx, st)
return np.concatenate([alb, _op[:, None]], axis=1)
```

It is the SURFACE's alpha -- the Opacity socket of a master shader, or what
a Console type pins -- after the alpha law: the cut-out's test, Screen
Door's keep-or-drop compare, Transparency: None. The colour's own fourth
component is not in it. `closure_to_surface` keeps the colour's rgb
(`surf.diffuse`) and takes `surf.opacity` from the lobe's opacity, so an
alpha that arrives through the colour socket is gone before the surface
exists.

**On the driver** `gpu/material.assemble_frame` took the alpha from the
colour chain, a rule R252 wrote with the combines:

```python
var, vt = em.output(link[0], link[1])
base = em.cast(var, vt, 'vec3')
# R252: the texel's alpha for the decal combines (the albedo
# pass's fourth channel on the CPU)
base_alpha = f'({var}).a' if vt == 'vec4' else '1.0'
```

and handed it to `gpu/combine.recombine_lines(..., alpha=...)`. Every
master-family emitter returns a vec4 whose `.a` is the colour socket's
alpha (lerped with the painted layer's under Vertex Color Mix). Two
rounds chipped at the rule without replacing it: R253 forced one for the
routed slots (a lone Glossy BSDF whose colour carried alpha 0.3 was 0.48
off), R256 forced one for graphs with no master node, and R256 put the
stipple bit in its place under Screen Door. A master or Console shader
under Sorted, A-Buffer or None kept it.

### 1b. The Console types, measured before anything was changed

The Console shader's DS / Decal, PSP / Decal and N64 / Blend by texel alpha
resolve to the three models (`core/console.resolve`). R256 left them out
because they had not been measured, so they were measured first, on HEAD,
each as its own type at the machine's rate:

| Diffuse Color | Sorted | A-Buffer | None | Screen Door |
| --- | --- | --- | --- | --- |
| a plain colour | 6.0e-07 | 6.0e-07 | 6.0e-07 | 6.0e-07 |
| an image without an alpha | 6.0e-07 | 6.0e-07 | 6.0e-07 | 6.0e-07 |
| an image with a soft alpha | **0.84 / 0.87 / 0.87** on 152 pixels | the same | the same | 6.0e-07 |
| an image whose alpha is 0 or 1 | **0.89 / 0.89 / 0.89** on 73 pixels | the same | the same | 6.0e-07 |

(DS / PSP / N64 where three numbers stand.) The Rate menu's Machine, Vertex
and Face give the same three numbers. So the Console types carried the
fault whole: on the CPU their combine reads the polygon's alpha, whatever
the type is called, and the pass read the texel's. `tests/test_r252_console`
could not have seen it -- its decal looks use a plain colour, where the two
are both one.

### 1c. Every road the fourth component arrives by

On HEAD, a Halcyon Shader under each Force Model (DS_DECAL / DECAL_ALPHA /
N64_BLENDRGBA):

| look | apart on HEAD |
| --- | --- |
| an image with a soft alpha on Diffuse Color; Sorted, A-Buffer, None; Shading Rate Vertex and Face | 0.84 / 0.87 / 0.87 on 152 pixels |
| the same under Screen Door (Bayer, and the N64's noise) | 0 (R256's stipple bit) |
| Diffuse Color unlinked, its own alpha 0.4 | 0.54 / 0.54 / 0.54 on 152 |
| Vertex Color Mix 1.0 over a painted layer whose alpha varies | 0.79 / 0.83 / 0.83 on 152 |
| ... at a mix of 0.5 | 0.27 / 0.29 / 0.29 on 152 |
| colour and Opacity from one soft-edged image, Alpha Mode Clip (or Clip + Blend), Sorted | 0.37 / 0.36 / 0.36 on 109 (the promoted pixels: alpha 0.5 to 1 where the law forces 1) |
| ... with a 0-or-1 alpha | 0 (the kept pixels' alpha is 1 either way) |
| ... under Transparency: None, flagged or not | 0.84 / 0.87 / 0.87 on 152 (0.89 on 73 with the 0-or-1 alpha) |

The same image on the colour socket of each of the seven nodes
`gpu/material.master_node` knows -- Halcyon, Anime, Cartoon (its Paint
Color), BI, Max Standard, Max Raytrace, Console -- gives the same three
numbers on the same 152 pixels: 21 looks, all apart. With a plain colour
each of the seven is the CPU's frame bit for bit.

### 1d. Why the constant is the CPU's value

The corner-rate branch of `assemble_frame` is reached by an opaque pass and
by no other: `gpu/shade._probe_material` refuses a transparent layer or a
ray hit at a corner rate by name ("... shades at VERTEX rate, and a
transparent-layer pass lights per pixel"), and `plan_frame`'s entry builder
refuses the same pair again for the bake it reuses. In an opaque pass that
engages, the CPU's albedo alpha is one at every pixel the pass draws:

- the material's opacity read 1.0 at every probed fragment (the probe's
  `INERT_FIELDS`), unless one of the next three holds;
- a cut-out was promoted: the law's clip branch writes 1.0 for every pixel
  at or above the threshold, and the pixels below it are not in this pass;
- Transparency: None: the law ends in `np.ones_like(alpha)`;
- Screen Door: the law ends in the keep-or-drop compare, and the pass
  already hands the combine that bit (`_stipple_bit_lines`, R256).

So the alpha the combine reads is the constant `1.0`, or the stipple bit --
for every graph, not for the graphs R253 and R256 had reached. (The
exporter flags every material whose Opacity is linked or below 0.999 as
see-through, so in an exported scene an opaque pass with a wired Opacity is
one of the last three; the sixteen probes are the net under that, as they
are for the frame's own alpha.) The fix is the removal of the rule:

```python
comb_alpha = '1.0'
if stipple_pass and bake.get('__model') in ALPHA_COMBINES:
    lines += _stipple_bit_lines(consts, bake, perpix_exprs, vertex_rate)
    comb_alpha = 'hal_alpha'
```

`base_alpha` and the two branches that set it to one are gone.

### 1e. After

The same scripts on this tree. Of 162 looks over the three combines (the
rows of 1c, the Console types with their Rate menu, a Dual Texture and a
painted layer, a wired Opacity unflagged and under Blend, Clip and Clip +
Blend, a constant Opacity, each under Sorted, None and Screen Door):

| on HEAD | on this tree | looks |
| --- | --- | --- |
| apart, 0.27 to 0.89 | the CPU's frame | 78 |
| the CPU's frame | the CPU's frame | 45 |
| refused by name | refused by the same name | 39 |

Nothing moved the other way. A Halcyon Shader's frames are the CPU's bit
for bit; the Console types are 6.0e-07 from it, which is what they measured
with a plain colour on HEAD. The 39 refusals are a wired or fractional
Opacity the opaque pass would have to blend ("the material uses opacity"),
and a per-pixel Opacity under Screen Door. The 21 looks of the seven nodes
are the same bits as the CPU's.

### 1f. What the types' names say

"DS / Decal: the texel ... by its own alpha" and "N64 / Blend by texel
alpha" describe the hardware, where the alpha is the texel's. On Device:
CPU the combine reads the polygon's alpha (1a), so a texture's alpha
channel plays no part in it unless it is wired into Opacity -- and then the
material is a cut-out or a transparent layer as well. With Opacity at 1 the
three types draw the texel unlit. Whether the texel's alpha was meant is a
question about the CPU device's picture, which this round was not to
change; the GPU device now agrees with it. It is listed in section 3.

## 2. A vector wired into a number socket

### 2a. The two readings

**On the CPU** a socket read as a number converts what its link hands it by
the WIDTH of the array the source node returned (`core/nodeeval.to_value`):

| the node returned | a number socket reads |
| --- | --- |
| a number per point | the number |
| four wide (a colour) | `luminance(rgb)`, Rec.709 |
| three wide (a vector) | `a.mean(axis=1)` |

**On the driver** `gpu/emit.Emitter.cast` converts by the emitter's TYPE,
and read both wide types as a luminance:

```python
if to_t == FLOAT:
    if from_t == VEC4:
        return f'dot(({var}).rgb, vec3(0.2126, 0.7152, 0.0722))'
    return f'dot({var}, vec3(0.2126, 0.7152, 0.0722))'
```

The mean is also Blender's own implicit conversion from a vector, the
luminance its conversion from a colour, so the CPU's table is the right one
and the second `return` the fault. `Emitter.input` and `_input_indexed`
call `cast` for every linked socket, the Coded Shader for its outputs, and
R256's Principled block for its scalars: one statement under every number
socket of every node. R256 met it at the Principled BSDF and fenced it
there ("the CPU reads the mean of its components there, the pass their
luminance").

**The order of the additions.** `a.mean(axis=1)` of a float32 (n, 3) array
was compared with three spellings over 33 shapes and scales (1 to 100,000
rows; values of the order 0.001, 1 and 1000; a slice of a wider array; a
Fortran-ordered one): `((x + y) + z) / 3` is NumPy's mean bit for bit in
all of them; `(x + (y + z)) / 3` differs on up to 29 % of rows, `(x + y +
z) * (1 / 3)` on a third, a dot product with 1/3 on a half. The constant
road (`float(a.mean())` of a three-vector default) agrees with the first on
20,000 triples. `core/mathx.sum3` (R255) records the same order.

### 2b. The sources: which outputs are typed as what they are

The two tables agree exactly when an emitter's type IS the width the
evaluator returns. Each of the 193 node types both devices know (of the
evaluator's 256) was evaluated and emitted bare, output by output, and then
again under every value of every property either side reads (candidate
values taken from the two functions' own sources: 2,096 runs):

| the evaluator returns | the emitter's type | outputs (bare) |
| --- | --- | --- |
| a number | float | 162 |
| four wide | vec4 | 99 |
| three wide | vec3 | 52 |
| a closure | vec4 | 28 |
| four wide | **vec3** | 1: Hair Info's Tangent Normal |
| a number | **vec3** | 1: Vector Math's Value, under each of the 21 vector operations the pass emitted (Multiply Add among them) |
| three wide | **float** | Vector Math's Vector, under Dot Product, Distance and Length |

Two more outputs have no emitter outside the frame pass and refuse by their
own names. The three odd rows:

- **Vector Math's Value under a vector operation.** `n_vector_math` gives
  it `M.length(out_v)`; `e_vector_math` ignored the output index and
  returned the vec3 result for both outputs. The brief's "same case" -- but
  not a conversion: the driver read the luminance of the SUM where the CPU
  reads the LENGTH of it.
- **Vector Math's Vector under a scalar operation.** `n_vector_math` gives
  it zero; the emitter returned the scalar result, which a colour socket
  splatted to grey.
- **Hair Info's Tangent Normal.** `n_hair_info` hands it on as
  `to_color(c.N)`, four wide, so a number socket reads its luminance; the
  emitter typed it vec3, which read the same luminance only while a vec3
  read as one. It agreed on HEAD by accident, and would have stopped
  agreeing the moment `cast` was repaired.

No node class that carries its own socket table (15 of them, the seven
master-family nodes among them) reads as a number a socket it declares a
colour or a vector -- the one case where an UNLINKED socket could differ
(`to_value` takes the mean or the luminance of a constant triple or four,
`Emitter.const` the first component). The other nodes' tables were not
read for this.

### 2c. The fix

```python
if to_t == FLOAT:
    if from_t == VEC4:
        return f'dot(({var}).rgb, vec3(0.2126, 0.7152, 0.0722))'
    v = var if _IDENT.match(var) else self.tmp(VEC3, var)[0]
    return f'((({v}.x + {v}.y) + {v}.z) / 3.0)'
```

A bare name is swizzled; anything else is bound to a temp first, once.
`e_vector_math` names its output the way `eval_output` does (the serialized
name, the identifier, the renamed alias): `Value` under a vector operation
is `length()` of the result (`mathx.length` and the simulator's `length`
are the same `sqrt(max(sum, 0))`), `Vector` under a scalar one is
`vec3(0.0)`, and an output neither side can name keeps the operation's own
result, as before. `e_hair_info` returns `vec4(hal_N, 1.0)` for Tangent
Normal.

After these three the audit of 2b has no odd row left (2,100 runs; 2,066
on the final tree, where Multiply Add is emitted again and is typed as
the evaluator returns it).

### 2d. The sinks: every number socket of every node

The audit covers what a link carries; this covers where it lands. For each
of the 193 node types, every socket either device reads was found by
instrumenting the two readers, the node was built with those sockets at
made-up values, and Texture Coordinate's UV was wired into one socket at a
time, the node's output driving a Halcyon Shader's Diffuse Color (or the
Surface, for a shader node). 938 rows on each tree, 32 x 24 ("this tree"
here is the tree after 2c alone, so that the two differ by the conversion
and nothing else):

| the socket | apart on HEAD, the CPU's frame now | the CPU's frame on both | refused on both | apart on both |
| --- | --- | --- | --- | --- |
| read as a number (488) | **154** | 114 | 214 | 6 |
| read as a colour (210) | 0 | 177 | 22 | 11 |
| read as a vector (35) | 0 | 31 | 1 | 3 |
| the control, nothing wired (205) | 0 | 182 | 12 (and 2 with no output) | 9 |

- The 154 are on 94 node types: Math, Map Range, Mix, Clamp, Color Ramp,
  Float Curve, Invert, Gamma, Hue/Saturation, Brightness/Contrast, the
  Combine nodes, Bump, Normal Map, Layer Weight, Emission, Vector Math's
  Scale, and 75 of Halcyon's own. 0.0008 to 4.1 apart on HEAD (median 0.50),
  7.5e-06 at most on this tree.
- **Nothing went from agreeing to apart, and no refusal changed.** That is
  the row that matters: the conversion is the only thing the two trees
  differ by here.
- Of the 114 that agree on both trees, 113 are sockets whose wiring did not
  move the CPU's frame (a parameter the made-up node does not show); the
  one that moved it and agreed is a Smooth Step whose output saturates.
- The 214 refusals are the passes' own, the same on both trees: 145 are a
  pattern whose parameter the evaluator collapses to a batch mean (a
  varying chain is refused by name), 40 the sweep's own master shaders
  (made up at Opacity 0.5: "the material uses opacity"), 12 a field that
  "varies across the frame", and 17 a node's own refusal (Math's Wrap, the
  Wave texture, a glass lobe and the like).
- **The rows apart on both trees are not findings.** The sweep's nodes are
  made up: a socket the bare node never read is missing, and the two
  devices' fallbacks for a missing socket differ (a colour's alpha is 0 on
  one and 1 on the other). All but five of those 29 rows are on eight nodes
  whose control is already apart with nothing wired, or are Vector Math's
  Multiply Add, which 2i then dealt with. The other five are Max
  Gradient's and Max Swirl's
  colour sockets: rebuilt with their real socket lists
  (`nodes/max_nodes.SPECS`), with an RGB node, an image or the UV on a
  colour socket, both are within 6.6e-06 of the CPU's frame, as are Max
  Gradient Ramp, Max Checker, Max Marble and Max Noise (32 looks, 3.0e-05 at
  most).

### 2e. The master family's own sockets

A master shader's sockets are read by the pass, not by an emitter, so they
were measured apart: each of the seven nodes built from its own socket
table at its own defaults, the UV wired into each number socket in turn
(171 sockets and seven controls):

| node | apart on HEAD, the CPU's frame now | the CPU's frame on both | refused on both |
| --- | --- | --- | --- |
| Halcyon Shader | 5: Diffuse Level 0.41, Specular Level 0.25, Glossiness 0.11, Bump Height 0.96, Vertex Color Mix 0.11 | 10 | 23 |
| Anime Shader | 5: Specular Level 0.40, Specular Size 1.03, Light Response 0.58, Hair Shine 0.34, Airbrush 0.07 | 9 | 21 |
| Cartoon | 6: Shadow Amount 0.04, Shadow Threshold 0.29, Highlight Size 0.20, Lamp Influence 0.22, Airbrush 0.04, Hair Shine 0.05 | 5 | 16 |
| BI Material | 5: Intensity 0.41, Specular Intensity 0.24, Emit 0.27, Translucency 0.004, Bump 0.87 | 16 | 6 |
| Console | 1: Vertex Color Mix 0.04 | 9 | 7 |
| Max Standard | 1: Bump 0.67 | 3 | 14 |
| Max Raytrace | 1: Bump 0.96 | 2 | 5 |

24 sockets, 1.0e-05 from the CPU's frame at most on this tree. The 92
refusals are unchanged ("... varies across the frame; only the base colour
may vary per pixel", a wired Opacity). One socket is apart on both trees:
Max Raytrace's Glossiness, which is not this fault (section 3).

(The brief's 0.51 is the UV on Diffuse Level of the tests' own Halcyon
Shader; 0.41 here is the node at its table's defaults.)

### 2f. The sources, measured

Each Vector Math operation the pass emits, over the UV, each output on a
Halcyon Shader's Diffuse Level, on a Math node's operand and on Diffuse
Color; and Texture Coordinate's seven outputs:

| source | looks | apart on HEAD | on this tree |
| --- | --- | --- | --- |
| Value, under the 20 vector operations | 60 | 57: 0.68 to 6.1 | 6.7e-06 at most |
| Vector on a number socket, under those | 40 | 38: 0.12 to 1.7 | 6.7e-06 |
| Vector, under Dot Product, Distance, Length | 9 | 9: 1.6 to 2.7 | 6.3e-06 |
| Value, under those three | 9 | 0 | unchanged |
| Texture Coordinate's seven outputs on a number socket | 14 | 14: 0.33 to 7.8 (Camera) | 6.7e-06 |
| Hair Info's Tangent Normal | 3 | 0 (6.4e-06) | 6.4e-06 |

The five looks that agreed on HEAD under a vector operation are Floor of a
UV, which is zero whichever way it is read. Multiply Add's six looks are
2i's.

### 2g. The Coded Shader

`n_halcyon_code` coerces each out variable to its socket's type, so a
`vec3` out behind a socket set to Float reads the mean; `e_code_node` cast
it with `Emitter.cast`. A `float` uniform fed by a vector link goes through
`Emitter.input`. Both follow from 2c:

| look | on HEAD | on this tree |
| --- | --- | --- |
| a vec3 out behind a Float socket, on Diffuse Level | 0.47 | 6.1e-06 |
| ... on Diffuse Color | 0.53 | 6.2e-06 |
| a float uniform fed by the UV | 0.49 | 6.2e-06 |

### 2h. The link is the mean, bit for bit

A stronger statement than a tolerance: the brief's graph, and the same
graph with `((x + y) + z) / 3` spelled out in Separate XYZ and three Math
nodes, are the SAME frame on the CPU device and the same frame on the
driver's road (`test_v1`). The same holds for Max Raytrace's Glossiness
(section 3), which is how its remaining difference was shown to be the
socket's own. Vector Math's Value under Add and a second Vector Math set to
Length reading its Vector are likewise one frame on each device
(`test_v3`).

### 2i. Vector Math's Multiply Add: fenced, then fixed on the CPU device

After 2c one operation was still apart: Multiply Add, 0.44 on a number
socket and 0.73 as a colour, on both trees. `n_vector_math` had no branch
for it; the operation fell to the last one (`out_v = a`) and the node
handed its first vector on. `e_vector_math` drew `a * b + c`.

Blender's operation is `a * b + c`, so the card was the one drawing
Blender's picture and the CPU device the one that was wrong. But the house
rule is that the GPU device draws the CPU device's picture, and the brief
was that no CPU picture changes. So the first answer was a fence: the pass
stood down by name ("VectorMath MULTIPLY_ADD: the evaluator has no Multiply
Add and hands the first vector on"), the frame was the CPU's bit for bit,
and the question went back: teach the CPU device the operation, which
changes its pictures of such materials? The answer was "Fix Multiply Add".

So `n_vector_math` has the branch now,

```python
elif op == 'MULTIPLY_ADD':
    out_v = a * b + c
```

and `e_vector_math` emits the same statement again, the refusal gone. Its
Value output is the length of the result, as for every vector operation
(2c).

| look | the two devices | against a Multiply node feeding an Add node |
| --- | --- | --- |
| Vector on Diffuse Color | 6.2e-06 apart | the same frame, bit for bit, on each device |
| Vector on Diffuse Level | 6.2e-06 | the same |
| Value on Diffuse Level | 6.4e-06 | the same |
| Value on Diffuse Color | 6.4e-06 | the same |
| all three vectors linked (UV, Generated, Normal), on Diffuse Color | 6.7e-06 | |
| Value through a Math node, on Diffuse Level | 6.2e-06 | |

The second column is the proof that the new statement is that operation
and no other: two nodes that both devices already computed draw the frame
the one node draws now, to the bit (`test_v4`).

**What moves on Device: CPU.** The test object's frame with the node's
Vector on Diffuse Color moves by 0.73 on 152 pixels; with its Vector on
Diffuse Level by 0.10 on 134, with its Value there by 0.44 on 135. The
same three graphs with the node set to Multiply are the same bits before
and after. That is the whole of the CPU device's change: one branch of one
node, reached by one value of one property. The scalar Math node had the
operation on both devices already.

### 2j. The Principled BSDF's fence, lifted

R256 refused a vector output on a Principled BSDF's number sockets
(`gpu/material._principled_block`, `scalar`) for the reason 2a removes. With
the fence lifted, 64 looks -- a Normal Map's output, the UV, and Vector
Math's Vector and Value, on Roughness, Metallic, Specular IOR Level and
Emission Strength at the pixel rate and Shading Rate Vertex, and on Alpha
along each road an alpha takes:

| on HEAD | on this tree | looks |
| --- | --- | --- |
| refused: "a vector output wired into ..." | the CPU's frame, 9.5e-06 at most | 40 |
| engaged, the Blend layers on the CPU by that name | engaged, "2 of 2 layers on the GPU", 9.5e-07 | 8 |
| refused for another reason | refused for the same reason | 16 |

The 16 are a linked Emission Strength, an Alpha on a material not flagged
see-through, and a linked Alpha under Screen Door. R256's second fence
stands: an output the graph declares a number for which the emitter hands a
colour. After 2c no node has such an output, and `test_v8` holds the audit
of 2b in the suite, so that fence is a net under a net.

## 3. Found and not changed

| what | measured | why it is left |
| --- | --- | --- |
| **The decal types read the polygon's alpha, not the texel's**, on both devices | 1f | A CPU picture, and a question of intent |
| **A Max Raytrace material with a per-pixel Glossiness** | 0.0080, 0.0067 and 0.0026 apart on one pixel with the UV's first component times 1, 10 and 40; 1.8e-05 times 100; 0.0044 on 34 pixels with the UV's mean. The same on HEAD and on this tree, with number nodes alone | Not a conversion (2h). The Halcyon Shader's and Max Standard's Glossiness agree (1.2e-05 and 6.0e-07) |
| The sweep's controls that are apart with nothing wired (eight made-up nodes), and a Max Blend, Composite, Double Sided, Shellac or Top/Bottom with no material wired into it (1.9 apart) | 2d | Made-up nodes. The two that were rebuilt with real sockets agree; the Max compounds with nothing wired were not looked into (R255 lists a Max Composite with an empty Base) |
| A made-up Halcyon Measure node's pass, which the simulator's front-end rejects (`undeclared identifier 'hal_object_loc'`) | 2d: the frame then shades on the CPU, by that name | Not rebuilt with the node's real sockets and properties, so it may be the made-up node; a rejected pass is a refusal, not another picture |
| Five of the seven divergences R256 listed | `docs-dev/r256/principled.md`, section 8 | Radiosity and ambient occlusion at the corner rates, Normal Source: Face at Shading Rate Vertex, vertex snapping with an image texture, a filtered texture under a corner-rate combine. The other two are this round |

## A random sweep

Hand-picked looks find what one thinks of. 320 cases, two seeds, each on
HEAD and on this tree (run again after 2i's second step; the table is that
run): one of the seven master-family nodes at random,
built from its own socket table; its colour a plain one, one whose own
alpha is below one, an image with or without an alpha channel, a Texture
Coordinate output, or either output of a Vector Math node under a random
operation; up to two of its number sockets wired to a Texture Coordinate
output, a Vector Math output, a component of the UV or the image's Alpha;
an Opacity at half, or from the image under a random Alpha Mode flag; now
and then Vertex Color Mix over a painted layer, and a Console type and
Rate; under a random Transparency mode, shading rate and Force Model (one
of the three decal combines in a third of the cases, any of the engine's
models in a quarter). A case passes when the frame engaged and is within
1e-4 of the CPU's, or was refused and is the CPU's bit for bit.

| on HEAD | on this tree | cases |
| --- | --- | --- |
| engaged, the CPU's frame | the same | 149 |
| refused by name, the CPU's frame bit for bit | the same | 118 |
| **another picture**, 0.012 to 15 apart | engaged, the CPU's frame | 52: the decal alpha in 20, a vector or a Vector Math output in 22, both in 10 |
| another picture, 1.5 apart | the same | 1, of the sweep's own making |

The widest engaged frame on this tree is 2.9e-05 from the CPU's. Six cases
hold a Multiply Add; while the pass refused the operation one of them, on a
socket that does not show, went from engaged to refused, and with 2i's
second step it is engaged again. The one
case apart on both trees is a BI Material that the sweep flagged
see-through while the node's own transparency panel was off -- a state the
exporter does not write (with the panel off it does not flag the material,
and the node forces its opacity to one). Not flagged, or with the panel on,
the same material is 5.0e-06 from the CPU's frame.

## Neutrality

**Every frame the suite renders, on two trees at a time.**
`core/render.render` was wrapped to record, for each call, a fingerprint of
what it was asked (the scene and the settings, blind to what earlier
renders left on them), the device, and a hash of the frame it returned;
the whole of `tests/run_all` was then run on a checkout of HEAD, on the
tree before 2i's second step, and on the final tree. The wrapper only
observes (two tests that read `render`'s own source fail under it, on every
tree alike; the run that counts, below, is the plain one).

HEAD against the final tree:

| | HEAD | the final tree |
| --- | --- | --- |
| frames recorded | 9,449 | 9,825 |
| distinct requests | 7,141 | 7,513 |

- All 7,141 requests of HEAD are made on the final tree too: 5,941 on the
  CPU device, 1,200 on the GPU device (707 of the latter's frames engaged,
  the others fell to the CPU, which is neutrality of the fallback too).
- **CPU device: 5,941 of 5,941 requests return the same bits** (7,726
  frames). No frame of HEAD's suite holds a Multiply Add, so the CPU
  device's one change is in none of them.
- **GPU device: 1,194 of 1,200 return the same bits** (1,717 frames). The
  six that do not are the six graphs of R256's `test_s8` that 2j is about --
  a vector output on a Principled BSDF's Roughness, Metallic, Specular IOR
  Level and Alpha (a cut-out, Transparency: None, Blend) -- which HEAD
  refused or shaded as layers on the CPU, and which `test_p1` now holds as
  frames of the card.
- The 372 requests the final tree makes and HEAD does not are the new
  module's.
- So no existing test of the suite rendered either fault: not one frame of
  a decal combine over a colour with an alpha, nor of a vector on a number
  socket, changed bits -- there was none.

The tree before 2i's second step against the final tree, which is the CPU
device's change alone:

- 7,507 requests are made on both: 6,124 on the CPU device, 1,383 on the
  GPU device.
- **CPU device: 6,122 of 6,124 return the same bits.** The two that do not
  are the two Multiply Add graphs `test_v4` rendered before and after (its
  Vector on a colour, its Value on a number).
- GPU device: 1,381 of 1,383 return the same bits; the two that do not are
  the same two graphs, refused before and engaged now.

This counts the frames that go through `render()`. The tests that drive
`gpu.shade.plan_frame` and `simulate` themselves are held by their own
pins, which all pass.

Beside it: under `core/` one branch of one node is new and nothing else is
touched; in the sweep of 2d no row changed class but the 154; of the 162
looks of 1e, the 84 that were the CPU's frame or a refusal are what they
were; and the random sweep above moved nothing it should not have.

## Pins changed

`tests/test_r256_principled.py`, `test_s8` -- the fences that remain. Its
first twelve checks held R256's refusal of a vector output on Roughness,
Metallic, Specular IOR Level and Alpha (on a cut-out, under Transparency:
None, and as Blend layers); eleven of them fail once the fence is lifted,
and the twelfth only said the Blend frame is the CPU's. They are removed
there and held the other way round in `tests/test_r257_sockets.py`,
`test_p1`: the same graphs shade on the driver and are the CPU's frame. The
rest of `test_s8` stands whole, the second fence included.

No other suite's pin moved. `tests/test_r257_sockets.py` is new: 13 tests,
210 checks, sections D (the decal combines), V (a vector on a number
socket) and P (the Principled BSDF); registered in `tests/run_all.py`. On
HEAD every one of the 13 fails (182 failing checks). `test_v4` was written
twice: first to hold the pass's refusal of Multiply Add and the
evaluator's old answer, then, with 2i's second step, to hold the two
devices to each other and to a Multiply node feeding an Add node; all
eight of its checks fail on the tree between the two steps.

**The full suite**, `python3 -m halcyon.tests.run_all`, 36 to 40 minutes on
this machine:

| | checks | pass | fail |
| --- | --- | --- | --- |
| HEAD | 15,965 | 15,933 | 32 |
| the tree before 2i's second step | 16,160 | 16,128 | 32 |
| the final tree | 16,163 | 16,131 | 32 |

The 32 are the same 32 on all three, line for line: each is "the 1.89.0 zip
is beside the package", the shipped 1.89.0 that the `test_r251` modules pin
their defaults against and that is not in this checkout, so those pins do
not run here. Nothing else fails on any of the three. The difference in
checks is the new module's 210 less the 12 that left `test_s8`.

## Not proven, and what is left

- **Nothing here has run on a driver.** What is new for one is small: three
  additions and a division where a dot product stood, a `length()`, a
  constant where a swizzle stood, and one temp more where a cast is handed
  an expression. No new stage, target, texture or uniform. That is a reason
  to expect no surprise, not a proof of none. A driver may fold `/ 3.0`
  into a multiplication, which moves the last bit and nothing a picture
  shows; the simulator does not.
- **A driver may fuse `a * b + c`** into one operation (the simulator and
  NumPy round the product first): a last bit, as for the division.
- **What "by texel alpha" should read** is open (1f).
- **Max Raytrace's per-pixel Glossiness** is open (section 3).
- **The sweep of 2d is made-up nodes at one set of values.** It proves that
  the two trees differ by the conversion alone on 938 graphs; it does not
  prove every node right. The audit of 2b, which is in the suite, is what
  stands behind the conversion: an emitter that types an output otherwise
  than the evaluator returns it fails `test_v8`.
- **Blender's exporter was not run.** The graphs are written the way
  `export.py` writes them, and the master-family nodes are built from their
  own socket tables. A graph whose outputs carry no names at all reads zero
  on the CPU, as before; Vector Math keeps its old answer for such an
  output on the driver.

## Files

`gpu/emit.py` (`Emitter.cast`, `_IDENT`, `_vector_math_output`,
`e_vector_math`, `e_hair_info`), `gpu/material.py` (the decal combines'
alpha in `assemble_frame`; `_principled_block`'s `scalar`),
`core/nodeeval.py` (`n_vector_math`: the Multiply Add branch),
`tests/test_r257_sockets.py` (new), `tests/test_r256_principled.py`
(`test_s8`), `tests/run_all.py`, `version.py`, `__init__.py`,
`blender_manifest.toml`, `README.md`, `CHANGELOG.md`, this file.
