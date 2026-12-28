# R256 -- a Principled BSDF's maps shade on the card

The brief: "Widen what a **Principled BSDF** material can do on Halcyon's GPU
device, so that ordinary Blender materials (base colour texture + normal map
+ roughness / metallic maps, alpha cut-outs, emission) shade on the card
instead of sending the whole frame to CPU shading. This matters twice:
Device: GPU renders of unconverted scenes, and 1.93's **Real-Time
Navigation**, which can only arm when every material of the frame shaded on
the GPU."

R255 (1.93.0) gave the node an emitter for ONE per-pixel chain, its Base
Color, and refused the rest by name from the node's own sockets. This round
takes the four steps the brief lists, in its order: the Normal socket, the
Alpha, the three scalar maps (Roughness, Metallic, Specular), the Emission.
Each is the CPU's own arithmetic written into the frame pass, and each keeps
by name whatever the pass still cannot draw.

Testing them turned up seven faults older than this round: two corners of
the CPU device's clip stage (3b), and five places where the GPU device drew
another picture than the CPU device -- four of them with master shaders too
(3c, 6b twice, 6c), one in the pass R255 gave Blender's own BSDF nodes (6a).
Those are fixed and pinned. A further set was measured and NOT changed
(section 8), and one small difference that this round ADDS is stated in
section 9.

**Roads checked, and the one that was not.** Everything here was measured
headless: the CPU device through `core/render.render`, and the GPU device
through `tests/fakedevice` -- the strict GLSL front-end's simulator behind
the driver's own rules; ray-traced frames through `gpu.shade.plan_frame` and
`gpu.shade.simulate`, the way `tests/test_render.py` proves them. **No
Blender and no graphics card were available to this round, as to R255. Not
one line of it has run on a driver, hardware or software.** What that leaves
open is under "Not proven, and what is left".

Machine: four cores shared with other jobs, Python 3.13.18, NumPy 2.5.3.
"HEAD" is ef19deb (1.93.0), the commit this branch starts from. Frames are
the suite's demo scene at 64 x 48 (Floor, Ball, Box; the material under test
on the Ball unless a line says otherwise), and "apart" is the largest
difference of any channel of any pixel between the CPU device's frame and
the GPU road's. The bar is `TOL = 1e-4`, the one
`tests/test_r255_principled.py` set.

On Device: CPU the picture changes in two corners (3b). On Device: GPU the
pictures change for a Principled BSDF alone on the Surface that now shades
on the card (the simulator's frame is within 0.000015 of the CPU's, but for
the case of section 9), and for the five older divergences this round
removes (3c, 6a, 6b, 6c), where the GPU device now draws the CPU device's
picture or refuses by name.

## 1. One rule, read from the node, asked by everyone

The house rule: constancy on sixteen probed fragments is no proof that a
field is constant everywhere, so anything that could put another lobe or a
second per-pixel value where the probe does not look is decided from the
node's sockets and links.

`gpu/material.principled_surface(graph)` is that decision, and the only
one. It answers for a Principled BSDF that the output's Surface socket reads
DIRECTLY (`principled_node`), and returns None for anything else: a leaf of
a Mix or Add Shader, a node behind a Reroute, one side of a Max compound.
Those keep every fence R255 built.

| key | what it says | read from |
| --- | --- | --- |
| `linked` | the linked sockets, of those `n_principled` reads | the links |
| `spec`, `trans` | the spelling the node carries (4.x or 3.x) | the socket names |
| `alpha` | `'linked'`, `'const'` (unlinked and below 1) or None | link, default |
| `lobes` | the pass must fold the two lobes per pixel | links and defaults |
| `emission` | the EMISSION lobe is there and the pass adds it | socket names, link, default |

`lobes` is True whenever a field the R255 pass baked as one number can move
from pixel to pixel: a linked Metallic, Roughness or Specular; a linked Base
Color under a Metallic strictly between 0 and 1; a Metallic outside 0 to 1;
a linked Alpha over a diffuse weight strictly between 0 and 1 (the ambient
level carries the diffuse share of the covered surface, which moves with the
alpha). `lobes` False is the R255 pass, statement for statement: the probe
bakes the levels and routes the one chain.

Three callers ask it, so the three cannot disagree:

- **the assembler** (`assemble_frame`) writes what it says
  (`_principled_block`, section 4) and tells the Emitter which sockets the
  pass has taken over: `em.principled_rights = {id(node): rights}`, from
  `principled_rights(graph)` -- a set of `'Normal'`, `'Alpha'`, `'lobes'`,
  `'Metallic'`, `'Roughness'`, `'Specular IOR Level'`, `'Emission'`;
- **the emitter** (`emit.e_bsdf_principled`) still emits the Base Color
  chain and nothing else, and still refuses by name every socket it was not
  granted. No Emitter but the frame pass's grants anything: a height pass,
  a world, a leaf of a blend refuse exactly as in 1.93.0
  (`test_n4`, `test_a5b`, `test_s8`, `test_e3`: "one right does not open
  another socket");
- **the probe** (`shade._probe_material`) drops from its lobe-kind rule the
  lobes the pass adds itself, takes the ambient level from the material
  where the block decides it per pixel, and holds the Alpha rule of
  section 3.

`per_pixel_fields(graph)` reports the block's fields for such a graph
(`'opacity'`, the six of `PB_LOBE_FIELDS`, `'ambient'`, `'emission'`), so
every older rule that asks "is this field per pixel?" -- the Screen Door
cliff, the DS shininess table, the ray gate's refraction rules -- answers
for a Principled BSDF as it does for a master shader (`test_s9` pins the
rule for sixteen graphs).

## 2. Step 1: the Normal socket

A linked Normal was refused twice: by the emitter, and before it by the
probe ("the graph bends the shading normal outside the master shader's
Normal socket"), because nothing emitted a non-master node's normal chain.

The CPU: `n_principled` hands the chain's vector to its lobes as it stands,
and `shade_batch` takes it whole, `ctx.N = normalize(nrm)` -- no Bump
Strength lerp, which is the master node's own socket. The pass now emits the
chain (`em.input(node, 'Normal', 'vec3')`) and writes
`Nsurf = n / max(length(n), 1e-8)`, which is `mathx.normalize` statement for
statement: a chain that hands over a zero vector is a zero normal on both
devices, where GLSL's own `normalize()` of it is undefined. A Normal Map
node and a Bump node already had emitters (the Bump's height chain is its
own pre-pass, as for a master shader). The ray roads ask
`surface_normal_linked` where they asked `master_normal_linked`, so a
reflection ray that lands on the material shades the bent surface
(`_ray_context`, `_ray_blocks`, `_hit_surface`).

| look | apart |
| --- | --- |
| a Normal Map (Strength 0.8) / at 0.25 / past 1 | 6.6e-06 / 5.3e-06 / 2.5e-06 |
| an object-space Normal Map | 6.0e-07 |
| under an image on Base Color / filtered (Linear) | 6.4e-06 / 6.6e-06 |
| on a metal (Metallic 1) / at Metallic 0.4 | 1.1e-05 / 8.8e-06 |
| the sockets as Blender 3.x spelled them | 6.6e-06 |
| shadows off / ray-traced shadows | 6.6e-06 |
| Normal Source: Face (the face normal wins) | 9.5e-07 |
| Shading Rate Vertex / Face | 4.8e-07 / 2.4e-07 |
| Force Model PHONG / STRAUSS / ANISOTROPIC | 6.6e-06 / 4.8e-07 / 4.1e-06 |
| a plain colour, and black, wired into Normal | 6.0e-07 |
| every material of the scene normal-mapped | 6.4e-06 |
| a Bump / at Strength 0.3 / over a Normal Map | 3.4e-06 / 2.1e-06 / 2.7e-06 |
| seen in a ray-traced mirror (Normal Map / Bump) | 6.6e-06 / 3.4e-06 |

The map is in the picture (the frame moves by 1.1 against the unmapped one,
the Bump's by 2.4). At a ray hit the CPU's Bump is a wire -- there is no
pixel to difference -- and so is the pass's; its Normal Map still bends
(`test_n3`).

**Still refused, by name:** a Normal on any other Blender BSDF node, and on
a Principled BSDF under a blend ("the graph bends the shading normal outside
the master shader's Normal socket (or that of a Principled BSDF alone on the
Surface)"); the frame is the CPU's, bit for bit.

## 3. Step 2: Alpha

`n_principled` adds a TRANSPARENT lobe weighing `1 - clip(Alpha)` when any
fragment of the batch reads an Alpha below 1, and `closure_to_surface` makes
the surface's opacity the complement of that weight. What happens to an
opacity then depends on the road, exactly as for a master shader's Opacity,
and the node is wired into each road the pass can draw.

### 3a. Which road an Alpha takes

Alpha Mode and its Clip Threshold are the material's own (Halcyon Material
panel, **Alpha**: Blend by default, Clip (Punch-Through), Clip + Blend); the
exporter flags a material see-through when its Principled Alpha is linked or
below 0.999.

| Transparency | the material | what the GPU device does |
| --- | --- | --- |
| Sorted, A-Buffer | Alpha Mode Clip (or an alpha chain that provably yields 0 or 1) | **the cut-out.** `render._promote_clip` has resolved its visibility in the z-buffer before shading (it already knew the node's Alpha socket: `scene.clip_socket`); the opaque pass shades what is left, and the shading law forces alpha to one there |
| Sorted, A-Buffer | Alpha Mode Blend | **transparent layers**, shaded by the layer pass -- which emits the alpha chain, the road a master shader's Opacity rides -- and blended by the layer compositor |
| Sorted, A-Buffer | Clip + Blend, per-pixel alpha | the opaque half shades on the card; the blend half's layers shade on the CPU, by name (the older fence: its keep/drop is a cliff between devices) |
| Sorted, A-Buffer | not flagged see-through | **refused by name**: the opaque pass would have to blend, which the deferred target does not do. (The exporter flags every Alpha that is linked or below 0.999, so this is a hand-built scene or an Alpha between 0.999 and 1.) |
| None | any | solid: both devices force every alpha to one |
| Screen Door | a constant Alpha | one opacity, one stipple: the bake carries it |
| Screen Door | a linked Alpha | **refused by name**: a per-pixel keep/drop cliff, as for a master's Opacity |

The opaque-pass rule is `shade._principled_alpha_refusal`: structural (the
node, the material's alpha fields, the Transparency mode), because sixteen
fragments of a texture-driven Alpha can all be opaque.

A constant Alpha under Clip is there or absent (`material_is_absent`), as
on the CPU. A kept pixel of a cut-out carries its alpha into the surface:
the ambient level is the diffuse SHARE of the covered surface, so at a
fractional Metallic it moves with the alpha per pixel, and the lobes block
(section 4) writes it.

| look | apart |
| --- | --- |
| an image's alpha, Alpha Mode Clip | 4.9e-06 |
| an alpha of every value, clipped at 0.5 / 0.2 / 0.8 | 6.0e-07 / 7.8e-07 / 6.0e-07 |
| filtered / over a plain colour / on a metal | 6.0e-07 / 6.0e-07 / 7.2e-07 |
| under a Normal Map | 2.9e-06 |
| shadows off / ray-traced shadows / A-Buffer / Shading Rate Vertex | 1.7e-06 / 6.0e-07 / 6.0e-07 / 4.8e-07 |
| under the global Alpha Threshold | 6.0e-07 |
| every material of the scene a cut-out | 6.0e-07 |
| Alpha 0.7 and 0.3 at Clip Threshold 0.5 (there / absent) | 5.0e-06 / 6.0e-07 |
| Transparency: None (image alpha, Alpha 0.5, on a metal) | 4.9e-06 / 5.0e-06 / 4.8e-06 |
| Alpha Mode Blend: 15 looks, 2 layers on the driver each | 2.6e-06 at most |
| Alpha 0.5 under Screen Door / at Metallic 0.4 | 5.0e-06 / 4.5e-06 |

The holes are in the picture (1.76 against the uncut frame), and a blended
alpha is a soft edge, not the cut-out's (0.73 between the two).

### 3b. Two corners of the CPU device

Both were found because the driver's road disagreed with the CPU device,
and in both the CPU device was the one drawing a frame its own law
contradicts. They are fixed on the CPU device.

- **An Alpha equal to the Clip Threshold.** `closure_to_surface` reaches the
  opacity as `1 - (1 - a)`, which is not `a` in float32 below one half: a
  third of all values land one step under it, 0.2 and 0.4 among them. The
  clip stage tested the socket (`a >= t`: promoted), the shading law the
  surface (`1 - (1 - a) < t`: alpha 0) -- a surface in the z-buffer, hiding
  what is behind it, drawn with alpha 0. Alpha 0.2 at Clip Threshold 0.2:
  152 pixels of the Ball. `scene.principled_shaded_alpha` is the law's own
  arithmetic, and the clip stage (`_promote_clip`) and `material_is_absent`
  ask it, so "there or absent" is one answer on every road (`test_a3`;
  thresholds 0.3 and 0.6, where the two always agreed, are as they were). A
  master shader's Opacity reaches the law as it stands and needed no step.
- **The clip memo did not know the global Alpha Threshold.** The
  alpha-tested raster of a cut-out is memoised so an idle viewport refine
  replays it, and its key lacked `st.alpha_threshold`, which that raster
  applies before the material's own threshold. A frame rendered after the
  dial moved replayed the old visibility, and the law -- which reads the
  new setting -- zeroed surfaces the replay had left in the z-buffer. The
  key carries it now (`test_a6`: a frame at Alpha Threshold 0.7 after one at
  0 is the frame a fresh session renders). Any cut-out, master shaders
  included.

### 3c. Under ray tracing

The CPU refracts wherever a shaded point's opacity is below 0.999 and lerps
by THAT point's opacity (`_add_raytraced`); the ray plan lerps by one
opacity per material, read from the bake.

- A constant Alpha below 1 plans, with the material among the refractive
  ones (2.5e-06 apart, the refraction included).
- A per-pixel Alpha under refraction is refused by name ("refracts through
  a per-pixel Alpha on the CPU (the ray plan lerps by one opacity per
  material)"), and so is a linked Base Color or Metallic under a refracting
  Alpha (the tint would vary per pixel; decided from the links). With Ray
  Refraction off the alpha is inert and the frame plans.
- **Found here, older than this round, fixed:** the same is true of a master
  shader. With an image on its Opacity the bake holds no opacity, so the
  plan traced no refraction at all: 1.5 from the CPU's frame on every pixel
  of the object under Transparency: None. It refuses by the same name now
  (`test_a8`). One case keeps the road it had, because no shaded point of it
  can refract: a master's chain that provably yields 0 or 1, split and
  promoted (Sorted / A-Buffer), at a ray depth where a hit spawns nothing --
  the shell-fur road.
- Blended layers under ray tracing: the layer passes shade a constant Alpha
  (refracting, at ray depth 2, over a ray-traced mirror: 2.4e-07), and an
  image's alpha with Refraction off (4.8e-07); an image's alpha that
  refracts is refused by the name above (`test_a9`).

## 4. Step 3: Roughness, Metallic, Specular

R255's pass rode the Specular BSDF's road: every level one number from the
probe, one chain for the colour. A map on Metallic, Roughness or Specular
moves the levels per pixel, and a texture on Base Color under a fractional
Metallic moves the highlight's colour as well as the diffuse one.

`material._principled_block` writes the surface per pixel instead. It is
`n_principled`'s lobe weights followed by the plain branch of
`closure_to_surface`, statement for statement, in float32, with that
function's own thresholds (1e-6, 1 - 1e-6, 1e-5) and nothing rearranged:

    wd   = max((1 - metallic) * (1 - clamp(transmission)), 0)   DIFFUSE weight
    wg   = max(max(specular, metallic), 0)                      GLOSSY weight
    diffuse        = wd > 1e-6 ? (base * wd) / max(wd, 1e-6) : white
    diffuse_level  = clamp(wd)
    specular       = wg > 1e-6 ? ((base * metallic + (1 - metallic)) * wg)
                                 / max(wg, 1e-6) : the material's own colour
    specular_level = clamp(wg)
    roughness      = clamp((r * wd + r * wg) / max(wd + wg, 1e-6))
    glossiness     = min(max(2 / max(roughness^4, 1e-5) - 2, 0.5), 8192)
    metallic       = metallic
    ambient level  = wd > 1e-6 ? (share < 0.999999 ? level * clamp(share)
                                                   : level) : 0
                     with share = wd / max(1 - transparent weight, 1e-6)

Every scalar socket is bound to a float first: an unlinked one is the value
`ev.input` reads, a linked one the chain's. Two cases of that binding are
refused by name (`test_s8`):

- a VECTOR output wired into a scalar socket (Metallic, Roughness, Specular,
  Alpha), which the evaluator reads as the mean of its components and
  `Emitter.cast` as their luminance;
- an output the graph declares a NUMBER for which the emitter hands a
  colour -- an emitter that does not tell its outputs apart. One did (6c);
  after its repair no node of the audit in section 7 does, and the rule
  stands so that the next one refuses instead of drawing.

A colour output (an image's Color wired straight into Roughness, the usual
way a map arrives) is the luminance on both devices: 1.2e-06 to 6.9e-06
apart for an image of three independent channels on each scalar socket.

The probe does not look for a slot to route when the block is written
(there is none: both lobes read the one Base Color chain), and takes
`pb_ambient` and `pb_specular` -- the material's own ambient level and
specular colour, which `closure_to_surface` starts every surface from --
where it used to demand a constant ambient.

**The two Metallic fences of R255 are lifted** under the same block: an
image on Base Color under a Metallic strictly between 0 and 1, and a
Metallic outside 0 to 1 (which `n_principled` does not clamp, so neither
does the block).

| look | apart |
| --- | --- |
| an image on Roughness / filtered / its Alpha output | 5.7e-06 / 5.7e-06 / 6.0e-07 |
| a Value node on Roughness | 1.5e-05 (the widest of the round) |
| a Math node on Roughness (past 1 in places) | 9.5e-07 |
| Roughness map on a metal / at Metallic 0.4 / 3.x sockets | 9.8e-06 / 5.5e-06 / 5.7e-06 |
| ... under PHONG, BLINN, COOK_TORRANCE, WARD, ANISOTROPIC | 1.3e-05 at most (ANISOTROPIC) |
| an image on Metallic / filtered (every value between 0 and 1) | 4.8e-06 |
| ... under an image on Base Color | 4.9e-06 |
| a Math node on Metallic (below 0 and past 1 in places) | 6.3e-06 |
| Metallic map at Shading Rate Vertex / Face | 4.8e-07 / 2.4e-07 |
| an image on Specular IOR Level (0 in places) / 3.x Specular | 6.0e-07 |
| Specular beside a Metallic map | 9.5e-07 |
| an image on Base Color under Metallic 0.02 / 0.25 / 0.5 / 0.75 / 0.98 | 5.0e-06 / 4.5e-06 / 4.4e-06 / 6.4e-06 / 8.1e-06 |
| Metallic 1.5 / 2.0 / -0.3, plain and textured | 8.3e-06 at most |
| **Base Color, Metallic and Roughness maps** | 5.7e-06 |
| ... and a Normal Map / and a Specular map | 5.1e-06 |
| ... shadows off, ray-traced shadows, Normal Source Face, Vertex, Face | 5.1e-06 at most |
| ... Transparency None, A-Buffer, Screen Door | 5.1e-06 |
| ... Force Model PHONG, STRAUSS, TOON, GOURAUD, PS1_MODULATE | 5.1e-06 at most |
| every material of the scene such a material | 5.1e-06 |
| a cut-out with Metallic and Roughness maps | 9.5e-07 |
| a blended alpha with the maps (2 layers on the driver) | 6.0e-07 |
| the maps seen in a ray-traced mirror, depth 1 and 2 | 5.7e-06 |
| a painted layer's Alpha (Color Attribute) on Roughness / Metallic / Specular | 1.4e-06 / 6.3e-06 / 7.4e-06 |
| ... its Color there (the luminance on both devices) | 2.9e-06 / 5.5e-06 / 6.4e-06 |
| ... Shading Rate Vertex / Face / shadows off / in a ray-traced mirror | 4.8e-07 / 1.2e-07 / 1.8e-06 / 1.6e-06 |

A further sweep put three such materials (the four maps and a Normal Map; a
textured glow at Metallic 0.4; a cut-out with maps, a Normal Map and a glow)
under each of the 59 light models as a Force Model: 171 of 177 frames
engage, 8.6e-06 apart at most; the other six refuse by name for a reason
that is the model's own (DS_FIXED: "the DS shininess table is one row per
material"; SUPERFX_PLOT's fixed palette) and are the CPU's frame bit for
bit.

**Still refused, by name:** a linked Anisotropic; Transmission (a GLASS
lobe); the maps under Force Model DS_FIXED; a map on a Principled BSDF under
a blend; a Metallic map under a refracting Alpha.

## 5. Step 4: Emission

`n_principled` adds an EMISSION lobe of weight one in `Emission Color x
Emission Strength` when the node carries both 4.x sockets and a Strength
above 1e-6, and `closure_to_surface` hands it to the surface's emission,
which every light model adds after its highlight clamp. The pass adds the
same term per pixel (`perpix_exprs['emission']`): a plain colour, an image,
or a number wired into Emission Color.

| look | apart |
| --- | --- |
| Emission Strength 2 / 0.05 / 40 (past the highlight clamp) | 5.0e-06 / 5.0e-06 / 7.6e-06 |
| an image on Emission Color / filtered / shared with Base Color | 5.0e-06 / 5.0e-06 / 4.9e-06 |
| beside Metallic and Roughness maps / on a textured metal | 5.7e-06 / 8.6e-06 |
| under a Normal Map | 6.4e-06 |
| shadows off, ray-traced shadows, Vertex, Face, Transparency None | 5.0e-06 at most |
| Force Model PHONG / STRAUSS / TOON / CONSTANT | 5.0e-06 / 4.8e-07 / 3.8e-06 / 0 |
| a glowing cut-out / a glowing blended alpha | 6.0e-07 |
| a glow seen in a ray-traced mirror | 5.0e-06 |

**A LINKED Emission Strength stays refused, under its own name** ("a
Principled BSDF with a linked Emission Strength (an unlinked one shades on
the driver)"). The CPU decides the lobe's presence per BATCH: any fragment
above 1e-6 gives the whole batch the lobe. A fragment at Strength -1 glows
negatively in a batch that holds a positive one and not at all in a batch
that holds none, and no per-pixel expression is the twin of that. The probe
names it where its sixteen fragments see the lobe, the emitter where they
do not (a Strength chain that reads 0 there). With the 3.x sockets there is
no lobe on either device, and a negative unlinked Strength adds none
(`test_e3`).

## 6. Found in the pass every material shares, and fixed

### 6a. The alpha the decal combines read

DS_DECAL, DECAL_ALPHA and N64_BLENDRGBA read "the texel's alpha". On the CPU
that is the albedo pass's fourth channel -- the SURFACE's alpha after the
alpha law, one at every pixel an opaque pass draws. The pass handed them the
colour chain's own fourth component, so an image WITH an alpha channel on
Base Color (colour and Alpha from one image: the ordinary cut-out) drew 0.8
from the CPU's frame under these three Force Models since the node had an
emitter, and a Diffuse BSDF's Color did the same. A graph of Blender's own
BSDF nodes now hands the combine the constant one (`test_c1`: twelve looks,
0 apart). Master and Console shaders keep the socket rules R252 gave them
(see section 8).

### 6b. Screen Door at the corner rates

Found by the sweep of section 7 once a constant Alpha rode Screen Door, and
older than this round: master shaders drew both.

- **The global Alpha Threshold.** The pass applied it at every Shading
  Rate. The CPU's corner road (Vertex and Face) never does: its alpha is
  the albedo pass's, which `shade_batch` returns before the line that
  applies the cutoff. A material at Opacity 0.2 under an Alpha Threshold of
  0.5 keeps a fifth of its pixels at Shading Rate Vertex or Face on the CPU
  and lost them all on the GPU device: 1.0 apart on 40 to 76 pixels of the
  Ball. The pass applies the cutoff at the pixel rate only.
- **The decal combines under Screen Door.** There the law ends in the
  keep-or-drop compare, so the alpha the combine reads is the STIPPLE BIT.
  The pass handed it the colour chain's alpha: a dropped pixel's colour (it
  stays in the frame under alpha 0) came out 0.8 to 0.9 off. The stipple
  bit's statements read nothing the lighting computes, so
  `_stipple_bit_lines` emits them ahead of a corner-rate combine that reads
  the bit. At the pixel rate the pass is the text it was.

`test_c2`: a Principled BSDF and a Halcyon Shader, both rates, both dials,
the three combines, the ordered screens and the N64 noise screen -- 0 to
4.8e-07 apart.

### 6c. The Color Attribute node's Alpha output

Found by the audit of section 7, and older than this round. The Color
Attribute (Vertex Color) node has two outputs: the painted layer's colour,
and its alpha channel alone (`n_vertex_color`). Its emitter handed the
COLOUR for both, so a scalar socket fed by the Alpha output read the
colour's luminance on the driver, where the CPU reads the alpha:

| on 1.93.0, a painted layer whose four channels vary | apart |
| --- | --- |
| a Halcyon Shader, Diffuse Level from the Alpha output | 1.0 on 135 pixels of the Ball (1.16 on another layer) |
| ... Specular Level | 0.14 on 20 |
| the same wiring into this round's sockets, before the repair: Metallic / Roughness / Specular / a blended Alpha | 0.86 on 152 / 0.82 on 60 / 0.21 on 22 / 0.82 on 152 |

`e_vertex_color` tells its outputs apart now, by the output's serialized
name as the evaluator resolves it (by position only in a graph that names
none): the Alpha output is `hal_vcol.a`, a float. Every row above is within
7.4e-06 afterwards (`test_s9b`: the three sockets, both corner rates, a
cut-out, blended layers, a ray-traced mirror, and the Halcyon Shader).
A cut-out by a painted alpha agreed before as well: its holes are the CPU's
clip stage.

## 7. The sweeps

Hand-picked looks find what one thinks of. A sweep of random materials under
random settings found 6b. Each case builds one to three Principled materials
at random (constant, textured or cut-out Base Color; Metallic constant in
and out of 0 to 1, mapped, through a Math node; Roughness and Specular
constant or mapped; Alpha absent, constant or linked under each Alpha Mode
and flag; a Normal Map or a Bump; Emission constant, textured or linked; 3.x
spellings; now and then Transmission or a linked Anisotropic) and renders it
under random settings (Transparency mode and screen, shadows on, off and
ray-traced, Shading Rate, a Force Model, the Alpha Threshold). A case passes
when the frame engaged and is within 1e-4 of the CPU's, or was refused and
is the CPU's frame bit for bit.

| sweep | cases | engaged | refused | another picture |
| --- | --- | --- | --- | --- |
| seed 11, before 6b | 320 | 229 | 91 | **3** (all 6b) |
| seed 21, weighted to Screen Door, corner rates, decal combines | 260 | 165 | 95 | 0 |
| seed 31 | 300 | 199 | 101 | 0 |

After 6b: 560 cases, 364 engaged and at most 1.14e-05 apart, 196 refused by
name and the CPU's frame bit for bit. The refusals are the fences of this
write-up and no other (a per-pixel Alpha under Screen Door; an Alpha the
opaque pass would have to blend; a linked Emission Strength; a linked
Anisotropic; Transmission; the DS shininess table; SUPERFX_PLOT's palette).

Two more sweeps added one to three global settings to each case (fog,
ambient occlusion, Radiosity, the clamps, one-sided lighting, Normal Source
Face, texture filters, culling, affine textures, vertex snapping, the light
limit, a 16-bit frame): 500 cases, 338 engaged. 59 of them drew another
picture, and every one is a divergence the tree before this round already
has, whatever the material:

- 38 where the UNTOUCHED demo scene (master shaders) diverges under the
  same settings; each was replayed on HEAD and diverges there by the same
  amount;
- 19 with vertex snapping and an image texture, each within 5.2e-06 once
  the snap is dropped;
- 2 with Radiosity or ambient occlusion at a corner rate, each 0 apart
  without it.

Those are section 8's, measured and not changed.

**An audit of the nodes, for the scalar sockets.** A scalar socket that
reads a linked output converts it: the evaluator by the width of the array
the node returned (four wide: the luminance; three wide: the mean), the
pass by `Emitter.cast` (the luminance of a vec3 or a vec4). The test maps
of this round are grey, where the two cannot differ, so each of the 193
node types both devices know (of the evaluator's 256) was evaluated and
emitted bare, output by output:

| the evaluator returns | the emitter's type | outputs | on a Principled scalar socket |
| --- | --- | --- | --- |
| a number | float | 158 | the value, on both |
| four wide | vec4 | 99 | the luminance, on both |
| three wide | vec3 | 49 | refused by name (the mean against the luminance) |
| four wide | vec3 | 1 (Hair Info's Tangent Normal) | refused; it would agree |
| a number | vec3 | 1 (Vector Math's Value under a vector operation) | refused |
| a number | vec4 | 1 (**the Color Attribute's Alpha**) | **another picture: section 6c, repaired** |

No output is three wide on the CPU and a vec4 on the driver, the one
combination the fence of section 4 would have let through. Eight more
outputs have no emitter outside the frame pass and refuse by their own
names (the Bump's height pre-pass, the wireframe ink, and the like). The
audit builds each node with no sockets and default properties: it is a
first pass over every type, not a proof for every property of every node,
which is why the second refusal of section 4 stands behind it.

## 8. Found and not changed

Each of these is the GPU device drawing another picture than the CPU device
on HEAD, with master shaders, measured this round on the simulator. None is
touched: each is its own piece of work, and a fence would move frames that
shade on the card today.

| what | measured on HEAD |
| --- | --- |
| Radiosity where the shading rate is Vertex or Face (the dial, or a model that shades there) | the untouched demo scene 0.027 to 0.13 apart on 32 to 561 pixels (15 sweep cases); a Halcyon Shader at Opacity 1 under Shading Rate Vertex, alone, 0.095 on 386 |
| Ambient occlusion at those rates | 0.009 to 0.085 on 14 to 253 pixels (11 cases); alone under Shading Rate Vertex, 0.032 on 50 |
| Normal Source: Face under Shading Rate Vertex, or under a model that shades at the corners (SEGA_MODEL3, S22_MODULATE, SATURN_ADD, RENDERWARE_PC) | 0.15 to 0.51 on 43 to 65 pixels; a Halcyon Shader 0.59, a Diffuse BSDF 0.41, R255's Principled 0.47. Shading Rate Face agrees (2.4e-07 with a Halcyon Shader) |
| Vertex snapping (grid 1.0) with an image texture | the same 3 pixels of the Ball, up to 1.4 apart, for a Halcyon Shader, a Diffuse BSDF and R255's Principled alike; agrees at grid 2.0 or with Perspective Correction off. **Its cause is section 9's**: 1.8e-06 apart once the device is handed the stored third barycentric |
| A filtered texture (Bilinear, Trilinear) under a corner-rate combine (JAGUAR_CRY, DECAL_ALPHA, N64_BLENDRGBA, SATURN_ADD, PS1_MODULATE) | one 8-bit step (0.0039) on 1 to 3 pixels; SATURN_ADD 0.032 on 1 pixel. **The same cause**: the same bits on all ten frames tried once the device is handed the stored third barycentric |
| A Halcyon Shader whose Diffuse Color reads an image with an alpha channel, under Force Model DS_DECAL, DECAL_ALPHA or N64_BLENDRGBA | 0.79 to 0.82 on 152 pixels of the Ball. The same fault as 6a, which is fixed for Blender's own BSDF nodes only: what a master or Console shader hands those combines is R252's rule, and the Console types that are built on a texture's alpha were not measured |
| A Halcyon Shader with a VECTOR output wired into a scalar socket (Diffuse Level from Texture Coordinate's UV) | 0.51 apart: the evaluator reads the mean of the components, `Emitter.cast` their luminance. For a Principled BSDF this round refuses the case by name (section 4) |

(R261, 1.99.0: the first three rows are closed -- one cause, the corner
light; `docs-dev/r261/corner-light.md`. The other four stand.)

The pixel rate under Radiosity and ambient occlusion agrees, Screen Door
included. The first five rows are what the sweeps with global settings ran
into (section 7); the last two were found while reading and probing. Rows
four and five turned out to share one cause with the step of section 9,
which names it.

## 9. One step this round adds, under the combines that round to 8 bits

This one is NOT older than the round, and it is not within the bar.

`closure_to_surface` reaches a pixel's diffuse colour as the weighted colour
over its weight, `(base * wd) / wd`, and the block writes the same
statement. In float32 that is the Base Color or one step beside it,
depending on the last bit of `wd` -- on both devices alike wherever `wd` is
the same bits. Where a source of the Metallic is NOT the same last bit on
the two devices, the two frames can land on different sides; and a combine
model that rounds the texel to 8 bits turns that last bit into a whole step
wherever a Base Color channel sits exactly on a rounding step (0.3 x 255 =
76.5: the green of this file's test material).

| Force Model PS1_MODULATE, Metallic from a painted layer's Alpha | frames that carry a step |
| --- | --- |
| Base Color (0.8, 0.3, 0.2) | **7 of 14 painted layers: one 8-bit step (0.0039) on 1 or 2 pixels each** |
| Base Color (0.8, 0.31, 0.2) | 0 of 10, and every frame the same bits |
| Base Color 0.5 grey (a rounding step too, but `0.5 * wd / wd` is exact) | 0 of 10, the same bits |
| Metallic from an image instead (seven images; Closest, Linear and Cubic; PS1_MODULATE and N64_COMBINE) | 0 of 42, every frame the same bits |
| a Halcyon Shader with its Metalness, or its Diffuse and Specular Level, from the same Alpha | 0 of 14 |

N64_COMBINE shows the same two pixels on the layer that was tried;
SATURN_ADD, SEGA_MODEL3 and DS_DECAL showed none on it. At the pixel rate
and under Shading Rate Vertex or Face with a model that does not round, the
same materials are 1.2e-07 to 6.4e-06 apart.

**Where the last bit comes from: the barycentrics.** `gpu/gbuffer.pack_ids`
hands the device a third barycentric rebuilt as `1 - b0 - b1`, where the
CPU's fetch reads the one the rasteriser stored. The two differ on 1,429 of
the frame's 1,890 covered pixels (by 1.3e-07 at most), so the painted layer
as the pass interpolates it is one float step off the CPU's on 94 pixels of
the Ball (a frame that shows the layer alone is 1.2e-07 from the CPU's).
That is older than this round and reaches every interpolated attribute;
nothing shows it until something rounds, or picks a texel. In a scratch run
that handed the device the stored value, all 14 frames of the first row
were the CPU's bits -- and two rows of section 8 went with them: the three
pixels of vertex snapping under an image texture are 1.8e-06 apart
(presumably a texel border, where one float step of a UV picks the
neighbouring texel: that was not looked at), and the 8-bit steps of a
filtered texture under the corner-rate combines are gone on all ten frames
tried. The layout is shared by design with the hardware rasteriser
(`gpu/craster.py`: "byte for byte what pack_ids packs") and the real-time
road, so changing it is a decision about every frame the GPU device draws,
and it is not taken here. Any other source the two devices do not compute
to the same last bit would do the same; only the painted layer was
measured.

Left as it is, and said here, because the alternatives are worse: writing
the Base Color itself would move the driver's frame off the CPU's on every
pixel where the CPU's own division lands a step away, and a fence wide
enough to cover the case (the scalar maps under every rounding combine)
would send to the CPU the frames that are the same bits today -- the image
maps. A driver's last bits are its own in any case; this is the one place
the simulator shows it.

## The fences, before and after

For a Principled BSDF alone on the Surface. "Refused" is always by name,
and the frame is then the CPU device's, bit for bit.

| the node carries | 1.93.0 | 1.94.0 |
| --- | --- | --- |
| a linked Normal (Normal Map, Bump) | refused | shades on the card |
| Alpha linked or below 1 | refused | by road (3a): a cut-out, layers, solid, or a constant under Screen Door shade on the card; an unflagged material and a per-pixel Alpha under Screen Door refuse |
| a linked Metallic, Roughness or Specular | refused | shades on the card |
| a linked Base Color under a Metallic between 0 and 1 | refused | shades on the card |
| a Metallic outside 0 to 1 | refused | shades on the card |
| Emission Strength above 0, unlinked | refused | shades on the card |
| a linked Emission Strength | refused | refused, under its own name |
| a linked Anisotropic | refused | refused |
| Transmission above 0, or linked | refused | refused |
| a vector output wired into Metallic, Roughness, Specular or Alpha | refused (as a linked socket) | refused, by its own name |
| an output declared a number that the emitter hands as a colour, wired there | refused (as a linked socket) | refused, by its own name |
| any of the above on a Principled BSDF under a blend | refused | refused, as in 1.93.0 |

Beside the node's own: a per-pixel Alpha, or a linked Base Color or
Metallic, under ray-traced refraction; the maps under Force Model DS_FIXED;
Clip + Blend's blend half with a per-pixel alpha.

## Real time

`test_r1` to `test_r4`, in the manner of R255's
`test_r1_a_principled_scene_navigates_in_real_time`: a viewport refine of
the scene shades on the driver, arms the real-time road, and its moving
frame is the standard road's at another camera.

| the scene's three materials | arms | moving frame against the standard road |
| --- | --- | --- |
| Normal Maps and a Bump | yes | 0.00 % of pixels differ |
| Base Color, Metallic, Roughness and Normal maps; a Specular map | yes | 0.00 % |
| Emission beside the maps | yes | 0.00 % |
| cut-outs, Transparency: None (drawn solid) | yes | 0.00 % |
| cut-outs, Transparency: Sorted | **no, by name** | navigates on drafts |

**The last row is the limit of Step 2.** The real-time road declines any
frame with see-through surfaces ("see-through surfaces (P1, P2): their
layers are sorted on the CPU"), and the predicate counts a cut-out: its
holes are decided by an alpha-tested raster on the CPU, and the hardware's
G-buffer draw has no alpha test. So a scene with alpha cut-outs or blended
materials now shades on the card at F12 and at rest, and still navigates on
drafts under Sorted and A-Buffer -- exactly as a master shader's cut-out
does. Screen Door frames are declined by the road as before. That is not a
fence of this round and was not widened by it; `test_r2` pins the line so
the day the road learns the alpha test it is the one to move.

## Neutrality

- **114 of 114 frames are the same bits on HEAD and on this tree**: 57
  looks on both devices -- the demo scene under the four Transparency
  modes, both corner rates (plain and under Screen Door), nine Force
  Models, shadows off and ray-traced, fog, ray tracing, an Alpha Threshold;
  a master shader at Opacity 0.5 under each mode and rate; nine R255
  Principled looks (plain, textured, Metallic 0.4 and 1, textured metal,
  Roughness 0.15, Shading Rate Vertex, Screen Door, every material); a
  Diffuse and a Glossy BSDF; a Mix Shader the pass refuses and one of
  master shaders; and fifteen presets (DEFAULT, DREAMCAST, SATURN, PSP,
  SNES, DOOM, QUAKE_SW, NAOMI, WIN95, PSX, N64, PS2, GAMECUBE, XBOX,
  RENDERMAN).
- A Principled BSDF with `lobes` False and no right is the R255 pass: the
  block writes nothing and the probe's old rules run (the nine looks above).
- No Emitter but the frame pass's grants a right, and the grant is one
  node's: a leaf of a blend, a height pass and a world refuse as before
  (`test_n4`, `test_s8`, `test_s9`).
- What moves on purpose is in sections 3b (CPU device, two corners), 3c (a
  master's Opacity map under ray-traced refraction: card to CPU), 6a, 6b
  and 6c (GPU device: now the CPU's picture). The 114 frames were rendered
  again after 6c: the same bits.

## Pins changed

`tests/test_r255_principled.py`, `test_p2` -- the list of R255's refusals.
Six of its graphs are pinned the other way round, as frames that shade on
the driver and are the CPU's: an Emission Strength above 0; a linked
Metallic; a linked Roughness; a linked Specular; a Metallic past 1; an image
on Base Color under Metallic 0.5. "Alpha below 1" still refuses, under the
new name (an Alpha the opaque pass would have to blend: the test's material
is not flagged see-through). Transmission and a linked Anisotropic stand.
`test_p3`, which calls the emitter bare, stands whole: an Emitter nobody
granted a right refuses everything it did.

No other suite's pin moved. `tests/test_r256_principled.py` is new: 33
tests, 427 checks, sections N (the Normal socket), A (Alpha), S (the scalar
maps), E (Emission), C (the corner rates), R (real time); registered in
`tests/run_all.py`. On HEAD every one of the 33 fails.

The full suite on the finished tree (`python3 -m halcyon.tests.run_all`, four
cores, 39.5 minutes): 15,965 checks, of which 15,933 pass and 32 fail. All 32
are the pins that need `halcyon-1.89.0.zip` beside the package, which this
machine does not have; the same 32 fail on HEAD. Against HEAD the suite
gains this file's 427 checks and loses four in
`tests/test_r255_principled.py` (140 to 136: twelve refusal checks became
eight). 254 of this file's checks compare a frame with the CPU device's;
the widest is 1.48e-05.

## Not proven, and what is left

- **Nothing here has run on a driver.** The simulator executes the pass's
  own GLSL in float32 with the CPU's arithmetic; a card's last bits are its
  own, as for every material that shades there. What is new for a driver in
  this round is more of the same kind of text the master shaders already
  run there -- a second and third texture chain, a normal chain, ternaries
  on per-pixel floats -- and no new stage, target or state. That is a
  reason to expect no surprise, not a proof of none. Two places lean on a
  comparison that a driver could round the other way: the block's
  thresholds (`wd > 1e-6`, `share < 0.999999`), which decide between two
  expressions that agree at the threshold to within float noise, so a
  flipped compare moves a pixel by noise and not by a level.
- **A frame with a cut-out or a blended material does not navigate in real
  time** under Sorted or A-Buffer (see "Real time"). The next step for the
  real-time road is an alpha-tested geometry pass; with it, cut-outs arm.
- **A linked Emission Strength** stays on the CPU. It would shade if the
  CPU decided the lobe per fragment instead of per batch -- a change to the
  CPU's picture for negative Strengths, which is not this round's to make.
- **A linked Anisotropic, and Transmission** stay on the CPU: the first is
  one more baked field, the second a GLASS lobe the pass has no slot for.
- **A per-pixel Alpha under Screen Door or under ray-traced refraction, and
  Clip + Blend's blend half** stay on the CPU, with master shaders.
- **The seven divergences of section 8** are open, and all of them are the
  GPU device drawing another picture than the CPU device today.
- **The step of section 9** is open: one 8-bit step on a pixel or two, under
  the combines that round to 8 bits, where a Metallic is driven by a painted
  layer and a Base Color channel sits on a rounding step. It ends when the
  device interpolates with the rasteriser's stored third barycentric
  (`pack_ids`, `craster.py` and the real-time road share the rebuilt one),
  or when the CPU's fold stops dividing a colour by the weight it was just
  multiplied by; either is a change beyond this round.
- **Blender's exporter was not run.** The graphs here are written the way
  `export.py` writes them (the tests' `_principled` mirrors its socket
  dictionaries, 4.x and 3.x spellings), and the material fields are set the
  way it sets them (`alpha_mode`, `alpha_clip`, `has_alpha`). A real file's
  trees are larger; what they add is nodes that already had emitters or
  already refused by name.

## Files

`gpu/material.py` (`principled_node`, `principled_surface`,
`principled_rights`, `surface_normal_linked`, `per_pixel_fields`'s branch,
`_principled_block`, `_stipple_bit_lines`, the whole-normal statement, the
ambient expression, the decal combines' alpha), `gpu/shade.py`
(`_principled_alpha_refusal`, the probe's lobe and ambient rules, the
material signature, the ray gate, the three ray roads' normal test),
`gpu/emit.py` (`e_bsdf_principled`'s rights, `PRINCIPLED_LINKED_EMISSION`,
`e_vertex_color`'s Alpha output),
`core/scene.py` (`principled_shaded_alpha`, `material_is_absent`),
`core/render.py` (`_promote_clip`: the memo's key, the law's alpha),
`tests/test_r256_principled.py` (new), `tests/test_r255_principled.py`
(`test_p2`, a paragraph of `test_p3`), `tests/run_all.py`, `version.py`,
`__init__.py`, `blender_manifest.toml`, `README.md`, `CHANGELOG.md`, this
file.
