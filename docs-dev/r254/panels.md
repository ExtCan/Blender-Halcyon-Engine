# R254 panels: no row of the two lamp panels is drawn live while it is dead

Work-package key `panels`. The integrator owns CHANGELOG.md, README.md, the
version stamps and tests/run_all.py; nothing here touches them. What they
need from this package is under "CHANGELOG fragment" and "Merge notes".

The user's report: "Fix the lights so that changing the size of the lights
actually works. The lights don't get softer/harder with size. Also, I think
some of the general options just don't work properly." The second sentence is
this package: a dial that does nothing in the state the lamp is in, with no
word in the panel saying so. Findings covered: panels-1, panels-3, panels-4,
panels-5 of the second review (lens "panels"), the verifier's "also found"
(the traced note is false on an Area lamp), the tooltip truths the bake-speed
write-up left to the owner of the texts, and a census of every row of the two
lamp panels in a real UI session, which found more than the review listed.

Panels and tooltip texts only. Files changed against the fork point
(31aa3f1): `ui.py` (HALCYON_PT_light.draw, HALCYON_PT_light_native.draw and
their helpers), `properties.py` (description strings and the three empty
item tooltips of the lamp's Shadows menu), `tests/test_r254_panels.py` (new),
`tests/test_r254_ray_road.py` (one pin), this file and one paragraph of
`docs-dev/r254/map-soft.md`. Nothing under `core/` or `gpu/`, no line of
`export.py`, `engine.py`, `preview.py` or `light_units.py`: **no picture
changes**, on any road.

Roads. The greying rules are claims about what a render reads, so each was
measured: real Blender 5.2.2 F12 on the CPU device through the add-on (the
census, in a UI session under xvfb; the verifier's probes again, in
background mode); headless through the exporter and the CPU road
(`tests/test_r254_panels.py` test_h, 58 frame pairs); the GLSL simulator twin
for the mapped rules (six pairs: Radius at one Sample and at four, Softness
at one Sample, Bias under a Midpoint and under a Classic map, a hemi's
Angle). The rendered viewport draws the same two panels and its refine is
the F12 frame's code
(`engine._viewport_settings` changes only a draft's map size and Softness);
it was not driven separately. No real GPU driver ran.

Probes: `<scratch>/wt/panels/bl/` (`pl.py` the scene and the recording
layout, `census.py`, `census_all.sh`, `census_report.py`,
`census_tables.py`, `shots.py`, `sheet_shots.py`; the verifier's `v1` /
`v3` / `v4` / `v4b` / `v7` scripts pointed at this tree; `run.sh` and
`run_ui.sh` take `base` (a frozen copy of the fork point), `old` (the
review's frozen f4e373e) or `new`), `<scratch>/wt/panels/tm_tooltip.py` and
`tm_soft.py`. Outputs: `bl/out/before/` (the fork point, 31aa3f1) and
`bl/out/after/` (commit 8c54056, whose `ui.py` is the branch head's): one
JSON per lamp kind and the base frame of every state; `bl/out/census.csv`
(every row test of both trees); `bl/logs/`.

## CHANGELOG fragment

### The lamp panels grey what the lamp does not read (R254)

- **What was reported.** "The lights don't get softer/harder with size.
  Also, I think some of the general options just don't work properly." The
  engine halves of that are the entries above. This one is the panel's: a
  dial that moves no pixel in the state the lamp is in, drawn live, with no
  word why. A census of the two lamp panels in Blender 5.2.2 -- every row
  of Light and Halcyon Light, for five lamp kinds in 224 states, each row's
  value changed alone and F12 pressed -- found 846 of 10,684 rows drawn
  active that changed nothing, and one distance that was read with no row to
  set it. After this entry 177 remain: 162 on a lamp that is out
  altogether, under a red line that says so (the Light Limit dropped it; an
  Only Shadow hemi), and 15 on a Specular Only lamp that the census scene
  cannot show and that are read. No greyed row moves a pixel, before or
  after.
- **The size dial says when it is not read.** Radius, a Sun's Angle and an
  Area lamp's Size are read by four things: the soft shadow at more than one
  Sample, mapped or traced; the blur of a projected image; the Power of a
  lamp with Normalize off; an Area lamp's lit field. With none in force the
  row greys and the line under it names the reason: "Samples is 1, shadows
  are hard: Radius is not read", "The render's Shadow Method is None: ...",
  "Planar shadows are hard: ...", "Cast Shadow is off: ...", "Ray Shadows is
  off for the render: ...", "Screen Spotlight: ...", "Ambient Only: ...".
  Two shipped presets (trueSpace 2, Wavefront Advanced Visualizer) set
  Shadow Maps with one Sample and landed every sized lamp there in one
  click.
- **One Sample is a hard edge on both methods, and both say so.** The note
  under Samples existed for a traced lamp only. Under Shadow Maps it reads
  "Samples is 1: mapped shadows are hard, neither Softness nor the light's
  size softens them", and Softness greys beside it. On an Area lamp the
  traced note no longer claims the size is ignored (its Size shapes the lit
  field at any Samples): "the Size does not soften them".
- **Samples, Bias and the dead halves of pairs.** Samples greys on a traced
  lamp of size 0 ("Radius is 0: traced shadows are hard, Samples is not
  read" -- what Add > Light makes in this Blender); Bias under a Midpoint
  map, the lamp's own or the render's; Near Attenuation Start while End is
  0; the Distance of Blender Internal's Lin/Quad slider law while both
  sliders are 0; Normalize on a Sun of Angle 0; Beam Occlusion while the
  render draws no beam; Caustics under a projected image ("The projected
  image takes the place of Caustics"); the Shadow Colour and a hemi's
  Ground Colour on a Specular Only lamp.
- **Lamps that read only a few of their dials grey the rest.** A hemi: its
  Angle (unless a projected image or Normalize off reads it), Cast Shadow
  and the Shadows menu. A Screen Spotlight: the falloff, cone, shadow,
  projection and caustics rows, Specular Colour, Diffuse Only and Only
  Shadow -- and the one distance the ellipse reads, its Falloff End, is
  drawn live under the checkbox as "Depth (Falloff End)"; it had no row
  unless the falloff law happened to draw one. An Only Shadow lamp: Lens
  Flare and Volumetric with their sub-rows, Specular Colour and Diffuse
  Only (Caustics stays live: it shapes the diffuse the lamp takes away). An
  Ambient Only lamp: everything but its colour, its Power and its Light
  Style.
- **Cast Shadow and the Shadows menu grey under a veto.** Each was live in
  every state in which it decides nothing: the render's Shadows off or its
  Shadow Method on None, Ray Shadows off under a traced render, a hemi, a
  Screen Spotlight, an Ambient Only lamp, and each other's off position.
  The line under the row names which.
- **A lamp that is out says so in red.** "Last render: this lamp was NOT
  LIT / The Light Limit of N left it out (Render > Lighting)" at the top of
  both panels of a lamp the last F12's limit dropped; "Only Shadow, and no
  shadow: this lamp does nothing" (a hemi, its Shadows on None, the render
  without shadows) or "... no diffuse ..." (with Specular Only). The rows of
  a dropped lamp are not greyed: its own Power, falloff and place decide
  whether the limit keeps it.
- **The Area lamp's watts follow its object's scale.** "Gives N W in
  Blender's watts" printed Power x Distance^2 / 2 at any scale, while a
  Blender Internal lamp keeps 2.79's gain of scale_x x scale_y: a lamp
  scaled 2 x 2 read 72 W where the lamp in watts that renders the same
  picture is 288 W. The note multiplies by |scale_x| x |scale_y| and says so
  ("Gives 288 W in Blender's watts (object scale x4)"); a pinned datablock,
  which has no object, reads "... at object scale 1".
- **Tooltips.** Light Falloff Default sent the user to "its Light panel" for
  the distance dials, which Halcyon Light draws. Shadow Method called
  shadow maps "soft, fast": it now says what was measured -- cheap per
  pixel once a map is baked, soft shadows included (a warm mapped frame is
  roughly half the traced one with hard shadows, a quarter of it with a
  sized lamp at Samples 4 and about a tenth at Samples 16), a map baked
  again whenever its light or a caster moves, traced rays with nothing to
  bake and a ray tree rebuilt when a mesh changes, and a light's size
  softening both above one Sample. Map Size says that on a heavy mesh the
  bake's time follows the triangle count more than the size. Bias (the
  render's and the lamp's)
  says a Midpoint map does not read it; the lamp's Softness that it needs
  Samples above 1; the lamp's Samples that a traced shadow reads it from a
  sized light only; Beam Occlusion that it needs the beam drawn; Screen
  Spotlight names the Light Limit (it said "Max Lights") and where its
  Falloff End is drawn; Power Units what object scale does under each unit;
  Light Limit that a dropped lamp says so in its own panels. None, Shadow
  Map and Ray Traced of the lamp's Shadows menu had no tooltip at all.
- **Neutral.** No render changes: nothing but panel code and tooltip text
  is touched. At the factory state the two panels draw the rows they drew,
  in the same order, as live as they were, but for one: Near Attenuation
  Start greys while End is 0.
- **Files.** `ui.py` (HALCYON_PT_light, HALCYON_PT_light_native and their
  helpers), `properties.py` (tooltip texts), `tests/test_r254_panels.py`,
  `tests/test_r254_ray_road.py` (one pin).

## 1. Under Shadow Maps with one Sample the size dial is dead and nothing says so (panels-1)

**What the user saw.** A sized lamp under Shadow Maps: Radius (or a Sun's
Angle) moves no pixel. In the panel every row is live and there is no note.
The presets "trueSpace 2 (1995)" and "Wavefront Advanced Visualizer (1988)"
set Shadow Maps + Samples 1, so one click lands there.

**What was wrong.** `ui.py` HALCYON_PT_light.draw drew "Samples is 1: traced
shadows are hard, size is ignored" under `eff == 'RAY'` only. The map-soft
package had since made one Sample the hard single-tap lookup for mapped lamps
too (`core/softmap.lookup_shape`), and soft-search took the Softness out of
that lookup, so under Shadow Maps at one Sample three rows were dead with no
word: the size dial (Light panel), the lamp's Softness, and -- false on its
face -- the note's absence was pinned by `tests/test_r254_ray_road.py`
('...and not on a mapped lamp').

**What it does now.**
- Halcyon Light, Shadows: at one Sample (the render's, or the lamp's own;
  `ui.light_samples`, the twin of `core/lights.shadow_sample_count`) a
  mapped lamp draws "Samples is 1: mapped shadows are hard, / neither
  Softness nor the light's size softens them", sized or not, and Softness
  greys. Samples stays live: it is the way out.
- Light panel: the size dial greys with the reason under it
  (`ui.light_size_note`). The rule is the list of the size's readers
  (`export.bke_light_area`, `core/lights.visibility`,
  `core/softmap.lamp_shape`, the cookie blur): live with Normalize off, on
  an Area lamp (lit field), with a projected image, or when a mapped or
  traced shadow runs at more than one Sample; else greyed, naming the first
  reason that holds.
- An Area lamp's note (the verifier's also-found): "Samples is 1: traced
  shadows are hard, / the Size does not soften them"; its Size row stays
  live.

**Proven.** Real Blender 5.2.2, F12, the verifier's `v1_samples1.py` on this
tree (`<scratch>/wt/panels/bl/logs/v1_samples1_after.log`): Point, Spot and Sun, Shadow Maps,
Samples 1: size 0 -> 0.8 moves `(0.0, 0.0)` and the notes are now `['Samples
is 1: mapped shadows are hard,', "neither Softness nor the light's size
softens them"]` (before: `[]`); the same with the lamp's own Samples 1 under
a render at 4; Samples 4 moves 0.090 / 0.169 / 0.361 with no note; after
`halcyon.apply_preset` of each of the two presets a Point lamp's Radius moves
`(0.0, 0.0)` and the note is drawn (before: `[]`). `v7_area_ray1.py`: an Area
lamp's Size 0.25 -> 2.5 at Samples 1 moves 0.125 on 35 % of the frame under
both methods; the note read "size is ignored" under Ray Traced and nothing
under Shadow Maps, and reads "Samples is 1: traced / mapped shadows are
hard," + what does not soften them. Headless (test_h): Radius 0 -> 0.8 and
Softness 1 -> 8 at Samples 1 leave the CPU frame and the GLSL twin's bitwise
where they were; at Samples 4 they move 0.92 and 0.40.

## 2. Samples on a traced lamp of size 0; Bias under a Midpoint map (census)

**What the user saw.** A new lamp (Add > Light gives Radius 0 in Blender
5.2), Shadow Method Ray Traced: the Samples row is live, 1 -> 16 changes
nothing. A Midpoint map: Bias is live and changes nothing.

**What was wrong.** HALCYON_PT_light.draw greyed Samples by the method alone
and Bias by `eff == 'MAP'` alone. `core/lights.visibility` sends one ray to a
lamp of size 0 whatever Samples says, and runs a Midpoint map with
`bias = 0.0 if mid` (`midpoint_map`: the lamp's own Map Depth, else the
render's).

**What it does now.** Samples greys on a traced lamp whose size is 0
(`ui.light_has_size`; a Rectangle or an Ellipse is sized while either side
is) under "Radius is 0: traced shadows are hard, / Samples is not read" (a
Sun's "Angle", an Area lamp's "Size"). Under Shadow Maps Samples stays live
at size 0 (the taps of the Softness blur: measured live). Bias greys while
`ui.light_map_depth` is MIDPOINT, with "A Midpoint map needs no Bias: it is
not read".

**Proven.** Census, fork point: `ray|size0` Samples active, no effect on
Point, Sun, Spot and Area; `map|midpoint` Bias active, no effect on the same
four. After: greyed, no effect. Headless: Ray Traced, Radius 0, Samples 1 ->
16 bitwise; Radius 0.8, 1.03. A Midpoint map, Bias 0.001 -> 2.5: bitwise on
both roads; a Classic map: 1.63 on both.

## 3. The Area lamp's "Gives N W in Blender's watts" ignores the object's scale (panels-3)

**What the user saw.** An Area lamp on Blender Internal units, its object
scaled (the normal case in a 2.79 import, which is the lamp that is kept on
those units). The note under Distance is the guide for switching Power Units:
it says 72 W; a lamp in watts at 72 W is four times too dark.

**What was wrong.** `ui.area_watts_label` printed `export.area_blender_watts`
(Power x Distance^2 / 2) and knew nothing of the object, while
`export._native_light_options` puts 2.79's gain back on a Blender Internal
lamp: `energy *= (scale_x * scale_y) ** gamma`.

**What it does now.** `area_watts_label(light, hs, ob=None)` multiplies by
`ui.object_face_scale(ob)`: the lengths of the first two columns of the
object's world matrix, the two numbers the exporter reads -- to the power
one, in both branches (at Gamma 1 that is exact; off Gamma 1 the line
already reads "About N W ... at Gamma 1", and N x sx x sy is what the lamp
gives once Gamma is set to 1; the reviewer's exponent `gamma` is wrong, as
the verifier measured). The panel passes the lamp's own object
(`context.object` when its data is this lamp). With a scale off 1 the line
says so: "Gives 288 W in Blender's watts (object scale x4)". Without an
object (a pinned datablock, the tests' stub): "... at object scale 1".

**Proven.** Real Blender, the verifier's `v3_area_note.py` (Power 9,
Distance 4, Size 0.6), "a lamp in watts at the note's number against the
Blender Internal frame", before -> after:

| object scale | note before | max diff, pixels moved | note after | max diff |
|---|---|---|---|---|
| 1, 1, 1 | 72 W | 0.0 | 72 W | 0.0 |
| 2, 2, 1 | 72 W | 0.718 on 66 % | 288 W (object scale x4) | 0.0 |
| 3, 1, 1 (Rectangle) | 72 W | 0.639 on 66 % | 216 W (object scale x3) | 0.0 |
| 0.5, 0.5, 1 | 72 W | 0.345 on 64 % | 18 W (object scale x0.25) | 0.0 |
| 1.5, 2, 1 (Disk) | 72 W | 0.639 on 66 % | 216 W (object scale x3) | 0.0 |
| 2, 2, 5 | 72 W | 0.718 | 288 W | 0.0 |
| 2, 2, 1 at Gamma 0.5 | About 72 W at Gamma 1 | 0.718 (lamp set to Gamma 1) | About 288 W at Gamma 1 (object scale x4) | 0.0 |

Headless (test_c): at scales (1, 1), (2, 3) and (0.5, 0.5) the lamp in watts
at the note's number is the Blender Internal lamp within 2e-6 of the frame's
peak through the exporter and the CPU road, and the unscaled 54 W the note
used to print is off by 1.34 and 0.21. The two existing pins of the note
('3125 W' in test_r254_falloff, '15.62 W' in test_r254_native) draw without
an object and test with `in`: unchanged.

## 4. Rows a lamp's state leaves unread (panels-4 and the census)

**What the user saw.** Rows drawn live that move nothing, per lamp state:

| state | live and dead at the fork point (census; lamp kinds in brackets) |
|---|---|
| a hemi | Light > Angle, Cast Shadow; Halcyon Light > Shadows menu (in all 42 hemi states but those with a projected image or Normalize off, where Angle is read) |
| a Screen Spotlight | Radius, Cast Shadow, Specular Color, Falloff, Sphere, both Near Attenuation rows, Cone Law, Hotspot, Square, the whole Shadows block (ten rows), Projected Texture with its six sub-rows, Diffuse Only, Only Shadow, Caustics -- and Falloff End moves the frame with no row drawn |
| Only Shadow | Specular Color, Diffuse Only, Volumetric, Beam Occlusion, Lens Flare, Flare Scale, Streaks, Rings, Ghosts [all five kinds]; on a hemi 12 rows more, the whole lamp |
| Ambient Only | every row but Temperature, Color, Power, Exposure, Normalize, Light Style and the checkbox: 15 to 32 rows per kind |
| a projected image | Caustics [Sun, Spot, hemi] |
| Volumetric Lights off | Beam Occlusion [Point, Spot, Area] |
| Diffuse Only | Specular Color [all five] |
| Specular Only | Shadow Colour [Point, Sun, Spot, Area], Ground Color [hemi] |

The review's panels-4 listed the first three (and, per the verifier, three
states that already had a note); the census found the rest. Light Linking on
an Only Shadow lamp looked dead in the census's first scene and is not: with
a caster shadowing the linked object it moves the frame (the two chips of
the final scene; census: live).

**What was wrong.** `ui.light_shadow_method` knew the hemi but not the
Screen Spotlight or the Ambient Only lamp; HALCYON_PT_light_native.draw knew
none of the three; HALCYON_PT_light.draw greyed the flare, beam, caustics,
projection, falloff and cone blocks by their own values only. The Screen
Spotlight reads `light.decay_end` as its depth
(`core/lights.screen_spot_params`: `aext = |Falloff End|`), and the row for
it was drawn only when the falloff law in use happened to draw one.

**What it does now** (HALCYON_PT_light.draw: `ambient`, `screen`,
`shadow_only`; the same three in the Light panel through `light_size_note`
and `light_no_shadow_reason`):
- *A hemi.* Angle greys unless a projected image or Normalize off reads it,
  under "A hemi light casts no shadows: Angle is not read"; Cast Shadow and
  the Shadows menu grey under "A hemi light casts no shadows".
- *A Screen Spotlight.* `light_shadow_method` returns NONE, so the Shadows
  block greys under "A Screen Spotlight casts no shadows"; the falloff block,
  the cone block, the projection block, Caustics, Specular Color, Diffuse
  Only and Only Shadow grey; "Depth (Falloff End)" is drawn live under the
  checkbox with "An ellipse on the screen, lit to this depth: / no falloff,
  cone, shadow, projection or caustics"; the falloff block skips its own
  Falloff End row there, so the property has one row. The Light panel greys
  Radius and Cast Shadow with their reasons; the Angle (the ellipse's size)
  stays live. Only Shadow is not read on a Screen Spotlight
  (docs-dev/r254/flags.md), so its flare and beam rows stay live.
- *Only Shadow.* The Volumetric block and the Lens Flare block grey (a lamp
  that lights no medium: `core/render._medium_lamps`), with Specular Color
  and Diffuse Only, under "Lights nothing: no highlight, beam, shaft or
  flare". **Caustics is left live**: on an Only Shadow Spot Caustics 0 -> 1
  moves 0.020 on 0.9 % of the frame (the web shapes the diffuse the lamp
  takes away inside its shadow), as the verifier measured against the
  review's proposed fix. With nothing left of the lamp -- no shadow to cast
  (a hemi, its Shadows on None, the render without shadows) or no diffuse to
  take away (Specular Only) -- a red row says "Only Shadow, and no shadow /
  no diffuse: this lamp does nothing".
- *Ambient Only.* The pool reads colour x exported Power x the style gain
  (`core/lights.ambient_light_split`) and nothing else: every other row of
  both panels greys. The existing "No direct light, shadow, beam or flare"
  stays under the checkbox; the Light panel adds "Ambient Only: Radius is
  not read" and "An Ambient Only light casts no shadows". With Normalize off
  the Power is multiplied by the lamp's area, so the size dial is live there
  (measured: live).
- *The rest.* Caustics greys under a projected image with "The projected
  image takes the place of Caustics"; Beam Occlusion greys while the render
  draws no beam (the existing "No beam: Volumetric Lights is off ..." row is
  right under it); Specular Color greys under Diffuse Only; the Shadow
  Colour and a hemi's Ground Colour grey under Specular Only with "Specular
  Only: no diffuse, the Shadow / Ground Colour is not read".

**Proven.** Real Blender, the verifier's `v4_rows.py` / `v4b_rows.py` on
this tree: `HEMI: angle active=False 0.0->0.5 (0.0, 0.0)`, `use_shadow
active=False (0.0, 0.0)`, `HEMI Normalize off: angle active=True (0.212,
0.676)`, `HEMI with a slide: Angle active=True (0.514, 0.667)`; `SCREEN SPOT:
shadow_density / shadow / shadow_softness / spot_law / spot_square /
use_shadow active=False (0.0, 0.0)`, `spot_size active=True (0.961, 0.189)`;
`AMBIENT ONLY: shadow_density / decay / flare / negative / use_shadow /
shadow_soft_size active=False (0.0, 0.0)`, `energy active=True (0.243,
0.676)`; `ONLY SHADOW: flare / volumetric / volumetric_occlusion
active=False (0.0, 0.0)`, `caustics active=True (0.0196, 0.009)`; `SUN Only
Shadow: Volumetric active=False (0.0, 0.0)`; `Volumetric Lights OFF:
volumetric_occlusion active=False (0.0, 0.0)`. Every one of these read
`active=True` at the fork point. Headless (test_h): eleven Screen Spotlight
rows, nine Ambient Only rows, four Only Shadow rows bitwise, each beside a
control that moves (the Screen Spotlight's Falloff End 6 -> 12: 0.20; an
Only Shadow lamp's Caustics: 0.90; the Ambient level: 0.24).

## 5. The Shadows menu and Cast Shadow under a veto (census)

**What the user saw.** With the render's Shadow Method on None, its Shadows
switched off, or Ray Shadows off under a traced render, the lamp's Shadows
menu and the Light panel's Cast Shadow are live and decide nothing; with the
menu on None, Cast Shadow; with Cast Shadow off, the menu.

**What it does now.** `ui.light_shadow_veto` (the render's Shadows off, an
Ambient Only lamp, a hemi, a Screen Spotlight) and
`ui.light_no_shadow_reason` (those, then the menu's None, the render's
None, Cast Shadow off, Ray Shadows off for a lamp that would trace). The
menu greys while no item of it would change what the lamp casts; Cast Shadow
greys while the lamp would cast nothing with the box ticked
(`light_shadow_method(..., cast=True)`). Each keeps live in the one state
where it is the way back: the menu on None, the box off. The existing notes
are the texts they were ("Shadows are switched off for the render", "A hemi
light casts no shadows", the override note with the Per Light button, the
red "Ray Shadows is off: this light casts nothing"); the Light panel prints
the reason under Cast Shadow.

**Proven.** Census: `none`, `shadows_off`, `ray|rayshadows_off`: Cast Shadow
and the Shadows menu active with no effect on all five kinds at the fork
point, greyed after; `map|own=NONE`, `perlight|own=NONE`: Cast Shadow;
`cast_shadow_off`: the menu. test_e draws each.

## 6. A lamp the Light Limit left unlit says nothing (census)

**What the user saw.** Two lamps and Light Limit 1: on the lamp the last
render dropped nearly every row moves no pixel (21 to 37 rows of the two
panels, by lamp kind). Render > Lighting names the lamp; its own panel says
nothing.

**What it does now.** `ui.light_limit_note`: a red two-line row at the top
of both panels -- "Last render: this lamp was NOT LIT / The Light Limit of N
left it out (Render > Lighting)" -- under the conditions the Lighting panel
draws its own report: `core/lights.LAST_LIMIT_REPORT` names this lamp's
object, the limit and the mode are still that render's, and a report that
carries a `scene` stamp is this scene's (see Merge notes). The rows are
**not** greyed: under Brightest the lamp's own Power, falloff and place
decide whether the limit keeps it (in the census the dropped Spot came back
when its Falloff was changed, and the dropped Area lamp when its Power Units
were).

**Proven.** Census `limit_dropped`, after: the two red lines are drawn by
the editor in both panels for all five kinds, with the report
`{'unlit': ['Lamp'], 'total': 2, 'max_lights': 1, 'mode': 'BRIGHTEST'}`.
test_f: the lamp in the report, a lamp not in it, a changed limit, a pinned
datablock, a report stamped for another scene, an empty report.

## 7. The dead halves of pairs (census)

| row | dead while | now |
|---|---|---|
| Near Attenuation Start | End is 0 (the fade-in exists while End is above Start): every Point and Spot at its defaults | greyed; live once End is above 0 |
| Distance, Lin/Quad Sliders law | both sliders are 0 and Sphere is off (each is a factor only while above zero) | greyed, "Both sliders are 0: no falloff, Distance is not read" |
| Normalize, a Sun | Angle is 0 (`export.bke_light_area` returns 1: no disc) | greyed, "Angle is 0: Normalize has no disc to divide by" |

Near Attenuation Start is the one row that greys at the factory state. A
greyed row is still editable in Blender: the dial can be set before End.

**Proven.** Census (fork point: active, no effect; after: greyed, no
effect) and test_b2 / test_h: Start 0 -> 3 at End 0 bitwise, at End 6 moves;
Distance 5 -> 60 with both sliders 0 bitwise, with Lin 0.5 moves; a Sun of
Angle 0, Normalize on -> off bitwise, at Angle 0.3 moves.

## 8. The tooltips (panels-5 and the truths)

Every tooltip and note the round touched was read against the code and the
census. What was no longer true, or sent the user to the wrong place:

| property | was | is | measured |
|---|---|---|---|
| Render > Lighting > Light Falloff Default | "... which its Light panel then shows" | "... which its Halcyon Light panel then shows" | for a Point or a Spot the panel titled Light draws no falloff row under any law; Halcyon Light draws them all (the verifier's probe; in the census every falloff row of those lamps is Halcyon Light's) |
| Shadow Method | "depth maps rendered from each light (soft, fast, the period standard), traced rays (exact; a light's size softens them)" | "(the period standard: cheap per pixel once a map is baked, soft shadows included, but a light's map is baked again whenever the light or a caster moves), traced rays (exact, nothing to bake; the ray tree is rebuilt when a mesh changes) ... A light's size softens mapped and traced shadows alike while Samples is above 1" | the timing tables below; size: section 1 |
| Shadow Map Size | "... large maps sharpen contact edges. Lights can override individually" | adds "On a heavy mesh the time to bake a map follows the triangle count more than this size" | the timing table below |
| Shadow Bias (render and lamp) | no word of Map Depth | "A Midpoint map (Map Depth) needs none and does not read it" | section 2 |
| lamp Softness | "... The penumbra itself comes from the lamp's size" | adds "Like the size it needs Samples above 1: one Sample is a hard edge" | section 1 |
| lamp Samples | "... whatever the light's size" | adds "A traced shadow reads it from a sized light only: at size 0 there is one ray" | section 2 |
| lamp Shadows menu items | None, Shadow Map and Ray Traced had empty tooltips | each says when it is read (None always; the other two under Per Light; Ray Traced while Ray Shadows is on) | census `perlight` and `none` states |
| Beam Occlusion | no word of the render's switch | adds "Read while the beam is drawn: Render > Lighting > Volumetric Lights on" | census `beam / off`: no effect |
| Screen Spotlight | "No shadows, no cone; it still counts as one of Max Lights" | "that Falloff End is drawn under this box while it is on. No shadows, no cone, no falloff law, projected image or caustics; it still takes a slot under the Light Limit" | section 4; the panel's label is Light Limit |
| Power Units | no word of object scale | adds "As in 2.79 the object's scale in X and Y multiplies such a lamp's brightness; in watts a scaled lamp is a larger face of the same Power" | section 3 |
| Light Limit | "a render names them in its report" | adds "and a lamp it left out says so at the top of its own panels" | section 6 |

Read and left as they are, because they are true as measured here: the
render's Softness ("It needs Samples above 1": census `map|samples1`, no
effect) and Samples (the map-gpu wording), the lamp's Density ("mapped,
traced or planar": live in the `planar` states), Hotspot, Volumetric,
Caustics ("A real cookie image on the lamp takes priority": census), Ambient
Only, Only Shadow, Light Limit Mode, the Volumetric Lights group.
`docs-dev/r254/map-soft.md` quoted the render Samples tooltip in the form
the map-gpu package has since reworded: the write-up now says so (the
tooltip is right and is not touched).

**Shadow Maps against Ray Traced, as the two tooltips now put it**
(`tm_tooltip.py`: CPU road, 480x360, one lamp, six spheres on a floor at 24
and at 192 segments, the two methods alternating per row, best of the
repeats; the machine was shared at load 16 to 20, so read the ratios):

| Point lamp, Map Size 1024 | 3,458 triangles: maps (bake) / traced | 221,186 triangles: maps (bake) / traced |
|---|---|---|
| cold frame | 1.26 s (0.40) / 1.42 s | 3.65 s (1.92) / 6.66 s |
| the same frame again | 0.67 s (0.00) / 1.19 s | 0.67 s (0.03) / 1.41 s |
| the lamp moved | 1.04 s (0.43) / 1.18 s | 2.35 s (1.74) / 1.42 s |
| a mesh moved | 0.97 s (0.12) / 1.43 s | 3.19 s (0.90) / 6.83 s |
| the bake alone at Map Size 256 / 1024 / 2048 | 0.10 / 0.34 / 1.18 s | 1.26 / 2.03 / 2.97 s |

A Sun: warm 0.75 against 1.23 s; the lamp moved 1.64 (0.98) against 1.27 s
on the heavy mesh; a mesh moved 2.30 against 6.52 s; the bake alone 0.02 /
0.08 / 0.30 s on the light mesh and 0.79 / 0.99 / 1.32 s on the heavy one.
A sized lamp's warm frame (`tm_soft.py`: Radius 0.3, a Sun's Angle 0.05,
Map Size 1024, best of 3 alternating, load 12):

| warm frame, maps / traced | 3,458 triangles | 221,186 triangles |
|---|---|---|
| Point, Samples 4 | 0.56 / 1.98 s | 0.76 / 2.89 s |
| Point, Samples 16 | 0.90 / 7.42 s | 0.99 / 10.00 s |
| Sun, Samples 4 | 0.35 / 1.23 s | 0.38 / 1.58 s |
| Sun, Samples 16 | 0.39 / 4.66 s | 0.37 / 6.19 s |

So: once baked a mapped frame is the cheaper one -- roughly half the traced
frame with hard shadows (0.48 to 0.61 of it), a quarter of it with a sized
lamp at Samples 4 (0.24 to 0.28) and about a tenth at Samples 16 (0.06 to
0.12); a moved
lamp bakes again and on a heavy mesh that frame is slower than the traced
one, which has nothing to redo; a moved mesh rebuilds the ray tree and is as
slow as a cold traced frame; and sixty-four times the texels cost 12 times
the bake on the light mesh and 2.4 times on the heavy one, where 64 times
the triangles cost 12 times at Map Size 256. This is the bake-speed
write-up's picture on a different scene, and what the tooltips say instead
of "soft, fast". (The reporter's "shadow map is slower than ray traced" is
the moved-lamp row, and the GPU device, which this probe does not run.)

## The census

**Method.** Real Blender 5.2.2 with its UI, under xvfb (`run_ui.sh`,
`census.py`): the Properties editor on the lamp's Data tab. The two panels'
`draw` are wrapped so that the layout Blender itself hands them goes through
a recording proxy (`pl.LP`), which forwards every call to the real UILayout
and keeps, per row, the `active` flag the row is drawn with -- its own
layout's and every layout's above it, which is how Blender greys a button.
Every state below was recorded from the editor's own redraw (0 of 224 fell
back to a direct call). Then each property row's value is changed alone
(one to five candidate values; an enum's other items), F12 is pressed on the
CPU device, and the frame is compared with the state's base frame; the
value is put back and after the last row the base frame is rendered again
(it came back bitwise in all 448 state runs). The frame is the delivered
8-bit frame, 128x96: "no effect" means no pixel moved by one step with any
candidate. The scene (`pl.build`): a glossy floor, a glossy box and ball
that cast, two chips that shadow the box's top (so a lamp linked away from
the box shows on it), a weak fill sun without shadow (so a Negative or an
Only Shadow lamp has light to take away), the lamp inside the camera's frame
(flare, beam; the sun 9 degrees above the horizon ahead), Shaft Threshold
0.05 (so that Light Shafts have pixels to smear in every state), the lamp's
Power calibrated to a 99th percentile near 0.8.

**States** (per lamp kind: Point 45, Sun 41, Spot 52, Area 44, and a Sun
with Hemisphere ticked 42; 224 in all): Shadow Method Maps / Ray Traced / None /
Planar / Per Light with the lamp's own Map, Ray Traced, None, Planar; the
lamp's menu overridden, and on None; Samples 4, the render's 1, the lamp's
own 1; size 0 under Maps and under Ray Traced; a Midpoint map; Ray Shadows
off; the Shadows master off; Cast Shadow off; Ambient Only (and with
Normalize off); Only Shadow (and with a beam and a flare dialled in);
Negative (and with a beam); the beam with Volumetric Lights on and off; a
flare; a projected image (and with a beam, and at one Sample); Normalize off
(and at one Sample); the Light Limit dropping the lamp; Diffuse Only;
Specular Only; Temperature; a Light Style; Light Linking; Caustics; three
falloff laws, Sphere, Near Attenuation; a Screen Spotlight (and with a
projected image), three cone laws, a Hotspot; Blender Internal power units
(and with the object scaled 2 x 3), watts scaled, a Rectangle; a hemi with a
projected image.

**Totals** (a row test is one row of one panel in one state; "active, no effect" excludes Show Cone):

| | before | after |
|---|---|---|
| states | 224 | 224 |
| row tests | 10684 | 10685 |
| active | 6740 | 6073 |
| greyed | 3943 | 4612 |
| no row | 1 | 0 |
| notes | 241 | 483 |
| active, no effect | 846 | 177 |
| greyed, moves pixels | 0 | 0 |
| no row, moves pixels | 1 | 0 |
| Show Cone (viewport overlay) | 52 | 52 |
| restore differs | 0 | 0 |
| not drawn by the editor | 0 | 0 |

**Every row whose drawing changed, or that is flagged in either tree** (states as named in `census.py`, with ` / ` where it writes `|`; lamp kinds in brackets; "none" = no pixel moved with any candidate value, "moves" = at least one did). Every row test of both trees, with the size of each effect, is in `<scratch>/wt/panels/bl/out/census.csv` (21,369 lines):

| state | rows (lamp kinds) | before: drawn, effect | after: drawn, effect |
|---|---|---|---|
| (in nearly every state) | Near Attenuation Start (POINT, 44 of its 45 states); Near Attenuation Start (SPOT, 51 of its 52 states); Angle (HEMI, 35 of its 42 states); Cast Shadow, Shadows (menu) (HEMI, 42 of its 42 states) | active, none | greyed, none |
| map / samples1 | Radius (POINT SPOT); Softness (POINT SUN SPOT AREA); Angle (SUN) | active, none | greyed, none |
| map / own_samples1 | Radius (POINT SPOT); Softness (POINT SUN SPOT AREA); Angle (SUN) | active, none | greyed, none |
| map / midpoint | Bias (POINT SUN SPOT AREA) | active, none | greyed, none |
| ray / samples1 | Radius (POINT SPOT); Angle (SUN) | active, none | greyed, none |
| ray / own_samples1 | Radius (POINT SPOT); Angle (SUN) | active, none | greyed, none |
| ray / size0 | Samples (POINT SUN SPOT AREA); Normalize (SUN HEMI) | active, none | greyed, none |
| ray / rayshadows_off | Radius (POINT SPOT); Cast Shadow, Shadows (menu) (POINT SUN SPOT AREA); Angle (SUN) | active, none | greyed, none |
| none | Radius (POINT SPOT); Cast Shadow, Shadows (menu) (POINT SUN SPOT AREA); Angle (SUN) | active, none | greyed, none |
| planar | Radius (POINT SPOT); Angle (SUN) | active, none | greyed, none |
| perlight / own=NONE | Radius (POINT SPOT); Cast Shadow (POINT SUN SPOT AREA); Angle (SUN) | active, none | greyed, none |
| perlight / own=PLANAR | Radius (POINT SPOT); Angle (SUN) | active, none | greyed, none |
| map / own=NONE | Radius (POINT SPOT); Cast Shadow (POINT SUN SPOT AREA); Angle (SUN) | active, none | greyed, none |
| shadows_off | Radius (POINT SPOT); Cast Shadow, Shadows (menu) (POINT SUN SPOT AREA); Angle (SUN) | active, none | greyed, none |
| cast_shadow_off | Radius (POINT SPOT); Shadows (menu) (POINT SUN SPOT AREA); Angle (SUN) | active, none | greyed, none |
| ambient_only | Radius, Falloff, Sphere, Near Attenuation End, Shadow Clip Start, Shadow Clip End (POINT SPOT); Cast Shadow, Shadows (menu), Map Size, Bias, Map Depth, Softness, Samples, Density, Shadow Colour (POINT SUN SPOT AREA); Specular Color, Projected Texture, Diffuse Only, Specular Only, Negative, Only Shadow, Volumetric, Lens Flare, Light Linking (POINT SUN SPOT AREA HEMI); Angle (SUN); Hemisphere (SUN HEMI); Caustics (SUN SPOT HEMI); Angle (cone), Blend, Cone Law, Hotspot, Square, Screen Spotlight (SPOT); Power Units, Shape, Size, Gamma (AREA); Ground Color (HEMI) | active, none | greyed, none |
| only_shadow | Specular Color, Diffuse Only, Volumetric, Lens Flare (POINT SUN SPOT AREA HEMI) | active, none | greyed, none |
| only_shadow / beam+flare | Specular Color, Diffuse Only, Volumetric, Lens Flare, Flare Scale, Streaks, Rings, Ghosts (POINT SUN SPOT AREA HEMI); Beam Occlusion (POINT SPOT AREA) | active, none | greyed, none |
| beam / off | Beam Occlusion (POINT SPOT AREA) | active, none | greyed, none |
| cookie / samples1 | Softness (POINT SUN SPOT AREA); Caustics (SUN SPOT HEMI) | active, none | greyed, none |
| normalize_off / samples1 | Softness (POINT SUN SPOT AREA) | active, none | greyed, none |
| ambient_only / normalize_off | Cast Shadow, Shadows (menu), Map Size, Bias, Map Depth, Softness, Samples, Density, Shadow Colour (POINT SUN SPOT AREA); Specular Color, Projected Texture, Diffuse Only, Specular Only, Negative, Only Shadow, Volumetric, Lens Flare, Light Linking (POINT SUN SPOT AREA HEMI); Falloff, Sphere, Near Attenuation End, Shadow Clip Start, Shadow Clip End (POINT SPOT); Hemisphere (SUN HEMI); Caustics (SUN SPOT HEMI); Angle (cone), Blend, Cone Law, Hotspot, Square, Screen Spotlight (SPOT); Power Units, Gamma (AREA); Ground Color (HEMI) | active, none | greyed, none |
| limit_dropped | Temperature, Color, Power, Exposure, Normalize, Specular Color, Light Style, Projected Texture, Diffuse Only, Specular Only, Negative, Only Shadow, Volumetric, Lens Flare, Light Linking (POINT SUN SPOT AREA HEMI); Radius, Sphere, Near Attenuation End, Shadow Clip Start, Shadow Clip End (POINT SPOT); Cast Shadow, Shadows (menu), Map Size, Bias, Map Depth, Softness, Samples, Density, Shadow Colour (POINT SUN SPOT AREA); Falloff (POINT); Angle (SUN); Hemisphere (SUN HEMI); Caustics (SUN SPOT HEMI); Angle (cone), Blend, Cone Law, Hotspot, Square, Screen Spotlight (SPOT); Shape, Size, Gamma (AREA); Ground Color (HEMI) | active, none | active, none |
| diffuse_only | Specular Color (POINT SUN SPOT AREA HEMI) | active, none | greyed, none |
| specular_only | Bias, Light Linking (POINT SUN SPOT AREA); Angle, Cast Shadow, Shadows (menu), Map Depth, Softness, Samples, Density (SUN) | active, none | active, none |
| specular_only | Shadow Colour (POINT SUN SPOT AREA); Ground Color (HEMI) | active, none | greyed, none |
| falloff=BI_SLIDERS | Distance / Falloff End (POINT SPOT) | active, none | greyed, none |
| map / size0 | Normalize (SUN HEMI) | active, none | greyed, none |
| cookie | Caustics (SUN SPOT HEMI) | active, none | greyed, none |
| cookie / beam | Caustics (SUN SPOT HEMI) | active, none | greyed, none |
| screen_spot | Radius, Cast Shadow, Specular Color, Falloff, Sphere, Near Attenuation End, Cone Law, Hotspot, Square, Shadows (menu), Map Size, Bias, Map Depth, Shadow Clip Start, Shadow Clip End, Softness, Samples, Density, Shadow Colour, Projected Texture, Diffuse Only, Only Shadow, Caustics (SPOT) | active, none | greyed, none |
| screen_spot | Distance / Falloff End (SPOT) | no row, moves | active, moves |
| screen_spot / cookie | Radius, Cast Shadow, Specular Color, Falloff, Sphere, Near Attenuation End, Cone Law, Hotspot, Square, Shadows (menu), Map Size, Bias, Map Depth, Shadow Clip Start, Shadow Clip End, Softness, Samples, Density, Shadow Colour, Projected Texture, Projection Strength, Extension, Interpolation, Projection Offset, Projection Tiling, Projection Angle, Diffuse Only, Only Shadow, Caustics (SPOT) | active, none | greyed, none |
| screen_spot / cookie | Distance / Falloff End (SPOT) | no row, - | active, moves |
| only_shadow | Temperature, Color, Power, Exposure, Normalize, Light Style, Projected Texture, Specular Only, Negative, Ground Color, Caustics, Light Linking (HEMI) | active, none | active, none |
| only_shadow / beam+flare | Temperature, Color, Power, Exposure, Normalize, Light Style, Projected Texture, Specular Only, Negative, Ground Color, Caustics, Light Linking (HEMI) | active, none | active, none |
| hemi / cookie | Caustics (HEMI) | active, none | greyed, none |


**What is still flagged after, and why.**

| state | rows still drawn active with no effect | why they are not greyed |
|---|---|---|
| limit_dropped (all five kinds; 138 row tests: Point 30, Sun 27, Spot 36, Area 27, hemi 18) | every row but the ones that brought the lamp back in the census (Ambient Only on every kind, Falloff on the Spot, Power Units on the Area lamp) | the lamp is out, and both panels say so in red at the top ("Last render: this lamp was NOT LIT"). Its rows stay live because they decide whether the limit keeps it |
| only_shadow and only_shadow / beam+flare on a hemi (24 row tests) | Temperature, Color, Power, Exposure, Normalize, Light Style, Projected Texture, Specular Only, Negative, Ground Color, Caustics, Light Linking | a hemi casts no shadow, so nothing is left of an Only Shadow hemi: the panel says so in red ("Only Shadow, and no shadow: this lamp does nothing"; test_h holds the frame against the frame without the lamp) |
| specular_only (15 row tests) | Bias and Light Linking (Point, Sun, Spot, Area); on the Sun also Angle, Cast Shadow, the Shadows menu, Map Depth, Softness, Samples, Density | the census scene cannot show them: a Specular Only lamp's highlight crosses no shadow edge there (the low Sun's lies beyond every shadow) and misses the linked box. They are read -- the specular term is multiplied by the shadow and gated by the link -- and test_h shows it on a scene where the highlight meets a shadow: the shadow itself, the Bias and the link each move the frame |


**Not flagged, by declaration.** Light > Show Cone is Blender's own viewport
overlay switch: no render reads it, in any state (52 of the "active, no
effect" tests of each tree; counted apart).

## Which pictures change

None. `git diff 31aa3f1 --stat -- core gpu export.py engine.py preview.py
light_units.py compat.py presets` is empty. The six neighbouring modules
(below) are green on this tree, bitwise pins included.

## Pins changed

| test | old assertion | new assertion | why |
|---|---|---|---|
| `tests/test_r254_ray_road.py` test_j_panels_follow_the_method_that_runs  /  `check('...and not on a mapped lamp', not any('Samples is 1' in s for s in labels))` under render Shadow Maps, Samples 1  /  `check('...and on a mapped lamp too, where one Sample is as hard', any('Samples is 1' in s and 'mapped' in s for s in labels))` | the pin was written before one Sample became the hard lookup for mapped lamps: it held the note's absence, which is finding panels-1 |

No other existing assertion changed. test_r254_native's
`('use_shadow', 'Cast Shadow', True)` and its row orders, test_r254_falloff's
'3125 W' and its "a dial is drawn exactly when the law reads it" table,
test_r254_flags' and test_r254_spot_beam's note texts hold as written.

## Tests

`tests/test_r254_panels.py`, 204 checks, 14 s. On the fork point 72 of them
fail and two test functions stop at a helper that does not exist there (74
failures reported); the 119 that pass there are the frame pairs of test_h
(the renderer's behaviour, which this package does not change), the eight
neutrality digests and the controls. `python -m halcyon.tests.test_r254_panels`.

- (a) `test_a_one_sample_says_so_under_shadow_maps_too`: the mapped note,
  Softness, the size dial with its reason, a Sun's Angle, the traced note
  unchanged, the Area wording, a projected image and Normalize off keeping
  the dial live, the two presets, `light_samples` against
  `LI.shadow_sample_count`.
- (b) `test_b_samples_at_size_zero_and_bias_under_midpoint`,
  `test_b2_dead_halves_of_pairs`.
- (c) `test_c_area_watts_follow_the_object_scale`: the label at five scales
  and off Gamma 1, drawn for the lamp's object and never for another, and
  the number held against the exporter and the CPU road.
- (d) `test_d_rows_grey_where_the_lamp_does_not_read_them`: a hemi, a
  Screen Spotlight (21 rows greyed, 8 live, one Falloff End row), Only
  Shadow (Caustics live), Ambient Only for four kinds (every live row is
  one the pool reads), a projected image over Caustics, Beam Occlusion,
  Specular Color.
- (e) `test_e_shadow_menu_and_cast_shadow_grey_under_a_veto`, and
  `light_shadow_method` against `LI.casts_shadow` / `LI.is_ambient_lamp` on
  exported lamps.
- (f) `test_f_a_lamp_the_light_limit_left_out_says_so`.
- (g) `test_g_tooltips_say_what_the_code_does`: each rewritten tooltip, 40+
  characters, the enum items 12+, defaults unchanged.
- (h) `test_h_what_the_panel_greys_moves_no_pixel`: 58 frame pairs through
  `export.export_light` and the CPU road -- a dial the panel greys leaves
  the frame the same array, the same dial where it is drawn live moves it
  -- the GLSL twin for six mapped pairs, and three lamps that "do nothing"
  held against the frame without them.
- (i) `test_i_neutral_where_nothing_was_wrong`: eight states (the four
  kinds at the factory state, no scene, a sized traced Spot, Per Light with
  a traced lamp, an unscaled Blender Internal Area lamp) draw the rows of
  the fork point -- sha256 of kind, property, text, active, alert, in order,
  taken on 31aa3f1 -- with Near Attenuation Start set aside and checked on
  its own.

Run on the branch head, whole modules: test_r254_panels (13 s),
test_r253_light_options (26 s), test_r254_native (36 s), test_r254_falloff
(16 s), test_r254_flags (47 s), test_r254_spot_beam (29 s),
test_r254_ray_road (56 s), test_r254_integration (5 s), test_r254_map_soft
(60 s), test_r254_map_gpu (88 s): all green, 0 failing checks. The global
tooltip checks (test_render test_every_setting_has_a_detailed_tooltip,
test_tooltips_everywhere, test_shader_node_tooltips; test_r254_map_gpu
test_i, test_r254_map_soft test_n) pass. The full suite was not run (the
integrator's).

## Limits, and what was not done

- **The census is one scene per state.** "No effect" is "no 8-bit step in
  this scene with these candidate values". Where a row is drawn active and
  the census says no effect, the row is listed above with the reason; where
  the census scene could not show an effect the row plainly has, a headless
  control pair in test_h shows it (the shadow of a Specular Only lamp).
- **Specular Only.** The Shadow Colour and the Ground Colour grey. Bias and
  Light Linking on a Specular Only lamp are still listed by the census: the
  highlight does not cross a shadow edge or the linked box in that scene.
  They are read (the specular term is multiplied by the shadow and gated by
  the link in `core/render`), so they are left live.
- **The render's own Shadows panel** (HALCYON_PT_shadows, not this
  package's): its Softness row is live at the render's Samples 1, where it
  moves no pixel unless a lamp's own Samples lifts it; its Bias row is live
  under Map Depth Midpoint. Both tooltips now say so; the rows do not grey.
- **The Light Limit note reads the last F12's report.** It carries that
  report's staleness (finding panels-2, another package): see Merge notes.
- **Blender's own tooltips.** Radius is Blender's `shadow_soft_size`, whose
  RNA text reads "Light size for ray shadow sampling (Raytraced shadows)";
  under Halcyon it shapes mapped shadows and a projected image too. The
  text is Blender's and cannot be changed from the add-on; the row's note
  says what reads it.
- **Roads.** The frames behind the census are CPU-device F12. The GLSL twin
  was run for the mapped rules only; the traced, beam, flare and Screen
  Spotlight rules rest on the CPU road and on the round's own two-road
  tests of those features. The rendered viewport was not driven.

## Files

- `ui.py`: `light_shadow_method` (the Screen Spotlight, the Ambient Only
  lamp, `cast`), `light_shadow_veto`, `light_samples`, `light_map_depth`,
  `light_has_size` (a Rectangle's second side), `light_size_dial`,
  `light_no_shadow_reason`, `light_size_note`, `light_limit_note`,
  `object_face_scale`, `area_watts_label(light, hs, ob=None)`,
  `HALCYON_PT_light_native.draw`, `HALCYON_PT_light.draw`.
- `properties.py`: DESCRIPTIONS `light_falloff_default`, `shadow_default`,
  `shadow_map_size`, `shadow_bias`, `max_lights`; HalcyonLightSettings
  `shadow` (three item tooltips), `shadow_bias`, `screen_spot`,
  `area_power`, `volumetric_occlusion`; GROUP_DOCS `shadow_softness`,
  `shadow_samples`. No property added, removed, renamed or re-ranged.
- `tests/test_r254_panels.py` (new), `tests/test_r254_ray_road.py` (one
  pin), `docs-dev/r254/panels.md`, `docs-dev/r254/map-soft.md` (the quoted
  Samples tooltip).

## Merge notes

- `tests/run_all.py`: add `test_r254_panels`.
- **The Light Limit note and panels-2.** `ui.light_limit_note` reads
  `core/lights.LAST_LIMIT_REPORT` exactly as HALCYON_PT_lighting does, and
  already honours the stamp the panels-2 fix adds: a report whose `'scene'`
  entry is not this scene's `session_uid` (or name) draws no note; an
  unstamped report draws as before. On this branch alone nothing stamps the
  report, so the note has the Lighting panel's own staleness, narrowed by
  the lookup of the lamp's object name. If the other package stamps under
  another key or shape, `light_limit_note` is the one place to follow it
  (test_f's last block pins the `'scene'` form).
- **ui.py.** This package edits nothing above `light_shadow_method` and
  nothing in HALCYON_PT_lighting, HALCYON_PT_spot_cones or
  HALCYON_PT_shadows. `area_watts_label` gained an optional third argument;
  its two callers' pins are unchanged.
- **The sheet for the user**: `<scratch>/wt/panels/out/panels_before_after.png`
  (ten states, the Light tab before -- the review's frozen f4e373e -- and
  after, from the real UI).
