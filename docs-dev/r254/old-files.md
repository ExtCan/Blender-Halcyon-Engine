# R254 -- old-files (a file made before the round renders the frame it rendered)

Findings NEUT-1, NEUT-2, NEUT-3, NEUT-4, NEUT-5 (lens neutrality) and L1
(lens code-gpu-export) of the second review, plus one defect of the same
family found on the way (7). The package was built, checked by an
independent engineer, and then REPAIRED: the checker proved seven
defects (D1 to D7), every one reproduced on the merged package before
anything was changed. This write-up describes the package as it stands
after the repair; "Repair" paragraphs say what moved and why.

The repair was finished in a last round on top of claude-cloud 2eeb421
(the panels, lights-core and area-contour packages merged since; the
merge had no conflict): every defect was decided from the code and
re-run with the checker's own repro through the merged tree (the table
"The seven defects" below), the Point lamp's residue was traced to its
cause (D6), and one more clamp of the same family as D3 was found and
made to speak, with the two animated dials that were silent limits (8).

Two units moved in R254: an Area lamp's Power (native) and the visible
beam (spot-beam), and with the beam the rule that a lamp with a beam
throws no Light Shafts. `light_units.py` is what keeps an older file on
the units it was lit with. It covered File > Open; the reviewers found
the doors it did not cover. They are closed by ONE state machine,
described in the module's docstring, with four stored facts:

- **the stamp** `scene.halcyon.light_units_version`: this scene has been
  sorted (as before);
- **a lamp's stored `area_power`**: its units have been decided (as
  before);
- **the mark** `scene.halcyon.beam_lamp_shafts` (the one new property):
  this scene's Beam Density was rescaled from the old unit. Its VALUE is
  a render setting (`RenderSettings.beam_lamp_shafts`: the lamps with a
  beam go on throwing their Light Shafts); that it is STORED at all, on
  or off, is what the sort reads (`light_units.beams_kept`);
- **the note**, a custom property on the lamp, `halcyon_beam_divided`:
  this Area lamp's Volumetric was divided for the kept beam -- the pair
  (the value the dial was left with, the value it held). Its Light
  Shafts read the held value (`light_units.shaft_strength` ->
  `Light.shaft_strength` -> `core/render.shaft_sources`).

Every door sorts exactly the scenes and lamps that came in through it,
once: load, link (every load and every import), append, the add-on
enabled over an open file, undo / redo after that, and save. A scene is
judged by the lamps IT shows.

Evidence is real Blender 5.2.2 in background mode (CPU F12 through the
real add-on, float frames; "codes" are 8-bit levels, "px" are pixels
more than 2 codes off) on files BUILT BY THE OLD TREE 87489e1, opened
through: the old tree (control), the fork point (claude-cloud f959f6d;
its `light_units.py` is byte-identical to the f4e373e the review read,
and the frames of the two agree on every file below), the package as it
was merged before the repair, and this tree. The UI doors (undo / redo,
copy and paste, the rendered viewport) ran under xvfb. The machine was
shared and busy throughout (load 5 to 9).

**The last pass.** After the merge with claude-cloud 2eeb421 every door
was run ONCE more through the merged tree on the files that existed
(`pass.sh`: `eng/prove_all.sh` for the first engineer's files, the
checker's opens with and without shadows, save + reopen, the appends,
the links, D1, D2, D4, D5, the late enable with undo / redo / undo /
save under xvfb): 87 frames re-rendered, every one byte-identical to
the frame the repair rendered before the merge (`logs/fin_md5_*.txt`),
so every number below stands for the merged tree. Branch claude-cloud
as it stands without this package (2eeb421) renders the "fork tree"
column bitwise as f959f6d did (checked on the Area-beam, the
Volumetric-near-1, the short-Distance and the Point file). Not re-run
in that pass, and standing as the repair measured them before the
merge: the new-file matrix in real Blender, the headless 66-case
matrix, copy and paste, the link undo, the rendered viewport, the two
other xvfb sessions of the checker (`latenew`, `reen`), the timings.
(The first engineer's new-file check is part of `prove_all.sh` and was
re-run: built by this tree and by the fork tree, opened by the other,
bitwise in every direction, no line printed.) The pass ran at commit
b51e3a1; the one code commit after it adds the console lines about
animated dials (8) and touches no file without keys: mixed, areasmall,
three and shotc were opened once more through the final code, six
frames byte-identical to the pass's, no new line
(`logs/fin_final_spot.log`).

## The seven defects

| | what the checker proved | now | proof on the merged tree |
|---|---|---|---|
| D1 (medium) | Append of an older Scene whose beam lamp sits in a collection the scene only instances: Beam Density 1, 255 codes on 4139 of 12288 px, permanent after a save | fixed: a scene's lamps are asked of the file's user map (4, Repair) | `mb_append.py new SCENE f/inst.blend`: `Scene.001 stamp=1 dens=631.655 mark=stored:True`, frame bitwise the old tree's, also saved + reopened |
| D2 (medium) | every Area lamp of a kept scene had its shafts multiplied by 2 Distance^2, also a lamp added after the sort (x4 in watts: 191 codes on 4053 px; x1250 on Blender Internal units: 255 codes) | fixed: the lamp carries a note, only a noted lamp is given back what it held (1, Repair) | `mb_newlamp.py new`: both frames bitwise the fork tree's |
| D3 (medium) | an Area beam at a short Distance: the quotient 6 cut at the slider's hard maximum 4 (153 codes on 867 px with Shadows off) | fixed: the slider runs to 4 and stores up to 1e6; a quotient that is still cut is said on the console (1, Repair) | `areasmall.blend`: `Near[AREA] vol=6`, bitwise with Shadows off, 6 codes on 49 px with them (the lamp's shadow) |
| D4 (low) | a scene that never drew a beam rescaled because another scene of its file drew one (`rescaled ... in A, C`; its first beam 69.8% white) | fixed: each scene by the lamps it shows (3, Repair) | `mb_cbeam.py`: `rescaled ... in A`, scene C `dens=1 mark=unset`, first beam 0.0% white |
| D5 (low) | after disable, File > Open of another older file, enable: the beam line swallowed | fixed: lines are remembered per datablock (5, Repair) | `mb_said.py`: both lines for file B |
| D6 (low) | the write-up and the changelog said "bitwise for Spot and Point lamps"; a Point beam file is 93 codes off | not this package's picture: it is spot-beam 6, the glow's sampling law, declared there. The claim is withdrawn and the number stated (below, "A Point lamp's glow") | `mb_point_oldglow.py`: with the old tree's `point_glow` swapped in memory and nothing else touched, the file is BITWISE the old frame |
| D7 (note) | "the worker pool and the viewport read the same function" was a string search that could not fail | fixed: `test_c2` renders a kept scene through the pool and compares the frame and the sources | fails on the package before the repair (`[1.0, 0.5, 3.0, 0.4, 625.0]`) |

## The older files, frame by frame

The first engineer's files (160x120, 19200 px), every row re-run
through this tree (`eng/prove_all.sh`):

| older file | fork tree | this tree | saved + reopened |
|---|---|---|---|
| Spot, Volumetric 0.004 | 2 codes, 0 px | bitwise | bitwise |
| Spot, Volumetric 0.02 | 38 codes, 385 px | bitwise | bitwise |
| Spot, Volumetric 1, Beam Density trimmed to 0.02 | 255 codes, 2338 px, mean 0.14373 -> 0.12697 | bitwise | bitwise |
| Area beam (Volumetric 3, Density 8, Distance 10) | 255 codes, 1040 px, mean 0.06030 -> 0.03661 | 4 codes, 22 px; bitwise with Shadows off | bitwise |
| Sun's shafts only, Volumetric Lights on | frame bitwise, but Density -> 631.655 and a console line | bitwise, Density 1, no line | bitwise |
| shot file, Spot LINKED | 255 codes, 7577 px, mean 0.12759 -> 0.01856 | bitwise | bitwise |
| shot file, Area lamp LINKED | 255 codes, 2022 px, mean 0.06030 -> 0.02694 | 4 codes, 22 px; bitwise with Shadows off | bitwise |

The checker's files (128x96, 12288 px; `cmp_table.py`):

| older file | fork tree | package before the repair | this tree | Shadows off, this tree |
|---|---|---|---|---|
| mixed (Spot 0.6, Area 2.5 at Distance 7, Sun; Density 0.05) | 255 codes, 4234 px, mean 0.29390 -> 0.20188 | 5 codes, 17 px | 5 codes, 17 px | bitwise |
| area25 (Area 4 at the factory Distance 25; Density 30) | 255 codes, 3311 px, mean 0.19270 -> 0.07445 | 17 codes, 618 px | 17 codes, 618 px | bitwise |
| areasmall (Area 3 at Distance 0.5; Density 0.5) | 255 codes, 1337 px, mean 0.09643 -> 0.03251 | 153 codes, 912 px, mean -> 0.08130 | 6 codes, 49 px | bitwise (before the repair: 153 codes, 867 px) |
| three, scene A (spot beam) | 18 codes, 195 px | bitwise | bitwise | bitwise |
| three, scene B (switch off, its own Area lamp's shafts) | 231 codes, 2887 px | 124 codes, 2463 px | 124 codes, 2463 px | bitwise |
| three, scene C (switch on, a Sun's shafts only) | bitwise | bitwise, but Density 631.655 | bitwise, Density 1 | bitwise |
| inst (the beam lamp in a collection the scene instances) | 18 codes, 195 px | bitwise | bitwise | -- |
| shotc (a shot linking the COLLECTION of a rig) | 255 codes, 5099 px, mean 0.13411 -> 0.02219 | 6 codes, 52 px | 6 codes, 52 px | bitwise |
| hemi (a hemi's shafts, a Point without Volumetric) | 13 codes, 120 px | 13 codes, 120 px | 13 codes, 120 px | -- |
| point (Point lamp 400 W, Volumetric 0.004) | 92 codes, 2541 px, mean 0.27145 -> 0.29237 | 93 codes, 2555 px | 93 codes, 2555 px, mean -> 0.29270 | -- |

Every file is bitwise itself after save + reopen through this tree.

What is left on those files is NOT this package's, and is declared by
its owners:

- **An Area lamp's shadow** (map-soft: the sized lamp's mapped lookup).
  It grows with the lamp: 4 codes on 22 px at Size 0.8, 5 codes on
  17 px and 6 codes on 49 px at Size 1.0 and 0.6, 17 codes on 618 px at
  Size 1.2, 124 codes on 2463 px for a bright Size 1.0 lamp (three,
  scene B). With Shadows off every one of these files is bitwise the
  old frame, and the same residue is there with every Volumetric at 0.
  It is one number per file, not a bound.
- **A Point lamp's glow** (spot-beam 6, "A point lamp's glow is the
  integral", `docs-dev/r254/spot-beam.md`). The Point file (one 400 W
  bulb, Volumetric 0.004, Volumetric Lights on) moves by 93 codes on
  2555 of 12288 px, mean 0.27145 -> 0.29270 (+7.8%); the fork tree and
  claude-cloud 2eeb421: 92 codes on 2541 px; fork against this tree
  4 codes on 9 px, the kept shafts. WHY (D6): the old
  `core/cones.point_glow` marched twelve evenly spaced midpoints along
  the view ray through a 64-unit sphere and mostly stepped over the
  1 / d^2 peak (rings, 1.96 times the converged sum at 12 samples);
  spot-beam 6 spaces the samples by angle about the lamp, so the glow
  is the integral at any count. That is the whole residue, measured
  three ways: with Volumetric Lights off old and new are bitwise; with
  every Volumetric at 0 they are bitwise (both measured by the checker
  and by the repair before the merge); and with the OLD tree's
  `point_glow` swapped into this tree in memory, nothing else touched,
  the file renders BITWISE the old frame (`mb_point_oldglow.py`,
  `logs/fin_point_oldglow.log`). So the sort keeps this file exactly
  (Beam Density x 631.65 is exact for a Point lamp, the shafts are
  kept), and what moves is the glow's sampling, a declared change of
  spot-beam ("Pictures that change. Point lamp glows ... no rings, a
  clean hot core at the lamp"). It is not kept here on purpose: the old
  picture was the sampling error itself, it changed with Beam Samples,
  and nothing in an older file says which count it was tuned at. The
  package's first write-up said "bitwise for Spot and Point lamps"; it
  had rendered no Point file, and that claim is withdrawn: bitwise for
  Spot lamps, a Point lamp's glow as stated here.
- **A hemi** (13 codes on 120 px: its own declared change; bitwise with
  every Volumetric at 0).

Sheet for the user:
`/tmp/claude-0/-home-user-Blender-Halcyon-Engine/1c5e906d-b1ee-5f5f-923e-25adb13f5e76/scratchpad/wt/old-files/out/old_files_before_after.png`
(the Area-beam file, the Volumetric-near-1 file and the Area beam at a
short Distance; three labelled columns: the old tree's frame, the frame
on branch claude-cloud without this package -- rendered through
2eeb421 for the sheet -- and the frame through the merged tree, each
captioned with its distance from the old frame; `sheet_fin.py`).

## 1. An older file's beam lamps lost their Light Shafts (NEUT-3)

- **What the user saw.** A file that drew beams opened with the console
  saying "this file's beams keep their brightness" and a visibly
  different frame: the Area-beam file lost 39% of its mean (255 codes),
  a spot set to Volumetric 1 with the Density trimmed lost 12% (255
  codes), a spot at 0.02 moved by 38 codes.
- **What was wrong.** `core/render.py: shaft_sources` drops every Spot,
  Point and Area lamp while Volumetric Lights is on (spot-beam 3: one
  lamp, one effect). That is right for a scene made since; it was
  declared for older files with "those frames change by fix 2 anyway",
  which stopped being true when `light_units.keep_beams` began to keep
  their beams. The old frame had the beam AND that lamp's shafts.
- **What it does now.** `keep_beams` stores `beam_lamp_shafts` on the
  scenes it rescales. `shaft_sources` reads the setting: with it on, a
  Spot / Point / Area lamp stays a source while beams are drawn. The
  function still selects its medium lamps once per call.
- **The Area dial.** The sort divides an Area lamp's Volumetric by
  2 Distance^2 (its beam reads Distance now) and the shafts read the
  slider alone. Each lamp the sort divides NOTES the pair (what the
  dial was left with, what it held) in a custom property,
  `halcyon_beam_divided` (`light_units._divide`).
  `light_units.shaft_strength(lamp)` is the held value while the dial
  stands where the sort left it and moves in proportion once the
  slider is dragged (the old slider fed both effects);
  `export.export_light` hands it to the render as
  `Light.shaft_strength` (None for every other lamp), and
  `shaft_sources` uses it wherever that lamp throws shafts.
- **Repair (D2): the note is the lamp's, not the scene's.** As first
  built, `shaft_sources` multiplied EVERY Area lamp of a marked scene
  by 2 Distance^2 (`render._kept_area_dial`). An Area lamp the user
  added to such a scene threw shafts at four times its slider in watts
  (191 codes, 4053 of 12288 px, mean 0.14923 -> 0.22015 against the
  fork tree) and 1250 times on Blender Internal units at Distance 25
  (255 codes, 4293 px, white 3.9% -> 37.9%). Now only a lamp that
  carries the note is given back what it held: the same two frames are
  bitwise the fork tree's (`mb_newlamp.py`), and F12 hands post
  `[0.6, 2.5, 0.3, 0.5]` for the kept file plus a new lamp at 0.5, in
  watts and on Blender Internal units (`p_note.py`).
  `_kept_area_dial` is gone: the note holds the float the dial was, so
  every dial comes back exactly (2000 of 2000 typed and dragged dials
  at any Distance; the product it replaced missed one dragged dial in
  nine by a float step), `core/render.py` is `shaft_sources` alone
  again, and a scene of the file with the switch OFF needs no mark to
  show the divided lamp's shafts (7 below).
- **Repair (D3): a short Distance.** The quotient of an Area lamp at
  Distance 0.5 and Volumetric 3 is 6, and the slider's hard maximum
  was 4: the dial was cut, the beam drawn at 2/3 and the shafts at 2
  instead of 3 (153 codes, 867 px with Shadows off) while the console
  said the beams were kept. It hit any Area beam lamp with Volumetric
  above 8 Distance^2 (Distance under 0.71 at Volumetric 4): sets
  modelled small. `HalcyonLightSettings.volumetric` now slides to 4
  (`soft_max`) and stores up to 1e6, so the quotient is stored whole:
  `Near[AREA] vol=6`, 6 codes on 49 px (the lamp's shadow), bitwise
  with Shadows off. `_divide` reads the dial back; should a range ever
  stop it short again (a Distance under 1.5 mm), the shafts still keep
  what the note holds and the console names the lamp, what its
  Volumetric should read and the factor its beam lost.
- **The panel.** One row, in Render > Lighting > Volumetric Lights,
  drawn only in a scene that carries the mark: "Shafts From Beam
  Lamps". It lets the user switch the old double effect off (and on
  again: the row stays while the mark is stored). A scene made new
  never shows it. With the row off and Volumetric Lights off as well a
  divided Area lamp throws its shafts at the held value all the same
  (`[0.6, 2.5, 0.3]`): that strength is the lamp's. The lamp panel's
  two texts that say "other lamps while Volumetric Lights is off" /
  "(the lamp throws Light Shafts only)" are not this package's (ui.py
  lamp panels): in a kept scene with the switch on they are not the
  whole truth; whoever owns them can read
  `scene.halcyon.beam_lamp_shafts`. A divided lamp shows its note under
  Custom Properties, with a tooltip that says what it is.
- **Pictures that change.** Older Halcyon files that drew beams: back to
  the old frame (tables above). Nothing else: the setting is off and no
  lamp carries a note in every other file, and the function is the same
  arithmetic there.
- **Proof.** Tables above; headless `test_c_kept_scenes_keep_their_shafts`
  (the mark, the note, the dial recovery, the range, the export, the
  source list per switch and mark with a divided and an added lamp, the
  frame after post moving by 236 codes with the mark and not at all
  before post, the GPU road handing post the same list under a frame
  within 1.0e-5 of the CPU's) and `test_c2` (the worker pool).

## 2. A beam lamp linked from a library did not count (NEUT-2)

- **What the user saw.** A shot file that links its lamp rig: the beam
  631.65 times dimmer (255 codes on 7577 px), nothing on the console,
  and the same after save + reopen.
- **What was wrong.** `light_units.py: keep_beams` skipped every linked
  lamp, so a file whose only beam lamp was linked "never drew a beam"
  and was stamped at Beam Density 1.
- **What it does now.** Linked lamps count. A linked Spot or Point lamp
  needs nothing else (the frame is bitwise the same lamp local). A
  linked AREA lamp's Volumetric cannot be saved from the linking file,
  so it is divided at every load, like its 'BI' is written at every
  load -- `sort_linked`, while a local scene carries the mark. The note
  sits ON THE LAMP (a linked datablock is never saved from the linking
  file, so the note lives exactly as long as the divided dial does): a
  second sort in one session does not divide twice, nor does the
  add-on disabled and enabled again or updated over the open file, and
  a Library reload, which reads the lamp again, is divided again
  (`p_note.py`: `RFill` 0.015625 with the note (0.015625, 2.0) before
  and after `Library.reload()`, shafts at 2.0; `vb_reenable.py`).
- **Which library still holds the old dial** (`_old_dial`, read from the
  library's bytes like the stamp): an older Halcyon file (shows
  Halcyon, never sorted) -> yes; sorted and it stores the mark (it
  kept beams of its own, so its own sort divided the dial) -> no;
  sorted without the mark -> an Area lamp on Blender Internal units
  there is an older lamp with the dial it always had -> yes; no stamp
  and no sign of Halcyon (the copy buffer: a partial .blend without a
  scene) -> it says nothing. And whatever the file says, a lamp that
  arrives WITH its note was divided where it was saved and is left
  alone: a lamp copied and pasted inside a kept file (`vu_paste.py`,
  under xvfb: the pasted Area lamp arrives at 0.015 like its
  original), a copy made with Shift+D, a lamp linked from a library
  that was re-saved by this version. Measured on files built for the
  re-saved library (`vb_relib.py`, rebuilt from the old tree's copies
  and re-saved by this tree: the library that drew beams stores the
  stamp, the mark and the note): the shot is 4 codes / 22 px from the
  old frame before the library is re-saved and after, with the
  library's scene having drawn beams and not.
- **Pictures that change.** Older shot files with linked beam lamps:
  back to the old frame.
- **Proof.** Tables above (the linked rows, opened twice; `shotc` links
  a collection, the first engineer's files link objects);
  `test_b_linked_beam_lamps`.

## 3. A scene that never drew a beam was rescaled (NEUT-5)

- **What the user saw.** An older file with the switch on whose only
  Volumetric was a Sun's (its Light Shafts) opened with the console
  announcing kept beams that did not exist and Beam Density 631.655;
  the first beam the user then set at Volumetric 1 whited out 75.4% of
  the frame (mean 0.7622).
- **What was wrong.** `keep_beams` counted any lamp with a Volumetric
  above zero; a Sun or a hemi draws no beam.
- **What it does now.** Only Spot, Point and Area lamps count
  (`light_units.BEAM_KINDS`, pinned equal to `render._VOLUME_KINDS`).
  The file stays at Density 1; the same first beam: 0.0% white, mean
  0.1397. The opened frame is bitwise the old one before and after.
- **Repair (D4): each scene by the lamps IT shows.** The rule held for
  a file and failed for a scene: in a file with three scenes, the one
  whose only Volumetric was a Sun's was rescaled because ANOTHER scene
  had a spot beam (`Beam Density rescaled by 631.65 in A, C`), and its
  first beam whited out 69.8% of the frame. `keep_beams` now asks which
  scene shows which beam lamp (`light_units._shown`) and rescales a
  scene only when it shows one: `rescaled ... in A`, scene C
  `dens=1 mark=unset`, its first beam 0.0% white (`mb_cbeam.py`),
  the same state the scenes take when they are appended.
- **How a scene's lamps are found.** Through Blender's own
  `bpy.data.user_map()`: a lamp is followed up through everything that
  uses it -- its objects, their collections, the objects that instance
  those to any depth, a Geometry Nodes tree or a particle system that
  instances them -- until a scene is reached; a scene also shows what
  its background set shows. Checked in plain Blender 5.2.2
  (`p_usermap.py`: a lamp in the scene's own collection, in a child
  collection, in an instanced collection, an instance inside an
  instance, through a Collection Info node, in the background set; a
  lamp of another scene and an orphan reach no scene). It errs on the
  side of keeping a beam: a scene that merely points at a lamp's object
  (a constraint target) counts as showing it. Where the data offers no
  user map the scenes are read directly (their objects, collection
  instances, background set), and a scene that cannot say what it
  shows is judged by the whole file, as before.
- **The mark follows the rescale.** Only the rescaled scenes take the
  mark (as first built every older scene of the file took it, so that
  the Area restore reached a scene with the switch off; the lamp's
  note does that now). A scene that never drew a beam is as a scene
  made new: no row in its panel, the one-effect rule for the first
  beam it draws.

## 4. Append of an older Scene or beam lamp (NEUT-4)

- **What the user saw.** File > Append of a Scene from an older beam
  file: beam 631.65 times dimmer (255 codes, 7577 px), and the next
  save stamped it that way. An appended beam lamp: the same, silently.
- **What was wrong.** `light_units.py: sort_import` judged Area lamps'
  units only; an appended unstamped Scene was never passed to
  `keep_beams`, and `save_pre` stamped it as it stood.
- **What it does now.** A local Scene among the import items that
  arrives unstamped from a file that was never sorted is an older
  scene: `keep_beams` runs over the scenes that arrived, each judged
  by the lamps it shows, and they take the stamp. The frame is bitwise
  a plain open of the source file, and stable after save + reopen
  (`cmp_doors.py`: mixed through File > Append, through
  `libraries.load(link=False)` and appended twice; three.blend's three
  scenes one by one and in ONE `libraries.load`; the shot with the
  linked rig). A lamp one of those scenes shows goes with them; a lone
  beam lamp goes with the file it joins, when it comes from an older
  Halcyon file: where that file has a kept scene an Area lamp's
  Volumetric is divided for it, where it has none the lamp is named on
  the console with the factor (no dial of the lamp can carry 631.65 in
  the slider's range). An item Blender reused from an earlier append
  (`append_action == 'REUSE_LOCAL'`) is not divided twice.
- **Repair (D1): a lamp in a collection the scene only instances.** An
  older scene whose beam lamp sat in a collection it shows through a
  collection INSTANCE still arrived `dens=1 mark=unset`: 255 codes on
  4139 of 12288 px (mean 0.09626 -> 0.01820), permanent after the next
  save, while File > Open of the same file was bitwise.
  `_scene_lamps` read `scene.objects` only. The scene's lamps come
  from the user map now (3 above): `Scene.001 stamp=1 dens=631.655
  mark=stored:True`, frame BITWISE the old one, also after save +
  reopen (`mb_append.py new SCENE f/inst.blend`).
- **Pictures that change.** A scene appended from an older beam file:
  the old frame instead of a dark beam.

## 5. The add-on enabled over an open older file, then one undo (NEUT-1)

- **What the user saw.** Halcyon enabled (or updated) over an open
  older beam file sorts it at once -- outside the undo stack. One
  Ctrl+Z restored Beam Density 1 (Area dial 3, stamp 0), nothing wrote
  them again, and the next save stamped the file: the beam gone for
  good (the saved copy: 255 codes, 7577 px).
- **What was wrong.** `light_units.py: _on_undo` wrote only the lamps'
  'BI' again; `keep_beams` had no undo counterpart, and `_on_save`
  stamps whatever is open.
- **What it does now.** The late sort (`_late_sort`, from `register` and
  from the pending sort) remembers the scenes it finds unsorted by
  session_uid. `undo_post` / `redo_post` sort again when one of THEM is
  unstamped once more: such a state is from before the add-on came up,
  so the sort is exact on it (Density, the Area dials and their notes,
  the mark, the stamp, the 'BI'). A scene made after the sort is not
  one of them. Measured under xvfb (`mu_undo.py`, `eng/vu_undo.py`):
  after undo 1, redo, undo 2 and save the state reads the kept values
  on a local Spot, a local Area lamp, a linked Spot and a linked Area
  lamp (through an object link and through a collection link); the
  saved copies are bitwise a plain open through this tree (and bitwise
  the old frame with Shadows off, so the note came back with the
  dial); the normal session's Scene > New with a beam on the new unit
  stays `stamp=0 dens=1` after the undos and is stamped that way.
- **Disabled and enabled again.** What the module remembers about the
  open file (the scenes of the late sort, the lamps it set to 'BI',
  what the console was told) is not dropped by `unregister`: it stays
  true while the file is open, and a load forgets it.
- **Repair (D5): told per datablock.** That memory held the console's
  lines by NAME, and no `load_post` runs while the add-on is disabled:
  after disable, File > Open of another older file, enable, the beam
  line of the second file was swallowed (both scenes are called
  `Scene`), and a lamp of the same name would have lost its line the
  same way. Every line is remembered by the session_uid of the
  datablocks it is about, which no other file's datablocks share
  (`mb_said.py`: both lines for file B, as on the fork tree).
- **Also.** A relative library path could not be resolved while the
  add-on registers (`bpy.path.abspath` reads `bpy.data.filepath`, and
  Blender swaps `bpy.data` for a stub then): `_abspath` takes the open
  file's path from the real data there. And a save that comes before a
  PENDING sort's timer runs that sort first (`_on_save`).

## 6. A linked collection's Area lamp stayed in watts (L1)

- **What the user saw.** `bpy.data.libraries.load(link=True)` of a
  collection (or a scene) from an older file: its Area lamps 312 times
  too dark in the session that linked them (frame mean 0.04183), right
  after save + reopen (0.09599).
- **What was wrong.** `light_units.py: _on_import` judged the import
  items only; the handler is handed ONE item, the Collection, and the
  lamps behind it are indirect datablocks.
- **What it does now.** Every import ends with the linked half of a
  sort (`sort_linked`): every linked lamp is judged by its library.
  All six link roads of the verifier's probe arrive 'BI' stored; the
  frame in the linking session is bitwise the reopened frame and
  bitwise the old tree's (0.09599 / 0.13725). The checker's rig (the
  Area lamp in a nested child collection): in session against
  reopened bitwise, 7 codes on 62 px from the old tree's frame (the
  lamp's shadow). The kept lamps are named on the console once.

## 7. Found on the way: a scene of the same file with the switch off

- **What the user would have seen.** An older file with two scenes that
  share an Area lamp: one draws beams, the other has Volumetric Lights
  off and shows the lamp's Light Shafts. The sort divides the shared
  lamp's dial for the first scene, and the second lost its shafts: 32
  codes on 9399 px, mean 0.05711 -> 0.01756 on the fork tree.
- **What it does now.** The divided lamp carries the strength its
  shafts keep, in whichever scene it throws them: the second scene is
  bitwise the old frame (`eng/vb_two.py`), and so is scene B of the
  checker's three.blend with Shadows off -- neither carries the mark.

## 8. Found in the last round: a Beam Density past the dial's range

- **What the user would have seen.** Beam Density went to a million
  before the round (the generic float range) and stops at 100000 now
  (`properties.RANGES`, spot-beam). `keep_beams` multiplies an older
  scene's value by 631.65 and cut the product at that maximum without
  a word: an older Beam Density above 158.3 kept only part of its
  beams (200 -> 100000 instead of 126331: every beam of the scene at
  0.79) while the console said they keep their brightness. The same
  family as D3: a kept value cut by a range.
- **What it does now.** The scene is rescaled as far as the dial goes
  and the console names it, what its Beam Density should read and the
  factor its beams lost (`light_units._keep_beams`):
  `[Halcyon] Far: this scene's Beam Density should read 126331 to keep
  its beams and stops at 100000: its beams are 0.792 of what they
  were. Multiplying the Volumetric of its Spot, Point and Area lamps by
  1.26331 brings the beams back, and raises those lamps' Light Shafts
  by the same factor`. The picture is NOT kept for such a scene (see
  Limits): the range is spot-beam's and was left where it is, and no
  other dial carries the factor without moving the shafts.
- **Pictures that change.** None; a console line where the picture
  could not be kept. None of the older files measured here comes near
  (the largest, 30, becomes 18949.6).
- **The animated dials, the same way.** A keyed (or driven) Beam
  Density and a keyed Volumetric on an Area beam lamp were declared
  limits that said nothing: the sort writes the dial once and the keys
  write the old unit's values back. The sort still does not rewrite an
  animation, and now names the scene or the lamp with the factor its
  keys need (Limits; `light_units._animated`).
- **Proof.** `test_j_a_beam_density_past_the_range_is_said` (headless;
  three of its four checks fail on the package before: no line), and
  the real door: `mb_keys.py` -- an old-tree file with Beam Density
  200, a key on it and a key on its Area lamp's Volumetric, opened
  through File > Open in Blender 5.2.2, prints the three lines
  (`logs/fin_keys_open.log`).

## Default neutrality

- A file made new renders bitwise what the fork tree renders, in every
  direction (`mb_newfile.py`, `cmp_newfile.py`: a Spot, a Point, an
  Area lamp in watts and a Sun, all with a Volumetric; one scene with
  Volumetric Lights on, one off; built and rendered by each tree,
  opened by the other, re-saved by this one: 14 frames, all bitwise
  the fork tree's own): the mark is not stored, no lamp carries a
  note, nothing is printed.
- Headless, the checker's matrix between claude-cloud f959f6d and this
  tree in separate processes (`neut_matrix.py base|new|compare`): 66
  cases = lamp kind x shadow method x size x Samples with rotating
  Volumetric and flags, Volumetric Lights off / on, the demo scene,
  scales 0.01 / 100, no lamps, lamps behind the camera, Light Limit 1.
  Seven arrays a case (CPU linear frame, frame after post, the shaft
  sources, the simulator twin's frame, its sources, the sha256 of every
  GLSL pass, the shaded flag): 462 arrays in each tree, 0 differ.
- No GLSL is emitted or changed (the shaft sources are a list handed to
  post); no plan or light signature moves. `Light.shaft_strength` is
  None unless the export found a note.
- The one-effect rule of spot-beam 3 stands for every scene that does
  not carry the mark, lamp by lamp (`test_h`).
- NOT neutral, on purpose, against the package before the repair: a
  NEW Area lamp in a kept scene (back to its slider's value, D2), the
  Area beam at a short Distance (D3), an appended scene with an
  instanced lamp collection (D1), a scene that never drew a beam in a
  file whose other scene did (its Beam Density, D4).

## Two roads

`shaft_sources` is the one function the CPU road, the GPU road (both
leave `render()` through the same line), the worker pool
(`core/parallel.py`) and the viewport (`preview.py` reads
`scene.last_shafts`) take their sources from. Checked: CPU F12 in real
Blender (everything above); the GPU road through the simulator
(`test_c`: shaded on the device, the same five sources, frame within
1.0e-5 of the CPU's); the worker pool (`test_c2`: a pooled render of a
kept scene, frame bitwise the in-process one, the same sources -- the
string search it replaces could not fail, D7); the rendered viewport in
real Blender under xvfb (`mu_viewport.py` on the kept mixed.blend: the
viewport thread's `shaft_sources` returns `[0.6, 2.5, 0.3]`, so the
lights-only export carries the note too).

## Cost

Real Blender 5.2.2, a file built in memory with 40 scenes and 2000
lamps (50 a scene; a quarter of them Area), put back to its unsorted
state before each run; best of 7; the three trees one after the other,
twice; load 8.9 to 9.2 (`p_time_sort.py`):

| | fork f959f6d | package before the repair | this tree |
|---|---|---|---|
| the sort of an older file | 9.9 - 10.8 ms | 16.0 - 16.7 ms | 21.8 - 26.2 ms |
| the sort of a sorted file | 0.8 - 0.9 ms | 1.4 ms | 1.4 ms |

Stubs (2000 lamps, 500 of them linked, 40 scenes; load 7.5;
`time_sort_copy.py`): one import with a single Collection item 0.02 -
0.03 ms on the fork tree, 1.95 - 1.97 ms before the repair, 2.3 -
2.7 ms now.

The sort got slower, not faster: an older file pays the user map once
(one pass over the file's datablocks) and a note per divided lamp,
about 6 to 10 ms more on that file than before the repair; every
import pays the sweep of L1 (about a microsecond per lamp). A sorted
file and the render path pay nothing new.

## Console

Each line is printed once per datablock it is about (`_say` /
`_report`): the undo-time sort and the sweeps after imports repeat
nothing, and a file opened while the add-on was disabled is told its
own lines. Counted in the xvfb sessions: one beam line and one Area
lamp line each.

- `[Halcyon] Beam Density rescaled by 631.65 in <scenes>: the visible
  beam is on the lamp's own radiance scale now, and this file's beams
  keep their brightness. Its Spot, Point and Area lamps keep their
  Light Shafts beside the beam too (an Area lamp's Volumetric was
  divided by 2 Distance^2); Render > Lighting > Volumetric Lights >
  Shafts From Beam Lamps switches those off` -- the first sentence is
  the line as it was; it names the rescaled scenes alone.
- `[Halcyon] N Area lamp(s) from before Power Units keep their Blender
  Internal power units: ...` -- as it was, and now also after an append
  or a link.
- `[Halcyon] <lamps>: appended from a file made before the visible
  beam's unit changed. ...` -- for a lone appended beam lamp.
- `[Halcyon] <lamp>: this Area lamp's Volumetric should read ... and
  stops at ...` -- only where a dial's range cuts the quotient.
- `[Halcyon] <scene>: this scene's Beam Density should read ... to keep
  its beams and stops at ...: its beams are ... of what they were` --
  only where Beam Density's range cuts the product (8).
- `[Halcyon] <scene>: this scene's Beam Density is animated, ...:
  multiply them by 631.65 to keep its beams` and `[Halcyon] <lamp>:
  this Area lamp's Volumetric is animated, ...: divide them by ... (2
  Distance^2) to keep its beam and its Light Shafts` -- only where the
  rescaled dial has keys or a driver (8).

## Pins

No assertion outside this package's own module was changed.
`tests/test_render.py` `test_every_setting_does_what_it_says` carries
one A/B row for `beam_lamp_shafts` (its accounting demands one of every
new setting). Inside `tests/test_r254_old_files.py` the repair changed
what the package's first version had pinned:

- (a) "a Spot / Point / Area lamp with a Volumetric is a beam lamp: the
  file is rescaled" built the lamp beside a scene that did not show it;
  the scene shows it now (the old form pinned D4).
- (c) "...and so does the scene of the same file that has the switch
  off" asserted `beams_kept(off)`; it asserts `not beams_kept(off)`
  and `shaft_strength(area) == 3.0` now.
- (c) the source lists `[1.0, 0.5, 3.0, 0.4]` came from
  `_kept_area_dial(0.015, 10)` under the mark; they come from
  `Light.shaft_strength = 3.0`, with an added lamp at 0.5 beside it.
  The three `_kept_area_dial` checks (3.0 at Distance 25, typed dials,
  a dragged dial within one float step) are replaced by one that every
  dial, typed or dragged, comes back exactly.
- (c) "the worker pool and the viewport read the same function" (a
  string search) is replaced by `test_c2`, a pooled render.
- (b) the linked lamp's note was the float it was left with; it is the
  pair now.

## Tests

`tests/test_r254_old_files.py`, 127 checks in eleven tests, one door each:
(a) a scene by the lamps it shows -- a Sun is no beam lamp, three
scenes of one file, a collection instance, an instance in an instance,
the background set, the user map's road through a Geometry Nodes tree,
(b) linked beam lamps, (c) the kept shafts, the note, the range, the
export, (c2) the worker pool, (d) append, a scene with an instanced
lamp collection, two scenes in one import, (e) late enable + undo /
redo / undo / save and the normal session, (f) a pending sort before
`save_pre`, (g) the lamps inside a linked collection, (h) a file made
new, (i) the console told per datablock, (j) a Beam Density past the
dial's range and the animated dials.

Against the package as it was merged before the repair, copied, with
one inert stand-in (`shaft_strength` returning None; `base_fail.py
prev`, `logs/fin_base_fail_prev.log`): 41 checks fail and 86 pass, in
(a), (b), (c), (c2), (d), (e), (i) and (j). Each defect has its own:

- D1: (d) "an appended older Scene whose beam lamps sit in a collection
  it shows through an instance ..." (both roads: `1.000` for the
  Density), "...its Area lamp goes with it".
- D2: (c) "switch on, marked: ... an Area lamp added to the kept scene
  after its sort at its slider's 0.5", "...in watts (the export's
  Distance) as on Blender Internal units", and the export's three.
- D3: (c) "the lamp's Volumetric slides to 4 and stores far more"
  (`max: 4.0`), "an Area beam at Distance 0.5: Volumetric 3 / (2 x
  0.25) = 6 is stored whole" (`4`), "where a dial does stop short ...
  the console says what the beam lost".
- D4: (a) the three scenes of one file, both roads (`631.655` for
  scene C, `rescaled ... in A, C`); (d) "two older Scenes in one
  import".
- D5: (i) "...and is told so: its scene and its lamp have the names
  file A's had" (`0 line(s)`), "a lone appended beam lamp is named
  once; another lamp of the same name is named too".
- D7: (c2) the pooled render (`[1.0, 0.5, 3.0, 0.4, 625.0]`).
- 8: (j) "...the console names the scene that was cut" (`no line`),
  "an Area lamp whose Volumetric is keyed is divided and named ...",
  "...and a scene whose Beam Density is driven is named ...".

D6 is a claim, not code: its proof is `mb_point_oldglow.py` (above).

Run and green on the merged tree in the last round (`t.sh`):
test_r254_old_files, test_r254_integration, test_r254_native,
test_r254_spot_beam, test_r254_flags, test_r254_panels,
test_r254_lights_core. Run and green on the repair before the merge
(`neighbours.sh`), not run again: test_r253_light_options,
test_r254_viewport, test_r254_world_light, test_r254_falloff,
test_r254_ray_road, test_r254_bake_speed, test_r254_soft_search, and of
test_render: test_every_setting_does_what_it_says, test_no_setting_lies,
test_new_settings_are_implemented,
test_every_setting_has_a_detailed_tooltip, test_tooltips_everywhere,
test_stock_panels_are_adopted, test_no_duplicate_definitions,
test_spot_cones_*. The full suite was not run (the integrator's). The
strict GLSL gate was not run: no emitted GLSL changed (66 cases,
identical source hashes, before the merge; the last round added a
console line).

## Limits

What an older file does NOT get back, or gets back only in part. The
first six are pictures that differ from the old frame; the rest are
doors and edits the sort does not follow.

- **A Point lamp's glow follows this release's integral** (spot-beam
  6, declared there): 93 codes on 2555 of 12288 px, mean +7.8%, on a
  file lit by one 400 W bulb at Volumetric 0.004. With the old sampling
  swapped in, the file is bitwise the old frame: nothing else moves.
- **An Area lamp's shadow** (map-soft, declared there: a sized lamp's
  mapped shadow has a penumbra now) moves with the lamp's size, with
  every Volumetric at 0 too: 4 codes on 22 of 19200 px at Size 0.8,
  5 on 17 and 6 on 49 of 12288 px at Size 1.0 and 0.6, 17 codes on
  618 px at Size 1.2, 124 codes on 2463 px for a bright Size 1.0 lamp.
  One number per file, not a bound. With Shadows off every Area file
  measured is bitwise the old frame.
- **A hemi's shafts** (its own declared change): 13 codes on 120 px.
- **A Beam Density above 158.3 in the older file** is cut at the
  dial's maximum 100000 (8): the scene's beams are dimmer by the ratio
  and the console says so with the factor. Not kept.
- **An Area lamp whose quotient passes 1e6** (Volumetric / (2
  Distance^2): a Distance under 1.4 mm at Volumetric 4): the beam is
  dimmer by the ratio, the shafts are kept, the console names the lamp
  and the factor.
- **An animated Beam Density, an animated Volumetric on an Area beam
  lamp.** The sort writes a dial once; the keys (or a driver) write the
  old unit's values back at the next evaluation -- in real Blender
  already on File > Open (`mb_keys.py`: an old-tree file with both
  dials keyed reads `Panel[AREA] vol=3 ... dens=200` after the open,
  the old values on the new scale). Not kept: until the keys are
  rescaled by hand a keyed Beam Density leaves the beams 631.65 times
  dimmer, and a keyed Area Volumetric leaves that lamp's beam and its
  shafts 2 Distance^2 times too strong (the shafts follow the dial in
  proportion). The sort does not rewrite an animation; it SAYS so, once
  per datablock, with the factor: `[Halcyon] Scene: this scene's Beam
  Density is animated, and its keys (or its driver) still hold the old
  unit's values: multiply them by 631.65 to keep its beams`,
  `[Halcyon] Panel: this Area lamp's Volumetric is animated, ...:
  divide them by 200 (2 Distance^2) to keep its beam and its Light
  Shafts` (`light_units._animated`, read through the action's channel
  bags; `test_j`). Before the last round both were silent.
- A LINKED scene (rendered from the linking file): nothing on it can be
  stored from here; it is left as it arrives.
- A divided Area lamp carries its note wherever it goes (it is a
  custom property of the lamp): appended into a file made new, with
  Volumetric Lights off there, it throws its shafts at the value its
  slider held, not at the divided dial; with them on it draws its beam
  from the divided dial on that file's unit and no shafts.
- An Area beam lamp that no rescaled scene shows (it belongs to a
  scene of the same file that has Volumetric Lights off) is divided
  with the rest once a scene of the file was rescaled: its shafts are
  kept there by the note, and the first beam its own scene draws is on
  the new unit, as for every scene that never drew one.
- A scaled Area lamp's beam in an older file (also-found A2): the
  export's gain, not the sort.
- A preset applied with its reset over a kept scene returns Beam
  Density and the mark to their defaults together (neither is
  preserved, by design: the scene is on the new unit then); its Area
  lamps' divided dials and their notes stay, so their shafts keep the
  held values.
- A divided lamp whose Distance is changed afterwards: its beam follows
  (the beam reads Distance now), its shafts do not (they never read
  it). A divided lamp whose note is deleted by hand under Custom
  Properties throws its shafts at the divided dial, and may be divided
  again by a later link of it.
- An Area lamp MADE in a kept library after its sort, switched to
  Blender Internal units by hand and linked into another kept file:
  the library stores the mark, so the lamp is read as divided and left
  alone, which is right for it; the reverse (an older lamp of a marked
  library that carries no note) cannot arise, because the sort divides
  every Area beam lamp of the file it rescales.
- An Area beam lamp that joins a kept file from a lamp library saved
  under another engine and never sorted: its bytes show no sign of
  Halcyon (`file_marks` reads the engine's name), so its Volumetric is
  left as it is, 2 Distance^2 too strong for the kept scene.
- A scene a script writes out with `bpy.data.libraries.write` before
  any save and appends elsewhere arrives unstamped, like an older
  scene (the lamp form of this was already listed by native).
- The add-on enabled over an open older file, then UPDATED in the same
  session (its module is loaded anew and has forgotten the late
  sort's scenes), then an undo back past the first enabling, then a
  save: the state of NEUT-1 again. Disabled and enabled without an
  update is covered.
- The add-on disabled and enabled again in one session over a file
  whose ONLY scene was made with Scene > New since the last save (it
  is unstamped until a save, and `register` reads every unstamped
  Halcyon scene as older). Unchanged from the fork tree.
- A file saved by the package's first version (never released): its
  divided Area lamps carry no note, so their shafts read the divided
  dial.

## For the integrator

- Register `tests/test_r254_old_files.py` in `tests/run_all.py`.
- The branch CONTAINS claude-cloud 2eeb421 (panels, lights-core and
  area-contour): it was fast-forwarded to it and the repair merged on
  top without a conflict (`ui.py` auto-merged), so merging it into
  claude-cloud at 2eeb421 is a fast-forward. claude-cloud moved to
  a98a6de while this round ran (the shader-size package:
  `gpu/material.py`, `gpu/softmap.py`, `tests/glsl_strict.py`,
  `tests/run_all.py`, two test modules, its write-up): none of this
  package's ten files, and `git merge-tree` of the two heads writes a
  tree without a conflict. That merge was NOT made here and nothing
  below was run on it. On the 2eeb421 merge:
  test_r254_old_files, test_r254_integration, test_r254_native,
  test_r254_spot_beam, test_r254_flags, test_r254_panels and
  test_r254_lights_core are green, and the real-Blender pass above ran
  through it.
- New names other packages may read: `scene.halcyon.beam_lamp_shafts`
  (Bool, generated from `RenderSettings.beam_lamp_shafts` with a label
  and a tooltip in `properties.LABELS` / `DESCRIPTIONS`),
  `light_units.beams_kept(scene)`, `light_units.MARK`,
  `light_units.shaft_strength(lamp)`, `Light.shaft_strength`.
- Files outside `light_units.py`, and why each was needed:
  `core/scene.py` (one Light field, `shaft_strength`, None by
  default), `export.py` (three lines in `export_light`, after
  `lt.volumetric`: the lamp's note becomes the field -- D2 cannot be
  fixed without the lamp telling the render which dials were divided),
  `core/render.py` (`shaft_sources` only; the helper the package had
  added above it is gone), `properties.py` (the mark's label and
  tooltip, and ONE line of `HalcyonLightSettings.volumetric`:
  `max=4.0` became `soft_max=4.0, max=1.0e6` -- D3; its tooltip is
  untouched), `core/settings.py` (the field), `ui.py` (one row in
  `HALCYON_PT_spot_cones.draw`), `tests/test_render.py` (one A/B row).
- `light_units.keep_beams(data, scenes=None, lamps=None, divide=None)`
  keeps its one-argument form and its return (the names of the
  rescaled scenes); `sort_file` has `scenes=`; `sort_import` has
  `data=`; `sort_linked`, `file_holds`, `beams_kept`,
  `file_keeps_beams`, `shaft_strength`.
- The README's old-file paragraph can say: older files that drew beams
  keep their beams and the beam lamps' Light Shafts, through Open,
  Link, Append, and enabling the add-on over an open file; an Area
  lamp's Volumetric reads lower there (divided by 2 Distance^2) and
  can read above 4.

## CHANGELOG fragment

- **A file made before the update keeps its beams and its Light
  Shafts -- through every door.** The beam's unit and the one-effect
  rule moved in this release, and the load-time sort kept an older
  file's beams only when the file was opened and its lamps were local.
  Now:
  - *The beam lamps keep their Light Shafts.* An older scene that drew
    beams had the beam and that lamp's shafts from one slider; it lost
    the shafts (up to 255 levels: 39% of the frame's light on an Area
    beam, 12% on a spot at Volumetric 1 with the Density trimmed). Such
    a scene is marked when it is sorted -- Render > Lighting >
    Volumetric Lights > **Shafts From Beam Lamps**, a row that exists
    only there -- and renders the old frame: bit for bit for a Spot
    lamp, and for an Area lamp with Shadows off (with them on, what is
    left is the sized lamp's new mapped shadow: 4 to 17 levels on the
    files measured, more for a large bright lamp). Switch it off for
    the new rule. A Point lamp's beam and shafts are kept the same way,
    but its glow is drawn by this release's integral in older files
    too (no rings, a hot core at the lamp: 93 levels on a fifth of the
    frame of a file lit by one bulb, and nothing else in it moves).
  - *An Area lamp remembers what its slider held.* Its Volumetric is
    divided by 2 Distance^2 for the beam, and the lamp notes the value
    it held: its Light Shafts go on at that value, in every scene that
    shows it, and follow the slider from there. A lamp you add to such
    a scene throws its shafts at its own slider's value. The slider
    still runs to 4 and now stores more, so a lamp at a short Distance
    (a set modelled small: 3 at Distance 0.5 reads 6) keeps its beam
    whole.
  - *A linked beam lamp counts.* A shot file whose lamp rig is linked
    had its beams 632 times dimmer. A linked Area lamp's Volumetric is
    divided at every load, as its Power Units are written at every
    load, also after its library is re-saved.
  - *Append of an older Scene* keeps its beams before the next save
    stamps it -- also when its lamps sit in a collection the scene
    only instances; an appended older beam lamp joins a kept file's
    unit, or is named on the console with the factor its beam lost.
  - *Enabling or updating the add-on over an open older file, then
    Ctrl+Z:* the kept values come back with every undone state, so the
    save that follows stores them (it stored Beam Density 1, for good).
  - *A scene whose only Volumetric is a Sun's* never drew a beam and is
    no longer rescaled, whatever the other scenes of its file drew (its
    first beam whited out 70% of the frame).
  - *`bpy.data.libraries.load(link=True)` of a collection or a scene:*
    the Area lamps inside it are on Blender Internal units at link
    time, not only after the file is reopened.
  - *Two scenes sharing an Area lamp,* one with the switch off: the
    second keeps the lamp's shafts.
  - *Where a dial cannot carry the kept value, the console says so.*
    Beam Density stops at 100000 now, so an older Density above 158.3
    keeps only part of its beams: the scene is named with the factor
    (it was announced as kept). The same for an Area lamp whose
    quotient passes the Volumetric's range, and for a Beam Density or
    an Area lamp's Volumetric that is animated: the keys still hold
    the old unit's values, and the console gives the factor they need
    (the sort does not rewrite an animation).
  - *The console lines are per file.* An older file opened while the
    add-on was disabled is told its own lines when it is enabled.
- **Neutral.** A file made new renders bitwise what it rendered; the
  mark is never stored in one, no lamp carries a note, and its panel
  has no new row.

## Probes

The repair's, in
`/tmp/claude-0/-home-user-Blender-Halcyon-Engine/1c5e906d-b1ee-5f5f-923e-25adb13f5e76/scratchpad/wt/old-files-fix/`
(`run.sh old|f4|base|prev|new <script> ...`, `runui.sh` for the xvfb
sessions; `base` is claude-cloud f959f6d, `prev` the package as merged
before the repair; the checker's old-tree files in `f/` and `g/`, logs
in `logs/`):

- `mb_build.py`, `mb_open.py <tag> [resave] [noshadow] [novol] --
  files`, `cmp_table.py`: the checker's files and the second table.
- `mb_append.py <tag> SCENE|SCENE_API|SCENE2|COLL_NEW|COLL_KEPT <src>`,
  `cmp_doors.py`: 4 and D1. `mb_link.py`: 6.
- `mb_newlamp.py`: D2. `p_note.py`: the note, the strengths F12 hands
  post, a new lamp, the slider moved, a copy, the switch, a library
  reload. `mb_cbeam.py`: D4. `mb_said.py`: D5.
- `mu_undo.py <tag> late|latenew|reen`, `mu_linkundo.py`,
  `mu_viewport.py` (through `runui.sh`): 5 and the viewport.
- `p_usermap.py` (plain Blender): what the user map says about each
  road from a lamp to a scene, and the note on an evaluated lamp.
- `mb_newfile.py`, `cmp_newfile.py`, `neut_matrix.py base|new|compare`:
  neutrality. `p_time_sort.py`, `time_sort_copy.py`: the cost.
- `base_fail.py prev|base`: the test module against an older tree.
  `neighbours.sh`: the neighbouring modules. `sheet.py`: the sheet.
- `eng/`: the first engineer's probes and old-tree files, pointed at
  this tree; `eng/prove_all.sh` runs every door of the first table
  once more, `eng/logs/prove_all.txt` is its last run (on the merged
  tree; `prove_all_before_merge.txt` is the run before, identical but
  for the load figure).
- The last round: `pass.sh` (the one pass over the doors through the
  merged tree; `new` = `ext/` points at the final worktree; its logs
  are `logs/fin_*` and the `*_new.log` of `batch1.sh`;
  `logs/fin_md5_before.txt` / `fin_md5_after.txt` are the frames'
  fingerprints before and after), `mb_point_oldglow.py` (D6),
  `run.sh cloudnow ...` (an export of claude-cloud 2eeb421 in
  `cloudnow/`, for the sheet's middle column), `sheet_fin.py` (the
  sheet), `t.sh <modules>` (test modules of the worktree, logs in
  `out/`).
