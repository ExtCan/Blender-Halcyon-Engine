# R254 -- old-files (a file made before the round renders the frame it rendered)

Findings NEUT-1, NEUT-2, NEUT-3, NEUT-4, NEUT-5 (lens neutrality) and L1
(lens code-gpu-export) of the second review, all reproduced on the tree
this package forked from (31aa3f1) before anything was changed, plus one
defect of the same family found on the way (7).

Two units moved in R254: an Area lamp's Power (native) and the visible
beam (spot-beam), and with the beam the rule that a lamp with a beam
throws no Light Shafts. `light_units.py` is what keeps an older file on
the units it was lit with. It covered File > Open; the reviewers found
the doors it did not cover. They are closed here by ONE state machine,
described in the module's docstring, not by six patches:

- **the stamp** `scene.halcyon.light_units_version`: this scene has been
  sorted (as before);
- **a lamp's stored `area_power`**: its units have been decided (as
  before);
- **the mark** `scene.halcyon.beam_lamp_shafts` (new, the one new
  property): this scene is one of an older file whose beams were kept.
  Its VALUE is a render setting (`RenderSettings.beam_lamp_shafts`: the
  lamps with a beam go on throwing their Light Shafts); that it is STORED
  at all, on or off, is what the sort reads (`light_units.beams_kept`).

Every door sorts exactly the scenes and lamps that came in through it,
once: load, link (every load and every import), append, the add-on
enabled over an open file, undo / redo after that, and save.

Evidence is real Blender 5.2.2 in background mode (CPU F12 through the
real add-on, 160x120, float frames; "codes" are 8-bit levels, "px" are
pixels more than 2 codes off, of 19200) on files BUILT BY THE OLD TREE
87489e1, opened through four trees: the old one (control), the frozen
f4e373e the review read, the fork point 31aa3f1 and this one. The UI
doors (undo / redo) ran under xvfb. f4e373e and 31aa3f1 agree on every
number below (`light_units.py` is byte-identical in both), so "before"
means either. The machine was shared and busy throughout (load 4 to 20);
nothing here is a timing except the last table.

| older file | before (f4e373e = 31aa3f1) | this tree | this tree, saved + reopened |
|---|---|---|---|
| Spot, Volumetric 0.004 | 2 codes, 0 px | bitwise | bitwise |
| Spot, Volumetric 0.02 | 38 codes, 385 px | bitwise | bitwise |
| Spot, Volumetric 1, Beam Density trimmed to 0.02 | 255 codes, 2338 px, mean 0.14373 -> 0.12697 | bitwise | bitwise |
| Area beam (Volumetric 3, Density 8, Distance 10) | 255 codes, 1040 px, mean 0.06030 -> 0.03661 | 4 codes, 22 px; bitwise with Shadows off | bitwise |
| Sun's shafts only, Volumetric Lights on | frame bitwise, but Density -> 631.655 and a console line | bitwise, Density 1, no line | bitwise |
| shot file, Spot LINKED | 255 codes, 7577 px, mean 0.12759 -> 0.01856 | bitwise | bitwise |
| shot file, Area lamp LINKED | 255 codes, 2022 px, mean 0.06030 -> 0.02694 | 4 codes, 22 px; bitwise with Shadows off | bitwise |

The 4 codes on 22 px of the Area files are the sized lamp's mapped
shadow lookup (declared by map-soft): with Shadows off the same files
are bitwise the old frame, and before this package they were 255 codes
on 1018 px with Shadows off too. The beam's own cone-law change
(spot-beam 5) does not show on these files: f4e373e's residue was the
dropped shafts alone, which is why the Spot files land bitwise.

Sheet for the user:
`/tmp/claude-0/-home-user-Blender-Halcyon-Engine/1c5e906d-b1ee-5f5f-923e-25adb13f5e76/scratchpad/wt/old-files/out/old_files_before_after.png`
(the Area-beam file and the Volumetric-near-1 file; the old frame, the
frame before this fix, the frame after).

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
  scenes of a file whose beams it keeps. `shaft_sources` reads the
  setting: with it on, a Spot / Point / Area lamp stays a source while
  beams are drawn. The sort divides an Area lamp's Volumetric by
  2 Distance^2 and the shafts read the slider alone, so an Area lamp's
  strength is put back (`render._kept_area_dial`). The function still
  selects its medium lamps once per call.
- **The Area dial comes back as the float it was.** The dial and the
  stored quotient are both float32, so the plain product misses by one
  step about one time in eight (3.0 at the factory Distance 25 came
  back 3.0000002). `_kept_area_dial` searches the float32 values whose
  quotient IS the stored one and takes the one a person typed (six
  digits or fewer): every typed dial is exact (`dial_probe.py`: 100.0%
  of 60000 three-decimal dials, the plain product 86.3%). A dial
  DRAGGED to an arbitrary float is not improved: exact 89.0% of 20000,
  the plain product's own figure, one float step (1.2e-7 relative) off
  otherwise -- nothing stored can tell the two candidates apart.
- **The panel.** One row, in Render > Lighting > Volumetric Lights,
  drawn only in a scene that carries the mark: "Shafts From Beam
  Lamps". It lets the user switch the old double effect off (and on
  again: the row stays while the mark is stored). A scene made new
  never shows it. The lamp panel's two texts that say "other lamps
  while Volumetric Lights is off" / "(the lamp throws Light Shafts
  only)" are not this package's (ui.py lamp panels): in a kept scene
  with the switch on they are not the whole truth; whoever owns them
  can read `scene.halcyon.beam_lamp_shafts`.
- **Pictures that change.** Older Halcyon files that drew beams: back to
  the old frame (table above). Nothing else: the setting is off for
  every other scene and the function is the same arithmetic there.
- **Proof.** Table above; headless `test_c_kept_scenes_keep_their_shafts`
  (the source list per switch and mark, the dial recovery, the frame
  after post moving by 236 codes with the mark and not at all before
  post, the GPU road handing post the same list under a frame within
  1.0e-5 of the CPU's).

## 2. A beam lamp linked from a library did not count (NEUT-2)

- **What the user saw.** A shot file that links its lamp rig: the beam
  631.65 times dimmer (255 codes on 7577 px), nothing on the console,
  and the same after save + reopen.
- **What was wrong.** `light_units.py: keep_beams` skipped every linked
  lamp (`if hs is None or not _local(la): continue`), so a file whose
  only beam lamp was linked "never drew a beam" and was stamped at
  Beam Density 1.
- **What it does now.** Linked lamps count. A linked Spot or Point lamp
  needs nothing else (the frame is bitwise the same lamp local). A
  linked AREA lamp's Volumetric cannot be saved from the linking file,
  so it is divided at every load, like its 'BI' is written at every
  load -- `sort_linked`, while a local scene carries the mark. The
  value each lamp was left with is remembered ON THE LAMP (a custom
  property, `halcyon_beam_divided`; a linked datablock is never saved
  from the linking file, so the note lives exactly as long as the
  divided dial does): a second sort in one session does not divide
  twice, nor does the add-on disabled and enabled again or updated
  over the open file, and a Library reload, which reads the lamp
  again, is divided again (`vb_reenable.py`: 0.015 after each; with
  the memory in the module, as first written here, the re-enabled
  add-on left the lamp at 7.5e-05).
- **Which library still holds the old dial** (`_old_dial`, read from the
  library's bytes like the stamp): an older Halcyon file (shows
  Halcyon, never sorted) -> yes; sorted and it stores the mark (it
  kept beams of its own, so its own sort divided the dial) -> no;
  sorted without the mark -> an Area lamp on Blender Internal units
  there is an older lamp with the dial it always had -> yes; no stamp
  and no sign of Halcyon (the copy buffer: a partial .blend without a
  scene) -> it says nothing, so a lamp copied and pasted inside a kept
  file is not divided a second time (`vu_paste.py`, under xvfb: the
  pasted Area lamp arrives at 0.015 like its original; a new Spot
  pasted in a new file prints nothing).
  The third case is a library that is RE-SAVED by this version
  while an older shot still links it; the verifier's rule (unsorted
  libraries only) would have made that shot's Area beam 2 D^2 = 200
  times too bright the day the library was saved. Measured on files
  built for it (`vb_relib.py`): the shot is 4 codes / 22 px from the
  old frame before the library is re-saved and after, with the
  library's scene having drawn beams and not.
- **Pictures that change.** Older shot files with linked beam lamps:
  back to the old frame.
- **Proof.** Table above (both linked rows, opened twice);
  `test_b_linked_beam_lamps` (15 checks).

## 3. A file that never drew a beam was rescaled (NEUT-5)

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

## 4. Append of an older Scene or beam lamp (NEUT-4)

- **What the user saw.** File > Append of a Scene from an older beam
  file: beam 631.65 times dimmer (255 codes, 7577 px), and the next
  save stamped it that way. An appended beam lamp: the same, silently.
- **What was wrong.** `light_units.py: sort_import` judged Area lamps'
  units only; an appended unstamped Scene was never passed to
  `keep_beams`, and `save_pre` stamped it as it stood.
- **What it does now.** A local Scene among the import items that
  arrives unstamped from a file that was never sorted is an older
  scene: `keep_beams` runs over the scenes that arrived with the lamps
  their objects use, and they take the stamp. The frame is bitwise a
  plain open of the source file (Spot: bitwise the old frame; Area:
  the same 4 codes), and stable after save + reopen. A lamp of such a
  scene goes with that scene; a lone beam lamp goes with the file it
  joins, when it comes from an older Halcyon file: where that file
  has a kept scene an Area lamp's Volumetric is divided for it, where
  it has none the lamp is named on the console with the factor (no
  dial of the lamp can carry 631.65: the slider stops at 4). An item
  Blender reused from an earlier append
  (`append_action == 'REUSE_LOCAL'`) is not divided twice.
- **Pictures that change.** A scene appended from an older beam file:
  the old frame instead of a dark beam.

## 5. The add-on enabled over an open older file, then one undo (NEUT-1)

- **What the user saw.** Halcyon enabled (or updated) over an open
  older beam file sorts it at once -- outside the undo stack. One
  Ctrl+Z restored Beam Density 1 (Area dial 3, stamp 0), nothing wrote
  them again, and the next save stamped the file: the beam gone for
  good (the saved copy: 255 codes, 7577 px).
- **What was wrong.** `light_units.py: _on_undo` wrote only the lamps'
  'BI' again; `keep_beams` (added by the integration) had no undo
  counterpart, and `_on_save` stamps whatever is open.
- **What it does now.** The late sort (`_late_sort`, from `register` and
  from the pending sort) remembers the scenes it finds unsorted by
  session_uid. `undo_post` / `redo_post` sort again when one of THEM is
  unstamped once more: such a state is from before the add-on came up,
  so the sort is exact on it (Density, the Area dials, the mark, the
  stamp, the 'BI'). Bounded as the verifier required: a scene made
  after the sort is not one of them. Measured under xvfb
  (`vu_undo.py`): after undo 1, redo, undo 2 and save the state reads
  `stamp=1 density=631.655` (Area: `volumetric=0.015 density=5053.24`,
  also for a LINKED Area lamp), the saved copies render the old frame
  (Spot bitwise, Area 4 codes), and the normal session's Scene > New
  with a beam on the new unit stays `stamp=0 density=1` after an undo.
- **Disabled and enabled again.** What the module remembers about the
  open file (the scenes of the late sort, the lamps it set to 'BI',
  what the console was told) is no longer dropped by `unregister`: it
  stays true while the file is open, and a load forgets it. A module
  that is RELOADED (the add-on updated in place) starts without it:
  see Not covered.
- **Also.** A relative library path could not be resolved while the
  add-on registers (`bpy.path.abspath` reads `bpy.data.filepath`, and
  Blender swaps `bpy.data` for a stub then): the late sort could not
  read a linked lamp's library. `_abspath` takes the open file's path
  from the real data there. And a save that comes before a PENDING
  sort's timer now runs that sort first (`_on_save`): the stamp would
  have closed the file to it.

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
  bitwise the old tree's (0.09599 / 0.13725). The kept lamps are named
  on the console once (an import used to say nothing).

## 7. Found on the way: a scene of the same file with the switch off

- **What the user would have seen.** An older file with two scenes that
  share an Area lamp: one draws beams, the other has Volumetric Lights
  off and shows the lamp's Light Shafts. The sort divides the shared
  lamp's dial for the first scene, and the second lost its shafts: 32
  codes on 9399 px, mean 0.05711 -> 0.01756 on the fork tree.
- **What it does now.** `keep_beams` marks every older scene of the file
  it is sorting, not only the ones it rescales (their Beam Density is
  left alone): the lamps are shared by the file. Bitwise the old frame
  (`vb_two.py`).

## Default neutrality

- A file made new with this tree renders bitwise what the fork tree
  renders, in four directions (built by each, opened by the other;
  `vb_newfile.py`: a Spot, a Point, an Area lamp in watts and a Sun, all
  with a Volumetric, Volumetric Lights on): the mark is not stored,
  nothing is printed, and the file saved by this tree opens unchanged
  in the fork tree.
- Headless, 18 arrays bitwise between the two trees (`neutral_dump.py`:
  linear frames, frames after post and the shaft source lists of three
  stages, switch off and on).
- No GLSL is emitted or changed (the shaft sources are a list handed to
  post); no plan or light signature moves.
- The one-effect rule of spot-beam 3 stands for every scene that does
  not carry the mark, lamp by lamp (`test_h`).

## Two roads

`shaft_sources` is the one function the CPU road, the GPU road (both
leave `render()` through the same line), the worker pool
(`core/parallel.py`) and the viewport (`preview.py` reads
`scene.last_shafts`) take their sources from. Checked: CPU F12 in real
Blender (everything above); the GPU road through the simulator
(`test_c`: shaded on the device, the same four sources with the Area
lamp at 3, frame within 1.0e-5 of the CPU's). NOT checked in real
Blender: the rendered viewport on a kept scene (it reads the same
list; llvmpipe here falls back to the CPU for most passes).

## Cost (stubs: 2000 lamps, 500 of them linked, 40 scenes; best of 7; alternating the trees three times; load 13.9)

| | fork 31aa3f1 | this tree |
|---|---|---|
| the sort of an older file | 2.4 - 2.7 ms | 4.5 - 8.8 ms |
| the sort of a sorted file | 1.7 - 2.2 ms | 1.8 - 1.9 ms |
| one import (a single Collection item) | 0.02 - 0.03 ms | 1.8 - 2.7 ms |

The sort got slower, not faster: an older file pays a second sweep of
its linked lamps once, and every import pays the sweep of L1 (about a
microsecond per lamp). Nothing on the render path changed.

## Console

Each line is printed once between two loads (`_say` / `_report`): the
undo-time sort and the sweeps after imports repeat nothing.

- `[Halcyon] Beam Density rescaled by 631.65 in <scenes>: the visible
  beam is on the lamp's own radiance scale now, and this file's beams
  keep their brightness. Its Spot, Point and Area lamps keep their
  Light Shafts beside the beam too (an Area lamp's Volumetric was
  divided by 2 Distance^2); Render > Lighting > Volumetric Lights >
  Shafts From Beam Lamps switches those off` -- the first sentence is
  the line as it was.
- `[Halcyon] N Area lamp(s) from before Power Units keep their Blender
  Internal power units: ...` -- as it was, and now also after an append
  or a link.
- `[Halcyon] <lamps>: appended from a file made before the visible
  beam's unit changed. ...` -- new, for a lone appended beam lamp.

## Pins

No existing assertion was changed. `tests/test_render.py`
`test_every_setting_does_what_it_says` gained one A/B row
(`beam_lamp_shafts` must change the frame of the cookie-spot stage with
beams and shafts on), which its accounting demands of every new
setting.

## Tests

`tests/test_r254_old_files.py`, 87 checks in eight tests, one door
each: (a) a Sun is no beam lamp, (b) linked beam lamps, (c) the kept
shafts, (d) append, (e) late enable + undo / redo / undo / save and the
normal session, (f) a pending sort before `save_pre`, (g) the lamps
inside a linked collection, (h) a file made new. Against the fork tree
with the names the tests read shimmed onto the old modules (no
behaviour added; `base_fail.py`): 39 checks fail, in every one of the
eight tests (and (b) stops there at the note a divided lamp carries).

Run and green on this tree: test_r254_old_files, test_r254_native,
test_r254_integration, test_r254_spot_beam, test_r254_flags,
test_r254_world_light, test_r254_falloff, test_r254_ray_road,
test_r254_viewport, test_r253_light_options, test_r253_region,
test_r253_console_presets, test_r253_convert_buttons,
test_r253_compositing, test_r251_texture (one failure, the baseline's:
the 1.89.0 zip is not beside the package), and of test_render:
test_every_setting_does_what_it_says, test_no_setting_lies,
test_new_settings_are_implemented, the preset and tooltip tests,
test_spot_cones_*, test_stock_panels_are_adopted,
test_no_duplicate_definitions. The full suite was not run (the
integrator's).

## Not covered, and why

- A LINKED scene (rendered from the linking file): nothing on it can be
  stored from here; it is left as it arrives.
- An animated Beam Density (the verifier's also-found A1): the F-curve
  writes the dial again at the next frame change. Not in this
  package's findings; `keep_beams` is where it would go.
- A scaled Area lamp's beam in an older file (also-found A2): the
  export's gain, not the sort.
- A preset applied with its reset over a kept scene returns Beam
  Density and the mark to their defaults together (neither is
  preserved, by design: the scene is on the new unit then); its Area
  lamps' divided dials stay divided.
- The user switching "Shafts From Beam Lamps" off in a kept scene with
  Volumetric Lights OFF as well: an Area lamp's shafts then read the
  divided dial (the setting is the only thing the renderer sees).
- A kept shot's Area beam lamp linked from a library that was re-saved,
  had drawn beams itself and then lost its own mark to such a reset or
  to its kept scene being deleted: read as undivided, divided again.
- An Area beam lamp that joins a kept file from a lamp library saved
  under another engine and never sorted: its bytes show no sign of
  Halcyon (`file_marks` reads the engine's name), so its Volumetric is
  left as it is, 2 Distance^2 too strong for the kept scene. The same
  silence is what keeps a pasted lamp from being divided twice, and
  the copy buffer is by far the more common of the two.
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
- A dial dragged to an arbitrary float on an Area lamp of a kept file:
  its shafts' strength is one float step off in 11% of cases (1 above).

## For the integrator

- Register `tests/test_r254_old_files.py` in `tests/run_all.py`.
- New names other packages may read: `scene.halcyon.beam_lamp_shafts`
  (Bool, generated from `RenderSettings.beam_lamp_shafts` with a label
  and a tooltip in `properties.LABELS` / `DESCRIPTIONS`),
  `light_units.beams_kept(scene)`, `light_units.MARK`.
- `ui.py`: one row in `HALCYON_PT_spot_cones.draw`, nothing else. The
  lamp panel's shaft texts (line 1009's row and the "No beam" warning)
  were left to their owner; see 1.
- `core/render.py`: `shaft_sources` and a new private helper directly
  above it, `_kept_area_dial`. Nothing else in the file.
- `light_units.keep_beams(data, scenes=None, lamps=None, divide=None)`
  keeps its one-argument form; `sort_file` gained `scenes=`;
  `sort_import` gained `data=`; new `sort_linked`, `file_holds`,
  `beams_kept`, `file_keeps_beams`.
- The README's old-file paragraph can say: older files that drew beams
  keep their beams and the beam lamps' Light Shafts, through Open,
  Link, Append, and enabling the add-on over an open file.

### CHANGELOG fragment

- **A file made before the update renders the frame it rendered --
  through every door.** The beam's unit and the one-effect rule moved
  in this release, and the load-time sort kept an older file's beams
  only when the file was opened and its lamps were local. Now:
  - *The beam lamps keep their Light Shafts.* An older scene that drew
    beams had the beam and that lamp's shafts from one slider; it lost
    the shafts (up to 255 levels: 39% of the frame's light on an Area
    beam, 12% on a spot at Volumetric 1 with the Density trimmed). Such
    a scene is marked when it is sorted -- Render > Lighting >
    Volumetric Lights > **Shafts From Beam Lamps**, a row that exists
    only there -- and renders the old frame: bitwise for Spot and Point
    lamps, within 4 levels on 22 pixels for an Area lamp (its mapped
    shadow; bitwise with Shadows off). Switch it off for the new rule.
  - *A linked beam lamp counts.* A shot file whose lamp rig is linked
    had its beams 632 times dimmer. A linked Area lamp's Volumetric is
    divided at every load, as its Power Units are written at every
    load, also after its library is re-saved.
  - *Append of an older Scene* keeps its beams before the next save
    stamps it; an appended older beam lamp joins a kept file's unit, or
    is named on the console with the factor its beam lost.
  - *Enabling or updating the add-on over an open older file, then
    Ctrl+Z:* the kept values come back with every undone state, so the
    save that follows stores them (it stored Beam Density 1, for good).
  - *A file whose only Volumetric is a Sun's* never drew a beam and is
    no longer rescaled (its first beam whited out 75% of the frame).
  - *`bpy.data.libraries.load(link=True)` of a collection or a scene:*
    the Area lamps inside it are on Blender Internal units at link
    time, not only after the file is reopened.
  - *Two scenes sharing an Area lamp,* one with the switch off: the
    second keeps the lamp's shafts.
- **Neutral.** A file made new renders bitwise what it rendered; the
  mark is never stored in one, and its panel has no new row.

## Probes

All in
`/tmp/claude-0/-home-user-Blender-Halcyon-Engine/1c5e906d-b1ee-5f5f-923e-25adb13f5e76/scratchpad/wt/old-files/`
(`run.sh old|f4|base|new <script> ...`, `runui.sh` for the xvfb
sessions; the old files in `bl/`, logs in `logs/`):

- `prove_all.sh`: every door below once more through this tree, each
  against the old tree's frame; `logs/prove_all.txt` is its last run,
  on bfa2d2a (the commits after it change this write-up only).
- `vb_open.py <file> <tag> [resave] [noshadow]`, `vcmp.py a.npy b.npy`:
  the table at the top.
- `vb_append.py <file> SCENE|LAMP <tag>`: 4. `vu_paste.py <lamp object>
  [newlamp]` (through `runui.sh`): copy and paste of a beam lamp.
- `vu_undo.py <tag> [newscene plain]` (through `runui.sh`): 5.
  `vb_reenable.py <file>`: the add-on disabled and enabled again, then
  the library reloaded.
- `vl1_probe.py <old.blend> <tag>`: 6.
- `vb_two.py <dir> build|open <tag>`: 7.
- `vb_relib.py <dir> build|resave`: the re-saved library of 2.
- `vb_sunbeam.py`: 3. `vb_newfile.py`, `neutral_dump.py base|new|compare`:
  neutrality. `vb_mark.py`: what `is_property_set` says after each
  write, a save, `property_unset` and a preset's reset, and what the
  panel draws.
- `base_fail.py`: the test module against the fork tree.
- `time_sort.py base|new`: the cost table. `sheet.py`: the sheet.
