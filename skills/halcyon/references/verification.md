# What was run, where, and what was not

This file is the skill's test record. Read it when you need to know how
far a statement in the other files can be trusted, or before telling a
user something "works".

## The set-up

- Halcyon **1.92.0**, the repository's `main` (release tag `1.92` plus
  README pictures), unmodified.
- **Blender 5.2.2 LTS** as the `bpy` Python module (`pip install
  bpy==5.2.2`, Python 3.13), which is real Blender in background mode:
  real node trees, real RNA, the add-on's real export and render engine.
  No window, so no viewport, no panels and no GPU context.
- Plain **Python 3.13 with NumPy 2.5** for the headless road.
- Linux, CPU device throughout.

## What ran

**Every recipe block in `references/`**: 35 blocks, each in a process of
its own, by `python scripts/check_recipes.py --python <python with bpy>`.
25 ran in Blender, 10 headless. Result: `35 passed, 0 failed, 0 not
run`. The blocks assert what the text beside them claims (a soft shadow
differs from a hard one, an Area lamp on the old scale is far brighter,
a beam adds light, World Light lights a lampless scene, a converted
metal gets its colour back, pass sums equal Combined, a region equals
the full frame inside the box, and so on), and their pictures were
looked at.

**Every script**, each with the commands in its docstring:

- `halcyon_names.py dump` under Blender (3,380 lines, bundled as
  `names.txt`) and under plain Python (same property, operator, preset,
  sky, water, template and dataclass lines; fewer node socket lines);
  `find`; `check` and `check --loose` over this skill.
- `preset_dump.py`: the table, `--category`, `--categories`, `--show`,
  `--diff`.
- `headless_render.py`: a still, `--preset`, `--size` with `--set`,
  `--sheet` of six presets, `--sky`, `--turntable` with `--frames-dir`,
  and the two error paths (unknown setting, unknown preset).
- `blender_render.py`: the built-in demo scene with `--save-blend`; a
  `.blend` with `--preset ... --game`; `--convert ANIME` with `--set`;
  `--turntable`; `--passes` to a multilayer EXR; the two error paths;
  and once with the add-on installed as an extension instead of
  registered from the source tree.
- `check_recipes.py`: as above.

**Installing the add-on from a zip of the tree**, both ways, each in a
clean Blender profile: `bpy.ops.extensions.package_install_files` (module
`bl_ext.user_default.halcyon_render`) and
`bpy.ops.preferences.addon_install` + `addon_enable` (module `halcyon`).
Both then selected the engine and rendered.

**Names.** `halcyon_names.py check` verified every full property path
(under `scene.halcyon`, `light.halcyon`, `world.halcyon`,
`material.halcyon` and `object.halcyon_terrain`), node `bl_idname`,
operator id and preset key written in these files against the source:
307 names, all known. Enum values and socket names used in the recipe
blocks are verified by the blocks running (a wrong enum string or socket
name raises in Blender). `check --loose` lists the remaining backticked
identifiers; they were read by eye and are Blender's own names, Python
or GLSL.

**From outside the add-on's repository.** The skill folder was copied
to a directory with no Halcyon tree near it and every script was run
from there with `HALCYON_REPO` (and `--repo`) naming a clone; with
neither, each stops with a sentence saying how to point it at one.

## What was found by running, and is written into the guides

- A sky preset does not set `world.halcyon.mode` (`worlds.md`).
- `halcyon.sky_preset`, `halcyon.material_template` and
  `halcyon.compile_shader` fail their `poll()` from a plain script
  (`blender-python.md` gives the way round each).
- Reading `world.halcyon.sky_preset` returns `''` with an RNA warning.
- `apply_preset(preset=KEY)` does not move the Presets menu, and *Convert
  to Game > From Preset* reads the menu (`presets-consoles.md`).
- Under the PlayStation preset a one-quad floor is not drawn
  (`presets-consoles.md`).
- The fog coverage note printed on PlayStation-preset frames that were
  not all fog.
- A factory-fresh material is converted to the Halcyon Shader by the
  add-on itself (`shaders.md`).
- A Principled BSDF at Metallic 1 renders near black until converted; an
  Emission-only material renders its colour (`troubleshooting.md`).
- A `uniform sampler2D` in a Coded Shader does not take a linked Image
  Texture (`coded-shader.md`).
- Outside a render region, Blender shows the session's previous render.
- Multilayer EXR in Blender 5 needs `media_type = 'MULTI_LAYER_IMAGE'`
  first (`passes.md`).

## What was not run or could not be checked

- **The GPU device on any GPU.** Background Blender has no GPU context;
  a GPU-device render here fell back to the CPU with the console lines
  quoted in `troubleshooting.md`. Nothing in this skill has seen a
  hardware driver.
- **Anything needing a Blender window**: the rendered viewport, Ctrl+B
  in a free view, Camera Frame Only, the panels and their buttons, the
  node editor's Compile button and warning box, *Run Self Test*.
- **Worker Processes at scale.** They ran (two workers, a small frame);
  the speed claim for large frames is the engine's tooltip, not a
  measurement here.
- **Legacy import** (`halcyon.append_legacy`) and the Sparking! ZERO
  importer: no 2.79 file or game export was at hand.
- **Six-file cube maps and `halcyon.cube_load_six`**: only the single
  packed strip was rendered. Real Quake / Half-Life skybox orientation is
  on the changelog's "Only Blender can show" list.
- **HLSL** Coded Shaders: the dialect rules are from the changelog; only
  GLSL sources were compiled and rendered here.
- **Older files.** The statements about how pre-1.92 files load (Area
  lamps set to Blender Internal units, beams rescaled, halo materials
  growing a node) are from the changelog; no older file was opened.
- **Numbers quoted from the changelog** (631.65, 312.5, the 0.06 rad
  cap, the caustics factors, shadow-quality steps) were not re-measured,
  except that the Area lamp and beam directions of change were confirmed.
- **Blender versions other than 5.2.2**, Windows and macOS.
- **Skill triggering.** The description was not put through an automated
  trigger evaluation.
