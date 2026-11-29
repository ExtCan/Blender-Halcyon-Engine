---
name: halcyon
description: Make pictures with Halcyon, the retro-console-style render engine add-on for Blender (ExtCan/Blender-Halcyon-Engine, engine id HALCYON_RENDER). Use whenever the user mentions Halcyon, or wants a Blender scene to look like a PS1, N64, Dreamcast, Saturn, PSP, PS2, arcade board, VGA-era game or 1990s 3D package with a real engine, not a filter; asks about its render presets, To Game (Console), the Halcyon / Anime / Cartoon / BI / Console shaders and material converters, cel shading, lamps, shadow Samples and Softness, Area lamps in watts, World Light, Bryce skies, cube map worlds, Volumetric Lights, the Coded Shader (GLSL / HLSL), Halo node, terrain tool, passes, render region, Worker Processes or CPU / GPU devices; wants it scripted in Blender Python (scene.halcyon, light.halcyon, world.halcyon, HALCYON_ nodes, bpy.ops.halcyon) or rendered headless without Blender; or needs a Halcyon render troubleshot (a lamp suddenly dim, hard shadows, black surfaces, a missing beam, the GPU falling back to the CPU).
---

# Halcyon

Halcyon is a render engine add-on for Blender 5.1+ that draws frames the
way 1990s software and hardware did. This skill is for getting a picture
made with it: set up the scene, choose and tune the features, script it,
render, and explain what went wrong when it does.

The engine has about 420 render settings, 80 node types and 121 presets,
and its 1.92 release changed what several lamp and shadow dials mean.
Memory of other renderers, or of older Halcyon, is the main source of
wrong answers here. Work from the files below and from the source, and
run things.

## First: which road

| Situation | Road | Read |
| --- | --- | --- |
| A Blender you can drive (an MCP connection, `blender -b`, `pip install bpy`) | Blender Python | `references/blender-python.md` |
| No Blender, or a quick preview / batch / "what does this setting do" | pure Python + NumPy on the source tree | `references/headless.md` |
| The user is at Blender's interface and wants guidance | explain with panel names, give the property paths | the feature file below |

This skill is separate from the add-on and carries no copy of it. Both
scripted roads need Halcyon itself: the add-on enabled in the user's
Blender, or its source tree on disk. Find the tree before running a
script:

1. Ask for, or look for, a clone of `ExtCan/Blender-Halcyon-Engine` or
   the add-on folder Blender installed (`.../extensions/user_default/halcyon_render`
   or `.../scripts/addons/halcyon`).
2. If there is none, clone it:
   `git clone --branch 1.92 https://github.com/ExtCan/Blender-Halcyon-Engine`
   (1.92.0 is the version this skill was verified against).
3. Pass it to every script as `--repo PATH`, or set `HALCYON_REPO=PATH`
   once. The scripts never look round their own folder; with no path
   they try the current directory, the folders above it and Blender's
   install locations, and otherwise stop with a sentence saying so.

New to Halcyon, installing, or choosing CPU or GPU:
`references/orientation.md`.

## Reference files: read the one for the job before acting

| File | Read it before |
| --- | --- |
| `references/orientation.md` | explaining what Halcyon is, installing, the devices, what is unverified |
| `references/blender-python.md` | writing any `bpy` code: the tested base scene, where settings live, operator context traps, console lines |
| `references/headless.md` | rendering without Blender: the tested base, scenes as data, post chain |
| `references/presets-consoles.md` | "look like a PS1 / N64 / ..." or any render preset |
| `references/shaders.md` | building or converting materials; cel shading; the five master nodes |
| `references/lights-shadows.md` | touching a lamp, shadows, Area lamps, beams, caustics, the Light Limit |
| `references/worlds.md` | skies, sky presets, World Light, HDRI, cube maps, the ground plane |
| `references/coded-shader.md` | writing GLSL / HLSL for the Coded Shader node |
| `references/mapping.md` | projecting textures without UVs (Projector, Tri-Planar, Hex Grid) |
| `references/halo.md` | glows, sparks, star sprites, point clouds |
| `references/terrain.md` | landscapes |
| `references/passes.md` | compositing passes, multilayer EXR |
| `references/region.md` | rendering part of a frame |
| `references/performance.md` | slow renders, Worker Processes, CPU against GPU |
| `references/recipes.md` | the common asks, step by step |
| `references/troubleshooting.md` | any "why does it look like this", above all after an update |
| `references/names.txt` | looking a name up with grep when no source tree is at hand (1.92.0) |
| `references/verification.md` | what was run, where, and what could not be checked |

## Scripts

All are in this skill's `scripts/` folder and need only Python and NumPy
unless noted. Each takes `--repo PATH` (or reads `HALCYON_REPO`) for the
Halcyon source tree, as described above.

| Script | Use |
| --- | --- |
| `halcyon_names.py find <words>` | the exact property, enum values, default, range, node sockets, operator arguments. **Use this instead of guessing a name.** `check FILE` verifies the names a document or script uses; `dump` prints the whole table |
| `preset_dump.py` | every preset with its key settings; `--category CONSOLE`, `--show PSX`, `--diff PSX N64` |
| `headless_render.py` | a still, a sheet of presets or a turntable of the demo scene with no Blender; `--set NAME=VALUE` for any setting |
| `blender_render.py` | render a `.blend` with Halcyon in real Blender from the command line: preset, *To Game*, converters, `--set`, turntable, passes (needs Blender or `pip install bpy`) |
| `check_recipes.py` | re-run every recipe in `references/` (bpy ones need `--python` with bpy) |
| `hboot.py` | `hboot.load()` makes the source tree importable as `halcyon` |

## Rules that prevent most mistakes

1. **Never invent a name.** Property paths, enum values, node
   `bl_idname`s, socket names and operator ids come from
   `halcyon_names.py` or `names.txt`. A wrong enum string raises; a wrong
   attribute on a headless dataclass is silently ignored, which is worse.
2. **Select the engine and the display**: `scene.render.engine =
   'HALCYON_RENDER'` and `scene.view_settings.view_transform = 'Raw'`.
3. **Resolution, lamp colour, power and size are Blender's own
   properties.** Halcyon's groups (`scene.halcyon`, `light.halcyon`,
   `world.halcyon`, `material.halcyon`) hold the rest.
4. **A preset resets every render setting.** Preset first, your values
   after. Set `scene.halcyon.preset` and call `apply_preset()` with no
   argument when *To Game > From Preset* follows.
5. **A console look is a preset plus converted materials** (or
   `force_model`), on geometry without screen-sized polygons.
6. **Soft shadows come from the lamp's size with Samples above 1.**
   Samples 1 is hard for every lamp; Softness is a small constant blur.
7. **A new Area lamp's Power is watts.** Hundreds, not single digits.
8. **A sky preset does not set the sky mode.** Set `world.halcyon.mode`
   too. World Light needs a world that has a sun.
9. **After changing a Coded Shader's source, call
   `node.compile_source()`** and read `node.error` and `node.warn`.
10. **Read the console after every render.** `[Halcyon]` lines name
    dropped lamps, coarse shadow maps, fog that swallowed the frame, a
    World Light that found no sun, and why the GPU device ran on the CPU.
11. **Look at the picture before reporting.** A render that finished is
    not a render that is right.

## Working method

1. Find out what picture is wanted and which road is open.
2. Read the reference file for each feature involved. They are short and
   every recipe in them has been run.
3. Start from the tested base scene or the user's own file; change one
   thing at a time when tuning a look.
4. Render small first (320x240, Samples 1 or 2), read the console, view
   the image, then raise quality.
5. When something looks wrong, go to `references/troubleshooting.md`
   before changing settings at random; then `bpy.ops.halcyon.diagnostics()`.

## Being straight with the user

- The CPU device is the reference. The GPU device falls back to it per
  frame with a console note, and **no hardware GPU has verified the 1.92
  lighting work**; a background Blender has no GPU at all. Do not promise
  GPU results you have not seen.
- Some behaviour can only be shown in a live Blender window (viewport,
  panels, Ctrl+B in a free view, real drivers). The changelog's "Only
  Blender can show" section lists them. Say when the user is in that
  territory.
- Mapped soft shadows have known limits; traced shadows are the way out.
- If a recipe here fails against a newer Halcyon, trust the source: run
  `halcyon_names.py find` and `check_recipes.py`, and tell the user the
  skill was written for 1.92.0.
