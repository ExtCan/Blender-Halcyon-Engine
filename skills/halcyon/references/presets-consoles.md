# Console and period presets: "make this look like a PS1 game"

Read this before applying a render preset or answering "make it look
like <machine>". A period look in Halcyon is two things, and both are
needed:

1. **A render preset** on the scene: resolution, pixel scale, colour
   depth, dither, texture filter, vertex snapping, fog, the light limit.
2. **Materials that use the machine's light unit**: the Console
   Emulation Shader, built by *Convert to Game*. A material on the
   ordinary Halcyon Shader keeps its own Phong or Blinn under any preset.

## Contents

- Finding a preset
- Applying one
- The whole look, tested
- What a preset leaves alone
- After the preset: the usual fixes
- Not consoles: software, computers, video, cel

## Finding a preset

121 presets in eight categories. Do not recite them from memory:

```bash
python scripts/preset_dump.py --category CONSOLE    # 30 machines, one line each
python scripts/preset_dump.py --category ARCADE
python scripts/preset_dump.py --show PSX            # every setting it writes
python scripts/preset_dump.py --diff PSX N64        # what separates two looks
python scripts/preset_dump.py --categories
```

The asks that come up most:

| Ask | Preset key | Console node `console` |
| --- | --- | --- |
| PlayStation / PS1 | `PSX` (`PSX_HIRES` for 512x240) | `PS1` |
| Nintendo 64 | `N64` | `N64` |
| Dreamcast | `DREAMCAST` (`NAOMI` for the arcade board) | `DREAMCAST` |
| PSP | `PSP` | `PSP` |
| Saturn | `SATURN` | `SATURN` |
| PlayStation 2 | `PS2`, `RENDERWARE_PS2`, `GTA_PS2` | `PS2`, `RENDERWARE` |
| GameCube / Wii | `GAMECUBE`, `WII`, `RENDERWARE_GC` | `GAMECUBE`, `RENDERWARE` |
| Nintendo DS | `NDS` | `DS` |
| Xbox | `XBOX`, `RENDERWARE_XBOX` | `PC_FIXED` (Direct3D fixed function), `RENDERWARE` |
| Star Fox / Super FX | `SUPERFX` | `SUPERFX` |
| 3dfx PC | `VOODOO`, `VOODOO2` | `PC_FIXED` |

The third column is what *From Preset* builds; `preset_dump.py --show
KEY` prints the exact hint (`console_node`). Ten console and arcade
presets carry no hint (`GAME_BOY`, `SNES`, `NEO_GEO`, `MODEL1`,
`ATARI_VECTOR` and others): for those *From Preset* falls back to the
`console` argument, so use the render preset alone or pick a machine.

## Applying one

```python
scene.halcyon.preset = 'PSX'             # the Presets panel's menu
bpy.ops.halcyon.apply_preset()           # applies the menu's choice; reset=True by default
```

`bpy.ops.halcyon.apply_preset(preset='PSX')` applies the same settings
**without** moving the menu. *Convert to Game > From Preset* reads the
menu (`scene.halcyon.preset`), not the settings, so a script that passes
the key as an argument and then converts "from the preset" gets the
machine of whatever the menu still says. Set the menu, as above.

What it does, in order: resets every Halcyon render setting to its
default (so presets never accumulate), writes the preset's values,
copies the preset's resolution and pixel aspect into `scene.render`
(resolution percentage to 100), and points `scene.halcyon.convert_console`
at the machine. It does not touch the device, threads, seed, render
region or any material, lamp or world.

So: **apply the preset first, then your own settings.** Anything set
before it is wiped.

Headless: `halcyon.presets.library.apply_preset(settings, key)` does the
same to a `RenderSettings`.

## The whole look, tested

```python
# recipe: bpy
import bmesh

# 0. geometry a console could draw: no polygon bigger than the screen.
#    The floor is one 20-unit quad; cut it into a 24 x 24 grid.
bm = bmesh.new()
bm.from_mesh(floor.data)
bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=23, use_grid_fill=True)
bm.to_mesh(floor.data)
bm.free()

# 1. the preset: set the menu, then apply it
hs.preset = 'PSX'
bpy.ops.halcyon.apply_preset()
r = scene.render
print(r.resolution_x, r.resolution_y, hs.output_scale, hs.color_depth, hs.dither,
      hs.default_model, hs.max_lights, hs.convert_console)
assert (r.resolution_x, r.resolution_y) == (320, 240)
assert hs.default_model == 'PS1_MODULATE' and hs.max_lights == 3 and hs.convert_console == 'PS1'

# 2. the materials: Convert to Game > From Preset, whole scene
bpy.ops.halcyon.convert_to_node(target='CONSOLE', scope='SCENE', from_preset=True)
node = master(ball.active_material, 'HALCYON_ConsoleShaderNode')
print(node.console, node.ps1_type, node.light_limit)
assert node.console == 'PS1' and node.light_limit
render('psx_preview')                    # as shipped: 106x80 enlarged 3x into 320x240

# 3. the machine's own 320x240 pixels
hs.output_scale = 'NONE'
render('psx')

# the same scene as another machine: menu, apply, convert again
hs.preset = 'N64'
bpy.ops.halcyon.apply_preset()
bpy.ops.halcyon.convert_to_node(target='CONSOLE', scope='SCENE', from_preset=True, force=True)
node = master(ball.active_material, 'HALCYON_ConsoleShaderNode')
print(node.console, node.n64_type, node.light_limit, hs.max_lights)
assert node.console == 'N64' and node.light_limit and hs.max_lights == 7
hs.output_scale = 'NONE'
render('n64')
```

`scripts/blender_render.py --preset PSX --game` is the same two steps
from the command line.

To try a look without converting anything, set
`scene.halcyon.force_model` to the preset's `default_model` (for `PSX`,
`'PS1_MODULATE'`): every material is shaded by the machine's unit for
that render, textures and colours kept.

## What a preset leaves alone

- **The output size in pixels.** With Pixel Scale (`output_scale` `2X`,
  `3X`, `4X`) the engine renders at 1/N and enlarges with nearest
  neighbour, so the file stays `scene.render`'s size. `PSX` is 320x240
  with `3X`: the console prints `rendering 106x80`. That is the preset as
  shipped, a chunky preview. For the machine's true 320x240 pixels set
  `hs.output_scale = 'NONE'`; for a large crisp upscale keep `NONE`,
  render 320x240 and enlarge the file afterwards with nearest neighbour,
  or set `scene.render.resolution_x/y` to 960x720 and keep `3X`.
- **Textures.** The preset sets the filter (`tex_filter`), perspective
  correction (`tex_perspective`), a size limit (`tex_max_size`, 64 on the
  N64) and texel format. It cannot make a 4K texture look period beyond
  that: `tex_max_size` is the dial.
- **Geometry.** The machines' limits act on what is there. Under the
  PlayStation presets a polygon larger than 1023 x 511 pixels on screen
  is not drawn, and one that crosses the near plane is rejected whole
  (`near_clip_mode = 'REJECT'`): a floor that is one big quad vanishes,
  half at the preview scale and entirely at full size. Subdivide large
  polygons, as the games did. This was reproduced here and is the first
  thing to check when geometry is missing after a preset.
- **Lamps.** Most console presets switch shadows off and set a small
  Light Limit with mode `FIRST`.

## After the preset: the usual fixes

| Symptom | Cause | Fix |
| --- | --- | --- |
| The floor or a wall is missing | a polygon too big for the machine, or crossing the near plane | subdivide it; or `hs.near_clip_mode = 'CLIP'` and `hs.depth_sort = 'ZBUFFER'` (no longer the machine) |
| Distant things are one flat colour | the preset's fog ends before the scene does (`PSX`: 6 to 24 units) | `hs.fog_start`, `hs.fog_end`, or `hs.fog = False` |
| Very blocky, lower than the machine's resolution | Pixel Scale divides the render | `hs.output_scale = 'NONE'` |
| A lamp does nothing | dropped by the Light Limit | `hs.max_lights`, or reorder; see `lights-shadows.md` |
| No shadows | the preset sets `shadows = False` | `hs.shadows = True` (not period for most machines) |
| Looks like the same Phong as before | materials not converted | `convert_to_node(..., from_preset=True)` or `hs.force_model` |
| *From Preset* built the wrong machine | the Presets menu was not set | `hs.preset = key` before applying |
| Smooth, not wobbly | vertex snapping needs motion to show | render an animation; `hs.vertex_snap`, `hs.vertex_snap_grid` |

The console's fog note (`100% of the covered frame sits at or past Fog
End ... renders as PURE fog colour`) was printed here under the `PSX`
preset on frames that were plainly not all fog. Judge by the picture,
and treat the note as a prompt to look, not as a measurement.

## Not consoles

The same mechanism covers 3D software of the 1990s (`SOFTWARE`: 3D
Studio, LightWave, Bryce, POV-Ray, Blender Internal, ...), home
computers (`PLATFORM`: VGA Mode 13h, Amiga, ...), video (`BROADCAST`:
VHS, PAL, RF), the early web (`WEB`) and cel animation and film (`CEL`).
`VGA_13H` and `PSX` show the engine's character fastest. For the software
presets no material conversion is needed: they set `default_model` and
the renderer's own sampling, shadows and ray depth.
