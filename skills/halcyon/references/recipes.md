# Recipes for the common asks

Each recipe names the calls and points at the tested block that runs
them. Start every Blender recipe from the base in `blender-python.md`
(enable the add-on, select the engine, view transform Raw); start every
headless one from the base in `headless.md`.

Before finishing any of them: read the console output for `[Halcyon]`
notes, and look at the picture.

## "Make this look like a PS1 / N64 / Dreamcast / PSP game"

1. Geometry first: subdivide large polygons (floors, walls). The
   PlayStation presets drop polygons bigger than the screen or crossing
   the near plane.
2. `scene.halcyon.preset = 'PSX'` (`N64`, `DREAMCAST`, `PSP`), then
   `bpy.ops.halcyon.apply_preset()`.
3. `bpy.ops.halcyon.convert_to_node(target='CONSOLE', scope='SCENE', from_preset=True)`.
4. Decide the pixel size: keep the preset's Pixel Scale for a chunky
   preview, or `scene.halcyon.output_scale = 'NONE'` for the machine's
   own resolution.
5. Render; fix fog distances and the Light Limit if the console or the
   picture says so.

Tested block and the table of after-preset fixes: `presets-consoles.md`.
Command line: `scripts/blender_render.py --blend f.blend --preset PSX --game --out psx.png`.
No Blender: `scripts/headless_render.py --sheet PSX N64 DREAMCAST PSP --out consoles.png`.

Several machines side by side from one scene:

```python
# recipe: bpy
import bmesh
import numpy as np

bm = bmesh.new()
bm.from_mesh(floor.data)
bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=23, use_grid_fill=True)
bm.to_mesh(floor.data)
bm.free()

def pixels(path):
    img = bpy.data.images.load(path)
    a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)
    bpy.data.images.remove(img)
    return a

tiles = []
for key in ('PSX', 'N64', 'DREAMCAST', 'PSP'):
    hs.preset = key
    bpy.ops.halcyon.apply_preset()
    bpy.ops.halcyon.convert_to_node(target='CONSOLE', scope='SCENE', from_preset=True, force=True)
    hs.output_scale = 'NONE'
    hs.aa_samples = 1                          # keep the sheet quick
    a = pixels(render('sheet_' + key))
    print(key, a.shape[1], 'x', a.shape[0])
    tiles.append(a)

# paste the frames, each at its own size, into one contact sheet
h = max(t.shape[0] for t in tiles)
w = sum(t.shape[1] for t in tiles)
sheet = np.zeros((h, w, 4), np.float32)
sheet[..., 3] = 1.0
x = 0
for t in tiles:
    sheet[:t.shape[0], x:x + t.shape[1]] = t
    x += t.shape[1]
out = bpy.data.images.new('sheet', w, h)
out.pixels.foreach_set(sheet.ravel())
out.filepath_raw = os.path.join(OUT, 'contact_sheet.png')
out.file_format = 'PNG'
out.save()
assert os.path.getsize(out.filepath_raw) > 1000
```

## "Convert my Principled materials"

`bpy.ops.halcyon.convert_materials(scope='SCENE')`. Textures, normal
chains, alpha and emission are relinked; the old shader is kept, muted
(`keep_original=False` deletes it). Read the `[Halcyon convert]` lines
for what had no equivalent. Force one model on everything with
`model='PHONG'` (any of the 22). Tested block: `shaders.md`.

Converting is optional for diffuse materials, which render as they are.
It matters for metals and glass: a Principled at Metallic 1 or a Glossy
or Glass BSDF has no diffuse lobe and renders as a highlight on black
until it is converted (`troubleshooting.md`).

## "Cel-shade this"

1. `bpy.ops.halcyon.convert_to_node(target='ANIME', scope='SCENE', style='TV_90S')`
   for anime, or `target='CARTOON', era='GOLDEN_40S'` for a Western
   cartoon. Styles and eras: `shaders.md`.
2. Ink: `scene.halcyon.outline = True`, `outline_width = 2`.
3. Optional film look: a Cel & Film preset
   (`python scripts/preset_dump.py --category CEL`). Apply the preset
   **before** step 2, since a preset resets render settings (the
   materials are untouched by it).
4. Lighting: one clear key light reads best; the cel masters'
   `light_source` can be `CAMERA` to light from the lens regardless of
   lamps.

Tested block: `shaders.md`.

## "Light with the sky's sun"

1. A world: `scene.world = bpy.data.worlds.new('Sky')`.
2. A sky with a sun: apply a sky preset, then
   `world.halcyon.mode = 'BRYCE'` (or `mode = 'PHYSICAL'`).
3. `world.halcyon.world_light = True`. Aim it with
   `world.halcyon.sun_rotation` and `sun_elevation` (radians).
4. Hide or remove the scene's own key lamp; give the world an ambient
   (`world.halcyon.ambient`) for fill.
5. Shadows: `scene.halcyon.shadow_map_size = 2048`,
   `shadow_samples = 8`.

Tested block, the list of worlds that have a sun, and the console line
that says when none was found: `worlds.md`.

## "Soft shadow from a big lamp"

1. Give the lamp a size: `light.shadow_soft_size` (Point, Spot),
   `light.angle` (Sun), or use an Area lamp (`light.size`).
2. `scene.halcyon.shadow_samples = 16` (1 is always hard).
3. `scene.halcyon.shadow_map_size = 2048`.
4. If the mapped penumbra looks wrong, `scene.halcyon.shadow_default = 'RAY'`.
5. An Area lamp's Power is in watts: hundreds, not single digits.

Do not reach for Softness to do this: it is a constant blur, inert at
Samples 1. Tested blocks: `lights-shadows.md`.

## "Write a custom shader"

1. Write GLSL with `uniform` declarations for the dials, `in` for the
   renderer's inputs (`vPosition`, `vNormal`, `vUV`, `vView`, `iTime`,
   ...), one `out vec4`.
2. `node = tree.nodes.new('HALCYON_CodeNode')`, `node.source = text`,
   `node.compile_source()`; check `node.error` and `node.warn`.
3. Link `node.outputs['Color']` into the Halcyon Shader's
   `Diffuse Color` (lit and shadowed like any material) or
   `Self-Illumination` (glows).

Tested blocks, the input table and the dialect rules: `coded-shader.md`.

## "Render a turntable"

Blender: parent the camera to an empty at the subject, turn the empty,
render each step (tested in `blender-python.md`); or
`scripts/blender_render.py --blend f.blend --turntable 12 --out turn.png`,
which finds the scene's centre and writes `turn_0000.png` onward.

No Blender: `scripts/headless_render.py --turntable 8 --out turn.png`
(tiled) or `--frames-dir frames` (one file per view).

For an animation rather than stills, key the empty's rotation and use
`bpy.ops.render.render(animation=True)`.

## "Render a contact sheet"

Of presets: the block above, or `scripts/headless_render.py --sheet KEY
KEY ...`. Of your own variations headless: render each with
`HR.render_frame`, convert with `HR.to_bytes`, tile with
`HR.tile(images, cols)`, write with `HR.write_png` (`headless.md`).

## "Show me what a setting does"

Render the demo scene twice without Blender and compare:

```bash
python scripts/headless_render.py --set dither=BAYER4 --set color_depth=8 --out a.png
python scripts/headless_render.py --out b.png
python scripts/halcyon_names.py find dither          # the names and values available
```

## "Why does my render look wrong?"

`troubleshooting.md`, then `bpy.ops.halcyon.diagnostics()`.
