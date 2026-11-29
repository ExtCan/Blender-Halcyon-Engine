# Shaders and the converters

Read this before building or converting a material. Halcyon shades from
the node wired into Material Output > Surface. It evaluates Blender's
own shader nodes too, so an unconverted Principled material renders; the
five master nodes below are how a material takes on a period look.

## Contents

- Which master for which job
- The Halcyon Shader
- The Console Emulation Shader
- The Anime Shader and the Cartoon Shader
- The BI Material
- The converters
- Pre-made materials (templates)
- Scene-wide shading switches

## Which master for which job

| Node `bl_idname` | Label | Use it for |
| --- | --- | --- |
| `HALCYON_ShaderNode` | Halcyon Shader | the general material: 22 classic models on one node |
| `HALCYON_ConsoleShaderNode` | Console Emulation Shader | a period machine's own light unit and combiner |
| `HALCYON_AnimeShaderNode` | Anime Shader | Japanese cel: tone bands, game-texture decodes, ramps |
| `HALCYON_CartoonNode` | Cartoon Shader | Western cel: paint, one shadow tone, an era |
| `HALCYON_BIMaterialNode` | BI Material | Blender Internal 2.79's material panel as a node |

All five have one output (`Surface`) to link into Material Output >
Surface. Menus are node properties; colours and amounts are input
sockets set by name (`node.inputs['Diffuse Color'].default_value`).
`python scripts/halcyon_names.py find node HALCYON_AnimeShaderNode`
prints every property and socket of a node.

## The Halcyon Shader

`node.model`, 22 values: `LAMBERT`, `GOURAUD`, `FLAT`, `PHONG` (default),
`BLINN_PHONG`, `BLINN`, `COOK_TORRANCE`, `OREN_NAYAR`, `MINNAERT`,
`WARD`, `ANISOTROPIC`, `METAL`, `STRAUSS`, `MULTI_LAYER`, `TOON`,
`TRANSLUCENT`, `CONSTANT`, `WIREFRAME`, `BI_COOKTORR`, `BI_PHONG`,
`BI_BLINN`, `OREN_NAYAR_BLINN`.

- `GOURAUD` and `FLAT` are shading *rates* (per vertex, per face) as much
  as models: pick them for the faceted or vertex-lit look.
- `CONSTANT` is unlit colour; `WIREFRAME` draws edges (`node.wire_size`).
- `TOON` uses `node.toon_steps` and the `Toon Size` / `Toon Smooth`
  sockets.

Sockets used most: `Diffuse Color`, `Diffuse Level`, `Specular Color`,
`Specular Level`, `Glossiness` (a Phong exponent, 0.5 to 8192),
`Roughness` (the microfacet models), `Metalness`, `Ambient`,
`Self-Illumination` (a colour: emission), `Opacity`, `IOR`, `Reflection`
(needs `scene.halcyon.raytrace` or environment reflection), `Normal`,
`Bump Strength`, `Fresnel`, `Rim Light` / `Rim Amount`, `Matcap`,
`Vertex Color` / `Vertex Color Mix`. A socket the chosen model does not
read is hidden, not removed.

See `blender-python.md` for the tested recipe that makes one and links a
texture into it.

## The Console Emulation Shader

`node.console` picks the machine: `PS1`, `PS2`, `PSP`, `N64`, `GAMECUBE`,
`DREAMCAST`, `SATURN`, `DS`, `MODEL2`, `MODEL3`, `SYSTEM22`, `PC_FIXED`,
`PCX`, `MEGADRIVE`, `SUPERFX`, `JAGUAR`, `THREEDO`, `RENDERWARE`. Each
machine has its own type menu on the node, for example `ps1_type`
(`GOURAUD`, `FLAT`, `RAW`), `n64_type` (`MODULATE`, `DECAL`, `SHADE`,
`BLENDRGBA`, `VERTEX`), `dc_type`, `ps2_type`, `psp_type`, `sat_type`,
`gc_type`, `rw_type` with `rw_platform`.

- `node.rate`: `MACHINE` (default: the machine's own rate), `SCENE`,
  `VERTEX`, `FACE`.
- `node.light_limit`: when True the material is lit by the machine's own
  number of lights, whatever the scene's Light Limit says.
- Sockets: `Diffuse Color`, `Diffuse Level`, `Specular Color`,
  `Specular Level`, `Glossiness`, `Ambient`, `Self-Illumination`,
  `Opacity`, `Normal`, `Vertex Color`, `Reflection`, and per-machine
  extras that appear with the machine (`Prelit Color`, `Night Color`,
  `Env Map`, ...).

This node is half of a console look. The other half is the render
preset (resolution, colour depth, dither, texture filter, fog):
`presets-consoles.md`.

## The Anime Shader and the Cartoon Shader

Anime Shader properties: `style` (`CUSTOM`, `MOVIE_80S`, `TV_80S`,
`OVA_80S`, `TV_90S`, `DIGITAL_00S`, `MODERN_20S`), `compat` (`GENERIC`,
or a game pipeline's texture decode: `ARCSYS`, `DBFZ`, `KAKAROT`,
`SPARKING`, `GENSHIN`, `ZZZ`), `tones` (`TWO`, `THREE`), `light_source`
(`SCENE`, `CAMERA`, `WORLD`). Sockets: `Diffuse Color`, `Shadow 1 Color`
/ `Threshold` / `Softness`, `Shadow 2 ...`, `Shadow Ramp`, `Specular
Size`, `Rim Color`, `Self-Illumination` with `Emission Strength`,
`Opacity`, `Normal`, the `Hair Shine ...` group, `Line Color`.

Cartoon Shader properties: `era` (`CUSTOM`, `GOLDEN_40S`, `UPA_50S`,
`XEROX_60S`, `SATURDAY_70S`, `FEATURE_90S`, `TV_90S`, `NOIR_40S`,
`FLAT_10S`, `INK_N_PAINT`), `shadow_mode` (`TRANSPARENT`, `PAINTED`,
`NONE`), `light_source`. Sockets: `Paint Color`, `Shadow Color`,
`Shadow Amount`, `Shadow Threshold`, `Highlight Color`, `Rim Color`,
`Self-Illumination`, `Opacity`.

Setting `style` or `era` writes that look's values into the sockets.

**The ink line is a render setting, not part of the shader.** A cel look
wants it on:

- `scene.halcyon.outline = True`, `outline_width` (pixels, 1 to 8),
  `outline_color`; which edges: `outline_objects`, `outline_depth`,
  `outline_normals`, `outline_materials`; `ink_style` (`CLEAN`, `BRUSH`,
  `PENCIL`).
- Per material: `material.halcyon.ink_mode` (`INHERIT`, `ON`, `OFF`),
  `ink_use_color` with `ink_color`, `ink_width`.

The film side of a cel look (stock, grain, shooting on twos) is on
`scene.halcyon.film_*`; the fifteen Cel & Film render presets set it up
(`python scripts/preset_dump.py --category CEL`).

## The BI Material

Blender Internal's panel as one node: `diff_shader` (`LAMBERT`,
`OREN_NAYAR`, `TOON`, `MINNAERT`, `FRESNEL`), `spec_shader` (`COOKTORR`,
`PHONG`, `BLINN`, `TOON`, `WARDISO`), `shadeless`, `use_transparency`
with `transp_mode`, `use_mirror`, ramps, `light_group`. Sockets carry
2.79's names: `Color`, `Intensity`, `Specular Color`, `Specular
Intensity`, `Hardness`, `Emit`, `Ambient`, `Alpha`, `Mirror`. It is what
the legacy importer (`bpy.ops.halcyon.append_legacy`) builds from a 2.79
file; pair it with the `BLENDER_INTERNAL` render preset.

## The converters

Three operators rebuild existing materials around a master and relink
what fed the old shader: Base Color into Diffuse Color (or Paint Color),
the normal chain into Normal, alpha into Opacity, emission into
Self-Illumination.

| Operator | Builds | Arguments |
| --- | --- | --- |
| `halcyon.convert_materials` | Halcyon Shader | `scope`, `model` (`'AUTO'` reads the source; or one of the 22 model names), `keep_original`, `force` |
| `halcyon.convert_to_bi` | BI Material | `scope`, `keep_original`, `force` |
| `halcyon.convert_to_node` | Anime, Cartoon or Console | `target` (`ANIME`, `CARTOON`, `CONSOLE`), `scope`, `style`, `compat`, `era`, `console`, `from_preset`, `keep_original`, `force` |

- `scope`: `ACTIVE` (the active object's active material), `SELECTED`,
  `SCENE`. Use `SCENE` from a script unless one material is the point.
- `keep_original=True` (default) mutes the old shader and leaves it in
  the tree; `False` deletes it.
- A material already on the target is skipped unless `force=True`.
- `from_preset=True` (with `target='CONSOLE'`): build the machine, shader
  type and light limit named by the render preset the Presets menu shows
  (`scene.halcyon.preset`). Set that property before applying the preset
  from a script; `presets-consoles.md` explains why.
- Each conversion prints one `[Halcyon convert]` line per material with
  what was carried and what had no equivalent. Read it.
- Automatic detection reads the source shader. Here a rough Principled
  BSDF (roughness 0.9) became `OREN_NAYAR`, smoother ones `BLINN_PHONG`,
  and one at Metallic 1 became `METAL`; per the README, Glass becomes
  Blinn and Toon becomes Toon, and roughness turns into Glossiness.
- **A factory-fresh material converts itself.** Under this engine, a new
  material nobody has edited (the two default nodes, default values) is
  turned into a Halcyon Shader material by the add-on on the next
  depsgraph update. `convert_materials` then reports "already uses the
  Halcyon Shader". Anything edited is left alone.

```python
# recipe: bpy
import numpy as np

def principled(name, colour, rough, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*colour, 1.0)
    b.inputs['Roughness'].default_value = rough
    if image:
        t = m.node_tree.nodes.new('ShaderNodeTexImage')
        t.image = image
        m.node_tree.links.new(t.outputs['Color'], b.inputs['Base Color'])
    return m

# a checker image for the floor
img = bpy.data.images.new('checker', 64, 64)
px = np.zeros((64, 64, 4), np.float32)
px[..., 3] = 1.0
yy, xx = np.mgrid[0:64, 0:64]
on = ((xx // 8 + yy // 8) % 2) == 0
px[on, :3] = (0.9, 0.8, 0.2)
px[~on, :3] = (0.2, 0.2, 0.6)
img.pixels.foreach_set(px.ravel())

for ob, mat in ((floor, principled('Floor', (0.5, 0.6, 0.5), 0.9, img)),
                (ball, principled('Ball', (0.9, 0.3, 0.15), 0.3)),
                (box, principled('Box', (0.2, 0.4, 0.9), 0.5))):
    ob.data.materials.clear()
    ob.data.materials.append(mat)
render('principled')                          # Blender's nodes render unconverted

# 1. Principled -> Halcyon Shader, textures relinked
bpy.ops.halcyon.convert_materials(scope='SCENE')
tree = bpy.data.materials['Floor'].node_tree
m = master(bpy.data.materials['Floor'])
assert m.inputs['Diffuse Color'].links[0].from_node.bl_idname == 'ShaderNodeTexImage'
print('Floor is now', m.model, '; old shader muted:', tree.nodes['Principled BSDF'].mute)
render('converted')

# 2. the same materials -> Anime Shader, 90s TV style, with the ink line
bpy.ops.halcyon.convert_to_node(target='ANIME', scope='SCENE', style='TV_90S', compat='GENERIC')
anime = master(bpy.data.materials['Ball'], 'HALCYON_AnimeShaderNode')
assert anime.style == 'TV_90S'
hs.outline = True
hs.outline_width = 2
render('anime')

# 3. -> Cartoon Shader
bpy.ops.halcyon.convert_to_node(target='CARTOON', scope='SCENE', era='GOLDEN_40S')
assert master(bpy.data.materials['Ball'], 'HALCYON_CartoonNode').era == 'GOLDEN_40S'
render('cartoon')

# 4. -> Console Emulation Shader as a Nintendo 64
hs.outline = False
bpy.ops.halcyon.convert_to_node(target='CONSOLE', scope='SCENE', console='N64')
console = master(bpy.data.materials['Ball'], 'HALCYON_ConsoleShaderNode')
print(console.console, console.n64_type)
assert console.console == 'N64'
render('console')
```

The panel's menus that feed these arguments are scene properties
(`scene.halcyon.convert_detection`, `convert_model`,
`convert_anime_style`, `convert_anime_compat`, `convert_cartoon_era`,
`convert_console`); a script passes the values straight to the operator.

After several conversions with `keep_original=True` a tree holds every
earlier master, muted. The one linked to Material Output is the one that
shades.

## Pre-made materials (templates)

114 templates in `templates.TEMPLATES` (families: `python
scripts/halcyon_names.py find template`). From a script call
`templates.build(mat, key)`, which returns `(ok, message)`; the operator
`halcyon.material_template` needs a node editor. The tested call is in
`blender-python.md`.

## Scene-wide shading switches

- `scene.halcyon.default_model`: the model for a material whose tree does
  not choose one. Console presets set it to the machine's light unit
  (`PS1_MODULATE`, `N64_COMBINE`, ...). A material on a Halcyon Shader
  names its own model and ignores this.
- `scene.halcyon.force_model`: overrides every material for the render
  (`NONE` to switch off). The quick way to see a whole scene flat, as
  wireframe, or under one console's lighting without converting anything.
- `scene.halcyon.shading_rate`: `PIXEL`, `VERTEX`, `FACE`.
- `scene.halcyon.material_override = 'CLAY'` with `override_color`: a
  clay render.
