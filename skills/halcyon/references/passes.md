# Compositing passes

Read this when the user wants passes for the compositor, a depth or
normal pass, or a per-lamp split.

## Switching them on

Each pass is a boolean on `scene.halcyon`, all off by default:

| Property | Pass name in the render result | Kind |
| --- | --- | --- |
| `pass_depth` | `Depth` | data |
| `pass_normal` | `Normal` | data |
| `pass_position` | `Position` | data |
| `pass_uv` | `UV` | data |
| `pass_object_index` | `IndexOB` | data |
| `pass_material_index` | `IndexMA` | data |
| `pass_mist` | `Mist` | data: the scene Fog curve on camera distance, 1 at the sky |
| `pass_environment` | `Env` | frame: the world where the camera saw it |
| `pass_beauty` | `Beauty` | frame: linear, before palette, dither, CRT and signal stages |
| `pass_diffuse` | `Diffuse` | light |
| `pass_specular` | `Spec` | light |
| `pass_ambient` | `Ambient` | light |
| `pass_emission` | `Emit` | light |
| `pass_shadow` | `Shadow` | light: 1 lit, 0 dark, averaged over the lamps that cast |
| `pass_ao` | `AO` | light: the occlusion factor (needs `ambient_occlusion`) |
| `pass_color` | `Color` | light: surface colour before any light |
| `pass_lights` | `Light00` .. `Light07` | light: one whole contribution per lamp, in lamp order |

The names are Blender Internal 2.79's, so a comp built for BI drops in.

Rules:

- `Diffuse + Spec + Ambient + Emit` (plus `Env` at the sky) is the linear
  beauty for the classic shading models. Checked in `headless.md`'s
  recipe: equal to Combined within 1e-4 on every surface pixel.
- **Any light pass shades the frame on the CPU**, on either device (the
  console says so). Data and frame passes come off the same buffers on
  both devices.
- `Combined` is the finished, display-referred picture after the post
  chain; the passes are linear. To grade from passes, start from
  `Beauty`, not `Combined`.
- Not produced: Vector, Cryptomatte, Ink and Halo passes. For masks use
  the compositor's ID Mask on `IndexOB` / `IndexMA`.
- `scene.halcyon.debug_pass` (`BEAUTY`, `DEPTH`, `NORMAL`, `UV`, `MATID`,
  `OVERDRAW`, `WIREFRAME`) is a different thing: it replaces the picture
  with one diagnostic view.

## Getting them out of Blender

They arrive in the render result like any engine's passes: the
compositor's Render Layers node, or a multilayer EXR.

```python
# recipe: bpy
import re
hs.pass_diffuse = hs.pass_specular = hs.pass_shadow = True
hs.pass_mist = hs.pass_normal = hs.pass_depth = hs.pass_lights = True

ims = scene.render.image_settings
ims.media_type = 'MULTI_LAYER_IMAGE'        # Blender 5: choose the media type first
ims.file_format = 'OPEN_EXR_MULTILAYER'
scene.render.filepath = os.path.join(OUT, 'passes.exr')
bpy.ops.render.render(write_still=True)

head = open(scene.render.filepath, 'rb').read(30000)
names = sorted(set(m.decode() for m in re.findall(rb'ViewLayer\.([A-Za-z0-9]+)\.[A-Z]', head)))
print(names)
for want in ('Combined', 'Depth', 'Diffuse', 'Spec', 'Shadow', 'Mist', 'Normal', 'Light00'):
    assert want in names, want
```

`scripts/blender_render.py --passes --set pass_diffuse=true ...` does
the same from the command line.

## Headless

After `halcyon.core.render.render(scene, settings)` the passes are
`scene.last_passes`, a dict of arrays keyed by the names above
(`'Diffuse'`, `'Spec'`, `'Light00'`, ...). The tested block is in
`headless.md`.
