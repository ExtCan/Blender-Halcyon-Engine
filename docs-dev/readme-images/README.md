# The README's feature pictures

`make_images.py` renders every `docs/halcyon_*.png` listed below. Each tile
is a frame rendered by the engine itself, headless on the CPU road with
fixed seeds; the script only tiles the frames into a labelled grid (the
layout of `docs/halcyon_contact_sheet.png`). Two runs write identical files.

Run it from a directory in which `halcyon` is the repository, as the test
suite is run. It needs NumPy and Pillow; the labels use Inter Light when it
is installed and DejaVu Sans otherwise.

```bash
mkdir -p /tmp/hw && ln -sfn /path/to/repo /tmp/hw/halcyon && cd /tmp/hw
python3 halcyon/docs-dev/readme-images/make_images.py             # all nine, about 40 s
python3 halcyon/docs-dev/readme-images/make_images.py lighting    # one
python3 halcyon/docs-dev/readme-images/make_images.py --list
```

| name | file | shows |
| --- | --- | --- |
| `lighting` | `docs/halcyon_lighting.png` | a sized lamp at Samples 1 and 16, an Area lamp, traced shadows, Volumetric Lights, Caustics |
| `consoles` | `docs/halcyon_consoles.png` | one scene through the nine console presets of 1.92 and three older ones, each at its own resolution with a magnified inset; saved in 256 colours to stay under 700 KB |
| `passes` | `docs/halcyon_passes.png` | one frame split into twelve passes |
| `worlds` | `docs/halcyon_worlds.png` | World Light (sun, moon, cube map) and the Cube Map world |
| `terrain` | `docs/halcyon_terrain.png` | the four landforms of 1.92 with the Water Plane, two older ones |
| `converters` | `docs/halcyon_converters.png` | Convert to Anime / Cartoon / Game on the same materials |
| `mapping` | `docs/halcyon_mapping.png` | Tri-Planar, four Projector modes, Hex Grid |
| `coded` | `docs/halcyon_coded_shader.png` | the Coded Shader as a material and as a world |
| `extras` | `docs/halcyon_extras.png` | Render Region, halos, Bump, World Light shafts, Square spot, Light Styles |

`common.py` holds the toy, the render call (the post chain is called the way
`engine.py` calls it) and the sheet layout. The converters sheet runs
`convert.convert_material_to` on the stand-in node tree of
`tests/test_r253_convert_buttons.py`; the mapping sheet borrows the node
builders of `tests/test_r253_mapping.py`. Panel screenshots are not made
here: they need a Blender window.
