# The terrain tool

Read this to make a landscape. `bpy.ops.halcyon.add_terrain(...)` builds
a heightfield mesh with a material already wired to the **Altitude &
Slope** node (`HALCYON_AltitudeSlopeNode`), which grades colour by
height and steepness. The result is an ordinary mesh: every other
feature (shadows, World Light, presets) applies to it.

## The operator

`kind`: `MOUNTAIN`, `HILLS`, `CANYON`, `DUNES`, `CRATER`, `VOLCANO`,
`PLATEAU`, `PICTURE` (heights from an image), `ARCHIPELAGO`, `BADLANDS`,
`VALLEY` (a river valley).

| Argument | Meaning | Start with |
| --- | --- | --- |
| `size` | side length | 20 to 40 |
| `divisions` | grid resolution (up to 1024: a million vertices) | 96 to 192 |
| `height` | peak height | size / 6 |
| `seed` | the landform is deterministic per seed | any |
| `feature_scale`, `octaves`, `roughness`, `ridge` | the fractal | defaults |
| `direction` | wind (dunes) or river direction, radians | |
| `island`, `island_shape`, `edge_mode`, `edge_height`, `seamless` | how the edges fall away | |
| `terraces` | stepped shelves | 0 |
| `sea_level`, `water_plane`, `water_color` | a reflective water quad at sea height, parented to the terrain | |
| `thermal_iterations`, `hydraulic_iterations` (+ their dials) | erosion passes | 0; 8 to 10 for worn rock |
| `detail_octaves`, `detail_amount` | fractal grit on top of any base | |
| `smooth_passes`, `spikes`, `symmetry` | finishing | |
| `heightmap_name`, `heightmap_channel`, `heightmap_sampling`, `heightmap_tile`, `heightmap_scale`, `heightmap_offset` | for `PICTURE`: the image and how it is read | |

The operator's full property list with enum values:
`python scripts/halcyon_names.py find op halcyon.add_terrain`.

The terrain remembers its dials in `object.halcyon_terrain` (the same
names). Changing one in the panel re-dials it live up to 512 divisions;
from a script, set the values and call `bpy.ops.halcyon.terrain_rebuild()`
with the terrain active. `bpy.ops.halcyon.terrain_export_heightmap()`
writes the current heights (sculpts included) to a float image that
`PICTURE` reads back exactly.

For `PICTURE`, set the image's colour space to Non-Color so the heights
arrive untouched; the picture's bottom row lies along -Y, so it reads as
seen from above.

```python
# recipe: bpy
for ob in (floor, ball, box):
    ob.hide_render = True

bpy.ops.halcyon.add_terrain(kind='ARCHIPELAGO', size=24, divisions=96, height=3.6,
                            seed=5, feature_scale=8.0, island=0.0,
                            water_plane=True, sea_level=0.12)
land = bpy.context.object
print(land.name, len(land.data.vertices), [m.name for m in land.data.materials],
      [c.name for c in land.children], land.halcyon_terrain.kind)
assert len(land.data.vertices) == 97 * 97 and land.children       # the water plane is a child
assert any(n.bl_idname == 'HALCYON_AltitudeSlopeNode' for n in land.active_material.node_tree.nodes)

cam.location = (20, -22, 9.5)
aim(cam, (0, 0, 1))
hs.shadow_map_size, hs.shadow_samples = 2048, 4
render('archipelago')

# re-dial it afterwards
bpy.context.view_layer.objects.active = land
land.halcyon_terrain.height = 5.0
bpy.ops.halcyon.terrain_rebuild()
render('archipelago_taller')
```

A terrain lit by World Light alone (a Bryce sky, `world_light = True`,
no lamps) is the look of the README's terrain sheet: see `worlds.md`.

## The Altitude & Slope node

Inputs `Minimum`, `Maximum` (the height range to grade over; the
operator sets them to the terrain's), `Noise`, `Noise Scale` (roughens
the band edges). Outputs `Altitude`, `Factor` (0..1 across the range),
`Slope`, `Orientation`. `Factor` into a Color Ramp is the classic
snow-line; `Slope` as a mix factor puts rock on steep faces. It works on
any mesh, not only a terrain.

## Headless

The generator is `halcyon.core.geometry.terrain(size=, divisions=,
kind=, seed=, height=, ...)`, returning vertices and quad faces;
`water_quad(size, z)` is the water plane.

```python
# recipe: headless
from halcyon.core import geometry as GEO

verts, faces = GEO.terrain(size=24.0, divisions=96, kind='BADLANDS', seed=3, height=5.0,
                           hydraulic_iterations=8)
V = np.asarray(verts, np.float32)
T = np.asarray([t for (a, b, c, d) in faces for t in ((a, b, c), (a, c, d))], np.int32)
print(V.shape, T.shape, float(V[:, 2].min()), float(V[:, 2].max()))
assert V.shape == (97 * 97, 3) and float(V[:, 2].max() - V[:, 2].min()) > 1.0

# smooth normals, then a scene with one material and the sky's own sun
N = np.zeros_like(V)
fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
for k in range(3):
    np.add.at(N, T[:, k], fn)
N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
mesh = SB._mesh_concat([(V, N.astype(np.float32), np.zeros((len(V), 2), np.float32), T, 0, 0)])
mesh.smooth = np.ones(len(T), bool)

from halcyon.presets import skies
world = World(mode='BRYCE')
skies.apply_sky(world, 'CLEAR_BLUE')
world.mode = 'BRYCE'
world.world_light = True
world.ambient = (0.26, 0.29, 0.36)
rs = settings(shadow_map_size=2048, shadow_samples=4)
scene = Scene(mesh=mesh, materials=[Material(name='Rock', index=0, model='LAMBERT', diffuse=(0.5, 0.42, 0.34))],
              objects=[ObjectInfo(name='Terrain', index=0, matrix_world=np.eye(4, dtype=np.float32))],
              lights=[], world=world, settings=rs,
              camera=Camera(matrix_world=SB.look_at_matrix((20, -22, 9.5), (0, 0, 1)), lens=40.0,
                            sensor=36.0, clip_start=0.1, clip_end=200.0))
scene.images = {}
frame = shot(scene, rs, 'badlands')
assert float(frame[..., :3].std()) > 0.02
```
