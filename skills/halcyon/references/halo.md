# The Halo node: glow sprites on vertices

Read this for glows, sparks, stars, lens-flare-like sprites and point
clouds. A material whose surface is a Halo node (`HALCYON_HaloNode`)
draws **a halo at every vertex and no faces**, as Blender Internal's
halo materials did. Halos are splatted over the finished frame against
its depth, on the CPU on both devices: a halo behind a wall is hidden.

## Setting one up

Put the Halo node's `Halo` output into Material Output > Surface. The
mesh's vertices are the halo positions, so use a mesh with the points
you want (an icosphere, a grid, a point cloud, particles).

Sockets: `Color`, `Size`, `Alpha`, `Add`, `Edge Color`, `Ramp` (link a
Color Ramp straight in), `Ring Color`, `Line Color`, and more.

Properties (`node.<name>`):

- Shape: `shape` (`DISC`, `RING`, `HEX`, `DIAMOND`, `TRIANGLE`,
  `PENTAGON`, `OCTAGON`, `CROSS`, `SQUARE`, `STAR`, `HEART`, `IMAGE` with
  `image`), `hardness` (0 to 127), `aspect`, `rotation`.
- Decorations: `rings` with `ring_count`, `lines` with `line_count`,
  `star` with `star_tips`, `bolts`, `rays` with `ray_sharp`, `noise`.
- Colour: `gradient` with `gradient_type`, `rand_hue` / `rand_sat` /
  `rand_val` (per-halo scatter), `hue_shift`, `sat_shift`, `val_shift`.
- Animation: `pulse`, `flicker`, `spin`, each with a speed; `seed`,
  `animate_seed`.

The full list, with the 1.92 additions (falloff, blend, depth, fade,
stretch, glow): `python scripts/halcyon_names.py find node HALCYON_HaloNode`.

Per-halo size: link an Attribute node naming a float point attribute, a
Color Attribute (its red channel) or Particle Info > Size into `Size`.

```python
# recipe: bpy
import numpy as np

def mean(path):
    img = bpy.data.images.load(path)
    m = float(np.array(img.pixels[:], np.float32).reshape(-1, 4)[:, :3].mean())
    bpy.data.images.remove(img)
    return m

before = mean(render('no_halos'))

bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1.6, location=(-2.5, 0, 2.5))
cloud = bpy.context.object                # 12 vertices: 12 halos
mat = bpy.data.materials.new('Halo')
mat.use_nodes = True
cloud.data.materials.append(mat)
tree = mat.node_tree
for n in list(tree.nodes):
    if n.bl_idname != 'ShaderNodeOutputMaterial':
        tree.nodes.remove(n)
out = next(n for n in tree.nodes if n.bl_idname == 'ShaderNodeOutputMaterial')
halo = tree.nodes.new('HALCYON_HaloNode')
tree.links.new(halo.outputs['Halo'], out.inputs['Surface'])

halo.inputs['Color'].default_value = (1.0, 0.7, 0.3, 1.0)
halo.inputs['Size'].default_value = 0.3
halo.inputs['Add'].default_value = 0.6
halo.star = True
halo.star_tips = 5
halo.rings = True
halo.ring_count = 3

after = mean(render('halos'))
print('frame mean', round(before, 4), '->', round(after, 4))
assert after > before + 0.002
```

`bpy.ops.halcyon.halo_node()` is the panel's *Add Halo Node* button for
the active material. A file saved before 1.92 with the old Material-tab
halo settings (`material.halcyon.halo` and the `halo_*` properties) grows
the node on load; do not set those legacy properties in new work.

## Headless

A halo material carries a `halo` dict and the scene lists positions:

```python
# recipe: headless
rs = settings(shadow_map_size=1024)
scene = build(rs)
plain = shot(build(rs), rs, 'no_halos')
spec = {'size': 0.9, 'hardness': 50, 'add': 0.6, 'alpha': 1.0, 'seed': 3, 'rings': 4,
        'lines': 0, 'star_points': 5, 'xalpha': False, 'soft': False, 'shaded': False,
        'color': (1.0, 0.7, 0.3)}
m = Material(name='Halo', index=len(scene.materials), halo=spec)
scene.materials.append(m)
scene.halos = [{'mat': m.index, 'pos': np.array([(-2.4, 0.0, 3.0), (2.5, -1.0, 2.2)], np.float32)}]
halos = shot(scene, rs, 'halos')
assert float(halos[..., :3].mean()) > float(plain[..., :3].mean())
```

Lamp lens flares are a different feature: `light.halcyon.flare` on a
lamp, or `scene.halcyon.lens_flare` for the frame.
