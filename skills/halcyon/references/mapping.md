# Mapping nodes: projecting a texture without UVs

Read this when a texture must go on without a UV map, or wrap an object
a particular way. These are vector nodes: they output a coordinate to
link into an Image Texture's `Vector` (or any pattern node's).

## The nodes

| `bl_idname` | Label | Gives |
| --- | --- | --- |
| `HALCYON_ProjectorNode` | Projector | one coordinate from a projection `mode` |
| `HALCYON_TriPlanarTextureNode` | Tri-Planar Texture | an image blended from three planar projections; no UVs, no seam |
| `HALCYON_TriPlanarNode` | Tri-Planar Coordinates | the three UVs and weights, to feed your own textures |
| `HALCYON_TriPlanarMixNode` | Tri-Planar Mix | blends three colours by those weights |
| `HALCYON_HexGridNode` | Hex Grid | hexagonal cells: a per-cell vector, `Cell ID`, `Edge` |
| `HALCYON_ObjectMapNode` | Object Projection | a coordinate projected from another object (a camera or lamp as a slide projector) |

Projector `mode`: `PLANAR`, `CYLINDER`, `SPHERE`, `BOX`, `CUBE` (a 3 x 2
cube atlas chosen by the normal's dominant axis), `EQUIRECT`,
`MIRROR_BALL`, `ANGULAR` (a light probe), `CYLINDER_CAP` (round the
side, a flat lid), `SCREEN`, `REFLECTION`, `NORMAL`, `TANGENT`.
`axis` (`X`, `Y`, `Z`) is the projection axis; `Scale` is a socket;
`aspect` keeps the image's proportions.

Feed the Projector **Object** coordinates (Texture Coordinate > Object)
so the projection is about the object's origin and moves with it. With
nothing linked the nodes use Generated coordinates, which since 1.92 are
measured in the object's own bounding box and also follow the object
(`scene.halcyon.generated_space = 'WORLD'` restores the old world-space
box for a file that relied on it).

Hex Grid: `orient` is `POINTY` or `FLAT`; `Scale` is cells across.
`Cell ID` is a per-cell random 0..1 (a colour ramp turns it into tile
colours); `Edge` is 1 at a cell's centre and 0 on its edge (grout is
`Edge < 0.07`).

Other vector nodes in the same family, for warping an existing
coordinate: `HALCYON_ArrayVecNode`, `HALCYON_MirrorTileNode`,
`HALCYON_KaleidoscopeNode`, `HALCYON_PolarNode`, `HALCYON_TwirlNode`,
`HALCYON_LensNode`, `HALCYON_RippleWarpNode`, `HALCYON_WaveWarpNode`,
`HALCYON_TileRandomNode`, `HALCYON_VectorSnapNode`, `HALCYON_ShearNode`,
`HALCYON_OrbitNode`, `HALCYON_RegionNode`, `HALCYON_SpinNode`,
`HALCYON_ScrollNode`, `HALCYON_UVWaveNode`.
`python scripts/halcyon_names.py find node HALCYON_TwirlNode` prints any
one's properties and sockets.

## Tested: three ways to put one image on the ball

```python
# recipe: bpy
import numpy as np

# an image that shows how it was laid down: red runs along x, green along y
size = 128
yy, xx = np.mgrid[0:size, 0:size]
on = ((xx * 4 // size + yy * 4 // size) % 2) == 0
px = np.ones((size, size, 4), np.float32)
px[..., 0] = np.where(on, 0.25 + 0.75 * xx / (size - 1), 0.16)
px[..., 1] = np.where(on, 0.25 + 0.75 * yy / (size - 1), 0.18)
px[..., 2] = np.where(on, 0.35, 0.30)
img = bpy.data.images.new('map', size, size)
img.pixels.foreach_set(px.ravel())

mat = ball.active_material
tree = mat.node_tree
shader = master(mat)

# 1. Projector (equirectangular about the object's Z) -> Image Texture
coord = tree.nodes.new('ShaderNodeTexCoord')
proj = tree.nodes.new('HALCYON_ProjectorNode')
proj.mode = 'EQUIRECT'
proj.axis = 'Z'
tex = tree.nodes.new('ShaderNodeTexImage')
tex.image = img
tree.links.new(coord.outputs['Object'], proj.inputs['Vector'])
tree.links.new(proj.outputs['Vector'], tex.inputs['Vector'])
link = tree.links.new(tex.outputs['Color'], shader.inputs['Diffuse Color'])
render('projector_equirect')

# 2. Tri-Planar Texture: the image is on the node itself
tree.links.remove(link)
tri = tree.nodes.new('HALCYON_TriPlanarTextureNode')
tri.image = img
tri.inputs['Scale'].default_value = 0.5
tri.inputs['Blend'].default_value = 0.25
link = tree.links.new(tri.outputs['Color'], shader.inputs['Diffuse Color'])
render('triplanar')

# 3. Hex Grid: Cell ID through a colour ramp
tree.links.remove(link)
hexes = tree.nodes.new('HALCYON_HexGridNode')
hexes.orient = 'POINTY'
hexes.inputs['Scale'].default_value = 8.0
ramp = tree.nodes.new('ShaderNodeValToRGB')
tree.links.new(hexes.outputs['Cell ID'], ramp.inputs['Fac'])
tree.links.new(ramp.outputs['Color'], shader.inputs['Diffuse Color'])
render('hexgrid')
```

Headless, the same nodes are dicts in a material's `graph`; the builders
in `tests/test_r253_mapping.py` (`projector`, `tri_texture_node`,
`hex_node`) are the reference, used by
`docs-dev/readme-images/make_images.py`'s `mapping` sheet.
