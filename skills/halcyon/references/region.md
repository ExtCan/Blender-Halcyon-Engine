# Render region

Read this to render part of a frame.

The region is **Blender's own render border**, not a Halcyon property:

```python
scene.render.use_border = True
scene.render.border_min_x, scene.render.border_max_x = 0.3, 0.8     # fractions of the frame
scene.render.border_min_y, scene.render.border_max_y = 0.1, 0.7     # from the bottom-left
scene.render.use_crop_to_border = False     # True: the file is only the box
```

In the interface: Ctrl+B in camera view sets it, Ctrl+Alt+B clears it,
and Output > Format shows Render Region and Crop to Render Region. In a
free (non-camera) view Ctrl+B sets the rendered viewport's own box.

How Halcyon treats it:

- The whole frame is rasterised; only the box and a thin ring round it
  are shaded.
- The post chain runs over the full-frame canvas with zeros outside the
  box, so a dither tile, a CRT mask, an interlace field or a codec block
  inside the box is exactly the pixel the full render would have put
  there. A region is a true crop of the full picture.
- Without crop, the file is full size. Outside the box Halcyon delivers
  nothing; Blender fills it with the previous render of the session when
  there is one, and leaves it empty otherwise (both seen here). With
  crop, the file is the box.
- It composes with Pixel Scale, stereo, accumulate anti-aliasing and
  Worker Processes. With Pixel Scale the cropped edge can drift by a
  pixel at the right or top.
- A preset does not reset it.

`scene.halcyon.viewport_camera_frame` (Performance panel, off by
default) is the related viewport switch: in camera view the rendered
viewport shades only the pixels inside the camera frame.

```python
# recipe: bpy
import numpy as np

def pixels(path):
    img = bpy.data.images.load(path)
    a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)
    bpy.data.images.remove(img)
    return a

full = pixels(render('full'))
r = scene.render
r.use_border = True
r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = 0.3, 0.8, 0.1, 0.7
part = pixels(render('region'))
assert part.shape == full.shape
# outside the box Blender shows whatever the previous render left there (here: the full frame)
inside = (slice(60, 140), slice(120, 230))                        # rows from the bottom, columns
print('largest difference inside the box:', float(np.abs(part[inside] - full[inside])[..., :3].max()))
assert float(np.abs(part[inside] - full[inside])[..., :3].max()) < 0.02

r.use_crop_to_border = True
crop = pixels(render('region_cropped'))
print(crop.shape)
assert crop.shape[:2] == (144, 160)                               # 0.6 x 240, 0.5 x 320
```

Headless the same five values are `RenderSettings` fields: `use_border`,
`border_min_x`, `border_min_y`, `border_max_x`, `border_max_y` (tested
in `headless.md`).
