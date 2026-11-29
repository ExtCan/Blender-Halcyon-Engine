"""Shared pieces of the README picture generators: the toy, the render
call, the labelled sheet. See make_images.py for how to run."""
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from halcyon.core import post
from halcyon.core import render as R
from halcyon.core.scene import (Camera, ImageBuffer, Light, Material,
                                ObjectInfo, Scene, World)
from halcyon.core.settings import RenderSettings
from halcyon.tests import scenebuild as SB

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = os.path.join(REPO, 'docs')

# ---- the sheet's look: the four sheets already in docs/ ---------------
BG = (26, 26, 32)
CAP_BG = (19, 19, 24)
WHITE = (236, 236, 240)
GREY = (150, 150, 162)
GAP = 8
CAP_H = 36


def _font(size):
    for p in ('/usr/share/fonts/opentype/inter/Inter-Light.otf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def to_image(arr):
    """A render (row 0 at the bottom, linear 0..1) as a PIL image."""
    a = np.asarray(arr)[..., :3]
    return Image.fromarray((np.clip(a[::-1], 0, 1) * 255 + 0.5).astype(np.uint8))


def settings(w=480, h=360, aa=2, **kw):
    st = RenderSettings()
    st.resolution_x, st.resolution_y = w, h
    st.aa_samples = aa
    st.threads = 0
    st.seed = 0
    for k, v in kw.items():
        if not hasattr(st, k):
            raise AttributeError(k)
        setattr(st, k, v)
    return st


def render(scene, st=None, raw=False):
    """Render and post-process one frame; returns the float picture."""
    st = st or scene.settings
    scene.settings = st
    R.clear_caches()
    out = R.render(scene, st)
    if raw:
        return out
    return develop(out, scene, st)


def develop(out, scene, st):
    """The post chain as the engine calls it: with the frame's depth,
    its shaft and flare sources, its coverage and its gel."""
    g = lambda k: getattr(scene, k, None)        # noqa: E731
    return post.process(out, st, frame=scene.frame, seed=st.seed,
                        fps=float(scene.fps or 24.0), depth=g('last_depth'),
                        shaft_sources=g('last_shafts'),
                        flare_sources=g('last_flares'), cvg=g('last_cvg'),
                        coverage=g('last_coverage'), gel=g('last_gel'))


def fit(im, w, h, nearest=False):
    if im.size == (w, h):
        return im
    return im.resize((w, h), Image.NEAREST if nearest else Image.LANCZOS)


def sheet(title, subtitle, tiles, cols, path, tile_wh=(480, 360), colors=None):
    """tiles: [(PIL image, label, description)]. Writes the labelled grid
    in the style of docs/halcyon_contact_sheet.png and returns its size
    in bytes. `colors`: quantise to that many colours (None = RGB)."""
    tw, th = tile_wh
    rows = (len(tiles) + cols - 1) // cols
    head = 44
    W = GAP + cols * (tw + GAP)
    H = head + rows * (th + CAP_H + GAP)
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    f = _font(11)
    d.text((10, 8), title, font=f, fill=WHITE)
    d.text((10, 24), subtitle, font=f, fill=GREY)
    for i, (tile, label, desc) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = GAP + c * (tw + GAP)
        y = head + r * (th + CAP_H + GAP)
        im.paste(fit(tile, tw, th), (x, y))
        d.rectangle((x, y + th, x + tw - 1, y + th + CAP_H - 1), fill=CAP_BG)
        for txt in (label, desc):
            if d.textlength(txt, font=f) > tw - 14:
                print(f'  caption too long for its tile: {txt!r}')
        d.text((x + 8, y + th + 4), label, font=f, fill=WHITE)
        d.text((x + 8, y + th + 19), desc, font=f, fill=GREY)
    return save(im, path, colors)


def save(im, path, colors=None):
    if colors:
        im = im.quantize(colors, method=Image.Quantize.MEDIANCUT,
                         dither=Image.Dither.NONE)
    im.save(path, optimize=True)
    return os.path.getsize(path)


# ---- the toy: the subject of the sheets already in docs/ --------------
def grid_floor(size, cells, turn, mat=0, obj=0, uv_tiles=1.0):
    """A floor of cells x cells quads, turned `turn` radians about Z (so
    its far edge lies level in the toy camera's frame). A grid, not one
    quad: the console presets reject a whole triangle that crosses the
    near plane, as the machines did."""
    n = cells + 1
    g = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    x, y = np.meshgrid(g, g)
    c, s = np.cos(turn), np.sin(turn)
    V = np.stack([(x * c - y * s) * size, (x * s + y * c) * size,
                  np.zeros_like(x)], -1).reshape(-1, 3)
    N = np.tile(np.array([[0, 0, 1.0]], np.float32), (n * n, 1))
    UV = (np.stack([x, y], -1).reshape(-1, 2) + 0.5) * uv_tiles
    i = (np.arange(cells)[:, None] * n + np.arange(cells)[None, :]).ravel()
    T = np.concatenate([np.stack([i, i + 1, i + n + 1], -1),
                        np.stack([i, i + n + 1, i + n], -1)])
    return (V.astype(np.float32), N, UV.astype(np.float32),
            T.astype(np.int32), mat, obj)


def toy_parts(floor=14.0, base=0, turn=0.0, cells=1, uv_tiles=4.0):
    """Mesh parts of the toy: floor 0, body 1, collar 2, head 3, box 4."""
    return [
        grid_floor(floor, cells, turn, mat=base + 0, obj=0, uv_tiles=uv_tiles),
        SB.sphere(centre=(0, 0, 1.0), radius=1.0, segs=48, rings=32, mat=base + 1, obj=1),
        SB.torus(centre=(0, 0, 1.95), major=0.78, minor=0.2, mat=base + 2, obj=2,
                 upright=False),
        SB.sphere(centre=(0, 0, 2.72), radius=0.66, segs=48, rings=32, mat=base + 3, obj=3),
        SB.cube(centre=(0, 0, 3.78), size=0.8, mat=base + 4, obj=4),
    ]


def toy_materials():
    return [
        Material(name='Floor', index=0, model='LAMBERT', diffuse=(0.62, 0.78, 0.55),
                 specular_level=0.0),
        Material(name='Body', index=1, model='PHONG', diffuse=(0.95, 0.62, 0.22),
                 specular_level=0.6, glossiness=40.0),
        Material(name='Collar', index=2, model='PHONG', diffuse=(0.88, 0.36, 0.40),
                 specular_level=0.3, glossiness=20.0),
        Material(name='Head', index=3, model='PHONG', diffuse=(0.93, 0.88, 0.78),
                 specular_level=0.5, glossiness=30.0),
        Material(name='Box', index=4, model='PHONG', diffuse=(0.35, 0.52, 0.85),
                 specular_level=0.3, glossiness=20.0),
    ]


def finish_mesh(parts, smooth_objs=(1, 2, 3)):
    mesh = SB._mesh_concat(parts)
    mesh.smooth = np.isin(mesh.obj_index, smooth_objs)
    return mesh


def objects(names_locs):
    return [ObjectInfo(name=n, index=i, location=loc,
                       matrix_world=np.eye(4, dtype=np.float32))
            for i, (n, loc) in enumerate(names_locs)]


TOY_OBJECTS = (('Floor', (0, 0, 0)), ('Body', (0, 0, 1.0)), ('Collar', (0, 0, 1.95)),
               ('Head', (0, 0, 2.72)), ('Box', (0, 0, 3.78)))


def day_world():
    return World(mode='GRADIENT', horizon=(0.86, 0.91, 0.97), zenith=(0.62, 0.76, 0.93),
                 ambient=(0.30, 0.33, 0.38), color=(0.8, 0.86, 0.95))


def toy_camera(eye=(3.4, -8.6, 4.3), target=(0, 0, 2.05), lens=42.0):
    return Camera(matrix_world=SB.look_at_matrix(eye, target), lens=lens,
                  sensor=36.0, clip_start=0.1, clip_end=200.0)


def toy_scene(st=None, lights=None, world=None, camera=None, floor=60.0,
              cells=1, uv_tiles=4.0):
    st = st or settings()
    if lights is None:
        lights = [Light(type='SUN', name='Key', direction=(0.55, 0.5, -0.67),
                        color=(1.0, 0.97, 0.9), energy=3.0, shadow='MAP')]
    camera = camera or toy_camera()
    eye = camera.matrix_world[:3, 3]
    turn = float(np.arctan2(eye[0], -eye[1]))
    sc = Scene(mesh=finish_mesh(toy_parts(floor, 0, turn, cells, uv_tiles)),
               materials=toy_materials(),
               objects=objects(TOY_OBJECTS), lights=lights,
               camera=camera, world=world or day_world(),
               settings=st)
    sc.images = {}
    return sc


def image_graph(image, model=None):
    """An Image Texture (Closest) into a Diffuse BSDF: the demo scene's
    own graph, for any image name in scene.images."""
    return {
        'output': 'out',
        'nodes': {
            'tex': {'id': 'tex', 'bl_idname': 'ShaderNodeTexImage',
                    'props': {'image': image, 'interpolation': 'Closest'},
                    'inputs': [{'name': 'Vector', 'type': 'VECTOR',
                                'default': [0, 0, 0], 'link': None}],
                    'outputs': [{'name': 'Color', 'type': 'RGBA'},
                                {'name': 'Alpha', 'type': 'VALUE'}]},
            'bsdf': {'id': 'bsdf', 'bl_idname': 'ShaderNodeBsdfDiffuse',
                     'props': {},
                     'inputs': [{'name': 'Color', 'type': 'RGBA',
                                 'default': [0.8, 0.8, 0.8, 1.0], 'link': ['tex', 0]},
                                {'name': 'Roughness', 'type': 'VALUE',
                                 'default': 0.0, 'link': None},
                                {'name': 'Normal', 'type': 'VECTOR',
                                 'default': [0, 0, 0], 'link': None}],
                     'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]},
            'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial',
                    'props': {},
                    'inputs': [{'name': 'Surface', 'type': 'SHADER',
                                'default': None, 'link': ['bsdf', 0]},
                               {'name': 'Displacement', 'type': 'VECTOR',
                                'default': [0, 0, 0], 'link': None}],
                    'outputs': []},
        },
    }


def textured_toy(st, **kw):
    """The toy with the purple checker of the contact sheet's first row
    on its floor, body and box."""
    kw.setdefault('floor', 36.0)
    kw.setdefault('cells', 24)
    kw.setdefault('uv_tiles', 12.0)
    sc = toy_scene(st, **kw)
    sc.images['checker'] = ImageBuffer(name='checker', pixels=SB.checker_image(
        64, a=(0.95, 0.93, 0.86), b=(0.62, 0.42, 0.80), squares=8))
    for i in (0, 1, 4):
        sc.materials[i].graph = image_graph('checker')
    return sc


class Timer:
    def __init__(self, name):
        self.name, self.t = name, time.time()

    def done(self, path, size):
        print(f'{self.name:28s} {os.path.relpath(path, REPO):40s} '
              f'{size / 1024:6.0f} KB  {time.time() - self.t:6.1f}s', flush=True)
