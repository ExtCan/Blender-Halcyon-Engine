#!/usr/bin/env python3
"""Render with Halcyon's CPU road and no Blender: a still, a sheet of
presets, or a turntable. Needs the source tree and NumPy, nothing else
(the PNG is written by this file).

    python headless_render.py --out demo.png
    python headless_render.py --preset PSX --out psx.png
    python headless_render.py --size 640x480 --set shadow_samples=16 --set shadow_map_size=2048 --out soft.png
    python headless_render.py --sheet PSX N64 DREAMCAST PSP --out consoles.png
    python headless_render.py --sky GOLDEN_HOUR --out sky.png      # no lamps: lit by World Light
    python headless_render.py --turntable 8 --out turn.png         # 8 views, tiled
    python headless_render.py --turntable 24 --frames-dir frames   # ...or one file per view

The subject is the test suite's demo scene (a ball, a box and a
checkered floor under a sun and a point lamp). To render something
else, import this file and call render_frame(scene, rs) with a
halcyon.core.scene.Scene of your own: see references/headless.md.

--set NAME=VALUE writes any RenderSettings field (the same names as
scene.halcyon.* in Blender); booleans are true/false, colours r,g,b.
A preset is applied first, then --size, then --set.
"""
import argparse
import math
import os
import struct
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hboot                                            # noqa: E402


# ------------------------------------------------------------------ png
def to_bytes(frame):
    """A render (float, row 0 at the bottom, display-referred 0..1) as
    uint8 RGB with row 0 at the top."""
    a = np.asarray(frame)[..., :3]
    return (np.clip(a[::-1], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def write_png(path, rgb):
    """Write an (h, w, 3) uint8 array as a PNG."""
    h, w = rgb.shape[:2]
    raw = b''.join(b'\x00' + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        body = tag + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)

    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    with open(path, 'wb') as fh:
        fh.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                 + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def tile(images, cols, gap=6, bg=24):
    """Paste uint8 images into a grid; each cell is the largest image's size."""
    ch = max(i.shape[0] for i in images)
    cw = max(i.shape[1] for i in images)
    rows = (len(images) + cols - 1) // cols
    sheet = np.full((gap + rows * (ch + gap), gap + cols * (cw + gap), 3), bg, np.uint8)
    for n, im in enumerate(images):
        r, c = divmod(n, cols)
        y = gap + r * (ch + gap) + (ch - im.shape[0]) // 2
        x = gap + c * (cw + gap) + (cw - im.shape[1]) // 2
        sheet[y:y + im.shape[0], x:x + im.shape[1]] = im
    return sheet


def enlarge(rgb, k):
    """Nearest-neighbour enlargement by a whole factor."""
    return rgb if k <= 1 else np.repeat(np.repeat(rgb, k, axis=0), k, axis=1)


# --------------------------------------------------------------- render
def render_frame(scene, rs):
    """Render `scene` with settings `rs` and run the post chain the way
    the add-on's engine.py does. Returns the float picture, row 0 at
    the bottom."""
    from halcyon.core import post
    from halcyon.core import render as R
    scene.settings = rs
    R.clear_caches()
    out = R.render(scene, rs)

    def last(k):
        return getattr(scene, k, None)

    return post.process(out, rs, frame=scene.frame, seed=rs.seed,
                        fps=float(scene.fps or 24.0), depth=last('last_depth'),
                        shaft_sources=last('last_shafts'),
                        flare_sources=last('last_flares'), cvg=last('last_cvg'),
                        coverage=last('last_coverage'), gel=last('last_gel'))


def parse_value(rs, name, text):
    if not hasattr(rs, name):
        raise SystemExit(f'--set {name}: RenderSettings has no such field '
                         f'(python halcyon_names.py find {name})')
    cur = getattr(rs, name)
    if isinstance(cur, bool):
        if text.lower() not in ('true', 'false', '1', '0', 'on', 'off'):
            raise SystemExit(f'--set {name}: a boolean, give true or false')
        return text.lower() in ('true', '1', 'on')
    if isinstance(cur, int):
        return int(text)
    if isinstance(cur, float):
        return float(text)
    if isinstance(cur, (tuple, list)):
        return tuple(float(x) for x in text.split(','))
    return text


def make_settings(a, preset=None):
    from halcyon.core.settings import RenderSettings
    from halcyon.presets import library as L
    rs = RenderSettings()
    rs.resolution_x, rs.resolution_y = 320, 240
    if preset:
        if preset not in L.PRESETS:
            raise SystemExit(f'no preset {preset!r} (python preset_dump.py lists them)')
        L.apply_preset(rs, preset)
        # the machine's own pixels: the tiling below enlarges them
        rs.output_scale = 'NONE'
    if a.size:
        w, h = a.size.lower().split('x')
        rs.resolution_x, rs.resolution_y = int(w), int(h)
    rs.threads = 0
    for item in a.set or ():
        name, _, text = item.partition('=')
        setattr(rs, name.strip(), parse_value(rs, name.strip(), text.strip()))
    return rs


def make_scene(rs, a, angle=0.0, machine=False):
    """The demo scene; `angle` turns the camera about the subject.
    `machine`: the materials name no shading model of their own, so a
    preset's Default Model (the console's light unit) shades them."""
    from halcyon.tests import scenebuild as SB
    scene = SB.demo_scene(rs)
    if machine:
        for m in scene.materials:
            m.model = None
    eye = np.array([5.2, -6.4, 3.6], np.float32)
    target = np.array([0.0, -0.2, 0.9], np.float32)
    if angle:
        c, s = math.cos(angle), math.sin(angle)
        d = eye - target
        eye = target + np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]], np.float32)
    scene.camera.matrix_world = SB.look_at_matrix(tuple(eye), tuple(target))
    if a.sky:
        from halcyon.core.scene import World
        from halcyon.presets import skies
        world = World(mode='BRYCE')
        ok, msg = skies.apply_sky(world, a.sky)
        if not ok:
            raise SystemExit(f'--sky {a.sky}: {msg}')
        world.mode = 'BRYCE'             # a sky preset does not choose the mode
        world.world_light = True
        world.ambient = (0.20, 0.22, 0.28)
        scene.world = world
        scene.lights = []                # lit by the sky's own sun alone
    return scene


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', help='the Halcyon source tree')
    ap.add_argument('--out', default='halcyon.png')
    ap.add_argument('--preset', help='a render preset key, e.g. PSX')
    ap.add_argument('--size', help='WxH; default 320x240, or the preset\'s own')
    ap.add_argument('--set', action='append', metavar='NAME=VALUE')
    ap.add_argument('--sky', help='a sky preset key; drops the lamps and lights by World Light')
    ap.add_argument('--sheet', nargs='+', metavar='PRESET', help='one tile per preset')
    ap.add_argument('--turntable', type=int, metavar='N', help='N views round the subject')
    ap.add_argument('--frames-dir', help='with --turntable: write one PNG per view here')
    ap.add_argument('--cols', type=int, default=4)
    ap.add_argument('--quiet', action='store_true', help='hide the engine\'s console notes')
    a = ap.parse_args(argv)
    root = hboot.load(a.repo)

    def run(scene, rs):
        if not a.quiet:
            return render_frame(scene, rs)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return render_frame(scene, rs)

    t0 = time.time()
    if a.sheet:
        tiles = []
        for key in a.sheet:
            rs = make_settings(a, key)
            scene = make_scene(rs, a, machine=True)
            if rs.crtc_blend == 'PREVIOUS_FRAME':
                scene.frame = 0          # the Trails blend needs a frame before
                run(scene, rs)
                scene.frame = 1
            img = to_bytes(run(scene, rs))
            tiles.append(enlarge(img, max(1, 480 // img.shape[1])))
            print(f'  {key:18s} {rs.resolution_x}x{rs.resolution_y}')
        write_png(a.out, tile(tiles, min(a.cols, len(tiles))))
    elif a.turntable:
        tiles = []
        for i in range(a.turntable):
            rs = make_settings(a, a.preset)
            img = to_bytes(run(make_scene(rs, a, i * math.tau / a.turntable, bool(a.preset)), rs))
            if a.frames_dir:
                write_png(os.path.join(a.frames_dir, f'turn_{i:04d}.png'), img)
            tiles.append(img)
        if a.frames_dir:
            print(f'{a.turntable} frames -> {a.frames_dir}')
        write_png(a.out, tile(tiles, min(a.cols, len(tiles))))
    else:
        rs = make_settings(a, a.preset)
        frame = run(make_scene(rs, a, machine=bool(a.preset)), rs)
        write_png(a.out, to_bytes(frame))
        print(f'  {rs.resolution_x}x{rs.resolution_y}, mean {float(np.clip(frame[..., :3], 0, 1).mean()):.4f}')
    print(f'Halcyon {hboot.version(root)} -> {a.out}  ({time.time() - t0:.1f}s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
