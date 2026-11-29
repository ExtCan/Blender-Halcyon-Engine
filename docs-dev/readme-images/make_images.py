#!/usr/bin/env python3
"""Regenerate the README's feature pictures (docs/halcyon_*.png, the ones
listed in SHEETS below). Every tile is a frame rendered by the engine
itself, headless on the CPU road, with fixed seeds; this script only
tiles the frames into a grid and writes the plain text labels.

Run from a directory in which `halcyon` is the repository (the same
arrangement the test suite uses), with NumPy and Pillow installed:

    mkdir -p /tmp/hw && ln -sfn /path/to/repo /tmp/hw/halcyon && cd /tmp/hw
    python3 halcyon/docs-dev/readme-images/make_images.py            # all
    python3 halcyon/docs-dev/readme-images/make_images.py lighting   # one
    python3 halcyon/docs-dev/readme-images/make_images.py --list

The whole set takes a few minutes on four cores.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.getcwd())      # where `halcyon` is the repository

from common import *            # noqa: E402,F401,F403
import common as C              # noqa: E402

SHEETS = {}


def sheet_fn(fn):
    SHEETS[fn.__name__] = fn
    return fn


def night_world():
    return World(mode='GRADIENT', horizon=(0.10, 0.11, 0.18), zenith=(0.02, 0.03, 0.08),
                 ambient=(0.05, 0.06, 0.10))


def shot(sc, st):
    return to_image(render(sc, st))


# ------------------------------------------------------------ lighting
@sheet_fn
def lighting():
    """docs/halcyon_lighting.png -- the 1.92 light audit on one toy."""
    t = Timer('lighting')
    tiles = []
    cam = toy_camera(eye=(3.6, -9.8, 5.0), target=(0.9, 0.2, 1.5), lens=36.0)

    def lamp(**kw):
        d = dict(type='SPOT', position=(-4.6, -4.2, 9.0), direction=(4.9, 4.6, -7.6),
                 energy=2600.0, spot_size=1.0, spot_blend=0.3, shadow='MAP',
                 decay='INVERSE_SQUARE', color=(1.0, 0.96, 0.9))
        d.update(kw)
        return Light(**d)

    def day():
        w = day_world()
        w.ambient = (0.42, 0.46, 0.54)
        return w

    st = settings(shadow_samples=1, shadow_map_size=2048)
    tiles.append((shot(toy_scene(st, [lamp(radius=0.5)], day(), cam), st),
                  'Shadow Maps, Samples 1',
                  'a lamp of Radius 0.5 at one Sample: one tap, a hard shadow'))
    st = settings(shadow_samples=16, shadow_map_size=2048)
    tiles.append((shot(toy_scene(st, [lamp(radius=0.5)], day(), cam), st),
                  'Shadow Maps, Samples 16',
                  'the same lamp: the penumbra is measured at each receiver and widens with distance'))
    st = settings(shadow_samples=16, shadow_map_size=2048)
    area = Light(type='AREA', position=(-4.6, -4.2, 9.0), direction=(4.9, 4.6, -7.6),
                 energy=4.0, area_size=(3.0, 1.5), area_shape='RECTANGLE',
                 shadow='MAP', color=(1.0, 0.96, 0.9))
    tiles.append((shot(toy_scene(st, [area], day(), cam), st),
                  'Area lamp, Shadow Maps',
                  'a 3 x 1.5 rectangle: the shadow\'s edge softens with the lamp\'s size'))
    st = settings(raytrace=True, ray_shadows=True, shadow_samples=16)
    tiles.append((shot(toy_scene(st, [lamp(radius=0.5, shadow='RAY')], day(), cam), st),
                  'Ray Traced, Samples 16',
                  'the same Radius 0.5 lamp by the other shadow method'))

    st = settings(spot_cones=True, shadow_map_size=1024)
    beam = lamp(position=(-4.0, -3.4, 9.0), direction=(4.2, 3.7, -7.6), spot_size=0.7,
                volumetric=4.0, volumetric_occlusion=True, color=(1.0, 0.9, 0.7))
    tiles.append((shot(toy_scene(st, [beam], night_world(), cam), st),
                  'Volumetric Lights',
                  'a Spot\'s visible beam with Beam Occlusion: the toy cuts its shadow out of the air'))
    st = settings()
    pool = lamp(position=(-4.0, -3.4, 9.0), direction=(4.2, 3.7, -7.6), spot_size=0.95,
                caustics=1.0, caustics_scale=7.0, color=(0.7, 0.92, 1.0))
    tiles.append((shot(toy_scene(st, [pool], night_world(), cam), st),
                  'Caustics',
                  'the pool-light web projected through a Spot\'s cone'))
    C.sheet_stash = tiles
    size = sheet('HALCYON -- lights and shadows (1.92)',
                 'one toy under one lamp: what a lamp\'s size, its shadow method and its volumetric dials do',
                 tiles, 3, os.path.join(DOCS, 'halcyon_lighting.png'))
    t.done(os.path.join(DOCS, 'halcyon_lighting.png'), size)


# ------------------------------------------------------------ consoles
CONSOLES = (
    ('SUPERFX', 'no textures: a flat colour per polygon, plotted as a checkerboard'),
    ('NAMCO_S22', 'point-sampled texels; one light per vertex: no orange lamp'),
    ('NAOMI', 'bilinear mipmaps into the fog table; a clean 24-bit wall'),
    ('PSP', 'inset: the 4x4 dither of a 5:6:5 buffer on the dark wall'),
    ('RENDERWARE_PS2', 'inset: the 16-bit buffer\'s dither; field-rendered'),
    ('GTA_PS2', 'the same, mixed half with the frame before (Trails); warm fog'),
    ('RENDERWARE_GC', 'softened by the deflicker copy; trilinear floor'),
    ('RENDERWARE_XBOX', 'inset: supersampled edge; floor sharp far away'),
    ('WII', 'the only one of the twelve with cast shadows; a 16:9 pixel'),
    ('PSX', 'older: edges on whole pixels, 15-bit dither, near fog'),
    ('N64', 'older: three-point filtered 64-pixel textures, VI blur, fog'),
    ('DREAMCAST', 'older: the Naomi\'s chip at 16 bits, with a 2x2 dither (inset)'),
)


def console_texture(size=128):
    """Strong colours and fine detail: teal and orange tiles, one-texel
    white lines, a thin dark diagonal."""
    yy, xx = np.mgrid[0:size, 0:size]
    q = size // 4
    on = ((xx // q + yy // q) % 2) == 0
    img = np.ones((size, size, 4), np.float32)
    img[..., :3] = np.where(on[..., None], (0.95, 0.45, 0.10), (0.05, 0.50, 0.55))
    img[(xx % q == 0) | (yy % q == 0), :3] = (1.0, 1.0, 0.95)
    img[np.abs((xx % (2 * q)) - (yy % (2 * q))) < 2, :3] = (0.10, 0.05, 0.25)
    return img


def box_part(centre, half, rot_y, mat, obj):
    """A box of half-extents `half`, leaned `rot_y` radians about Y."""
    V, N, UV, T, _m, _o = SB.cube(centre=(0, 0, 0), size=2.0)
    c, s_ = np.cos(rot_y), np.sin(rot_y)
    Rm = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]], np.float32)
    V = (V * np.asarray(half, np.float32)) @ Rm.T + np.asarray(centre, np.float32)
    return (V.astype(np.float32), (N @ Rm.T).astype(np.float32), UV, T, mat, obj)


def console_scene(st):
    """One scene for every machine: a long textured floor running into
    the fog, a dark wall for a gradient, a white leaning bar for a
    diagonal edge, the toy (textured body and box, glossy plain head)
    under a white sun and an orange point lamp."""
    floor = list(grid_floor(90.0, 45, 0.0, mat=0, obj=0, uv_tiles=18.0))
    floor[0] = floor[0] + np.array([0, 36.0, 0], np.float32)
    wall = list(grid_floor(14.0, 14, 0.0, mat=5, obj=5, uv_tiles=1.0))
    wv = wall[0]
    wall[0] = np.stack([wv[:, 0] - 8.5, np.full(len(wv), 5.0, np.float32),
                        wv[:, 1] * (6.0 / 14.0) + 3.0], -1).astype(np.float32)
    wall[1] = np.tile(np.array([[0, -1.0, 0]], np.float32), (len(wv), 1))
    parts = [tuple(floor)] + toy_parts()[1:] + [
        tuple(wall), box_part((-3.4, 3.2, 2.6), (0.16, 0.16, 3.0), 0.5, 6, 6)]
    mats = toy_materials() + [
        Material(name='Wall', index=5, diffuse=(0.10, 0.12, 0.34), specular_level=0.0),
        Material(name='Bar', index=6, diffuse=(0.97, 0.97, 0.94), specular_level=0.0)]
    mats[3].diffuse, mats[3].specular_level, mats[3].glossiness = (0.92, 0.90, 0.86), 0.9, 40.0
    mats[2].diffuse = (0.85, 0.10, 0.25)
    for m in mats:
        m.model = None                  # no model of its own: the machine's
    sun = Light(type='SUN', name='Sun', direction=(0.5, 0.45, -0.74),
                color=(1.0, 0.98, 0.92), energy=2.4, shadow='MAP')
    lamp = Light(type='POINT', name='Orange', position=(-2.6, -1.6, 3.2),
                 color=(1.0, 0.35, 0.05), energy=2000.0, shadow='MAP',
                 decay='INVERSE_SQUARE')
    names = list(TOY_OBJECTS) + [('Wall', (-8.5, 5, 3)), ('Bar', (-3.4, 3.2, 2.6))]
    sc = Scene(mesh=finish_mesh(parts), materials=mats, objects=objects(names),
               lights=[sun, lamp], world=day_world(), settings=st,
               camera=toy_camera(eye=(3.0, -8.2, 2.7), target=(-0.9, 0.5, 2.5), lens=30.0))
    sc.images = {'tiles': ImageBuffer(name='tiles', pixels=console_texture())}
    for i in (0, 1, 4):
        mats[i].graph = image_graph('tiles')
    return sc


#: the inset is centred on this world point: the foot of the white bar,
#: where the bar's edge, the dark wall and the floor's texture meet
INSET_POINT = (-4.45, 3.2, 0.75)


CONSOLE_TILE = (416, 312)


def console_tile(frame, at):
    """A machine's frame fitted into a tile on black (nearest when
    enlarged, Lanczos when reduced), with a marked region of the native
    frame repeated at an integer scale in the top right corner."""
    tw, th = CONSOLE_TILE
    w, h = frame.size
    k = min(tw / w, th / h)
    fw, fh = int(round(w * k)), int(round(h * k))
    tile = Image.new('RGB', (tw, th), (0, 0, 0))
    ox, oy = (tw - fw) // 2, (th - fh) // 2
    tile.paste(frame.resize((fw, fh), Image.NEAREST if k >= 1 else Image.LANCZOS), (ox, oy))
    n = max(w // 10, 24)
    nh = n * 3 // 4
    x0 = int(at[0] * w) - n // 2
    y0 = int(at[1] * h) - nh // 2
    z = max(int(round(128 / n)), 1)
    inset = frame.crop((x0, y0, x0 + n, y0 + nh)).resize((n * z, nh * z), Image.NEAREST)
    d = ImageDraw.Draw(tile)
    d.rectangle((ox + x0 * k - 1, oy + y0 * k - 1, ox + (x0 + n) * k, oy + (y0 + nh) * k),
                outline=(255, 255, 255))
    ix, iy = tw - inset.width - 6, 6
    tile.paste(inset, (ix, iy))
    d.rectangle((ix - 1, iy - 1, ix + inset.width, iy + inset.height), outline=(255, 255, 255))
    return tile, z


@sheet_fn
def consoles():
    """docs/halcyon_consoles.png -- one scene through twelve machines."""
    from halcyon.presets.library import PRESETS, apply_preset
    t = Timer('consoles')
    tiles = []
    for key, desc in CONSOLES:
        st = RenderSettings()
        apply_preset(st, key)
        st.output_scale = 'NONE'        # the machine's own pixels, once each
        st.threads = 0
        sc = console_scene(st)
        if st.crtc_blend == 'PREVIOUS_FRAME':
            # the Trails feedback blends each frame with the one before
            # it: render frame 0 first so that frame 1 has a predecessor
            sc.frame = 0
            shot(sc, st)
            sc.frame = 1
        frame = shot(sc, st)
        _v, _p, vp, _e = R.camera_matrices(sc.camera, st.resolution_x, st.resolution_y)
        c = vp @ np.array(INSET_POINT + (1.0,), np.float32)
        at = (float(c[0] / c[3]) * 0.5 + 0.5, 0.5 - float(c[1] / c[3]) * 0.5)
        tile, z = console_tile(frame, at)
        tiles.append((tile, f'{PRESETS[key]["label"]}, {st.resolution_x}x{st.resolution_y}, inset x{z}',
                      desc))
    path = os.path.join(DOCS, 'halcyon_consoles.png')
    size = sheet('HALCYON -- consoles and arcade boards: nine Render Presets new in 1.92 (first three rows), three older ones (last row)',
                 'one scene and camera, each preset at its own resolution and pixel shape; the white box is repeated in the corner in the frame\'s own pixels',
                 tiles, 3, path, tile_wh=CONSOLE_TILE, colors=256)   # 1.1 MB as RGB
    t.done(path, size)


# -------------------------------------------------------------- passes
@sheet_fn
def passes():
    """docs/halcyon_passes.png -- one frame split into its passes."""
    t = Timer('passes')
    st = settings(shadow_map_size=2048, shadow_samples=8, ambient_occlusion=True,
                  ao_distance=1.5, ao_samples=32,
                  pass_diffuse=True, pass_specular=True, pass_ambient=True,
                  pass_emission=True, pass_shadow=True, pass_ao=True, pass_mist=True,
                  pass_lights=True, pass_color=True, pass_normal=True)
    key = Light(type='SUN', name='Key', direction=(0.55, 0.5, -0.67),
                color=(1.0, 0.95, 0.85), energy=2.6, shadow='MAP')
    fill = Light(type='POINT', name='Fill', position=(4.5, -4.5, 6.5),
                 color=(0.45, 0.6, 1.0), energy=1300.0, shadow='MAP',
                 decay='INVERSE_SQUARE')
    sc = toy_scene(st, [key, fill])
    sc.materials[4].emission = (0.35, 0.6, 1.0)
    sc.materials[4].emission_level = 1.0
    sc.world.mist = True
    sc.world.mist_start = 7.0
    sc.world.mist_depth = 22.0
    out = render(sc, st, raw=True)
    P = sc.last_passes
    total = P['Diffuse'] + P['Spec'] + P['Ambient'] + P['Emit']
    covered = P['Mist'][..., 0] < 1.0
    print('  passes: max |Diffuse+Spec+Ambient+Emit - Combined| on the surfaces =',
          float(np.abs(total - out[..., :3])[covered].max()))
    tiles = [(to_image(post.process(out, st)), 'Combined', 'the frame as rendered')]
    for name, label, desc in (
            ('Diffuse', 'Diffuse', 'the lamps\' diffuse light on the surface colour'),
            ('Spec', 'Spec', 'the highlights alone'),
            ('Ambient', 'Ambient', 'the world\'s ambient term'),
            ('Emit', 'Emit', 'what the surfaces emit: the box'),
            ('Shadow', 'Shadow', 'the lamps\' visibility, white where nothing is in the way'),
            ('AO', 'AO', 'ambient occlusion on its own'),
            ('Color', 'Color', 'the surface colour before any light'),
            ('Mist', 'Mist', 'Blender Internal\'s mist factor by distance'),
            ('Normal', 'Normal', 'the shading normal'),
            ('Light00', 'Light00 (the sun)', 'the first lamp\'s whole contribution'),
            ('Light01', 'Light01 (the blue fill)', 'the second lamp\'s whole contribution')):
        a = P[name]
        if a.shape[-1] == 1:
            a = np.repeat(a, 3, axis=-1)
        if name == 'Normal':
            a = a * 0.5 + 0.5
        tiles.append((to_image(a), label, desc))
    path = os.path.join(DOCS, 'halcyon_passes.png')
    size = sheet('HALCYON -- one frame, twelve passes (1.92)',
                 'the compositing passes of one render under Blender Internal\'s own names; Diffuse + Spec + Ambient + Emit is the Combined frame',
                 tiles, 3, path)
    t.done(path, size)


# -------------------------------------------------------------- worlds
def bryce_world(key, **kw):
    from halcyon.presets.skies import apply_sky
    w = World(mode='BRYCE')
    ok, msg = apply_sky(w, key)
    assert ok, msg
    w.mode = 'BRYCE'
    w.ambient = (0.20, 0.22, 0.28)
    for k, v in kw.items():
        assert hasattr(w, k), k
        setattr(w, k, v)
    return w


def bake_cube_strip(world, size):
    """The six faces of a cube map as one 6:1 strip (OpenGL order), each
    texel the engine's own sky (core.sky.evaluate) along that texel's
    direction -- the inverse of core.sky.cube_face_uv, checked against it."""
    from halcyon.core import sky as SKY
    c = (np.arange(size, dtype=np.float32) + 0.5) / size
    u, v = np.meshgrid(c, c)                    # rows run up, as the atlas
    sc, tc = 2 * u - 1, 1 - 2 * v
    one = np.ones_like(sc)
    gl = [(one, -tc, -sc), (-one, -tc, sc), (sc, one, tc),
          (sc, -one, -tc), (sc, -tc, one), (-sc, -tc, -one)]
    strip = np.ones((size, 6 * size, 4), np.float32)
    for f, (gx, gy, gz) in enumerate(gl):
        d = np.stack([gx, -gz, gy], -1).reshape(-1, 3)      # GL -> Blender
        face, uu, vv = SKY.cube_face_uv(d / np.linalg.norm(d, axis=1, keepdims=True))
        assert (face == f).all() and np.abs(uu - u.ravel()).max() < 1e-4 \
            and np.abs(vv - v.ravel()).max() < 1e-4
        rgb = np.asarray(SKY.evaluate(world, d), np.float32)[:, :3]
        strip[:, f * size:(f + 1) * size, :3] = rgb.reshape(size, size, 3)
    return strip


@sheet_fn
def worlds():
    """docs/halcyon_worlds.png -- World Light, the Cube Map world, sky types."""
    t = Timer('worlds')
    cam = toy_camera(eye=(2.2, -9.5, 1.5), target=(0, 0, 3.0), lens=24.0)
    tiles = []

    def frame(world, lights=()):
        st = settings(shadow_map_size=2048, shadow_samples=8)
        sc = toy_scene(st, lights=list(lights), world=world, camera=cam)
        if world.env_image is not None:
            sc.images[world.env_image.name] = world.env_image
        return shot(sc, st)

    tiles.append((frame(bryce_world('CLEAR_BLUE', sun_rotation=5.6)),
                  'No lamps, World Light off',
                  'a Bryce sky as a backdrop: the scene has only its ambient light'))
    tiles.append((frame(bryce_world('CLEAR_BLUE', sun_rotation=5.6, world_light=True)),
                  'No lamps, World Light on',
                  'the same sky: its sun is now a real light, with its direction, colour and shadow'))
    tiles.append((frame(bryce_world('GOLDEN_HOUR', sun_rotation=5.5, world_light=True)),
                  'World Light: Golden Hour',
                  'a low sun behind the camera\'s shoulder: warm light on the toy, a long shadow'))
    tiles.append((frame(bryce_world('MOONLIT', sun_rotation=5.75, world_light=True,
                                     ambient=(0.09, 0.10, 0.15))),
                  'World Light: Moonlit Night',
                  'the moon, behind the camera, lights by its phase at a quarter of the sun\'s strength'))

    src = bryce_world('GOLDEN_HOUR', sun_rotation=5.5)
    cube = World(mode='CUBEMAP', ambient=(0.20, 0.22, 0.28), cube_source='SINGLE',
                 cube_layout='HSTRIP', cube_filter='BILINEAR', world_light=True)
    cube.env_image = ImageBuffer(name='skybox', pixels=bake_cube_strip(src, 256),
                                 colorspace='Linear')
    tiles.append((frame(cube),
                  'Cube Map world, World Light on',
                  'that Golden Hour sky baked to six 256-pixel faces: the light is found in the image'))
    w = World(mode='PAINTED', ambient=(0.3, 0.32, 0.36))
    from halcyon.core import sky as SKY
    SKY.apply_painted_look(w, 'GOUACHE_DAY')
    w.paint_look = 'GOUACHE_DAY'
    sun = Light(type='SUN', direction=(0.55, 0.5, -0.67), color=(1.0, 0.97, 0.9),
                energy=3.0, shadow='MAP')
    tiles.append((frame(w, [sun]),
                  'Painted sky (Gouache Day), a Sun lamp',
                  'a world with no sun of its own: it is lit by a lamp, as before'))
    path = os.path.join(DOCS, 'halcyon_worlds.png')
    size = sheet('HALCYON -- the world as a light, and the Cube Map world (1.92)',
                 'the toy with no lamps at all in five of six tiles: World Light turns the sky\'s own sun or moon into the scene\'s light',
                 tiles, 3, path)
    t.done(path, size)


# ------------------------------------------------------------- terrain
def sk(name, typ, default, link=None):
    """One input socket of a serialised node."""
    return {'name': name, 'type': typ, 'default': default, 'link': link}


def altitude_graph(alt_max):
    """The terrain material of tests/test_r253_terrain_tool.py: the
    Altitude & Slope node through a colour ramp (grass, earth, rock,
    snow), rock on the steep faces."""
    lut = [[0.2, 0.28, 0.12, 1.0]] * 11 + [[0.36, 0.30, 0.20, 1.0]] * 9 \
        + [[0.38, 0.36, 0.34, 1.0]] * 7 + [[0.92, 0.94, 0.97, 1.0]] * 5
    ins = [sk('Diffuse Color', 'RGBA', [0.5, 0.5, 0.5, 1], ['mix', 0]),
           sk('Diffuse Level', 'VALUE', 1.0), sk('Specular Level', 'VALUE', 0.05),
           sk('Ambient', 'VALUE', 0.6), sk('Opacity', 'VALUE', 1.0)]
    return {'output': 'out', 'nodes': {
        'alt': {'id': 'alt', 'bl_idname': 'HALCYON_AltitudeSlopeNode', 'props': {},
                'inputs': [sk('Minimum', 'VALUE', 0.0), sk('Maximum', 'VALUE', alt_max)],
                'outputs': [{'name': 'Altitude', 'type': 'VALUE'},
                            {'name': 'Factor', 'type': 'VALUE'},
                            {'name': 'Slope', 'type': 'VALUE'},
                            {'name': 'Orientation', 'type': 'VALUE'}]},
        'ramp': {'id': 'ramp', 'bl_idname': 'ShaderNodeValToRGB', 'props': {'lut': lut},
                 'inputs': [sk('Fac', 'VALUE', 0.5, ['alt', 1])],
                 'outputs': [{'name': 'Color', 'type': 'RGBA'},
                             {'name': 'Alpha', 'type': 'VALUE'}]},
        'mix': {'id': 'mix', 'bl_idname': 'ShaderNodeMix',
                'props': {'data_type': 'RGBA', 'blend_type': 'MIX', 'clamp_factor': True},
                'inputs': [sk('Factor', 'VALUE', 0.0, ['alt', 2]),
                           sk('A', 'RGBA', [1, 0, 1, 1], ['ramp', 0]),
                           sk('B', 'RGBA', [0.33, 0.31, 0.30, 1.0])],
                'outputs': [{'name': 'Result', 'type': 'RGBA'}]},
        'hal': {'id': 'hal', 'bl_idname': 'HALCYON_ShaderNode',
                'props': {'model': 'LAMBERT', 'toon_steps': 2}, 'inputs': ins,
                'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
        'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
                'inputs': [sk('Surface', 'SHADER', None, ['hal', 0]),
                           sk('Displacement', 'VECTOR', [0, 0, 0])],
                'outputs': []}}}


def quad_mesh_part(verts, faces, mat, obj):
    V = np.asarray(verts, np.float32)
    T = np.asarray([t for (a, b, c, d) in faces for t in ((a, b, c), (a, c, d))], np.int32)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    N = (N / np.where(ln < 1e-12, 1.0, ln)).astype(np.float32)
    return (V, N, np.zeros((len(V), 2), np.float32), T, mat, obj)


@sheet_fn
def terrain():
    """docs/halcyon_terrain.png -- the terrain tool's 1.92 landforms."""
    from halcyon.core import geometry as GEO
    t = Timer('terrain')
    rng = np.random.default_rng(21)
    pic = GEO.smooth_heights(rng.random((49, 49), dtype=np.float32), 3)
    pic = ((pic - pic.min()) / (pic.max() - pic.min())).astype(np.float32)
    size, height = 24.0, 5.0
    forms = (
        ('Archipelago', 'islands scattered over a sea floor, with the Water Plane',
         dict(kind='ARCHIPELAGO', island=0.0, feature_scale=8.0, seed=5, height=3.6), 0.12),
        ('Badlands', 'stacked strata cut by gullies, eight passes of hydraulic erosion',
         dict(kind='BADLANDS', hydraulic_iterations=8), None),
        ('River Valley', 'a trough with a flat floor, turned by Direction; water in the bed',
         dict(kind='VALLEY', direction=2.3, island=0.0), 0.14),
        ('From a picture', 'heights read from an image, then ten passes of thermal erosion and fractal detail',
         dict(kind='PICTURE', heightmap=pic, thermal_iterations=10, detail_octaves=3,
              detail_amount=0.15, island=0.3), 0.35),
        ('Mountain, terraced', 'older, for comparison: the fractal mountain in six terraces',
         dict(kind='MOUNTAIN', terraces=6), None),
        ('Volcano', 'older, for comparison: a cone with its caldera, as an island',
         dict(kind='VOLCANO', sea_level=0.12), 0.25),
    )
    tiles = []
    for label, desc, kw, water in forms:
        kw = dict(dict(seed=3, height=height), **kw)
        tv, tf = GEO.terrain(size=size, divisions=128, **kw)
        parts = [quad_mesh_part(tv, tf, 0, 0)]
        mats = [Material(name='Terrain', index=0, graph=altitude_graph(height))]
        objs = [('Terrain', (0, 0, 0))]
        if water is not None:
            zmin = min(p[2] for p in tv)
            wv, wf = GEO.water_quad(size, zmin + water)
            parts.append(quad_mesh_part(wv, wf, 1, 1))
            mats.append(Material(name='Water', index=1, model='PHONG',
                                 diffuse=(0.10, 0.32, 0.45), specular_level=0.9,
                                 glossiness=80.0, opacity=0.72))
            objs.append(('Water', (0, 0, 0)))
        st = settings(shadow_map_size=2048, shadow_samples=4)
        world = bryce_world('CLEAR_BLUE', sun_rotation=5.3, sun_elevation=0.5,
                            world_light=True, ambient=(0.26, 0.29, 0.36))
        sc = Scene(mesh=finish_mesh(parts, smooth_objs=(0,)), materials=mats,
                   objects=objects(objs), lights=[], world=world, settings=st,
                   camera=toy_camera(eye=(20.0, -22.0, 9.5), target=(0, 0, 1.0), lens=40.0))
        sc.images = {}
        tiles.append((shot(sc, st), label, desc))
    path = os.path.join(DOCS, 'halcyon_terrain.png')
    size_b = sheet('HALCYON -- the terrain tool: four landforms new in 1.92, two older ones',
                   'Add > Mesh > Halcyon terrain meshes under the Altitude & Slope material, lit by the sky\'s own sun (World Light), no lamps',
                   tiles, 3, path)
    t.done(path, size_b)


# ---------------------------------------------------------- converters
_SOCK_TYPE = {'NodeSocketColor': 'RGBA', 'NodeSocketFloat': 'VALUE',
              'NodeSocketFloatFactor': 'VALUE', 'NodeSocketVector': 'VECTOR',
              'NodeSocketShader': 'SHADER', 'NodeSocketInt': 'VALUE'}


def converted_graph(color, roughness, target, choice):
    """A Principled BSDF of `color` run through the add-on's own
    Convert to Anime / Cartoon / Game code (convert.convert_material_to)
    on the test suite's stand-in node tree, then serialised as the
    exporter would: the node's props and each socket's value."""
    import importlib
    import types
    from halcyon.tests import test_r253_convert_buttons as TC
    SN = TC._nodes()                      # the node module under the fake bpy
    CV = importlib.import_module('halcyon.convert')
    EX = importlib.import_module('halcyon.export')
    tree = TC._Tree(SN)
    src = TC._Node('ShaderNodeBsdfPrincipled', 'Principled BSDF')
    for name, d in (('Base Color', list(color) + [1.0]), ('Metallic', 0.0),
                    ('Roughness', roughness), ('IOR', 1.45), ('Alpha', 1.0),
                    ('Specular IOR Level', 0.5),
                    ('Emission Color', [1.0, 1.0, 1.0, 1.0]),
                    ('Emission Strength', 0.0)):
        src.inputs.new('', name, d)
    src.inputs.new('NodeSocketVector', 'Normal', None)
    src.outputs.new('NodeSocketShader', 'BSDF')
    tree.nodes.append(src)
    out = tree.nodes.new('ShaderNodeOutputMaterial')
    out.is_active_output = True
    tree.links.new(src.outputs[0], out.inputs.get('Surface'))
    mat = types.SimpleNamespace(name='Mat', name_full='Mat', use_nodes=True,
                                node_tree=tree,
                                halcyon=types.SimpleNamespace(use_override=True))
    ok, msg = CV.convert_material_to(mat, target, choice)
    assert ok, msg
    idn = CV.TARGET_NODES[target]
    node = next(n for n in tree.nodes if n.bl_idname == idn)
    cls = getattr(SN, {'ANIME': 'HALCYON_AnimeShaderNode', 'CARTOON': 'HALCYON_CartoonNode',
                       'CONSOLE': 'HALCYON_ConsoleShaderNode'}[target])
    kinds = {name: kind for kind, name, _d in cls.SOCKETS}
    ins = []
    for sock in node.inputs:
        assert not getattr(sock, 'is_linked', False), sock.name
        d = sock.default_value
        if d is not None and not isinstance(d, (int, float, bool, str)):
            d = [float(x) for x in d]
        ins.append(sk(sock.name, _SOCK_TYPE[kinds[sock.name]], d))
    props = {p: getattr(node, p) for p in EX.NODE_PROPS[idn] if hasattr(node, p)}
    return {'output': 'out', 'nodes': {
        'n': {'id': 'n', 'bl_idname': idn, 'props': props, 'inputs': ins,
              'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
        'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
                'inputs': [sk('Surface', 'SHADER', None, ['n', 0])], 'outputs': []}}}


@sheet_fn
def converters():
    """docs/halcyon_converters.png -- Convert to Anime / Cartoon / Game."""
    t = Timer('converters')
    rough = (0.9, 0.35, 0.5, 0.4, 0.5)
    variants = (
        ('The source: Principled BSDF materials', 'five plain materials, shaded by the Master Shader\'s reading of them', None, None, {}),
        ('Convert to Anime (Style: 80s TV)', 'the Anime Shader: kage tones in place of a falloff, the cel\'s highlight',
         'ANIME', {'style': 'TV_80S', 'compat': 'NONE'}, dict(outline=True, outline_width=2)),
        ('Convert to Anime (Style: Modern)', 'the same button under another entry of the Style menu',
         'ANIME', {'style': 'MODERN_20S', 'compat': 'NONE'}, dict(outline=True, outline_width=2)),
        ('Convert to Cartoon (Era: Golden Age, 1930s-40s)', 'the Cartoon Shader: paint, not light -- one shadow colour, an ink line',
         'CARTOON', {'era': 'GOLDEN_40S'}, dict(outline=True, outline_width=3)),
        ('Convert to Game (PlayStation)', 'the Console Emulation Shader as the PlayStation\'s Gouraud type',
         'CONSOLE', {'console': 'PS1'}, {}),
        ('Convert to Game (Nintendo 64)', 'the same button with the scene\'s machine set to the Nintendo 64',
         'CONSOLE', {'console': 'N64'}, {}),
    )
    tiles = []
    for label, desc, target, choice, extra in variants:
        st = settings(shadow_map_size=2048, shadow_samples=8, **extra)
        sc = toy_scene(st, cells=12)
        for m, r in zip(sc.materials, rough):
            if target is None:
                m.model, m.roughness = 'PHONG', r
            else:
                m.graph = converted_graph(m.diffuse, r, target, choice)
        tiles.append((shot(sc, st), label, desc))
    path = os.path.join(DOCS, 'halcyon_converters.png')
    size = sheet('HALCYON -- Convert to Anime, Convert to Cartoon, Convert to Game (1.92)',
                 'the same five materials through the Material panel\'s converter buttons; the ink line of the cel tiles is the render\'s Outline setting, switched on for them',
                 tiles, 3, path)
    t.done(path, size)


# ------------------------------------------------------------- mapping
def map_image(size=256, squares=4):
    """A checker whose light squares run red along x and green along y,
    so the way a projection lays the image down can be read."""
    yy, xx = np.mgrid[0:size, 0:size]
    on = ((xx * squares // size + yy * squares // size) % 2) == 0
    img = np.ones((size, size, 4), np.float32)
    img[..., 0] = np.where(on, 0.25 + 0.75 * xx / (size - 1), 0.16)
    img[..., 1] = np.where(on, 0.25 + 0.75 * yy / (size - 1), 0.18)
    img[..., 2] = np.where(on, 0.35, 0.30)
    return img


def atlas_image(cell=64):
    """A 3 x 2 cube atlas: six flat colours, each with a darker frame."""
    cols = [(0.90, 0.30, 0.28), (0.95, 0.62, 0.22), (0.92, 0.85, 0.30),
            (0.35, 0.72, 0.40), (0.30, 0.55, 0.88), (0.62, 0.42, 0.80)]
    img = np.ones((2 * cell, 3 * cell, 4), np.float32)
    for i, c in enumerate(cols):
        r, q = divmod(i, 3)
        tile = np.empty((cell, cell, 3), np.float32)
        tile[:] = np.asarray(c, np.float32) * 0.55
        tile[6:-6, 6:-6] = c
        img[r * cell:(r + 1) * cell, q * cell:(q + 1) * cell, :3] = tile
    return img


@sheet_fn
def mapping():
    """docs/halcyon_mapping.png -- Tri-Planar, the Projector's modes, Hex Grid."""
    from halcyon.tests import test_r253_mapping as TM
    t = Timer('mapping')

    def img_node(link, image):
        n = TM.tex_image_node('FLAT', image=image, interp='Linear', link=link)
        n['id'] = 'im'
        return n

    def proj(mode, image='map', scale=1.0, axis='Z'):
        # Object coordinates in: the projection is about the object's origin
        tc = {'id': 'tc', 'bl_idname': 'ShaderNodeTexCoord', 'props': {}, 'inputs': [],
              'outputs': [{'name': k, 'type': 'VECTOR'} for k in (
                  'Generated', 'Normal', 'UV', 'Object', 'Camera', 'Window', 'Reflection')]}
        p = TM.projector(mode, axis, scale=scale, link=None)
        p['id'] = 'pj'
        p['inputs'][0]['link'] = ['tc', 3]
        return {'tc': tc, 'pj': p, 'im': img_node('pj', image)}, ['im', 0]

    def tri():
        n = TM.tri_texture_node(image='map', interp='Linear', scale=0.5, blend=0.25,
                                link_n=None, link_v=None)
        return {'tt': n}, ['tt', 0]

    def hexes():
        h = TM.hex_node('POINTY', scale=8.0, link=None)
        lut = [[0.93, 0.80, 0.42, 1.0], [0.85, 0.45, 0.30, 1.0], [0.40, 0.62, 0.45, 1.0],
               [0.32, 0.48, 0.75, 1.0], [0.70, 0.52, 0.80, 1.0], [0.90, 0.88, 0.80, 1.0]]
        ramp = {'id': 'rp', 'bl_idname': 'ShaderNodeValToRGB',
                'props': {'lut': [c for c in lut for _ in range(6)]},
                'inputs': [sk('Fac', 'VALUE', 0.5, ['h', 1])],
                'outputs': [{'name': 'Color', 'type': 'RGBA'},
                            {'name': 'Alpha', 'type': 'VALUE'}]}
        mix = {'id': 'mx', 'bl_idname': 'ShaderNodeMix',
               'props': {'data_type': 'RGBA', 'blend_type': 'MIX', 'clamp_factor': True},
               'inputs': [sk('Factor', 'VALUE', 0.0, ['lt', 0]),
                          sk('A', 'RGBA', [1, 0, 1, 1], ['rp', 0]),
                          sk('B', 'RGBA', [0.08, 0.08, 0.10, 1.0])],
               'outputs': [{'name': 'Result', 'type': 'RGBA'}]}
        # Edge is 1 at a cell's centre and 0 on its edge: the grout is Edge < 0.07
        lt = {'id': 'lt', 'bl_idname': 'ShaderNodeMath', 'props': {'operation': 'LESS_THAN'},
              'inputs': [sk('Value', 'VALUE', 0.5, ['h', 2]), sk('Value', 'VALUE', 0.07)],
              'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
        return {'h': h, 'rp': ramp, 'mx': mix, 'lt': lt}, ['mx', 0]

    variants = (
        ('Tri-Planar Texture', 'three planar projections blended by the normal: no UV map, no seam', tri),
        ('Projector: Cube Atlas', 'six faces by the normal\'s dominant axis, into a 3 x 2 atlas',
         lambda: proj('CUBE', 'atlas')),
        ('Projector: Equirectangular', 'longitude and latitude about the object\'s Z axis',
         lambda: proj('EQUIRECT')),
        ('Projector: Mirror Ball', 'the GL_SPHERE_MAP formula on the same coordinate',
         lambda: proj('MIRROR_BALL')),
        ('Projector: Capped Cylinder', 'the image round the side, a flat lid where the surface turns up',
         lambda: proj('CAPPED_CYLINDER')),
        ('Hex Grid', 'hexagonal cells over the UV map: Cell ID through a colour ramp, Edge as grout', hexes),
    )
    tiles = []
    for label, desc, build in variants:
        st = settings(shadow_map_size=2048, shadow_samples=8)
        sc = toy_scene(st)
        sc.images['map'] = ImageBuffer(name='map', pixels=map_image())
        sc.images['atlas'] = ImageBuffer(name='atlas', pixels=atlas_image())
        # the generators measure from the object's origin: put it at the
        # toy's middle (the whole scene moves down, camera included)
        sc.mesh.verts[:, 2] -= 2.0
        sc.camera.matrix_world[2, 3] -= 2.0
        nodes, link = build()
        for m in sc.materials[0 if build is hexes else 1:]:
            m.graph = TM._ball_master(sc, nodes, link)
        tiles.append((shot(sc, st), label, desc))
    path = os.path.join(DOCS, 'halcyon_mapping.png')
    size = sheet('HALCYON -- more mapping types: Tri-Planar, the Projector\'s new modes, Hex Grid (1.92)',
                 'one image (a checker running red along x, green along y) on the four parts of the toy: each tile is a different coordinate generator',
                 tiles, 3, path)
    t.done(path, size)


# -------------------------------------------------------- coded shader
#: the README's own example, verbatim
GLSL_RIM = """\
uniform vec3 tint = vec3(1.0, 0.6, 0.2);
uniform float rimPower = 2.5;

in vec3 vNormal;
in vec3 vView;

out vec4 Color;

void main() {
    float rim = pow(1.0 - abs(dot(normalize(vNormal), normalize(vView))), rimPower);
    Color = vec4(tint * rim, 1.0);
}
"""

GLSL_BRICK = """\
uniform vec3 brick = vec3(0.72, 0.30, 0.22);
uniform vec3 mortar = vec3(0.86, 0.84, 0.78);
uniform float rows = 5.0;

in vec3 vPosition;

out vec4 Color;

void main() {
    float y = vPosition.z * rows;
    float row = floor(y);
    float x = (atan(vPosition.y, vPosition.x) / 6.2831853 + 0.5) * rows * 4.0
            + 0.5 * mod(row, 2.0);
    vec2 f = vec2(fract(x), fract(y));
    float inBrick = step(0.06, f.x) * step(0.12, f.y);
    float shade = 0.85 + 0.15 * fract(sin(row * 12.9898 + floor(x) * 78.233) * 43758.5453);
    Color = vec4(mix(mortar, brick * shade, inBrick), 1.0);
}
"""

GLSL_SKY = """\
uniform vec3 top = vec3(0.10, 0.16, 0.45);
uniform vec3 low = vec3(1.00, 0.55, 0.30);
uniform float bands = 9.0;

in vec3 vPosition;

out vec4 Color;

void main() {
    vec3 d = normalize(vPosition);
    float h = clamp(d.z * 1.6 + 0.1, 0.0, 1.0);
    float stepped = floor(h * bands) / bands;
    vec3 sky = mix(low, top, stepped);
    vec3 sunDir = normalize(vec3(-0.62, 1.0, 0.24));
    float sun = step(0.985, dot(d, sunDir));
    float stripe = step(0.5, fract(d.z * 40.0));
    sky = mix(sky, vec3(1.0, 0.92, 0.55), sun * (d.z > 0.2 ? 1.0 : stripe));
    Color = vec4(sky, 1.0);
}
"""


def code_node(source, sockets):
    """A Coded Shader node: `sockets` is [(label, type, uniform, default)]."""
    return {'id': 'code', 'bl_idname': 'HALCYON_CodeNode',
            'props': {'source_text': source, 'language': 'GLSL'},
            'inputs': [{'name': n, 'type': t, 'uniform': u, 'default': d, 'link': None}
                       for n, t, u, d in sockets],
            'outputs': [{'name': 'Color', 'key': 'Color', 'type': 'RGBA'}]}


def coded_material(index, source, sockets, into, diffuse=(0.8, 0.8, 0.8)):
    """The Master Shader with the coded node's Color linked into `into`."""
    from halcyon.shaders.compiler import compile_shader
    from halcyon.tests.test_r251_material_nodes import _master_ins
    ins = _master_ins(diffuse=diffuse)
    for s_ in ins:
        if s_['name'] == into:
            s_['link'] = ['code', 0]
        if s_['name'] == 'Specular Level':
            s_['default'] = 0.2
    g = {'output': 'out', 'nodes': {
        'code': code_node(source, sockets),
        'hal': {'id': 'hal', 'bl_idname': 'HALCYON_ShaderNode',
                'props': {'model': 'PHONG', 'toon_steps': 2}, 'inputs': ins,
                'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
        'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
                'inputs': [sk('Surface', 'SHADER', None, ['hal', 0]),
                           sk('Displacement', 'VECTOR', [0, 0, 0])],
                'outputs': []}}}
    m = Material(name=f'Coded{index}', index=index, graph=g)
    m.programs = {'code': compile_shader(source)}
    return m


@sheet_fn
def coded():
    """docs/halcyon_coded_shader.png -- GLSL as a material and as a world."""
    from halcyon.shaders.compiler import compile_shader
    t = Timer('coded')
    tiles = []
    rim_socks = [('Tint', 'VECTOR', 'tint', [1.0, 0.6, 0.2]), ('Rim Power', 'VALUE', 'rimPower', 2.5)]
    brick_socks = [('Brick', 'VECTOR', 'brick', [0.72, 0.30, 0.22]),
                   ('Mortar', 'VECTOR', 'mortar', [0.86, 0.84, 0.78]), ('Rows', 'VALUE', 'rows', 5.0)]

    st = settings(shadow_map_size=2048, shadow_samples=8)
    sc = toy_scene(st, world=night_world())
    sc.lights[0].energy = 1.2
    for i in range(1, 5):
        sc.materials[i] = coded_material(i, GLSL_RIM, rim_socks, 'Self-Illumination',
                                         diffuse=(0.10, 0.10, 0.14))
    tiles.append((shot(sc, st), 'The rim shader printed above, as a material',
                  'its Color output in the Master Shader\'s Self-Illumination, on all four parts'))

    st = settings(shadow_map_size=2048, shadow_samples=8)
    sc = toy_scene(st)
    for i in range(1, 5):
        sc.materials[i] = coded_material(i, GLSL_BRICK, brick_socks, 'Diffuse Color')
    tiles.append((shot(sc, st), 'A procedural in 20 lines of GLSL',
                  'bricks from vPosition into Diffuse Color: lit and shadowed like any material'))

    st = settings(shadow_map_size=2048, shadow_samples=8)
    w = World(mode='NODES', ambient=(0.30, 0.26, 0.34))
    w.graph = {'output': 'w', 'nodes': {
        'code': code_node(GLSL_SKY, [('Top', 'VECTOR', 'top', [0.10, 0.16, 0.45]),
                                     ('Low', 'VECTOR', 'low', [1.00, 0.55, 0.30]),
                                     ('Bands', 'VALUE', 'bands', 9.0)]),
        'bg': {'id': 'bg', 'bl_idname': 'ShaderNodeBackground', 'props': {},
               'inputs': [sk('Color', 'RGBA', [0, 0, 0, 1], ['code', 0]),
                          sk('Strength', 'VALUE', 1.0)],
               'outputs': [{'name': 'Background', 'type': 'SHADER'}]},
        'w': {'id': 'w', 'bl_idname': 'ShaderNodeOutputWorld', 'props': {},
              'inputs': [sk('Surface', 'SHADER', None, ['bg', 0])], 'outputs': []}}}
    w.programs = {'code': compile_shader(GLSL_SKY)}
    sc = toy_scene(st, world=w, camera=toy_camera(eye=(2.2, -9.5, 1.5), target=(0, 0, 3.0), lens=24.0),
                   lights=[Light(type='SUN', direction=(0.62, -1.0, -0.4), color=(1.0, 0.8, 0.6),
                                 energy=2.5, shadow='MAP')])
    tiles.append((shot(sc, st), 'A Coded Shader as the world',
                  'the same node in the World tree: a banded sky and a striped sun, written in GLSL'))
    path = os.path.join(DOCS, 'halcyon_coded_shader.png')
    size = sheet('HALCYON -- the Coded Shader node: GLSL compiled by the engine\'s own compiler',
                 'three shaders run by the NumPy backend on the CPU road; the GPU road inlines the same source',
                 tiles, 3, path)
    t.done(path, size)


# -------------------------------------------------------------- extras
def dimple_image(size=256, n=8):
    """A height map: n x n round dimples."""
    c = (np.arange(size, dtype=np.float32) + 0.5) / size * n
    fx, fy = np.meshgrid(c % 1.0 - 0.5, c % 1.0 - 0.5)
    h = np.clip(1.0 - np.sqrt(fx * fx + fy * fy) / 0.42, 0.0, 1.0)
    h = h * h * (3 - 2 * h)
    img = np.ones((size, size, 4), np.float32)
    img[..., :3] = h[..., None]
    return img


def bump_material(index, diffuse, strength):
    """The Master Shader with an Image Texture -> Bump chain on Normal."""
    from halcyon.tests.test_r251_material_nodes import _master_ins
    ins = _master_ins(diffuse=diffuse)
    names = [s_['name'] for s_ in ins]
    if 'Normal' not in names:
        ins.append(sk('Normal', 'VECTOR', [0, 0, 0]))
    for s_ in ins:
        if s_['name'] == 'Normal':
            s_['link'] = ['bump', 0]
    g = {'output': 'out', 'nodes': {
        'htex': {'id': 'htex', 'bl_idname': 'ShaderNodeTexImage',
                 'props': {'image': 'dimples', 'interpolation': 'Cubic'},
                 'inputs': [sk('Vector', 'VECTOR', [0, 0, 0])],
                 'outputs': [{'name': 'Color', 'type': 'RGBA'},
                             {'name': 'Alpha', 'type': 'VALUE'}]},
        'bump': {'id': 'bump', 'bl_idname': 'ShaderNodeBump', 'props': {'invert': False},
                 'inputs': [sk('Strength', 'VALUE', strength), sk('Distance', 'VALUE', 0.6),
                            sk('Height', 'VALUE', 0.5, ['htex', 0]),
                            sk('Normal', 'VECTOR', [0, 0, 0])],
                 'outputs': [{'name': 'Normal', 'type': 'VECTOR'}]},
        'hal': {'id': 'hal', 'bl_idname': 'HALCYON_ShaderNode',
                'props': {'model': 'PHONG', 'toon_steps': 2}, 'inputs': ins,
                'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
        'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
                'inputs': [sk('Surface', 'SHADER', None, ['hal', 0]),
                           sk('Displacement', 'VECTOR', [0, 0, 0])],
                'outputs': []}}}
    return Material(name=f'Bump{index}', index=index, graph=g)


@sheet_fn
def extras():
    """docs/halcyon_extras.png -- region, halos, bump, shafts, square spot, light styles."""
    t = Timer('extras')
    tiles = []

    # the render region
    st = settings(shadow_map_size=2048, shadow_samples=8, use_border=True,
                  border_min_x=0.27, border_max_x=0.80, border_min_y=0.08, border_max_y=0.70)
    tiles.append((shot(toy_scene(st), st), 'Render Region',
                  'Blender\'s Ctrl+B border: only the box is shaded; the frame outside it stays empty'))

    # halos
    st = settings(shadow_map_size=1024)
    sc = toy_scene(st, world=night_world())
    sc.lights[0].energy = 0.8
    base = {'size': 0.9, 'hardness': 50, 'add': 0.6, 'alpha': 1.0, 'seed': 3, 'rings': 0,
            'lines': 0, 'star_points': 0, 'xalpha': False, 'soft': False, 'shaded': False}
    sc.halos = []
    for pos, kw in (((-2.4, 0.0, 3.3), dict(color=(1.0, 0.7, 0.3))),
                    ((2.3, 0.0, 3.4), dict(color=(0.5, 0.8, 1.0), rings=4)),
                    ((-2.6, -1.0, 1.2), dict(color=(1.0, 0.45, 0.6), lines=10)),
                    ((2.5, -1.0, 1.3), dict(color=(0.7, 1.0, 0.6), star_points=5, size=1.1))):
        m = Material(name=f'Halo{len(sc.materials)}', index=len(sc.materials),
                     halo=dict(base, **kw))
        sc.materials.append(m)
        sc.halos.append({'mat': m.index, 'pos': np.array([pos], np.float32)})
    tiles.append((shot(sc, st), 'Halos',
                  'what the Halo node exports: a glow, rings, lines and a star, depth-tested against the toy'))

    # bump
    st = settings(shadow_map_size=2048, shadow_samples=8)
    sc = toy_scene(st, camera=toy_camera(eye=(2.6, -6.4, 3.6), target=(0, 0, 2.0), lens=42.0))
    sc.images['dimples'] = ImageBuffer(name='dimples', pixels=dimple_image())
    for i in (1, 3):
        sc.materials[i] = bump_material(i, sc.materials[i].diffuse, 0.5)
    tiles.append((shot(sc, st), 'Bump',
                  'a height image through the Bump node, on the body and the head only'))

    # light shafts, thrown by the world's own sun
    st = settings(shadow_map_size=2048, shadow_samples=8, shaft_threshold=0.9,
                  shaft_length=0.6, shaft_samples=48)
    w = bryce_world('GOLDEN_HOUR', world_light=True, world_light_shafts=0.3)
    sc = toy_scene(st, [], w, toy_camera(eye=(2.2, -9.5, 1.5), target=(0, 0, 3.0), lens=24.0))
    tiles.append((shot(sc, st), 'Light Shafts from the World Light',
                  'the Golden Hour sky with World Light > Shafts 0.3: the sun\'s light smeared into rays'))

    # square spot with its beam
    st = settings(spot_cones=True, shadow_map_size=1024)
    spot = Light(type='SPOT', position=(-4.0, -3.4, 9.0), direction=(4.2, 3.7, -7.6),
                 energy=2600.0, spot_size=0.7, spot_blend=0.1, shadow='MAP',
                 decay='INVERSE_SQUARE', color=(0.8, 0.9, 1.0), spot_square=True,
                 volumetric=4.0, volumetric_occlusion=True)
    cam = toy_camera(eye=(3.6, -9.8, 5.0), target=(0.9, 0.2, 1.5), lens=36.0)
    tiles.append((shot(toy_scene(st, [spot], night_world(), cam), st), 'Square spot',
                  'Blender Internal\'s Square: the cone is a pyramid, and its visible beam follows it'))

    # light styles: four moments of one lamp
    quad = Image.new('RGB', (480, 360))
    for i, tm in enumerate((0.0, 0.6, 1.2, 2.5)):
        st = settings(240, 180, shadow_map_size=1024)
        lamp = Light(type='POINT', position=(-2.6, -3.2, 3.4), energy=450.0, shadow='MAP',
                     decay='INVERSE_SQUARE', color=(1.0, 0.75, 0.45),
                     light_style='SLOW_STRONG_PULSE', light_style_rate=10.0)
        sc = toy_scene(st, [lamp], night_world())
        sc.fps, sc.time, sc.frame = 24.0, tm, int(round(tm * 24)) + 1
        quad.paste(shot(sc, st), ((i % 2) * 240, (i // 2) * 180))
    tiles.append((quad, 'Light Styles',
                  'Quake\'s Slow Strong Pulse on one lamp: four 240x180 frames at 0.0, 0.6, 1.2 and 2.5 s'))

    path = os.path.join(DOCS, 'halcyon_extras.png')
    size = sheet('HALCYON -- more of 1.92: the render region, halos, bump, shafts, lamp options',
                 'six features, one tile each, on the same toy',
                 tiles, 3, path)
    t.done(path, size)


def main(argv):
    if '--list' in argv:
        for k, f in SHEETS.items():
            print(f'{k:14s} {(f.__doc__ or "").strip()}')
        return 0
    names = [a for a in argv if not a.startswith('-')] or list(SHEETS)
    for n in names:
        SHEETS[n]()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
