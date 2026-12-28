"""R257: the GPU device interpolates with the rasteriser's own third
barycentric.

The G-buffer the passes read is one texture, `ids = (b0, b1, b2, triangle)`,
and every attribute a pass interpolates is `a * b0 + b * b1 + c * b2`. Until
this round the third channel was not the rasteriser's b2 but one rebuilt as
`1 - b0 - b1`, by `gpu/gbuffer.pack_ids`, by the compute kernel's ids image
and by the real-time road's geometry pass, in step with one another. In
float32 the two are different numbers: one step apart on three covered
pixels in four. The CPU's shading reads the stored one, so every position,
normal, uv and colour the driver interpolated sat a last bit beside the
CPU's, and whatever picks a texel or rounds to 8 bits downstream turned that
bit into a pixel.

Each test below fails on the tree before this round:

    (P) the pack             pack_ids carries the fill's three barycentrics
                             verbatim; its CPU mirror reads the same third;
                             the G-buffer reader's position, run by the
                             simulator, is the CPU fetch's bit for bit
    (F) the frames           the three divergences docs-dev/r256 measured
                             and left open (sections 8 and 9): Vertex
                             Snapping with an image texture, a filtered
                             texture under a corner-rate combine, and a
                             Principled Metallic on a painted layer under
                             the console combines. Each frame is the CPU
                             device's at 1e-4
    (K) the compute kernel   its ids image is byte for byte what pack_ids
                             packs from the CPU fill's own G-buffer, the
                             screen-linear image beside it, and a pixel the
                             tie referral replays carries the replay's
                             third. For the first to hold, the kernel's
                             resolve forms its third screen weight by the
                             fill's product (it divided)
    (T) real time            the geometry pass writes its interpolant
                             whole, and the fake device's twin of it hands
                             over the picture pack_ids packs from the
                             twin's own fill, byte for byte

One law in (K) turns on the machine. The batched CPU fill sums a clipped
triangle's corner weights with np.einsum, and a NumPy that fuses the
multiply and the add there (arm64) stores a barycentric one float step
beside the sequential statement the kernel writes. Where it does, the bits
are required off the clipped triangles and two float steps granted on
them; test_render's `_kernel_is_fill` probes which machine this is. On
x86-64 every check of (K) is the bits. This round's first CI run found it.

Nothing here has run on a driver: the frames are the fake device's (the
pass's own GLSL through the simulator, float32) and the kernel is run by
the same front-end.

    python -m halcyon.tests.test_r257_barycentric
"""
import contextlib
import io
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_principled as P55
from . import test_r255_realtime as RT55
from . import test_r256_principled as P56
from .scenebuild import demo_scene
from .test_render import _fill_sum_is_sequential, _kernel_is_fill
from ..core import raster
from ..core import render as R
from ..core.settings import RenderSettings
from ..core.texture import Texture
from ..gpu import craster as CRA
from ..gpu import device
from ..gpu import gbuffer as GB
from ..gpu import realtime as RTM
from ..gpu.glsl_shading import GLSL
from ..shaders.compiler import try_compile

FAILS = []
W, H = 64, 48
#: the bar the Principled suites set for the driver's pass against the
#: CPU's frame. The widest any case measures is printed beside its check
TOL = 1e-4


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def _quiet(fn, *args, **kw):
    """`fn` with the renderer's console lines kept out of the report."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


def _fill(snap=0.0, depth_bits=24, lin=False):
    """(scene, view-projection, the CPU fill's G-buffer) of the demo
    scene at this file's size."""
    st = RenderSettings()
    st.resolution_x, st.resolution_y = W, H
    sc = demo_scene(st, with_texture=True)
    _v, _p, vp, _e = R.camera_matrices(sc.camera, W, H)
    g = raster.GBuffer(W, H)
    if lin:
        g.alloc_linear()
    raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g,
                     snap=snap, depth_bits=depth_bits)
    return sc, vp, g


# ------------------------------------------------------------ (P) the pack


def test_p1_the_pack_carries_the_rasterisers_three_barycentrics():
    _sc, _vp, g = _fill()
    cov = g.tri >= 0
    n = int(cov.sum())
    ids = GB.pack_ids(g)
    rebuilt = (1.0 - g.bary[:, :, 0] - g.bary[:, :, 1]).astype(np.float32)
    apart = int((rebuilt[cov] != g.bary[cov][:, 2]).sum())
    check('the two thirds are different numbers: 1 - b0 - b1 is not the '
          'stored b2 on more than half of the covered pixels',
          n > 1000 and apart > n // 2,
          f'{apart} of {n}, at most '
          f'{float(np.abs(rebuilt[cov] - g.bary[cov][:, 2]).max()):.2e} apart')
    check('pack_ids carries the stored three, bit for bit, on every '
          'covered pixel', np.array_equal(ids[cov][:, :3], g.bary[cov]),
          f'{int((ids[cov][:, :3] != g.bary[cov]).any(axis=1).sum())} '
          'pixels differ')
    check('... and the triangle beside them, -1 where nothing covers',
          np.array_equal(ids[:, :, 3], g.tri.astype(np.float32))
          and bool((ids[~cov][:, 3] == -1.0).all()))
    check('a texel nothing covers carries the G-buffer\'s own zeros (the '
          'compute kernel\'s and the real-time clear\'s (0, 0, 0, -1))',
          np.array_equal(ids[~cov],
                         np.tile(np.float32([0, 0, 0, -1]),
                                 (int((~cov).sum()), 1))))


def test_p2_the_cpu_mirror_and_the_reader_interpolate_as_the_cpu_does():
    sc, _vp, g = _fill()
    cov = g.tri >= 0
    yy, xx = np.nonzero(cov)
    # what the CPU's shading interpolates: ShadeJob.attributes -> fetch
    P = raster.fetch(sc.mesh.verts, sc.mesh.tris, g.tri[yy, xx],
                     g.bary[yy, xx])
    N = raster.fetch(sc.mesh.normals, sc.mesh.tris, g.tri[yy, xx],
                     g.bary[yy, xx])
    mp = GB.cpu_reconstruct(sc.mesh, g, 0)[yy, xx]
    mn = GB.cpu_reconstruct(sc.mesh, g, 1)[yy, xx]
    check('cpu_reconstruct is the CPU fetch bit for bit: positions',
          np.array_equal(mp, P),
          f'{int((mp != P).any(axis=1).sum())} of {yy.size} pixels differ')
    check('... and normals', np.array_equal(mn, N),
          f'{int((mn != N).any(axis=1).sum())} of {yy.size} pixels differ')
    prog, err = try_compile(GLSL + GB.GLSL + """
uniform vec2 hal_screen;
out vec4 Color;
void main() {
    HalcyonFragment f = hal_read_gbuffer(hal_screen);
    Color = vec4(f.P, f.covered ? 1.0 : 0.0);
}
""", 'GLSL')
    if not check('the G-buffer reader compiles', prog is not None, str(err)):
        return
    attrs, side = GB.pack_attributes(sc.mesh)
    Y, X = np.mgrid[0:H, 0:W]
    uv = np.stack([(X.ravel() + 0.5) / W, (Y.ravel() + 0.5) / H],
                  1).astype(np.float32)
    n = W * H
    out = prog.run({
        'hal_gb_ids': Texture(GB.pack_ids(g), colorspace='Non-Color',
                              filt='NEAREST', wrap='EXTEND'),
        'hal_gb_attrs': Texture(attrs, colorspace='Non-Color',
                                filt='NEAREST', wrap='EXTEND'),
        'hal_attr_side': np.full(n, float(side), np.float32),
        'hal_slot_count': np.full(n, float(GB.SLOTS), np.float32),
        'hal_screen': uv}, {}, n)[0]['Color']
    got = np.asarray(out, np.float32)[:, :3].reshape(H, W, 3)[yy, xx]
    check('the reader\'s position, run by the simulator from the packed '
          'texture, is the CPU fetch bit for bit', np.array_equal(got, P),
          f'{int((got != P).any(axis=1).sum())} of {yy.size} pixels differ, '
          f'at most {float(np.abs(got - P).max()):.2e}')


# ---------------------------------------------------------- (F) the frames


def _frame(label, pair, graph, **kw):
    cpu, gpu, v = _quiet(pair, graph, **kw)
    d = np.abs(cpu - gpu).max(axis=2)
    check(label, v.get('engaged') and float(d.max()) <= TOL,
          f'{float(d.max()):.2e} apart, {int((d > TOL).sum())} pixels past '
          f'the bar' + ('' if v.get('engaged') else f' ({v.get("why")})'))


def _master_with_image():
    """A Halcyon Shader with the demo checker on its Diffuse Color."""
    node = P55._master('ma')
    for s in node['inputs']:
        if s['name'] == 'Diffuse Color':
            s['link'] = ['tex', 0]
    return P55._tree(node, P55._IMAGE)


def test_f1_vertex_snapping_with_an_image_texture():
    """Snapped corners put pixel centres on texel edges, where a last bit
    of the uv picks the other texel: three pixels, up to 1.4 apart."""
    dif = P55._diffuse('d')
    for s in dif['inputs']:
        if s['name'] == 'Color':
            s['link'] = ['tex', 0]
    for name, pair, graph in (
            ('a Halcyon Shader', P55._pair, _master_with_image()),
            ('a Diffuse BSDF', P55._pair, P55._tree(dif, P55._IMAGE)),
            ('a Principled BSDF', P55._pair,
             P55._lone(P55._principled(tex=True), P55._IMAGE)),
            ('a Principled BSDF with its maps', P56._pair, P56._pbr())):
        _frame(f'Vertex Snapping, an image texture on {name}: the CPU\'s '
               'frame', pair, graph, vertex_snap=True)
    _frame('whole-pixel vertices (Subpixel Precision: Integer) land the '
           'same way: the CPU\'s frame', P55._pair, _master_with_image(),
           subpixel_precision='INTEGER')
    _frame('Vertex Snapping under fog: the CPU\'s frame', P55._pair,
           _master_with_image(), vertex_snap=True, fog=True,
           fog_mode='LINEAR', fog_start=3.0, fog_end=12.0)


def test_f2_a_filtered_texture_under_a_corner_rate_combine():
    """The combines that shade at the corners and filter the texel per
    pixel: one 8-bit step on a pixel or two."""
    for filt in ('BILINEAR', 'TRILINEAR'):
        for model in ('JAGUAR_CRY', 'DECAL_ALPHA', 'N64_BLENDRGBA',
                      'PS1_MODULATE', 'SATURN_ADD', 'N64_COMBINE',
                      'GX_LIGHT', 'SEGA_MODEL3'):
            _frame(f'{model}, {filt.lower()}: the CPU\'s frame', P55._pair,
                   _master_with_image(), tex_filter=filt, force_model=model)


def test_f3_a_painted_metallic_under_the_console_combines():
    """A Principled BSDF whose Metallic reads a painted layer's Alpha:
    the interpolated layer lands on an 8-bit rounding edge."""
    for model in ('PS1_MODULATE', 'N64_COMBINE'):
        worst, bad, off = 0.0, [], []
        for seed in range(1, 15):
            with P56._painted(seed):
                graph = P56._lone(P56._principled(Metallic=['vc', 1]),
                                  P56._PAINT)
                cpu, gpu, v = _quiet(P56._pair, graph, force_model=model)
            gap = float(np.abs(cpu - gpu).max())
            worst = max(worst, gap)
            if gap > TOL:
                bad.append(seed)
            if not v.get('engaged'):
                off.append(seed)
        check(f'{model}: fourteen painted layers, every frame the CPU\'s',
              not bad and not off,
              f'widest {worst:.2e}' + (f', layers {bad} past the bar'
                                       if bad else '')
              + (f', layers {off} not shaded on the driver' if off else ''))


# -------------------------------------------------- (K) the compute kernel


def _kernel(sc, vp, snap=0.0, depth_bits=24, refer=False, opts=None):
    """(the kernel's images for the demo scene, run by the front-end; the
    tuple simulate_raster returns; the corner weights and triangle maps
    `_kernel_is_fill` reads the clipped triangles from)."""
    sx, sy, iw, z, bw, src, tmap = CRA.raster_inputs_for(
        sc.mesh, vp, W, H, depth_bits=depth_bits, snap=snap, opts=opts)
    im = {}
    sim = CRA.simulate_raster(sx, sy, iw, z, bw, src, tmap, W, H,
                              depth_bits=depth_bits, refer=refer, opts=opts,
                              images=im)
    return im, sim, (bw, src, tmap)


def _ids_image_is_the_pack(label, image, g, clip):
    """One check: a kernel ids image against pack_ids of the fill's
    G-buffer `g`. Byte for byte where this machine's fill sums as the
    kernel does; where its einsum fuses, the triangle and the empty texels
    byte for byte and the barycentrics by `_kernel_is_fill`'s law."""
    want = GB.pack_ids(g)
    if _fill_sum_is_sequential():
        return check(f'{label}: the ids image is byte for byte what '
                     'pack_ids packs from the fill\'s G-buffer',
                     image.tobytes() == want.tobytes(),
                     f'{int((image != want).any(axis=2).sum())} texels '
                     'differ')
    cov = g.tri >= 0
    ok, law, detail = _kernel_is_fill(image[:, :, :3], want[:, :, :3], g,
                                      *clip)
    return check(f'{label}: the ids image is what pack_ids packs from the '
                 'fill\'s G-buffer: the triangle and the texels nothing '
                 f'covers byte for byte, the barycentrics {law}',
                 ok and np.array_equal(image[:, :, 3], want[:, :, 3])
                 and np.array_equal(image[~cov], want[~cov]), detail)


def test_k1_the_kernels_ids_image_is_the_pack_byte_for_byte():
    core = CRA.KERNEL_CORE
    check('the kernel writes its three barycentrics to the ids image',
          'ids = vec4(b.x, b.y, b.z, ba.w);' in core
          and '1.0 - b.x - b.y' not in core)
    check('... and forms its third screen weight by the fill\'s product '
          '(e2 * (1 / area)), as it forms the other two',
          'l2 = e2f * inv_area;' in core and 'l2 = e2f / ar;' not in core)
    for label, kw in (('at defaults', {}),
                      ('under Vertex Snapping at 16 bits',
                       {'snap': 1.0, 'depth_bits': 16})):
        sc, vp, g = _fill(lin=True, **kw)
        im, sim, clip = _kernel(sc, vp, **kw)
        tri, bary = sim[0], sim[1]
        same = int((tri != g.tri).sum()) == 0
        check(f'{label}: the kernel picks the fill\'s triangle at every '
              'pixel', same, f'{int((tri != g.tri).sum())} differ')
        if not same:
            continue
        ok, law, detail = _kernel_is_fill(bary, g.bary, g, *clip)
        check(f'{label}: its three barycentrics are the fill\'s {law}', ok,
              detail)
        _ids_image_is_the_pack(label, im['ids'], g, clip)
        check(f'{label}: aux carries the same third (gbuffer_into reads it '
              'there)', np.array_equal(im['aux'][:, :, 2], im['ids'][:, :, 2]))
        ok, law, detail = _kernel_is_fill(im['lin'][:, :, :3], g.bary_lin, g,
                                          *clip)
        check(f'{label}: the screen-linear image is the fill\'s {law}', ok,
              detail)


def test_k2_a_replayed_pixel_carries_the_replays_third():
    """The tie referral replays a fragile pixel with the CPU fill's
    arithmetic and patches the kernel's images. Here the stand-in driver
    hands back a wrecked barycentric triple at every marked pixel (a
    driver whose bits are not the fill's), and the images that come out
    must be the fill's again: the ids image too, third channel included."""
    kw = {'snap': 1.0, 'depth_bits': 16}
    sc, vp, g_cpu = _fill(**kw)
    seen = {}

    def on_device(mesh, vp_, width, height, cull='NONE', snap=0.0,
                  depth_bits=24, subset=None, subdiv_px=0, near_eps=1e-5,
                  want_lin=False, refer=False, opts=None, flat_depth=None,
                  want_cvg=False):
        sx, sy, iw, z, bw, src, tmap = CRA.raster_inputs_for(
            mesh, vp_, width, height, near_eps=near_eps,
            depth_bits=depth_bits, snap=snap, subset=subset,
            subdiv_px=subdiv_px, opts=opts)
        _c, _cs, bins, _bs, tiles, tw, _th = CRA.pack_raster_inputs(
            sx, sy, iw, z, bw, src, tmap, width, height)
        im = {}
        CRA.simulate_raster(sx, sy, iw, z, bw, src, tmap, width, height,
                            cull=cull, depth_bits=depth_bits, refer=refer,
                            opts=opts, images=im)
        mark = im['aux'][:, :, 3] > 0.5
        im['ids'][mark, :3] = 0.25
        im['aux'][mark, 2] = 0.25
        seen.update(im, marks=int(mark.sum()), refer=refer,
                    clip=(bw, src, tmap))
        src_final = np.asarray(src, np.int64)
        if tmap is not None:
            src_final = np.asarray(tmap, np.int64)[src_final]
        return {'ids': im['ids'], 'aux': im['aux'], 'lin': None, 'cvg': None,
                'inputs': (sx, sy, iw, z, bw, src_final, tiles,
                           bins.reshape(-1), tw),
                'timings': {}}, None

    real = CRA.raster_on_device
    CRA.raster_on_device = on_device
    try:
        g = raster.GBuffer(W, H)
        ok, why = _quiet(CRA.raster_into_gbuffer, sc.mesh, vp, W, H, g, **kw)
    finally:
        CRA.raster_on_device = real
    if not check('the snapped 16-bit frame rasterises through the kernel '
                 'with the referral on', ok and seen.get('refer'), str(why)):
        return
    check('the kernel marked pixels and the referral replayed every one',
          seen['marks'] > 0 and CRA.LAST_REFERRED['count'] == seen['marks'],
          f'{seen["marks"]} marked')
    ok, law, detail = _kernel_is_fill(g.bary, g_cpu.bary, g_cpu,
                                      *seen['clip'])
    check('the G-buffer that comes out is the CPU fill\'s: the triangles, '
          f'and the barycentrics {law}',
          np.array_equal(g.tri, g_cpu.tri) and ok, detail)
    check('the patched ids image is byte for byte what pack_ids packs from '
          'it (a replayed pixel carries the replay\'s third)',
          seen['ids'].tobytes() == GB.pack_ids(g).tobytes(),
          f'{int((seen["ids"] != GB.pack_ids(g)).any(axis=2).sum())} texels '
          'differ')


# ----------------------------------------------------------- (T) real time


def test_t1_the_geometry_pass_writes_its_interpolant_whole():
    head = ('uniform vec2 hal_zw;\nuniform vec3 hal_b;\n'
            'uniform float hal_tid;\nuniform float hal_zq;\n'
            'out vec4 Color;\n')
    rng = np.random.default_rng(257)
    n = 500
    b = rng.random((n, 3)).astype(np.float32)     # no triple sums to one
    for lin in (False, True):
        _name, _vert, frag, spec = RTM.mesh_program(lin, False)
        src = head + frag.replace('void main()\n{', 'void main()\n{\n'
                                  '    float gl_FragDepth;', 1)
        got = RT55._run(src, {'hal_zw': np.stack([np.zeros(n), np.ones(n)],
                                                 1),
                              'hal_b': b, 'hal_zq': 0.0,
                              'hal_tid': np.arange(n, dtype=np.float32)}, n)
        which = 'screen-linear' if lin else 'perspective'
        check(f'the {which} pass writes the three interpolated weights as '
              'they arrive', np.array_equal(got[:, :3], b),
              f'{int((got[:, :3] != b).any(axis=1).sum())} of {n} differ')
        check(f'... interpolated {"without" if lin else "with"} perspective',
              spec['interface'][0] == (
                  'no_perspective' if lin else 'smooth', 'VEC3', 'hal_b'))


def test_t2_the_fake_twin_keeps_step_with_the_pack():
    """The stand-in driver's geometry pass on a recorded frame, against
    the refine's own packed ids. Two things are this round's and hold on
    any machine: a texel nothing covers is the same four numbers in both,
    and the third channel is the fill's own. That the two FILLS land on the
    same barycentrics at all is test_r255_realtime's test_b1: the twin
    projects the batch's vertex array, the refine the mesh's, and an arm64
    BLAS does not give the two the same last bits. So how many covered
    texels are the packed bits is printed here, not required; on x86-64 it
    is all of them, and the picture is then the packed ids byte for
    byte."""
    st = RT55._settings(backface_cull=True)
    sc = RT55._scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _quiet(RT55._frame, sc, st, RT55.CAM_A,
                                  record=True)
        kit, why = RTM.build(rec, facts[0], facts[1])
        if not check('the default frame builds a kit', kit is not None,
                     str(why)):
            return
        out = device.Target(RT55.W, RT55.H)
        cpu = np.asarray(kit.cpu_ids, np.float32)
        calibrated = _quiet(RTM._calibrate, kit, out)
        ok, info = _quiet(kit.draw, None, out, read_ids=True)
        hw = np.asarray(info['ids'], np.float32) if ok else None
        kit.release()
    if not check('the geometry pass draws', ok, str(info if not ok else '')):
        return
    cov = cpu[:, :, 3] >= 0.0
    n = int(cov.sum())
    same = (hw == cpu).all(axis=2)
    check('a texel nothing covers is the packed ids\' own four numbers, '
          '(0, 0, 0, -1), in the hardware picture',
          bool((~cov).any()) and np.array_equal(hw[~cov], cpu[~cov]),
          f'{int((~same & ~cov).sum())} of {int((~cov).sum())} differ')
    rebuilt = (1.0 - hw[:, :, 0] - hw[:, :, 1]).astype(np.float32)
    apart = int((rebuilt != hw[:, :, 2])[cov].sum())
    check('its third channel is the fill\'s own, not 1 - x - y',
          apart > n // 2,
          f'{apart} of {n} covered pixels carry a third the subtraction '
          f'does not give; {int((same & cov).sum())} of {n} covered texels '
          'are the packed ids bit for bit'
          + ('' if calibrated is None else f' (calibration: {calibrated})'))


def test_t3_the_twins_picture_is_the_pack_of_its_own_fill():
    """The same pass called directly, against pack_ids of the G-buffer the
    same fill makes from the same arrays. One function, one machine, one
    set of inputs: byte for byte wherever it runs, empty texels included.
    It is the twin's half of the contract: what it hands a replay is what
    the standard road uploads for the G-buffer the twin itself made."""
    sc, vp, _g = _fill()
    tris = np.asarray(sc.mesh.tris, np.int64)
    n = int(tris.shape[0])
    pos = np.ascontiguousarray(
        np.asarray(sc.mesh.verts, np.float32)[tris].reshape(-1, 3))
    tc = np.stack([np.repeat(np.arange(n, dtype=np.float32), 3),
                   np.tile(np.float32([0.0, 1.0, 2.0]), n)], 1)
    vp32 = np.asarray(vp, np.float32)
    flat = np.arange(n * 3, dtype=np.int32).reshape(n, 3)
    for label, snap, bits in (('at defaults', 0.0, 24),
                              ('under Vertex Snapping at 16 bits', 1.0, 16)):
        uniforms = {'hal_m0': vp32[0], 'hal_m1': vp32[1], 'hal_m2': vp32[2],
                    'hal_m3': vp32[3], 'hal_view': (W, H, snap, 0.0),
                    'hal_zq': RTM.zq_steps(bits), 'hal_yflip': 1.0}
        got = RTM.simulate_mesh_pass('HAL_RT_IDS',
                                     {'pos': pos, 'hal_tc': tc}, uniforms,
                                     {}, W, H, {'cull': 'NONE'})
        gb = raster.GBuffer(W, H)
        raster.rasterize(pos, flat, vp32, W, H, cull='NONE', snap=snap,
                         depth_bits=bits, gbuf=gb,
                         opts=raster.RasterOpts(pixel_shift=0.0))
        want = GB.pack_ids(gb)
        check(f'{label}: the twin\'s picture is byte for byte what pack_ids '
              'packs from the G-buffer its own fill makes',
              int((gb.tri >= 0).sum()) > 1000
              and got.tobytes() == want.tobytes(),
              f'{int((got != want).any(axis=2).sum())} of {W * H} texels '
              'differ')


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R257: the rasteriser\'s own third barycentric on the driver')
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    for name, fn in tests:
        print(f'\n{name}')
        try:
            fn()
        except Exception:                                       # noqa: BLE001
            check(f'{name} ran', False, traceback.format_exc())
    print()
    if FAILS:
        print(f'{len(FAILS)} FAILED:')
        for f in FAILS:
            print(f'  - {f}')
        return 1
    print(f'all {len(tests)} R257 barycentric tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
