"""A stand-in for gpu/device that runs draws through the GLSL front-end.

The driver road of a GPU pass (gpu/ink.apply, gpu/shade.shade_frame, the
post chain) is plumbing over the device module: uploads, cached uploads,
dynamic compiles, targets, a burst of draws and one readback. None of it
can run without Blender's gpu module, and every field defect in that
plumbing -- a uniform of the wrong kind, a sampler declared but never
bound, a pass sampling the target it draws into -- was invisible to a
suite that only ran the simulator. This module swaps in for the device's
functions and applies the DRIVER's rules: every declared uniform must be
in the CreateInfo spec, every spec sampler must be bound at the draw, an
int must arrive as an int and a float as a float, and no draw may read
its own target.

R250: the fake also keeps the driver's per-draw STATE and its target
POOL, because the passes now compose in one target and keep targets
alive across stages: `clear` zeroes the target first (full-frame, all
four channels), blend NONE overwrites, ALPHA_PREMULT composites
`src + dst * (1 - src.a)`, a scissor `region` writes only inside its
rectangle, a region readback returns the rectangle; `free()` returns a
target to a per-size pool and the next `Target(w, h)` hands back the
SAME object with its stale pixels (as the driver's offscreen pool does),
so a handle held past `free()` reads the next stage's scratch -- and a
draw that samples a freed target is refused by name. A lane the shader
`discard`s leaves its destination pixel untouched (the sky pass draws
LAST and discards where a material drew).

    with fakedevice.installed() as calls:
        got, why = GINK.apply(...)

R253 (field): `installed()` swaps the device's DRAW functions out, so the
one loop that talks to a GPUShader (device._draw_in_bound) never ran
headless -- and a GL driver that strips an unread uniform failed every
pass of every frame in the field without one check moving.
`installed_gl()` keeps this fake's compiles, uploads and targets and puts
the REAL device.draw_many / draw_fullscreen / read_target back in the
loop, over a stand-in `gpu` module whose shaders behave as the OpenGL
backend links them: a uniform the source declares and never reads is
gone from the program, and setting it raises Blender's own ValueError
('GPUShader.uniform_float: uniform hal_cam_right not found').

    with fakedevice.installed_gl() as dev:
        img = R.render(scene, settings)          # render_device='GPU'
        dev.gl_shaders                           # what each program lost
"""

import contextlib
import re

import numpy as np

from ..core.texture import Texture
from ..shaders.compiler import try_compile


class FakeTexture:
    """An uploaded texture. R254: a 2D (H, W) array is an R32F texture
    (gpu/device._upload_impl's rule) and keeps its one channel; `fmt`
    names what the driver would hold, for the tests that count bytes."""

    def __init__(self, arr):
        a = np.ascontiguousarray(np.asarray(arr, np.float32))
        if a.ndim == 3 and a.shape[2] == 3:
            a = np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float32)], 2)
        self._arr = a
        self.fmt = 'R32F' if a.ndim == 2 else 'RGBA32F'

    @property
    def pixels(self):
        return self._arr

    @property
    def width(self):
        return self._arr.shape[1]

    @property
    def height(self):
        return self._arr.shape[0]


#: R253: the GL road's framebuffer binding (a stack: binds nest) and the
#: per-draw state gpu.state carries between the device's calls
_BOUND = []
_GL = {'blend': 'NONE', 'scissor': None, 'scissor_on': False}


class _Bind:
    """`with offscreen.bind():` -- the target becomes the framebuffer."""

    def __init__(self, target):
        self.target = target

    def __enter__(self):
        _BOUND.append(self.target)
        return self

    def __exit__(self, *exc):
        _BOUND.pop()
        return False


class _Buffer:
    """A readback as gpu.types.Buffer hands it over: flat floats, the
    buffer protocol (here __array__) and a settable `dimensions`."""

    def __init__(self, arr):
        self._a = np.ascontiguousarray(arr, np.float32).ravel()
        self.dimensions = int(self._a.size)

    def __array__(self, dtype=None, copy=None):
        return self._a if dtype is None else self._a.astype(dtype, copy=False)


class TargetTexture:
    """A target's colour texture: reads the target's CURRENT pixels."""

    def __init__(self, target):
        self.target = target

    def read(self):
        # R253: GPUTexture.read(), for the real device's readback
        return _Buffer(self.target.pixels)

    @property
    def pixels(self):
        return self.target.pixels

    @property
    def width(self):
        return self.target.width

    @property
    def height(self):
        return self.target.height


class Target:
    def __init__(self, width, height, fmt='RGBA32F'):
        self.width, self.height = int(width), int(height)
        self.pixels = np.zeros((self.height, self.width, 4), np.float32)
        self.freed = False
        self.reused = 0
        # the real Target's handle, so callers that test `offscreen is
        # None` (a released resident) read the fake the same way
        self.offscreen = self

    def free(self):
        self.freed = True
        self.offscreen = None

    # R253: the GPUOffScreen face (`offscreen` is this object), for the
    # GL road that runs the REAL device draws over the fake's targets
    def bind(self):
        return _Bind(self)

    @property
    def texture_color(self):
        return TargetTexture(self)


class Shader:
    def __init__(self, name, prog, spec):
        self.name, self.prog, self.spec = name, prog, spec


class ComputeShader:
    """R254: a compiled compute kernel as the fake keeps it -- its
    CreateInfo, to hold every dispatch against."""

    def __init__(self, name, source, samplers, floats, images, fmt):
        self.name, self.source = name, source
        self.samplers, self.floats = tuple(samplers), tuple(floats)
        self.images, self.fmt = tuple(images), str(fmt)


class MeshShader:
    """R255: a compiled GEOMETRY shader as the fake keeps it -- both
    sources and its CreateInfo, to hold every batch and draw against."""

    def __init__(self, name, vertex, fragment, spec):
        self.name, self.vertex, self.fragment = name, vertex, fragment
        self.spec = spec


class MeshBatch:
    """R255: a triangle batch -- the attribute arrays as float32, which
    is what the driver's vertex buffer holds."""

    def __init__(self, shader, content):
        self.shader = shader
        self.content = content
        self.count = int(next(iter(content.values())).shape[0])


_DECL = re.compile(r'^\s*uniform\s+(\w+)\s+(\w+)\s*;', re.M)


class Device:
    def __init__(self):
        self.calls = {'compile': 0, 'upload': 0, 'cached': 0, 'draws': 0,
                      'targets': 0, 'reads': 0, 'replaced': 0}
        self.cache = {}
        self.stamps = {}      # R251 C015: key -> data stamp
        self.shaders = {}
        self.targets = []
        self.pool = {}
        self.pool_on = True
        # R254: the compute door (installed(compute=True)): the image
        # formats this "driver" compiles a kernel for, and what it was
        # asked -- [(name, format)] compiles, [(name, w, h, format)]
        # dispatches
        self.compute_formats = ('R32F', 'RGBA32F')
        self.compute = {'compiles': [], 'dispatches': []}
        # R255: the geometry door (gpu/realtime.py): the batches held,
        # what was compiled and every mesh pass drawn -- [(shader name,
        # triangles, cull)] -- plus the switch a test flips to make the
        # "driver" refuse the vertex stage
        self.mesh_batches = {}
        self.mesh = {'compiles': [], 'batches': 0, 'draws': []}
        self.mesh_refuse = None
        # ... and a "driver quirk": a callable given every mesh pass's
        # picture (H, W, 4) and returning what this driver's target
        # holds instead -- upside down, say, or simply wrong
        self.mesh_quirk = None

    def probe(self):
        return True, 'the fake device'

    def upload(self, image):
        self.calls['upload'] += 1
        return FakeTexture(image)

    def upload_cached(self, key, build, stamp=None):
        # R251 C015: gpu/device.upload_cached's stamp rule, mirrored --
        # a hit with a different stamp replaces the texture under the
        # SAME key (counted in calls['replaced']); None = the old road
        self.calls['cached'] += 1
        hit = self.cache.get(key)
        if hit is not None and stamp is not None and \
                self.stamps.get(key) != stamp:
            self.calls['replaced'] += 1
            hit = None
        if hit is None:
            hit = self.cache[key] = FakeTexture(build())
            if stamp is not None:
                self.stamps[key] = stamp
        return hit

    def compile_dynamic(self, name, fragment, spec):
        key = (name, hash(fragment))
        hit = self.shaders.get(key)
        if hit is not None:
            return hit, None
        self.calls['compile'] += 1
        prog, err = try_compile(fragment.replace('in vec2 vUV;',
                                                 'uniform vec2 vUV;'), 'GLSL')
        if prog is None:
            return None, f'{name}: {err}'
        declared = sum(spec.values(), [])
        for _kind, nm in _DECL.findall(fragment):
            if nm not in declared:
                return None, (f'{name}: uniform {nm} is declared but not in '
                              'the CreateInfo spec')
        sh = self.shaders[key] = Shader(name, prog, spec)
        return sh, None

    def compile_stage(self, name, fragment, vertex=None):
        """The post chain's static registry: its spec from stages.INTERFACE."""
        from ..gpu.stages import INTERFACE
        spec = {'samplers': [], 'floats': [], 'ints': [], 'vec2': [],
                'vec3': []}
        spec.update({k: list(v) for k, v in INTERFACE.get(name, {}).items()})
        return self.compile_dynamic(name, fragment, spec)

    def target_texture(self, target):
        return TargetTexture(target)

    def Target(self, width, height, fmt='RGBA32F'):
        key = (int(width), int(height), fmt)
        pool = self.pool.setdefault(key, [])
        if self.pool_on and pool:
            # the driver's pool hands the SAME offscreen back, stale
            # pixels and all: a handle held past free() sees them
            t = pool.pop()
            t.freed = False
            t.offscreen = t
            t.reused += 1
            return t
        self.calls['targets'] += 1
        t = Target(width, height, fmt)
        self.targets.append(t)
        return t

    def _free(self, target):
        if target.freed:
            return
        target.freed = True
        target.offscreen = None
        key = (target.width, target.height, 'RGBA32F')
        self.pool.setdefault(key, []).append(target)

    def _draw(self, shader, uniforms, samplers, target, blend='NONE',
              clear=False, region=None):
        spec = shader.spec
        w, h = target.width, target.height
        n = w * h
        yy, xx = np.mgrid[0:h, 0:w]
        u = {'vUV': np.stack([(xx.ravel() + 0.5) / w,
                              (yy.ravel() + 0.5) / h], 1).astype(np.float32)}
        for k, v in (samplers or {}).items():
            if k not in spec['samplers']:
                raise AssertionError(f'{shader.name}: sampler {k} not in spec')
            if isinstance(v, TargetTexture):
                if v.target is target:
                    raise AssertionError(f'{shader.name}: samples its own '
                                         'target')
                if v.target.freed:
                    raise AssertionError(f'{shader.name}: samples a freed '
                                         'target')
            if getattr(v, 'fmt', 'RGBA32F') == 'R32F':
                # one channel: the simulator's R32F sampler, (r, 0, 0, 1)
                from ..gpu.shade import RedTexture
                u[k] = RedTexture(v.pixels)
                continue
            u[k] = Texture(v.pixels, colorspace='Non-Color', filt='NEAREST',
                           wrap='EXTEND')
        for k in spec['samplers']:
            if k not in (samplers or {}):
                raise AssertionError(f'{shader.name}: sampler {k} unbound')
        for k, v in (uniforms or {}).items():
            if isinstance(v, bool):
                raise AssertionError(f'{shader.name}: bool uniform {k}')
            if isinstance(v, int):
                if k not in spec.get('ints', ()):
                    raise AssertionError(f'{shader.name}: int for {k}')
                u[k] = np.full(n, int(v), np.int32)
            elif isinstance(v, (tuple, list)):
                kind = 'vec2' if len(v) == 2 else 'vec3'
                if k not in spec.get(kind, ()):
                    raise AssertionError(f'{shader.name}: {kind} for {k}')
                u[k] = np.tile(np.asarray(v, np.float32)[None, :], (n, 1))
            else:
                if k not in spec.get('floats', ()):
                    raise AssertionError(f'{shader.name}: float for {k}')
                u[k] = np.full(n, float(v), np.float32)
        outs, discarded = shader.prog.run(u, {}, n)
        src = np.asarray(outs['Color'], np.float32).reshape(h, w, 4)
        if clear:
            # full-frame, scissor off, every channel: device._draw_in_bound
            target.pixels = np.zeros((h, w, 4), np.float32)
        dst = target.pixels
        if blend == 'ALPHA_PREMULT':
            out = src + dst * (1.0 - src[:, :, 3:4])
        else:
            out = src
        out = np.asarray(out, np.float32)
        # a discarded fragment writes nothing: the texel stands
        disc = np.asarray(discarded, bool).reshape(h, w)
        if disc.any():
            out = np.where(disc[:, :, None], dst, out)
        if region is not None:
            x, y, rw, rh = (int(v) for v in region)
            keep = dst.copy()
            keep[y:y + rh, x:x + rw] = out[y:y + rh, x:x + rw]
            out = keep
        target.pixels = np.ascontiguousarray(out, np.float32)

    def _read(self, read, read_region=None):
        self.calls['reads'] += 1
        if read_region is not None:
            x, y, rw, rh = (int(v) for v in read_region)
            return read.pixels[y:y + rh, x:x + rw].copy()
        return read.pixels.copy()

    def draw_many(self, draws, read=None, read_region=None):
        for shader, uniforms, samplers, target, blend, clear, region in draws:
            if target.freed:
                raise AssertionError(f'{shader.name}: draws into a freed target')
            self.calls['draws'] += 1
            self._draw(shader, uniforms, samplers, target, blend, clear, region)
        return self._read(read, read_region) if read is not None else None

    def draw_fullscreen(self, shader, uniforms, samplers, target, read=True,
                        blend='NONE', clear=False, region=None):
        if target.freed:
            raise AssertionError(f'{shader.name}: draws into a freed target')
        self.calls['draws'] += 1
        self._draw(shader, uniforms, samplers, target, blend, clear, region)
        return self._read(target) if read else None

    def read_target(self, target, region=None):
        if target.freed:
            raise AssertionError('reads a freed target')
        return self._read(target, region)

    # ---- R255: the geometry door, for the real-time viewport

    def compile_mesh(self, name, vertex, fragment, spec):
        """gpu/device.compile_mesh under the driver's rules: every name
        the sources use from the `hal_` namespace (and `pos`) must be in
        the CreateInfo -- an attribute, an interface member, a sampler
        or a push constant -- and every push constant and sampler of the
        CreateInfo must be READ by a source (a linker strips the rest,
        and a mesh pass that lost an input is refused here)."""
        key = ('mesh', name, hash(vertex), hash(fragment))
        hit = self.shaders.get(key)
        if hit is not None:
            return hit, None
        self.mesh['compiles'].append(name)
        if self.mesh_refuse:
            return None, f'{name}: CreateInfo failed: {self.mesh_refuse}'
        self.calls['compile'] += 1
        declared = [nm for _k, nm in spec.get('vertex_in', ())] \
            + [nm for _q, _k, nm in spec.get('interface', ())] \
            + list(spec.get('samplers', ()))
        pcs = [nm for kind in ('floats', 'vec2', 'vec3', 'vec4')
               for nm in spec.get(kind, ())]
        body = re.sub(r'//[^\n]*', '', vertex + '\n' + fragment)
        for nm in sorted(set(re.findall(r'\bhal_\w+\b', body))):
            if nm not in declared and nm not in pcs:
                return None, (f'{name}: {nm} is used but not in the '
                              'CreateInfo')
        for nm in pcs + list(spec.get('samplers', ())) \
                + [n2 for _k, n2 in spec.get('vertex_in', ())]:
            if not re.search(r'\b' + re.escape(nm) + r'\b', body):
                return None, f'{name}: the sources never read {nm}'
        for qual, _k, _nm in spec.get('interface', ()):
            if qual not in ('smooth', 'flat', 'no_perspective'):
                return None, f'{name}: no interpolation called {qual}'
        if 'gl_FragDepth' in fragment and not spec.get('depth_write'):
            return None, (f'{name}: writes gl_FragDepth without a '
                          'depth_write in the CreateInfo')
        # R255 (review): the TEXT of both stages goes to the project's
        # own GLSL front-end. A geometry pass is drawn here by a NumPy
        # stand-in chosen by the program's name (draw_mesh below), so a
        # stage nobody could compile -- a typo in the Painter's tail --
        # used to pass every check of the suite
        err = mesh_frontend_error(name, vertex, fragment, spec)
        if err:
            return None, err
        sh = self.shaders[key] = MeshShader(name, vertex, fragment, spec)
        return sh, None

    def mesh_batch(self, shader, key, build):
        """gpu/device.mesh_batch: `build()` on a miss only, every
        vertex_in attribute filled, three vertices a triangle."""
        ck = (key, id(shader))
        hit = self.mesh_batches.get(ck)
        if hit is not None:
            return hit
        content = {str(k): np.ascontiguousarray(np.asarray(v, np.float32))
                   for k, v in build().items()}
        want = [nm for _k, nm in shader.spec.get('vertex_in', ())]
        if sorted(content) != sorted(want):
            raise AssertionError(f'{shader.name}: the batch fills '
                                 f'{sorted(content)}, the shader takes '
                                 f'{sorted(want)}')
        counts = {int(v.shape[0]) for v in content.values()}
        if len(counts) != 1 or next(iter(counts)) % 3:
            raise AssertionError(f'{shader.name}: attribute lengths '
                                 f'{sorted(counts)} are not whole triangles')
        self.mesh['batches'] += 1
        hit = self.mesh_batches[ck] = MeshBatch(shader, content)
        return hit

    def draw_mesh(self, shader, batch, uniforms, samplers, target,
                  state=None):
        """gpu/device.draw_mesh for the shaders this fake has a twin of:
        the real-time viewport's ids passes (gpu/realtime.py), run
        through the CPU rasteriser over the batch's own float32 arrays
        and the push constants the draw set -- the hardware's inputs,
        nothing else. A draw that leaves a push constant or a sampler
        unset, sets one the CreateInfo does not declare, or draws a
        batch built for another shader is refused by name."""
        from ..gpu import realtime as RTM
        state = dict(state or {})
        uniforms, samplers = dict(uniforms or {}), dict(samplers or {})
        if target.freed:
            raise AssertionError(f'{shader.name}: draws into a freed target')
        if batch.shader is not shader:
            raise AssertionError(f'{shader.name}: a batch built for '
                                 f'{batch.shader.name}')
        spec = shader.spec
        for kind, width in (('floats', 1), ('vec2', 2), ('vec3', 3),
                            ('vec4', 4)):
            for nm in spec.get(kind, ()):
                v = uniforms.get(nm)
                if width == 1:
                    if not isinstance(v, float):
                        raise AssertionError(f'{shader.name}: push constant '
                                             f'{nm} is not set to a float')
                elif not isinstance(v, (tuple, list)) or len(v) != width:
                    raise AssertionError(f'{shader.name}: push constant '
                                         f'{nm} is not a {kind}')
        known = [nm for kind in ('floats', 'vec2', 'vec3', 'vec4')
                 for nm in spec.get(kind, ())]
        for nm in uniforms:
            if nm not in known:
                raise AssertionError(f'{shader.name}: {nm} is not in the '
                                     'CreateInfo')
        for nm in spec.get('samplers', ()):
            if not isinstance(samplers.get(nm), (FakeTexture, TargetTexture)):
                raise AssertionError(f'{shader.name}: sampler {nm} unbound')
        for nm in samplers:
            if nm not in spec.get('samplers', ()):
                raise AssertionError(f'{shader.name}: sampler {nm} not in '
                                     'spec')
        self.calls['draws'] += 1
        pix = RTM.simulate_mesh_pass(
            shader.name, batch.content, uniforms,
            {k: v.pixels for k, v in samplers.items()},
            target.width, target.height, state)
        self.mesh['draws'].append((shader.name, batch.count // 3,
                                   str(state.get('cull', 'NONE'))))
        if self.mesh_quirk is not None:
            pix = self.mesh_quirk(pix)
        target.pixels = np.ascontiguousarray(pix, np.float32)

    # ---- R254: the compute door, for the shadow-map bake's kernel

    def compile_compute(self, name, source, samplers=(), floats=(),
                        images=(), image_format='RGBA32F'):
        """gpu/device.compile_compute under the driver's rules: the
        image format must be one this device creates, every uniform the
        text declares must be in the CreateInfo and of its kind, every
        push constant and sampler of the CreateInfo must be declared by
        the text, and every image must be stored to."""
        self.compute['compiles'].append((name, str(image_format)))
        if image_format not in self.compute_formats:
            return None, (f'{name}: compute CreateInfo failed: image '
                          f'format {image_format}')
        declared = {nm: kind for kind, nm in _DECL.findall(source)}
        for nm, kind in declared.items():
            want = floats if kind == 'float' else samplers
            if nm not in want:
                return None, (f'{name}: uniform {nm} is declared but not '
                              'in the CreateInfo')
        # the CreateInfo is the interface (the device strips the text's
        # own declarations): a name of it the text never READS is one a
        # driver strips, and a kernel that lost an input is refused here
        unread = unread_uniforms(source, tuple(floats) + tuple(samplers))
        if unread:
            return None, (f'{name}: the source never reads '
                          + ', '.join(unread))
        for nm in images:
            if f'imageStore({nm},' not in source:
                return None, f'{name}: image {nm} is never stored to'
        key = (name, hash(source), str(image_format))
        sh = self.shaders.get(key)
        if sh is None:
            sh = self.shaders[key] = ComputeShader(
                name, source, samplers, floats, images, image_format)
        return sh, None

    def dispatch_compute(self, shader, width, height, uniforms=None,
                         samplers=None, images=None,
                         image_format='RGBA32F'):
        """gpu/device.dispatch_compute for the ONE kernel this fake has
        a twin of: the depth variant of the compute rasteriser, run
        through the GLSL front-end over the very arrays the dispatch
        uploaded and the push constants it set (gpu/craster.
        simulate_depth). A dispatch that leaves a sampler unbound or a
        push constant unset, sets one the CreateInfo does not declare,
        or asks for another format or image than it compiled is refused
        by name, as the driver refuses it."""
        from ..gpu import craster as CRA
        uniforms, samplers = dict(uniforms or {}), dict(samplers or {})
        if shader.source != CRA.depth_compute_source():
            raise AssertionError(f'{shader.name}: the fake device '
                                 'dispatches the depth kernel only')
        if str(image_format) != shader.fmt:
            raise AssertionError(f'{shader.name}: dispatched for '
                                 f'{image_format}, compiled for '
                                 f'{shader.fmt}')
        if tuple(images or ()) != shader.images:
            raise AssertionError(f'{shader.name}: images {images}')
        for nm in shader.samplers:
            if not isinstance(samplers.get(nm), FakeTexture):
                raise AssertionError(f'{shader.name}: sampler {nm} unbound')
        for nm in shader.floats:
            if not isinstance(uniforms.get(nm), float):
                raise AssertionError(f'{shader.name}: push constant {nm} '
                                     'is not set to a float')
        for nm in list(uniforms) + list(samplers):
            if nm not in shader.floats and nm not in shader.samplers:
                raise AssertionError(f'{shader.name}: {nm} is not in the '
                                     'CreateInfo')
        if int(width) != int(height) \
                or float(uniforms['hal_rw']) != float(width) \
                or float(uniforms['hal_rh']) != float(height):
            raise AssertionError(f'{shader.name}: a {width} x {height} '
                                 'dispatch of a square map')
        self.compute['dispatches'].append(
            (shader.name, int(width), int(height), shader.fmt))
        plane = CRA.simulate_depth(
            samplers['hal_rc'].pixels, samplers['hal_rbins'].pixels,
            samplers['hal_rtiles'].pixels, int(width), uniforms)
        if shader.fmt == 'R32F':
            return {shader.images[0]: plane}
        wide = np.zeros((int(height), int(width), 4), np.float32)
        wide[:, :, 0] = plane
        wide[:, :, 3] = 1.0
        return {shader.images[0]: wide}


_NAMES = ('probe', 'upload', 'upload_cached', 'compile_dynamic',
          'compile_stage', 'target_texture', 'draw_many', 'draw_fullscreen',
          'read_target', 'Target',
          # R255: the geometry door (the real-time viewport's ids pass)
          'compile_mesh', 'mesh_batch', 'draw_mesh')


#: R254: the compute door's two functions, swapped in on request only
#: (a suite that never asked for it keeps the real functions, which
#: refuse without a driver exactly as before)
_COMPUTE_NAMES = ('compile_compute', 'dispatch_compute')


_MESH_GLSL = {'FLOAT': 'float', 'VEC2': 'vec2', 'VEC3': 'vec3',
              'VEC4': 'vec4'}
_MESH_FRONTEND = {}


def _main_body(stage, which):
    """A stage's text without the ONE brace that closes its main().

    R255 (second review). This was `.rstrip().rstrip('}')` plus a brace
    of its own, which REPAIRS the text: a stage whose main was never
    closed, or closed twice, reached the front-end balanced and passed
    as "what a driver's compiler would take". The text is taken as it
    stands now and refused by name when it is not one main() that ends
    the stage with its braces balanced."""
    text = str(stage).rstrip()
    opened, closed = text.count('{'), text.count('}')
    if opened != closed:
        raise ValueError(f"the {which} stage's braces do not balance "
                         f'({opened} opened, {closed} closed)')
    if text.count('void main()\n{') != 1 or not text.endswith('}'):
        raise ValueError(f'the {which} stage is not one main() that ends '
                         'the text')
    return text[:-1]


def mesh_stage_programs(vertex, fragment, spec, vertex_out='gl_Position',
                        fragment_tail=''):
    """(vertex text, fragment text): the two stages of a geometry program
    as programs the GLSL front-end compiles and runs, their declarations
    written from the CreateInfo as the driver's are. A stage's inputs
    (attributes, the interface, push constants) become per-element
    uniforms, the interface the vertex stage writes and gl_Position /
    gl_FragDepth become locals, and each stage ends in one colour:
    `vertex_out` for the vertex stage, whatever the fragment stage
    writes (then `fragment_tail`, statements, when given).

    This is the front-end's reading, which checks names and grammar and
    no types. What a real compiler says of the same stages is
    mesh_glsl / reference_compile below, where one is installed."""
    import re
    if re.search(r'\bColor\b', str(vertex)):
        # the carried-out result below is named Color; the stage's own
        # text must not be able to write it (the fragment stage's output)
        raise ValueError("the vertex stage names the fragment stage's "
                         'output')
    pcs = ''.join(f'uniform {t} {n};\n'
                  for kind, t in (('floats', 'float'), ('vec2', 'vec2'),
                                  ('vec3', 'vec3'), ('vec4', 'vec4'))
                  for n in spec.get(kind, ()))
    samp = ''.join(f'uniform sampler2D {n};\n'
                   for n in spec.get('samplers', ()))
    iface = list(spec.get('interface', ()))
    vin = ''.join(f'uniform {_MESH_GLSL[k]} {n};\n'
                  for k, n in spec.get('vertex_in', ()))
    vloc = ''.join(f'    {_MESH_GLSL[k]} {n};\n' for _q, k, n in iface) \
        + '    vec4 gl_Position;\n'
    vsrc = vin + pcs + samp + 'out vec4 Color;\n' + _main_body(
        vertex, 'vertex').replace('void main()\n{',
                                  'void main()\n{\n' + vloc, 1) \
        + f'    Color = {vertex_out};\n}}\n'
    fin = ''.join(f'uniform {_MESH_GLSL[k]} {n};\n' for _q, k, n in iface)
    fsrc = fin + pcs + samp + 'out vec4 Color;\n' + _main_body(
        fragment, 'fragment').replace(
            'void main()\n{', 'void main()\n{\n    float gl_FragDepth;\n',
            1) + fragment_tail + '}\n'
    return vsrc, fsrc


# ---------------------------------------------- a real compiler, where one is
#
# R255 (second review). Halcyon's own front-end is the grammar every twin
# is proven in, and it checks no types: a float initialising an int, a
# vec4 initialising a float, texelFetch without its lod all pass it and
# compute the same numbers in NumPy. A driver refuses each. The Khronos
# reference compiler (glslangValidator, the `glslang-tools` package of
# most systems) refuses them too, and is a front-end only -- no driver,
# no window, no GPU. Where it is on the PATH the suite compiles and links
# the geometry programs with it; where it is not, the suite holds them to
# the texts it took, by digest (tests/test_r255_realtime.py, test_l6).

_QUALIFIER = {'smooth': 'smooth', 'flat': 'flat',
              'no_perspective': 'noperspective'}


def glsl_reference_compiler():
    """The path of glslangValidator, or None."""
    import shutil
    return shutil.which('glslangValidator')


def mesh_glsl(vertex, fragment, spec, vulkan=False):
    """(vertex text, fragment text) of a geometry program as a driver's
    compiler is handed them: the declarations a GPUShaderCreateInfo
    generates -- the attributes, the stage interface with its
    interpolation qualifiers, the push constants (plain uniforms under
    OpenGL, one push-constant block under Vulkan), the samplers, the
    fragment output and the depth-write qualifier -- then the stage's
    own text."""
    head = '#version 450\n' if vulkan else '#version 430\n'
    kinds = (('vec4', 'vec4'), ('vec3', 'vec3'), ('vec2', 'vec2'),
             ('floats', 'float'))
    if vulkan:
        uni = 'layout(push_constant, std430) uniform PushConstants {\n' \
            + ''.join(f'    {t} {n};\n' for k, t in kinds
                      for n in spec.get(k, ())) + '};\n'
    else:
        uni = ''.join(f'uniform {t} {n};\n' for k, t in kinds
                      for n in spec.get(k, ()))
    for i, n in enumerate(spec.get('samplers', ())):
        uni += ('layout(set = 0, ' if vulkan else 'layout(') \
            + f'binding = {i}) uniform sampler2D {n};\n'
    vin = ''.join(f'layout(location = {i}) in {_MESH_GLSL[k]} {n};\n'
                  for i, (k, n) in enumerate(spec.get('vertex_in', ())))
    iface = list(spec.get('interface', ()))
    vout = ''.join(f'layout(location = {i}) {_QUALIFIER[q]} out '
                   f'{_MESH_GLSL[k]} {n};\n'
                   for i, (q, k, n) in enumerate(iface))
    fin = ''.join(f'layout(location = {i}) {_QUALIFIER[q]} in '
                  f'{_MESH_GLSL[k]} {n};\n'
                  for i, (q, k, n) in enumerate(iface))
    fout = 'layout(location = 0) out vec4 Color;\n'
    if spec.get('depth_write') == 'ANY':
        fout += 'layout(depth_any) out float gl_FragDepth;\n'
    return head + uni + vin + vout + str(vertex), \
        head + uni + fin + fout + str(fragment)


def reference_compile(texts, vulkan=False):
    """Compile and link GLSL stages with the reference compiler: None
    when it takes them, else its first error lines. `texts` is
    {'vert': text, 'frag': text} (either may be absent). Raises
    RuntimeError when no reference compiler is installed."""
    import os
    import subprocess
    import tempfile
    exe = glsl_reference_compiler()
    if exe is None:
        raise RuntimeError('no GLSL reference compiler on this machine')
    with tempfile.TemporaryDirectory(prefix='halcyon-glsl') as tmp:
        paths = []
        for stage in ('vert', 'frag'):
            if texts.get(stage):
                paths.append(os.path.join(tmp, 'stage.' + stage))
                with open(paths[-1], 'w', encoding='utf-8') as fh:
                    fh.write(texts[stage])
        args = [exe] + (['-V', '-o', os.path.join(tmp, 'out.spv')]
                        if vulkan else []) + ['-l'] + paths
        if vulkan and len(paths) > 1:
            # one module per stage under Vulkan semantics
            errs = []
            for path in paths:
                run = subprocess.run(
                    [exe, '-V', '-o', os.path.join(tmp, 'out.spv'), path],
                    capture_output=True, text=True, timeout=120)
                if run.returncode != 0:
                    errs.append(run.stdout + run.stderr)
            out, bad = '\n'.join(errs), bool(errs)
        else:
            run = subprocess.run(args, capture_output=True, text=True,
                                 timeout=120)
            out, bad = run.stdout + run.stderr, run.returncode != 0
    if not bad:
        return None
    lines = [ln.strip() for ln in out.splitlines()
             if ln.strip().startswith('ERROR')]
    return '; '.join(lines[:3]) or out.strip()[:300]


def mesh_frontend_error(name, vertex, fragment, spec):
    """None when the front-end compiles both stages of a geometry
    program, else the refusal a driver's compiler would give. Once a
    text: the suite opens a fake device per test.

    R255 (second review). Halcyon's front-end refuses bad grammar and
    undeclared names and checks NO types: a vec2 assigned to a float, a
    float to an int, a write to a push constant compile there and
    compute the same numbers in NumPy -- seven such defects of the
    geometry programs at once passed every check of the suite, on texts
    no driver would take. So where the Khronos reference compiler is on
    the machine the door asks it too, with the declarations a
    CreateInfo writes (mesh_glsl); where it is not, the four shipped
    programs are held by digest (test_l6) and a NEW text has only the
    front-end's word."""
    memo = (vertex, fragment, repr(sorted(spec.items(), key=str)))
    if memo not in _MESH_FRONTEND:
        from ..shaders.compiler import try_compile
        err = None
        try:
            vsrc, fsrc = mesh_stage_programs(vertex, fragment, spec)
            for stage, src in (('vertex', vsrc), ('fragment', fsrc)):
                prog, why = try_compile(src, 'GLSL')
                if prog is None:
                    err = f'the {stage} stage does not compile: {why}'
                    break
        except Exception as exc:                                # noqa: BLE001
            err = f'the stages could not be read ({exc})'
        if err is None and glsl_reference_compiler() is not None:
            try:
                v2, f2 = mesh_glsl(vertex, fragment, spec)
                why = reference_compile({'vert': v2, 'frag': f2})
            except Exception:                                   # noqa: BLE001
                why = None      # it could not be run: the front-end's word
            if why:
                err = f'the reference compiler refuses it: {why}'
        _MESH_FRONTEND[memo] = err
    err = _MESH_FRONTEND[memo]
    return f'{name}: CreateInfo failed: {err}' if err else None


@contextlib.contextmanager
def installed(compute=False, compute_formats=None):
    """Swap the fake in for gpu/device's functions; yields the Device.

    R254: `compute=True` also swaps the compute door in (the shadow-map
    bake's kernel runs through the front-end), with `compute_formats`
    the image formats the fake compiles a kernel for (default: both);
    the session's verdict on the device bake starts fresh and is
    forgotten on the way out."""
    from ..gpu import device as real
    fake = Device()
    if compute_formats is not None:
        fake.compute_formats = tuple(compute_formats)
    names = _NAMES + (_COMPUTE_NAMES if compute else ())
    saved = {nm: getattr(real, nm) for nm in names}
    verdict = real._STATE.pop('depth_bake', None)
    # R255: the real-time viewport's session verdicts start fresh too
    rt_state = real._STATE.pop('realtime', None)
    for nm in names:
        setattr(real, nm, getattr(fake, nm))
    # Target.free() must return the fake target to the fake's pool: the
    # real module's free() is a method on the real class, so the fake
    # class carries its own that reports to the device
    Target.free = lambda self, _dev=fake: _dev._free(self)
    try:
        yield fake
    finally:
        for nm, fn in saved.items():
            setattr(real, nm, fn)
        Target.free = _plain_free
        real._STATE.pop('depth_bake', None)
        if verdict is not None:
            real._STATE['depth_bake'] = verdict
        real._STATE.pop('realtime', None)
        if rt_state is not None:
            real._STATE['realtime'] = rt_state


def _plain_free(self):
    self.freed = True
    self.offscreen = None


Target.free = _plain_free


# ------------------------------------------------------------------ the GL road

def unread_uniforms(fragment, names=None):
    """The uniforms a source never READS, comments aside: of `names`, or
    (None) of the names the text itself declares.

    A name is read when it occurs anywhere but its own declaration. What
    a GL linker strips at the very least -- a real one also drops a name
    whose every use is dead code, so this is the floor, and it is
    deterministic: the fake strips exactly these. `names` is how a
    CreateInfo shader is asked: its interface is the SPEC (the device
    declares every push constant in the generated header, whether or
    not the text mentions it), so a spec name the text never touches is
    stripped exactly like one it declares and ignores."""
    body = re.sub(r'//[^\n]*', '', str(fragment or ''))
    body = re.sub(r'/\*.*?\*/', '', body, flags=re.S)
    declared = [nm for _kind, nm in _DECL.findall(body)]
    out = []
    for nm in (declared if names is None else names):
        uses = len(re.findall(r'\b' + re.escape(nm) + r'\b', body)) \
            - declared.count(nm)
        if uses < 1 and nm not in out:
            out.append(nm)
    return out


class GLShader:
    """A GPUShader as Blender's OpenGL backend links it.

    Wraps the fake's compiled Shader. The program keeps only the
    push constants its source reads: uniform_float / uniform_int for a
    stripped name raise the ValueError Blender raises (its own format,
    `%s: uniform %.32s not found`), recorded in `refused`. Samplers are
    simply kept: Blender's uniform_sampler carries no such refusal (the
    slot comes from the CreateInfo), and the device's door would skip
    one that did. Values persist between draws, as a program's uniforms
    do."""

    def __init__(self, inner, fragment):
        self.inner = inner
        self.name = inner.name
        self.spec = inner.spec
        # the CreateInfo's push constants (the spec), not the text's
        # declarations, are what the linker was handed
        pcs = [nm for kind in ('floats', 'ints', 'vec2', 'vec3')
               for nm in inner.spec.get(kind, ())]
        self.stripped = set(unread_uniforms(fragment, pcs))
        self.values = {}
        self.samplers = {}
        self.refused = []
        self.draws = 0

    def bind(self):
        pass

    def _set(self, method, name, value):
        if name in self.stripped:
            self.refused.append((method, name))
            raise ValueError(f'GPUShader.{method}: uniform {name:.32s} '
                             'not found')
        self.values[name] = value

    def uniform_float(self, name, value):
        self._set('uniform_float', name, value)

    def uniform_int(self, name, value):
        self._set('uniform_int', name, value)

    def uniform_bool(self, name, value):
        # the fake's own rule: no pass hands a bool over
        raise AssertionError(f'{self.name}: bool uniform {name}')

    def uniform_sampler(self, name, tex):
        self.samplers[name] = tex


class _GLBatch:
    """batch_for_shader's quad: draw() runs the pass through the fake's
    own front-end, into whatever target is bound, under the state the
    device set (blend, scissor) -- with the uniforms the PROGRAM holds,
    which is every one the device set and none it had to skip."""

    def __init__(self, dev):
        self.dev = dev

    def draw(self, shader):
        if not _BOUND:
            raise AssertionError(f'{shader.name}: draws with no '
                                 'framebuffer bound')
        target = _BOUND[-1]
        if target.freed:
            raise AssertionError(f'{shader.name}: draws into a freed target')
        self.dev.calls['draws'] += 1
        shader.draws += 1
        region = _GL['scissor'] if _GL['scissor_on'] else None
        # the clear already happened (the device clears through the
        # framebuffer before the draw), so _draw never clears here
        self.dev._draw(shader.inner, dict(shader.values),
                       dict(shader.samplers), target, _GL['blend'], False,
                       region)


class _GLFramebuffer:
    def __init__(self, dev, target):
        self.dev, self.target = dev, target

    def clear(self, color=(0.0, 0.0, 0.0, 0.0)):
        t = self.target
        px = np.zeros((t.height, t.width, 4), np.float32)
        px[:, :] = np.asarray(color, np.float32)
        t.pixels = px

    def read_color(self, x, y, w, h, channels, slot, fmt):
        self.dev.calls['reads'] += 1
        return _Buffer(self.target.pixels[y:y + h, x:x + w])


def _gl_modules(dev):
    """The `gpu` / `gpu_extras.batch` stand-ins the real device imports."""
    import types as _t
    gpu = _t.ModuleType('gpu')
    gpu.state = _t.SimpleNamespace(
        active_framebuffer_get=lambda: _GLFramebuffer(dev, _BOUND[-1]),
        blend_set=lambda mode: _GL.__setitem__('blend', mode),
        depth_test_set=lambda mode: None,
        scissor_set=lambda x, y, w, h: _GL.__setitem__(
            'scissor', (int(x), int(y), int(w), int(h))),
        scissor_test_set=lambda on: _GL.__setitem__('scissor_on', bool(on)))
    gpu.types = _t.SimpleNamespace(Buffer=object, GPUTexture=object)
    batch = _t.ModuleType('gpu_extras.batch')
    batch.batch_for_shader = lambda shader, kind, attrs: _GLBatch(dev)
    extras = _t.ModuleType('gpu_extras')
    extras.batch = batch
    return {'gpu': gpu, 'gpu_extras': extras, 'gpu_extras.batch': batch}


@contextlib.contextmanager
def installed_gl():
    """The fake with the REAL device draws in the loop, on a GL-like
    driver that strips unread uniforms; yields the Device, whose
    `gl_shaders` maps the compile key to each GLShader.

    Everything the real functions touch in the device module is put
    back on exit: the batch cache, the graveyard, the flush epoch, the
    burst instrument and the stripped-uniform memory (which starts
    EMPTY inside, so a test reads exactly what its own frames lost)."""
    import sys

    from ..gpu import device as real
    real_fns = {nm: getattr(real, nm)
                for nm in ('draw_many', 'draw_fullscreen', 'read_target')}
    absent = object()
    with installed() as fake:
        fake.gl_shaders = {}
        mods = _gl_modules(fake)
        saved_mods = {k: sys.modules.get(k, absent) for k in mods}
        saved_state = {k: (dict(real._STATE[k]) if k in real._STATE
                           else absent) for k in ('batches',)}
        saved_epoch = real._STATE.get('flush_epoch', absent)
        saved_grave = list(real._GRAVEYARD)
        saved_stripped = dict(real._STRIPPED)
        saved_burst = dict(real.LAST_BURST)
        saved_gl = dict(_GL)

        def _wrap(name, fragment, inner):
            key = (name, hash(fragment))
            gl = fake.gl_shaders.get(key)
            if gl is None or gl.inner is not inner:
                gl = fake.gl_shaders[key] = GLShader(inner, fragment)
            return gl

        def compile_dynamic(name, fragment, spec):
            inner, err = fake.compile_dynamic(name, fragment, spec)
            if inner is None:
                return None, err
            return _wrap(name, fragment, inner), None

        def compile_stage(name, fragment, vertex=None):
            inner, err = fake.compile_stage(name, fragment, vertex)
            if inner is None:
                return None, err
            return _wrap(name, fragment, inner), None

        try:
            sys.modules.update(mods)
            real._STRIPPED.clear()
            # past the forensics window: flush_tick writes its first
            # three completions to the crash log, a session's business
            real._STATE['flush_epoch'] = 1000
            _GL.update(blend='NONE', scissor=None, scissor_on=False)
            del _BOUND[:]
            real.compile_dynamic = compile_dynamic
            real.compile_stage = compile_stage
            for nm, fn in real_fns.items():
                setattr(real, nm, fn)
            yield fake
        finally:
            for k, v in saved_mods.items():
                if v is absent:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            for k, v in saved_state.items():
                if v is absent:
                    real._STATE.pop(k, None)
                else:
                    real._STATE[k] = v
            if saved_epoch is absent:
                real._STATE.pop('flush_epoch', None)
            else:
                real._STATE['flush_epoch'] = saved_epoch
            real._GRAVEYARD[:] = saved_grave
            real._STRIPPED.clear()
            real._STRIPPED.update(saved_stripped)
            real.LAST_BURST.clear()
            real.LAST_BURST.update(saved_burst)
            _GL.clear()
            _GL.update(saved_gl)
            del _BOUND[:]


# ------------------------------------------------ driver-precision asin / acos
#
# The simulator's asin and acos are NumPy's, correctly rounded. A GLSL
# driver's are not: the GLSL front end of Mesa (and the classic vendor
# formula it descends from, Abramowitz & Stegun 4.4.45) builds both from
#
#     asin(x) = sign(x) * (pi/2 - sqrt(1 - |x|) * P(|x|))
#     P(a)    = pi/2 + a * (pi/4 - 1 + a * (p0 + a * p1))
#     acos(x) = pi/2 - asin'(x)        (asin' = the same form, other p0, p1)
#
# in float32. Two properties the exact functions hide follow from the form:
# the result is good to an ABSOLUTE 4e-4 (asin) / 1.6e-4 (acos), and near
# zero asin is a difference of two numbers close to pi/2, so its RELATIVE
# error grows as 1.2e-7 / x (1e-3 at x = 1e-4, 1e-2 at x = 1e-5). Emitted
# arithmetic that differences such results -- the Area lamp's Stokes
# contour summed arcs of 2 * asin(chord / 2) that cancel to (side /
# distance)^2 -- passes against the exact functions and fails on the
# driver. Measured on llvmpipe (Mesa 25.2.8) through Blender's OpenGL
# backend over the whole domain and down to x = 1e-5: the driver's asin
# and acos are within 1.2e-7 / 2.4e-7 of these formulas (a rounding step
# or two at pi/2), and show the same 3.9e-4 / 1.6e-4 against float64.

_F32 = np.float32
#: (p0, p1) of Mesa's asin_expr: src/compiler/glsl/builtin_functions.cpp
DRIVER_ASIN_P = (0.086566724, -0.03102955)
DRIVER_ACOS_P = (0.08132463, -0.02363318)


def _driver_asin_expr(x, p):
    x = np.clip(np.asarray(x, _F32), _F32(-1.0), _F32(1.0))
    a = np.abs(x)
    half_pi = _F32(np.pi / 2.0)
    poly = a * _F32(p[1])
    poly = _F32(p[0]) + poly
    poly = a * poly
    poly = _F32(np.pi / 4.0 - 1.0) + poly
    poly = a * poly
    poly = half_pi + poly
    root = np.sqrt(_F32(1.0) - a)
    return (np.sign(x) * (half_pi - root * poly)).astype(_F32)


def driver_asin(x):
    """asin as a GLSL driver computes it (see the block above)."""
    return _driver_asin_expr(x, DRIVER_ASIN_P)


def driver_acos(x):
    """acos as a GLSL driver computes it: pi/2 minus the asin form."""
    return (_F32(np.pi / 2.0)
            - _driver_asin_expr(x, DRIVER_ACOS_P)).astype(_F32)


@contextlib.contextmanager
def driver_trig():
    """Run the simulator with a driver's asin / acos instead of the
    exact ones.

    A compiled program looks its builtins up when it RUNS, so programs
    compiled (or cached in a plan) before the block take the swap too,
    and take the exact functions back after it. Use it around any twin
    proof of arithmetic that leans on a transcendental being relatively
    exact near zero:

        with fakedevice.driver_trig():
            sim, why = GSH.simulate(job, gbuf)
    """
    from ..shaders import builtins as rt
    saved = rt.asin, rt.acos
    rt.asin, rt.acos = driver_asin, driver_acos
    try:
        yield
    finally:
        rt.asin, rt.acos = saved
