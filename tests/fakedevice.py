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
        # (R257: a callable answers per program name -- a driver that
        # takes the ids pass and refuses one material's generated text)
        refuse = self.mesh_refuse(name) if callable(self.mesh_refuse) \
            else self.mesh_refuse
        if refuse:
            return None, f'{name}: CreateInfo failed: {refuse}'
        self.calls['compile'] += 1
        declared = [nm for _k, nm in spec.get('vertex_in', ())] \
            + [nm for _q, _k, nm in spec.get('interface', ())] \
            + list(spec.get('samplers', ()))
        pcs = [nm for kind in ('floats', 'vec2', 'vec3', 'vec4')
               for nm in spec.get(kind, ())]
        body = re.sub(r'//[^\n]*', '', vertex + '\n' + fragment)
        if re.search(r'^\s*(?:uniform|in|out|layout)\b', body, re.M):
            return None, (f'{name}: the sources declare what the '
                          'CreateInfo declares (a redeclaration)')
        # R257: a cut-out's fragment stage brings functions and locals of
        # its own (the alpha chain); a name the text itself defines --
        # a typed declaration, as GLSL writes every one -- is the text's
        local = set(re.findall(
            r'\b(?:float|int|uint|bool|void|vec[234]|ivec[234]|uvec[234]'
            r'|mat[234])\s+(hal_\w+)', body))
        for nm in sorted(set(re.findall(r'\bhal_\w+\b', body))):
            if nm not in declared and nm not in pcs and nm not in local:
                return None, (f'{name}: {nm} is used but not in the '
                              'CreateInfo')
        for nm in sorted(local):
            if nm in declared or nm in pcs:
                return None, (f'{name}: the sources define {nm}, which '
                              'the CreateInfo declares')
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
        if batch is None:
            # R257: a pass with no batch is its clear (gpu/device.
            # draw_mesh): nothing is bound, nothing is drawn
            if state.get('keep'):
                raise AssertionError(f'{shader.name}: a pass that neither '
                                     'clears nor draws')
            self.calls['draws'] += 1
            held = target.mesh_held = {}
            pix = RTM.simulate_clear(uniforms, target.width, target.height,
                                     state, held=held)
            self.mesh['draws'].append((shader.name, 0,
                                       str(state.get('cull', 'NONE'))))
            target.pixels = np.ascontiguousarray(pix, np.float32)
            held['shown'] = target.pixels
            return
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
        textures = {k: v.pixels for k, v in samplers.items()}
        if state.get('keep'):
            # R257: a pass ON TOP of the one before it, under the depth
            # buffer that pass left in this target (gpu/device.draw_mesh
            # state 'keep'). The only such pass is the cut-out pass: the
            # fragment stage's own text runs for every fragment the
            # rasteriser offers. A target no ids pass drew into, or one
            # something else has drawn over since, has no such depth
            held = getattr(target, 'mesh_held', None)
            if held is None or held.get('shown') is not target.pixels:
                raise AssertionError(f'{shader.name}: keeps a target no '
                                     'mesh pass has just drawn')
            if not shader.name.startswith(RTM.CUT_NAME):
                raise AssertionError(f'{shader.name}: the fake has no twin '
                                     'for this pass on top of another')
            before = int(held.get('band', 0))
            pix = RTM.simulate_cut_pass(
                shader.name, shader.fragment, spec, batch.content, uniforms,
                textures, target.width, target.height, state, held)
            # pixels the stage's own float32 depth would have given to
            # another triangle than the CPU's rule does (what a card may
            # still say of the frame; RTM.CUT_BAND), draw by draw
            self.mesh.setdefault('band', []).append(
                int(held.get('band', 0)) - before)
        else:
            held = target.mesh_held = {}
            pix = RTM.simulate_mesh_pass(
                shader.name, batch.content, uniforms, textures,
                target.width, target.height, state, held=held)
        self.mesh['draws'].append((shader.name, batch.count // 3,
                                   str(state.get('cull', 'NONE'))))
        if self.mesh_quirk is not None:
            pix = self.mesh_quirk(pix)
        target.pixels = np.ascontiguousarray(pix, np.float32)
        held['shown'] = target.pixels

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
