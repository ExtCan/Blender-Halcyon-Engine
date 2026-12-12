"""Blender GPU module access, with every failure mode handled.

This is the layer EEVEE sits on, and the only GPU route available to an add-on:
Cycles' device abstraction is C++ with precompiled kernels and is not exposed to
Python at all. What `gpu` gives us is GLSL shaders, offscreen framebuffers and
textures, which is enough to move the parallel parts of the post chain off the
CPU.

Everything here is written to fail into the CPU path rather than to fail. A GPU
that will not give a context, a driver that rejects a shader, a Blender build
without the module -- each returns a reason and the renderer carries on. The
engine has always worked without this and must continue to.
"""

import sys

_STATE = {'checked': False, 'available': False, 'reason': '', 'shaders': {},
          # R193: sources the driver REFUSED, keyed like the success
          # cache. The field crash sequence was a refusal retried on
          # every viewport draft -- identical source, identical
          # CreateInfo failure, several times a second -- until the GPU
          # module died in native code. A source that failed once now
          # refuses from memory and never touches the driver again
          # (scene edits change the source, change the key, and retry
          # naturally). Bounded; reset_gpu clears it with the rest.
          'failed': {}}

_FAILED_CAP = 64


def _main(what, fn):
    """The device boundary crossing: GL work runs on the main thread.

    When the render worker holds no GPU context (gpu/marshal.py), every
    genuine driver operation -- compile, upload, draw, dispatch, read --
    crosses here, and ONLY those: cache hits return on the calling
    thread, and the worker's CPU stretches (packing, ray building,
    composites, height chains) never block the interface at all. Each
    crossing is milliseconds, so the interface breathes between them.
    With marshalling off, or on the main thread already, fn runs in
    place; this is the whole cost.
    """
    from . import marshal
    return marshal.run_on_main(fn, what=what)


def reset():
    _STATE.update(checked=False, available=False, reason='')
    _STATE.pop('max_frag_samplers', None)
    # R254: the session's verdict on the device's shadow-map bake
    # (gpu/craster._depth_state) belongs to the driver world that gave it
    _STATE.pop('depth_bake', None)
    # R255: so do the real-time viewport's verdicts, and every kit built
    # in the old world is stale (gpu/realtime.py compares this counter)
    _STATE.pop('realtime', None)
    _STATE['world'] = _STATE.get('world', 0) + 1
    for entry in _STATE.get('mesh_batches', {}).values():
        bury(entry)
    _STATE.get('mesh_batches', {}).clear()
    # shaders, batches and cached textures go to the graveyard, not
    # straight to the driver -- a reset can arrive while queued commands
    # still reference them
    for sh in _STATE['shaders'].values():
        bury(sh)
    _STATE['shaders'].clear()
    # a reset is a new driver world: known-bad sources get their retry
    _STATE.get('failed', {}).clear()
    for entry in _STATE.get('batches', {}).values():
        bury(entry[1])
    _STATE.get('batches', {}).clear()
    for tex in _STATE.get('textures', {}).values():
        bury(tex)
    _STATE.get('textures', {}).clear()
    # R257: the bind door's own texture (bind_sampler) belongs to the old
    # driver world too; the next bind makes the new world's
    bury(_STATE.pop('unbind_tex', None))
    for pool in _STATE.get('target_pool', {}).values():
        for off in pool:
            bury(off)
    _STATE.get('target_pool', {}).clear()
    # screen-parked objects: their redraw clock stops with the session,
    # so they retire through the wall-clock graveyard instead
    for _born, obj in _SCREEN_GRAVE:
        bury(obj)
    del _SCREEN_GRAVE[:]
    _STATE['draw_tick'] = 0
    # the stripped-uniform memory holds its shaders (the id() key's
    # guarantee): they go the same road, and a new driver world links
    # its own programs and strips its own names
    for sh, _names in _STRIPPED.values():
        bury(sh)
    _STRIPPED.clear()


def probe():
    """(available, reason). Cheap after the first call."""
    if _STATE['checked']:
        return _STATE['available'], _STATE['reason']
    return _main('the GPU probe', _probe_impl)


def _probe_impl():
    _STATE['checked'] = True
    try:
        import gpu                                              # noqa: F401
    except Exception as exc:                                    # noqa: BLE001
        _STATE['reason'] = f'the gpu module is unavailable ({exc})'
        return False, _STATE['reason']
    try:
        import gpu
        backend = getattr(gpu.platform, 'backend_type_get', lambda: 'UNKNOWN')()
        renderer = getattr(gpu.platform, 'renderer_get', lambda: '?')()
    except Exception as exc:                                    # noqa: BLE001
        _STATE['reason'] = f'the gpu module would not report a backend ({exc})'
        return False, _STATE['reason']
    _STATE['available'] = True
    _STATE['reason'] = f'{backend} on {renderer}'
    return True, _STATE['reason']


def describe():
    ok, why = probe()
    return ('GPU available: ' + why) if ok else ('GPU unavailable: ' + why)


#: driver shader compilations this session: count and wall milliseconds.
#: The field's 33.9s cold frame hid ~29s of compilation inside buckets
#: labelled 'composite' and 'draw+read'; these counters let every split
#: line say 'compile Nx MMMM ms' instead. Sample with compile_stats(),
#: never reset mid-frame.
COMPILE_STATS = {'n': 0, 'ms': 0.0}


def compile_stats():
    return int(COMPILE_STATS['n']), float(COMPILE_STATS['ms'])


def _count_compile(t0):
    import time as _t
    COMPILE_STATS['n'] += 1
    COMPILE_STATS['ms'] += (_t.perf_counter() - t0) * 1000.0


def compile_stage(name, fragment, vertex=None):
    """Compile and cache one full-screen shader. Returns (shader, error)."""
    key = (name, hash(fragment))
    hit = _STATE['shaders'].get(key)
    if hit is not None:
        return hit, None

    def _miss():
        ok, why = probe()
        if not ok:
            return None, why
        shader, err = _build(name, fragment, vertex)
        if shader is None:
            return None, err
        _STATE['shaders'][key] = shader
        return shader, None

    import time as _t
    t0 = _t.perf_counter()
    out = _main(f'compiling {name}', _miss)
    _count_compile(t0)
    return out


# ----------------------------------------------- uniform location 0, guarded
#
# R257 (the round's driver sweep, Blender 5.3.1 on Mesa llvmpipe, measured):
# GPUShader.uniform_sampler binds the texture to the sampler's own unit and
# then writes that unit, with glUniform1i, into uniform LOCATION 0 of the
# linked program -- uniform_from_name answers 0 for every sampler of a
# CreateInfo shader, active or compiled away. Location 0 is the first
# active uniform: a push constant when the pass has one (Blender declares
# them ahead of the samplers), else the first sampler the linker kept. So
# every bind re-pointed that first sampler at the unit of the sampler bound
# after it, and a pass that set nothing after its samplers drew with the
# LAST bound texture in the first sampler's place; an int push constant in
# location 0 held a sampler's unit until it was set again (a float one
# refuses the int write and is left alone). The probes, read back: six
# samplers each fed a texture holding its own index -- the first read the
# last; with two of them compiled away, the first KEPT one read the last;
# an int set before the binds read back the last unit. Of Halcyon's passes
# the ink's -- the seeds, the mask, the relaxation, the end field -- set
# samplers and nothing else: on the driver the seeds read the face normals
# as triangle ids and the relaxation (whose first kept sampler is the dials
# texture) read its own field as the dials, so every tapered, noisy or
# drifting line inked the WHOLE frame black -- COMIC_PRINT came back 97%
# black and the viewport's black-frame guard re-shaded it on the CPU on
# every frame -- and the mask road drew its lines at the wrong pixels. The
# fake device binds by name and never saw it, nor did the GLSL front-end.
#
# Every CreateInfo pass with a sampler now declares LOC0_GUARD first, an
# int push constant its main() reads once (so the linker keeps it): the
# guard is location 0, the binds write their units into it, and every
# sampler and every real push constant keeps its own value. Its value is
# never set and never equals the sentinel. Measured on the driver: the six
# samplers each read their own texture with any two compiled away, an int
# set before the binds read back its own value, and the ink's relaxation
# matched its NumPy twin at every pixel.
#
# Which uniform a linker numbers 0 is the driver's choice. Mesa numbers
# them in declaration order (measured). The guard is also FIRST BY NAME --
# 'A0' sorts ahead of every letter and of the underscore, in either case,
# and every other name Halcyon declares starts with a lower-case letter --
# and it is the first statement of main(), so a linker that numbers by
# name or by first use puts it at 0 as well. Unmeasured beyond Mesa;
# tests/test_r257_loc0.py runs every pass through a model of each order.

#: the guard's name (see above)
LOC0_GUARD = 'A0_hal_loc0'
_LOC0_READ = (f'    if ({LOC0_GUARD} == 1048576) return;   '
              '// R257: device.LOC0_GUARD\n')


def guard_location0(source):
    """`source` with the guard's read as the first statement of main(), or
    None when it has no main() (the caller then builds without the guard).
    The guard's declaration is the CreateInfo's (push_constant), never the
    source's. main() is found in the text with its comments blanked (the
    offsets kept), so a main() quoted in a comment is never the one
    patched."""
    import re
    blank = re.sub(r'//[^\n]*|/\*.*?\*/',
                   lambda m: re.sub(r'[^\n]', ' ', m.group(0)),
                   source, flags=re.S)
    m = re.search(r'\bvoid\s+main\s*\(\s*(?:void\s*)?\)\s*\{', blank)
    if m is None:
        return None
    return source[:m.end()] + '\n' + _LOC0_READ + source[m.end():]


def compile_dynamic(name, fragment, spec):
    """Compile a shader whose interface is given, not looked up.

    The post stages carry their interfaces in a static registry; a material's
    frame shader is generated per scene, so its spec -- samplers and the few
    push constants -- comes in as an argument. Cached on the source hash, so
    an unchanged scene compiles once however many frames it renders.
    """
    key = (name, hash(fragment))
    hit = _STATE['shaders'].get(key)
    if hit is not None:
        return hit, None
    failed = _STATE['failed'].get(key)
    if failed is not None:
        # refuse from memory: re-handing a known-bad source to the
        # driver is how the field session died (R193)
        return None, failed
    pre = preflight(name, fragment)
    if pre is not None:
        if len(_STATE['failed']) >= _FAILED_CAP:
            _STATE['failed'].pop(next(iter(_STATE['failed'])))
        _STATE['failed'][key] = pre
        return None, pre
    import time as _t
    t0 = _t.perf_counter()
    out = _main(f'compiling {name}', lambda: _compile_dynamic_miss(
        key, name, fragment, spec))
    _count_compile(t0)
    if out[0] is None and out[1]:
        if len(_STATE['failed']) >= _FAILED_CAP:
            _STATE['failed'].pop(next(iter(_STATE['failed'])))
        _STATE['failed'][key] = out[1]
    return out


#: R253 (the console re-read): the front-end pre-flight's switch -- off
#: only for a bisect (every refusal it makes is printed by name)
PREFLIGHT = True


def preflight(name, fragment):
    """R253 (the console re-read): the reason a dynamic pass must NOT reach
    the driver, or None. Two walls, both on the CALLING thread (the render
    worker), before the main-thread crossing:

    * a redefinition (`duplicate_definitions`) -- the 1.91.0 field crash:
      the driver refused the text ('Shader Compile Error') and the
      application went down right after the refusal;
    * a text Halcyon's own GLSL front-end (shaders/compiler.try_compile,
      the grammar every twin is proven in) will not compile -- the same
      class of refusal one step earlier, named with the front-end's
      error, so a syntax slip in an emitter is a printed reason and a
      CPU frame instead of a driver compile error. Every source the
      assembler, the ink, the sky and the resolve emit today parses
      (the scan over 8766 console sources and 839 matrix sources); the
      parse costs ~45 ms once per distinct text and nothing on a repeat
      (the front-end caches), the driver's own compile costs more.
    """
    if not PREFLIGHT:
        return None
    dup = duplicate_definitions(fragment)
    if dup:
        return (f'{name}: the pass defines {", ".join(dup)} more than '
                'once; refused before the driver (a redefinition is a '
                'Shader Compile Error on every driver)')
    try:
        from ..shaders.compiler import try_compile
        src = str(fragment or '').replace('in vec2 vUV;', 'uniform vec2 vUV;')
        prog, err = try_compile(src, 'GLSL')
    except Exception as exc:                                    # noqa: BLE001
        # the front-end itself failing is not the pass's fault: the
        # driver decides, as before this guard
        prog, err = True, str(exc)
    if prog is None:
        return (f"{name}: Halcyon's GLSL front-end would not compile the "
                f'pass ({str(err)[:160]}); refused before the driver')
    return None


def duplicate_definitions(fragment):
    """R252 (post-field): the names DEFINED more than once in a fragment
    source -- `<type> name(...)` at line start followed by a body, every
    function the assembler writes. A driver's compiler rejects a
    redefinition ('Shader Compile Error') where the simulator shrugs, and
    the 1.91.0 field log shows the application going down right after
    such a refusal; so the wrappers below refuse BY NAME before the
    driver ever sees the text.

    R253 (the console re-read): a PROTOTYPE is not a definition. The
    assembler writes `vec4 hal_ltex(int t);` ahead of the area-lamp
    functions (declaration before use, the R193 strict-driver rule) and
    the body after the shadow functions; the first form of this guard
    counted both and refused every material pass of every scene with an
    AREA lamp on the driver -- the whole frame shaded on the CPU with a
    reason nobody could act on. The signature must be followed by `{`."""
    import re
    names = re.findall(r'^\s*(?:float|vec2|vec3|vec4|ivec2|int|bool|void)'
                       r'\s+(hal_\w+)\s*\([^;{)]*\)\s*\{',
                       str(fragment or ''), re.M)
    seen, dup = set(), []
    for n in names:
        if n in seen and n not in dup:
            dup.append(n)
        seen.add(n)
    return dup


def _compile_dynamic_miss(key, name, fragment, spec):
    ok, why = probe()
    if not ok:
        return None, why
    dup = duplicate_definitions(fragment)
    if dup:
        # (the pre-flight above already refused this on the worker; the
        # belt stays for a caller that reaches the miss directly)
        return None, (f'{name}: the pass defines {", ".join(dup)} more than '
                      'once; refused before the driver (a redefinition is a '
                      'Shader Compile Error on every driver)')

    import gpu

    create_err = f'{name}: no CreateInfo path'
    if hasattr(gpu.types, 'GPUShaderCreateInfo'):
        try:
            iface = gpu.types.GPUStageInterfaceInfo('halcyon_' + name.lower())
            iface.smooth('VEC2', 'vUV')
            info = gpu.types.GPUShaderCreateInfo()
            info.vertex_in(0, 'VEC2', 'pos')
            info.vertex_in(1, 'VEC2', 'uv')
            info.vertex_out(iface)
            info.fragment_out(0, 'VEC4', 'Color')
            for i, samp in enumerate(spec.get('samplers', ())):
                info.sampler(i, 'FLOAT_2D', samp)
            # R257: the location-0 guard, the first push constant
            frag = strip_declarations(fragment)
            guarded = guard_location0(frag) if spec.get('samplers') \
                else None
            if guarded is not None:
                info.push_constant('INT', LOC0_GUARD)
                frag = guarded
            kinds = {'floats': 'FLOAT', 'ints': 'INT', 'vec2': 'VEC2',
                     'vec3': 'VEC3'}
            for key_name, kind in kinds.items():
                for pc in spec.get(key_name, ()):
                    info.push_constant(kind, pc)
            info.vertex_source(VERTEX_CORE)
            info.fragment_source(frag)
            shader = gpu.shader.create_from_info(info)
            _STATE['shaders'][key] = shader
            return shader, None
        except Exception as exc:                                # noqa: BLE001
            # R253 (the post-field re-read): a single hand-over. The
            # legacy constructor below compiles the SAME text; the
            # 1.91.0 log reads 'CreateInfo failed: Shader Compile Error
            # ...; legacy constructor also failed' and the application
            # went down right after -- a second GPU object asked of a
            # source the driver just refused is the double hand-over
            # R193's rule forbids. The refusal is cached by the caller
            return None, f'{name}: CreateInfo failed: {exc}'

    try:
        shader = gpu.types.GPUShader(VERTEX, fragment)
        _STATE['shaders'][key] = shader
        return shader, None
    except Exception as exc:                                    # noqa: BLE001
        return None, create_err + f'; legacy constructor also failed: {exc}'


def strip_declarations(fragment):
    """Remove global uniform/in/out declarations for a CreateInfo build.

    CreateInfo carries the interface itself, declares every resource in its
    own generated header, and the driver then rejects a source that declares
    the same name again. Only *global* declarations go: a `uniform` never
    appears inside a function body, and local variables are none of this
    function's business.

    The trailing-comment case is load-bearing. The first version required the
    line to *end* with the semicolon, so `uniform sampler2D x;  // note`
    slipped through, was declared twice, and the driver refused the whole
    shader -- the first deferred frame on real hardware died on exactly that,
    while Halcyon's own front-end shrugged at the redeclaration and every
    headless check passed.

    The multi-declaration case is load-bearing too. A joining bug once
    spliced two blocks into `uniform sampler2D hal_bump0;uniform sampler2D
    hal_shadow0;` on ONE line; the single-declaration pattern could not
    match it, both names reached CreateInfo twice, and every bump-node
    frame silently shaded on the CPU while the headless seams read zero.
    The assembler now joins blocks line-safely, and this function strips a
    line made of ANY number of whole declarations -- two independent walls.
    """
    import re
    decl = r'(?:uniform|in|out)\s+\w[^;]*?;'
    multi = re.compile(rf'^(?:{decl}\s*)+$')
    kept = []
    for line in fragment.splitlines():
        stripped = line.split('//', 1)[0].strip()
        if multi.match(stripped):
            continue
        kept.append(line)
    return '\n'.join(kept)


def _build(name, fragment, vertex=None):
    """Build a shader, preferring CreateInfo.

    The legacy GPUShader(vertex, fragment) constructor exists only on the
    OpenGL backend. Blender defaults to Vulkan on Windows now, where it raises
    "cannot create 'GPUShader' instances" -- so CreateInfo is tried first and
    the old constructor is only a fallback for older builds.
    """
    import gpu

    from .stages import INTERFACE, body

    dup = duplicate_definitions(fragment)
    if dup:
        return None, (f'{name}: the pass defines {", ".join(dup)} more than '
                      'once; refused before the driver')
    spec = INTERFACE.get(name)
    create_err = f'{name}: no CreateInfo path'
    if spec is not None and hasattr(gpu.types, 'GPUShaderCreateInfo'):
        try:
            iface = gpu.types.GPUStageInterfaceInfo('halcyon_' + name.lower())
            iface.smooth('VEC2', 'vUV')
            info = gpu.types.GPUShaderCreateInfo()
            info.vertex_in(0, 'VEC2', 'pos')
            info.vertex_in(1, 'VEC2', 'uv')
            info.vertex_out(iface)
            info.fragment_out(0, 'VEC4', 'Color')
            for i, samp in enumerate(spec.get('samplers', ())):
                info.sampler(i, 'FLOAT_2D', samp)
            # R257: the location-0 guard, the first push constant
            frag = body(name)
            guarded = guard_location0(frag) if spec.get('samplers') \
                else None
            if guarded is not None:
                info.push_constant('INT', LOC0_GUARD)
                frag = guarded
            kinds = {'floats': 'FLOAT', 'ints': 'INT', 'vec2': 'VEC2',
                     'vec3': 'VEC3'}
            for key_name, kind in kinds.items():
                for pc in spec.get(key_name, ()):
                    info.push_constant(kind, pc)
            info.vertex_source(VERTEX_CORE)
            info.fragment_source(frag)
            return gpu.shader.create_from_info(info), None
        except Exception as exc:                                # noqa: BLE001
            # R253: a single hand-over (see _compile_dynamic_miss)
            return None, f'{name}: CreateInfo failed: {exc}'

    try:
        return gpu.types.GPUShader(vertex or VERTEX, fragment), None
    except Exception as exc:                                    # noqa: BLE001
        return None, create_err + f'; legacy constructor also failed: {exc}'


VERTEX_CORE = """
void main()
{
    vUV = uv;
    gl_Position = vec4(pos, 0.0, 1.0);
}
"""

# legacy OpenGL path declares its own interface
VERTEX = """
in vec2 pos;
in vec2 uv;
out vec2 vUV;
void main()
{
    vUV = uv;
    gl_Position = vec4(pos, 0.0, 1.0);
}
"""


class Target:
    """An offscreen colour buffer to render a full-screen pass into.

    POOLED for the whole session: offscreen DESTRUCTION is the one
    operation with no provably safe moment while a render graph can
    hold queued commands, and both field crash dumps died walking
    write barriers at a read flush -- the barrier class that belongs
    to render targets. A session touches only a handful of distinct
    sizes (draft, refine, F12, the post chain at frame size), so the
    pool is small and bounded; free() RETURNS the offscreen for reuse
    instead of destroying it, and only reset() sends the pool to the
    graveyard at teardown. Reuse is safe by construction: the offscreen
    stays alive, every stage fully overwrites it, and command order is
    preserved on the one queue.
    """

    _POOL_PER_SIZE = 8

    def __init__(self, width, height, fmt='RGBA32F'):
        self.width = int(width)
        self.height = int(height)
        self.fmt = fmt
        key = (self.width, self.height, fmt)
        pool = _STATE.setdefault('target_pool', {}).setdefault(key, [])
        if pool:
            self.offscreen = pool.pop()
            return

        def _make():
            import gpu
            return gpu.types.GPUOffScreen(self.width, self.height,
                                          format=fmt)

        self.offscreen = _main('an offscreen target', _make)

    def free(self):
        if self.offscreen is None:
            return
        key = (self.width, self.height, self.fmt)
        pool = _STATE.setdefault('target_pool', {}).setdefault(key, [])
        if len(pool) < self._POOL_PER_SIZE:
            pool.append(self.offscreen)
        else:
            # a pathological burst beyond the pool bound still never
            # destroys directly -- the graveyard's flush-epoch proof
            # decides when
            bury(self.offscreen)
        self.offscreen = None

    def __del__(self):
        # R250: a target kept past its burst (the resident frame) that a
        # caller forgets is dropped by refcount -- which would DESTROY
        # the GPUOffScreen, the one operation with no safe moment. It
        # parks in the graveyard instead, released once a readback has
        # proven every draw that touched it
        try:
            off = self.offscreen
        except AttributeError:
            return
        if off is not None:
            try:
                bury(off)
            except Exception:                                   # noqa: BLE001
                pass
            self.offscreen = None


#: the pool's bound, for the callers that hand a target back by another
#: road than Target.free (retire_target)
_POOL_BOUND = Target._POOL_PER_SIZE


def target_texture(target):
    """A target's colour texture handle, fetched where the context lives."""
    return _main('reading a target handle',
                 lambda: target.offscreen.texture_color)


# --------------------------------------------------- deferred GPU reclamation
#
# Blender 5.x's Vulkan backend RECORDS draw commands into a render graph
# and executes them later on a submission thread. Dropping the last Python
# reference to a GPUTexture (or freeing a GPUOffScreen) the moment it is
# replaced destroys the VkImage while queued commands may still hold
# barriers against it -- the field crash: EXCEPTION_ACCESS_VIOLATION inside
# nvoglv64.dll under vkCmdPipelineBarrier, on VKDevice::submission_runner,
# the instant a heavy scene entered rendered view. On OpenGL the same churn
# was harmless (GL defers deletion internally), which is why months of
# field use never saw it. So NOTHING here frees a live-ish GPU object
# directly any more: replaced and evicted objects are PARKED and released
# only after their in-flight window has safely passed, on the main thread.

_GRAVEYARD = []                # [(flush epoch at burial, deadline, object)]
_AFTERLIFE = 10.0              # wall-clock FALLBACK, for sessions where no
                               # readback ever ticks the flush epoch
_GRAVE_EMERGENCY = 512         # pathological-growth backstop


def bury(obj):
    """Park a GPU object instead of letting it die mid-flight."""
    if obj is None:
        return
    import time
    _GRAVEYARD.append((_STATE.get('flush_epoch', 0),
                       time.monotonic() + _AFTERLIFE, obj))


def flush_tick():
    """A GPU readback completed: everything recorded before it has
    EXECUTED, so every object buried before this moment is retirable.

    This is the ruler the graveyard measures with. The first version
    used TIME (one second), on the theory that queued commands flush
    within a swap. On Vulkan they do not: commands recorded early in a
    frame sit in the render graph until the frame's final readback
    flushes them all at once -- and the field's first draft frame,
    thick with shader compiles, ran LONGER than a second. A mid-frame
    collect() then freed post-chain targets buried earlier in the SAME
    frame, and the end-of-frame flush walked its barriers into
    destroyed images (the clean-install 5.1.1 crash: submission thread
    reading 0x20 in add_image_write_barriers while the main thread sat
    in OUR texture read). A returned read is the only PROOF of
    retirement; wall time is only the fallback for read-free sessions,
    where the swap chain drains the queue many times over.
    """
    _STATE['flush_epoch'] = _STATE.get('flush_epoch', 0) + 1
    if _STATE['flush_epoch'] <= 3:
        # the first few completions go to the crash-forensics log: a
        # fatal read WITHOUT any completion before it means the very
        # first offscreen readback is what dies; completions before it
        # mean the lifetime between flushes is the question
        try:
            from .. import fault_note
            fault_note('GPU readback completed '
                       f"(epoch {_STATE['flush_epoch']})", key='flush',
                       limit=3)
        except Exception:                                       # noqa: BLE001
            pass


def collect(force=False):
    """Release parked objects PROVEN retired (buried before the last
    completed readback), plus any past the wall-clock fallback.

    Runs where the GPU context lives (upload/draw moments and the
    viewport's persistent timer are the callers). Entries of the
    CURRENT epoch are never force-released by the emergency cap --
    they may still be referenced by the unflushed graph."""
    if not _GRAVEYARD:
        return
    import time
    now = time.monotonic()
    epoch = _STATE.get('flush_epoch', 0)
    keep = []
    for e, deadline, obj in _GRAVEYARD:
        if force or e < epoch or now >= deadline:
            fn = getattr(obj, 'free', None)    # GPUOffScreen frees; a
            if fn is not None:                 # GPUTexture just drops
                try:
                    fn()
                except Exception:                               # noqa: BLE001
                    pass
            continue
        keep.append((e, deadline, obj))
    if len(keep) > _GRAVE_EMERGENCY:
        del keep[:len(keep) - _GRAVE_EMERGENCY]
    _GRAVEYARD[:] = keep


#: objects whose LAST use was a SCREEN draw, waiting out the swapchain:
#: [(draw tick at burial, obj)]
_SCREEN_GRAVE = []
#: full redraws an object waits before release -- the swapchain runs 2-3
#: frames deep, so 8 completed view_draw calls put its last draw far
#: behind any frame still in flight
_SCREEN_AFTERLIFE = 8


def bury_screen(obj):
    """Park an object whose last use was drawn TO THE SCREEN (a parked-
    frame blit texture, a blit batch).

    Readback epochs cannot retire these: a completed readback proves OUR
    offscreen subgraph executed, but Vulkan's render graph prunes to the
    read's dependencies -- Blender's screen-draw stream is a different
    subgraph, and the field's GPU-device session died the moment epoch 1
    'proved' the CPU-phase blit textures retirable while their draws
    could still sit unflushed (two native access violations, no Python
    frames, right after 'GPU readback completed (epoch 1)'). What DOES
    retire a screen object is redraws: draw_tick() advances a clock at
    the end of every completed view_draw, and an object parked here
    frees only after _SCREEN_AFTERLIFE full redraws."""
    if obj is None:
        return
    _SCREEN_GRAVE.append((_STATE.get('draw_tick', 0), obj))


def draw_tick():
    """A view_draw completed: advance the screen clock, release what has
    waited out a full swapchain depth of redraws. Main thread only."""
    t = _STATE.get('draw_tick', 0) + 1
    _STATE['draw_tick'] = t
    if not _SCREEN_GRAVE:
        return
    keep = []
    for born, obj in _SCREEN_GRAVE:
        if t - born >= _SCREEN_AFTERLIFE:
            fn = getattr(obj, 'free', None)
            if fn is not None:
                try:
                    fn()
                except Exception:                               # noqa: BLE001
                    pass
            continue
        keep.append((born, obj))
    _SCREEN_GRAVE[:] = keep


def upload_cached(key, build, stamp=None):
    """A GPUTexture cached across frames, keyed on the data's fingerprint.

    R251 C015: `stamp` (optional) names the DATA generation under a key
    that stays stable -- the N64 noise map is keyed by its size and
    stamped by (frame, seed), so an animation holds ONE resident noise
    texture instead of one new cache entry per frame (96 of them before
    the first eviction, ~1.4 GB of VRAM). A hit whose stamp differs
    buries the old texture (the graveyard keeps it alive until its
    recorded draws executed) and uploads `build()` under the same key;
    `stamp=None` is the old behaviour byte for byte.

    `build` is called only on a miss and must return the (H,W,3|4) float32
    array to upload -- lazily, so a cache hit skips the *packing* as well as
    the upload. The win this exists for: a point light's six-face shadow
    atlas is tens of megabytes, the maps are already cached across frames on
    the CPU side, and re-packing plus re-uploading them every frame was most
    of the deferred pass's warm cost.
    """
    cache = _STATE.setdefault('textures', {})
    stamps = _STATE.setdefault('stamps', {})
    hit = cache.get(key)
    if hit is not None:
        if stamp is None or stamps.get(key) == stamp:
            # move-to-end: eviction drops the least recently USED, so a
            # working set that fits never loses a member
            cache[key] = cache.pop(key)
            return hit
        # R251 C015: the same key, a new data generation -- replace
        # through the graveyard, never drop a live texture
        bury(cache.pop(key))
    tex = upload(build())
    if stamp is not None:
        stamps[key] = stamp
    if len(cache) >= 96:
        # drop the oldest third INTO THE GRAVEYARD -- an evicted texture
        # can still be referenced by passes recorded THIS frame (the
        # real file's frame wants ~40 textures at once: 14 shadow
        # atlases, a dozen images, the G-buffer set), so eviction must
        # never destroy immediately. The first version CLEARED the whole
        # cache past a cap of 24 and re-uploaded everything every frame;
        # the second freed mid-frame and handed the Vulkan render graph
        # dead images. The cap is 96 so one heavy frame's working set
        # never triggers eviction at all.
        for k in list(cache)[:32]:
            bury(cache.pop(k))
    cache[key] = tex
    return tex


def upload(image):
    """(H,W,4) float32 -> an RGBA32F GPUTexture, bottom row first as
    everywhere else; a 2D (H,W) float32 array -> an R32F one."""
    return _main('a texture upload', lambda: _upload_impl(image))


def _upload_impl(image):
    import gpu
    import numpy as np
    # NO collect() here. Uploads happen while a frame's commands are
    # being recorded (plan build runs one per image texture -- the real
    # file runs eleven), and freeing parked objects mid-recording is
    # the exact race the graveyard exists to prevent. The field pinned
    # it: GPU sessions died only on scenes with image textures. Parked
    # objects release on the persistent timer and the draw tick instead.
    arr = np.ascontiguousarray(np.asarray(image, np.float32))
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        # R254: a 2D array is ONE channel of data (the shadow pack: one
        # depth per texel) and uploads as R32F -- a quarter of the VRAM
        # and of the transfer the RGBA32F pack cost with three channels
        # of zeros. A sampler2D reads it as (r, 0, 0, 1). A build that
        # cannot create the format falls through to RGBA32F below with
        # the same values in .r
        flat = np.ascontiguousarray(arr.ravel())
        try:
            try:
                buf = gpu.types.Buffer('FLOAT', flat.shape[0], flat)
            except (TypeError, ValueError):
                buf = gpu.types.Buffer('FLOAT', flat.shape[0], flat.tolist())
            tex = gpu.types.GPUTexture((w, h), format='R32F', data=buf)
            bury((flat, buf))
            return tex
        except Exception:                                       # noqa: BLE001
            rgba = np.zeros((h, w, 4), np.float32)
            rgba[:, :, 0] = arr
            rgba[:, :, 3] = 1.0
            arr = rgba
    if arr.shape[2] == 3:
        arr = np.concatenate([arr, np.ones((h, w, 1), np.float32)], axis=2)
    flat = np.ascontiguousarray(arr.ravel())
    try:
        # Blender's Buffer takes anything with the buffer protocol, and a
        # NumPy float32 array is one -- handing it over directly is a copy.
        # The old .tolist() built h*w*4 Python float objects first, which for
        # a G-buffer upload was a measurable slice of every deferred frame.
        buf = gpu.types.Buffer('FLOAT', flat.shape[0], flat)
    except (TypeError, ValueError):
        buf = gpu.types.Buffer('FLOAT', flat.shape[0], flat.tolist())
    # 32-bit float throughout: RGBA16F carries about eleven bits of mantissa,
    # and a gamma curve turns that into visible error near black
    tex = gpu.types.GPUTexture((w, h), format='RGBA32F', data=buf)
    # the SOURCE memory outlives the transfer: Vulkan RECORDS -- if the
    # backend consumes the staging data lazily at flush, `flat` and
    # `buf` dying at function exit hands the deferred upload freed
    # memory to read (garbage texels at best) and lets the allocator
    # reuse pages a transfer may still touch. They park until a
    # readback PROVES the graph that carried the upload executed
    bury((flat, buf))
    return tex


# ------------------------------------------------ uniforms the driver strips
#
# R253 (field): a linked GL program keeps only the uniforms that reach its
# output. Mesa, llvmpipe and every other GL driver drop the rest at link
# time, and Blender's GPUShader.uniform_float / uniform_int / uniform_bool
# raise ValueError for a name the linked program no longer has ('uniform
# hal_cam_right not found'). Halcyon declares one interface per FAMILY of
# passes and sets every uniform of it unconditionally -- the camera axes
# ride every material pass and only a key fixed to the camera reads them --
# so on the OpenGL backend ONE stripped name failed the whole pass: the
# compute raster, the blended burst and the per-pass readback each raised,
# and every frame of the session fell back to the CPU road with the GPU
# idle. (The field's Vulkan months never printed it: that backend takes a
# shader's interface from the CreateInfo, not from what a linker kept.) A
# stripped uniform cannot change a pixel -- that is what stripped means --
# so its set is skipped and the pass draws. Every uniform of every pass
# goes through set_uniform below; nothing else under gpu/ calls a
# GPUShader's uniform_* methods.

#: id(shader) -> (shader, {names the linked program does not have}). The
#: VALUE holds the shader, so the id() key cannot be recycled while its
#: entry lives (the batch cache's rule); reset() empties it.
_STRIPPED = {}

_UNIFORM_SETTERS = {'sampler': 'uniform_sampler', 'bool': 'uniform_bool',
                    'int': 'uniform_int', 'float': 'uniform_float'}


def uniform_was_stripped(exc):
    """Is `exc` Blender's 'the linked program has no such uniform'?

    Exactly one error is forgiven: the ValueError whose text says the
    name was NOT FOUND (`GPUShader.uniform_float: uniform hal_rtiles_w
    not found` -- Blender 5.2's one format, `%s: uniform %.32s not
    found`, for the float, int and bool setters alike). The name itself
    is not matched: it is printed through `%.32s`, so a long name
    arrives cut. A ValueError about the VALUE (a wrong length, a wrong
    type) says no such thing and stays as loud as it always was, and so
    does every other exception class.
    """
    return isinstance(exc, ValueError) and 'not found' in str(exc).lower()


def set_uniform(shader, kind, name, value):
    """Set ONE uniform on a bound shader; a stripped name is skipped.

    `kind` is 'sampler', 'bool', 'int' or 'float' -- the GPUShader method
    that takes the value. Returns True when the driver took it and False
    when the linked program has no such name: the first refusal is
    remembered per shader (a program's active set never changes after
    the link), so the driver is asked once and every later draw of that
    shader skips the name without raising at all. Any other error
    propagates to the caller exactly as before this function existed.
    """
    entry = _STRIPPED.get(id(shader))
    if entry is not None and name in entry[1]:
        return False
    try:
        if kind == 'sampler':
            bind_sampler(shader, name, value)
        else:
            getattr(shader, _UNIFORM_SETTERS[kind])(name, value)
    except ValueError as exc:
        if not uniform_was_stripped(exc):
            raise
        if entry is None:
            entry = _STRIPPED[id(shader)] = (shader, set())
        entry[1].add(name)
        return False
    return True


# ----------------------------------------- the texture-unit cache, refreshed
#
# R257 (the round's driver sweeps, Blender 5.3.1 on Mesa llvmpipe): a
# preset's whole frame now and then rasterised to NOTHING -- zero covered
# pixels, the shading never ran, and the real-time road refused the frame
# with no reason ('the frame did not shade on the GPU') -- or to part of
# itself (4094 of 7761 pixels). Different presets in different sweeps,
# never in a short one. The cause is Blender's GL state cache, measured:
#
#   * GLStateManager::texture_bind skips a bind whose texture name (and
#     sampler state -- every Halcyon texture keeps the default one) equals
#     what its cache holds for that unit ("Eliminate redundant binds");
#   * ~GLTexture clears the cache only when the thread that drops the last
#     reference has a GL context, and then only that context's cache --
#     and a plain upload() that a render's worker thread holds dies on
#     that worker, which has none. Its name goes to the orphan list and
#     stays in the main context's cache;
#   * the next context activation deletes the orphans, the driver recycles
#     the names, and a new upload that draws a recycled name is bound to
#     the unit that cached it... as a redundant bind. The unit keeps the
#     old texture, or none. The compute rasteriser's tiles and bins
#     samplers read an earlier frame's lists, or zeros (no triangle
#     anywhere); any pass's sampler past unit 0 can read the same way.
#     (Unit 0 mostly escaped: every texture creation re-dirties it.)
#
# The probe (three samplers on units 0..2, textures dropped on a worker
# thread, a second window forcing activations): 3 of 6 rounds read an
# earlier round's texture on unit 2; dropped on the main thread, 0 of 6.
#
# So every sampler bind goes through bind_sampler: the device's own 1x1
# texture is bound to the unit first, which makes the real bind a CHANGE
# the cache cannot skip. It lives all session, and while it lives no
# other texture can carry its name -- so the real bind is a change even
# when the 1x1 itself drew a recycled name (made after worker drops) and
# its own bind was skipped (test_r257_bindcache, B). The probe's third
# road, drops on the worker with a texture of its own bound first (this
# door's technique): 0 of 6. One more uniform_sampler call per sampler
# per draw; the GLSL sees only the real texture (nothing draws between
# the two).

def _unbind_texture():
    """The device's own 1x1 texture (see above), made on first use where
    the context lives; None where none can be made (a stand-in `gpu`
    module, a GPU-less background session), and the bind is then the
    plain one."""
    tex = _STATE.get('unbind_tex')
    if tex is not None:
        return tex
    # the module the caller's bind runs under (every door imports it
    # before it binds); read, never imported here -- outside Blender
    # there is none, and a failed import is not cached
    gpu = sys.modules.get('gpu')
    if gpu is None:
        return None
    try:
        buf = gpu.types.Buffer('FLOAT', 4, [0.0, 0.0, 0.0, 0.0])
        tex = gpu.types.GPUTexture((1, 1), format='RGBA32F', data=buf)
    except Exception:                                           # noqa: BLE001
        return None
    bury(buf)      # the staging memory outlives the transfer (upload's rule)
    _STATE['unbind_tex'] = tex
    return tex


def bind_sampler(shader, name, tex):
    """shader.uniform_sampler(name, tex), past Blender's GL bind cache.

    The device's own texture is bound to the sampler's unit first, so the
    second call always changes the unit and is always applied -- however
    stale the cache's entry for that unit (see the note above). Main
    thread, inside a crossing (set_uniform's callers), or a draw callback
    (engine.py's blit)."""
    hold = _unbind_texture()
    if hold is not None and hold is not tex:
        shader.uniform_sampler(name, hold)
    shader.uniform_sampler(name, tex)


def stripped_stats():
    """(uniforms, shaders): the names the driver stripped this session,
    each counted ONCE per shader however many frames drew it, and the
    number of shaders that lost at least one."""
    return (sum(len(names) for _sh, names in _STRIPPED.values()),
            len(_STRIPPED))


def stripped_names():
    """The distinct stripped names, sorted -- what the breakdown shows."""
    return sorted({nm for _sh, names in _STRIPPED.values() for nm in names})


def stripped_note(limit=6):
    """The Debug breakdown's line, or '' when the driver kept every
    uniform it was handed (Vulkan; a GL frame whose passes read all of
    theirs). The count is per shader, so it is stable from the second
    frame on: a number that grew every frame would read as a leak."""
    n, shaders = stripped_stats()
    if not n:
        return ''
    names = stripped_names()
    shown = ', '.join(names[:max(int(limit), 1)])
    if len(names) > limit:
        shown += f' (+{len(names) - limit} more)'
    return (f"{n} uniform{'' if n == 1 else 's'} stripped by the driver "
            f"in {shaders} shader{'' if shaders == 1 else 's'} ({shown}): "
            'a linked program drops what its output never reads; each set '
            'was skipped and the pass drew')


def draw_fullscreen(shader, uniforms, samplers, target, read=True,
                    blend='NONE', clear=False, region=None):
    """Run one full-screen pass. Returns (H,W,4) float32, or None if !read.

    `blend='ALPHA_PREMULT'` with `clear` on the first pass lets several
    material passes composite into one target on the GPU -- each pass writes
    colour only where its alpha is one, and untouched pixels keep what an
    earlier pass wrote -- so a frame costs one readback however many
    materials are in it, instead of one per material plus a NumPy merge.

    `region=(x, y, w, h)` scissors the DRAW to that rectangle: fragments
    outside it are never rasterised, which is what makes a sparse depth
    layer cost its own bounding box instead of the whole frame. The clear
    stays FULL-frame, deliberately -- every texel of the target is defined,
    so a neighbour fetch that lands outside the scissor reads a clean zero
    (and is masked off by the ids test anyway), never uninitialised memory.
    """
    return _main('a full-screen pass', lambda: _draw_fullscreen_impl(
        shader, uniforms, samplers, target, read, blend, clear, region))


def max_fragment_samplers():
    """The driver's REAL fragment-sampler limit, floor 16, cached.

    R181: the pass-assembly guard used the GL/Vulkan guaranteed minimum
    (16) as if it were the hardware -- and one field material that
    needed 17 pushed an entire supersampled frame onto the CPU for
    16 minutes, on a card whose actual limit is 32. The guard exists to
    pre-empt a driver rejection; asking the driver beats assuming its
    worst case. Anything under 16, unqueryable, or headless stays 16 --
    the spec floor -- so the answer can widen the road but never
    narrow it wrongly.
    """
    hit = _STATE.get('max_frag_samplers')
    if hit is not None:
        return hit

    def _query():
        try:
            import gpu
            n = int(gpu.capabilities.max_textures_frag_get())
            return max(n, 16)
        except Exception:                                   # noqa: BLE001
            return 16
    try:
        got = _main('the sampler-limit query', _query)
    except Exception:                                       # noqa: BLE001
        got = 16
    _STATE['max_frag_samplers'] = int(got)
    return _STATE['max_frag_samplers']


def draw_many(draws, read=None, read_region=None):
    """A SEQUENCE of full-screen passes in ONE main-thread crossing.

    `draws` is a list of (shader, uniforms, samplers, target, blend,
    clear, region) tuples -- draw_fullscreen's own arguments -- run
    back-to-back, optionally ending with a readback of `read` (a
    Target, with read_region as read_target takes it).

    R175: the field's 25-pass warm F12 spent ~370 ms in 'draw+read',
    ~14 ms per pass -- and each pass was its OWN marshal crossing: the
    render worker queued one draw, slept until the main loop's next
    pickup, woke, queued the next. Twenty-six round-trips of queue
    latency, none of it driver work. One crossing submits the same
    commands in the same order -- the driver sees an identical stream,
    so the pixels cannot move by a bit; only the sleeping stops. The
    main thread is not held longer than before: the draws are
    non-blocking submissions, and the readback (the only wait) already
    ran whole in a single crossing.
    """
    def _run():
        import time as _t
        t0 = _t.perf_counter()
        # R175b: consecutive draws into the SAME target share ONE
        # offscreen bind. The field measured the per-pass cost
        # unchanged after the crossings fused (~14 ms each inside one
        # crossing): the suspect is the bind/unbind bracket around
        # every draw -- on the Vulkan backend a framebuffer switch can
        # end the render pass and flush. Hoisting the bind issues the
        # same draws, same order, same per-draw state (blend, scissor,
        # clear) inside one activation; pixels cannot move.
        i = 0
        while i < len(draws):
            tgt = draws[i][3]
            j = i
            while j < len(draws) and draws[j][3] is tgt:
                j += 1
            with tgt.offscreen.bind():
                for (shader, uniforms, samplers, _t2, blend, clear,
                     region) in draws[i:j]:
                    _draw_in_bound(shader, uniforms, samplers, blend,
                                   clear, region)
            i = j
        t1 = _t.perf_counter()
        out = None
        if read is not None:
            out = _read_target_impl(read, read_region)
        t2 = _t.perf_counter()
        LAST_BURST.update(n=len(draws), draw_ms=(t1 - t0) * 1000.0,
                          read_ms=(t2 - t1) * 1000.0)
        return out
    return _main(f'a {len(draws)}-pass burst', _run)


#: R175b: where the last burst's milliseconds went, measured INSIDE the
#: crossing -- 'draws' is submission+state on the main thread, 'read'
#: is the readback wait (the GPU actually executing). One printed pair
#: tells whether a slow frame is submission overhead or real GPU work.
LAST_BURST = {'n': 0, 'draw_ms': 0.0, 'read_ms': 0.0}


def _fullscreen_batch(shader):
    """The 4-vertex quad batch for a shader, cached for the shader's life.

    A batch built per pass DIED at function exit -- and a no-read
    composite pass leaves its draw RECORDED in the Vulkan render graph,
    so the batch's vertex buffer was destroyed before the draw ever
    executed. A 16-material frame queued 16 draws over dead geometry and
    the barrier walk crashed inside the driver the moment the final
    readback flushed (the field's second crashlog: nvoglv64 access
    violation on the submission thread while OUR texture.read() sat on
    the main thread). The cache VALUE keeps a reference to the shader
    too, so the id() key can never be recycled while its entry lives;
    reset() buries entries instead of freeing them.
    """
    from gpu_extras.batch import batch_for_shader
    cache = _STATE.setdefault('batches', {})
    hit = cache.get(id(shader))
    if hit is not None:
        return hit[1]
    # TRI_STRIP, not TRI_FAN: the fan is deprecated and leaves in Blender
    # 6.0. The strip cuts the quad along the other diagonal, which changes
    # nothing here -- a fullscreen quad's varyings are affine, so the
    # interpolation is identical whichever way the quad is split
    batch = batch_for_shader(
        shader, 'TRI_STRIP',
        {'pos': ((-1, -1), (1, -1), (-1, 1), (1, 1)),
         'uv': ((0, 0), (1, 0), (0, 1), (1, 1))})
    cache[id(shader)] = (shader, batch)
    return batch


def _draw_in_bound(shader, uniforms, samplers, blend, clear, region=None):
    """One full-screen draw against the ALREADY BOUND framebuffer.

    Exactly the state bracket _draw_fullscreen_impl always ran between
    its bind and its read -- split out so draw_many can issue a run of
    same-target draws inside a single offscreen activation."""
    import gpu

    batch = _fullscreen_batch(shader)
    if clear:
        # clear with the scissor OFF: full-frame, every texel defined
        gpu.state.scissor_test_set(False)
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=(0.0, 0.0, 0.0, 0.0))
    gpu.state.blend_set(blend)
    gpu.state.depth_test_set('NONE')
    if region is not None:
        gpu.state.scissor_set(int(region[0]), int(region[1]),
                              int(region[2]), int(region[3]))
        gpu.state.scissor_test_set(True)
    try:
        shader.bind()
        # R253 (field): every set goes through set_uniform -- a name the
        # driver stripped from the linked program is skipped, the pass
        # draws (the llvmpipe log: one 'hal_cam_right not found' used to
        # fail the burst AND the per-pass road, and the frame went CPU)
        for k, v in (samplers or {}).items():
            set_uniform(shader, 'sampler', k, v)
        for k, v in (uniforms or {}).items():
            if isinstance(v, bool):
                set_uniform(shader, 'bool', k, [v])
            elif isinstance(v, int):
                set_uniform(shader, 'int', k, v)
            elif isinstance(v, (tuple, list)):
                set_uniform(shader, 'float', k, v)
            else:
                set_uniform(shader, 'float', k, float(v))
        batch.draw(shader)
    finally:
        gpu.state.blend_set('NONE')
        if region is not None:
            gpu.state.scissor_test_set(False)


def _draw_fullscreen_impl(shader, uniforms, samplers, target, read,
                          blend, clear, region=None):
    import numpy as np

    with target.offscreen.bind():
        _draw_in_bound(shader, uniforms, samplers, blend, clear, region)
        if not read:
            return None
        buf = target.offscreen.texture_color.read()
        buf.dimensions = target.width * target.height * 4
    flush_tick()                # the read returned: the graph executed
    # .copy(): np.asarray over the driver's Buffer is a VIEW of foreign
    # memory. These pixels travel to worker threads (the shading loop
    # fetches attributes from them), and a 1.35.10 field log caught a
    # worker taking an access violation inside exactly such a fetch.
    # The copy puts them on the Python heap, owned, thread-safe
    out = np.asarray(buf, np.float32).reshape(
        target.height, target.width, 4).copy()
    bury(buf)   # the Buffer's pages outlive any transfer that may still land
    return out


def read_target(target, region=None):
    """The target's colour buffer as (H,W,4) float32.

    With `region=(x, y, w, h)` only that rectangle crosses the bus, as a
    (h, w, 4) array -- a sparse depth layer's readback then costs its
    bounding box, not the frame. The region path reads through the bound
    framebuffer (`read_color`), the only API that takes a rectangle; the
    full-frame path keeps the proven texture read."""
    return _main('a framebuffer read',
                 lambda: _read_target_impl(target, region))


def _read_target_impl(target, region=None):
    import numpy as np
    if region is not None:
        import gpu
        x, y, w, h = (int(v) for v in region)
        with target.offscreen.bind():
            fb = gpu.state.active_framebuffer_get()
            buf = fb.read_color(x, y, w, h, 4, 0, 'FLOAT')
            buf.dimensions = w * h * 4
        flush_tick()            # the read returned: the graph executed
        # owned copy, not a view of the driver's buffer (see
        # _draw_fullscreen_impl); the Buffer itself parks so its pages
        # cannot be reused while a transfer could still touch them
        out = np.asarray(buf, np.float32).reshape(h, w, 4).copy()
        bury(buf)
        return out
    buf = target.offscreen.texture_color.read()
    buf.dimensions = target.width * target.height * 4
    flush_tick()                # the read returned: the graph executed
    out = np.asarray(buf, np.float32).reshape(
        target.height, target.width, 4).copy()
    bury(buf)
    return out


def compile_compute(name, source, samplers=(), floats=(), images=(),
                    image_format='RGBA32F'):
    """Compile a compute shader through CreateInfo, cached on the source.

    The API shape is the one the capability probe proved on hardware:
    local_group_size + image(WRITE) + compute_source + create_from_info.
    Inputs are samplers and float push constants, outputs are RGBA32F
    images -- the gpu module offers no storage buffers, and the G-buffer
    is texture-shaped anyway. R254: `image_format` names another format
    for the images (the shadow-map bake's one image is R32F where the
    build takes it); the format is part of the compile signature, so the
    caller gives each format its own `name`.
    """
    key = (name, hash(source)) if image_format == 'RGBA32F' \
        else (name, hash(source), str(image_format))
    hit = _STATE['shaders'].get(key)
    if hit is not None:
        return hit, None
    import time as _t
    t0 = _t.perf_counter()
    out = _main(f'compiling {name}', lambda: _compile_compute_miss(
        key, name, source, samplers, floats, images, image_format))
    _count_compile(t0)
    return out


def _compile_compute_miss(key, name, source, samplers, floats, images,
                          image_format='RGBA32F'):
    ok, why = probe()
    if not ok:
        return None, why
    import gpu
    try:
        info = gpu.types.GPUShaderCreateInfo()
        info.local_group_size(8, 8)
        for i, iname in enumerate(images):
            info.image(i, str(image_format), 'FLOAT_2D', iname,
                       qualifiers={'WRITE'})
        for i, sname in enumerate(samplers):
            info.sampler(i, 'FLOAT_2D', sname)
        # R257: the location-0 guard, the first push constant
        comp = strip_declarations(source)
        guarded = guard_location0(comp) if samplers else None
        if guarded is not None:
            info.push_constant('INT', LOC0_GUARD)
            comp = guarded
        for pc in floats:
            info.push_constant('FLOAT', pc)
        info.compute_source(comp)
        shader = gpu.shader.create_from_info(info)
        _STATE['shaders'][key] = shader
        return shader, None
    except Exception as exc:                                    # noqa: BLE001
        return None, f'{name}: compute CreateInfo failed: {exc}'


def dispatch_compute(shader, width, height, uniforms=None, samplers=None,
                     images=None, image_format='RGBA32F'):
    """Bind, dispatch over a width x height grid, read the images back.

    Returns {image name: (H, W, 4) float32}. The group size is the 8x8 the
    shader was compiled with; the kernel guards the ragged edge itself.
    R254: with `image_format` 'R32F' (the format the shader was compiled
    for) each image is one channel and comes back (H, W).
    """
    return _main('a compute dispatch', lambda: _dispatch_compute_impl(
        shader, width, height, uniforms, samplers, images, image_format))


#: channels per texel of the image formats a compute dispatch reads back
_IMAGE_CHANNELS = {'R32F': 1, 'RG32F': 2, 'RGBA32F': 4}


def _dispatch_compute_impl(shader, width, height, uniforms, samplers,
                           images, image_format='RGBA32F'):
    import gpu
    made = {}
    shader.bind()
    # R253 (field): the one door (set_uniform) -- a push constant the
    # driver stripped is skipped and the kernel dispatches. The IMAGES
    # below stay a plain call: an image is an output, and a kernel
    # without its output has nothing to read back
    for k, tex in (samplers or {}).items():
        set_uniform(shader, 'sampler', k, tex)
    for k, v in (uniforms or {}).items():
        set_uniform(shader, 'float', k, float(v))
    for k in (images or ()):
        tex = gpu.types.GPUTexture((int(width), int(height)),
                                   format=str(image_format))
        shader.image(k, tex)
        made[k] = tex
    import time as _time
    gx = (int(width) + 7) // 8
    gy = (int(height) + 7) // 8
    t0 = _time.perf_counter()
    gpu.compute.dispatch(shader, gx, gy, 1)
    t_dispatch = _time.perf_counter() - t0
    out = {}
    import numpy as np
    ch = _IMAGE_CHANNELS.get(str(image_format), 4)
    t0 = _time.perf_counter()
    for k, tex in made.items():
        buf = tex.read()
        # the buffer protocol, exactly as read_target: to_list() on a frame
        # of floats is the 316 ms mistake this project already made once
        try:
            buf.dimensions = int(width) * int(height) * ch
            arr = np.asarray(buf, np.float32)
        except Exception:                                       # noqa: BLE001
            arr = np.array(buf.to_list(), dtype=np.float32)
        # ONE owned copy, now: np.asarray over the driver's buffer is a
        # VIEW of foreign memory -- and ascontiguousarray of an already-
        # contiguous view returns the SAME view, so the old line here
        # never actually copied. .copy() does: the decoder's strided
        # slices then read the Python heap, and the worker threads that
        # fetch attributes from these arrays never touch driver memory
        # (a 1.35.10 field log caught a worker AV inside such a fetch)
        if ch == 1 and arr.size == int(height) * int(width):
            # one channel: a flat plane
            out[k] = arr.reshape(int(height), int(width)).copy()
        elif ch == 1:
            # a build whose read hands a one-channel image back wider:
            # the caller takes the first channel
            out[k] = arr.reshape(int(height), int(width), -1).copy()
        else:
            out[k] = arr.reshape(int(height), int(width), ch).copy()
        bury(buf)   # its pages outlive any transfer that may still land
    flush_tick()                # reads returned: the graph executed
    LAST_DISPATCH['dispatch_ms'] = t_dispatch * 1000.0
    LAST_DISPATCH['read_ms'] = (_time.perf_counter() - t0) * 1000.0
    return out


#: the last compute dispatch's device-side split: how long the kernel ran
#: vs how long reading the images back took. The raster split prints it so
#: "dispatch+read 920 ms" stops being one unattackable number
LAST_DISPATCH = {}


# ------------------------------------------ R255: geometry on the device
#
# Until 1.92.0 the only thing this module ever drew was a four-vertex
# quad: the G-buffer was rasterised by the CPU's own fill rules (in NumPy,
# or as the compute kernel that repeats them) and shipped up as a texture.
# That is what makes an F12 exact, and it is also what a moving camera
# pays for on every frame. The real-time viewport (gpu/realtime.py) draws
# the scene's triangles through the hardware rasteriser instead: a vertex
# stage of its own, a depth test, one draw. Three functions carry that:
# compile_mesh (a shader with a real vertex stage), mesh_batch (the
# triangles as a vertex buffer, held for the session) and draw_mesh (the
# draw, with the depth state bracketed so no later full-screen pass ever
# sees it). The suite's fake device swaps all three, like every other
# door here.

#: mesh batches held at once: a viewport keeps the batch of the scene
#: state it is orbiting; an edit makes a new one and the eldest parks
MESH_BATCH_MAX = 4


def compile_mesh(name, vertex, fragment, spec):
    """Compile a shader that draws GEOMETRY. Returns (shader, error).

    `spec` is the CreateInfo in plain data: 'vertex_in' [(type, name)],
    'interface' [(qualifier, type, name)] with qualifier 'smooth', 'flat'
    or 'no_perspective', 'samplers' [name], the push constants by kind
    ('floats', 'vec2', 'vec3', 'vec4') and 'depth_write' (None or the
    CreateInfo's own word) for a fragment stage that writes gl_FragDepth.
    The sources carry no declarations: CreateInfo writes them. There is
    no legacy road -- a build without CreateInfo refuses by name -- and a
    refusal is remembered like every other (R193: a source the driver
    refused is never handed to it twice).
    """
    key = ('mesh', name, hash(vertex), hash(fragment))
    hit = _STATE['shaders'].get(key)
    if hit is not None:
        return hit, None
    failed = _STATE['failed'].get(key)
    if failed is not None:
        return None, failed
    import time as _t
    t0 = _t.perf_counter()
    out = _main(f'compiling {name}', lambda: _compile_mesh_miss(
        key, name, vertex, fragment, spec))
    _count_compile(t0)
    if out[0] is None and out[1]:
        if len(_STATE['failed']) >= _FAILED_CAP:
            _STATE['failed'].pop(next(iter(_STATE['failed'])))
        _STATE['failed'][key] = out[1]
    return out


def _compile_mesh_miss(key, name, vertex, fragment, spec):
    ok, why = probe()
    if not ok:
        return None, why
    import gpu
    if not hasattr(gpu.types, 'GPUShaderCreateInfo'):
        return None, f'{name}: this build has no GPUShaderCreateInfo'
    try:
        iface = gpu.types.GPUStageInterfaceInfo('halcyon_' + name.lower())
        for qual, kind, vname in spec.get('interface', ()):
            if qual not in ('smooth', 'flat', 'no_perspective'):
                return None, f'{name}: no interpolation called {qual}'
            getattr(iface, qual)(kind, vname)
        info = gpu.types.GPUShaderCreateInfo()
        for i, (kind, aname) in enumerate(spec.get('vertex_in', ())):
            info.vertex_in(i, kind, aname)
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', 'Color')
        for i, samp in enumerate(spec.get('samplers', ())):
            info.sampler(i, 'FLOAT_2D', samp)
        # R257: the location-0 guard, the first push constant, read in
        # both stages (the linker numbers the vertex stage's uniforms too)
        vguard = guard_location0(vertex) if spec.get('samplers') else None
        fguard = guard_location0(fragment) if vguard is not None else None
        if vguard is not None and fguard is not None:
            info.push_constant('INT', LOC0_GUARD)
            vertex, fragment = vguard, fguard
        for key_name, kind in (('floats', 'FLOAT'), ('vec2', 'VEC2'),
                               ('vec3', 'VEC3'), ('vec4', 'VEC4')):
            for pc in spec.get(key_name, ()):
                info.push_constant(kind, pc)
        if spec.get('depth_write'):
            info.depth_write(str(spec['depth_write']))
        info.vertex_source(vertex)
        info.fragment_source(fragment)
        shader = gpu.shader.create_from_info(info)
        _STATE['shaders'][key] = shader
        return shader, None
    except Exception as exc:                                    # noqa: BLE001
        return None, f'{name}: CreateInfo failed: {exc}'


def mesh_batch(shader, key, build):
    """A triangle batch for `shader`, held across frames under `key`.

    `build()` runs on a miss only and returns {attribute name: (N, k)
    float32 array}, N = three vertices a triangle, in draw order (the
    hardware keeps primitive order, which is what makes an equal-depth
    tie go to the lowest triangle id under a LESS test). The arrays
    cross through the buffer protocol; a build whose attr_fill wants
    sequences gets lists. An evicted batch parks with the SCREEN clock:
    its last draw fed a frame that was blitted to the viewport, and only
    later redraws put that draw behind the swap chain (bury_screen).
    """
    cache = _STATE.setdefault('mesh_batches', {})
    ck = (key, id(shader))
    hit = cache.get(ck)
    if hit is not None:
        cache[ck] = cache.pop(ck)             # least recently USED leaves
        return hit[1]

    def _make():
        import numpy as np
        from gpu_extras.batch import batch_for_shader
        content = {str(k): np.ascontiguousarray(np.asarray(v, np.float32))
                   for k, v in build().items()}
        try:
            batch = batch_for_shader(shader, 'TRIS', content)
        except (TypeError, ValueError):
            batch = batch_for_shader(
                shader, 'TRIS', {k: v.tolist() for k, v in content.items()})
        # the source memory outlives the transfer (the upload's own rule)
        bury_screen(tuple(content.values()))
        return batch

    batch = _main('a mesh batch', _make)
    while len(cache) >= MESH_BATCH_MAX:
        _k0 = next(iter(cache))
        bury_screen(cache.pop(_k0))
    # the VALUE holds the shader: the id() in the key cannot be recycled
    # while the entry lives (the full-screen batch cache's rule)
    cache[ck] = (shader, batch)
    return batch


def draw_mesh(shader, batch, uniforms, samplers, target, state=None):
    """Rasterise a triangle batch into `target` under its own depth
    buffer. No readback: the target's colour texture is what the next
    pass samples.

    `state`: 'cull' ('NONE' | 'BACK' | 'FRONT'), 'front_cw' (True when
    clockwise triangles are the front ones), 'clear' (the colour every
    texel starts from; the ids pass clears alpha to -1, 'no triangle').
    Depth clears to 1 and tests LESS, so of two fragments at one depth
    the first drawn stays. Every piece of state this sets is put back
    before the offscreen unbinds: the full-screen passes that follow
    assume no depth test, no culling and a closed depth mask.
    """
    return _main('a mesh pass', lambda: _draw_mesh_impl(
        shader, batch, uniforms, samplers, target, state or {}))


def _draw_mesh_impl(shader, batch, uniforms, samplers, target, state):
    import gpu

    with target.offscreen.bind():
        try:
            prev_mask = bool(gpu.state.depth_mask_get())
        except Exception:                                       # noqa: BLE001
            prev_mask = False
        gpu.state.scissor_test_set(False)
        gpu.state.depth_mask_set(True)
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=tuple(float(v) for v in
                             state.get('clear', (0.0, 0.0, 0.0, -1.0))),
                 depth=1.0)
        gpu.state.blend_set('NONE')
        gpu.state.depth_test_set('LESS')
        gpu.state.face_culling_set(str(state.get('cull', 'NONE')))
        gpu.state.front_facing_set(bool(state.get('front_cw', False)))
        try:
            shader.bind()
            for k, v in (samplers or {}).items():
                set_uniform(shader, 'sampler', k, v)
            for k, v in (uniforms or {}).items():
                if isinstance(v, (tuple, list)):
                    set_uniform(shader, 'float', k, v)
                else:
                    set_uniform(shader, 'float', k, float(v))
            batch.draw(shader)
        finally:
            gpu.state.front_facing_set(False)
            gpu.state.face_culling_set('NONE')
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(prev_mask)
    LAST_MESH['draws'] = LAST_MESH.get('draws', 0) + 1


#: mesh passes drawn this session (the field test and the suite read it)
LAST_MESH = {}


def retire_target(target):
    """Give back a target the SCREEN may have been shown -- the one a
    real-time frame lands in, and the targets that fed it.

    The pool takes it: reuse is safe by construction, as it is for every
    pooled target (the offscreen stays alive, the next stage overwrites
    it whole, command order holds on the one queue). Past the pool's
    bound it waits out the SCREEN clock, never the readback epoch: the
    viewport's blit of it is drawn in Blender's own context, and only
    later redraws put that draw behind the swap chain (bury_screen says
    why a readback cannot)."""
    off = getattr(target, 'offscreen', None)
    if off is None:
        return
    if off is target:
        target.free()                 # the suite's fake keeps its own books
        return
    key = (int(target.width), int(target.height),
           getattr(target, 'fmt', 'RGBA32F'))
    pool = _STATE.setdefault('target_pool', {}).setdefault(key, [])
    target.offscreen = None
    if len(pool) < _POOL_BOUND:
        pool.append(off)
    else:
        bury_screen(off)


# ------------------------------------------------ R255: the frame record
#
# The real-time viewport does not plan a frame: it REPLAYS one. A refine
# that ran whole on the GPU road is a list of draws -- the height
# pre-passes, a pass per material, the sky, the post chain -- and when
# only the camera moves, the next frame is the same list with a
# different G-buffer under it. So the list is recorded here, at the one
# boundary every GPU road crosses: uploads, cached uploads, targets,
# target textures, draws and readbacks, in submission order.
#
# Recording WRAPS the module's functions by name for the length of one
# frame -- the same attribute door the suite's fake device swaps -- so
# with no record open not one statement of the standard road differs,
# and the fake records exactly as the driver does. One record at a
# time, opened by the viewport worker while it holds the pipeline lock
# (gpu/marshal.PIPELINE): nothing else may issue a draw meanwhile.

RECORD_NAMES = ('upload', 'upload_cached', 'Target', 'target_texture',
                'draw_many', 'draw_fullscreen', 'read_target',
                'compile_dynamic', 'compile_stage')

_RECORD = [None]


class Recording:
    """What one frame did at the device boundary.

    `events` holds ('draw', shader, uniforms, binds, slot, blend, clear,
    region) and ('read', slot, pixels, region) in order. A SLOT is one
    life of a target, from its `Target(...)` to its `free()`: the pool
    hands the same offscreen out again, so the offscreen is no identity
    -- the slot is. `binds` maps a sampler name to (texture, symbol):
    ('target', slot) for a target's colour texture, ('cached', key) for
    a cached upload, ('upload', n) for a per-frame one and ('unknown',)
    for a texture that reached the draw by no door this record saw.
    `notes` are what the callers said about a texture (device.note) and
    `meta` what they said about the frame (device.mark).
    """

    def __init__(self):
        self.events = []
        self.slots = []               # slot -> (width, height)
        self.notes = {}               # id(texture) -> (texture, kind, payload)
        self.meta = {}
        self.uploads = 0
        self.names = {}               # id(shader) -> (shader, compile name)
        self.hold = 0                 # R258: open record_hold blocks
        self._slot = {}               # id(target) -> (target, slot)
        self._tex = {}                # id(texture) -> (texture, symbol)
        self._saved = None

    # ---- what the wrappers report

    def new_target(self, target):
        self.slots.append((int(target.width), int(target.height)))
        slot = len(self.slots) - 1
        self._slot[id(target)] = (target, slot)
        return slot

    def slot_of(self, target):
        hit = self._slot.get(id(target))
        if hit is not None and hit[0] is target:
            return hit[1]
        # a target born before the record opened: nothing this frame
        # drew is in it, and a draw that samples it cannot be replayed
        slot = self.new_target(target)
        self.meta.setdefault('foreign_slots', set()).add(slot)
        return slot

    def saw_texture(self, tex, symbol):
        self._tex[id(tex)] = (tex, symbol)

    def symbol(self, tex):
        hit = self._tex.get(id(tex))
        if hit is not None and hit[0] is tex:
            return hit[1]
        return ('unknown',)

    def note_of(self, tex):
        hit = self.notes.get(id(tex))
        if hit is not None and hit[0] is tex:
            return hit[1], hit[2]
        return None, None

    def name_of(self, shader):
        """The name a shader was compiled under this frame (every pass
        asks for its shader every frame; a cache hit answers here too)."""
        hit = self.names.get(id(shader))
        if hit is not None and hit[0] is shader:
            return hit[1]
        return str(getattr(shader, 'name', None) or '?')

    def saw_draws(self, draws):
        for shader, uniforms, samplers, target, blend, clear, region in draws:
            binds = {str(k): (v, self.symbol(v))
                     for k, v in (samplers or {}).items()}
            self.events.append(('draw', shader, dict(uniforms or {}), binds,
                                self.slot_of(target), str(blend), bool(clear),
                                None if region is None else tuple(region)))

    def saw_read(self, target, pixels, region=None):
        self.events.append(('read', self.slot_of(target), pixels,
                            None if region is None else tuple(region)))


def record_begin():
    """Open the frame record, or return None when one is already open.
    The caller closes it with record_end() in a `finally`."""
    if _RECORD[0] is not None:
        return None
    rec = Recording()
    g = globals()
    saved = {n: g[n] for n in RECORD_NAMES}
    rec._saved = saved

    def upload(image):
        tex = saved['upload'](image)
        rec.uploads += 1
        rec.saw_texture(tex, ('upload', rec.uploads))
        return tex

    def upload_cached(key, build, stamp=None):
        tex = saved['upload_cached'](key, build, stamp)
        rec.saw_texture(tex, ('cached', key))
        return tex

    def Target(width, height, fmt='RGBA32F'):                   # noqa: N802
        t = saved['Target'](width, height, fmt)
        rec.new_target(t)
        return t

    def target_texture(target):
        tex = saved['target_texture'](target)
        rec.saw_texture(tex, ('target', rec.slot_of(target)))
        return tex

    def draw_many(draws, read=None, read_region=None):
        out = saved['draw_many'](draws, read=read, read_region=read_region)
        rec.saw_draws(draws)
        if read is not None:
            rec.saw_read(read, out, read_region)
        return out

    def draw_fullscreen(shader, uniforms, samplers, target, read=True,
                        blend='NONE', clear=False, region=None):
        out = saved['draw_fullscreen'](shader, uniforms, samplers, target,
                                       read=read, blend=blend, clear=clear,
                                       region=region)
        rec.saw_draws([(shader, uniforms, samplers, target, blend, clear,
                        region)])
        if read:
            rec.saw_read(target, out, None)
        return out

    def read_target(target, region=None):
        out = saved['read_target'](target, region)
        rec.saw_read(target, out, region)
        return out

    def compile_dynamic(name, fragment, spec):
        out = saved['compile_dynamic'](name, fragment, spec)
        if out[0] is not None:
            rec.names[id(out[0])] = (out[0], str(name))
        return out

    def compile_stage(name, fragment, vertex=None):
        out = saved['compile_stage'](name, fragment, vertex)
        if out[0] is not None:
            rec.names[id(out[0])] = (out[0], str(name))
        return out

    # the pool bound the suite reads off the class rides the wrapper
    Target._POOL_PER_SIZE = getattr(saved['Target'], '_POOL_PER_SIZE', 8)
    for name, fn in (('upload', upload), ('upload_cached', upload_cached),
                     ('Target', Target), ('target_texture', target_texture),
                     ('draw_many', draw_many),
                     ('draw_fullscreen', draw_fullscreen),
                     ('read_target', read_target),
                     ('compile_dynamic', compile_dynamic),
                     ('compile_stage', compile_stage)):
        g[name] = fn
    _RECORD[0] = rec
    return rec


def record_end():
    """Close the frame record and put the module's own functions back.
    Returns the record (None when none was open)."""
    rec = _RECORD[0]
    if rec is None:
        return None
    _RECORD[0] = None
    g = globals()
    for name, fn in (rec._saved or {}).items():
        g[name] = fn
    rec._saved = None
    return rec


def recording():
    """True while a frame record is open (gpu/shade asks: a recorded
    frame draws every planned pass, on screen or not)."""
    return _RECORD[0] is not None


class record_hold:                                              # noqa: N801
    """R258: a block of the frame the open record does not see -- the
    reflection sweep, which a motion frame leaves out. The module's own
    functions stand in for the record's wrappers for the block's length,
    so nothing inside it is an event, a slot or a note; a texture or a
    target made inside it is one the record never saw, and a later draw
    that binds it still refuses by name ('came from outside the device
    layer', 'a target the frame did not make'). Nothing when no record
    is open; a record closed inside the block stays closed."""

    def __enter__(self):
        rec = _RECORD[0]
        self.rec = rec
        self.wrappers = None
        if rec is None or rec._saved is None:
            return self
        g = globals()
        self.wrappers = {n: g[n] for n in RECORD_NAMES}
        for n, fn in rec._saved.items():
            g[n] = fn
        # the depth rides the record itself: a record closed inside the
        # block takes its count with it, and the next one starts at 0
        rec.hold += 1
        return self

    def __exit__(self, *exc):
        if self.wrappers is None:
            return False
        self.rec.hold -= 1
        if _RECORD[0] is self.rec and self.rec._saved is not None:
            g = globals()
            for n, fn in self.wrappers.items():
                g[n] = fn
        return False


def held():
    """True inside a record_hold block of an open record."""
    rec = _RECORD[0]
    return rec is not None and rec.hold > 0


def note(tex, kind, payload=None):
    """Tell the open record what a texture IS ('ids', 'vlight', ...): the
    caller knows, the device boundary cannot. Nothing when no record is
    open -- one dictionary read -- nor inside a record_hold."""
    rec = _RECORD[0]
    if rec is not None and tex is not None and not rec.hold:
        rec.notes[id(tex)] = (tex, str(kind), payload)


def mark(key, value):
    """Tell the open record something about the frame (its shading job,
    its plan). Nothing when no record is open."""
    rec = _RECORD[0]
    if rec is not None:
        rec.meta[str(key)] = value


def mark_update(key, **values):
    """R259: add to what the open record was told about the frame -- a
    later stage learned more (render() put a frame whose sky the CPU drew
    back on the GPU). Nothing when no record is open or `key` was never
    marked, nor inside a record_hold."""
    rec = _RECORD[0]
    if rec is not None and not rec.hold:
        cur = rec.meta.get(str(key))
        if isinstance(cur, dict):
            cur.update(values)
