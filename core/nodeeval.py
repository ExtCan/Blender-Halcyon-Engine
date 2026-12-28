"""Evaluate a serialised Blender shader node tree, per fragment, on flat arrays.

The exporter turns a `bpy` node tree into plain dicts (see halcyon/export.py);
this module walks that graph pull-style with memoisation. Colour ramps and curve
widgets arrive pre-sampled as 256-entry LUTs, which is exact and avoids
reimplementing Blender's curve interpolation.

Shader (closure) sockets carry a `Closure`: a weighted list of components. The
renderer collapses that into one of its period reflectance models -- so a tree
built for Cycles still renders, translated rather than ignored.
"""

import math
import os

import numpy as np

# Raise on a node failure instead of falling back to pass-through. The fallback
# still produces plausible-looking output, which is how a crash inside the Noise
# texture stayed invisible through three rounds of testing. Set from the add-on
# preferences, or with HALCYON_DEBUG=1 when running headless.
STRICT = False

from . import patterns as PT
from . import maxmaps as MX
from . import media as MD

from . import mathx as M
from .texture import Texture, env_equirect_uv, env_sphere_uv

VALUE, RGBA, VECTOR, SHADER = 'VALUE', 'RGBA', 'VECTOR', 'SHADER'


# --------------------------------------------------------------- closures

class Closure:
    """A weighted sum of surface components."""

    __slots__ = ('items',)

    def __init__(self, items=None):
        self.items = items or []

    def add(self, kind, weight, **params):
        self.items.append((kind, weight, params))
        return self

    def scaled(self, w):
        out = Closure()
        for kind, wt, p in self.items:
            out.items.append((kind, wt * w if np.ndim(wt) == np.ndim(w) else wt * w, p))
        return out

    def __add__(self, other):
        return Closure(self.items + other.items)

    def __len__(self):
        return len(self.items)


#: The kind a MASTER lobe goes on under once a blend has DROPPED its side:
#: an amount the tree itself holds at an end (held_amount -- a Mix Shader
#: at Fac 1, a Max Blend at Mix Amount 0, a Max Shellac at Color Blend 0,
#: a Max Composite layer at Amount 0 or under a Mix layer at Amount 1).
#:
#: "An amount held at an end is no blend": the side it keeps is the
#: material. The frame pass has read it so since 1.93.0
#: (gpu/material._shader_sides); the CPU handed the dropped side on at
#: weight zero, and a master lobe at weight zero still named everything
#: render.closure_to_surface cannot blend -- the model, the python extras,
#: the normal's carrier, Faceted -- over the Blender BSDF node the blend
#: kept. Under this kind nothing shades it and nothing votes for it:
#: closure_to_surface and closure_rank read past it. It stays in the list
#: so that a blend which keeps NOTHING is still a closure whose lobes
#: weigh nothing (black, as Mix Shader at Fac 1 of a Diffuse BSDF and an
#: empty socket always was) and not the EMPTY closure, which is the
#: material's fallback surface.
#:
#: Only a master lobe is renamed. What a plain lobe hands on whatever it
#: weighs (its normal, a glossy lobe's metallic and anisotropy, a glass
#: lobe's IOR: the last of its kind) is as it was.
DROPPED = 'DROPPED'


def held_amount(nodes, sock):
    """(constant, number) of an amount socket: whether what it holds is
    ONE number for the whole surface, and that number when it can be
    read. Decided from the tree, never from the fragments in hand.

    Unlinked, it is the socket's own default. Fed by a Value node
    (through Reroutes), it is that node's number: a constant by the
    node's type, on both roads (n_value, gpu/emit.e_value). Anything
    else linked is taken to vary per pixel -- an image, a mask,
    arithmetic over them, and equally a chain that happens to compute a
    constant, which only sampling could tell (R255 review).

    One rule for both devices: gpu/material._held_constant is this
    function, and the blends below ask it which side they drop."""
    link = (sock or {}).get('link')
    hops = 0
    while link:
        src = (nodes or {}).get(link[0]) or {}
        kind = str(src.get('bl_idname', ''))
        if kind == 'NodeReroute' and hops < 64:
            hops += 1
            link = ((src.get('inputs') or [{}])[0] or {}).get('link')
            if not link:
                return False, None        # a Reroute fed by nothing
            continue
        if kind == 'ShaderNodeValue':
            try:
                return True, float((src.get('props') or {}).get('value',
                                                                0.5))
            except (TypeError, ValueError):
                return True, None
        return False, None
    try:
        return True, float((sock or {}).get('default'))
    except (TypeError, ValueError):
        return True, None


def _input_index(node, name):
    """Where the socket `GraphEvaluator.input(node, name)` reads sits in
    the node's inputs (the first of that name or identifier), or None."""
    for i, sock in enumerate(node.get('inputs') or ()):
        if sock.get('name') == name or sock.get('identifier') == name:
            return i
    return None


def _held_number(nodes, node, name):
    """The number socket `name` of `node` holds for the WHOLE surface when
    the tree itself says it is one (held_amount), as the float32 the
    evaluator computes with; None for anything that can vary, a socket
    the node does not have and a number that cannot be read. (A number
    that is none comes back as it is: it is neither end.)"""
    i = _input_index(node, name)
    if i is None:
        return None
    const, number = held_amount(nodes, node['inputs'][i])
    if not const or number is None:
        return None
    return float(np.float32(number))


def _held_mx_factor(nodes, node):
    """The factor a Max Blend's tree holds for the whole surface, or None:
    Mix Amount (clamped, as n_mx_blend clamps it) and, with the mixing
    curve on, that amount through the curve where Lower and Upper are
    held too."""
    held = _held_number(nodes, node, 'Mix Amount')
    if held is None:
        return None
    held = min(max(held, 0.0), 1.0)
    if (node.get('props') or {}).get('use_curve'):
        lower = _held_number(nodes, node, 'Lower')
        upper = _held_number(nodes, node, 'Upper')
        if lower is None or upper is None:
            return None
        held = float(MX.mix_curve(lower, upper, np.float32(held)))
    return held


#: the shader nodes whose evaluator hands on at least one lobe whatever
#: its sockets hold: what a Max Composite's Mix layer must be for
#: dropped_inputs to say, WITHOUT evaluating, that it covers what is
#: under it (n_mx_composite itself passes over a layer whose closure is
#: empty)
_LOBE_NODES = frozenset({
    'HALCYON_ShaderNode', 'HALCYON_ConsoleShaderNode',
    'HALCYON_AnimeShaderNode', 'HALCYON_CartoonNode',
    'HALCYON_BIMaterialNode', 'HALCYON_MaxStandardNode',
    'HALCYON_MaxRaytraceNode',
    'ShaderNodeBsdfDiffuse', 'ShaderNodeBsdfGlossy', 'ShaderNodeBsdfGlass',
    'ShaderNodeBsdfMetallic', 'ShaderNodeEeveeSpecular',
    'ShaderNodeBsdfRefraction', 'ShaderNodeBsdfTransparent',
    'ShaderNodeBsdfTranslucent', 'ShaderNodeBsdfPrincipled',
    'ShaderNodeEmission', 'ShaderNodeHoldout'})

#: the blends that can hold an amount at an end
_HOLDING_BLENDS = ('ShaderNodeMixShader', 'HALCYON_MaxBlendNode',
                   'HALCYON_MaxShellacNode', 'HALCYON_MaxCompositeNode')


def dropped_inputs(nodes, node):
    """The shader sockets of a blend whose side the TREE drops: positions
    in the node's inputs, read without evaluating anything. `nodes` is
    the node table of the tree `node` stands in.

    An amount held at an end (held_amount) is no blend:

    * a Mix Shader at Fac 1 drops its first Shader, at Fac 0 its second;
    * a Max Blend at Mix Amount 1 drops Material 1, at 0 Material 2 --
      with the mixing curve on, where the amount through the curve is an
      end (_held_mx_factor);
    * a Max Shellac at Color Blend 0 drops its Shellac;
    * a Max Composite drops a layer held at Amount 0 and, under a Mix
      layer held at Amount 1 (the node's default), the Base and every
      layer before it.

    The evaluators below drop these sides (their master lobes go on as
    DROPPED), and first_in_trees does not ask a master node that is
    wired to dropped sides alone. One function, so that the closure and
    the questions asked of the tree without evaluating it name ONE
    master shader for the material wherever the tree shows the drop.

    The evaluator, which has the closures in hand, may drop MORE than
    this names, never less, in the two places a tree cannot be read. A
    Composite's Mix layer covers what is under it only if its closure is
    not empty: this says so only for a layer that is one shader node
    (_LOBE_NODES), and n_mx_composite drops by what it finds. And a
    blend inside a node group drops what comes IN through the group's
    own sockets, which the tree the group node stands in does not show:
    a master wired to such a socket is still asked there, as it always
    was."""
    idname = node.get('bl_idname')
    if idname not in _HOLDING_BLENDS:
        return frozenset()
    if idname == 'ShaderNodeMixShader':
        held = _held_number(nodes, node, 'Fac')
        if held is not None and held >= 1.0:
            return frozenset((1,))
        if held is not None and held <= 0.0:
            return frozenset((2,))
        return frozenset()
    if idname == 'HALCYON_MaxBlendNode':
        held = _held_mx_factor(nodes, node)
        side = None
        if held is not None and held >= 1.0:
            side = _input_index(node, 'Material 1')
        elif held is not None and held <= 0.0:
            side = _input_index(node, 'Material 2')
        return frozenset() if side is None else frozenset((side,))
    if idname == 'HALCYON_MaxShellacNode':
        held = _held_number(nodes, node, 'Color Blend')
        side = _input_index(node, 'Shellac') \
            if held is not None and held <= 0.0 else None
        return frozenset() if side is None else frozenset((side,))
    gone = set()
    under = [_input_index(node, 'Base')]
    props = node.get('props') or {}
    for i in (1, 2, 3, 4):
        at = _input_index(node, f'Material {i}')
        if at is None or not node['inputs'][at].get('link'):
            continue                  # an unused layer is no side at all
        held = _held_number(nodes, node, f'Amount {i}')
        if held is not None and held <= 0.0:
            gone.add(at)
        elif held is not None and held >= 1.0 and \
                str(props.get(f'mode{i}', 'MIX')) != 'ADD':
            link = node['inputs'][at].get('link')
            hops = 0
            src = (nodes or {}).get(link[0]) or {}
            while src.get('bl_idname') == 'NodeReroute' and hops < 64:
                hops += 1
                link = ((src.get('inputs') or [{}])[0] or {}).get('link')
                src = (nodes or {}).get(link[0]) or {} if link else {}
            if src.get('bl_idname') in _LOBE_NODES:
                gone.update(u for u in under if u is not None)
        under.append(at)
    return frozenset(gone)


def dropped_nodes(nodes, root, socket=None):
    """The ids of the nodes of ONE tree that are wired into node `root`
    (its input `socket` alone, when one is given) through sides a blend
    DROPS and through nothing else (dropped_inputs): what the tree holds
    at zero weight by an amount held at an end. A node that is not wired
    in at all is not among them, and neither is one that some kept side
    still reaches."""
    if not any((node or {}).get('bl_idname') in _HOLDING_BLENDS
               for node in nodes.values()):
        return frozenset()
    kept = set()
    todo = [s['link'][0] for s in (nodes.get(root) or {}).get('inputs') or ()
            if s.get('link') and (socket is None or socket in (
                s.get('name'), s.get('identifier')))]
    while todo:
        nid = todo.pop()
        if nid in kept or nid not in nodes:
            continue
        kept.add(nid)
        gone = dropped_inputs(nodes, nodes[nid])
        todo.extend(s['link'][0]
                    for i, s in enumerate(nodes[nid].get('inputs') or ())
                    if s.get('link') and i not in gone)
    return frozenset(_feeders(nodes, root, socket) - kept)


class ShadeContext:
    """Everything a node can ask about the fragment being shaded."""

    def __init__(self, n):
        self.n = n
        z3 = np.zeros((n, 3), np.float32)
        self.P = z3.copy()              # world position
        self.N = z3.copy()              # shading normal
        self.Ng = z3.copy()             # geometric normal
        self.T = None                   # tangent
        self.I = z3.copy()              # incident (camera -> surface)
        self.uv = np.zeros((n, 2), np.float32)
        self.uv2 = np.zeros((n, 2), np.float32)
        self.vcol = np.ones((n, 4), np.float32)
        self.has_vcol = False      # a REAL colour layer fed vcol
        self.object_loc = z3.copy()
        self.object_color = np.ones((n, 4), np.float32)
        self.object_index = np.zeros(n, np.float32)
        self.object_random = np.zeros(n, np.float32)
        self.object_matrix_inv = None   # (n,4,4) or None
        self.generated = z3.copy()
        self.backfacing = np.zeros(n, np.float32)
        self.px = None
        self.py = None
        self.width = 0
        self.height = 0
        self.tri = None
        self.depth = np.zeros(n, np.float32)
        self.camera_pos = np.zeros(3, np.float32)
        self.view_matrix = None
        self.time = 0.0
        self.frame = 1
        self.random = np.zeros(n, np.float32)
        self.is_camera_ray = True
        self.ray_depth = 0
        #: R226: a VOLUME sample (no surface, no normal) -- image Box
        #: projection averages its three axes here instead of picking
        #: a face by a normal that does not exist
        self.is_volume = False
        self.settings = None
        self.images = {}
        self.attributes = {}
        self.duv = None
        self.dvv = None
        self.tri_lod = None          # R251 C079: the lazy per-triangle LOD table (TEX-2)
        self.spx = None              # R251: the screen pixel (ShadeJob.context sets it; None elsewhere)
        self.spy = None
        self._object_matrix_inv = None
        self._obj_mats = None
        self._obj_idx = None

    @property
    def object_matrix_inv(self):
        """Built on first use: gathering a 4x4 per fragment costs real memory
        and almost no graph asks for object space."""
        if self._object_matrix_inv is None and self._obj_mats is not None:
            self._object_matrix_inv = self._obj_mats[self._obj_idx]
        return self._object_matrix_inv

    @object_matrix_inv.setter
    def object_matrix_inv(self, v):
        self._object_matrix_inv = v


# ------------------------------------------------------------- conversions


def _is_const(v):
    """Socket defaults arrive as Python scalars/lists; per-point data is always
    an ndarray. That distinction is what tells a constant RGB triple apart from
    three shading points."""
    return not isinstance(v, np.ndarray)


def to_value(v, n):
    if v is None or isinstance(v, Closure):
        return np.zeros(n, np.float32)
    a = np.asarray(v, np.float32)
    if a.ndim == 0:
        return np.full(n, float(a), np.float32)
    if _is_const(v) and a.ndim == 1:
        if a.shape[0] >= 4:
            return np.full(n, float(M.luminance(a[None, :3])[0]), np.float32)
        if a.shape[0] == 3:
            return np.full(n, float(a.mean()), np.float32)
        return np.full(n, float(a[0]) if a.size else 0.0, np.float32)
    if a.ndim == 1:
        return _fit(a, n)
    if a.shape[1] >= 3:
        if a.shape[1] == 4:
            return _fit(M.luminance(a[:, :3]), n)
        return _fit(a.mean(axis=1), n)
    return _fit(a[:, 0], n)


def to_color(v, n):
    if v is None or isinstance(v, Closure):
        return np.zeros((n, 4), np.float32)
    a = np.asarray(v, np.float32)
    if a.ndim == 0:
        out = np.empty((1, 4), np.float32)
        out[0, :3] = float(a)
        out[0, 3] = 1.0
        return np.broadcast_to(out, (n, 4)).copy()
    if _is_const(v) and a.ndim == 1:
        out = np.ones((1, 4), np.float32)
        if a.shape[0] >= 4:
            out[0] = a[:4]
        elif a.shape[0] == 3:
            out[0, :3] = a
        else:
            out[0, :3] = a[0] if a.size else 0.0
        return np.broadcast_to(out, (n, 4)).copy()
    if a.ndim == 1:
        out = np.ones((a.shape[0], 4), np.float32)
        out[:, 0] = a
        out[:, 1] = a
        out[:, 2] = a
        return _fit(out, n)
    if a.shape[1] == 4:
        return _fit(a, n)
    if a.shape[1] == 3:
        return _fit(np.concatenate([a, np.ones((a.shape[0], 1), np.float32)], 1), n)
    return _fit(np.repeat(a[:, :1], 4, axis=1), n)


def to_vector(v, n):
    if v is None or isinstance(v, Closure):
        return np.zeros((n, 3), np.float32)
    a = np.asarray(v, np.float32)
    if a.ndim == 0:
        return np.full((n, 3), float(a), np.float32)
    if _is_const(v) and a.ndim == 1:
        out = np.zeros((1, 3), np.float32)
        if a.shape[0] >= 3:
            out[0] = a[:3]
        else:
            out[0, :a.shape[0]] = a
        return np.broadcast_to(out, (n, 3)).copy()
    if a.ndim == 1:
        return _fit(np.repeat(a[:, None], 3, axis=1), n)
    if a.shape[1] >= 3:
        return _fit(a[:, :3], n)
    return _fit(np.concatenate([a, np.zeros((a.shape[0], 3 - a.shape[1]),
                                            np.float32)], 1), n)


def _fit(a, n):
    if a.shape[0] == n:
        return a
    if a.shape[0] == 1:
        return np.broadcast_to(a, (n,) + a.shape[1:]).copy()
    if a.shape[0] > n:
        return a[:n]
    pad = np.repeat(a[-1:], n - a.shape[0], axis=0)
    return np.concatenate([a, pad], axis=0)


def coerce(v, kind, n):
    if kind == VALUE:
        return to_value(v, n)
    if kind == VECTOR:
        return to_vector(v, n)
    if kind == SHADER:
        return v if isinstance(v, Closure) else Closure()
    return to_color(v, n)


def link_closure(v, n):
    """What a LINK hands a shader socket.

    A closure passes through. A colour, a value or a vector wired into
    a shader socket -- the Material or World Output's Surface, a Mix /
    Add Shader input, a Max blend's sub-material, a group's shader
    socket, Shader to RGB -- is an EMISSION of it at Strength 1:
    Blender's own implicit conversion (Cycles inserts an Emission node
    on the link, EEVEE reads the same), and here the very lobe an
    Emission node hands on -- to_color of the value, weight one,
    strength one -- so the picture is the explicit node's bit for bit.

    This read `coerce(v, SHADER)`, which hands anything that is not a
    closure an EMPTY one: the CPU shaded as if nothing were wired (the
    material's fallback surface) while the deferred pass cast the same
    link into its one colour chain and drew it as the albedo -- two
    pictures of one graph, 1.69 apart on the demo ball, with the plan
    qualified. The lobe is marked `implicit` so the GPU probe can
    refuse it BY NAME (gpu/shade._probe_material).

    An output with NO value (None: a renamed socket, a node that
    raised) stays the empty closure, and so does an UNLINKED shader
    socket, which never comes through here."""
    if isinstance(v, Closure):
        return v
    if v is None:
        return Closure()
    cl = Closure()
    cl.add('EMISSION', np.ones(n, np.float32), color=to_color(v, n),
           strength=np.ones(n, np.float32), implicit=True)
    return cl


# ------------------------------------------------------------------ helpers


def lut_eval(lut, t):
    """Sample a pre-baked LUT (K,C) at t in 0..1."""
    lut = np.asarray(lut, np.float32)
    k = lut.shape[0]
    x = np.clip(np.asarray(t, np.float32), 0.0, 1.0) * (k - 1)
    i0 = np.floor(x).astype(np.int32)
    i1 = np.minimum(i0 + 1, k - 1)
    f = (x - i0)
    a = lut[i0]
    b = lut[i1]
    if lut.ndim == 1:
        return a + (b - a) * f
    return a + (b - a) * f[:, None]


def hash3(x, y, z):
    h = np.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453123
    return h - np.floor(h)


def _perlin_grad(ix, iy, iz, fx, fy, fz):
    h = hash3(ix, iy, iz)
    ang = h * 6.283185307
    h2 = hash3(ix + 17.13, iy - 9.7, iz + 3.31)
    gz = h2 * 2.0 - 1.0
    r = np.sqrt(np.maximum(1.0 - gz * gz, 0.0))
    return np.cos(ang) * r * fx + np.sin(ang) * r * fy + gz * fz


def perlin(p):
    p = np.asarray(p, np.float32)
    i = np.floor(p)
    f = p - i
    w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    acc = np.zeros(p.shape[0], np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                g = _perlin_grad(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz,
                                 f[:, 0] - dx, f[:, 1] - dy, f[:, 2] - dz)
                wx = w[:, 0] if dx else 1.0 - w[:, 0]
                wy = w[:, 1] if dy else 1.0 - w[:, 1]
                wz = w[:, 2] if dz else 1.0 - w[:, 2]
                acc += g * wx * wy * wz
    return np.clip(acc * 1.4, -1.0, 1.0)


def fractal_noise(p, detail=2.0, roughness=0.5, lacunarity=2.0, distortion=0.0):
    p = np.asarray(p, np.float32)
    if distortion is not None and np.any(np.asarray(distortion) != 0.0):
        d = np.asarray(distortion, np.float32)
        if d.ndim == 0:
            d = np.full(p.shape[0], float(d), np.float32)
        p = p + np.stack([perlin(p + 13.5), perlin(p + 43.5), perlin(p + 71.5)],
                         axis=1) * d[:, None]
    det = float(np.max(np.atleast_1d(detail)))
    octaves = int(np.clip(np.floor(det), 0, 15))
    total = np.zeros(p.shape[0], np.float32)
    amp = 1.0
    norm = 0.0
    freq = 1.0
    rough = float(np.mean(np.atleast_1d(roughness)))
    lac = float(np.mean(np.atleast_1d(lacunarity)))
    for _ in range(octaves + 1):
        total += perlin(p * freq) * amp
        norm += amp
        amp *= rough
        freq *= lac
    return (total / max(norm, 1e-6)) * 0.5 + 0.5


def voronoi(p, scale=1.0, randomness=1.0, metric='EUCLIDEAN', feature='F1',
            exponent=0.5):
    p = np.asarray(p, np.float32) * scale
    i = np.floor(p)
    f = p - i
    best = np.full(p.shape[0], 1e9, np.float32)
    second = np.full(p.shape[0], 1e9, np.float32)
    best_col = np.zeros((p.shape[0], 3), np.float32)
    best_pos = np.zeros((p.shape[0], 3), np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cx = i[:, 0] + dx
                cy = i[:, 1] + dy
                cz = i[:, 2] + dz
                jx = hash3(cx, cy, cz)
                jy = hash3(cx + 3.7, cy + 1.3, cz + 9.1)
                jz = hash3(cx - 5.2, cy + 7.7, cz - 2.4)
                off = np.stack([dx + (jx - 0.5) * randomness + 0.5,
                                dy + (jy - 0.5) * randomness + 0.5,
                                dz + (jz - 0.5) * randomness + 0.5], axis=1) - f
                if metric == 'MANHATTAN':
                    d = np.abs(off).sum(axis=1)
                elif metric == 'CHEBYCHEV':
                    d = np.abs(off).max(axis=1)
                elif metric == 'MINKOWSKI':
                    e = max(float(np.mean(np.atleast_1d(exponent))), 0.1)
                    d = np.power(np.power(np.abs(off), e).sum(axis=1), 1.0 / e)
                else:
                    d = np.sqrt((off * off).sum(axis=1))
                closer = d < best
                second = np.where(closer, best, np.minimum(second, d))
                best = np.where(closer, d, best)
                col = np.stack([jx, jy, jz], axis=1)
                best_col = np.where(closer[:, None], col, best_col)
                best_pos = np.where(closer[:, None], off + f + i, best_pos)
    dist = second - best if feature == 'SMOOTH_F1' else (second if feature == 'F2' else best)
    return dist, best_col, best_pos / max(scale, 1e-6)


def blackbody(kelvin):
    """Planckian locus -> linear RGB (Neil Bartlett's approximation)."""
    t = np.clip(np.asarray(kelvin, np.float32), 800.0, 12000.0) / 100.0
    r = np.where(t <= 66, 255.0,
                 329.698727446 * np.power(np.maximum(t - 60, 1e-3), -0.1332047592))
    g = np.where(t <= 66,
                 99.4708025861 * np.log(np.maximum(t, 1e-3)) - 161.1195681661,
                 288.1221695283 * np.power(np.maximum(t - 60, 1e-3), -0.0755148492))
    b = np.where(t >= 66, 255.0,
                 np.where(t <= 19, 0.0,
                          138.5177312231 * np.log(np.maximum(t - 10, 1e-3)) - 305.0447927307))
    rgb = np.stack([r, g, b], axis=1) / 255.0
    return np.clip(rgb, 0.0, 1.0) ** 2.2


def wavelength_to_rgb(nm):
    nm = np.clip(np.asarray(nm, np.float32), 380.0, 780.0)
    r = np.zeros_like(nm)
    g = np.zeros_like(nm)
    b = np.zeros_like(nm)
    m = (nm >= 380) & (nm < 440)
    r = np.where(m, -(nm - 440) / 60.0, r)
    b = np.where(m, 1.0, b)
    m = (nm >= 440) & (nm < 490)
    g = np.where(m, (nm - 440) / 50.0, g)
    b = np.where(m, 1.0, b)
    m = (nm >= 490) & (nm < 510)
    g = np.where(m, 1.0, g)
    b = np.where(m, -(nm - 510) / 20.0, b)
    m = (nm >= 510) & (nm < 580)
    r = np.where(m, (nm - 510) / 70.0, r)
    g = np.where(m, 1.0, g)
    m = (nm >= 580) & (nm < 645)
    r = np.where(m, 1.0, r)
    g = np.where(m, -(nm - 645) / 65.0, g)
    m = nm >= 645
    r = np.where(m, 1.0, r)
    return np.clip(np.stack([r, g, b], axis=1), 0.0, 1.0)


# ------------------------------------------------------------- the evaluator


#: Blender's renamed display names beside their classic identifiers --
#: the evaluators key by the classic side; a graph serialized by the
#: other side still resolves
_OUTPUT_ALIASES = {'Factor': 'Fac', 'Fac': 'Factor', 'Value': 'Val',
                   'Val': 'Value'}


class GraphEvaluator:
    def __init__(self, graph, ctx, images=None, programs=None):
        self.graph = graph or {}
        self.nodes = self.graph.get('nodes', {})
        self.ctx = ctx
        self.n = ctx.n
        self.cache = {}
        self.images = images if images is not None else {}
        self.programs = programs if programs is not None else {}
        self.unsupported = set()
        #: R226: outputs that resolved to NO value (a renamed socket, a
        #: key the evaluator never produces) -- they read zero, and the
        #: roads that own the picture print these by name
        self.unresolved = set()
        self.errors = []
        self.depth = 0

    # ---------------------------------------------------------- socket fetch
    def input(self, node, name_or_index, kind=None):
        ins = node.get('inputs', [])
        sock = None
        if isinstance(name_or_index, int):
            if name_or_index < len(ins):
                sock = ins[name_or_index]
        else:
            for s in ins:
                if s.get('name') == name_or_index or \
                        s.get('identifier') == name_or_index:
                    sock = s
                    break
        if sock is None:
            return coerce(None, kind or VALUE, self.n)
        k = kind or sock.get('type', VALUE)
        link = sock.get('link')
        if link:
            v = self.eval_output(link[0], link[1])
            if k == SHADER:
                # a colour / value / vector wired into a shader socket
                # is an Emission of it (link_closure)
                return link_closure(v, self.n)
            return coerce(v, k, self.n)
        return coerce(sock.get('default'), k, self.n)

    def has_link(self, node, name):
        for s in node.get('inputs', []):
            if s.get('name') == name or s.get('identifier') == name:
                return bool(s.get('link'))
        return False

    def eval_output(self, node_id, out_index):
        key = (node_id, out_index)
        if key in self.cache:
            v = self.cache[key]
            if v is None:
                self._note_unresolved(node_id, out_index)
            return v
        node = self.nodes.get(node_id)
        if node is None:
            return None
        self.depth += 1
        if self.depth > 200:
            self.depth -= 1
            return None
        try:
            vals = self.eval_node(node)
        except Exception as exc:                             # noqa: BLE001
            if STRICT or os.environ.get('HALCYON_DEBUG'):
                raise
            # record *why*, not just that it happened: a node that raises falls
            # back to pass-through, which still produces plausible-looking
            # variation and can hide a real bug for a long time
            self.unsupported.add(
                f"{node.get('bl_idname', '?')}: {type(exc).__name__}: {exc}"[:160])
            self.errors.append((node.get('id'), node.get('bl_idname'), repr(exc)))
            vals = None
        finally:
            self.depth -= 1
        if vals is None:
            vals = {}
        outs = node.get('outputs', [])
        for i, o in enumerate(outs):
            v = None
            if isinstance(vals, dict):
                # R226: by serialized name, then by the socket's
                # IDENTIFIER (Blender's API-stable name -- "Factor" is
                # 'Fac' underneath), then the classic/renamed alias
                # pair, then position. The export canonicalises names
                # to the identifier already; this is the net for graphs
                # built elsewhere (importers, hand graphs, old scenes)
                nm = o.get('name')
                for k in (nm, o.get('identifier'), _OUTPUT_ALIASES.get(nm),
                          i):
                    if k is None:
                        continue
                    v = vals.get(k)
                    if v is not None:
                        break
            self.cache[(node_id, i)] = v
        v = self.cache.get(key)
        if v is None and vals:
            # the requested output has NO value: it will read zero. Say
            # so by name instead of shading a silent black (the field's
            # vanished volume). A node that RAISED is already in
            # `unsupported` with its reason
            self._note_unresolved(node_id, out_index)
        return v

    def _note_unresolved(self, node_id, out_index):
        node = self.nodes.get(node_id) or {}
        outs = node.get('outputs', [])
        nm = outs[out_index].get('name') if out_index < len(outs) \
            else f'#{out_index}'
        self.unresolved.add(
            f"{node.get('bl_idname', '?')} '{node_id}': output '{nm}' "
            f"has no value here -- reads 0")

    def eval_node(self, node):
        fn = DISPATCH.get(node.get('bl_idname'))
        if fn is None:
            self.unsupported.add(node.get('bl_idname', '?'))
            return self.fallback(node)
        return fn(self, node)

    def fallback(self, node):
        """Unknown node: pass the first matching input through, else zeros."""
        out = {}
        ins = node.get('inputs', [])
        for o in node.get('outputs', []):
            k = o.get('type', VALUE)
            src = None
            for s in ins:
                if s.get('type') == k:
                    src = s
                    break
            if src is not None:
                link = src.get('link')
                v = self.eval_output(link[0], link[1]) if link else src.get('default')
                out[o.get('name')] = link_closure(v, self.n) \
                    if (k == SHADER and link) else coerce(v, k, self.n)
            else:
                out[o.get('name')] = coerce(None, k, self.n)
        return out

    # -------------------------------------------------------------- surface
    def evaluate_surface(self):
        out_id = self.graph.get('output')
        if not out_id or out_id not in self.nodes:
            return None, None
        node = self.nodes[out_id]
        surf = self.input(node, 'Surface', SHADER)
        disp = None
        if self.has_link(node, 'Displacement'):
            disp = self.input(node, 'Displacement', VECTOR)
        return surf, disp


def _prop(node, name, default=None):
    return node.get('props', {}).get(name, default)


# ============================================================== input nodes


def n_tex_coord(ev, node):
    # R212: a lean context (the punch-through alpha pass) carries only
    # the attributes the chain can read; every output here computes
    # only from what is PRESENT, so asking for UV cannot die on the
    # Object output's missing positions. A missing field's output is
    # simply absent -- consuming it is a real error, computing past it
    # is not. Full contexts (every ordinary render) are unchanged.
    c = ev.ctx
    out = {}
    if c.generated is not None:
        out['Generated'] = c.generated
    if c.N is not None:
        out['Normal'] = c.N
    if c.uv is not None:
        out['UV'] = np.concatenate(
            [c.uv, np.zeros((c.n, 1), np.float32)], 1)
    if c.P is not None:
        obj = c.P
        if c.object_matrix_inv is not None:
            # R253: the one sequential chain Generated coordinates use
            # (bitwise the einsum this read before, and bitwise the
            # GPU's hal_obj_rN dots in the simulator)
            obj = M.object_space_points(c.P, c.object_matrix_inv)
        out['Object'] = obj
        out['Camera'] = c.P - c.camera_pos[None, :]
    win = np.zeros((c.n, 3), np.float32)
    if c.px is not None and c.width:
        win[:, 0] = (c.px + 0.5) / c.width
        win[:, 1] = (c.py + 0.5) / c.height
    out['Window'] = win
    if c.I is not None and c.N is not None:
        out['Reflection'] = M.reflect(M.normalize(c.I), M.normalize(c.N))
    return out


def n_uvmap(ev, node):
    c = ev.ctx
    name = _prop(node, 'uv_map', '')
    uv = c.attributes.get('uv:' + name, c.uv) if name else c.uv
    return {'UV': np.concatenate([uv, np.zeros((c.n, 1), np.float32)], 1)}


def n_geometry(ev, node):
    c = ev.ctx
    inc = M.normalize(c.I)
    return {'Position': c.P, 'Normal': c.N, 'Tangent': c.T if c.T is not None
            else M.orthonormal_basis(c.N)[0], 'True Normal': c.Ng,
            'Incoming': -inc, 'Parametric': np.concatenate(
                [c.uv, np.zeros((c.n, 1), np.float32)], 1),
            'Backfacing': c.backfacing, 'Pointiness': np.zeros(c.n, np.float32),
            'Random Per Island': c.random}


def n_object_info(ev, node):
    c = ev.ctx
    return {'Location': c.object_loc, 'Color': c.object_color,
            'Alpha': c.object_color[:, 3], 'Object Index': c.object_index,
            'Material Index': np.zeros(c.n, np.float32), 'Random': c.object_random}


def n_camera_data(ev, node):
    c = ev.ctx
    d = np.sqrt(np.maximum(((c.P - c.camera_pos[None, :]) ** 2).sum(1), 0.0))
    return {'View Vector': M.normalize(c.I), 'View Z Depth': c.depth, 'View Distance': d}


def n_wireframe(ev, node):
    """Distance-to-edge as a factor: 1 inside the wire width, 0 outside.

    Exact geometry on the fragment's own triangle, in world units or --
    with Pixel Size on -- in output pixels via the same perspective
    factors the mip footprint rides. The cel-ink look this feeds is
    exactly what the engine's own Wireframe Overlay draws post-hoc; the
    NODE puts it in the material where a graph can colour with it.
    """
    c = ev.ctx
    size = ev.input(node, 'Size', VALUE)
    supplier = getattr(c, 'wire_fields', None)
    if supplier is None:
        ev.unsupported.add('ShaderNodeWireframe (this shading point has no '
                           'triangle identity -- corner lighting reads 0)')
        return {'Fac': np.zeros(ev.n, np.float32)}
    cached = getattr(c, '_wire_cache', None)
    if cached is None:
        cached = supplier()
        c._wire_cache = cached
    dist, wpp = cached
    half = np.maximum(size, 0.0) * 0.5
    if _prop(node, 'use_pixel_size', False):
        half = half * wpp
    return {'Fac': (dist <= half).astype(np.float32)}


def n_vector_transform(ev, node):
    """World / camera / object conversions for points, vectors and normals.

    Camera space is the job's own view matrix; object space is the
    per-fragment inverse object matrix the exporter carries. Normals ride
    the inverse transpose and come back unit length, exactly the linear
    algebra everything else in the renderer uses.
    """
    c = ev.ctx
    v = ev.input(node, 'Vector', VECTOR)
    vt = str(_prop(node, 'vector_type', 'VECTOR'))
    src = str(_prop(node, 'convert_from', 'WORLD'))
    dst = str(_prop(node, 'convert_to', 'OBJECT'))
    if src == dst:
        return {'Vector': v}

    def to_world(space):
        if space == 'CAMERA':
            if c.view_matrix is None:
                return None
            return np.linalg.inv(np.asarray(c.view_matrix,
                                            np.float32))[None, :, :]
        if space == 'OBJECT':
            inv = c.object_matrix_inv
            if inv is None:
                ev.unsupported.add(
                    'ShaderNodeVectorTransform (no object matrices at this '
                    'shading point; object space reads as world)')
                return None
            return np.linalg.inv(inv)
        return None                                            # WORLD

    def from_world(space):
        if space == 'CAMERA':
            if c.view_matrix is None:
                return None
            return np.asarray(c.view_matrix, np.float32)[None, :, :]
        if space == 'OBJECT':
            inv = c.object_matrix_inv
            if inv is None:
                ev.unsupported.add(
                    'ShaderNodeVectorTransform (no object matrices at this '
                    'shading point; object space reads as world)')
                return None
            return inv
        return None                                            # WORLD

    A = to_world(src)
    B = from_world(dst)
    if A is None and B is None:
        return {'Vector': v}
    m = B if A is None else (A if B is None else B @ A)        # (k,4,4)
    rot = m[:, :3, :3]
    if vt == 'POINT':
        out = np.einsum('nij,nj->ni', np.broadcast_to(
            rot, (ev.n, 3, 3)), v) + np.broadcast_to(m[:, :3, 3], (ev.n, 3))
    elif vt == 'NORMAL':
        it = np.linalg.inv(rot).transpose(0, 2, 1)
        out = M.normalize(np.einsum('nij,nj->ni', np.broadcast_to(
            it, (ev.n, 3, 3)), v))
    else:
        out = np.einsum('nij,nj->ni', np.broadcast_to(
            rot, (ev.n, 3, 3)), v)
    return {'Vector': out.astype(np.float32)}


def n_ambient_occlusion(ev, node):
    """Per-material AO with REAL rays: the engine's own deterministic
    cosine-hemisphere sampler (a distinct hash salt, so a material's AO
    never correlates with the lighting pass's), against the same BVH the
    ray features use -- built through the content cache when no ray
    feature has built one yet. Sample count is the node's own; Distance
    is per fragment. `inside` flips the hemisphere; `only_local` cannot
    be honoured (the export merges objects into one mesh) and says so.
    """
    c = ev.ctx
    col = ev.input(node, 'Color', RGBA)
    dist = np.maximum(ev.input(node, 'Distance', VALUE), np.float32(1e-6))
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') \
        else c.N
    samples = max(int(_prop(node, 'samples', 16) or 16), 1)
    bvh = getattr(c, 'bvh', None)
    scene = getattr(c, 'scene', None)
    if bvh is None and scene is not None and \
            getattr(scene, 'mesh', None) is not None:
        from . import render as _render
        try:
            bvh = _render._cached_bvh(scene, scene.mesh)
        except Exception:                                       # noqa: BLE001
            bvh = None
    if bvh is None:
        ev.unsupported.add('ShaderNodeAmbientOcclusion (no geometry to '
                           'query at this shading point -- AO reads open)')
        ao = np.ones(ev.n, np.float32)
    else:
        from . import patterns as PT
        N = M.normalize(nrm)
        if _prop(node, 'inside', False):
            N = -N
        t, b = M.orthonormal_basis(N)
        st = c.settings
        bias = max(float(getattr(st, 'ray_bias', 1e-3) or 1e-3), 1e-4)
        origin = c.P + N * bias
        seed = int(getattr(st, 'seed', 0) or 0)
        if c.spx is not None:
            spx, spy = c.spx, c.spy
        elif c.tri is not None:
            spx = np.asarray(c.tri, np.int64)
            spy = np.zeros(ev.n, np.int64)
        else:
            spx = spy = np.zeros(ev.n, np.int64)
        occ = np.zeros(ev.n, np.float32)
        for k in range(samples):
            # salt 6151: prime, distinct from the light loop (131) and the
            # AO PASS (8389) -- a material's dirt mask must not move when
            # the lighting's own occlusion is toggled
            z = 2 * k + 6151 + 7919 * seed
            u1 = PT.sample_u(spx, spy, z)
            ca, sa = PT.sample_circle(PT.sample_u(spx, spy, z + 1))
            r = np.sqrt(u1)
            d = M.normalize(t * (r * ca)[:, None] + b * (r * sa)[:, None] +
                            N * np.sqrt(np.maximum(np.float32(1.0) - u1,
                                                   np.float32(0.0)))[:, None])
            occ += bvh.occluded(origin, d,
                                dist.astype(np.float32)).astype(np.float32)
        ao = np.clip(1.0 - occ / samples, 0.0, 1.0)
        if _prop(node, 'only_local', False):
            ev.unsupported.add('ShaderNodeAmbientOcclusion (Only Local: the '
                               'export merges objects, so the whole scene '
                               'occludes)')
    out = col.copy()
    out[:, :3] = out[:, :3] * ao[:, None]
    return {'Color': out, 'AO': ao}


def n_attribute(ev, node):
    c = ev.ctx
    name = _prop(node, 'attribute_name', '')
    v = c.attributes.get(name)
    if v is None:
        col = c.vcol
    else:
        col = to_color(v, c.n)
    return {'Color': col, 'Vector': col[:, :3], 'Fac': M.luminance(col[:, :3]),
            'Alpha': col[:, 3]}


def n_vertex_color(ev, node):
    c = ev.ctx
    name = _prop(node, 'layer_name', '')
    col = c.attributes.get('col:' + name, c.vcol) if name else c.vcol
    col = to_color(col, c.n)
    return {'Color': col, 'Alpha': col[:, 3]}


def n_fresnel(ev, node):
    c = ev.ctx
    ior = ev.input(node, 'IOR', VALUE)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else c.N
    from .shading import fresnel_dielectric
    cosi = np.abs(M.dot(M.normalize(nrm), -M.normalize(c.I)))
    return {'Fac': fresnel_dielectric(cosi, np.maximum(ior, 1.0001))}


def n_layer_weight(ev, node):
    c = ev.ctx
    blend = np.clip(ev.input(node, 'Blend', VALUE), 0.0, 0.99999)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else c.N
    cosi = np.abs(M.dot(M.normalize(nrm), -M.normalize(c.I)))
    from .shading import fresnel_dielectric
    eta = np.where(blend < 0.5, 1.0 / np.maximum(1.0 - blend * 2.0, 1e-5),
                   1.0 + (blend - 0.5) * 2.0)
    fac = fresnel_dielectric(cosi, np.maximum(eta, 1.0001))
    b = np.where(blend < 0.5, blend * 2.0, 0.5 / np.maximum(1.0 - blend, 1e-5) * 0.5)
    facing = np.power(np.maximum(1.0 - cosi, 0.0),
                      np.where(blend < 0.5, 0.5 / np.maximum(blend, 1e-5),
                               2.0 * (1.0 - blend)))
    return {'Fresnel': fac, 'Facing': np.clip(facing, 0.0, 1.0)}


def n_light_path(ev, node):
    c = ev.ctx
    one = np.ones(c.n, np.float32)
    zero = np.zeros(c.n, np.float32)
    cam = one if c.is_camera_ray else zero
    return {'Is Camera Ray': cam, 'Is Shadow Ray': zero,
            'Is Diffuse Ray': one - cam, 'Is Glossy Ray': one - cam,
            'Is Singular Ray': zero, 'Is Reflection Ray': one - cam,
            'Is Transmission Ray': zero, 'Ray Length': c.depth,
            'Ray Depth': np.full(c.n, float(c.ray_depth), np.float32),
            'Diffuse Depth': zero, 'Glossy Depth': zero, 'Transparent Depth': zero,
            'Transmission Depth': zero}


def n_rgb(ev, node):
    return {'Color': coerce(_prop(node, 'value', [0.5, 0.5, 0.5, 1.0]), RGBA, ev.n)}


def n_value(ev, node):
    return {'Value': coerce(_prop(node, 'value', 0.5), VALUE, ev.n)}


def n_tangent(ev, node):
    c = ev.ctx
    t = c.T if c.T is not None else M.orthonormal_basis(c.N)[0]
    return {'Tangent': t}


# ============================================================ texture nodes


def _tex_vector(ev, node, default='generated'):
    c = ev.ctx
    if ev.has_link(node, 'Vector'):
        return ev.input(node, 'Vector', VECTOR)
    if default == 'uv':
        return np.concatenate([c.uv, np.zeros((c.n, 1), np.float32)], 1)
    if default == 'world':
        # R253: the Object Projection node measures the WORLD position
        # when nothing is linked (gpu/emit.tex_vector answers hal_P)
        return c.P
    return c.generated


def _get_image(ev, node):
    key = _prop(node, 'image')
    if key is None:
        return None
    return ev.images.get(key)


def n_tex_image(ev, node):
    c = ev.ctx
    tex = _get_image(ev, node)
    vec = _tex_vector(ev, node, 'uv')
    interp = _prop(node, 'interpolation', 'Linear')
    ext = _prop(node, 'extension', 'REPEAT')
    proj = _prop(node, 'projection', 'FLAT')
    st = c.settings
    filt = {'Closest': 'NEAREST', 'Linear': 'BILINEAR', 'Cubic': 'BILINEAR',
            'Smart': 'BILINEAR'}.get(interp, 'BILINEAR')
    if st is not None and getattr(st, 'tex_filter', None):
        filt = st.tex_filter if st.tex_filter != 'TRILINEAR' or tex is None else 'TRILINEAR'
    wrap = {'REPEAT': 'REPEAT', 'EXTEND': 'EXTEND', 'CLIP': 'CLIP',
            'MIRROR': 'MIRROR'}.get(ext, 'REPEAT')
    if tex is None:
        col = np.zeros((c.n, 4), np.float32)
        col[:, 3] = 1.0
        return {'Color': col, 'Alpha': np.ones(c.n, np.float32)}
    u, v = vec[:, 0], vec[:, 1]
    if proj == 'SPHERE':
        d = M.normalize(vec)
        u, v = env_equirect_uv(d)
    elif proj == 'TUBE':
        u = np.arctan2(vec[:, 1], vec[:, 0]) / (2 * np.pi) + 0.5
        v = vec[:, 2] * 0.5 + 0.5
    elif proj == 'BOX':
        if getattr(c, 'is_volume', False):
            # R226: a volume has no normal to pick a face by -- the
            # three axis projections average into one solid texture
            # from a single tile (the era's trick for a 3D texture
            # out of a 2D image). An unlinked Vector reads the full
            # Generated coordinate here: the flat road's (u, v, 0)
            # would leave two of the three axes reading one row
            if not ev.has_link(node, 'Vector') and c.generated is not None:
                vec = c.generated
            # R251: a volume's solid texture takes the same dials (A12.6)
            from .texture import sample_opts as _sample_opts
            _opts = _sample_opts(st) if st is not None else None
            cols = [tex.sample(vec[:, a], vec[:, b], filt=filt, wrap=wrap,
                               opts=_opts)
                    for a, b in ((1, 2), (0, 2), (0, 1))]
            col = ((cols[0] + cols[1] + cols[2])
                   * np.float32(1.0 / 3.0)).astype(np.float32)
            return {'Color': col, 'Alpha': col[:, 3]}
        u, v = _box_project(vec, c.N)
    # R251 texture pack (0.1 C): the sample-time dials travel as one
    # `opts`; every level road rides the footprint gate `fp` -- the
    # derivatives describe the RAW UV attribute: a linked Vector chain or
    # a non-flat projection resamples through a transform the chain rule
    # was never applied to, so those (and ray hits: no c.duv) keep the top
    # level rather than filtering with the wrong footprint, exactly as the
    # GPU's `secondary` / `footprint` flags make them. With opts=None and
    # the old inputs the dispatch is 1.89.0's.
    from .texture import sample_opts
    lod = None
    opts = sample_opts(st) if st is not None else None
    fp = c.duv is not None and not ev.has_link(node, 'Vector') and proj == 'FLAT'
    bias = float(getattr(st, 'tex_mip_bias', 0.0) or 0.0) if st is not None else 0.0
    an = opts['aniso'] if opts is not None else 1      # rule (3) of sample_opts decides anisotropy
    if filt == 'TRILINEAR' and fp and an > 1:
        col = tex.sample(u, v, filt=filt, wrap=wrap, aniso=an, duv=c.duv,
                         dvv=c.dvv, bias=bias, opts=opts)
        return {'Color': col, 'Alpha': col[:, 3]}
    if fp and opts is not None and opts['lod_source'] == 'TRIANGLE' \
            and getattr(c, 'tri_lod', None) is not None:
        lod = c.tri_lod(tex.width, tex.height, bias)[c.tri]     # C079: one level per polygon (TEX-2)
    elif fp and filt == 'TRILINEAR':
        from .texture import compute_lod
        lod = compute_lod(c.duv, c.dvv, tex.width, tex.height, bias)
    col = tex.sample(u, v, filt=filt, wrap=wrap, lod=lod, bias=bias, opts=opts,
                     duv=c.duv if fp else None, dvv=c.dvv if fp else None,
                     depth=getattr(c, 'depth', None) if fp else None,
                     px=getattr(c, 'spx', None), py=getattr(c, 'spy', None))
    return {'Color': col, 'Alpha': col[:, 3]}


def _box_project(vec, nrm):
    ax = np.abs(nrm)
    dom = np.argmax(ax, axis=1)
    u = np.where(dom == 0, vec[:, 1], np.where(dom == 1, vec[:, 0], vec[:, 0]))
    v = np.where(dom == 0, vec[:, 2], np.where(dom == 1, vec[:, 2], vec[:, 1]))
    return u, v


def n_tex_environment(ev, node):
    c = ev.ctx
    tex = _get_image(ev, node)
    vec = _tex_vector(ev, node)
    if tex is None:
        col = np.zeros((c.n, 4), np.float32)
        col[:, 3] = 1.0
        return {'Color': col}
    d = M.normalize(vec)
    if _prop(node, 'projection', 'EQUIRECTANGULAR') == 'MIRROR_BALL':
        u, v = env_sphere_uv(d)
    else:
        u, v = env_equirect_uv(d)
    interp = _prop(node, 'interpolation', 'Linear')
    filt = 'NEAREST' if interp == 'Closest' else 'BILINEAR'
    return {'Color': tex.sample(u, v, filt=filt, wrap='EXTEND')}


def n_tex_checker(ev, node):
    vec = _tex_vector(ev, node)
    c1 = ev.input(node, 'Color1', RGBA)
    c2 = ev.input(node, 'Color2', RGBA)
    scale = ev.input(node, 'Scale', VALUE)
    p = vec * scale[:, None]
    s = (np.floor(p[:, 0]).astype(np.int64) + np.floor(p[:, 1]).astype(np.int64) +
         np.floor(p[:, 2]).astype(np.int64)) % 2
    fac = (s == 0).astype(np.float32)
    return {'Color': np.where(fac[:, None] > 0.5, c1, c2), 'Fac': fac}


def n_tex_gradient(ev, node):
    vec = _tex_vector(ev, node)
    t = _prop(node, 'gradient_type', 'LINEAR')
    x, y, z = vec[:, 0], vec[:, 1], vec[:, 2]
    if t == 'QUADRATIC':
        f = np.maximum(x, 0.0) ** 2
    elif t == 'EASING':
        r = np.clip(x, 0.0, 1.0)
        f = r * r * (3.0 - 2.0 * r)
    elif t == 'DIAGONAL':
        f = (x + y) * 0.5
    elif t == 'RADIAL':
        f = np.arctan2(y, x) / (2 * np.pi) + 0.5
    elif t in ('QUADRATIC_SPHERE', 'SPHERICAL'):
        r = np.sqrt(np.maximum((vec * vec).sum(1), 0.0))
        f = np.maximum(1.0 - r, 0.0)
        if t == 'QUADRATIC_SPHERE':
            f = f * f
    else:
        f = x
    fac = np.clip(f, 0.0, 1.0).astype(np.float32)
    col = np.stack([fac, fac, fac, np.ones_like(fac)], axis=1)
    return {'Fac': fac, 'Color': col}


def n_tex_noise(ev, node):
    """Noise Texture. `noise_type` selects the fractal, as Blender 4.1+ folded
    the old Musgrave node into this one; ignoring it left every type rendering
    as plain fBm."""
    vec = _tex_vector(ev, node)
    scale = ev.input(node, 'Scale', VALUE)
    detail = ev.input(node, 'Detail', VALUE)
    rough = ev.input(node, 'Roughness', VALUE)
    dist = ev.input(node, 'Distortion', VALUE)
    lac = ev.input(node, 'Lacunarity', VALUE) if any(
        s.get('name') == 'Lacunarity' for s in node.get('inputs', [])) else np.full(
        ev.n, 2.0, np.float32)
    p = vec * scale[:, None]
    f = fractal_noise(p, detail, rough, lac, dist)
    r = fractal_noise(p + 13.7, detail, rough, lac, dist)
    g = fractal_noise(p + 41.3, detail, rough, lac, dist)
    col = np.stack([f, r, g, np.ones_like(f)], axis=1)
    ntype = _prop(node, 'noise_type', 'FBM')
    if ntype != 'FBM':
        off = ev.input(node, 'Offset', VALUE) if any(
            s.get('name') == 'Offset' for s in node.get('inputs', [])) else \
            np.zeros(ev.n, np.float32)
        gain = ev.input(node, 'Gain', VALUE) if any(
            s.get('name') == 'Gain' for s in node.get('inputs', [])) else \
            np.ones(ev.n, np.float32)
        f = _fractal_variant(ntype, p, detail, rough, lac, off, gain)
        if _prop(node, 'normalize', True):
            f = np.clip(f * 0.5 + 0.5, 0.0, 1.0)
        col = np.stack([f, f, f, np.ones_like(f)], axis=1).astype(np.float32)
    return {'Fac': f.astype(np.float32), 'Color': col}


def n_tex_white_noise(ev, node):
    vec = _tex_vector(ev, node)
    v = hash3(vec[:, 0] * 97.3, vec[:, 1] * 57.7, vec[:, 2] * 13.9)
    col = np.stack([v, hash3(v * 3.1, v * 7.7, 1.3), hash3(v * 11.3, 2.7, v * 5.1),
                    np.ones_like(v)], axis=1)
    return {'Value': v, 'Color': col}


def n_tex_wave(ev, node):
    vec = _tex_vector(ev, node)
    scale = ev.input(node, 'Scale', VALUE)
    distortion = ev.input(node, 'Distortion', VALUE)
    detail = ev.input(node, 'Detail', VALUE)
    dscale = ev.input(node, 'Detail Scale', VALUE)
    wt = _prop(node, 'wave_type', 'BANDS')
    prof = _prop(node, 'wave_profile', 'SIN')
    direction = _prop(node, 'bands_direction', 'X')
    p = vec * scale[:, None]
    if wt == 'RINGS':
        n = np.sqrt(np.maximum((p * p).sum(1), 0.0))
    else:
        n = {'X': p[:, 0], 'Y': p[:, 1], 'Z': p[:, 2]}.get(
            direction, p[:, 0] + p[:, 1] + p[:, 2])
        if direction == 'DIAGONAL':
            n = p[:, 0] + p[:, 1] + p[:, 2]
    n = n * 20.0
    n = n + distortion * fractal_noise(p * dscale[:, None], detail, 0.5, 2.0, 0.0) * 20.0
    if prof == 'SAW':
        f = (n / (2 * np.pi)) % 1.0
    elif prof == 'TRI':
        f = np.abs(((n / np.pi) % 2.0) - 1.0)
    else:
        f = 0.5 + 0.5 * np.sin(n - np.pi * 0.5)
    f = np.clip(f, 0.0, 1.0).astype(np.float32)
    return {'Fac': f, 'Color': np.stack([f, f, f, np.ones_like(f)], axis=1)}


def n_tex_voronoi(ev, node):
    vec = _tex_vector(ev, node)
    scale = ev.input(node, 'Scale', VALUE)
    rand = ev.input(node, 'Randomness', VALUE)
    exp = ev.input(node, 'Exponent', VALUE)
    metric = _prop(node, 'distance', 'EUCLIDEAN')
    feature = _prop(node, 'feature', 'F1')
    d, col, pos = voronoi(vec, float(np.mean(scale)) if np.ndim(scale) else scale,
                          float(np.mean(rand)), metric, feature, float(np.mean(exp)))
    d = d.astype(np.float32)
    return {'Distance': d, 'Color': np.concatenate(
        [col, np.ones((col.shape[0], 1), np.float32)], 1), 'Position': pos,
        'Fac': d}


def n_tex_magic(ev, node):
    vec = _tex_vector(ev, node)
    scale = ev.input(node, 'Scale', VALUE)
    distort = ev.input(node, 'Distortion', VALUE)
    depth = int(_prop(node, 'turbulence_depth', 2))
    p = vec * scale[:, None]
    x = np.sin((p[:, 0] + p[:, 1] + p[:, 2]) * 5.0)
    y = np.cos((-p[:, 0] + p[:, 1] - p[:, 2]) * 5.0)
    z = -np.cos((-p[:, 0] - p[:, 1] + p[:, 2]) * 5.0)
    d = distort
    for i in range(max(depth, 1)):
        x2 = np.sin(y * d) * 0.5 + 0.5
        y2 = np.cos(z * d) * 0.5 + 0.5
        z2 = -np.cos(x * d) * 0.5 + 0.5
        x, y, z = x2 * 2 - 1, y2 * 2 - 1, z2 * 2 - 1
        d = d * 0.85 + 0.15
    col = np.stack([0.5 - x * 0.5, 0.5 - y * 0.5, 0.5 - z * 0.5,
                    np.ones_like(x)], axis=1).astype(np.float32)
    return {'Color': col, 'Fac': M.luminance(col[:, :3])}


def n_tex_brick(ev, node):
    vec = _tex_vector(ev, node)
    c1 = ev.input(node, 'Color1', RGBA)
    c2 = ev.input(node, 'Color2', RGBA)
    mortar = ev.input(node, 'Mortar', RGBA)
    scale = ev.input(node, 'Scale', VALUE)
    msize = ev.input(node, 'Mortar Size', VALUE)
    bias = ev.input(node, 'Bias', VALUE)
    bw = ev.input(node, 'Brick Width', VALUE)
    rh = ev.input(node, 'Row Height', VALUE)
    offset = float(_prop(node, 'offset', 0.5))
    freq = int(_prop(node, 'offset_frequency', 2))
    sq_freq = int(_prop(node, 'squash_frequency', 2))
    squash = float(_prop(node, 'squash', 1.0))
    p = vec * scale[:, None]
    row = np.floor(p[:, 1] / np.maximum(rh, 1e-5))
    off = np.where((row % freq) == 0, offset, 0.0)
    sq = np.where((row % sq_freq) == 0, squash, 1.0)
    x = p[:, 0] / np.maximum(bw * sq, 1e-5) + off
    bx = np.floor(x)
    fx = x - bx
    fy = p[:, 1] / np.maximum(rh, 1e-5) - row
    tint = hash3(bx, row, 0.0) + bias
    mm = np.maximum(msize, 0.0)
    in_mortar = (fx < mm) | (fx > 1.0 - mm) | (fy < mm) | (fy > 1.0 - mm)
    base = c1 + (c2 - c1) * np.clip(tint, 0.0, 1.0)[:, None]
    col = np.where(in_mortar[:, None], mortar, base)
    return {'Color': col.astype(np.float32),
            'Fac': in_mortar.astype(np.float32)}


def n_tex_musgrave(ev, node):
    vec = _tex_vector(ev, node)
    scale = ev.input(node, 'Scale', VALUE)
    detail = ev.input(node, 'Detail', VALUE)
    dim = ev.input(node, 'Dimension', VALUE)
    lac = ev.input(node, 'Lacunarity', VALUE)
    p = vec * scale[:, None]
    h = float(np.mean(dim)) if np.ndim(dim) else 1.0
    f = fractal_noise(p, detail, 1.0 / max(h, 0.1), float(np.mean(lac)) or 2.0, 0.0)
    return {'Fac': f, 'Height': f}


def n_tex_ies(ev, node):
    return {'Fac': np.ones(ev.n, np.float32)}


# ============================================================== colour nodes


def _mix_blend(mode, a, b, t):
    """Blender's MixRGB blend modes on (N,4) colours (alpha kept from a)."""
    ac = a[:, :3]
    bc = b[:, :3]
    t3 = t[:, None]
    if mode == 'MIX':
        r = ac + (bc - ac) * t3
    elif mode == 'ADD':
        r = ac + bc * t3
    elif mode == 'MULTIPLY':
        r = ac * (1.0 - t3 + t3 * bc)
    elif mode == 'SUBTRACT':
        r = ac - bc * t3
    elif mode == 'SCREEN':
        r = 1.0 - (1.0 - ac) * (1.0 - t3 * bc)
    elif mode == 'DIVIDE':
        r = ac * (1.0 - t3) + t3 * ac / np.maximum(bc, 1e-6)
    elif mode == 'DIFFERENCE':
        r = ac + (np.abs(ac - bc) - ac) * t3
    elif mode == 'DARKEN':
        r = ac + (np.minimum(ac, bc) - ac) * t3
    elif mode == 'LIGHTEN':
        r = ac + (np.maximum(ac, bc) - ac) * t3
    elif mode == 'OVERLAY':
        lo = 2.0 * ac * bc
        hi = 1.0 - 2.0 * (1.0 - ac) * (1.0 - bc)
        r = ac + (np.where(ac < 0.5, lo, hi) - ac) * t3
    elif mode == 'SOFT_LIGHT':
        scr = 1.0 - (1.0 - ac) * (1.0 - bc)
        r = ac + t3 * ((1.0 - ac) * bc * ac + ac * scr - ac)
    elif mode == 'LINEAR_LIGHT':
        r = ac + t3 * (2.0 * bc - 1.0)
    elif mode == 'DODGE':
        r = ac + (ac / np.maximum(1.0 - bc, 1e-6) - ac) * t3
    elif mode == 'BURN':
        r = ac + ((1.0 - (1.0 - ac) / np.maximum(bc, 1e-6)) - ac) * t3
    elif mode in ('HUE', 'SATURATION', 'COLOR', 'VALUE'):
        ha, sa, va = M.rgb_to_hsv(ac[:, 0], ac[:, 1], ac[:, 2])
        hb, sb, vb = M.rgb_to_hsv(bc[:, 0], bc[:, 1], bc[:, 2])
        if mode == 'HUE':
            h, s, v = hb, sa, va
        elif mode == 'SATURATION':
            h, s, v = ha, sb, va
        elif mode == 'COLOR':
            h, s, v = hb, sb, va
        else:
            h, s, v = ha, sa, vb
        rr, gg, bb = M.hsv_to_rgb(h, s, v)
        mixed = np.stack([rr, gg, bb], axis=1)
        r = ac + (mixed - ac) * t3
    else:
        r = ac + (bc - ac) * t3
    return np.concatenate([r.astype(np.float32), a[:, 3:]], axis=1)


def n_mix_rgb(ev, node):
    fac = np.clip(ev.input(node, 'Fac', VALUE), 0.0, 1.0)
    a = ev.input(node, 1, RGBA)
    b = ev.input(node, 2, RGBA)
    mode = _prop(node, 'blend_type', 'MIX')
    out = _mix_blend(mode, a, b, fac)
    if _prop(node, 'use_clamp', False):
        out = np.clip(out, 0.0, 1.0)
    return {'Color': out}


MIX_IDENT_SUFFIX = {'FLOAT': '_Float', 'VECTOR': '_Vector',
                    'RGBA': '_Color'}


def mix_socket(node, base, dtype):
    """The Mix node's socket NAME to ask for, disambiguated.

    Blender's Mix node carries one A/B/Factor PER data type, all with
    the same display name -- only the identifier ('A_Color') tells them
    apart, and asking for plain 'A' under RGBA silently reads the FLOAT
    socket's default instead of the user's linked colour. Real exports
    carry identifiers; hand-built test graphs may use plain names, so
    those still resolve.
    """
    ident = base + MIX_IDENT_SUFFIX.get(str(dtype), '_Color')
    for s in node.get('inputs', []):
        if s.get('identifier') == ident:
            return ident
    return base


def n_mix(ev, node):
    dtype = _prop(node, 'data_type', 'RGBA')
    mode = _prop(node, 'blend_type', 'MIX')
    clamp_f = _prop(node, 'clamp_factor', True)
    fac = ev.input(node, mix_socket(node, 'Factor', 'FLOAT'), VALUE)
    if clamp_f:
        fac = np.clip(fac, 0.0, 1.0)
    if dtype == 'FLOAT':
        a = ev.input(node, mix_socket(node, 'A', dtype), VALUE)
        b = ev.input(node, mix_socket(node, 'B', dtype), VALUE)
        return {'Result': a + (b - a) * fac}
    if dtype == 'VECTOR':
        a = ev.input(node, mix_socket(node, 'A', dtype), VECTOR)
        b = ev.input(node, mix_socket(node, 'B', dtype), VECTOR)
        return {'Result': a + (b - a) * fac[:, None]}
    a = ev.input(node, mix_socket(node, 'A', dtype), RGBA)
    b = ev.input(node, mix_socket(node, 'B', dtype), RGBA)
    out = _mix_blend(mode, a, b, fac)
    if _prop(node, 'clamp_result', False):
        out = np.clip(out, 0.0, 1.0)
    return {'Result': out}


def n_invert(ev, node):
    fac = ev.input(node, 'Fac', VALUE)[:, None]
    col = ev.input(node, 'Color', RGBA)
    inv = np.concatenate([1.0 - col[:, :3], col[:, 3:]], 1)
    return {'Color': col + (inv - col) * fac}


def n_hue_sat(ev, node):
    h = ev.input(node, 'Hue', VALUE)
    s = ev.input(node, 'Saturation', VALUE)
    v = ev.input(node, 'Value', VALUE)
    fac = ev.input(node, 'Fac', VALUE)[:, None]
    col = ev.input(node, 'Color', RGBA)
    hh, ss, vv = M.rgb_to_hsv(col[:, 0], col[:, 1], col[:, 2])
    hh = (hh + h - 0.5) % 1.0
    ss = np.clip(ss * s, 0.0, 1.0)
    vv = vv * v
    r, g, b = M.hsv_to_rgb(hh, ss, vv)
    out = np.stack([r, g, b], axis=1)
    out = np.concatenate([out, col[:, 3:]], 1).astype(np.float32)
    return {'Color': col + (out - col) * fac}


def n_bright_contrast(ev, node):
    col = ev.input(node, 'Color', RGBA)
    bright = ev.input(node, 'Bright', VALUE)[:, None]
    contrast = ev.input(node, 'Contrast', VALUE)[:, None]
    a = 1.0 + contrast
    b = bright - contrast * 0.5
    rgb = np.maximum(a * col[:, :3] + b, 0.0)
    return {'Color': np.concatenate([rgb, col[:, 3:]], 1).astype(np.float32)}


def n_gamma(ev, node):
    col = ev.input(node, 'Color', RGBA)
    g = ev.input(node, 'Gamma', VALUE)[:, None]
    rgb = np.power(np.maximum(col[:, :3], 0.0), np.maximum(g, 1e-4))
    return {'Color': np.concatenate([rgb, col[:, 3:]], 1).astype(np.float32)}


def n_rgb_curve(ev, node):
    col = ev.input(node, 'Color', RGBA)
    fac = ev.input(node, 'Fac', VALUE)[:, None]
    lut = _prop(node, 'lut')
    if lut is None:
        return {'Color': col}
    lut = np.asarray(lut, np.float32)          # (K,4): combined,R,G,B
    out = np.empty_like(col)
    for ch in range(3):
        v = lut_eval(lut[:, 0], col[:, ch])
        out[:, ch] = lut_eval(lut[:, ch + 1], v)
    out[:, 3] = col[:, 3]
    return {'Color': col + (out - col) * fac}


def n_float_curve(ev, node):
    val = ev.input(node, 'Value', VALUE)
    fac = ev.input(node, 'Factor', VALUE)
    lut = _prop(node, 'lut')
    if lut is None:
        return {'Value': val}
    out = lut_eval(np.asarray(lut, np.float32), val)
    return {'Value': val + (out - val) * fac}


def n_vector_curve(ev, node):
    vec = ev.input(node, 'Vector', VECTOR)
    fac = ev.input(node, 'Fac', VALUE)[:, None]
    lut = _prop(node, 'lut')
    if lut is None:
        return {'Vector': vec}
    lut = np.asarray(lut, np.float32)
    lo = _prop(node, 'range_min', [-1.0, -1.0, -1.0])
    hi = _prop(node, 'range_max', [1.0, 1.0, 1.0])
    out = np.empty_like(vec)
    for ch in range(3):
        t = (vec[:, ch] - lo[ch]) / max(hi[ch] - lo[ch], 1e-6)
        out[:, ch] = lut_eval(lut[:, ch], np.clip(t, 0, 1))
    return {'Vector': vec + (out - vec) * fac}


def n_val_to_rgb(ev, node):
    fac = ev.input(node, 'Fac', VALUE)
    lut = _prop(node, 'lut')
    if lut is None:
        c = np.stack([fac, fac, fac, np.ones_like(fac)], axis=1)
        return {'Color': c, 'Alpha': np.ones_like(fac)}
    col = lut_eval(np.asarray(lut, np.float32), fac)
    return {'Color': col.astype(np.float32), 'Alpha': col[:, 3].astype(np.float32)}


def n_rgb_to_bw(ev, node):
    col = ev.input(node, 'Color', RGBA)
    return {'Val': M.luminance(col[:, :3])}


def n_hair_info(ev, node):
    """R208: hair strands are real geometry here -- camera-facing ribbons
    (or fur shells) whose colour layer carries the strand data by one
    convention: r = intercept, g = per-strand random, b = length,
    a = thickness. The exporter marks a hair material's graph with
    'strand': True; on any other material this node reports open air
    (Is Strand 0, everything else neutral), exactly as Blender does on
    non-hair geometry."""
    c = ev.ctx
    n = c.n
    # R212: under a lean context (punch-through alpha pass) c.N may be
    # absent; Tangent Normal then simply is not offered -- consuming a
    # missing output is an error, computing past it is not
    if not (ev.graph or {}).get('strand'):
        z = np.zeros(n, np.float32)
        out = {'Is Strand': z, 'Intercept': z,
               'Length': z, 'Thickness': z,
               'Random': z}
        if c.N is not None:
            out['Tangent Normal'] = to_color(c.N, n)
        return out
    col = to_color(c.vcol, n)
    out = {'Is Strand': np.ones(n, np.float32),
           'Intercept': col[:, 0].astype(np.float32),
           'Length': col[:, 2].astype(np.float32),
           'Thickness': col[:, 3].astype(np.float32),
           'Random': col[:, 1].astype(np.float32)}
    if c.N is not None:
        out['Tangent Normal'] = to_color(c.N, n)
    return out


def n_blackbody(ev, node):
    t = ev.input(node, 'Temperature', VALUE)
    rgb = blackbody(t)
    return {'Color': np.concatenate([rgb, np.ones((ev.n, 1), np.float32)], 1)}


def n_wavelength(ev, node):
    w = ev.input(node, 'Wavelength', VALUE)
    rgb = wavelength_to_rgb(w)
    return {'Color': np.concatenate([rgb, np.ones((ev.n, 1), np.float32)], 1)}


# ============================================================== vector nodes


def n_mapping(ev, node):
    vec = ev.input(node, 'Vector', VECTOR)
    loc = ev.input(node, 'Location', VECTOR)
    rot = ev.input(node, 'Rotation', VECTOR)
    scl = ev.input(node, 'Scale', VECTOR)
    mode = _prop(node, 'vector_type', 'POINT')
    if mode == 'TEXTURE':
        v = vec - loc
        v = _rotate_xyz(v, -rot)
        v = v / np.where(np.abs(scl) < 1e-8, 1e-8, scl)
        return {'Vector': v.astype(np.float32)}
    v = vec * scl
    v = _rotate_xyz(v, rot)
    if mode == 'POINT':
        v = v + loc
    if mode == 'NORMAL':
        v = M.normalize(v)
    return {'Vector': v.astype(np.float32)}


def _rotate_xyz(v, rot):
    x, y, z = rot[:, 0], rot[:, 1], rot[:, 2]
    cx, sx = np.cos(x), np.sin(x)
    cy, sy = np.cos(y), np.sin(y)
    cz, sz = np.cos(z), np.sin(z)
    px, py, pz = v[:, 0], v[:, 1], v[:, 2]
    y1 = py * cx - pz * sx
    z1 = py * sx + pz * cx
    x2 = px * cy + z1 * sy
    z2 = -px * sy + z1 * cy
    x3 = x2 * cz - y1 * sz
    y3 = x2 * sz + y1 * cz
    return np.stack([x3, y3, z2], axis=1)


def n_vector_math(ev, node):
    op = _prop(node, 'operation', 'ADD')
    a = ev.input(node, 0, VECTOR)
    b = ev.input(node, 1, VECTOR)
    c = ev.input(node, 2, VECTOR)
    s = ev.input(node, 'Scale', VALUE) if any(
        x.get('name') == 'Scale' for x in node.get('inputs', [])) else None
    out_v = None
    out_f = None
    if op == 'ADD':
        out_v = a + b
    elif op == 'SUBTRACT':
        out_v = a - b
    elif op == 'MULTIPLY':
        out_v = a * b
    elif op == 'DIVIDE':
        out_v = a / np.where(np.abs(b) < 1e-8, 1e-8, b)
    elif op == 'CROSS_PRODUCT':
        out_v = np.cross(a, b)
    elif op == 'PROJECT':
        d = M.dot(b, b)
        out_v = b * (M.dot(a, b) / np.maximum(d, 1e-8))[:, None]
    elif op == 'REFLECT':
        out_v = M.reflect(a, M.normalize(b))
    elif op == 'REFRACT':
        out_v = M.refract(M.normalize(a), M.normalize(b), s if s is not None else 1.0)
    elif op == 'FACEFORWARD':
        out_v = np.where(M.dot(c, b, keepdims=True) < 0, a, -a)
    elif op == 'DOT_PRODUCT':
        out_f = M.dot(a, b)
    elif op == 'DISTANCE':
        out_f = M.length(a - b)
    elif op == 'LENGTH':
        out_f = M.length(a)
    elif op == 'SCALE':
        out_v = a * (s if s is not None else np.ones(ev.n, np.float32))[:, None]
    elif op == 'NORMALIZE':
        out_v = M.normalize(a)
    elif op == 'ABSOLUTE':
        out_v = np.abs(a)
    elif op == 'MINIMUM':
        out_v = np.minimum(a, b)
    elif op == 'MAXIMUM':
        out_v = np.maximum(a, b)
    elif op == 'FLOOR':
        out_v = np.floor(a)
    elif op == 'CEIL':
        out_v = np.ceil(a)
    elif op == 'FRACTION':
        out_v = a - np.floor(a)
    elif op == 'MODULO':
        out_v = np.mod(a, np.where(np.abs(b) < 1e-8, 1e-8, b))
    elif op == 'WRAP':
        rng = b - c
        out_v = np.where(np.abs(rng) < 1e-8, c, c + np.mod(a - c, rng))
    elif op == 'SNAP':
        out_v = np.floor(a / np.where(np.abs(b) < 1e-8, 1e-8, b)) * b
    elif op == 'SINE':
        out_v = np.sin(a)
    elif op == 'COSINE':
        out_v = np.cos(a)
    elif op == 'TANGENT':
        out_v = np.tan(a)
    else:
        out_v = a
    res = {}
    if out_v is not None:
        res['Vector'] = out_v.astype(np.float32)
        res['Value'] = M.length(out_v).astype(np.float32)
    if out_f is not None:
        res['Value'] = out_f.astype(np.float32)
        res['Vector'] = np.zeros((ev.n, 3), np.float32)
    return res


def n_vector_rotate(ev, node):
    vec = ev.input(node, 'Vector', VECTOR)
    center = ev.input(node, 'Center', VECTOR)
    axis = ev.input(node, 'Axis', VECTOR)
    angle = ev.input(node, 'Angle', VALUE)
    rot = ev.input(node, 'Rotation', VECTOR)
    mode = _prop(node, 'rotation_type', 'AXIS_ANGLE')
    inv = _prop(node, 'invert', False)
    p = vec - center
    if mode == 'EULER_XYZ':
        out = _rotate_xyz(p, -rot if inv else rot)
    else:
        if mode == 'X_AXIS':
            ax = np.tile(np.array([[1.0, 0, 0]], np.float32), (ev.n, 1))
        elif mode == 'Y_AXIS':
            ax = np.tile(np.array([[0, 1.0, 0]], np.float32), (ev.n, 1))
        elif mode == 'Z_AXIS':
            ax = np.tile(np.array([[0, 0, 1.0]], np.float32), (ev.n, 1))
        else:
            ax = M.normalize(axis)
        a = -angle if inv else angle
        ca = np.cos(a)[:, None]
        sa = np.sin(a)[:, None]
        out = p * ca + np.cross(ax, p) * sa + ax * M.dot(ax, p)[:, None] * (1.0 - ca)
    return {'Vector': (out + center).astype(np.float32)}


def n_normal(ev, node):
    d = coerce(_prop(node, 'direction', [0.0, 0.0, 1.0]), VECTOR, ev.n)
    v = ev.input(node, 'Normal', VECTOR)
    return {'Normal': d, 'Dot': M.dot(M.normalize(v), M.normalize(d))}


# ------------------------------------------------ colour-space ramp helpers

def _rgb_to_oklab(rgb):
    """Linear sRGB -> OKLab (Ottosson 2020), vectorised."""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l = np.cbrt(np.maximum(l, 0.0))
    m = np.cbrt(np.maximum(m, 0.0))
    s = np.cbrt(np.maximum(s, 0.0))
    return np.stack([
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s], axis=1)


def _oklab_to_rgb(lab):
    L, A, B = lab[:, 0], lab[:, 1], lab[:, 2]
    l = L + 0.3963377774 * A + 0.2158037573 * B
    m = L - 0.1055613458 * A - 0.0638541728 * B
    s = L - 0.0894841775 * A - 1.2914855480 * B
    l, m, s = l * l * l, m * m * m, s * s * s
    return np.stack([
        +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s], axis=1)


def _rgb_to_hsv_np(rgb):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-12
    rc = np.where(nz, (mx - r) / np.where(nz, d, 1.0), 0.0)
    gc = np.where(nz, (mx - g) / np.where(nz, d, 1.0), 0.0)
    bc = np.where(nz, (mx - b) / np.where(nz, d, 1.0), 0.0)
    h = np.where(mx == r, bc - gc, h)
    h = np.where(mx == g, 2.0 + rc - bc, h)
    h = np.where((mx == b) & (mx != r) & (mx != g), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    s = np.where(mx > 1e-12, d / np.where(mx > 1e-12, mx, 1.0), 0.0)
    return np.stack([h, s, mx], axis=1)


def _hsv_to_rgb_np(hsv):
    h, s, v = hsv[:, 0] % 1.0, hsv[:, 1], hsv[:, 2]
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i = i.astype(np.int64) % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=1)


def _ramp_blend(a_rgb, b_rgb, t, space):
    """Blend two (N,3) colours by (N,) t in the named space."""
    t3 = t[:, None]
    if space == 'OKLAB':
        return _oklab_to_rgb(_rgb_to_oklab(a_rgb) +
                             (_rgb_to_oklab(b_rgb) -
                              _rgb_to_oklab(a_rgb)) * t3)
    if space == 'OKLCH':
        la = _rgb_to_oklab(a_rgb)
        lb = _rgb_to_oklab(b_rgb)
        ca = np.sqrt(la[:, 1] ** 2 + la[:, 2] ** 2)
        cb = np.sqrt(lb[:, 1] ** 2 + lb[:, 2] ** 2)
        ha = np.arctan2(la[:, 2], la[:, 1])
        hb = np.arctan2(lb[:, 2], lb[:, 1])
        dh = hb - ha
        dh = dh - np.round(dh / (2 * np.pi)) * 2 * np.pi   # short way round
        L = la[:, 0] + (lb[:, 0] - la[:, 0]) * t
        C = ca + (cb - ca) * t
        H = ha + dh * t
        return _oklab_to_rgb(np.stack([L, C * np.cos(H), C * np.sin(H)],
                                      axis=1))
    if space == 'HSV':
        ha = _rgb_to_hsv_np(a_rgb)
        hb = _rgb_to_hsv_np(b_rgb)
        dh = hb[:, 0] - ha[:, 0]
        dh = dh - np.round(dh)                             # short way round
        out = ha + (hb - ha) * t3
        out[:, 0] = (ha[:, 0] + dh * t) % 1.0
        return _hsv_to_rgb_np(out)
    return a_rgb + (b_rgb - a_rgb) * t3


def n_halcyon_ramp(ev, node):
    fac = np.clip(ev.input(node, 'Fac', VALUE), 0.0, 1.0)
    n_stops = int(np.clip(_prop(node, 'stops', 2), 2, 6))
    pos_raw = _prop(node, 'positions',
                    (0.0, 1.0, 0.5, 0.5, 0.5, 0.5))
    space = str(_prop(node, 'space', 'OKLAB'))
    ease = str(_prop(node, 'easing', 'LINEAR'))
    stops = []
    for i in range(n_stops):
        col = ev.input(node, f'Color {i + 1}', RGBA)
        stops.append((float(pos_raw[i]), col))
    stops.sort(key=lambda s: s[0])
    out = stops[0][1][:, :3].copy()
    alpha = stops[0][1][:, 3].copy()
    for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
        span = max(p1 - p0, 1e-6)
        t = np.clip((fac - p0) / span, 0.0, 1.0)
        if ease == 'SMOOTH':
            t = t * t * (3.0 - 2.0 * t)
        elif ease == 'CONSTANT':
            t = np.where(t >= 1.0, 1.0, 0.0)
        seg = fac >= p0
        blend = _ramp_blend(c0[:, :3], c1[:, :3], t, space)
        out = np.where(seg[:, None], blend, out)
        alpha = np.where(seg, c0[:, 3] + (c1[:, 3] - c0[:, 3]) * t, alpha)
    col = np.concatenate([out, alpha[:, None]], axis=1).astype(np.float32)
    return {'Color': col, 'Alpha': alpha.astype(np.float32)}


#: blur tap tables: (dx, dy, weight) rings, deterministic and shared with
#: any future GPU twin. Weights normalised at build
def _blur_taps(kind):
    if kind == 'FAST':
        pts = [(0, 0, 2.0), (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0),
               (0, -1, 1.0)]
    elif kind == 'FINE':
        pts = [(0, 0, 2.0)]
        for k in range(8):
            a = 2.0 * np.pi * k / 8.0
            pts.append((np.cos(a), np.sin(a), 1.0))
            pts.append((0.55 * np.cos(a + 0.3927),
                        0.55 * np.sin(a + 0.3927), 1.2))
    else:
        pts = [(0, 0, 2.0)]
        for k in range(8):
            a = 2.0 * np.pi * k / 8.0
            pts.append((np.cos(a), np.sin(a), 1.0))
    arr = np.asarray(pts, np.float64)
    arr[:, 2] /= arr[:, 2].sum()
    return arr.astype(np.float32)


def n_halcyon_blur(ev, node):
    """Average the linked chain over shifted evaluation points.

    Each tap re-evaluates the upstream subtree with the context's texture
    spaces (generated, uv, object, world position) shifted in the surface
    plane -- true blur of whatever is connected. CPU-only by design; the
    GPU plan refuses it by name and the material shades here.
    """
    if not ev.has_link(node, 'Color'):
        return {'Color': ev.input(node, 'Color', RGBA)}
    size = ev.input(node, 'Size', VALUE)
    taps = _blur_taps(str(_prop(node, 'taps', 'MEDIUM')))
    link = None
    for s in node.get('inputs', ()):
        if s.get('name') == 'Color':
            link = s.get('link')
    c = ev.ctx
    from ..core import mathx as M
    t_axis, b_axis = M.orthonormal_basis(M.normalize(c.N))
    acc = np.zeros((ev.n, 4), np.float32)
    for dx, dy, wgt in taps:
        if dx == 0.0 and dy == 0.0:
            sub_ctx = c
        else:
            sub_ctx = _shifted_ctx(c, t_axis, b_axis,
                                   size * np.float32(dx),
                                   size * np.float32(dy))
        sub = GraphEvaluator({'output': None, 'nodes': ev.nodes}, sub_ctx,
                             ev.images, ev.programs)
        v = sub.eval_output(link[0], link[1])
        acc += coerce(v, RGBA, ev.n) * np.float32(wgt)
    return {'Color': acc.astype(np.float32)}


def _shifted_ctx(c, t_axis, b_axis, du, dv):
    """A shallow context copy with every texture space shifted in-plane."""
    import copy
    sub = copy.copy(c)
    d3 = t_axis * du[:, None] + b_axis * dv[:, None]
    sub.P = c.P + d3
    sub.generated = c.generated + d3
    sub.uv = c.uv + np.stack([du, dv], axis=1)
    sub.uv2 = c.uv2 + np.stack([du, dv], axis=1)
    return sub


#: what joins the steps of a group-internal node's path into its graph id.
#: The exporter writes the ids (export.node_id, which also escapes a
#: name's own separators) and re-exports this very constant as
#: export.ID_SEP; it lives here because the core cannot import the
#: exporter (which imports bpy) and has one id of its own to write: a
#: node it synthesizes INSIDE a group's tree (desugar_master_bump)
ID_SEP = '/'

#: the master nodes whose Bump Height socket is sugar for a Bump node
BUMP_SUGAR_NODES = ('HALCYON_ShaderNode', 'HALCYON_BIMaterialNode',
                    'HALCYON_MaxStandardNode', 'HALCYON_MaxRaytraceNode',
                    # R252: the Console node's Bump Map / Bumpiness
                    # (RenderWare's RpMatFX bump) ride the same desugar
                    'HALCYON_ConsoleShaderNode')


def synth_bump_id(nid, path=''):
    """The id of the Bump node synthesized for the master `nid`, a node
    of the tree whose ids sit behind `path` ('' for the material's own
    tree, the group node's id plus ID_SEP for a group's).

    '__bump_' goes ahead of the master's own STEP, behind the tree's
    path: '__bump_Halcyon' in the material's tree (the id it always had),
    'Group/__bump_Halcyon' inside the group node 'Group',
    'Outer/Inner/__bump_Halcyon' two levels down. That is the id the
    exporter would give a node named '__bump_Halcyon' of that same tree,
    so it reads as a path like every other id (export.node_id) and can
    only ever equal the id of a node of ITS OWN tree -- which the rewrite
    looks for before it writes. '__bump_' ahead of the whole id would
    spell a node of some other tree ('__bump_Group/Halcyon': a 'Halcyon'
    inside a group node named '__bump_Group'), where no look at this tree
    could see the clash. A hand-built tree whose ids do not carry the
    path gets it all the same, so its node cannot take the id of the
    material's own.
    """
    step = str(nid)
    if path and step.startswith(path):
        step = step[len(path):]
    return f'{path}__bump_{step}'


def desugar_master_bump(graph, _path=''):
    """Bump Height on the master shader becomes a REAL Bump node, in place.

    The socket is sugar: a linked greyscale height cannot honestly grow a
    second bump implementation on each device, so it is rewritten -- once,
    idempotently -- into the ShaderNodeBump both backends already prove:
    Height takes the link, Strength takes the master's Bump Strength,
    the master's own Normal chain (if any) threads through underneath,
    and the master's Normal input then points at the synthesized node.
    Called at the top of every render, so the CPU evaluator, the GPU
    plan and the emitter all see the SAME desugared tree.

    R253 (review): EVERY tree of the graph, to any depth. The rewrite
    walked `graph['nodes']`, the material's own tree, and nothing else
    reads the socket: a master INSIDE a node group drew with no bump at
    all, its linked height read by nothing. A group node carries its tree
    under 'group' and each is rewritten where it stands: the synthesized
    node goes into the tree its master is in -- the tree that holds the
    nodes its links name, and the one the group's evaluator shades
    (`group_evaluator`) -- under that tree's path (`synth_bump_id`). The
    exporter serializes a group's tree once per group NODE, so two
    instances of one group are two trees with two paths, and each gets
    its own Bump: the id the Bump pre-pass files its field under
    (`bump_heights` finds the node like any other Bump of that tree).

    Idempotent as it was: the rewrite consumes the Bump Height link, so
    a second pass finds nothing to do, in a group's tree as in the
    material's -- and so does a second walk of ONE tree dict that a
    hand-built graph hands to two group nodes.
    """
    if not graph:
        return graph
    nodes = graph.get('nodes')
    if not nodes:
        return graph
    for nid in list(nodes.keys()):
        nd = nodes[nid]
        idn = nd.get('bl_idname')
        if idn == 'ShaderNodeGroup':
            # the exporter's own rule (serialize_tree): a group's tree
            # sits behind the id of its group node
            desugar_master_bump(nd.get('group'), f'{nid}{ID_SEP}')
            continue
        if idn not in BUMP_SUGAR_NODES:
            continue
        ins = nd.get('inputs') or []

        def _find(label):
            return next((s for s in ins if s.get('name') == label
                         or s.get('identifier') == label), None)
        bh = _find('Bump Height')
        if bh is None or not bh.get('link'):
            continue
        synth = synth_bump_id(nid, _path)
        if synth in nodes:              # already there: never written over
            continue
        bs = _find('Bump Strength')
        nrm = _find('Normal')
        if idn in ('HALCYON_MaxStandardNode', 'HALCYON_MaxRaytraceNode'):
            # R243: Max's Bump Amount spinner (30 = Halcyon's 1) is the
            # strength -- a node property, so a constant
            strength = {'name': 'Strength', 'type': 'VALUE',
                        'default': float(nd.get('props', {}).get('bump_amount', 30)) / 30.0,
                        'link': None}
        else:
            strength = {'name': 'Strength', 'type': 'VALUE',
                        'default': (bs or {}).get('default', 1.0),
                        'link': (bs or {}).get('link')}
        nodes[synth] = {
            'id': synth, 'bl_idname': 'ShaderNodeBump', 'props': {},
            'inputs': [
                strength,
                {'name': 'Distance', 'type': 'VALUE', 'default': 1.0,
                 'link': None},
                {'name': 'Height', 'type': 'VALUE', 'default': 0.5,
                 'link': list(bh['link'])},
                {'name': 'Normal', 'type': 'VECTOR', 'default': [0, 0, 0],
                 'link': list(nrm['link']) if nrm and nrm.get('link')
                 else None},
            ],
            'outputs': [{'name': 'Normal', 'type': 'VECTOR'}],
        }
        if nrm is None:
            nrm = {'name': 'Normal', 'type': 'VECTOR', 'default': [0, 0, 0],
                   'link': None}
            ins.append(nrm)
        nrm['link'] = [synth, 0]
        bh['link'] = None            # consumed; nothing reads it downstream
    return graph


def n_bump(ev, node):
    c = ev.ctx
    strength = ev.input(node, 'Strength', VALUE)
    dist = ev.input(node, 'Distance', VALUE)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else c.N
    if c.px is None or c.width <= 0:
        return {'Normal': nrm}
    field = _bump_field_for(c, node)
    if field is not None:
        # a whole-material gradient pre-pass exists (built when this
        # material is too covered for one shading batch): gather from it,
        # so a chunk boundary can never cut the waves. The height chain
        # is not re-evaluated here -- the field already ran it.
        gx, gy = field
        dhdx, dhdy = gx[c.py, c.px], gy[c.py, c.px]
    else:
        height = ev.input(node, 'Height', VALUE)
        dhdx, dhdy = _screen_grad(c, height)
    t, b = M.orthonormal_basis(M.normalize(nrm))
    scale = (strength * dist)[:, None]
    invert = -1.0 if _prop(node, 'invert', False) else 1.0
    out = M.normalize(M.normalize(nrm) - invert * scale *
                      (t * dhdx[:, None] + b * dhdy[:, None]) * 20.0)
    return {'Normal': out.astype(np.float32)}


def _bump_field_for(c, node):
    """The whole-material gradient grids for this node, if pre-passed.

    Fields are keyed by (material index, node id); the batch is
    single-material wherever `c.px` is real, so the batch's first
    triangle names the material. The id is the node's PATH
    (export.node_id), so a Bump inside a node group -- at any depth, in
    any instance of the group -- finds the field `bump_heights` filed
    for that very node.
    """
    fields = getattr(c, 'bump_fields', None)
    tri = getattr(c, 'tri', None)
    if not fields or tri is None or np.size(tri) == 0:
        return None
    mesh = getattr(getattr(c, 'scene', None), 'mesh', None)
    mat_index = getattr(mesh, 'mat_index', None) if mesh is not None \
        else None
    mi = int(mat_index[tri[0]]) if mat_index is not None else 0
    return fields.get((mi, node.get('id')))


def has_bump(graph):
    """Whether any tree of the graph holds a Bump node: the material's
    own, or a node group's at any depth."""
    for node in ((graph or {}).get('nodes') or {}).values():
        idn = node.get('bl_idname')
        if idn == 'ShaderNodeBump' or (idn == 'ShaderNodeGroup'
                                       and has_bump(node.get('group'))):
            return True
    return False


def _feeders(nodes, root, socket=None):
    """The ids of the nodes of ONE tree that the node `root` is fed from,
    through any chain of links: what `root`'s inputs name (its input
    `socket` alone, when one is given), then what every input of those
    names, and so on."""
    todo = [s['link'][0] for s in (nodes.get(root) or {}).get('inputs') or ()
            if s.get('link') and (socket is None or socket in (
                s.get('name'), s.get('identifier')))]
    fed = set()
    while todo:
        nid = todo.pop()
        if nid in fed or nid not in nodes:
            continue
        fed.add(nid)
        todo.extend(s['link'][0] for s in nodes[nid].get('inputs') or ()
                    if s.get('link'))
    return fed


def first_in_trees(graph, pick, _output='output', _socket='Surface'):
    """What `pick(node)` answers for the first node of a material that
    answers anything but None; None when no node does.

    The questions asked of a graph WITHOUT evaluating it -- which master
    names the shading model, and with it the shading rate, the wire
    carve and a machine's combine (`core/render.material_model`,
    `material_wire_size`, `core/console.console_node`) -- were asked of
    `graph['nodes']`, the material's own tree. A master INSIDE a node
    group answered none of them: a Gouraud master shaded per pixel, a
    Flat one too, a Wireframe one drew a flat fill with no edges. The
    evaluator had no such blind spot (`n_group` shades the group's
    tree), so the closure named one model and the rate was chosen for
    another.

    The order is the one every existing file was answered in, and then
    one step further. A tree's own nodes are asked first, in node order,
    wired or not: that is the old question and its old answer. Only a
    tree in which NONE answers asks its node groups -- those its output
    is fed from (the Material Output's Surface; any socket of a group's
    Group Output), in node order, each group's tree asked this same way,
    to any depth. A group nothing wires to the surface is never asked:
    nothing asked groups before, and a group left over beside a
    Principled material must not start shading it per face or carving
    it into wires.

    One answer is no longer the old one: a node the tree itself DROPS is
    not asked (dropped_nodes: wired to the output through nothing but
    the side of a blend whose amount is held at the end that drops it --
    Mix Shader at Fac 1 of a Gouraud Halcyon Shader and a Diffuse BSDF).
    The evaluator hands such a master on as a lobe nothing shades, so
    the closure names the model of the side the blend KEEPS; asked here
    it still named the rate, the wire carve and the combine, and the
    Diffuse BSDF was lit at the vertex rate, or carved into wires, or
    drawn through a console's combine. A node group on a dropped side
    goes with it. A node that is not wired at all answers as it always
    did.
    """
    nodes = (graph or {}).get('nodes') or {}
    gone = dropped_nodes(nodes, (graph or {}).get(_output), _socket)
    groups = []
    for nid, node in nodes.items():
        if nid in gone:
            continue
        got = pick(node)
        if got is not None:
            return got
        if node.get('bl_idname') == 'ShaderNodeGroup' and node.get('group'):
            groups.append(nid)
    if groups:
        fed = _feeders(nodes, graph.get(_output), _socket)
        for nid in groups:
            if nid in fed:
                got = first_in_trees(nodes[nid]['group'], pick,
                                     'group_output', None)
                if got is not None:
                    return got
    return None


class _BumpTree:
    """One tree of a material as the Bump dependency walk reads it: its
    nodes and, below the material's own tree, the group node that holds
    it (`holder`) in the tree above (`parent`). One per group node, so
    two instances of a group are two trees, as they are two bindings."""

    __slots__ = ('nodes', 'output', 'parent', 'holder', '_subs')

    def __init__(self, graph, parent=None, holder=None):
        graph = graph or {}
        self.nodes = graph.get('nodes') or {}
        self.output = graph.get('group_output')
        self.parent, self.holder = parent, holder
        self._subs = {}

    def sub(self, node):
        tree = self._subs.get(id(node))
        if tree is None:
            tree = self._subs[id(node)] = _BumpTree(node.get('group'),
                                                    self, node)
        return tree


def _is_height(sock):
    return 'Height' in (sock.get('name'), sock.get('identifier'))


def _bump_feeders(tree, link):
    """The ids of the Bump nodes the output `link` ([node id, output
    index]) of `tree` can take its value from.

    A node reads every input it has, so the walk follows every link --
    with the evaluator's own three exceptions, each the reading of the
    code that evaluates it. A group node's output is its inner Group
    Output's socket of that name (`n_group` files them by name and
    `eval_output` asks by name, identifier, alias). A Group Input's
    output is the holding group node's input of that name, else of that
    position (`n_group_input`); in the material's own tree it reads
    nothing. And a Bump node met on the way is a feeder whose HEIGHT is
    not followed: by the time it is asked it gathers from its field
    (`n_bump`), and what its own height takes is its own level's
    business -- its Strength, Distance and Normal are read as ever.
    The group boundary is taken socket by socket because the usual
    stack of bump groups hands the NORMAL down (group after group, each
    bending the last one's): by node, every group of such a stack would
    seem to feed the next one's height, and each would cost a pass.
    """
    found, seen = set(), set()
    todo = [(tree, link[0], link[1])]
    while todo:
        tree, nid, oi = todo.pop()
        node = tree.nodes.get(nid)
        if node is None:
            continue
        idn = node.get('bl_idname')
        inner = idn == 'ShaderNodeGroup' and bool(node.get('group'))
        by_socket = inner or idn == 'NodeGroupInput'
        key = (id(tree), nid, oi if by_socket else None)
        if key in seen:
            continue
        seen.add(key)
        outs = node.get('outputs') or []
        out = outs[oi] if isinstance(oi, int) and 0 <= oi < len(outs) \
            else None
        if inner:
            sub = tree.sub(node)
            onode = sub.nodes.get(sub.output) or {}
            names = set() if out is None else \
                {out.get('name'), out.get('identifier'),
                 _OUTPUT_ALIASES.get(out.get('name'))} - {None}
            tree, socks = sub, [s for s in onode.get('inputs') or ()
                                if s.get('name') in names]
        elif idn == 'NodeGroupInput':
            ins = (tree.holder or {}).get('inputs') or []
            socks = [] if out is None else \
                [s for s in ins if s.get('name') == out.get('name')] \
                or ins[oi:oi + 1]
            tree = tree.parent
        else:
            bump = idn == 'ShaderNodeBump'
            if bump:
                found.add(node.get('id'))
            socks = [s for s in node.get('inputs') or ()
                     if not (bump and _is_height(s))]
        for s in socks:
            lk = s.get('link')
            if lk and tree is not None:
                todo.append((tree, lk[0], lk[1]))
    return found


def bump_levels(graph):
    """The graph's Bump nodes in the order their fields have to be built:
    a list of id lists, [] for a graph without a Bump. The first holds
    every Bump whose height chain reads no other Bump; each later one
    the Bumps whose height reads only Bumps of the lists before it.

    R253 (review): the pre-pass evaluated every height chain in ONE
    pass, before any of the material's fields existed. A Bump whose
    Height is fed by another Bump's normal therefore had that upstream
    Bump differencing the PRE-PASS chunk it was evaluated in (no field:
    `n_bump` falls back to `_screen_grad`), and the upstream normal --
    hence the downstream height, hence its gradients -- was cut at
    every pre-pass chunk boundary: the very seam the pre-pass removes,
    one level down (0.84 off on three rows of the 320x240 probe). The
    fields are built level by level instead, each level's heights
    evaluated with the fields of the levels before it in reach.

    The walk is `bump_heights`' own -- a tree's nodes, then its groups',
    an id counted once -- so the two can never disagree about which
    node an id names. What feeds a height is read from the links
    (`_bump_feeders`): never less than the evaluator reads, so a field
    can only be built a level LATER than it strictly had to be, never
    before something it needs. A material whose Bumps do not feed each
    other's height is ONE level, and its pre-pass is the single pass it
    always was. The number of levels is also how many pixels past a
    shaded pixel its Bumps read (a level-0 gradient reads the +x / +y
    neighbour's height; each level above it reads one neighbour further),
    which is what a band's or a region's context has to cover.
    """
    order, feeds = [], {}

    def walk(tree):
        groups = []
        for node in tree.nodes.values():
            idn = node.get('bl_idname')
            if idn == 'ShaderNodeBump':
                nid = node.get('id')
                if nid not in feeds:
                    order.append(nid)
                    link = next((s.get('link') for s in
                                 node.get('inputs') or ()
                                 if _is_height(s)), None)
                    feeds[nid] = _bump_feeders(tree, link) if link \
                        else set()
            elif idn == 'ShaderNodeGroup' and node.get('group'):
                groups.append(node)
        for node in groups:
            walk(tree.sub(node))

    walk(_BumpTree(graph))
    if not order:
        return []
    level = {}
    todo = order
    while todo:
        rest = []
        for nid in todo:
            need = [d for d in feeds[nid] if d != nid and d in feeds]
            if all(d in level for d in need):
                level[nid] = 1 + max((level[d] for d in need), default=-1)
            else:
                rest.append(nid)
        if len(rest) == len(todo):
            # a loop of heights: no tree Blender exports has one (its
            # links are acyclic), so this is a hand-built graph's --
            # cut where it stands rather than never return
            for nid in rest:
                level[nid] = 1 + max((level[d] for d in feeds[nid]
                                      if d in level), default=-1)
            break
        todo = rest
    return [[nid for nid in order if level[nid] == k]
            for k in range(max(level.values()) + 1)]


def bump_heights(ev, only=None, _seen=None):
    """(node id, heights) for every Bump node below the evaluator: its
    own tree's, then each node group's, to any depth. Given `only` (a
    set of ids: one level of `bump_levels`), for those Bumps alone --
    the walk and its order are the same, the others are passed over
    unevaluated.

    The Bump pre-pass (`core/render._bump_height_fields`, and the layered
    road's per-rank twin) walked the material's own tree only, so a Bump
    INSIDE a node group had no whole-material field and differenced its
    own shading batch -- its gradients cut at every batch boundary once
    the material outgrew one batch, the very seam the pre-pass exists to
    remove. A group-internal height chain is evaluated here in the
    group's context: `group_evaluator`, the binding `n_group` shades
    with, taken step by step down the path. The id each height is handed
    out under is the node's own -- its path (export.node_id), which is
    what `_bump_field_for` looks up, and what keeps two instances of one
    group (two bindings, two heights) apart.

    One evaluator per tree and per call: every Bump of a tree shares its
    cache, as they do in the shading pass. An id is handed out once, a
    tree's own nodes before its groups': ids are unique in every
    exported graph, and in a hand-built one that repeats an id the
    material's own node keeps the field, as it always did.
    """
    seen = set() if _seen is None else _seen
    groups = []
    for node in ev.nodes.values():
        idn = node.get('bl_idname')
        if idn == 'ShaderNodeBump':
            nid = node.get('id')
            if nid not in seen:
                seen.add(nid)
                if only is None or nid in only:
                    yield nid, np.asarray(ev.input(node, 'Height', VALUE),
                                          np.float32).reshape(-1)
        elif idn == 'ShaderNodeGroup':
            groups.append(node)
    for node in groups:
        sub = group_evaluator(ev, node, lazy=True)
        if sub is not None:
            yield from bump_heights(sub, only, seen)


def _screen_grad(c, values):
    img = np.zeros((c.height, c.width), np.float32)
    valid = np.zeros((c.height, c.width), bool)
    img[c.py, c.px] = values
    valid[c.py, c.px] = True
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, :-1] = np.where(valid[:, 1:] & valid[:, :-1], img[:, 1:] - img[:, :-1], 0.0)
    gy[:-1, :] = np.where(valid[1:, :] & valid[:-1, :], img[1:, :] - img[:-1, :], 0.0)
    return gx[c.py, c.px], gy[c.py, c.px]


def n_normal_map(ev, node):
    c = ev.ctx
    col = ev.input(node, 'Color', RGBA)
    strength = ev.input(node, 'Strength', VALUE)[:, None]
    n = M.normalize(c.N)
    t = c.T if c.T is not None else M.orthonormal_basis(n)[0]
    t = M.normalize(t)
    b = np.cross(n, t)
    tn = col[:, :3] * 2.0 - 1.0
    space = _prop(node, 'space', 'TANGENT')
    if space == 'OBJECT' or space == 'WORLD':
        out = M.normalize(tn)
    else:
        out = M.normalize(t * tn[:, 0:1] + b * tn[:, 1:2] + n * tn[:, 2:3])
    out = M.normalize(n + (out - n) * strength)
    return {'Normal': out.astype(np.float32)}


def _wang32(u):
    """Wang's 32-bit integer hash, exactly as the GLSL twin computes it.

    Runs in uint32 with wrapping multiplies on both sides, so the CPU
    and the driver produce the SAME float for the same object id.
    """
    u = np.asarray(u, np.uint32)
    with np.errstate(over='ignore'):
        u = (u ^ np.uint32(61)) ^ (u >> np.uint32(16))
        u = u * np.uint32(9)
        u = u ^ (u >> np.uint32(4))
        u = u * np.uint32(0x27d4eb2d)
        u = u ^ (u >> np.uint32(15))
    return u


def _wang01(u):
    return (( _wang32(u) & np.uint32(0xFFFFFF)).astype(np.float32)
            / np.float32(16777216.0))


def n_halcyon_normal_map(ev, node):
    """The multi-flavour normal map: tangent/object/world, OpenGL/DirectX."""
    c = ev.ctx
    col = ev.input(node, 'Color', RGBA)
    strength = ev.input(node, 'Strength', VALUE)[:, None]
    n = M.normalize(c.N)
    rgb = np.array(col[:, :3], np.float32, copy=True)
    if _prop(node, 'map_type', 'OPENGL') == 'DIRECTX':
        # DirectX maps store green pointing DOWN; flipping the channel
        # before decode is the whole difference between the two formats
        rgb[:, 1] = 1.0 - rgb[:, 1]
    tn = rgb * 2.0 - 1.0
    space = _prop(node, 'space', 'TANGENT')
    if space in ('OBJECT', 'WORLD'):
        out = M.normalize(tn)
    else:
        t = c.T if c.T is not None else M.orthonormal_basis(n)[0]
        t = M.normalize(t)
        b = np.cross(n, t)
        out = M.normalize(t * tn[:, 0:1] + b * tn[:, 1:2] + n * tn[:, 2:3])
    out = M.normalize(n + (out - n) * strength)
    return {'Normal': out.astype(np.float32)}


def n_halcyon_normal_mix(ev, node):
    """Two normals into one: Detail (reoriented), Add (UDN) or Mix."""
    c = ev.ctx
    n0 = M.normalize(c.N)
    a = M.normalize(ev.input(node, 'Base', VECTOR)) \
        if ev.has_link(node, 'Base') else n0
    b = M.normalize(ev.input(node, 'Detail', VECTOR)) \
        if ev.has_link(node, 'Detail') else n0
    f = np.clip(ev.input(node, 'Factor', VALUE), 0.0, 1.0)[:, None]
    mode = _prop(node, 'mode', 'DETAIL')
    if mode == 'MIX':
        out = a + (b - a) * f
    elif mode == 'ADD':
        # UDN in world clothes: the detail's tilt away from the surface,
        # added to the base
        out = a + (b - n0) * f
    else:
        # DETAIL: rotate b by the rotation carrying the surface normal
        # onto the base normal (Rodrigues), so the detail map rides the
        # base map instead of fighting it
        axis = np.cross(n0, a)
        s = np.linalg.norm(axis, axis=1, keepdims=True)
        cth = np.sum(n0 * a, axis=1, keepdims=True)
        safe = s > 1e-6
        ax = np.where(safe, axis / np.maximum(s, 1e-12), 0.0)
        # Rodrigues: v cos + (k x v) sin + k (k.v)(1 - cos)
        kxb = np.cross(ax, b)
        kdb = np.sum(ax * b, axis=1, keepdims=True)
        rb = b * cth + kxb * s + ax * kdb * (1.0 - cth)
        rb = np.where(safe, rb, np.where(cth >= 0.0, b, -b))
        out = a + (M.normalize(rb) - a) * f
    return {'Normal': M.normalize(out).astype(np.float32)}


def n_halcyon_altitude_slope(ev, node):
    """Bryce's terrain trio: world height, steepness, compass facing.

    R202: the optional Noise input wobbles Altitude, Factor and Slope
    with spatial value noise -- the ragged snowline. At 0 (and on
    every node saved before the input existed) the three outputs are
    bit for bit the old ones.
    """
    c = ev.ctx
    mn = ev.input(node, 'Minimum', VALUE)
    mx = ev.input(node, 'Maximum', VALUE)
    alt = c.P[:, 2].astype(np.float32)
    span = np.where(np.abs(mx - mn) < 1e-9, 1e-9, mx - mn)
    fac = np.clip((alt - mn) / span, 0.0, 1.0)
    n = M.normalize(c.N)
    slope = (1.0 - np.abs(n[:, 2])).astype(np.float32)
    orient = (np.arctan2(n[:, 1], n[:, 0]) / (2.0 * np.pi) + 0.5) \
        .astype(np.float32)
    amt = np.maximum(ev.input(node, 'Noise', VALUE), 0.0)
    if np.any(amt > 0.0):
        from . import patterns as PT
        nsc = np.maximum(ev.input(node, 'Noise Scale', VALUE), 1e-4)
        wob = ((PT.value_noise((c.P * nsc[:, None]).astype(np.float32))
                - 0.5) * amt).astype(np.float32)
        alt = (alt + wob * span).astype(np.float32)
        fac = np.clip(fac + wob, 0.0, 1.0)
        slope = np.clip(slope + wob, 0.0, 1.0).astype(np.float32)
    return {'Altitude': alt, 'Factor': fac.astype(np.float32),
            'Slope': slope, 'Orientation': orient}


def n_halcyon_facing(ev, node):
    """Facing ratio, incidence and a Schlick Fresnel, as bare masks."""
    c = ev.ctx
    power = np.maximum(ev.input(node, 'Power', VALUE), 0.01)
    ior = np.maximum(ev.input(node, 'IOR', VALUE), 1.0001)
    ndv = np.clip(np.abs(M.dot(M.normalize(c.N), -M.normalize(c.I))),
                  0.0, 1.0)
    facing = np.power(1.0 - ndv, power).astype(np.float32)
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    fres = (f0 + (1.0 - f0) * np.power(1.0 - ndv, 5.0)).astype(np.float32)
    return {'Facing': facing, 'Incidence': ndv.astype(np.float32),
            'Fresnel': fres}


def _irid_hue6(h):
    """The branchless hue wheel: h in [0,1) -> (n,3) rgb.

    The exact formula the GLSL twin uses (clamp(|mod(h*6+k,6)-3|-1)),
    so the two devices walk the same rainbow."""
    k = np.array([0.0, 4.0, 2.0], np.float32)
    return np.clip(np.abs(np.mod(h[:, None] * 6.0 + k[None, :], 6.0)
                          - 3.0) - 1.0, 0.0, 1.0).astype(np.float32)


#: thin-film wavelength ratios: 700nm red as 1, green 700/546,
#: blue 700/435 -- the fringes order themselves like a real film's
_IRID_WAVE = (1.0, 1.282051282051282, 1.6091954022988506)


def n_halcyon_iridescent(ev, node):
    """R202: view-angle iridescence, four types, both devices.

    Everything runs off t = 1 - |N.V| (0 facing the camera, 1 at the
    rim), the same incidence the Facing node measures."""
    c = ev.ctx
    mode = _prop(node, 'mode', 'SPECTRUM')
    shift = ev.input(node, 'Shift', VALUE)
    scale = ev.input(node, 'Scale', VALUE)
    sat = np.clip(ev.input(node, 'Saturation', VALUE), 0.0, 1.0)
    ndv = np.clip(np.abs(M.dot(M.normalize(c.N), -M.normalize(c.I))),
                  0.0, 1.0)
    t = (1.0 - ndv).astype(np.float32)
    if mode == 'PEARL':
        tint = ev.input(node, 'Tint', RGBA)[:, :3]
        p = np.power(t, 1.0 / np.maximum(scale, 0.05))[:, None] \
            .astype(np.float32)
        kiss = (_irid_hue6(np.mod(shift + t * 0.5, 1.0)) - 0.5)
        rgb = (1.0 + (tint - 1.0) * p) \
            * (1.0 + 0.3 * sat[:, None] * kiss * p)
        rgb = np.clip(rgb, 0.0, None)
    else:
        phase = (shift + t * scale).astype(np.float32)
        if mode == 'OIL':
            from . import patterns as PT
            nsc = np.maximum(ev.input(node, 'Noise Scale', VALUE), 1e-4)
            phase = phase + (PT.value_noise(
                (c.P * nsc[:, None]).astype(np.float32)) - 0.5) * 2.0
        if mode in ('THIN_FILM', 'OIL'):
            w = np.array(_IRID_WAVE, np.float32)
            rgb = 0.5 + 0.5 * np.cos(2.0 * np.pi * 1.5
                                     * phase[:, None] * w[None, :])
        else:                                   # SPECTRUM
            rgb = _irid_hue6(np.mod(phase, 1.0))
        grey = rgb.mean(axis=1, keepdims=True)
        rgb = grey + (rgb - grey) * sat[:, None]
    a = np.ones((ev.n, 1), np.float32)
    return {'Color': np.concatenate([rgb.astype(np.float32), a], axis=1),
            'Factor': t}


def n_halcyon_switch(ev, node):
    sw = ev.input(node, 'Switch', VALUE)
    a = ev.input(node, 'A', RGBA)
    b = ev.input(node, 'B', RGBA)
    return {'Color': np.where((sw > 0.5)[:, None], b, a).astype(np.float32)}


def n_halcyon_random_per_object(ev, node):
    """One stable random per object -- the id hashed, never re-rolled."""
    c = ev.ctx
    seed = ev.input(node, 'Seed', VALUE)
    # floor(x + 0.5), NOT rint: the GLSL twin rounds this way, and
    # banker's rounding on a .5 seed would diverge the two devices
    idx = np.floor(np.asarray(c.object_index, np.float64) + 0.5) \
        .astype(np.int64)
    sd = np.floor(np.asarray(seed, np.float64) + 0.5).astype(np.int64)
    u = ((idx + sd * 7919) & 0xFFFFFFFF).astype(np.uint32)
    val = _wang01(u)
    r = _wang01(u ^ np.uint32(1757225451))
    g = _wang01(u ^ np.uint32(48610963))
    b = _wang01(u ^ np.uint32(2524743835))
    col = np.stack([r, g, b, np.ones_like(val)], axis=1)
    return {'Value': val, 'Color': col.astype(np.float32)}


def n_halcyon_levels(ev, node):
    col = ev.input(node, 'Color', RGBA)
    black = ev.input(node, 'Black', VALUE)[:, None]
    white = ev.input(node, 'White', VALUE)[:, None]
    gamma = np.maximum(ev.input(node, 'Gamma', VALUE), 1e-3)[:, None]
    omin = ev.input(node, 'Out Min', VALUE)[:, None]
    omax = ev.input(node, 'Out Max', VALUE)[:, None]
    span = np.where(np.abs(white - black) < 1e-6, 1e-6, white - black)
    t = np.clip((col[:, :3] - black) / span, 0.0, 1.0)
    t = np.power(t, 1.0 / gamma)
    rgb = omin + (omax - omin) * t
    return {'Color': np.concatenate([rgb, col[:, 3:]], 1).astype(np.float32)}


def n_halcyon_smooth_step(ev, node):
    v = ev.input(node, 'Value', VALUE)
    a = ev.input(node, 'From Min', VALUE)
    b = ev.input(node, 'From Max', VALUE)
    span = np.where(np.abs(b - a) < 1e-9, 1e-9, b - a)
    t = np.clip((v - a) / span, 0.0, 1.0)
    interp = _prop(node, 'interp', 'SMOOTH')
    if interp == 'SMOOTHER':
        t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    elif interp == 'SMOOTH':
        t = t * t * (3.0 - 2.0 * t)
    return {'Value': t.astype(np.float32)}


_SHUFFLE_PICK = {'R': 0, 'G': 1, 'B': 2, 'A': 3}


def n_halcyon_channel_shuffle(ev, node):
    col = ev.input(node, 'Color', RGBA)
    out = np.empty_like(col)
    for i, key in enumerate(('out_r', 'out_g', 'out_b', 'out_a')):
        pick = str(_prop(node, key, 'RGBA'[i]))
        if pick == 'ZERO':
            out[:, i] = 0.0
        elif pick == 'ONE':
            out[:, i] = 1.0
        else:
            out[:, i] = col[:, _SHUFFLE_PICK.get(pick, i)]
    return {'Color': out.astype(np.float32)}


def n_halcyon_distance_mask(ev, node):
    c = ev.ctx
    start = ev.input(node, 'Start', VALUE)
    end = ev.input(node, 'End', VALUE)
    d = np.linalg.norm(c.P - np.asarray(c.camera_pos, np.float32)[None, :],
                       axis=1).astype(np.float32)
    span = np.where(np.abs(end - start) < 1e-9, 1e-9, end - start)
    fac = np.clip((d - start) / span, 0.0, 1.0).astype(np.float32)
    return {'Factor': fac, 'Distance': d}


def n_halcyon_step_time(ev, node):
    c = ev.ctx
    step = np.maximum(ev.input(node, 'Step Frames', VALUE), 1.0)
    frame = np.full(c.n, float(c.frame), np.float32)
    held = np.floor(frame / step) * step
    phase = (frame - held) / step
    return {'Frame': held.astype(np.float32),
            'Phase': phase.astype(np.float32)}


def n_halcyon_wave(ev, node):
    v = ev.input(node, 'Value', VALUE)
    freq = ev.input(node, 'Frequency', VALUE)
    ph = ev.input(node, 'Phase', VALUE)
    mn = ev.input(node, 'Minimum', VALUE)
    mx = ev.input(node, 'Maximum', VALUE)
    t = v * freq + ph
    wave = _prop(node, 'wave', 'SINE')
    if wave == 'SQUARE':
        w = ((t - np.floor(t)) < 0.5).astype(np.float32)
    elif wave == 'TRIANGLE':
        w = 1.0 - np.abs(2.0 * (t - np.floor(t)) - 1.0)
    elif wave == 'SAW':
        w = t - np.floor(t)
    else:
        w = 0.5 + 0.5 * np.sin(t * (2.0 * np.pi))
    return {'Value': (mn + (mx - mn) * w).astype(np.float32)}


def n_displacement(ev, node):
    h = ev.input(node, 'Height', VALUE)
    scale = ev.input(node, 'Scale', VALUE)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else ev.ctx.N
    return {'Displacement': (nrm * (h * scale)[:, None]).astype(np.float32)}


# =========================================================== converter nodes


MATH_OPS = {
    'ADD': lambda a, b, c: a + b,
    'SUBTRACT': lambda a, b, c: a - b,
    'MULTIPLY': lambda a, b, c: a * b,
    'DIVIDE': lambda a, b, c: a / np.where(np.abs(b) < 1e-9, 1e-9, b),
    'MULTIPLY_ADD': lambda a, b, c: a * b + c,
    'POWER': lambda a, b, c: np.power(np.maximum(a, 0.0), b),
    'LOGARITHM': lambda a, b, c: np.log(np.maximum(a, 1e-9)) /
    np.log(np.maximum(b, 1e-9)),
    'SQRT': lambda a, b, c: np.sqrt(np.maximum(a, 0.0)),
    'INVERSE_SQRT': lambda a, b, c: 1.0 / np.sqrt(np.maximum(a, 1e-9)),
    'ABSOLUTE': lambda a, b, c: np.abs(a),
    'EXPONENT': lambda a, b, c: np.exp(a),
    'MINIMUM': lambda a, b, c: np.minimum(a, b),
    'MAXIMUM': lambda a, b, c: np.maximum(a, b),
    'LESS_THAN': lambda a, b, c: (a < b).astype(np.float32),
    'GREATER_THAN': lambda a, b, c: (a > b).astype(np.float32),
    'SIGN': lambda a, b, c: np.sign(a),
    'COMPARE': lambda a, b, c: (np.abs(a - b) <= c).astype(np.float32),
    'SMOOTH_MIN': lambda a, b, c: _smoothmin(a, b, c),
    'SMOOTH_MAX': lambda a, b, c: -_smoothmin(-a, -b, c),
    'ROUND': lambda a, b, c: np.round(a),
    'FLOOR': lambda a, b, c: np.floor(a),
    'CEIL': lambda a, b, c: np.ceil(a),
    'TRUNC': lambda a, b, c: np.trunc(a),
    'FRACT': lambda a, b, c: a - np.floor(a),
    'MODULO': lambda a, b, c: np.mod(a, np.where(np.abs(b) < 1e-9, 1e-9, b)),
    'FLOORED_MODULO': lambda a, b, c: np.mod(a, np.where(np.abs(b) < 1e-9, 1e-9, b)),
    'WRAP': lambda a, b, c: np.where(np.abs(b - c) < 1e-9, c,
                                     c + np.mod(a - c, b - c)),
    'SNAP': lambda a, b, c: np.floor(a / np.where(np.abs(b) < 1e-9, 1e-9, b)) * b,
    'PINGPONG': lambda a, b, c: _pingpong(a, b),
    'SINE': lambda a, b, c: np.sin(a),
    'COSINE': lambda a, b, c: np.cos(a),
    'TANGENT': lambda a, b, c: np.tan(a),
    'ARCSINE': lambda a, b, c: np.arcsin(np.clip(a, -1, 1)),
    'ARCCOSINE': lambda a, b, c: np.arccos(np.clip(a, -1, 1)),
    'ARCTANGENT': lambda a, b, c: np.arctan(a),
    'ARCTAN2': lambda a, b, c: np.arctan2(a, b),
    'SINH': lambda a, b, c: np.sinh(a),
    'COSH': lambda a, b, c: np.cosh(a),
    'TANH': lambda a, b, c: np.tanh(a),
    'RADIANS': lambda a, b, c: np.radians(a),
    'DEGREES': lambda a, b, c: np.degrees(a),
}


def _smoothmin(a, b, k):
    k = np.maximum(k, 1e-6)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1.0 - h)


def _pingpong(a, b):
    b = np.where(np.abs(b) < 1e-9, 1e-9, b)
    return np.abs(np.mod(a - b, 2 * b) - b)


def n_math(ev, node):
    op = _prop(node, 'operation', 'ADD')
    a = ev.input(node, 0, VALUE)
    b = ev.input(node, 1, VALUE)
    c = ev.input(node, 2, VALUE)
    f = MATH_OPS.get(op, MATH_OPS['ADD'])
    v = f(a, b, c).astype(np.float32)
    if _prop(node, 'use_clamp', False):
        v = np.clip(v, 0.0, 1.0)
    return {'Value': v}


def n_clamp(ev, node):
    v = ev.input(node, 'Value', VALUE)
    lo = ev.input(node, 'Min', VALUE)
    hi = ev.input(node, 'Max', VALUE)
    if _prop(node, 'clamp_type', 'MINMAX') == 'RANGE':
        lo2 = np.minimum(lo, hi)
        hi2 = np.maximum(lo, hi)
        lo, hi = lo2, hi2
    return {'Result': np.clip(v, lo, hi)}


def n_map_range(ev, node):
    v = ev.input(node, 'Value', VALUE)
    fmin = ev.input(node, 'From Min', VALUE)
    fmax = ev.input(node, 'From Max', VALUE)
    tmin = ev.input(node, 'To Min', VALUE)
    tmax = ev.input(node, 'To Max', VALUE)
    t = (v - fmin) / np.where(np.abs(fmax - fmin) < 1e-9, 1e-9, fmax - fmin)
    itype = _prop(node, 'interpolation_type', 'LINEAR')
    if itype == 'SMOOTHSTEP':
        t = np.clip(t, 0, 1)
        t = t * t * (3 - 2 * t)
    elif itype == 'SMOOTHERSTEP':
        t = np.clip(t, 0, 1)
        t = t * t * t * (t * (t * 6 - 15) + 10)
    elif itype == 'STEPPED':
        steps = ev.input(node, 'Steps', VALUE)
        t = np.floor(np.clip(t, 0, 1) * (steps + 1)) / np.maximum(steps, 1e-6)
    out = tmin + t * (tmax - tmin)
    if _prop(node, 'clamp', True) and itype != 'LINEAR' or _prop(node, 'clamp', True):
        out = np.clip(out, np.minimum(tmin, tmax), np.maximum(tmin, tmax))
    return {'Result': out.astype(np.float32)}


def n_separate_xyz(ev, node):
    v = ev.input(node, 'Vector', VECTOR)
    return {'X': v[:, 0], 'Y': v[:, 1], 'Z': v[:, 2]}


def n_combine_xyz(ev, node):
    return {'Vector': np.stack([ev.input(node, 'X', VALUE),
                                ev.input(node, 'Y', VALUE),
                                ev.input(node, 'Z', VALUE)], axis=1).astype(np.float32)}


def n_separate_color(ev, node):
    col = ev.input(node, 'Color', RGBA)
    mode = _prop(node, 'mode', 'RGB')
    if mode == 'HSV' or mode == 'HSL':
        h, s, v = M.rgb_to_hsv(col[:, 0], col[:, 1], col[:, 2])
        return {'Red': h, 'Green': s, 'Blue': v, 'Alpha': col[:, 3]}
    return {'Red': col[:, 0], 'Green': col[:, 1], 'Blue': col[:, 2],
            'Alpha': col[:, 3]}


def n_combine_color(ev, node):
    r = ev.input(node, 'Red', VALUE)
    g = ev.input(node, 'Green', VALUE)
    b = ev.input(node, 'Blue', VALUE)
    mode = _prop(node, 'mode', 'RGB')
    if mode in ('HSV', 'HSL'):
        r2, g2, b2 = M.hsv_to_rgb(r, g, b)
        r, g, b = r2, g2, b2
    return {'Color': np.stack([r, g, b, np.ones_like(r)], axis=1).astype(np.float32)}


def n_separate_rgb(ev, node):
    col = ev.input(node, 'Image', RGBA)
    return {'R': col[:, 0], 'G': col[:, 1], 'B': col[:, 2]}


def n_combine_rgb(ev, node):
    return {'Image': np.stack([ev.input(node, 'R', VALUE),
                               ev.input(node, 'G', VALUE),
                               ev.input(node, 'B', VALUE),
                               np.ones(ev.n, np.float32)], axis=1)}


def n_separate_hsv(ev, node):
    col = ev.input(node, 'Color', RGBA)
    h, s, v = M.rgb_to_hsv(col[:, 0], col[:, 1], col[:, 2])
    return {'H': h, 'S': s, 'V': v}


def n_combine_hsv(ev, node):
    r, g, b = M.hsv_to_rgb(ev.input(node, 'H', VALUE), ev.input(node, 'S', VALUE),
                           ev.input(node, 'V', VALUE))
    return {'Color': np.stack([r, g, b, np.ones(ev.n, np.float32)], axis=1)}


def n_shader_to_rgb(ev, node):
    """Works properly here: we are a rasteriser, so the shader is already
    evaluated in screen space."""
    cl = ev.input(node, 'Shader', SHADER)
    col = ev.ctx.settings and None
    rgb = resolve_preview_color(cl, ev.ctx)
    return {'Color': rgb, 'Alpha': rgb[:, 3]}


def resolve_preview_color(cl, ctx):
    n = ctx.n
    out = np.zeros((n, 4), np.float32)
    out[:, 3] = 1.0
    if not isinstance(cl, Closure):
        return out
    from .render import shade_closure_flat
    return shade_closure_flat(cl, ctx)


# ============================================================== shader nodes


def _w(ev, v=None):
    return np.ones(ev.n, np.float32) if v is None else v


def n_bsdf_diffuse(ev, node):
    col = ev.input(node, 'Color', RGBA)
    rough = ev.input(node, 'Roughness', VALUE)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None
    cl = Closure()
    cl.add('DIFFUSE', _w(ev), color=col, roughness=rough, normal=nrm,
           model='OREN_NAYAR' if np.any(rough > 0.01) else 'LAMBERT')
    return {'BSDF': cl}


def n_bsdf_glossy(ev, node):
    col = ev.input(node, 'Color', RGBA)
    rough = ev.input(node, 'Roughness', VALUE)
    aniso = ev.input(node, 'Anisotropy', VALUE)
    rot = ev.input(node, 'Rotation', VALUE)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None
    dist = _prop(node, 'distribution', 'GGX')
    model = 'WARD' if np.any(np.abs(aniso) > 1e-4) else (
        'BLINN' if dist in ('BECKMANN', 'MULTI_GGX') else 'COOK_TORRANCE')
    cl = Closure()
    cl.add('GLOSSY', _w(ev), color=col, roughness=rough, normal=nrm,
           anisotropy=aniso, rotation=rot, model=model)
    return {'BSDF': cl}


def n_bsdf_glass(ev, node):
    col = ev.input(node, 'Color', RGBA)
    rough = ev.input(node, 'Roughness', VALUE)
    ior = ev.input(node, 'IOR', VALUE)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None
    cl = Closure()
    cl.add('GLASS', _w(ev), color=col, roughness=rough, ior=ior, normal=nrm)
    return {'BSDF': cl}


def n_bsdf_metallic(ev, node):
    """Blender 4.x's Metallic BSDF: a pure conductor. The era name for that
    is the METAL model -- tinted specular, no diffuse term."""
    col = ev.input(node, 'Base Color', RGBA)
    rough = ev.input(node, 'Roughness', VALUE)
    has = {s.get('name') for s in node.get('inputs', [])}
    aniso = ev.input(node, 'Anisotropy', VALUE) if 'Anisotropy' in has \
        else np.zeros(ev.n, np.float32)
    rot = ev.input(node, 'Rotation', VALUE) if 'Rotation' in has \
        else np.zeros(ev.n, np.float32)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None
    cl = Closure()
    cl.add('GLOSSY', _w(ev), color=col, roughness=rough, normal=nrm,
           anisotropy=aniso, rotation=rot,
           model='WARD' if np.any(np.abs(aniso) > 1e-4) else 'METAL',
           metallic=np.ones(ev.n, np.float32))
    return {'BSDF': cl}


def n_bsdf_specular(ev, node):
    """EEVEE's Specular BSDF: the spec/gloss workflow -- base colour plus a
    SPECULAR COLOUR and a roughness. That is the DirectX-era material
    model this whole engine wears, so the translation is nearly literal:
    a Lambert diffuse plus a Blinn-Phong specular tinted by the socket."""
    base = ev.input(node, 'Base Color', RGBA)
    spec = ev.input(node, 'Specular', RGBA)
    rough = ev.input(node, 'Roughness', VALUE)
    has = {s.get('name') for s in node.get('inputs', [])}
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None
    cl = Closure()
    cl.add('DIFFUSE', _w(ev), color=base,
           roughness=np.zeros(ev.n, np.float32), normal=nrm, model='LAMBERT')
    cl.add('GLOSSY', _w(ev), color=spec, roughness=rough, normal=nrm,
           model='BLINN_PHONG')
    if 'Emissive Color' in has:
        emis = ev.input(node, 'Emissive Color', RGBA)
        if np.any(emis[:, :3] > 1e-6):
            cl.add('EMISSION', _w(ev), color=emis,
                   strength=np.ones(ev.n, np.float32))
    if 'Transparency' in has:
        transp = np.clip(ev.input(node, 'Transparency', VALUE), 0.0, 1.0)
        if np.any(transp > 1e-4):
            cl.add('TRANSPARENT', transp,
                   color=np.ones((ev.n, 4), np.float32))
    return {'BSDF': cl}


def n_bsdf_refraction(ev, node):
    col = ev.input(node, 'Color', RGBA)
    rough = ev.input(node, 'Roughness', VALUE)
    ior = ev.input(node, 'IOR', VALUE)
    cl = Closure()
    cl.add('REFRACTION', _w(ev), color=col, roughness=rough, ior=ior)
    return {'BSDF': cl}


def n_bsdf_transparent(ev, node):
    col = ev.input(node, 'Color', RGBA)
    cl = Closure()
    cl.add('TRANSPARENT', _w(ev), color=col)
    return {'BSDF': cl}


def n_bsdf_translucent(ev, node):
    col = ev.input(node, 'Color', RGBA)
    cl = Closure()
    cl.add('TRANSLUCENT', _w(ev), color=col)
    return {'BSDF': cl}


def n_bsdf_toon(ev, node):
    col = ev.input(node, 'Color', RGBA)
    size = ev.input(node, 'Size', VALUE)
    smooth = ev.input(node, 'Smooth', VALUE)
    cl = Closure()
    cl.add('DIFFUSE', _w(ev), color=col, model='TOON', toon_size=size,
           toon_smooth=smooth)
    return {'BSDF': cl}


def n_bsdf_velvet(ev, node):
    col = ev.input(node, 'Color', RGBA)
    sigma = ev.input(node, 'Sigma', VALUE)
    cl = Closure()
    cl.add('DIFFUSE', _w(ev), color=col, model='MINNAERT', roughness=sigma)
    return {'BSDF': cl}


def n_bsdf_anisotropic(ev, node):
    return n_bsdf_glossy(ev, node)


def n_subsurface(ev, node):
    col = ev.input(node, 'Color', RGBA)
    cl = Closure()
    cl.add('DIFFUSE', _w(ev), color=col, model='OREN_NAYAR',
           roughness=np.full(ev.n, 0.5, np.float32))
    cl.add('TRANSLUCENT', np.full(ev.n, 0.35, np.float32), color=col)
    return {'BSSRDF': cl, 'BSDF': cl}


def n_emission(ev, node):
    col = ev.input(node, 'Color', RGBA)
    strength = ev.input(node, 'Strength', VALUE)
    cl = Closure()
    cl.add('EMISSION', _w(ev), color=col, strength=strength)
    return {'Emission': cl}


def n_background(ev, node):
    col = ev.input(node, 'Color', RGBA)
    strength = ev.input(node, 'Strength', VALUE)
    cl = Closure()
    cl.add('BACKGROUND', _w(ev), color=col, strength=strength)
    return {'Background': cl}


def n_holdout(ev, node):
    cl = Closure()
    cl.add('HOLDOUT', _w(ev))
    return {'Holdout': cl}


def n_principled(ev, node):
    base = ev.input(node, 'Base Color', RGBA)
    metallic = ev.input(node, 'Metallic', VALUE)
    rough = ev.input(node, 'Roughness', VALUE)
    ior = ev.input(node, 'IOR', VALUE)
    alpha = ev.input(node, 'Alpha', VALUE)
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None
    spec = ev.input(node, 'Specular IOR Level', VALUE) if any(
        s.get('name') == 'Specular IOR Level' for s in node.get('inputs', [])) \
        else ev.input(node, 'Specular', VALUE)
    trans = ev.input(node, 'Transmission Weight', VALUE) if any(
        s.get('name') == 'Transmission Weight' for s in node.get('inputs', [])) \
        else ev.input(node, 'Transmission', VALUE)
    emis = ev.input(node, 'Emission Color', VALUE * 0 + RGBA) if any(
        s.get('name') == 'Emission Color' for s in node.get('inputs', [])) else None
    estr = ev.input(node, 'Emission Strength', VALUE) if any(
        s.get('name') == 'Emission Strength' for s in node.get('inputs', [])) else None
    aniso = ev.input(node, 'Anisotropic', VALUE) if any(
        s.get('name') == 'Anisotropic' for s in node.get('inputs', [])) else None
    cl = Closure()
    diff_w = (1.0 - metallic) * (1.0 - np.clip(trans, 0, 1))
    cl.add('DIFFUSE', diff_w, color=base, roughness=rough, normal=nrm,
           model='OREN_NAYAR')
    gloss_col = base.copy()
    gloss_col[:, :3] = base[:, :3] * metallic[:, None] + \
        (1.0 - metallic[:, None]) * 1.0
    cl.add('GLOSSY', np.maximum(spec, metallic), color=gloss_col, roughness=rough,
           normal=nrm, model='COOK_TORRANCE',
           anisotropy=aniso if aniso is not None else np.zeros(ev.n, np.float32),
           metallic=metallic)
    if np.any(trans > 1e-4):
        cl.add('GLASS', np.clip(trans, 0, 1) * (1.0 - metallic), color=base,
               roughness=rough, ior=ior, normal=nrm)
    if emis is not None and estr is not None and np.any(estr > 1e-6):
        cl.add('EMISSION', _w(ev), color=emis, strength=estr)
    if np.any(alpha < 1.0):
        cl.add('TRANSPARENT', 1.0 - np.clip(alpha, 0, 1),
               color=np.ones((ev.n, 4), np.float32))
    return {'BSDF': cl}


def _dropped(cl):
    """The side a blend drops, as it is handed on: every lobe at the
    weight zero the blend gives it, a master lobe under the kind nothing
    shades (DROPPED)."""
    if not any(kind == 'HALCYON' for kind, _w, _p in cl.items):
        return cl
    return Closure([(DROPPED if kind == 'HALCYON' else kind, w, p)
                    for kind, w, p in cl.items])


def n_mix_shader(ev, node):
    fac = np.clip(ev.input(node, 'Fac', VALUE), 0.0, 1.0)
    a = ev.input(node, 1, SHADER)
    b = ev.input(node, 2, SHADER)
    # a Fac the tree holds at an end is no blend: the side it keeps is
    # the material, and a master shader on the other one names nothing
    gone = dropped_inputs(ev.nodes, node)
    if 1 in gone:
        a = _dropped(a)
    if 2 in gone:
        b = _dropped(b)
    out = Closure()
    for kind, w, p in a.items:
        out.items.append((kind, w * (1.0 - fac), p))
    for kind, w, p in b.items:
        out.items.append((kind, w * fac, p))
    return {'Shader': out}


def n_add_shader(ev, node):
    a = ev.input(node, 0, SHADER)
    b = ev.input(node, 1, SHADER)
    return {'Shader': a + b}


def n_output_material(ev, node):
    return {}



# ===================================================== R242: the Max study
# 3ds Max's maps, utilities, coordinates and compound materials. The maps
# ride maxmaps.py (each with a GLSL twin); the materials compose closures
# with per-pixel weights the way Mix Shader does, so the GPU road's rules
# for mixed masters apply unchanged (colours per pixel, parameters by
# share, a varying parameter refusing by name).

def _mx_mean(ev, node, name, default=0.0):
    """A Max control: the socket's batch mean (patterns' own rule)."""
    v = ev.input(node, name, VALUE)
    return float(v.mean()) if v is not None and np.size(v) else float(default)


def _mx_size_vec(ev, node, name='Size'):
    """Max's 3D map coordinate: the vector over Size (0 -> 0.0001, as
    Max guards it). Size is a batch constant, the patterns' own rule."""
    size = _mx_mean(ev, node, name, 1.0)
    if size == 0.0:
        size = 0.0001
    v = np.asarray(_tex_vector(ev, node, 'generated'), np.float32)
    return (v / np.float32(size)).astype(np.float32)


def _mx_tile_vec(ev, node):
    """Max's 2D map coordinate: the UV (or the linked vector) times
    Tiling -- Max's Tiling U and V together."""
    v = np.asarray(_tex_vector(ev, node, 'uv'), np.float32)
    return (v * np.float32(_mx_mean(ev, node, 'Tiling', 1.0))).astype(np.float32)


def n_mx_noise(ev, node):
    p = _mx_size_vec(ev, node)
    kind = {'REGULAR': 0, 'FRACTAL': 1, 'TURBULENCE': 2}.get(
        str(_prop(node, 'kind', 'REGULAR')), 0)
    f = MX.mx_noise(p, kind, _mx_mean(ev, node, 'Levels', 3.0),
                    _mx_mean(ev, node, 'Low', 0.0), _mx_mean(ev, node, 'High', 1.0),
                    _mx_mean(ev, node, 'Phase', 0.0))
    return _pat_out(ev, node, f)


def n_mx_cellular(ev, node):
    p = _mx_size_vec(ev, node)
    u, fid = MX.mx_cellular(p, str(_prop(node, 'chips', 'CIRCULAR')) == 'CHIPS',
                            _mx_mean(ev, node, 'Spread', 0.5),
                            bool(_prop(node, 'fractal', False)),
                            float(_prop(node, 'iterations', 3)),
                            _mx_mean(ev, node, 'Roughness', 0.0))
    fid = fid % 10000
    col = MX.cellular_colors(u, fid, ev.input(node, 'Cell Color', RGBA),
                             ev.input(node, 'Division Color 1', RGBA),
                             ev.input(node, 'Division Color 2', RGBA),
                             _mx_mean(ev, node, 'Low', 0.0),
                             _mx_mean(ev, node, 'Mid', 0.5),
                             _mx_mean(ev, node, 'High', 1.0),
                             _mx_mean(ev, node, 'Variation', 0.0))
    return {'Color': col, 'Fac': np.clip(u, 0.0, 1.0).astype(np.float32),
            'Cell ID': fid.astype(np.float32)}


def n_mx_smoke(ev, node):
    p = _mx_size_vec(ev, node)
    f = MX.mx_smoke(p, int(_prop(node, 'iterations', 5)),
                    _mx_mean(ev, node, 'Phase', 0.0),
                    _mx_mean(ev, node, 'Exponent', 1.5))
    return _pat_out(ev, node, f)


def n_mx_speckle(ev, node):
    return _pat_out(ev, node, MX.mx_speckle(_mx_size_vec(ev, node)))


def n_mx_splat(ev, node):
    p = _mx_size_vec(ev, node)
    f = MX.mx_splat(p, int(_prop(node, 'iterations', 4)),
                    _mx_mean(ev, node, 'Threshold', 0.2))
    return _pat_out(ev, node, f)


def n_mx_stucco(ev, node):
    p = _mx_size_vec(ev, node)
    f = MX.mx_stucco(p, _mx_mean(ev, node, 'Thickness', 0.15),
                     _mx_mean(ev, node, 'Threshold', 0.57))
    return _pat_out(ev, node, f)


def n_mx_marble(ev, node):
    p = _mx_size_vec(ev, node)
    return _pat_out(ev, node, MX.mx_marble(p, _mx_mean(ev, node, 'Vein Width', 0.025)))


def n_mx_perlin_marble(ev, node):
    p = _mx_size_vec(ev, node)
    csp = MX.mx_perlin_marble(p, int(round(_mx_mean(ev, node, 'Levels', 8.0))))
    col = MX.perlin_marble_colors(csp, ev.input(node, 'Color 1', RGBA),
                                  ev.input(node, 'Color 2', RGBA),
                                  _mx_mean(ev, node, 'Saturation 1', 85.0) / 100.0,
                                  _mx_mean(ev, node, 'Saturation 2', 70.0) / 100.0)
    return {'Color': col, 'Fac': csp}


def n_mx_wood(ev, node):
    p = _mx_size_vec(ev, node, 'Grain Thickness')
    f = MX.mx_wood(p, _mx_mean(ev, node, 'Radial Noise', 1.0),
                   _mx_mean(ev, node, 'Axial Noise', 1.0))
    return _pat_out(ev, node, f)


def n_mx_dent(ev, node):
    p = _mx_size_vec(ev, node)
    f = MX.mx_dent(p, _mx_mean(ev, node, 'Strength', 20.0),
                   int(_prop(node, 'iterations', 2)))
    return _pat_out(ev, node, f)


def n_mx_swirl(ev, node):
    p = _mx_tile_vec(ev, node)
    v = MX.mx_swirl(p, _mx_mean(ev, node, 'Center X', -0.5),
                    _mx_mean(ev, node, 'Center Y', -0.5),
                    _mx_mean(ev, node, 'Twist', 1.0),
                    _mx_mean(ev, node, 'Swirl Intensity', 2.0),
                    _mx_mean(ev, node, 'Swirl Amount', 1.0),
                    int(round(_mx_mean(ev, node, 'Constant Detail', 4.0))),
                    _mx_mean(ev, node, 'Color Contrast', 0.4),
                    float(_prop(node, 'seed', 0)))
    # Max's rule: the swirl colour by the UNCLAMPED value over the base,
    # the result clamped -- so the arms overshoot into pure colour
    base = ev.input(node, 'Base Color', RGBA)
    swirl = ev.input(node, 'Swirl Color', RGBA)
    col = np.clip(swirl * v[:, None] + base * (1.0 - v)[:, None], 0.0, 1.0)
    col[:, 3] = 1.0
    return {'Color': col.astype(np.float32),
            'Fac': np.clip(v, 0.0, 1.0).astype(np.float32)}


_PLANET_COLS = ('Water 1', 'Water 2', 'Water 3', 'Land 1', 'Land 2',
                'Land 3', 'Land 4', 'Land 5')


def n_mx_planet(ev, node):
    p = _mx_size_vec(ev, node, 'Continent Size')
    e = MX.mx_planet(p, _mx_mean(ev, node, 'Island Factor', 0.5))
    cols = [ev.input(node, nm, RGBA) for nm in _PLANET_COLS]
    col = MX.planet_colors(e, cols, _mx_mean(ev, node, 'Ocean %', 60.0),
                           bool(_prop(node, 'blend', False)))
    return {'Color': col, 'Elevation': e}


def n_mx_waves(ev, node):
    p = np.asarray(_tex_vector(ev, node, 'generated'), np.float32)
    f = MX.mx_waves(p, int(_prop(node, 'sets', 3)),
                    _mx_mean(ev, node, 'Wave Radius', 10.0),
                    _mx_mean(ev, node, 'Wave Len Min', 0.5),
                    _mx_mean(ev, node, 'Wave Len Max', 0.5),
                    _mx_mean(ev, node, 'Amplitude', 1.0),
                    _mx_mean(ev, node, 'Phase', 0.0),
                    bool(_prop(node, 'dist3d', True)),
                    int(_prop(node, 'seed', 30159)))
    return _pat_out(ev, node, f)


def n_mx_checker(ev, node):
    p = _mx_tile_vec(ev, node)
    return _pat_out(ev, node, MX.mx_checker(p, _mx_mean(ev, node, 'Soften', 0.0)))


def n_mx_tiles(ev, node):
    p = _mx_tile_vec(ev, node)
    pat = MX.TILE_PATTERNS.index(str(_prop(node, 'pattern', 'RUNNING'))) \
        if str(_prop(node, 'pattern', 'RUNNING')) in MX.TILE_PATTERNS else 1
    mask, tid, fade = MX.mx_tiles(
        p, pat, _mx_mean(ev, node, 'Horizontal Count', 4.0),
        _mx_mean(ev, node, 'Vertical Count', 4.0),
        _mx_mean(ev, node, 'Horizontal Gap', 0.5),
        _mx_mean(ev, node, 'Vertical Gap', 0.5),
        _mx_mean(ev, node, 'Line Shift', 0.5),
        _mx_mean(ev, node, 'Random Shift', 0.0),
        _mx_mean(ev, node, 'Holes', 0.0),
        _mx_mean(ev, node, 'Fade Variance', 0.05),
        _mx_mean(ev, node, 'Color Variance', 0.0),
        int(_prop(node, 'seed', 33862)))
    tile = ev.input(node, 'Tile Color', RGBA).copy()
    grout = ev.input(node, 'Grout Color', RGBA)
    tile[:, :3] *= fade[:, None]
    col = grout + (tile - grout) * mask[:, None]
    return {'Color': np.clip(col, 0.0, 1.0).astype(np.float32), 'Fac': mask,
            'Tile ID': tid}


def n_mx_gradient_ramp(ev, node):
    p = _mx_tile_vec(ev, node)
    kind = str(_prop(node, 'gradient_type', 'LINEAR'))
    k = MX.GRAD_TYPES.index(kind) if kind in MX.GRAD_TYPES else 3
    c = ev.ctx
    ndv = M.dot(M.normalize(np.asarray(c.N, np.float32)),
                -M.normalize(np.asarray(c.I, np.float32))).astype(np.float32)
    u = MX._mod(p[:, 0], 1.0)
    v = MX._mod(p[:, 1], 1.0)
    a = MX.mx_gradient_ramp(u, v, k, ndv, ev.input(node, 'Mapped', VALUE))
    pos = np.float32(min(max(_mx_mean(ev, node, 'Color 2 Position', 0.5), 1e-4), 1.0 - 1e-4))
    c1 = ev.input(node, 'Color 1', RGBA)
    c2 = ev.input(node, 'Color 2', RGBA)
    c3 = ev.input(node, 'Color 3', RGBA)
    t1 = np.clip(a / pos, 0.0, 1.0)[:, None]
    t2 = np.clip((a - pos) / (np.float32(1.0) - pos), 0.0, 1.0)[:, None]
    col = np.where(a[:, None] < pos, c1 + (c2 - c1) * t1, c2 + (c3 - c2) * t2)
    return {'Color': col.astype(np.float32), 'Fac': a}


def _mx_light_fac(ev, node):
    """Falloff's Shadow / Light: the Light Meter's Lambert sum against
    the lamp list (no exposure), averaged over RGB -- Max's IllumAccumulate."""
    out = n_u16_light_meter(ev, {'bl_idname': 'HALCYON_LightMeterNode',
                                 'inputs': [{'name': 'Exposure', 'default': 1.0}],
                                 'props': {'shadows': True}})
    col = out['Color']
    return ((col[:, 0] + col[:, 1] + col[:, 2]) / np.float32(3.0)).astype(np.float32)


def n_mx_falloff(ev, node):
    c = ev.ctx
    n = M.normalize(np.asarray(c.N, np.float32))
    view = -M.normalize(np.asarray(c.I, np.float32))
    d = str(_prop(node, 'direction', 'VIEW'))
    if d == 'WORLD_X':
        dv = np.zeros_like(n); dv[:, 0] = 1.0
    elif d == 'WORLD_Y':
        dv = np.zeros_like(n); dv[:, 1] = 1.0
    elif d == 'WORLD_Z':
        dv = np.zeros_like(n); dv[:, 2] = 1.0
    else:
        dv = view
    ndd = M.dot(n, dv).astype(np.float32)
    kind = str(_prop(node, 'falloff_type', 'PERP_PARALLEL'))
    extrapolate = bool(_prop(node, 'extrapolate', False))
    if kind == 'TOWARDS_AWAY':
        t = np.float32(1.0) - np.float32(0.5) * (ndd + np.float32(1.0))
    elif kind == 'FRESNEL':
        ior = np.maximum(ev.input(node, 'IOR', VALUE), 1.0).astype(np.float32)
        t = MX.max_fresnel(M.dot(n, view), ior)
    elif kind == 'SHADOW_LIGHT':
        t = _mx_light_fac(ev, node)
    elif kind == 'DISTANCE':
        near = ev.input(node, 'Near Distance', VALUE).astype(np.float32)
        far = ev.input(node, 'Far Distance', VALUE).astype(np.float32)
        dist = np.sqrt(((np.asarray(c.P, np.float32) - c.camera_pos[None, :]) ** 2).sum(axis=1)).astype(np.float32)
        span = far - near
        t = np.where(span != 0.0, (far - dist) / np.where(span != 0.0, span, 1.0),
                     np.float32(10000.0)).astype(np.float32)
        if not extrapolate:
            t = np.where(dist <= near, np.float32(1.0),
                         np.where(dist > far, np.float32(0.0), t)).astype(np.float32)
    else:
        t = np.float32(1.0) - np.abs(ndd)
    if not (kind == 'DISTANCE' and extrapolate):
        t = np.clip(t, 0.0, 1.0)
    t = t.astype(np.float32)
    front = ev.input(node, 'Front', RGBA)
    side = ev.input(node, 'Side', RGBA)
    return {'Color': (front + (side - front) * t[:, None]).astype(np.float32),
            'Fac': t}


def n_mx_mix(ev, node):
    fac = np.clip(ev.input(node, 'Mix Amount', VALUE), 0.0, 1.0)
    if _prop(node, 'use_curve', False):
        fac = MX.mix_curve(_mx_mean(ev, node, 'Lower', 0.3),
                           _mx_mean(ev, node, 'Upper', 0.7), fac)
    a = ev.input(node, 'Color 1', RGBA)
    b = ev.input(node, 'Color 2', RGBA)
    return {'Color': (a + (b - a) * fac[:, None]).astype(np.float32),
            'Fac': fac.astype(np.float32)}


def n_mx_rgbtint(ev, node):
    c = ev.input(node, 'Color', RGBA)
    r = ev.input(node, 'R Tint', RGBA)
    g = ev.input(node, 'G Tint', RGBA)
    b = ev.input(node, 'B Tint', RGBA)
    out = c.copy()
    out[:, :3] = (r[:, :3] * c[:, 0:1] + g[:, :3] * c[:, 1:2]
                  + b[:, :3] * c[:, 2:3])
    return {'Color': out.astype(np.float32)}


def n_mx_output(ev, node):
    """max_base_Output in Max's order: Level, Offset by alpha, Output
    Amount, Invert, Clamp, Alpha From RGB."""
    c = ev.input(node, 'Color', RGBA).copy()
    level = ev.input(node, 'RGB Level', VALUE)[:, None]
    offset = ev.input(node, 'RGB Offset', VALUE)[:, None]
    amount = ev.input(node, 'Output Amount', VALUE)[:, None]
    rgb = c[:, :3] * level + offset * c[:, 3:4]
    alpha = c[:, 3:4]
    rgb = rgb * amount
    alpha = alpha * amount
    if _prop(node, 'invert', False):
        rgb = 1.0 - rgb
    if _prop(node, 'clamp', False):
        rgb = np.clip(rgb, 0.0, 1.0)
        alpha = np.clip(alpha, 0.0, 1.0)
    if _prop(node, 'alpha_from_rgb', False):
        alpha = (rgb[:, 0:1] + rgb[:, 1:2] + rgb[:, 2:3]) / 3.0
    c[:, :3] = rgb
    c[:, 3:4] = alpha
    fac = rgb[:, 0] * 0.2126 + rgb[:, 1] * 0.7152 + rgb[:, 2] * 0.0722
    return {'Color': c.astype(np.float32), 'Fac': fac.astype(np.float32)}


def n_mx_mask(ev, node):
    m = np.clip(ev.input(node, 'Mask', VALUE), 0.0, 1.0)
    if _prop(node, 'invert_mask', False):
        m = 1.0 - m
    c = ev.input(node, 'Map', RGBA).copy()
    c *= m[:, None]
    return {'Color': c.astype(np.float32), 'Alpha': m.astype(np.float32)}


def n_mx_rgbmultiply(ev, node):
    a = ev.input(node, 'Color 1', RGBA)
    b = ev.input(node, 'Color 2', RGBA)
    out = a * b
    mode = str(_prop(node, 'alpha_from', 'MULTIPLY'))
    alpha = a[:, 3] if mode == 'MAP1' else (b[:, 3] if mode == 'MAP2'
                                            else a[:, 3] * b[:, 3])
    out[:, 3] = alpha
    return {'Color': out.astype(np.float32), 'Alpha': alpha.astype(np.float32)}


def n_mx_coords(ev, node):
    c = ev.ctx
    src = str(_prop(node, 'source', 'MAP_CHANNEL'))
    if ev.has_link(node, 'Vector'):
        v = ev.input(node, 'Vector', VECTOR)
    elif src == 'OBJECT_XYZ':
        v = c.generated
    elif src == 'WORLD_XYZ':
        v = c.P
    elif src == 'SCREEN':
        v = np.zeros((c.n, 3), np.float32)
        if c.px is not None and c.width:
            v[:, 0] = (c.px + 0.5) / c.width
            v[:, 1] = (c.py + 0.5) / c.height
    else:
        v = np.concatenate([c.uv, np.zeros((c.n, 1), np.float32)], 1)
    v = np.asarray(v, np.float32)
    u = (v[:, 0] + _mx_mean(ev, node, 'Offset U', 0.0) - 0.5) \
        * _mx_mean(ev, node, 'Tiling U', 1.0) + 0.5
    w = (v[:, 1] + _mx_mean(ev, node, 'Offset V', 0.0) - 0.5) \
        * _mx_mean(ev, node, 'Tiling V', 1.0) + 0.5
    ang = np.float32(_mx_mean(ev, node, 'Angle W', 0.0)) * np.float32(0.0174532924)
    ca, sa = np.float32(np.cos(ang)), np.float32(np.sin(ang))
    du, dw = (u - 0.5).astype(np.float32), (w - 0.5).astype(np.float32)
    u = du * ca - dw * sa + 0.5
    w = du * sa + dw * ca + 0.5
    if _prop(node, 'mirror_u', False):
        t = np.mod(u, 2.0)
        u = np.where(t < 1.0, t, 2.0 - t)
    if _prop(node, 'mirror_v', False):
        t = np.mod(w, 2.0)
        w = np.where(t < 1.0, t, 2.0 - t)
    return {'Vector': np.stack([u, w, v[:, 2]], 1).astype(np.float32)}


# R243: the remaining maps -- Gradient, the Composite map, Color
# Correction, Vertex Color and the 3D Coordinates rollout.

def n_mx_gradient(ev, node):
    p = _mx_tile_vec(ev, node)
    u = MX._mod(p[:, 0], 1.0)
    v = MX._mod(p[:, 1], 1.0)
    amount = _mx_mean(ev, node, 'Noise Amount', 0.0)
    if amount > 0.0:
        size = _mx_mean(ev, node, 'Noise Size', 1.0)
        size1 = np.float32(0.0) if size == 0.0 else np.float32(20.0 / size)
        q = np.stack([u * size1 + np.float32(1.0), v * size1 + np.float32(1.0),
                      np.full(u.shape[0], np.float32(_mx_mean(ev, node, 'Noise Phase', 0.0)),
                              np.float32)], 1).astype(np.float32)
        kind = {'REGULAR': 0, 'FRACTAL': 1, 'TURBULENCE': 2}.get(
            str(_prop(node, 'kind', 'REGULAR')), 0)
        levels = min(max(_mx_mean(ev, node, 'Noise Levels', 4.0), 1.0), 10.0)
        noise = MX.mx_gradient_noise(q, kind, levels,
                                     _mx_mean(ev, node, 'Threshold Low', 0.0),
                                     _mx_mean(ev, node, 'Threshold High', 1.0),
                                     _mx_mean(ev, node, 'Threshold Smooth', 0.0))
    else:
        amount = 0.0
        noise = np.zeros(u.shape[0], np.float32)
    shape = 1 if str(_prop(node, 'shape', 'LINEAR')) == 'RADIAL' else 0
    a = MX.mx_gradient(u, v, shape, amount, noise)
    pos = min(max(_mx_mean(ev, node, 'Color 2 Position', 0.5), 0.0), 1.0)
    col = MX.gradient_colors(a, pos, ev.input(node, 'Color 1', RGBA),
                             ev.input(node, 'Color 2', RGBA),
                             ev.input(node, 'Color 3', RGBA))
    return {'Color': col, 'Fac': a}


def n_mx_composite_map(ev, node):
    res = np.zeros((ev.n, 4), np.float32)
    for k in range(1, 6):
        name = f'Layer {k}'
        if k > 1 and not ev.has_link(node, name):
            continue                       # Max's empty slot
        opacity = _mx_mean(ev, node, f'Opacity {k}', 100.0)
        if opacity == 0.0:
            continue
        fg = ev.input(node, name, RGBA)
        mask = np.clip(ev.input(node, f'Mask {k}', VALUE), 0.0, 1.0).astype(np.float32)
        mode = str(_prop(node, f'blend{k}', 'NORMAL')) if k > 1 else 'NORMAL'
        m = MX.BLEND_MODES.index(mode) if mode in MX.BLEND_MODES else 0
        res = MX.composite_layer(res, fg, opacity, mask, m)
    res = MX.composite_finish(res)
    return {'Color': res, 'Alpha': res[:, 3].copy()}


_CC_PRESETS = {'NORMAL': (0, 1, 2, 3), 'MONO': (8, 8, 8, 3),
               'INVERT': (4, 5, 6, 3)}


def _mx_rewire(node):
    preset = str(_prop(node, 'channels', 'NORMAL'))
    if preset in _CC_PRESETS:
        return _CC_PRESETS[preset]
    out = []
    for key, dflt in (('rewire_r', 'RED'), ('rewire_g', 'GREEN'),
                      ('rewire_b', 'BLUE'), ('rewire_a', 'ALPHA')):
        v = str(_prop(node, key, dflt))
        out.append(MX.REWIRE.index(v) if v in MX.REWIRE else MX.REWIRE.index(dflt))
    return tuple(out)


def n_mx_color_correction(ev, node):
    c = ev.input(node, 'Color', RGBA)
    out = MX.color_correction(
        c, _mx_rewire(node),
        ev.input(node, 'Hue Shift', VALUE), ev.input(node, 'Saturation', VALUE),
        ev.input(node, 'Hue Tint', RGBA), ev.input(node, 'Strength', VALUE),
        str(_prop(node, 'lightness', 'STANDARD')) == 'ADVANCED',
        ev.input(node, 'Brightness', VALUE), ev.input(node, 'Contrast', VALUE),
        ev.input(node, 'Gain', VALUE), ev.input(node, 'Gamma', VALUE),
        ev.input(node, 'Pivot', VALUE), ev.input(node, 'Lift', VALUE))
    fac = ((out[:, 0] + out[:, 1] + out[:, 2]) / np.float32(3.0)).astype(np.float32)
    return {'Color': out, 'Fac': fac}


def n_mx_vertex_color(ev, node):
    c = ev.ctx
    name = str(_prop(node, 'layer_name', '') or '')
    col = c.attributes.get('col:' + name, c.vcol) if name else c.vcol
    col = to_color(col, c.n).astype(np.float32)
    if str(_prop(node, 'channel', 'VERTEX_COLOR')) == 'VERTEX_ALPHA':
        rgb = np.repeat(col[:, 3:4], 3, 1)
    else:
        rgb = col[:, :3]
    sub = str(_prop(node, 'sub_channel', 'ALL'))
    k = {'RED': 0, 'GREEN': 1, 'BLUE': 2}.get(sub)
    if k is not None:
        rgb = np.repeat(rgb[:, k:k + 1], 3, 1)
    out = np.concatenate([rgb, np.ones((c.n, 1), np.float32)], 1).astype(np.float32)
    fac = ((rgb[:, 0] + rgb[:, 1] + rgb[:, 2]) / np.float32(3.0)).astype(np.float32)
    return {'Color': out, 'Fac': fac}


def _mx_rot_x(v, ca, sa):
    return np.stack([v[:, 0], v[:, 1] * ca - v[:, 2] * sa,
                     v[:, 1] * sa + v[:, 2] * ca], 1).astype(np.float32)


def _mx_rot_y(v, ca, sa):
    return np.stack([v[:, 2] * sa + v[:, 0] * ca, v[:, 1],
                     v[:, 2] * ca - v[:, 0] * sa], 1).astype(np.float32)


def _mx_rot_z(v, ca, sa):
    return np.stack([v[:, 0] * ca - v[:, 1] * sa,
                     v[:, 0] * sa + v[:, 1] * ca, v[:, 2]], 1).astype(np.float32)


def _mx_xyz_trig(ev, node):
    """The three angles' cosines and sines, in float32 as the emitter
    bakes them."""
    out = []
    for axis in 'XYZ':
        ang = np.float32(_mx_mean(ev, node, f'Angle {axis}', 0.0)) * np.float32(0.0174532924)
        out.append((np.float32(np.cos(ang)), np.float32(np.sin(ang))))
    return out


def n_mx_xyz_coords(ev, node):
    c = ev.ctx
    src = str(_prop(node, 'xyz_source', 'OBJECT_XYZ'))
    if ev.has_link(node, 'Vector'):
        v = ev.input(node, 'Vector', VECTOR)
    elif src == 'WORLD_XYZ':
        v = c.P
    elif src == 'MAP_CHANNEL':
        v = np.concatenate([c.uv, np.zeros((c.n, 1), np.float32)], 1)
    elif src == 'VERTEX_COLOR':
        v = to_color(c.vcol, c.n)[:, :3]
    elif src == 'GENERATED':
        v = c.generated
    else:
        v = c.P
        if c.object_matrix_inv is not None:
            v = np.einsum('nij,nj->ni', c.object_matrix_inv[:, :3, :3], c.P) \
                + c.object_matrix_inv[:, :3, 3]
    v = np.asarray(v, np.float32)
    offs = np.tile(np.array([[_mx_mean(ev, node, 'Offset X', 0.0),
                              _mx_mean(ev, node, 'Offset Y', 0.0),
                              _mx_mean(ev, node, 'Offset Z', 0.0)]], np.float32), (c.n, 1))
    tile = np.array([_mx_mean(ev, node, 'Tiling X', 1.0),
                     _mx_mean(ev, node, 'Tiling Y', 1.0),
                     _mx_mean(ev, node, 'Tiling Z', 1.0)], np.float32)
    (cx, sx), (cy, sy), (cz, sz) = _mx_xyz_trig(ev, node)

    def turn(q):
        return _mx_rot_z(_mx_rot_y(_mx_rot_x(q, cx, sx), cy, sy), cz, sz)
    out = turn(v) * tile[None, :] + turn(offs)
    return {'Vector': out.astype(np.float32)}


def _mx_shader(ev, node, name):
    cl = ev.input(node, name, SHADER)
    return cl if isinstance(cl, Closure) else Closure()


def _mx_weighted(a, wa, b, wb):
    out = Closure()
    for kind, w, p in a.items:
        out.items.append((kind, w * wa, p))
    for kind, w, p in b.items:
        out.items.append((kind, w * wb, p))
    return out


def n_mx_blend(ev, node):
    fac = np.clip(ev.input(node, 'Mix Amount', VALUE), 0.0, 1.0)
    curve = bool(_prop(node, 'use_curve', False))
    if curve:
        fac = MX.mix_curve(_mx_mean(ev, node, 'Lower', 0.25),
                           _mx_mean(ev, node, 'Upper', 0.75), fac)
    fac = fac.astype(np.float32)
    one = _mx_shader(ev, node, 'Material 1')
    two = _mx_shader(ev, node, 'Material 2')
    # the factor the tree holds at an end drops a side (n_mix_shader)
    gone = dropped_inputs(ev.nodes, node)
    if gone:
        first = _input_index(node, 'Material 1') in gone
        side = one if first else two
        left = _dropped(side)
        if first:
            one = left
        else:
            two = left
        if curve and left is not side:
            # a master shader went with the dropped side. The curve reads
            # its ends from batch means of Lower and Upper, a float32 sum
            # away from the numbers themselves: the side the tree keeps
            # is kept at that end exactly, in every batch
            fac = np.full(ev.n, 1.0 if first else 0.0, np.float32)
    return {'Surface': _mx_weighted(one, 1.0 - fac, two, fac)}


def n_mx_doublesided(ev, node):
    t = np.clip(ev.input(node, 'Translucency', VALUE), 0.0, 1.0).astype(np.float32)
    # the geometric truth, not the raster flag: a face is toward the
    # camera when its STORED face normal points at the eye (the GPU
    # twin reads the same normal from hal_triaux)
    c = ev.ctx
    facing = M.dot(M.normalize(np.asarray(c.Ng, np.float32)),
                   -M.normalize(np.asarray(c.I, np.float32))) > 0.0
    wf = np.where(facing, 1.0 - t, t).astype(np.float32)
    return {'Surface': _mx_weighted(_mx_shader(ev, node, 'Facing'), wf,
                                    _mx_shader(ev, node, 'Back'), 1.0 - wf)}


def n_mx_topbottom(ev, node):
    n = M.normalize(np.asarray(ev.ctx.N, np.float32))
    up = (0.5 + 0.5 * n[:, 2]).astype(np.float32)
    pos = _mx_mean(ev, node, 'Position', 0.5)
    blend = max(_mx_mean(ev, node, 'Blend', 0.0), 0.0)
    tt = MX.mix_curve(pos - blend * 0.5, pos + blend * 0.5, up)
    return {'Surface': _mx_weighted(_mx_shader(ev, node, 'Top'), tt,
                                    _mx_shader(ev, node, 'Bottom'), 1.0 - tt)}


def n_mx_shellac(ev, node):
    k = np.maximum(ev.input(node, 'Color Blend', VALUE), 0.0).astype(np.float32)
    top = _mx_shader(ev, node, 'Shellac')
    if dropped_inputs(ev.nodes, node):
        top = _dropped(top)       # Color Blend held at 0: the Base alone
    return {'Surface': _mx_weighted(_mx_shader(ev, node, 'Base'), 1.0, top, k)}


def n_mx_composite(ev, node):
    result = _mx_shader(ev, node, 'Base')
    for i in (1, 2, 3, 4):
        layer = _mx_shader(ev, node, f'Material {i}')
        if not len(layer):
            continue
        amt = np.maximum(ev.input(node, f'Amount {i}', VALUE), 0.0).astype(np.float32)
        add = str(_prop(node, f'mode{i}', 'MIX')) == 'ADD'
        # (what dropped_inputs reads from the tree, by what is found
        # here: this layer's closure is not empty)
        held = _held_number(ev.nodes, node, f'Amount {i}')
        if held is not None:
            if held <= 0.0:
                layer = _dropped(layer)       # a layer held at Amount 0
            elif not add and held >= 1.0:
                # a Mix layer held at full Amount: everything under it
                # is weighed by 1 - 1
                result = _dropped(result)
        if add:
            result = _mx_weighted(result, 1.0, layer, np.minimum(amt, 2.0))
        else:
            a = np.minimum(amt, 1.0)
            result = _mx_weighted(result, 1.0 - a, layer, a)
    return {'Surface': result}



# ------------------------------------------------ R243: the Max materials
# Max's Standard and Raytrace materials as nodes: Max's controls in
# Max's units, converted here into the master's closure so both devices
# shade them through the "(3ds Max)" models. Percentages over 100,
# Orientation degrees to turns, the Self-Illumination lerp, Opacity
# Falloff by the view angle, the map amounts.

def _mx_pct(ev, node, ident, default):
    return (np.clip(_opt(ev, node, ident, VALUE, default), 0.0, 999.0)
            / np.float32(100.0)).astype(np.float32)


def _mx_socket_default(node, ident, fallback):
    for s in node.get('inputs', ()):
        if s.get('identifier') == ident or s.get('name') == ident:
            d = s.get('default')
            return fallback if d is None else d
    return fallback


def _mx_diffuse(ev, node, amount_pct):
    """Max's Diffuse map slot: the swatch, or the map lerped over it by
    the slot's Amount (lerpColorMap)."""
    base = ev.input(node, 'Diffuse Color', RGBA)
    amt = float(np.clip(amount_pct, 0.0, 100.0)) / 100.0
    if ev.has_link(node, 'Diffuse Color') and amt < 1.0:
        sw = coerce(_mx_socket_default(node, 'Diffuse Color', (0.588, 0.588, 0.588, 1.0)),
                    RGBA, ev.n)
        base = sw + np.float32(amt) * (base - sw)
    return base.astype(np.float32)


def _mx_ambient_level(ev, node, base, locked):
    """Max's Ambient colour as the master's ambient level: with the
    Ambient/Diffuse lock it is the diffuse (level 1); unlocked, the
    colour's intensity over the diffuse's (a scale, disclosed)."""
    if locked:
        return np.ones(ev.n, np.float32)
    amb = _opt(ev, node, 'Max Ambient', RGBA, (0.588, 0.588, 0.588, 1.0))
    ia = amb[:, :3].mean(axis=1)
    ib = np.maximum(base[:, :3].mean(axis=1), 1e-4)
    return np.clip(ia / ib, 0.0, 2.0).astype(np.float32)


def _mx_opacity_falloff(ev, node, opacity, direction, amount_pct):
    """max_GetEffOpacity: opacity (1 - amount d), d = |N.V| for In and
    1 - |N.V| for Out."""
    amt = np.clip(amount_pct, 0.0, 1.0)
    if not np.any(amt > 0.0):
        return opacity
    c = ev.ctx
    d = np.abs(M.dot(M.normalize(np.asarray(c.N, np.float32)),
                     -M.normalize(np.asarray(c.I, np.float32)))).astype(np.float32)
    if str(direction) == 'OUT':
        d = np.float32(1.0) - d
    return (opacity * (np.float32(1.0) - amt * d)).astype(np.float32)


def n_max_standard(ev, node):
    from ..nodes.max_nodes import MAX_MODEL_FOR
    p = node.get('props', {})
    stype = str(p.get('shader_type', 'BLINN'))
    model = 'WIREFRAME' if p.get('wire') else MAX_MODEL_FOR.get(stype, 'MAX_BLINN')
    base = _mx_diffuse(ev, node, float(p.get('diffuse_map_amount', 100)))
    si = np.clip(_mx_pct(ev, node, 'Max Self-Illum', 0.0), 0.0, 1.0)
    if p.get('self_illum_color'):
        emission = _opt(ev, node, 'Max Self-Illum Color', RGBA, (0, 0, 0, 1))[:, :3]
        color = base
    else:
        # Max: selfIllumOut = si diffuse; diffIllumOut *= 1 - si
        emission = (base[:, :3] * si[:, None]).astype(np.float32)
        color = base.copy()
        color[:, :3] = base[:, :3] * (np.float32(1.0) - si)[:, None]
    opacity = _mx_opacity_falloff(
        ev, node, np.clip(_mx_pct(ev, node, 'Max Opacity', 100.0), 0.0, 1.0),
        p.get('falloff', 'IN'), _mx_pct(ev, node, 'Max Falloff Amount', 0.0))
    kw = dict(
        color=color.astype(np.float32),
        diffuse_level=_mx_pct(ev, node, 'Max Diffuse Level', 100.0),
        spec_color=_opt(ev, node, 'Specular Color', RGBA, (0.9, 0.9, 0.9, 1.0)),
        spec_level=_mx_pct(ev, node, 'Max Specular Level', 0.0),
        glossiness=np.clip(_opt(ev, node, 'Glossiness', VALUE, 10.0), 0.0, 100.0),
        roughness=np.clip(_mx_pct(ev, node, 'Max Roughness', 0.0), 0.0, 1.0),
        ambient=_mx_ambient_level(ev, node, base, bool(p.get('ad_lock', True))),
        emission=emission.astype(np.float32),
        opacity=opacity,
        ior=np.maximum(_opt(ev, node, 'IOR', VALUE, 1.5), 1.0),
        anisotropy=np.clip(_mx_pct(ev, node, 'Max Anisotropy', 50.0), 0.0, 1.0),
        rotation=(_opt(ev, node, 'Max Orientation', VALUE, 0.0) / np.float32(360.0)).astype(np.float32),
        metallic=np.clip(_mx_pct(ev, node, 'Max Metalness', 0.0), 0.0, 1.0),
        soften=np.clip(_opt(ev, node, 'Soften', VALUE, 0.1), 0.0, 1.0),
        reflect=np.clip(_mx_pct(ev, node, 'Max Reflection', 0.0), 0.0, 1.0),
        reflect_color=_opt(ev, node, 'Reflection Color', RGBA, (1, 1, 1, 1)),
        translucency=np.zeros(ev.n, np.float32),
        spec_color2=_opt(ev, node, 'Specular Color 2', RGBA, (0.9, 0.9, 0.9, 1.0)),
        spec_level2=_mx_pct(ev, node, 'Max Specular Level 2', 0.0),
        glossiness2=np.clip(_opt(ev, node, 'Glossiness 2', VALUE, 25.0), 0.0, 100.0),
        anisotropy2=np.clip(_mx_pct(ev, node, 'Max Anisotropy 2', 0.0), 0.0, 1.0),
        rotation2=(_opt(ev, node, 'Max Orientation 2', VALUE, 0.0) / np.float32(360.0)).astype(np.float32),
        translucent_color=_opt(ev, node, 'Translucent Color', RGBA, (0, 0, 0, 1)),
        bump_strength=np.full(ev.n, float(p.get('bump_amount', 30)) / 30.0, np.float32),
        normal=ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None,
        model=model,
        faceted=bool(p.get('faceted', False)),
    )
    cl = Closure()
    cl.add('HALCYON', _w(ev), **kw)
    return {'Surface': cl, 'BSDF': cl}


def n_max_raytrace(ev, node):
    from ..nodes.max_nodes import MAX_MODEL_FOR
    p = node.get('props', {})
    stype = str(p.get('shader_type', 'PHONG'))
    model = MAX_MODEL_FOR.get(stype, 'MAX_PHONG')
    base = ev.input(node, 'Diffuse Color', RGBA)
    refl = _opt(ev, node, 'Max Reflect Color', RGBA, (0, 0, 0, 1))
    ri = np.clip(refl[:, :3].max(axis=1), 0.0, 1.0).astype(np.float32)
    rcol = np.ones_like(refl)
    nz = ri > 1e-6
    rcol[nz, :3] = refl[nz, :3] / ri[nz, None]
    transp = _opt(ev, node, 'Max Transparency', RGBA, (0, 0, 0, 1))
    ti = np.clip(transp[:, :3].mean(axis=1), 0.0, 1.0).astype(np.float32)
    amb = _opt(ev, node, 'Max Ambient', RGBA, (0, 0, 0, 1))
    ia = amb[:, :3].mean(axis=1)
    ib = np.maximum(base[:, :3].mean(axis=1), 1e-4)
    kw = dict(
        color=base.astype(np.float32),
        diffuse_level=_mx_pct(ev, node, 'Max Diffuse Level', 100.0),
        spec_color=_opt(ev, node, 'Specular Color', RGBA, (1, 1, 1, 1)),
        spec_level=_mx_pct(ev, node, 'Max Specular Level', 50.0),
        glossiness=np.clip(_opt(ev, node, 'Glossiness', VALUE, 40.0), 0.0, 100.0),
        roughness=np.clip(_mx_pct(ev, node, 'Max Roughness', 0.0), 0.0, 1.0),
        ambient=np.clip(ia / ib, 0.0, 2.0).astype(np.float32),
        emission=_opt(ev, node, 'Max Luminosity', RGBA, (0, 0, 0, 1))[:, :3].astype(np.float32),
        opacity=(np.float32(1.0) - ti).astype(np.float32),
        ior=np.maximum(_opt(ev, node, 'IOR', VALUE, 1.55), 1.0),
        anisotropy=np.clip(_mx_pct(ev, node, 'Max Anisotropy', 50.0), 0.0, 1.0),
        rotation=(_opt(ev, node, 'Max Orientation', VALUE, 0.0) / np.float32(360.0)).astype(np.float32),
        metallic=np.zeros(ev.n, np.float32),
        soften=np.clip(_opt(ev, node, 'Soften', VALUE, 0.1), 0.0, 1.0),
        reflect=ri,
        reflect_color=rcol.astype(np.float32),
        translucency=np.zeros(ev.n, np.float32),
        refraction=np.ones(ev.n, np.float32),
        bump_strength=np.full(ev.n, float(p.get('bump_amount', 30)) / 30.0, np.float32),
        normal=ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None,
        model=model,
        faceted=bool(p.get('faceted', False)),
    )
    cl = Closure()
    cl.add('HALCYON', _w(ev), **kw)
    return {'Surface': cl, 'BSDF': cl}


MAX_FUNCS = {
    'HALCYON_MaxNoiseNode': n_mx_noise,
    'HALCYON_MaxCellularNode': n_mx_cellular,
    'HALCYON_MaxSmokeNode': n_mx_smoke,
    'HALCYON_MaxSpeckleNode': n_mx_speckle,
    'HALCYON_MaxSplatNode': n_mx_splat,
    'HALCYON_MaxStuccoNode': n_mx_stucco,
    'HALCYON_MaxMarbleNode': n_mx_marble,
    'HALCYON_MaxPerlinMarbleNode': n_mx_perlin_marble,
    'HALCYON_MaxWoodNode': n_mx_wood,
    'HALCYON_MaxDentNode': n_mx_dent,
    'HALCYON_MaxGradientRampNode': n_mx_gradient_ramp,
    'HALCYON_MaxSwirlNode': n_mx_swirl,
    'HALCYON_MaxPlanetNode': n_mx_planet,
    'HALCYON_MaxWavesNode': n_mx_waves,
    'HALCYON_MaxCheckerNode': n_mx_checker,
    'HALCYON_MaxTilesNode': n_mx_tiles,
    'HALCYON_MaxFalloffNode': n_mx_falloff,
    'HALCYON_MaxMixNode': n_mx_mix,
    'HALCYON_MaxRGBTintNode': n_mx_rgbtint,
    'HALCYON_MaxOutputNode': n_mx_output,
    'HALCYON_MaxMaskNode': n_mx_mask,
    'HALCYON_MaxRGBMultiplyNode': n_mx_rgbmultiply,
    'HALCYON_MaxCoordsNode': n_mx_coords,
    'HALCYON_MaxGradientNode': n_mx_gradient,
    'HALCYON_MaxCompositeMapNode': n_mx_composite_map,
    'HALCYON_MaxColorCorrectionNode': n_mx_color_correction,
    'HALCYON_MaxVertexColorNode': n_mx_vertex_color,
    'HALCYON_MaxXYZCoordsNode': n_mx_xyz_coords,
    'HALCYON_MaxBlendNode': n_mx_blend,
    'HALCYON_MaxDoubleSidedNode': n_mx_doublesided,
    'HALCYON_MaxTopBottomNode': n_mx_topbottom,
    'HALCYON_MaxShellacNode': n_mx_shellac,
    'HALCYON_MaxCompositeNode': n_mx_composite,
    'HALCYON_MaxStandardNode': n_max_standard,
    'HALCYON_MaxRaytraceNode': n_max_raytrace,
}

# ------------------------------------------- named honesty for what is NOT

def _n_named(reason, outputs=None):
    """A node this renderer will not pretend to run: the evaluation names
    itself and WHY (surfacing in the render warnings), then produces the
    least-wrong neutral output instead of the generic passthrough."""
    def n(ev, node):
        ev.unsupported.add(f"{node.get('bl_idname', '?')} ({reason})")
        return outputs(ev, node) if outputs else ev.fallback(node)
    return n


#: R222: volume nodes are REAL now -- but only on the Material
#: Output's Volume socket, where the container marcher reads them.
#: Evaluated as a SURFACE they still shade nothing, and say why.
_NO_VOLUME = ('this is a VOLUME node -- link it to the Material '
              "Output's Volume socket and the mesh becomes a marched "
              'volume container (R222); it shades no surface')


def _n_empty_volume(ev, node):
    return {'Volume': Closure()}


#: R253: the Halo node is not a surface either -- its material's
#: vertices splat as billboard glows over the finished frame
#: (core/render._draw_halos, R191), on both devices
_NO_HALO = ('a halo material draws no faces: its vertices splat as '
            'billboard glows over the finished frame (R191/R253); the '
            'Halo output is an empty surface')


def _n_empty_halo(ev, node):
    return {'Halo': Closure()}


def _n_bevel_out(ev, node):
    nrm = ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') \
        else ev.ctx.N
    return {'Normal': nrm}


def _n_falloff_out(ev, node):
    s = ev.input(node, 'Strength', VALUE)
    return {'Quadratic': s, 'Linear': s, 'Constant': s}


# ------------------------------------------------------------- Halcyon nodes


def _opt(ev, node, name, kind, default):
    """Read a socket, or fall back if the node predates it.

    A material saved before an input existed has no such socket, and reading a
    missing one yields zero -- which for Edge Opacity meant every older material
    silently turned its silhouette invisible. Newer inputs must default to
    doing nothing.
    """
    for sock in node.get('inputs', ()):
        # R243: by display name OR identifier (the BI and Max material
        # nodes label their sockets their own way over master identifiers)
        if sock.get('name') == name or sock.get('identifier') == name:
            return ev.input(node, name, kind)
    n = ev.n
    if kind == RGBA:
        out = np.ones((n, 4), np.float32)
        out[:, :3] = np.asarray(default, np.float32)[:3]
        return out
    return np.full(n, float(default), np.float32)


#: blend-menu identifiers -> the integer codes the shading code decodes.
#: 0 is always the pre-1.38 behaviour: Add for fresnel/rim, Mix for matcap
_LAYER_BLEND_CODE = {'ADD': 0.0, 'MIX': 1.0, 'MULTIPLY': 2.0, 'SCREEN': 3.0}
_MATCAP_BLEND_CODE = {'MIX': 0.0, 'ADD': 1.0, 'MULTIPLY': 2.0, 'SCREEN': 3.0}


def n_halcyon_shader(ev, node):
    p = node.get('props', {})
    model = p.get('model', 'PHONG')
    cl = Closure()

    # Vertex colour blends over the diffuse input rather than sitting beside
    # it. An unlinked socket reads the mesh's own colour attribute, because in
    # the packages that had this a vertex colour was a property of the model,
    # not something you routed through a graph.
    base = ev.input(node, 'Diffuse Color', RGBA)
    vmix = np.clip(_opt(ev, node, 'Vertex Color Mix', VALUE, 0.0), 0.0, 1.0)
    if np.any(vmix > 0.0):
        if ev.has_link(node, 'Vertex Color'):
            vcol = ev.input(node, 'Vertex Color', RGBA)
        else:
            mesh_col = getattr(ev.ctx, 'vcol', None)
            vcol = (coerce(mesh_col, RGBA, ev.n) if mesh_col is not None
                    else coerce((1.0, 1.0, 1.0, 1.0), RGBA, ev.n))
        base = base + (vcol - base) * vmix[:, None]

    kw = dict(
        color=base,
        diffuse_level=ev.input(node, 'Diffuse Level', VALUE),
        spec_color=ev.input(node, 'Specular Color', RGBA),
        spec_level=ev.input(node, 'Specular Level', VALUE),
        glossiness=ev.input(node, 'Glossiness', VALUE),
        roughness=ev.input(node, 'Roughness', VALUE),
        ambient=ev.input(node, 'Ambient', VALUE),
        emission=ev.input(node, 'Self-Illumination', RGBA),
        opacity=ev.input(node, 'Opacity', VALUE),
        ior=ev.input(node, 'IOR', VALUE),
        anisotropy=ev.input(node, 'Anisotropy', VALUE),
        rotation=ev.input(node, 'Anisotropic Rotation', VALUE),
        # R243: the Max Multi-Layer's second highlight, the Max
        # Translucent's colour (absent on a node saved before them)
        spec_color2=_opt(ev, node, 'Specular Color 2', RGBA, (0.9, 0.9, 0.9)),
        spec_level2=_opt(ev, node, 'Specular Level 2', VALUE, 0.0),
        glossiness2=_opt(ev, node, 'Glossiness 2', VALUE, 25.0),
        anisotropy2=_opt(ev, node, 'Anisotropy 2', VALUE, 0.0),
        rotation2=_opt(ev, node, 'Anisotropic Rotation 2', VALUE, 0.0),
        translucent_color=_opt(ev, node, 'Translucent Color', RGBA, (0, 0, 0)),
        metallic=ev.input(node, 'Metalness', VALUE),
        soften=ev.input(node, 'Soften', VALUE),
        reflect=ev.input(node, 'Reflection', VALUE),
        translucency=ev.input(node, 'Translucency', VALUE),
        fresnel=_opt(ev, node, 'Fresnel', VALUE, 0.0),
        fresnel_power=_opt(ev, node, 'Fresnel Power', VALUE, 3.0),
        fresnel_color=_opt(ev, node, 'Fresnel Color', RGBA, (1, 1, 1)),
        rim_color=_opt(ev, node, 'Rim Light', RGBA, (1, 1, 1)),
        rim=_opt(ev, node, 'Rim Amount', VALUE, 0.0),
        rim_power=_opt(ev, node, 'Rim Power', VALUE, 3.0),
        matcap=_opt(ev, node, 'Matcap', RGBA, (0, 0, 0)),
        matcap_blend=_opt(ev, node, 'Matcap Blend', VALUE, 0.0),
        reflect_color=_opt(ev, node, 'Reflection Color', RGBA, (1, 1, 1)),
        edge_opacity=_opt(ev, node, 'Edge Opacity', VALUE, 1.0),
        backface_color=_opt(ev, node, 'Backface Color', RGBA, (0, 0, 0)),
        backface_mix=_opt(ev, node, 'Backface Mix', VALUE, 0.0),
        sheen=_opt(ev, node, 'Sheen', VALUE, 0.0),
        sheen_color=_opt(ev, node, 'Sheen Color', RGBA, (1, 1, 1)),
        sheen_roughness=_opt(ev, node, 'Sheen Roughness', VALUE, 0.3),
        # R251 lighting: the period finish dials (F006, F019-F021)
        fog_burn=_opt(ev, node, 'Fog Burn-Through', VALUE, 0.0),
        fog_bias=_opt(ev, node, 'Fog Bias', VALUE, 0.0),
        fog_bank=_opt(ev, node, 'Fog Bank', VALUE, 0.0),
        brilliance=_opt(ev, node, 'Brilliance', VALUE, 1.0),
        crand=_opt(ev, node, 'Crand', VALUE, 0.0),
        pov_metallic=_opt(ev, node, 'Metallic (POV)', VALUE, 0.0),
        bump_strength=_opt(ev, node, 'Bump Strength', VALUE, 1.0),
        refraction=_opt(ev, node, 'Refraction Amount', VALUE, 1.0),
        toon_size=ev.input(node, 'Toon Size', VALUE),
        toon_smooth=ev.input(node, 'Toon Smooth', VALUE),
        # Toon Steps is a node property rather than a socket -- it is a count,
        # and a count has no business being a float someone can plug a texture
        # into. It still has to reach the surface, which for four releases it
        # did not: the shading code read the default 2 whatever the node said.
        toon_steps=float(p.get('toon_steps', 2) or 2),
        # the silhouette cheats' blend menus: node properties like Toon
        # Steps (a mode has no business being a socket), packed as the
        # small integers apply_surface_effects and the GPU pass decode
        fresnel_blend=float(_LAYER_BLEND_CODE.get(
            str(p.get('fresnel_blend', 'ADD')), 0.0)),
        rim_blend=float(_LAYER_BLEND_CODE.get(
            str(p.get('rim_blend', 'ADD')), 0.0)),
        matcap_mode=float(_MATCAP_BLEND_CODE.get(
            str(p.get('matcap_mode', 'MIX')), 0.0)),
        normal=ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None,
        model=model,
        # R242: Max's Faceted -- the face normal replaces the shading
        # normal for this material (closure_to_surface reads it)
        faceted=bool(p.get('faceted', False)),
    )
    cl.add('HALCYON', _w(ev), **kw)
    return {'Surface': cl, 'BSDF': cl}


def console_albedo(ev, node, base):
    """R252: the Console node's per-pixel colour -- the vertex colour as
    the material where the type says so, RenderWare's dual-texture pass
    over the base (modulate / add / alpha, the rpMATFXEFFECTDUAL blend
    pairs). Shared by the CPU evaluator and the GPU emitter's twin
    (gpu/emit.e_console_shader writes the same arithmetic)."""
    from .console import resolve
    p = node.get('props', {})
    res = resolve(p)
    n = ev.n

    def _vcol():
        # the mesh's own colour attribute when it has one; else the
        # socket's value (a flat vertex colour for an unpainted mesh --
        # the GPU emitter reads the same socket when the G-buffer
        # carries no colour layer)
        if ev.has_link(node, 'Vertex Color'):
            return ev.input(node, 'Vertex Color', RGBA)
        mesh_col = getattr(ev.ctx, 'vcol', None)
        if mesh_col is not None and getattr(ev.ctx, 'has_vcol', True):
            return coerce(mesh_col, RGBA, n)
        return _opt(ev, node, 'Vertex Color', RGBA, (1.0, 1.0, 1.0))

    # R253 (review): a linked texture stays. The vertex colour replaces
    # the MATERIAL colour on every machine that reads it (GX_SRC_VTX, the
    # N64's shade with G_LIGHTING off, Model 3's fixed shading, D3D's
    # COLORVERTEX) and the texture still modulates it; replacing the
    # textured albedo dropped the texture. An unlinked Diffuse Color IS
    # the material colour, so there the lerp replaces as before.
    tex_linked = ev.has_link(node, 'Diffuse Color') and not res['untextured']

    def _mix(b, vm):
        vc = _vcol()
        if not tex_linked:
            return b + (vc - b) * vm
        t1 = vc[:, :3] - np.float32(1.0)
        t2 = t1 * vm
        t3 = np.float32(1.0) + t2
        out = np.array(b, np.float32, copy=True)
        out[:, :3] = b[:, :3] * t3
        return out

    if res['vmix'] is not None:
        base = _mix(base, np.float32(res['vmix']))
    else:
        vmix = np.clip(_opt(ev, node, 'Vertex Color Mix', VALUE, 0.0), 0.0, 1.0)
        if np.any(vmix > 0.0):
            base = _mix(base, vmix[:, None])
    cmb = res['combine']
    if cmb.get('rw_matfx') == 'DUAL' and ev.has_link(node, 'Dual Texture'):
        dual = ev.input(node, 'Dual Texture', RGBA)
        mode = str(cmb.get('rw_dual', 'MODULATE'))
        rgb = base[:, :3]
        if mode == 'ADD':
            rgb = np.minimum(rgb + dual[:, :3], 1.0)
        elif mode == 'ALPHA':
            a = np.clip(dual[:, 3:4], 0.0, 1.0)
            rgb = rgb * (1.0 - a) + dual[:, :3] * a
        else:
            rgb = rgb * dual[:, :3]
        base = np.concatenate([rgb.astype(np.float32), base[:, 3:4]], axis=1)
    return base.astype(np.float32)


def n_console_shader(ev, node):
    """R252: the Console Emulation Shader -- a machine, one of its shader
    types and the options its polygon attribute word carried, resolved
    (core/console.resolve) to an engine model plus the light-loop fields
    the master shader never had: fixed shading, the machine's light
    limit, the per-material viewer axis, GX's channel functions, Model
    3's sun clamp, the polygon alpha steps, RenderWare's prelight. The
    sockets it shares with the master shader land on the same closure
    keys, so every road downstream (the corner road, the combines, the
    GPU bake) reads one vocabulary."""
    from .console import resolve
    p = node.get('props', {})
    res = resolve(p)
    cl = Closure()
    n = ev.n
    if res['untextured']:
        # G_CC_SHADE: the texture chain dropped, the socket's own flat
        # colour read instead
        sock = next((sk for sk in node.get('inputs', ())
                     if sk.get('name') == 'Diffuse Color'), None)
        dv = (sock or {}).get('default') if sock else None
        base0 = coerce(dv if dv is not None else (0.8, 0.8, 0.8, 1.0),
                       RGBA, n)
    else:
        base0 = ev.input(node, 'Diffuse Color', RGBA)
    base = console_albedo(ev, node, base0)
    gloss = ev.input(node, 'Glossiness', VALUE)
    if res['gloss'] is not None:
        gloss = np.full(n, float(res['gloss']), np.float32)
    spec_level = ev.input(node, 'Specular Level', VALUE)
    if res['spec_level'] is not None:
        spec_level = np.full(n, float(res['spec_level']), np.float32)
    opacity = ev.input(node, 'Opacity', VALUE)
    if res['opacity'] is not None:
        opacity = np.full(n, float(res['opacity']), np.float32)
    # RenderWare's prelight: the vertex colour (or the Prelit Color
    # chain), blended toward the night colour by Night Blend (GTA San
    # Andreas's extra vertex colours plugin)
    prelit = None
    if res['prelit'] is not None:
        if ev.has_link(node, 'Prelit Color'):
            prelit = ev.input(node, 'Prelit Color', RGBA)[:, :3]
        else:
            # the mesh's colour attribute is the prelight (RenderWare's
            # own storage); an unpainted mesh takes the socket's value
            mesh_col = getattr(ev.ctx, 'vcol', None)
            if not getattr(ev.ctx, 'has_vcol', True):
                mesh_col = None
            prelit = (coerce(mesh_col, RGBA, n)[:, :3] if mesh_col is not None
                      else _opt(ev, node, 'Prelit Color', RGBA,
                                (1.0, 1.0, 1.0))[:, :3])
        nb = np.clip(_opt(ev, node, 'Night Blend', VALUE, 0.0), 0.0, 1.0)
        if np.any(nb > 0.0):
            night = _opt(ev, node, 'Night Color', RGBA, (0.2, 0.2, 0.3))[:, :3]
            prelit = prelit + (night - prelit) * nb[:, None]
    cmb = res['combine']
    fx = str(cmb.get('rw_matfx', 'NONE'))
    env_on = fx in ('ENVMAP', 'BUMPENVMAP')
    kw = dict(
        color=base,
        diffuse_level=ev.input(node, 'Diffuse Level', VALUE),
        spec_color=ev.input(node, 'Specular Color', RGBA),
        spec_level=spec_level,
        glossiness=gloss,
        ambient=ev.input(node, 'Ambient', VALUE),
        emission=ev.input(node, 'Self-Illumination', RGBA),
        opacity=opacity,
        soften=_opt(ev, node, 'Soften', VALUE, 0.0),
        reflect=_opt(ev, node, 'Reflection', VALUE, 0.0),
        reflect_color=_opt(ev, node, 'Reflection Color', RGBA, (1, 1, 1)),
        # RenderWare's env map rides the matcap road, ADDED by its
        # coefficient (rpMatFXMaterialSetEnvMapCoefficient; the PS2 and
        # D3D env passes blend ONE / ONE)
        matcap=(_opt(ev, node, 'Env Map', RGBA, (0, 0, 0)) if env_on
                else coerce((0.0, 0.0, 0.0, 1.0), RGBA, n)),
        matcap_blend=(np.clip(_opt(ev, node, 'Env Map Coefficient', VALUE,
                                   0.0), 0.0, 1.0)
                      if env_on else np.zeros(n, np.float32)),
        matcap_mode=float(_MATCAP_BLEND_CODE['ADD']),
        fog_burn=_opt(ev, node, 'Fog Burn-Through', VALUE, 0.0),
        fog_bias=_opt(ev, node, 'Fog Bias', VALUE, 0.0),
        fog_bank=_opt(ev, node, 'Fog Bank', VALUE, 0.0),
        bump_strength=_opt(ev, node, 'Bump Strength', VALUE, 1.0),
        toon_size=_opt(ev, node, 'Toon Size', VALUE, 0.5),
        toon_smooth=np.zeros(n, np.float32),
        toon_steps=float(p.get('toon_steps', 2) or 2),
        edge_opacity=_opt(ev, node, 'Edge Opacity', VALUE, 1.0),
        normal=ev.input(node, 'Normal', VECTOR) if ev.has_link(node, 'Normal') else None,
        model=res['model'],
        fixed_shade=float(res['fixed_shade']),
        light_limit=float(res['light_limit']),
        axis_viewer=float(res['axis_viewer']),
        gx_diff_fn=float(res['gx_diff_fn']),
        gx_attn_fn=float(res['gx_attn_fn']),
        sun_clamp=float(res['sun_clamp']),
        alpha_steps=float(res['alpha_steps']),
        prelit_mode=(0.0 if res['prelit'] is None else
                     (2.0 if res['prelit'] == 'ONLY' else 1.0)),
    )
    if prelit is not None:
        kw['prelit'] = prelit.astype(np.float32)
    cl.add('HALCYON', _w(ev), **kw)
    return {'Surface': cl, 'BSDF': cl}


#: R221: the ramp LUT's sweep resolution -- 256 samples across the
#: light term, 16 rows down the row axis. Endpoint-mapped (u=0 is the
#: first texel, u=1 the last), so a ramp's ends land exactly.
ANIME_RAMP_W = 256
ANIME_RAMP_H = 16


def _programs_sig(programs):
    """R253 (review): the compiled Coded Shader programs a bake was
    handed, as a key: (graph id, language, source) of each, sorted. ()
    for none -- None and an empty dict alike, which is also what a spec
    baked before the key existed reads as."""
    return tuple(sorted(
        (str(k), str(getattr(p, 'lang', '')), str(getattr(p, 'source', '')))
        for k, p in (programs or {}).items()))


def _anime_ramp_sig(graph, images, programs=None):
    """A cheap fingerprint of everything that can change the baked
    ramp: the graph's nodes (arrays summarized), the pixels of any
    image the graph names and (R253 review) the Coded Shader programs
    the bake runs. Over-invalidation is harmless -- the bake is 4096
    samples.

    The programs are in it because the graph alone does not say what a
    Coded Shader of the chain reads: without its program the node reads
    zeros (n_halcyon_code), so a bake made by a caller that had none is
    a table of zeros, and under a graph-only key it was served to every
    later caller that had them. The node loop below also stops at the
    material's own tree -- a group node's inner nodes are not walked --
    while a program's key is its node's whole path, so a Coded Shader
    inside a group is in the fingerprint through its program."""
    bits = [('programs', _programs_sig(programs))]
    for nid in sorted((graph.get('nodes') or {})):
        nd = graph['nodes'][nid]
        props = []
        for k in sorted(nd.get('props', {})):
            v = nd['props'][k]
            if isinstance(v, np.ndarray):
                props.append((k, v.shape, round(float(v.sum()), 4)))
            else:
                props.append((k, str(v)))
            if k == 'image' and images and v in images:
                px = getattr(images[v], 'pixels', None)
                if px is None:
                    px = images[v]
                try:
                    a = np.asarray(px)
                    # R255 (second review): beside the sum of every 13th
                    # row -- rows 0 and 13 of a 16-row ramp image, so a
                    # ramp repainted in any other row kept the signature
                    # and both devices kept the old bake (1,024 of 4,096
                    # LUT texels) -- the exact digest of the image, taken
                    # once per prepared texture (mathx.held_digest)
                    props.append(('px', a.shape,
                                  round(float(a[::13].sum()), 3),
                                  M.held_digest(images[v], a)))
                except Exception:                               # noqa: BLE001
                    pass
        ins = tuple((s.get('name'), str(s.get('default')),
                     tuple(s.get('link') or ()))
                    for s in nd.get('inputs', ()))
        bits.append((nid, nd.get('bl_idname'), tuple(props), ins))
    return hash(tuple(bits))


#: R239: the SDF face-shadow bake's side (a square LUT swept over UV)
FACE_SDF_N = 256

#: R239: the face frame's axis menu -- object-space unit vectors
FACE_AXES = {
    'POS_X': (1.0, 0.0, 0.0), 'NEG_X': (-1.0, 0.0, 0.0),
    'POS_Y': (0.0, 1.0, 0.0), 'NEG_Y': (0.0, -1.0, 0.0),
    'POS_Z': (0.0, 0.0, 1.0), 'NEG_Z': (0.0, 0.0, -1.0),
}

#: the axis menus for the node's Face Forward / Face Up properties
FACE_AXIS_ITEMS = (
    ('POS_X', "+X", "The object's +X axis"),
    ('NEG_X', "-X", "The object's -X axis"),
    ('POS_Y', "+Y", "The object's +Y axis"),
    ('NEG_Y', "-Y", "The object's -Y axis (a Blender character built "
                    "facing the front view faces -Y)"),
    ('POS_Z', "+Z", "The object's +Z axis"),
    ('NEG_Z', "-Z", "The object's -Z axis"),
)


def _face_sdf_sample(lut, u, v):
    """R239: the face LUT, endpoint-mapped bilinear -- exactly
    _anime_ramp_sample's arithmetic on one channel, so the GPU's
    written-out twin reads the same texels the same way."""
    h, w = lut.shape[:2]
    fx = np.clip(u, 0.0, 1.0) * np.float32(w - 1)
    fy = np.clip(v, 0.0, 1.0) * np.float32(h - 1)
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    c00 = lut[y0, x0]
    c10 = lut[y0, x1]
    c01 = lut[y1, x0]
    c11 = lut[y1, x1]
    top = c00 + (c10 - c00) * tx
    bot = c01 + (c11 - c01) * tx
    return (top + (bot - top) * ty).astype(np.float32)


def face_frame(scene, mat_index, fwd_axis, up_axis):
    """R239: the face's frame for one material -- the FIRST object
    wearing it names it (the games' own arrangement: a face material
    is one head's), its world rotation columns normalised so a scaled
    rig keeps its directions. Returns (forward, up, right) float32
    unit rows, or None when nothing wears the material. right =
    normalize(cross(up, forward)), then up is squared back to
    normalize(cross(forward, right)) so a sheared rig cannot fold the
    frame."""
    mesh = getattr(scene, 'mesh', None)
    if mesh is None or getattr(mesh, 'mat_index', None) is None:
        return None
    sel = np.asarray(mesh.mat_index) == int(mat_index)
    if not sel.any():
        return None
    oi = 0
    if getattr(mesh, 'obj_index', None) is not None:
        oi = int(np.asarray(mesh.obj_index)[np.argmax(sel)])
    objs = getattr(scene, 'objects', None) or []
    mw = None
    if 0 <= oi < len(objs):
        mw = getattr(objs[oi], 'matrix_world', None)
    R3 = np.eye(3, dtype=np.float32) if mw is None \
        else np.asarray(mw, np.float32)[:3, :3]
    ln = np.sqrt((R3 * R3).sum(0))
    R3 = R3 / np.where(ln < 1e-12, 1.0, ln)[None, :]
    fwd = (R3 @ np.asarray(FACE_AXES.get(str(fwd_axis).upper(),
                                         FACE_AXES['NEG_Y']),
                           np.float32)).astype(np.float32)
    up = (R3 @ np.asarray(FACE_AXES.get(str(up_axis).upper(),
                                        FACE_AXES['POS_Z']),
                          np.float32)).astype(np.float32)
    rgt = np.cross(up, fwd).astype(np.float32)
    lr = float(np.sqrt((rgt * rgt).sum()))
    if lr < 1e-6:
        return None
    rgt = rgt / np.float32(lr)
    up2 = np.cross(fwd, rgt).astype(np.float32)
    lu = float(np.sqrt((up2 * up2).sum()))
    up2 = up2 / np.float32(max(lu, 1e-9))
    return (fwd, up2, rgt)


def bake_face_sdf(graph, images, settings=None, programs=None):
    """R239: the SDF face shadow's bake, on the ramp road's own
    pattern. Whatever feeds the Anime Shader's 'Face Shadow (SDF)'
    input -- the game's own face map, a gradient chain, anything -- is
    resolved ONCE into a (256,256) float LUT by sweeping UV across it
    (the red channel is the field), cached on the graph and keyed on
    the chain, its image pixels and its programs. The CPU lamp loop
    samples it, the GPU uploads the SAME texels.

    `programs` are the material's compiled Coded Shader programs, by
    graph id (R253 review: see bake_anime_ramp).

    Returns the {'lut', 'sig', 'programs'} spec, or None (and clears
    the cache) when no Anime Shader has a linked Face Shadow (SDF).
    """
    nodes = (graph or {}).get('nodes') or {}
    target = None
    for nd in nodes.values():
        if nd.get('bl_idname') != 'HALCYON_AnimeShaderNode':
            continue
        sock = next((s for s in nd.get('inputs', ())
                     if s.get('name') == 'Face Shadow (SDF)'), None)
        if sock is not None and sock.get('link'):
            target = nd
            break
    if target is None:
        if isinstance(graph, dict):
            graph.pop('__face_sdf_lut', None)
        return None
    cached = graph.get('__face_sdf_lut')
    psig = _programs_sig(programs)
    if not images and isinstance(cached, dict) and \
            cached.get('programs', ()) == psig:
        return cached
    sig = _anime_ramp_sig(graph, images or {}, programs)
    if isinstance(cached, dict) and cached.get('sig') == sig:
        return cached
    n = FACE_SDF_N * FACE_SDF_N
    ctx = ShadeContext(n)
    uu = np.tile(np.linspace(0.0, 1.0, FACE_SDF_N, dtype=np.float32),
                 FACE_SDF_N)
    vv = np.repeat(np.linspace(0.0, 1.0, FACE_SDF_N, dtype=np.float32),
                   FACE_SDF_N)
    ctx.uv[:, 0] = uu
    ctx.uv[:, 1] = vv
    ctx.uv2 = ctx.uv.copy()
    ctx.generated[:, 0] = uu
    ctx.generated[:, 1] = vv
    ctx.settings = settings
    # R253 (review): the material's programs (bake_anime_ramp says why)
    sub = GraphEvaluator(graph, ctx, images=images or {},
                         programs=programs)
    col = coerce(sub.input(target, 'Face Shadow (SDF)', RGBA), RGBA, n)
    lut = np.ascontiguousarray(
        col[:, 0].reshape(FACE_SDF_N, FACE_SDF_N).astype(np.float32))
    spec = {'lut': lut, 'sig': sig, 'programs': psig}
    graph['__face_sdf_lut'] = spec
    return spec


def bake_anime_ramp(graph, images, settings=None, programs=None):
    """R221: the ramp shading road's bake. Whatever feeds the Anime
    Shader's Shadow Ramp input -- an image of the game's own ramp
    texture, a ColorRamp, any chain -- is resolved ONCE into a
    (16,256,3) LUT by sweeping UV across it: u is the light term the
    lamp loop will look up, v the row. The LUT is cached on the graph
    and keyed on the chain, its image pixels and its programs, the CPU
    lamp loop samples it, and the GPU uploads the SAME texels -- the
    cookie doctrine applied to shading.

    `programs` are the material's compiled Coded Shader programs, by
    graph id (`Material.programs`, or the evaluator's own inside a
    shading pass). R253 (review): the bake's evaluator was built with
    none, and n_halcyon_code answers zeros for a node with no program
    -- a Coded Shader feeding the socket baked a table of zeros. Its
    inputs read the bake's context: the sweep as vUV (and as vUV2 and
    the xy of vObject), and ShadeContext's defaults for everything a
    table has none of -- no position, no normal, no ray, no pixel, the
    clock at frame 1.

    Returns the {'lut', 'sig', 'programs'} spec, or None (and clears
    the cache) when no Anime Shader has a linked Shadow Ramp.
    """
    nodes = (graph or {}).get('nodes') or {}
    target = None
    for nd in nodes.values():
        if nd.get('bl_idname') != 'HALCYON_AnimeShaderNode':
            continue
        sock = next((s for s in nd.get('inputs', ())
                     if s.get('name') == 'Shadow Ramp'), None)
        if sock is not None and sock.get('link'):
            target = nd
            break
    if target is None:
        if isinstance(graph, dict):
            graph.pop('__anime_ramp_lut', None)
        return None
    cached = graph.get('__anime_ramp_lut')
    psig = _programs_sig(programs)
    if not images and isinstance(cached, dict) and \
            cached.get('programs', ()) == psig:
        # a caller with no image dict (a bare plan road) must never
        # clobber a bake made with the real pixels -- the cached LUT is
        # the shared-texels contract between the devices. R253 (review):
        # as long as it was baked over the SAME programs; a table baked
        # over others (or over none: zeros) is not this caller's table
        return cached
    sig = _anime_ramp_sig(graph, images or {}, programs)
    if isinstance(cached, dict) and cached.get('sig') == sig:
        return cached
    n = ANIME_RAMP_W * ANIME_RAMP_H
    ctx = ShadeContext(n)
    uu = np.tile(np.linspace(0.0, 1.0, ANIME_RAMP_W, dtype=np.float32),
                 ANIME_RAMP_H)
    vv = np.repeat(((np.arange(ANIME_RAMP_H, dtype=np.float32) + 0.5)
                    / ANIME_RAMP_H), ANIME_RAMP_W)
    if str(target.get('props', {}).get('compat', 'GENERIC')) == 'SPARKING':
        # R246: Sparking! ZERO's GradientTexture is a 16x256 strip read
        # DOWN its V by the half-Lambert cosine -- white at the top
        # (lit), the tone bands below (the exported T_Tone* textures,
        # every column identical; the reconstruction samples it at
        # (0.5, 1 - N.L/2 - 0.5)). Blender loads it with the top row at
        # v=1, so the light term sweeps v here and the row (the 16
        # columns) sweeps u: the game's own texture drops in unrotated.
        uu, vv = vv, uu
    ctx.uv[:, 0] = uu
    ctx.uv[:, 1] = vv
    ctx.uv2 = ctx.uv.copy()
    ctx.generated[:, 0] = uu
    ctx.generated[:, 1] = vv
    ctx.settings = settings
    sub = GraphEvaluator(graph, ctx, images=images or {},
                         programs=programs)
    col = coerce(sub.input(target, 'Shadow Ramp', RGBA), RGBA, n)
    lut = np.ascontiguousarray(
        col[:, :3].reshape(ANIME_RAMP_H, ANIME_RAMP_W, 3)
        .astype(np.float32))
    spec = {'lut': lut, 'sig': sig, 'programs': psig}
    graph['__anime_ramp_lut'] = spec
    return spec


def n_anime_shader(ev, node):
    """R218: the anime/cel master shader.

    Two or three hard tone bands whose shadow COLOURS multiply the
    base, a stepped highlight, and a compatibility mode that decodes
    the texture conventions of the 3D-anime pipelines the field named.
    The channel semantics were taken from the shader recreations and
    modding documentation of those games (ArcSys ILM and SSS maps from
    the Xrd lineage; the HoYo lightmap conventions from PrimoToon's
    source; ZZZ from its modding guides). Kakarot is served by the
    ArcSys-lineage decode it descends from -- its exact channel dumps
    are not publicly documented, and the mode says so in its tooltip
    rather than inventing one. R246: Sparking! ZERO is decoded from
    the game's own material export (the MI parameter set, the T_Tone*
    strips, the character sheets): see the SPARKING branch below.

    Every decoded driver lands in the closure as an anime_* key, so
    the shading model itself is mode-blind -- and the master's whole
    silhouette bag (rim, fresnel, matcap, edge opacity) rides along
    unchanged because those keys are shared."""
    p = node.get('props', {})
    mode = str(p.get('compat', 'GENERIC'))
    cl = Closure()

    base = ev.input(node, 'Diffuse Color', RGBA)
    line = ev.input(node, 'Line Art', RGBA)
    game = ev.input(node, 'Game Texture', RGBA)
    det = ev.input(node, 'Detail Texture', RGBA)
    n = ev.n

    shadow1 = ev.input(node, 'Shadow 1 Color', RGBA)[:, :3]
    shadow2 = ev.input(node, 'Shadow 2 Color', RGBA)[:, :3]
    bias = ev.input(node, 'Shadow Bias', VALUE)
    spec_level = ev.input(node, 'Specular Level', VALUE)
    spec_size = ev.input(node, 'Specular Size', VALUE)
    mask = np.ones(n, np.float32)
    base_rgb = base[:, :3] * line[:, :3]

    if mode == 'SPARKING':
        # R246: the decode from the game's own material export (FModel:
        # the MI parameter set, the 16x256 T_Tone* strips, the character
        # sheets) read against the field's reconstruction of the master
        # material. No ILM map exists in this pipeline: the Game Texture
        # is Mask1, the greyscale line-art/detail sheet that MULTIPLIES
        # the flat Color1 (white neutral); the tone comes from
        # GradientTexture in Shadow Ramp, read down its height by the
        # half-Lambert cosine (see bake_anime_ramp). The Detail Texture
        # is not read in this mode.
        base_rgb = base_rgb * game[:, :3]
    elif mode in ('ARCSYS', 'DBFZ', 'KAKAROT'):
        # the Xrd lineage, from the recreations: ILM.r = specular
        # intensity, ILM.g = shadow bias (0.5 neutral), ILM.b =
        # highlight size, ILM.a = the drawn line art; the SSS map's
        # rgb is the first shadow tint
        mask = game[:, 0]
        bias = bias + (game[:, 1] * 2.0 - 1.0)
        spec_size = spec_size * np.clip(game[:, 2] * 2.0, 0.0, 2.0)
        base_rgb = base_rgb * game[:, 3:4]
        if ev.has_link(node, 'Detail Texture'):
            shadow1 = shadow1 * det[:, :3]
        if bool(p.get('use_vertex_ao', False)):
            vc = getattr(ev.ctx, 'vcol', None)
            if vc is not None:
                vr = coerce(vc, RGBA, n)[:, 0]
                # white is neutral; painted-down red forces the tone
                # into shadow, the Xrd occlusion convention (kept HERE,
                # before the lineage nudges, so a 1.81 file's float
                # order -- and its pixels -- do not move)
                bias = bias + (vr - 1.0) * 2.0
        if mode == 'KAKAROT':
            # the CC2 look sits a touch lighter and softer than the
            # fighters; a lineage tuning, stated in the tooltip
            bias = bias + 0.06
    elif mode == 'GENSHIN':
        # PrimoToon's decode: lightmap.r is the specular/metal mask
        # (0.9+ reads metal), .g the occlusion fed into the shadow
        # decision, .b the inverted highlight threshold, .a the
        # material id (per-row ramps do not travel to a two-tone node;
        # split materials as the game does and set the tones per part)
        mask = game[:, 0]
        bias = bias + (game[:, 1] - 0.5) * 2.0
        spec_size = spec_size * np.clip(1.03 - game[:, 2], 0.0, 1.0) \
            * 2.0
        metal = (game[:, 0] > 0.9).astype(np.float32)
        mask = mask + metal * 0.6
    elif mode == 'ZZZ':
        # the ZZZ modding guides: lightmap.r carries the shadow/
        # outline configuration, .g metallic, .b gloss; the material
        # map's .b is specular
        bias = bias + (game[:, 0] - 0.5) * 2.0
        mask = np.clip(game[:, 1] + det[:, 2], 0.0, 1.5)
        spec_size = spec_size * np.clip(game[:, 2] * 2.0, 0.0, 2.0)

    # R239: the vertex occlusion works under EVERY mode -- the GDC
    # talk's own words are "a channel from the Vertex Colors as an
    # offset on the Threshold", and a hand-painted model without any
    # game texture (mode GENERIC) is exactly where an artist paints it.
    # White is neutral; painted-down red forces the tone into shadow,
    # the Xrd occlusion convention. (Before R239 the checkbox only
    # worked under the ArcSys-lineage modes -- elsewhere it was a dial
    # that changed nothing, which the audit doctrine exists to forbid.
    # The ArcSys branch above keeps its own copy in its 1.62 float
    # order, so no old file's pixels move.)
    if bool(p.get('use_vertex_ao', False)) and \
            mode not in ('ARCSYS', 'DBFZ', 'KAKAROT'):
        vc = getattr(ev.ctx, 'vcol', None)
        if vc is not None:
            vr = coerce(vc, RGBA, n)[:, 0]
            bias = bias + (vr - 1.0) * 2.0

    emission = ev.input(node, 'Self-Illumination', RGBA)[:, :3] \
        * ev.input(node, 'Emission Strength', VALUE)[:, None]
    if bool(p.get('emission_alpha', False)):
        # the HoYo convention: the base texture's alpha is the
        # emission mask
        emission = emission + base_rgb * np.clip(
            base[:, 3] - 0.03, 0.0, 1.0)[:, None] \
            * ev.input(node, 'Emission Strength', VALUE)[:, None]

    tones = 3.0 if str(p.get('tones', 'TWO')) == 'THREE' else 2.0

    # R221: the ramp shading road. A linked Shadow Ramp bakes to a LUT
    # (see bake_anime_ramp) and REPLACES the tone sliders in the lamp
    # loop: the shadow side, the transition and the lit side all come
    # from the ramp itself, sampled by the light term. The Ramp Row
    # socket picks the row; under GENSHIN with a Game Texture and no
    # explicit row, the texture's alpha -- the material id, exactly
    # where the game keeps it -- picks the row instead.
    # R239: the SDF face shadow -- the anime face's DRAWN terminator.
    # A linked Face Shadow (SDF) map replaces the lambert wrap in the
    # lamp loop's band input: the map's field against the key's
    # horizontal angle about the face's own frame, mirrored across the
    # face's centre line for the other side, the games' convention
    # (Guilty Gear's and the HoYo titles'). Both u and 1-u are sampled
    # here once; the lamp loop picks a side per light.
    face_spec = None
    if ev.has_link(node, 'Face Shadow (SDF)'):
        face_spec = bake_face_sdf(ev.graph, ev.images,
                                  getattr(ev.ctx, 'settings', None),
                                  ev.programs)
    if face_spec is not None:
        lut_f = face_spec['lut']
        uu_f = np.clip(ev.ctx.uv[:, 0], 0.0, 1.0)
        vv_f = np.clip(ev.ctx.uv[:, 1], 0.0, 1.0)
        face_val = np.stack([
            _face_sdf_sample(lut_f, uu_f, vv_f),
            _face_sdf_sample(lut_f, np.float32(1.0) - uu_f, vv_f)], 1)
        face = {'on': True, 'val': face_val,
                'fwd_axis': str(p.get('face_forward', 'NEG_Y')),
                'up_axis': str(p.get('face_up', 'POS_Z')),
                'frame': None}
    else:
        face = None

    ramp_spec = None
    row = None
    if ev.has_link(node, 'Shadow Ramp'):
        ramp_spec = bake_anime_ramp(ev.graph, ev.images,
                                    getattr(ev.ctx, 'settings', None),
                                    ev.programs)
    if ramp_spec is not None:
        if ev.has_link(node, 'Ramp Row'):
            row = ev.input(node, 'Ramp Row', VALUE)
        elif mode == 'GENSHIN' and ev.has_link(node, 'Game Texture'):
            row = game[:, 3]
        else:
            row = _opt(ev, node, 'Ramp Row', VALUE, 0.0)

    kw = dict(
        color=np.concatenate([base_rgb, base[:, 3:4]], 1),
        diffuse_level=np.ones(n, np.float32),
        spec_color=ev.input(node, 'Specular Color', RGBA),
        spec_level=spec_level,
        glossiness=np.full(n, 25.0, np.float32),
        ambient=ev.input(node, 'Ambient', VALUE),
        emission=emission,
        opacity=ev.input(node, 'Opacity', VALUE),
        anime_shadow1=shadow1,
        anime_shadow2=shadow2,
        anime_th1=ev.input(node, 'Shadow 1 Threshold', VALUE),
        anime_soft1=np.maximum(
            ev.input(node, 'Shadow 1 Softness', VALUE), 1e-4),
        anime_th2=ev.input(node, 'Shadow 2 Threshold', VALUE),
        anime_soft2=np.maximum(
            ev.input(node, 'Shadow 2 Softness', VALUE), 1e-4),
        anime_bias=bias,
        anime_tones=np.full(n, tones, np.float32),
        anime_spec_size=spec_size,
        anime_sharp=np.maximum(
            ev.input(node, 'Specular Sharpness', VALUE), 1e-4),
        anime_mask=mask,
        anime_gain=_opt(ev, node, 'Light Response', VALUE, 1.0),
        # R229: the 80s additions -- every socket optional, so a
        # material saved before them shades exactly as it did
        anime_shine=np.clip(_opt(ev, node, 'Hair Shine', VALUE, 0.0),
                            0.0, 1.0),
        anime_shine_color=_opt(ev, node, 'Hair Shine Color', RGBA,
                               (1, 1, 1))[:, :3],
        anime_shine_h=_opt(ev, node, 'Hair Shine Height', VALUE, 0.78),
        anime_shine_w=np.maximum(
            _opt(ev, node, 'Hair Shine Width', VALUE, 0.06), 1e-4),
        anime_shine_wave=_opt(ev, node, 'Hair Shine Wave', VALUE, 0.03),
        anime_shine_waves=_opt(ev, node, 'Hair Shine Waves', VALUE, 6.0),
        anime_shine_soft=np.maximum(
            _opt(ev, node, 'Hair Shine Softness', VALUE, 0.01), 1e-4),
        anime_shine_second=np.maximum(
            _opt(ev, node, 'Hair Shine Second', VALUE, 0.0), 0.0),
        # R241: the hair pass -- shape, phase, follow, the second tint
        anime_shine_shape=float(_HAIR_SHAPE_CODE.get(
            str(p.get('hair_shine_shape', 'SMOOTH')).upper(), 0.0)),
        anime_shine_angle=_opt(ev, node, 'Hair Shine Angle', VALUE, 0.0),
        anime_shine_follow=np.clip(
            _opt(ev, node, 'Hair Shine Follow', VALUE, 0.0), 0.0, 1.0),
        anime_shine_color2=_opt(ev, node, 'Hair Shine Second Color',
                                RGBA, (1, 1, 1))[:, :3],
        anime_air=np.clip(_opt(ev, node, 'Airbrush', VALUE, 0.0), 0.0, 1.0),
        anime_air_color=_opt(ev, node, 'Airbrush Color', RGBA,
                             (0.82, 0.62, 0.62))[:, :3],
        anime_air_width=np.maximum(
            _opt(ev, node, 'Airbrush Width', VALUE, 0.35), 1e-4),
        anime_air_side=float(_AIRBRUSH_SIDE_CODE.get(
            str(p.get('airbrush_side', 'LIT')), 0.0)),
        cartoon_smooth=np.clip(
            _opt(ev, node, 'Shadow Smoothing', VALUE, 0.0), 0.0, 1.0),
        rim=_opt(ev, node, 'Rim Amount', VALUE, 0.0),
        rim_power=_opt(ev, node, 'Rim Power', VALUE, 2.5),
        rim_color=_opt(ev, node, 'Rim Color', RGBA, (1, 1, 1)),
        matcap=_opt(ev, node, 'Matcap', RGBA, (0, 0, 0)),
        matcap_blend=_opt(ev, node, 'Matcap Blend', VALUE, 0.0),
        rim_blend=float(_LAYER_BLEND_CODE.get(
            str(p.get('rim_blend', 'ADD')), 0.0)),
        matcap_mode=float(_MATCAP_BLEND_CODE.get(
            str(p.get('matcap_mode', 'MIX')), 0.0)),
        normal=ev.input(node, 'Normal', VECTOR)
        if ev.has_link(node, 'Normal') else None,
        bump_strength=_opt(ev, node, 'Bump Strength', VALUE, 1.0),
        model='ANIME',
    )
    kw.update(_cel_keys(ev, node, p))
    if ramp_spec is not None or face is not None:
        # R239: the face spec rides the same one-object extras idiom
        # the ramp does
        kw['anime_extras'] = {'ramp': ramp_spec, 'face': face}
        if ramp_spec is not None:
            kw['anime_ramp_row'] = np.clip(coerce(row, VALUE, n), 0.0, 1.0)
    cl.add('HALCYON', _w(ev), **kw)
    return {'Surface': cl, 'BSDF': cl}


#: R228: the Cartoon node's shadow modes, as the closure's float code
_CARTOON_MODE_CODE = {'TRANSPARENT': 0.0, 'PAINTED': 1.0, 'NONE': 2.0}
#: R229: the Anime node's airbrush side, as the closure's float code
_AIRBRUSH_SIDE_CODE = {'LIT': 0.0, 'SHADOW': 1.0, 'BOTH': 2.0}
#: R241: the hair shine wave's shape, as the closure's float code
_HAIR_SHAPE_CODE = {'SMOOTH': 0.0, 'ZIGZAG': 1.0, 'SCALLOP': 2.0,
                    'STEP': 3.0}


def n_cartoon_shader(ev, node):
    """R228: the cartoon/paint master -- the Western cel.

    The colour is PAINT: flat, the same under every lamp. A single
    painted shadow tone lands where the key lamps do not reach, either
    as a transparent shadow cel over the paint (the 1940s double
    exposure: paint x shadow colour) or as a second flat paint (UPA and
    the TV decades); the shadow shape can be smoothed toward a sphere
    the way an inker simplifies; a highlight is a painted dot, not a
    reflection. The era menu on the node presets the sockets; the
    render reads only the sockets and the shadow mode.

    Everything lands in the closure as cartoon_* keys; the master's
    silhouette bag (rim, matcap, edge opacity) rides along unchanged."""
    p = node.get('props', {})
    cl = Closure()
    n = ev.n
    paint = ev.input(node, 'Paint Color', RGBA)
    emission = ev.input(node, 'Self-Illumination', RGBA)[:, :3] \
        * ev.input(node, 'Emission Strength', VALUE)[:, None]
    kw = dict(
        color=paint,
        diffuse_level=np.ones(n, np.float32),
        spec_color=np.ones((n, 4), np.float32),
        spec_level=np.zeros(n, np.float32),
        glossiness=np.full(n, 25.0, np.float32),
        ambient=np.zeros(n, np.float32),
        emission=emission,
        opacity=ev.input(node, 'Opacity', VALUE),
        cartoon_shadow=ev.input(node, 'Shadow Color', RGBA)[:, :3],
        cartoon_amount=ev.input(node, 'Shadow Amount', VALUE),
        cartoon_th=ev.input(node, 'Shadow Threshold', VALUE),
        cartoon_soft=np.maximum(ev.input(node, 'Shadow Softness', VALUE),
                                1e-4),
        cartoon_smooth=np.clip(ev.input(node, 'Shadow Smoothing', VALUE),
                               0.0, 1.0),
        cartoon_hl_color=ev.input(node, 'Highlight Color', RGBA)[:, :3],
        cartoon_hl_size=np.clip(ev.input(node, 'Highlight Size', VALUE),
                                0.0, 1.0),
        cartoon_hl_soft=np.maximum(
            ev.input(node, 'Highlight Softness', VALUE), 1e-4),
        cartoon_mode=float(_CARTOON_MODE_CODE.get(
            str(p.get('shadow_mode', 'TRANSPARENT')), 0.0)),
        cartoon_lamp=np.clip(ev.input(node, 'Lamp Influence', VALUE),
                             0.0, 1.0),
        rim=_opt(ev, node, 'Rim Amount', VALUE, 0.0),
        rim_power=_opt(ev, node, 'Rim Power', VALUE, 2.5),
        rim_color=_opt(ev, node, 'Rim Color', RGBA, (1, 1, 1)),
        rim_blend=float(_LAYER_BLEND_CODE.get(
            str(p.get('rim_blend', 'ADD')), 0.0)),
        normal=ev.input(node, 'Normal', VECTOR)
        if ev.has_link(node, 'Normal') else None,
        model='CARTOON',
        # R238: the airbrush against the paint's shadow edge, the Anime
        # Shader's own bag (every socket optional: an older file's
        # material shades exactly as it did)
        anime_air=np.clip(_opt(ev, node, 'Airbrush', VALUE, 0.0), 0.0, 1.0),
        anime_air_color=_opt(ev, node, 'Airbrush Color', RGBA,
                             (0.82, 0.62, 0.62))[:, :3],
        anime_air_width=np.maximum(
            _opt(ev, node, 'Airbrush Width', VALUE, 0.35), 1e-4),
        anime_air_side=float(_AIRBRUSH_SIDE_CODE.get(
            str(p.get('airbrush_side', 'LIT')), 0.0)),
        # R241: the hair pass on the paint master -- the highlight cel
        # over the paint, the Anime Shader's whole hair bag (every
        # socket optional: an older cartoon shades exactly as it did)
        anime_shine=np.clip(_opt(ev, node, 'Hair Shine', VALUE, 0.0),
                            0.0, 1.0),
        anime_shine_color=_opt(ev, node, 'Hair Shine Color', RGBA,
                               (1, 1, 1))[:, :3],
        anime_shine_h=_opt(ev, node, 'Hair Shine Height', VALUE, 0.78),
        anime_shine_w=np.maximum(
            _opt(ev, node, 'Hair Shine Width', VALUE, 0.06), 1e-4),
        anime_shine_wave=_opt(ev, node, 'Hair Shine Wave', VALUE, 0.03),
        anime_shine_waves=_opt(ev, node, 'Hair Shine Waves', VALUE, 6.0),
        anime_shine_soft=np.maximum(
            _opt(ev, node, 'Hair Shine Softness', VALUE, 0.01), 1e-4),
        anime_shine_second=np.maximum(
            _opt(ev, node, 'Hair Shine Second', VALUE, 0.0), 0.0),
        anime_shine_shape=float(_HAIR_SHAPE_CODE.get(
            str(p.get('hair_shine_shape', 'SMOOTH')).upper(), 0.0)),
        anime_shine_angle=_opt(ev, node, 'Hair Shine Angle', VALUE, 0.0),
        anime_shine_follow=np.clip(
            _opt(ev, node, 'Hair Shine Follow', VALUE, 0.0), 0.0, 1.0),
        anime_shine_color2=_opt(ev, node, 'Hair Shine Second Color',
                                RGBA, (1, 1, 1))[:, :3],
    )
    kw.update(_cel_keys(ev, node, p))
    cl.add('HALCYON', _w(ev), **kw)
    return {'Surface': cl, 'BSDF': cl}


def _cel_keys(ev, node, p):
    """R238: the cel's light keys shared by the two cel masters -- the
    material's key (menu + azimuth / elevation, read once per material:
    a linked azimuth reads its socket default, the key is a direction
    for the whole material), the screen shadow, the depth rim's mode,
    width and side, the smoothing shape. Every socket optional."""
    from .celfield import (LIGHT_CODE, RIM_MODE_CODE, RIM_SIDE_CODE,
                           SHAPE_CODE, key_vector)
    n = ev.n
    mode = float(LIGHT_CODE.get(str(p.get('light_source', 'SCENE')).upper(),
                                0.0))
    az = float(np.asarray(_opt(ev, node, 'Light Azimuth', VALUE, 35.0),
                          np.float32).reshape(-1)[0])
    el = float(np.asarray(_opt(ev, node, 'Light Elevation', VALUE, 30.0),
                          np.float32).reshape(-1)[0])
    return dict(
        cel_light=np.full(n, mode, np.float32),
        cel_dir=tuple(float(v) for v in key_vector(mode, az, el)),
        cel_ss=np.clip(_opt(ev, node, 'Screen Shadow', VALUE, 0.0), 0.0, 1.0),
        cel_ss_len=np.maximum(
            _opt(ev, node, 'Screen Shadow Length', VALUE, 24.0), 1.0),
        cel_rim_mode=float(RIM_MODE_CODE.get(
            str(p.get('rim_mode', 'FRESNEL')).upper(), 0.0)),
        cel_rim_width=np.maximum(_opt(ev, node, 'Rim Width', VALUE, 4.0),
                                 0.5),
        cel_rim_side=float(RIM_SIDE_CODE.get(
            str(p.get('rim_side', 'LIT')).upper(), 0.0)),
        cel_shape=float(SHAPE_CODE.get(
            str(p.get('smooth_shape', 'SPHERE')).upper(), 0.0)),
    )


def n_bi_material(ev, node):
    """The BI material node: Blender Internal's material panel as one
    node, with the diffuse and specular shader menus kept INDEPENDENT.

    Builds the same 'HALCYON' closure the master shader builds, with
    the model packed as 'BI_MATRIX_{d}_{s}' (or CONSTANT under
    Shadeless) and BI's own controls riding the closure: Hardness in
    glossiness, Refr in ior, Oren roughness or Minnaert Darkness in
    roughness, WardIso's Slope in bi_slope, the specular Toon pair in
    toon_size2/toon_smooth2, the diffuse-Fresnel pair in
    bi_fresnel/bi_fresnel_fac. Emit is BI's float: it emits the
    DIFFUSE CHAIN's colour, textures included, times the slider.
    """
    import types as _types
    from .render import bi_matrix_model
    p = node.get('props', {})
    model = bi_matrix_model(p)
    diff = p.get('diff_shader', 'LAMBERT')

    base = ev.input(node, 'Diffuse Color', RGBA)
    if p.get('vcol_paint') and not ev.has_link(node, 'Diffuse Color') \
            and getattr(ev.ctx, 'has_vcol', False):
        # Options > Vertex Color Paint, verbatim shade_color (R164):
        # the paint ALPHA-LERPS over the base colour --
        # r = r*(1-vcol.a) + vcol.rgb*vcol.a -- it never replaces it
        # outright (the old code did, wrong wherever the paint layer
        # carries alpha). A LINKED colour chain is the artist's own
        # business and wins; no colour layer -> BI stripped the mode.
        mesh_col = getattr(ev.ctx, 'vcol', None)
        if mesh_col is not None:
            vc = coerce(mesh_col, RGBA, ev.n)
            na = 1.0 - vc[:, 3:4]
            base = base.copy()
            base[:, :3] = base[:, :3] * na + vc[:, :3] * vc[:, 3:4]
    emit = ev.input(node, 'Emit', VALUE)
    emission = base[:, :3] * emit[:, None]
    if p.get('vcol_light') and getattr(ev.ctx, 'has_vcol', False):
        # Options > Vertex Color Light: vcol.rgb * vcol.a joins the
        # emit term, 2.79's additional-lighting add. No colour layer ->
        # BI stripped the mode, so no ones-white glow either
        mesh_col = getattr(ev.ctx, 'vcol', None)
        if mesh_col is not None:
            vc = coerce(mesh_col, RGBA, ev.n)
            emission = emission + vc[:, :3] * vc[:, 3:4]
    if diff == 'MINNAERT':
        rough = ev.input(node, 'Darkness', VALUE)
    else:
        rough = ev.input(node, 'Roughness', VALUE)

    # ---- the transparency panel
    use_transp = bool(p.get('use_transparency', False))
    transp_mode = p.get('transp_mode', 'Z_TRANSPARENCY')
    if use_transp:
        opacity = ev.input(node, 'Opacity', VALUE)
        t_fres = ev.input(node, 'Transp Fresnel', VALUE)
        t_blend = ev.input(node, 'Transp Blend', VALUE)
        spectra = ev.input(node, 'Transp Specular', VALUE)
    else:
        # panel off: the material is opaque, sliders inert -- exactly
        # the greyed-out 2.79 panel
        opacity = 1.0
        t_fres = 0.0
        t_blend = 1.25
        spectra = 0.0
    refraction = 1.0 if (use_transp and transp_mode == 'RAYTRACE') else 0.0

    # ---- the mirror panel
    use_mirror = bool(p.get('use_mirror', False))
    if use_mirror:
        reflect = ev.input(node, 'Reflection', VALUE)
        m_fres = ev.input(node, 'Mirror Fresnel', VALUE)
        m_blend = ev.input(node, 'Mirror Blend', VALUE)
    else:
        reflect = 0.0
        m_fres = 0.0
        m_blend = 1.25

    # ---- the non-numeric extras: ramps and the light group
    def _ramp(prefix):
        if not p.get(f'use_{prefix}'):
            return None
        stops = p.get(f'{prefix}_stops')
        if not stops:
            return None
        return {'stops': [tuple(float(x) for x in s) for s in stops],
                'input': p.get(f'{prefix}_input', 'SHADER'),
                'blend': p.get(f'{prefix}_blend', 'MIX'),
                'factor': float(p.get(f'{prefix}_factor', 1.0)),
                'ipotype': int(p.get(f'{prefix}_ipo', 0))}

    ramp_dif = _ramp('ramp_dif')
    ramp_spec = _ramp('ramp_spec')
    group = p.get('light_group_lights') or None
    # R164: the shade_one_light terminator fix and the object-colour
    # modulation ride the extras too
    sbias = float(p.get('sbias', 0.0) or 0.0)
    raybias = bool(p.get('raybias'))
    use_obcolor = bool(p.get('use_obcolor'))
    bi_extras = None
    if ramp_dif or ramp_spec or group or sbias != 0.0 or raybias \
            or use_obcolor:
        bi_extras = _types.SimpleNamespace(
            ramp_dif=ramp_dif, ramp_spec=ramp_spec,
            light_group=frozenset(group) if group else None,
            sbias=sbias, raybias=raybias, use_obcolor=use_obcolor)

    cl = Closure()
    cl.add(
        'HALCYON', _w(ev),
        color=base,
        diffuse_level=ev.input(node, 'Diffuse Level', VALUE),
        spec_color=ev.input(node, 'Specular Color', RGBA),
        spec_level=ev.input(node, 'Specular Level', VALUE),
        glossiness=ev.input(node, 'Glossiness', VALUE),
        roughness=rough,
        ior=ev.input(node, 'IOR', VALUE),
        bi_slope=ev.input(node, 'Slope', VALUE),
        toon_size=ev.input(node, 'Toon Size', VALUE),
        toon_smooth=ev.input(node, 'Toon Smooth', VALUE),
        toon_size2=ev.input(node, 'Spec Toon Size', VALUE),
        toon_smooth2=ev.input(node, 'Spec Toon Smooth', VALUE),
        bi_fresnel=ev.input(node, 'BI Fresnel', VALUE),
        bi_fresnel_fac=ev.input(node, 'BI Fresnel Factor', VALUE),
        ambient=ev.input(node, 'Ambient', VALUE),
        emission=emission,
        opacity=opacity,
        bi_transp_fresnel=t_fres,
        bi_transp_blend=t_blend,
        bi_spectra=spectra,
        refraction=refraction,
        ray_ior=_opt(ev, node, 'Ray IOR', VALUE, 1.3)
        if use_transp and transp_mode == 'RAYTRACE' else 1.45,
        bi_ray_filter=_opt(ev, node, 'Filter', VALUE, 0.0)
        if use_transp and transp_mode == 'RAYTRACE' else 1.0,
        reflect=reflect,
        reflect_color=_opt(ev, node, 'Reflection Color', RGBA, (1, 1, 1)),
        bi_mir_fresnel=m_fres,
        bi_mir_blend=m_blend,
        translucency=ev.input(node, 'Translucency', VALUE),
        bi_cubic=1.0 if p.get('use_cubic') else 0.0,
        bi_tangent=1.0 if p.get('use_tangent_v') else 0.0,
        shadow_receive=1.0 if p.get('shadow_receive', True) else 0.0,
        cast_only=1.0 if p.get('shadow_cast_only') else 0.0,
        shadows_only=1.0 if p.get('shadow_only') else 0.0,
        use_mist=1.0 if p.get('use_mist', True) else 0.0,
        bi_extras=bi_extras,
        bump_strength=_opt(ev, node, 'Bump Strength', VALUE, 1.0),
        normal=ev.input(node, 'Normal', VECTOR)
        if ev.has_link(node, 'Normal') else None,
        model=model,
    )
    return {'Surface': cl, 'BSDF': cl}


def n_halcyon_code(ev, node):
    """Coded-shader node: run the compiled GLSL/HLSL program.

    The program is looked up by the node's graph id, which the exporter
    makes unique across the material's trees (export.node_id: a node in a
    group carries its path) -- n_group hands its sub-evaluator this same
    `programs` dict, and a bare name would find a namesake's program."""
    c = ev.ctx
    key = node.get('id')
    prog = ev.programs.get(key)
    outs = {}
    if prog is None:
        for o in node.get('outputs', []):
            outs[o.get('name')] = coerce(None, o.get('type', RGBA), ev.n)
        return outs
    uniforms = {}
    #: the uniforms the program declares as ARRAYS, by name
    arrays = {name: t for name, t, _d in getattr(prog, 'uniforms', ())
              if t.array}
    interp = getattr(prog, 'interp', None)
    for s in node.get('inputs', []):
        nm = s.get('identifier') or s.get('name')
        gl = s.get('uniform') or nm
        if s.get('is_image'):
            uniforms[gl] = ev.images.get(s.get('image'))
            continue
        k = s.get('type', VALUE)
        val = ev.input(node, s.get('name'), k)
        if k == VALUE:
            uniforms[gl] = np.asarray(val, np.float32)
        elif k == RGBA:
            uniforms[gl] = np.asarray(val, np.float32)
        else:
            uniforms[gl] = np.asarray(val, np.float32)
        t = arrays.get(gl)
        if t is not None and interp is not None:
            # `uniform float w[3];` has ONE socket on the node (it has no
            # other to give), and what arrives here is that socket's value,
            # a float per lane -- where the program takes an array's
            # elements, a list. Every element is the socket's value, as a
            # scalar fills a vector. (Handed over as it came, the run
            # indexed it as that list: `w[1]` was LANE 1's value for every
            # lane. An array sized by a named constant was a float until
            # the parser read its size, and read its socket: this is what
            # keeps it reading it.)
            one = interp.adapt(uniforms[gl], t.elem(), c.n)
            uniforms[gl] = [one] * max(t.array, 1)
    inputs = _shader_inputs(c)
    from ..shaders.builtins import Ctx as SCtx
    from .texture import sample_opts as _sample_opts
    sctx = SCtx(n=c.n, px=c.px, py=c.py, width=c.width, height=c.height,
                tri=c.tri, filt=getattr(c.settings, 'tex_filter', 'NEAREST'),
                wrap='REPEAT',
                # R251 (B0.4): a coded shader's image sees the same dials
                opts=_sample_opts(c.settings) if c.settings is not None else None,
                # R253 (review): a volume march's samples are no pixel
                # grid to difference across (shaders.builtins.Ctx.grid):
                # dFdx / dFdy / fwidth read zero in a volume chain, and
                # every pixel's march stays a function of its own ray
                grid=not getattr(c, 'is_volume', False))
    res, discard = prog.run(uniforms, inputs, c.n, ctx=sctx)
    for o in node.get('outputs', []):
        key_ = o.get('key') or o.get('name')
        v = res.get(key_)
        if v is None and o.get('name') == 'Result':
            v = res.get('__return')
        outs[o.get('name')] = coerce(v, o.get('type', RGBA), ev.n)
    if _prop(node, 'as_surface', False):
        cl = Closure()
        col = coerce(res.get(list(res.keys())[0]) if res else None, RGBA, ev.n)
        cl.add('EMISSION', _w(ev), color=col,
               strength=np.ones(ev.n, np.float32))
        outs['Surface'] = cl
    outs['__discard'] = discard
    return outs


def _shader_inputs(c):
    n = c.n
    fc = np.zeros((n, 4), np.float32)
    if c.px is not None:
        fc[:, 0] = c.px + 0.5
        fc[:, 1] = c.py + 0.5
    fc[:, 2] = c.depth
    fc[:, 3] = 1.0
    view = -M.normalize(c.I)
    return {
        'fragcoord': fc, 'fragcoord2': fc[:, :2],
        'position': c.P, 'normal': c.N, 'geonormal': c.Ng,
        'tangent': c.T if c.T is not None else M.orthonormal_basis(c.N)[0],
        'uv': c.uv, 'uv2': c.uv2, 'color': c.vcol,
        'view': view, 'incident': M.normalize(c.I),
        'object': c.generated, 'screenuv': fc[:, :2] / max(c.width, 1),
        'depth': c.depth, 'backfacing': c.backfacing,
        'camera': np.broadcast_to(c.camera_pos[None, :], (n, 3)).copy(),
        'time': np.float32(c.time), 'frame': np.int32(c.frame),
        'resolution': np.array([[c.width, c.height, 1.0]], np.float32),
        'random': c.random,
    }


def n_reroute(ev, node):
    ins = node.get('inputs', [])
    if not ins:
        return {}
    s = ins[0]
    link = s.get('link')
    v = ev.eval_output(link[0], link[1]) if link else s.get('default')
    outs = node.get('outputs', [])
    return {outs[0].get('name') if outs else 'Output': v}


class _BoundOnRead:
    """A group node's bound inputs, bound when the inner tree first reads
    one: all that `n_group_input` asks of the binding is `get`."""

    def __init__(self, bind):
        self._bind, self._bound = bind, None

    def get(self, key, default=None):
        if self._bound is None:
            self._bound = self._bind()
        return self._bound.get(key, default)


def group_evaluator(ev, node, lazy=False):
    """The evaluator of a group node's inner tree, the node's inputs bound
    for its Group Input: each evaluated in the OUTER evaluator `ev`, filed
    by position and by name. None for a group node that carries no tree.

    ONE function, so everything that reads the inside of a group binds it
    alike: `n_group` (the shading pass) and `bump_heights` (the Bump
    pre-pass, whose field for a group-internal Bump has to be the height
    chain exactly as the shading pass would evaluate it). `lazy` puts the
    binding off until the inner tree first reads a Group Input socket:
    the pre-pass evaluates height chains and nothing else, and a chain
    that reads no group input must not pay for whatever feeds them.
    """
    inner = node.get('group')
    if not inner:
        return None
    sub = GraphEvaluator({'nodes': inner.get('nodes', {}),
                          'output': inner.get('output')}, ev.ctx,
                         ev.images, ev.programs)

    def bind():
        bound = {}
        for i, s in enumerate(node.get('inputs', [])):
            k = s.get('type', VALUE)
            bound[i] = ev.input(node, i, k)
            bound[s.get('name')] = bound[i]
        return bound
    sub.group_inputs = _BoundOnRead(bind) if lazy else bind()
    return sub


def n_group(ev, node):
    """Node groups: evaluate the inner tree with the outer inputs bound."""
    inner = node.get('group')
    sub = group_evaluator(ev, node)
    if sub is None:
        return ev.fallback(node)
    out_id = inner.get('group_output')
    res = {}
    if out_id and out_id in sub.nodes:
        onode = sub.nodes[out_id]
        for i, s in enumerate(onode.get('inputs', [])):
            nm = s.get('name')
            if nm in (None, ''):
                continue
            res[nm] = sub.input(onode, i, s.get('type', VALUE))
    ev.unsupported |= sub.unsupported
    return res


def n_group_input(ev, node):
    bound = getattr(ev, 'group_inputs', {}) or {}
    out = {}
    for i, o in enumerate(node.get('outputs', [])):
        nm = o.get('name')
        v = bound.get(nm, bound.get(i))
        out[nm] = coerce(v, o.get('type', VALUE), ev.n)
    return out


def n_group_output(ev, node):
    return {}



def n_halcyon_posterize(ev, node):
    col = ev.input(node, 'Color', RGBA)
    lv = np.maximum(ev.input(node, 'Levels', VALUE), 1.0)[:, None]
    rgb = np.floor(np.clip(col[:, :3], 0.0, 1.0) * lv) / np.maximum(lv - 1.0, 1.0)
    return {'Color': np.concatenate([np.clip(rgb, 0, 1), col[:, 3:]], 1).astype(np.float32)}


def n_halcyon_dither(ev, node):
    from .dither import threshold_map
    c = ev.ctx
    col = ev.input(node, 'Color', RGBA)
    lv = np.maximum(ev.input(node, 'Levels', VALUE), 2.0)
    strength = ev.input(node, 'Strength', VALUE)
    kind = _prop(node, 'pattern', 'BAYER4')
    if c.px is None:
        t = np.zeros(c.n, np.float32)
    else:
        tm = threshold_map(kind, 64, 64)
        t = tm[np.asarray(c.py) % tm.shape[0], np.asarray(c.px) % tm.shape[1]]
        t = np.asarray(t, np.float32) - 0.5
    step = 1.0 / np.maximum(lv - 1.0, 1.0)
    biased = col[:, :3] + (t * strength * step)[:, None]
    q = np.round(np.clip(biased, 0.0, 1.0) * (lv - 1.0)[:, None]) / \
        np.maximum(lv - 1.0, 1.0)[:, None]
    return {'Color': np.concatenate([np.clip(q, 0, 1), col[:, 3:]], 1).astype(np.float32)}


def n_halcyon_depth_cue(ev, node):
    c = ev.ctx
    col = ev.input(node, 'Color', RGBA)
    fog = ev.input(node, 'Fog Color', RGBA)
    start = ev.input(node, 'Start', VALUE)
    end = ev.input(node, 'End', VALUE)
    mode = _prop(node, 'mode', 'LINEAR')
    d = c.depth
    if mode == 'EXP':
        f = np.exp(-np.maximum(d - start, 0.0) / np.maximum(end - start, 1e-5) * 3.0)
    elif mode == 'EXP2':
        t = np.maximum(d - start, 0.0) / np.maximum(end - start, 1e-5)
        f = np.exp(-(t * t) * 3.0)
    elif mode == 'TABLE16':
        t = np.clip((d - start) / np.maximum(end - start, 1e-5), 0.0, 1.0)
        f = 1.0 - np.floor(t * 16.0) / 16.0
    else:
        f = (end - d) / np.maximum(end - start, 1e-5)
    f = np.clip(f, 0.0, 1.0)[:, None]
    rgb = col[:, :3] * f + fog[:, :3] * (1.0 - f)
    return {'Color': np.concatenate([rgb, col[:, 3:]], 1).astype(np.float32)}


def n_halcyon_screen_info(ev, node):
    c = ev.ctx
    n = c.n
    suv = np.zeros((n, 3), np.float32)
    pix = np.zeros((n, 3), np.float32)
    if c.px is not None and c.width:
        suv[:, 0] = (np.asarray(c.px) + 0.5) / c.width
        suv[:, 1] = (np.asarray(c.py) + 0.5) / c.height
        pix[:, 0] = np.asarray(c.px, np.float32)
        pix[:, 1] = np.asarray(c.py, np.float32)
    facing = np.abs(M.dot(M.normalize(c.N), -M.normalize(c.I)))
    return {'Screen UV': suv, 'Pixel': pix, 'Depth': c.depth,
            'Facing': facing.astype(np.float32),
            'Frame': np.full(n, float(c.frame), np.float32),
            'Time': np.full(n, float(c.time), np.float32)}


def n_halcyon_pixelate(ev, node):
    """Snap each axis to the centre of a coarse cell. Counts below 1 leave
    the axis untouched, which is what makes the Z default of 0 mean 2D.
    The cell index clamps to count-1, standard texel addressing -- a
    coordinate of exactly 1.0 belongs to the LAST texel, not one past."""
    v = _tex_vector(ev, node, 'uv')
    out = np.array(v, np.float32, copy=True)
    for axis, name in enumerate(('Pixels X', 'Pixels Y', 'Pixels Z')):
        cnt = ev.input(node, name, VALUE)
        active = cnt >= 1.0
        safe = np.maximum(cnt, 1.0)
        snapped = (np.minimum(np.floor(v[:, axis] * safe), safe - 1.0)
                   + 0.5) / safe
        out[:, axis] = np.where(active, snapped, v[:, axis])
    return {'Vector': out.astype(np.float32)}


def _stepped_time(ctx, node):
    """The scroll clock: ctx.time, optionally quantised to whole steps."""
    t = float(ctx.time) if _prop(node, 'animate', True) else 0.0
    fps = int(_prop(node, 'fps', 0) or 0)
    if fps > 0:
        t = np.floor(np.float32(t) * fps) / np.float32(fps)
    return np.float32(t)


def n_halcyon_scroll(ev, node):
    """The era's texture animation: offset and spin the UV over time."""
    v = _tex_vector(ev, node, 'uv')
    t = _stepped_time(ev.ctx, node)
    sx = ev.input(node, 'Scroll X', VALUE)
    sy = ev.input(node, 'Scroll Y', VALUE)
    spin = ev.input(node, 'Spin', VALUE)
    ang = spin * (t * np.float32(2.0 * np.pi))
    ca, sa = np.cos(ang), np.sin(ang)
    dx = v[:, 0] - 0.5
    dy = v[:, 1] - 0.5
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = (dx * ca - dy * sa) + 0.5 + sx * t
    out[:, 1] = (dx * sa + dy * ca) + 0.5 + sy * t
    return {'Vector': out.astype(np.float32)}


def n_halcyon_scanlines(ev, node):
    """Alternate-line darkening in the SURFACE's own space -- an in-scene
    CRT. The camera-space version of this look is the CRT post stage; this
    node is for the television standing in the shot."""
    c = ev.ctx
    col = ev.input(node, 'Color', RGBA)
    v = _tex_vector(ev, node, 'uv')
    lines = np.maximum(ev.input(node, 'Lines', VALUE), 1.0)
    dark = np.clip(ev.input(node, 'Darkness', VALUE), 0.0, 1.0)
    thick = np.clip(ev.input(node, 'Thickness', VALUE), 0.0, 1.0)
    t = float(c.time) if _prop(node, 'animate', False) else 0.0
    # six lines a second when rolling -- a set with its vertical hold off
    y = v[:, 1] * lines - np.float32(t) * 6.0
    on = (y - np.floor(y)) < thick
    mul = 1.0 - dark * on.astype(np.float32)
    rgb = col[:, :3] * mul[:, None]
    return {'Color': np.concatenate([rgb, col[:, 3:]], 1).astype(np.float32)}


def n_halcyon_palette(ev, node):
    """Nearest entry of a period hardware palette, or a 3-3-2 bit crush."""
    from .palette import NODE_PALETTES
    col = ev.input(node, 'Color', RGBA)
    mix = np.clip(ev.input(node, 'Mix', VALUE), 0.0, 1.0)
    mode = _prop(node, 'palette', 'EGA')
    src = np.clip(col[:, :3].astype(np.float32), 0.0, 1.0)
    if mode == 'RGB332':
        r = np.round(src[:, 0] * 7.0) / np.float32(7.0)
        g = np.round(src[:, 1] * 7.0) / np.float32(7.0)
        b = np.round(src[:, 2] * 3.0) / np.float32(3.0)
        snapped = np.stack([r, g, b], 1)
        idx = (np.round(src[:, 0] * 7.0) * 32.0 + np.round(src[:, 1] * 7.0)
               * 4.0 + np.round(src[:, 2] * 3.0)) / np.float32(255.0)
    else:
        pal = NODE_PALETTES.get(mode, NODE_PALETTES['EGA'])
        d = src[:, None, :] - pal[None, :, :]
        d = (d * d).sum(axis=2)
        pick = np.argmin(d, axis=1)
        snapped = pal[pick]
        idx = pick.astype(np.float32) / np.float32(max(len(pal) - 1, 1))
    rgb = src + (snapped - src) * mix[:, None]
    return {'Color': np.concatenate([rgb, col[:, 3:]], 1).astype(np.float32),
            'Index': idx.astype(np.float32)}


def n_halcyon_flipbook(ev, node):
    """An N-by-M sprite sheet as an animated texture -- the era's fire,
    explosions and waterfalls. Cells read left to right, TOP row first
    (sheets are authored top-down; UVs run bottom-up), wrapping at the
    end."""
    c = ev.ctx
    v = _tex_vector(ev, node, 'uv')
    cols = np.maximum(np.floor(ev.input(node, 'Columns', VALUE)), 1.0)
    rows = np.maximum(np.floor(ev.input(node, 'Rows', VALUE)), 1.0)
    rate = ev.input(node, 'Rate', VALUE)
    offset = ev.input(node, 'Cell Offset', VALUE)
    t = np.float32(float(c.time) if _prop(node, 'animate', True) else 0.0)
    cell0 = np.floor(offset + t * rate)
    total = cols * rows
    cell = cell0 - total * np.floor(cell0 / total)
    cy = np.floor(cell / cols)
    cx = cell - cols * cy
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = (v[:, 0] + cx) / cols
    out[:, 1] = (v[:, 1] + (rows - 1.0 - cy)) / rows
    return {'Vector': out.astype(np.float32)}


def n_halcyon_uv_wave(ev, node):
    """Sine-warp -- the underwater wobble, heat haze, Mode-7 waves."""
    c = ev.ctx
    v = _tex_vector(ev, node, 'uv')
    ax = ev.input(node, 'Amplitude X', VALUE)
    ay = ev.input(node, 'Amplitude Y', VALUE)
    freq = ev.input(node, 'Frequency', VALUE)
    speed = ev.input(node, 'Speed', VALUE)
    t = np.float32(float(c.time) if _prop(node, 'animate', True) else 0.0)
    ph = t * speed
    tp = np.float32(2.0 * np.pi)
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = v[:, 0] + np.sin((v[:, 1] * freq + ph) * tp) * ax
    out[:, 1] = v[:, 1] + np.sin((v[:, 0] * freq + ph + 0.25) * tp) * ay
    return {'Vector': out.astype(np.float32)}


def n_halcyon_halftone(ev, node):
    """A rotated dot screen: dots grow where the input darkens. The dot
    radius is 0.7071*sqrt(1-luma), so full black covers the whole cell
    (the corner is 0.7071 away) and white prints nothing. Luma is
    Rec.601 -- the NTSC weights, the period answer."""
    col = ev.input(node, 'Color', RGBA)
    v = _tex_vector(ev, node, 'uv')
    dots = np.maximum(ev.input(node, 'Dots', VALUE), 1e-3)
    ang = ev.input(node, 'Angle', VALUE) * np.float32(np.pi / 180.0)
    ca, sa = np.cos(ang), np.sin(ang)
    src = np.clip(col[:, :3], 0.0, 1.0)
    luma = src[:, 0] * np.float32(0.299) + src[:, 1] * np.float32(0.587) \
        + src[:, 2] * np.float32(0.114)
    gx = (v[:, 0] * ca - v[:, 1] * sa) * dots
    gy = (v[:, 0] * sa + v[:, 1] * ca) * dots
    fx = gx - np.floor(gx) - 0.5
    fy = gy - np.floor(gy) - 0.5
    d = np.sqrt(fx * fx + fy * fy)
    r = np.float32(0.70710678) * np.sqrt(np.maximum(1.0 - luma, 0.0))
    ink = (d < r).astype(np.float32)
    paper = ev.input(node, 'Paper Color', RGBA)
    inkc = ev.input(node, 'Ink Color', RGBA)
    rgb = paper[:, :3] + (inkc[:, :3] - paper[:, :3]) * ink[:, None]
    return {'Color': np.concatenate([rgb, col[:, 3:]], 1).astype(np.float32),
            'Fac': ink}


def n_halcyon_threshold(ev, node):
    """0 or 1 at a level, with an optional smoothstep edge."""
    fac = ev.input(node, 'Fac', VALUE)
    level = ev.input(node, 'Level', VALUE)
    smooth = ev.input(node, 'Smooth', VALUE)
    hard = (fac >= level).astype(np.float32)
    t = np.clip((fac - (level - smooth * 0.5)) / np.maximum(smooth, 1e-6),
                0.0, 1.0)
    soft = t * t * (3.0 - 2.0 * t)
    return {'Fac': np.where(smooth > 1e-6, soft,
                            hard).astype(np.float32)}


def n_halcyon_quantize(ev, node):
    """Posterize for one value, with Posterize's own arithmetic."""
    fac = ev.input(node, 'Fac', VALUE)
    s = np.maximum(np.floor(ev.input(node, 'Steps', VALUE)), 1.0)
    q = np.floor(np.clip(fac, 0.0, 1.0) * s) / np.maximum(s - 1.0, 1.0)
    return {'Fac': np.clip(q, 0.0, 1.0).astype(np.float32)}


def n_halcyon_color_cycle(ev, node):
    """Rotate a ramp phase over time -- palette-register colour cycling.

    Put it between a texture's Fac and a Color Ramp: the ramp's colours
    march through the pattern, which is how the era animated waterfalls
    without moving a single vertex."""
    c = ev.ctx
    fac = ev.input(node, 'Fac', VALUE)
    speed = ev.input(node, 'Speed', VALUE)
    steps = ev.input(node, 'Steps', VALUE)
    t = np.float32(float(c.time) if _prop(node, 'animate', True) else 0.0)
    phase = speed * t
    q = np.maximum(np.floor(steps), 1.0)
    stepped = np.floor(phase * q) / q
    phase = np.where(steps >= 1.0, stepped, phase)
    out = fac + phase
    return {'Fac': (out - np.floor(out)).astype(np.float32)}



# Preetham et al., "A Practical Analytic Model for Daylight" (SIGGRAPH 1999) --
# in period, and the model Blender's own Preetham sky option implements.
_PREETHAM = {
    'Y':  ((0.1787, -1.4630), (-0.3554, 0.4275), (-0.0227, 5.3251),
           (0.1206, -2.5771), (-0.0670, 0.3703)),
    'x':  ((-0.0193, -0.2592), (-0.0665, 0.0008), (-0.0004, 0.2125),
           (-0.0641, -0.8989), (-0.0033, 0.0452)),
    'y':  ((-0.0167, -0.2608), (-0.0950, 0.0092), (-0.0079, 0.2102),
           (-0.0441, -1.6537), (-0.0109, 0.0529)),
}


def _preetham_coeffs(channel, T):
    return [a * T + b for a, b in _PREETHAM[channel]]


def _perez(cos_theta, gamma, cos_gamma, c):
    A, B, C, D, E = c
    cos_theta = np.maximum(cos_theta, 0.01)
    return ((1.0 + A * np.exp(B / cos_theta)) *
            (1.0 + C * np.exp(D * gamma) + E * cos_gamma * cos_gamma))


def _xyY_to_rgb(x, y, Y):
    y = np.where(np.abs(y) < 1e-5, 1e-5, y)
    X = x * Y / y
    Z = (1.0 - x - y) * Y / y
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    b = 0.0557 * X - 0.2040 * Y + 1.0570 * Z
    return np.clip(np.stack([r, g, b], axis=1), 0.0, None).astype(np.float32)


def n_tex_sky(ev, node):
    """Sky Texture. Analytic daylight, driven by sun elevation and turbidity.

    Blender's Nishita option is a full atmospheric scattering simulation; this
    is the Preetham analytic model, which is what the period would have used and
    is a close enough match in shape and colour for a renderer that is about to
    quantise the result to 256 colours anyway. Sun elevation, rotation, the sun
    disc and turbidity all behave as expected.
    """
    c = ev.ctx
    n = ev.n
    d = M.normalize(_tex_vector(ev, node, 'generated')) if ev.has_link(node, 'Vector') \
        else M.normalize(c.I) * -1.0 if c.I is not None else np.tile(
            np.array([[0, 0, 1.0]], np.float32), (n, 1))
    # the background pass points I along the view ray, so the sky direction is
    # the ray direction itself
    if not ev.has_link(node, 'Vector') and c.I is not None:
        d = M.normalize(c.I)

    elev = float(_prop(node, 'sun_elevation', 0.26))
    rot = float(_prop(node, 'sun_rotation', 0.0))
    T = float(np.clip(_prop(node, 'turbidity', 2.2), 1.0, 10.0))
    strength = float(_prop(node, 'sun_intensity', 1.0))
    sun_disc = bool(_prop(node, 'sun_disc', True))
    sun_size = float(_prop(node, 'sun_size', 0.009512))
    ground = float(_prop(node, 'ground_albedo', 0.3))

    sun = np.array([np.cos(elev) * np.cos(rot), np.cos(elev) * np.sin(rot),
                    np.sin(elev)], np.float32)

    up = np.clip(d[:, 2], -1.0, 1.0)
    cos_theta = np.maximum(up, 0.0)
    cos_gamma = np.clip(d @ sun, -1.0, 1.0)
    gamma = np.arccos(cos_gamma)

    theta_s = max(np.pi * 0.5 - elev, 0.0)
    chi = (4.0 / 9.0 - T / 120.0) * (np.pi - 2.0 * theta_s)
    zenith_Y = (4.0453 * T - 4.9710) * np.tan(chi) - 0.2155 * T + 2.4192
    zenith_Y = max(zenith_Y, 0.0) * 0.06

    t2, t3 = theta_s ** 2, theta_s ** 3
    T2 = T * T
    zx = ((0.00166 * t3 - 0.00375 * t2 + 0.00209 * theta_s) * T2 +
          (-0.02903 * t3 + 0.06377 * t2 - 0.03202 * theta_s + 0.00394) * T +
          (0.11693 * t3 - 0.21196 * t2 + 0.06052 * theta_s + 0.25886))
    zy = ((0.00275 * t3 - 0.00610 * t2 + 0.00317 * theta_s) * T2 +
          (-0.04214 * t3 + 0.08970 * t2 - 0.04153 * theta_s + 0.00516) * T +
          (0.15346 * t3 - 0.26756 * t2 + 0.06670 * theta_s + 0.26688))

    cs = np.cos(theta_s)
    denom = [_perez(np.array([max(cs, 0.01)], np.float32),
                    np.array([theta_s], np.float32),
                    np.array([np.cos(theta_s)], np.float32),
                    _preetham_coeffs(ch, T))[0] for ch in ('Y', 'x', 'y')]
    num_Y = _perez(cos_theta, gamma, cos_gamma, _preetham_coeffs('Y', T))
    num_x = _perez(cos_theta, gamma, cos_gamma, _preetham_coeffs('x', T))
    num_y = _perez(cos_theta, gamma, cos_gamma, _preetham_coeffs('y', T))

    Y = zenith_Y * num_Y / max(denom[0], 1e-4)
    x = zx * num_x / max(denom[1], 1e-4)
    y = zy * num_y / max(denom[2], 1e-4)
    rgb = _xyY_to_rgb(x, y, Y) * strength

    if sun_disc:
        disc = gamma < max(sun_size, 1e-4)
        if disc.any():
            rgb[disc] += np.array([1.0, 0.95, 0.85], np.float32) * 8.0 * strength

    # below the horizon the model is undefined; fade to a ground colour
    below = up < 0.0
    if below.any():
        t = np.clip(-up[below] * 4.0, 0.0, 1.0)[:, None]
        gcol = np.array([ground, ground * 0.95, ground * 0.85], np.float32)
        horizon = rgb[below]
        rgb[below] = horizon * (1.0 - t) + gcol[None, :] * t

    out = np.ones((n, 4), np.float32)
    out[:, :3] = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
    return {'Color': out}



def n_tex_gabor(ev, node):
    """Gabor noise (Blender 4.3+). Sum of randomly-oriented Gabor kernels.

    Lagae et al., "Procedural Noise using Sparse Gabor Convolution" -- a windowed
    cosine per impulse, which is what gives it the directional, banded character
    a plain value noise cannot produce.
    """
    vec = _tex_vector(ev, node, 'generated')
    scale = ev.input(node, 'Scale', VALUE)
    freq = np.maximum(ev.input(node, 'Frequency', VALUE), 1e-4)
    aniso = np.clip(ev.input(node, 'Anisotropy', VALUE), 0.0, 1.0)
    orient = ev.input(node, 'Orientation', VALUE)
    gtype = _prop(node, 'gabor_type', '2D')

    p = vec * scale[:, None]
    if gtype == '2D':
        p = p.copy()
        p[:, 2] = 0.0

    cell = np.floor(p)
    acc = np.zeros(ev.n, np.float32)
    weight = 0.0
    zr = (0,) if gtype == '2D' else (-1, 0, 1)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in zr:
                off = np.array([dx, dy, dz], np.float32)
                c = cell + off
                h1 = _cell_hash(c, 0.0)
                h2 = _cell_hash(c, 17.0)
                h3 = _cell_hash(c, 41.0)
                centre = c + np.stack([h1, h2, h3 if gtype != '2D'
                                       else np.zeros_like(h3)], axis=1)
                d = p - centre
                r2 = (d * d).sum(axis=1)
                # Gaussian window
                g = np.exp(-np.pi * r2 * 2.0)
                # kernel direction: blend a random angle toward the user's
                ang_rand = h3 * 2.0 * np.pi
                ang = ang_rand * (1.0 - aniso) + orient * aniso
                kx, ky = np.cos(ang), np.sin(ang)
                phase = (d[:, 0] * kx + d[:, 1] * ky) * freq * 2.0 * np.pi
                acc += g * np.cos(phase)
                weight += 1.0
    val = acc / max(np.sqrt(weight), 1e-6)
    fac = np.clip(val * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    col = np.stack([fac, fac, fac, np.ones_like(fac)], axis=1)
    return {'Value': fac, 'Fac': fac, 'Color': col, 'Phase': fac,
            'Intensity': np.abs(val).astype(np.float32)}


def _cell_hash(c, salt):
    x = c[:, 0] * 127.1 + c[:, 1] * 311.7 + c[:, 2] * 74.7 + salt
    h = np.sin(x) * 43758.5453
    return (h - np.floor(h)).astype(np.float32)



def _fractal_variant(kind, p, detail, rough, lac, offset, gain):
    """Multifractal family, from Musgrave's chapter in Texturing & Modeling.

    Blender merged these into the Noise node's `noise_type`; each one builds its
    octaves differently, so they cannot share fBm's accumulation.
    """
    octaves = int(np.clip(np.mean(detail), 1, 12))
    H = np.clip(np.mean(rough), 0.0, 1.0)
    L = float(np.clip(np.mean(lac), 1.001, 8.0))
    off = np.mean(offset)
    gn = np.mean(gain)
    freq = 1.0
    if kind == 'MULTIFRACTAL':
        val = np.ones(p.shape[0], np.float32)
        for i in range(octaves):
            val *= (perlin(p * freq) * (L ** (-H * i)) + 1.0)
            freq *= L
        return val - 1.0
    if kind == 'HETERO_TERRAIN':
        val = perlin(p) + off
        freq = L
        for i in range(1, octaves):
            incr = (perlin(p * freq) + off) * (L ** (-H * i))
            val += incr * val
            freq *= L
        return val - 1.0
    if kind in ('HYBRID_MULTIFRACTAL', 'RIDGED_MULTIFRACTAL'):
        ridged = kind == 'RIDGED_MULTIFRACTAL'
        sig = perlin(p)
        if ridged:
            sig = off - np.abs(sig)
            sig = sig * sig
        else:
            sig = sig + off
        val = sig.copy()
        w = sig.copy()
        freq = L
        for i in range(1, octaves):
            w = np.clip(w * gn, 0.0, 1.0)
            s2 = perlin(p * freq)
            if ridged:
                s2 = off - np.abs(s2)
                s2 = s2 * s2
            else:
                s2 = s2 + off
            s2 = s2 * (L ** (-H * i))
            val += w * s2
            w = w * s2
            freq *= L
        return val - 1.0
    return fractal_noise(p, detail, rough, lac)



# --------------------------------------------------- Halcyon pattern textures

def _pat_vec(ev, node):
    return _tex_vector(ev, node, 'generated') * ev.input(node, 'Scale', VALUE)[:, None]


def _pat_out(ev, node, fac, col1=None, col2=None):
    """Standard Colour/Fac pair, ramping between the node's two colours."""
    f = np.clip(np.asarray(fac, np.float32), 0.0, 1.0)
    if col1 is None:
        col1 = ev.input(node, 'Color 1', RGBA)
    if col2 is None:
        col2 = ev.input(node, 'Color 2', RGBA)
    col = col1 + (col2 - col1) * f[:, None]
    return {'Color': col.astype(np.float32), 'Fac': f}


def n_pat_marble(ev, node):
    p = _pat_vec(ev, node)
    f = PT.marble(p, ev.input(node, 'Turbulence', VALUE).mean(),
                  int(_prop(node, 'octaves', 5)),
                  ev.input(node, 'Veins', VALUE).mean(),
                  ev.input(node, 'Sharpness', VALUE).mean(),
                  {'X': 0, 'Y': 1, 'Z': 2}.get(_prop(node, 'axis', 'X'), 0))
    return _pat_out(ev, node, f)


def n_pat_wood(ev, node):
    p = _pat_vec(ev, node)
    f = PT.wood(p, ev.input(node, 'Rings', VALUE).mean(),
                ev.input(node, 'Turbulence', VALUE).mean(),
                int(_prop(node, 'octaves', 4)),
                ev.input(node, 'Grain', VALUE).mean(),
                {'X': 0, 'Y': 1, 'Z': 2}.get(_prop(node, 'axis', 'Z'), 2))
    return _pat_out(ev, node, f)


def n_pat_granite(ev, node):
    p = _pat_vec(ev, node)
    f = PT.granite(p, int(_prop(node, 'octaves', 6)),
                   ev.input(node, 'Contrast', VALUE).mean(),
                   ev.input(node, 'Speckle', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_dents(ev, node):
    p = _pat_vec(ev, node)
    f = PT.dents(p, ev.input(node, 'Size', VALUE).mean(),
                 int(_prop(node, 'octaves', 3)),
                 ev.input(node, 'Depth', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_crackle(ev, node):
    p = _pat_vec(ev, node)
    f = PT.crackle(p, ev.input(node, 'Randomness', VALUE).mean(),
                   ev.input(node, 'Width', VALUE).mean(),
                   ev.input(node, 'Smooth', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_plasma(ev, node):
    p = _pat_vec(ev, node)
    t = ev.ctx.time if _prop(node, 'animate', True) else 0.0
    f = PT.plasma(p, 1.0, float(t) * ev.input(node, 'Speed', VALUE).mean(),
                  ev.input(node, 'Complexity', VALUE).mean())
    if _prop(node, 'cycle_palette', True):
        # the palette-cycled rainbow that made plasma demos move
        ph = f * 6.2832 + float(t) * 0.6
        col = np.stack([np.sin(ph) * .5 + .5, np.sin(ph + 2.094) * .5 + .5,
                        np.sin(ph + 4.188) * .5 + .5,
                        np.ones_like(f)], 1).astype(np.float32)
        return {'Color': col, 'Fac': f}
    return _pat_out(ev, node, f)


def n_pat_ripples(ev, node):
    p = _pat_vec(ev, node)
    t = ev.ctx.time if _prop(node, 'animate', True) else 0.0
    f = PT.ripples(p, int(_prop(node, 'sources', 3)),
                   ev.input(node, 'Frequency', VALUE).mean(),
                   float(t) * ev.input(node, 'Speed', VALUE).mean(),
                   ev.input(node, 'Decay', VALUE).mean(),
                   int(_prop(node, 'seed', 0)))
    return _pat_out(ev, node, f)


def n_pat_starfield(ev, node):
    p = _pat_vec(ev, node)
    t = ev.ctx.time
    f = PT.starfield(p, ev.input(node, 'Density', VALUE).mean(),
                     ev.input(node, 'Size', VALUE).mean(),
                     ev.input(node, 'Twinkle', VALUE).mean(), float(t))
    sky = ev.input(node, 'Sky Color', RGBA)
    star = ev.input(node, 'Star Color', RGBA)
    col = sky + (star - sky) * f[:, None]
    return {'Color': col.astype(np.float32), 'Fac': f}


def n_pat_weave(ev, node):
    p = _pat_vec(ev, node)
    f, on_warp = PT.weave(p, ev.input(node, 'Thickness', VALUE).mean(),
                          ev.input(node, 'Gap', VALUE).mean(),
                          ev.input(node, 'Distortion', VALUE).mean())
    warp_c = ev.input(node, 'Warp Color', RGBA)
    weft_c = ev.input(node, 'Weft Color', RGBA)
    base = np.where(on_warp[:, None], warp_c, weft_c)
    col = base * f[:, None]
    col[:, 3] = 1.0
    return {'Color': col.astype(np.float32), 'Fac': f,
            'Thread': on_warp.astype(np.float32)}


def n_pat_scratches(ev, node):
    p = _pat_vec(ev, node)
    f = PT.scratches(p, int(_prop(node, 'count', 6)),
                     ev.input(node, 'Width', VALUE).mean(),
                     ev.input(node, 'Length', VALUE).mean(),
                     int(_prop(node, 'seed', 0)),
                     ev.input(node, 'Anisotropy', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_tiles(ev, node):
    p = _pat_vec(ev, node)
    f, tid, inside = PT.tiles(p, ev.input(node, 'Rows', VALUE).mean(),
                              ev.input(node, 'Columns', VALUE).mean(),
                              ev.input(node, 'Grout', VALUE).mean(),
                              ev.input(node, 'Offset', VALUE).mean(),
                              ev.input(node, 'Bevel', VALUE).mean())
    tile_c = ev.input(node, 'Tile Color', RGBA)
    grout_c = ev.input(node, 'Grout Color', RGBA)
    vary = ev.input(node, 'Variation', VALUE)
    shade = 1.0 + (tid - 0.5) * vary
    col = np.where(inside[:, None], tile_c * (f * shade)[:, None], grout_c)
    col[:, 3] = 1.0
    return {'Color': col.astype(np.float32), 'Fac': f, 'Tile ID': tid}


def n_pat_spiral(ev, node):
    p = _pat_vec(ev, node)
    f = PT.spiral(p, ev.input(node, 'Turns', VALUE).mean(),
                  ev.input(node, 'Sharpness', VALUE).mean(),
                  {'X': 0, 'Y': 1, 'Z': 2}.get(_prop(node, 'axis', 'Z'), 2),
                  ev.input(node, 'Twist', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_bozo(ev, node):
    p = _pat_vec(ev, node)
    f = PT.bozo(p, ev.input(node, 'Turbulence', VALUE).mean(),
                int(_prop(node, 'octaves', 4)),
                ev.input(node, 'Lacunarity', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_agate(ev, node):
    p = _pat_vec(ev, node)
    f = PT.agate(p, ev.input(node, 'Turbulence', VALUE).mean(),
                 int(_prop(node, 'octaves', 6)),
                 ev.input(node, 'Bands', VALUE).mean(),
                 ev.input(node, 'Sharpness', VALUE).mean(),
                 {'X': 0, 'Y': 1, 'Z': 2}.get(_prop(node, 'axis', 'Z'), 2))
    return _pat_out(ev, node, f)


def n_pat_leopard(ev, node):
    # R216: rosettes. Three colours -- ground, then the warm interior
    # patch, then the dark broken ring laid over both -- so the print
    # reads as rosettes rather than as the polka-dot lattice the old
    # summed-sines body gave. Fac carries the ring mask (the classic
    # bump/opacity driver).
    p = _pat_vec(ev, node)
    ring, inner = PT.leopard(p, ev.input(node, 'Spot', VALUE).mean(),
                             ev.input(node, 'Jitter', VALUE).mean(),
                             ev.input(node, 'Break', VALUE).mean())
    c1 = ev.input(node, 'Color 1', RGBA)
    c2 = ev.input(node, 'Color 2', RGBA)
    ci = ev.input(node, 'Interior', RGBA)
    col = c1 + (ci - c1) * inner[:, None]
    col = col + (c2 - col) * ring[:, None]
    return {'Color': col.astype(np.float32), 'Fac': ring}


def n_pat_onion(ev, node):
    p = _pat_vec(ev, node)
    f = PT.onion(p, ev.input(node, 'Thickness', VALUE).mean(),
                 ev.input(node, 'Sharpness', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_bumps(ev, node):
    p = _pat_vec(ev, node)
    f = PT.bumps(p, ev.input(node, 'Roundness', VALUE).mean(),
                 int(_prop(node, 'octaves', 1)),
                 ev.input(node, 'Lacunarity', VALUE).mean(),
                 ev.input(node, 'Gain', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_wrinkles(ev, node):
    p = _pat_vec(ev, node)
    f = PT.wrinkles(p, int(_prop(node, 'octaves', 8)),
                    ev.input(node, 'Lacunarity', VALUE).mean(),
                    ev.input(node, 'Crease', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_brick(ev, node):
    p = _pat_vec(ev, node)
    f, bid, inside = PT.brick(p, ev.input(node, 'Width', VALUE).mean(),
                              ev.input(node, 'Height', VALUE).mean(),
                              ev.input(node, 'Mortar', VALUE).mean(),
                              ev.input(node, 'Offset', VALUE).mean(),
                              ev.input(node, 'Bevel', VALUE).mean())
    brick_c = ev.input(node, 'Brick Color', RGBA)
    mortar_c = ev.input(node, 'Mortar Color', RGBA)
    vary = ev.input(node, 'Variation', VALUE)
    shade = 1.0 + (bid - 0.5) * vary
    col = np.where(inside[:, None], brick_c * (f * shade)[:, None], mortar_c)
    col[:, 3] = 1.0
    return {'Color': col.astype(np.float32), 'Fac': f, 'Brick ID': bid}


_NOISE_KIND = {'SMOOTH': 0, 'TURBULENT': 1, 'RIDGED': 2}
_CELL_FEATURE = {'F1': 0, 'F2': 1, 'BORDER': 2, 'CELL': 3}


def n_pat_noise(ev, node):
    p = _pat_vec(ev, node)
    dims = str(_prop(node, 'dims', '3D'))
    if dims == '1D':
        p = p[:, :1]
    elif dims == '2D':
        p = p[:, :2]
    elif dims == '4D':
        w = ev.input(node, 'W', VALUE) * ev.input(node, 'Scale', VALUE)
        p = np.concatenate([p, w[:, None].astype(np.float32)], axis=1)
    f = PT.noise_fractal(p, _NOISE_KIND.get(_prop(node, 'kind', 'SMOOTH'), 0),
                         int(_prop(node, 'octaves', 5)),
                         ev.input(node, 'Lacunarity', VALUE).mean(),
                         ev.input(node, 'Gain', VALUE).mean())
    return _pat_out(ev, node, f)


def n_pat_caustics(ev, node):
    p = _pat_vec(ev, node)
    t = ev.ctx.time if _prop(node, 'animate', True) else 0.0
    speed = float(ev.input(node, 'Speed', VALUE).mean())
    f = PT.caustic_web(p[:, 0], p[:, 1], time=float(t) * speed, period=8)
    return _pat_out(ev, node, f)


def n_pat_water(ev, node):
    p = _pat_vec(ev, node)
    t = ev.ctx.time if _prop(node, 'animate', True) else 0.0
    loop = int(_prop(node, 'loop_frames', 48)) if _prop(node, 'loop', False) \
        else 0
    f = PT.water(p[:, :2], float(t),
                 layers=int(_prop(node, 'layers', 5)),
                 speed=float(ev.input(node, 'Speed', VALUE).mean()),
                 choppiness=float(
                     ev.input(node, 'Choppiness', VALUE).mean()),
                 loop_frames=loop, fps=float(_prop(node, 'fps', 24)))
    return _pat_out(ev, node, f)


def n_pat_gradient_shaped(ev, node):
    c = ev.ctx
    vec = ev.input(node, 'Vector', VECTOR) if ev.has_link(node, 'Vector') \
        else c.generated
    centre = ev.input(node, 'Center', VECTOR)
    scale = ev.input(node, 'Scale', VALUE)
    rot = ev.input(node, 'Rotation', VALUE)
    q = (np.asarray(vec, np.float32) - np.asarray(centre, np.float32)) * \
        scale[:, None]
    ca, sa = np.cos(-rot), np.sin(-rot)
    x = q[:, 0] * ca - q[:, 1] * sa
    y = q[:, 0] * sa + q[:, 1] * ca
    z = q[:, 2]
    shape = str(_prop(node, 'shape', 'LINEAR'))
    if shape == 'REFLECTED':
        f = 1.0 - np.abs(x)
    elif shape == 'SPHERICAL':
        f = 1.0 - np.sqrt(x * x + y * y + z * z)
    elif shape == 'QUADRATIC':
        r = np.maximum(1.0 - np.sqrt(x * x + y * y + z * z), 0.0)
        f = r * r
    elif shape == 'SQUARE':
        f = 1.0 - np.maximum(np.abs(x), np.abs(y))
    elif shape == 'DIAMOND':
        f = 1.0 - (np.abs(x) + np.abs(y))
    elif shape == 'CONICAL':
        f = np.arctan2(y, x) / (2.0 * np.pi) + 0.5
    elif shape == 'SPIRAL':
        f = np.arctan2(y, x) / (2.0 * np.pi) + 0.5 + \
            np.sqrt(x * x + y * y)
        f = f - np.floor(f)
    else:
        f = x + 0.5
    rep = str(_prop(node, 'repeat', 'NONE'))
    if rep == 'REPEAT':
        f = f - np.floor(f)
    elif rep == 'PINGPONG':
        h = (f * 0.5 - np.floor(f * 0.5)) * 2.0    # sawtooth 0..2
        f = 1.0 - np.abs(h - 1.0)                  # triangle 0..1..0
    f = np.clip(f, 0.0, 1.0)
    ease = str(_prop(node, 'easing', 'NONE'))
    if ease == 'SMOOTH':
        f = f * f * (3.0 - 2.0 * f)
    elif ease == 'SHARP':
        f = f * f
    return _pat_out(ev, node, f.astype(np.float32))


def n_pat_cells_tex(ev, node):
    p = _pat_vec(ev, node)
    f, cid = PT.cells(p, ev.input(node, 'Randomness', VALUE).mean(),
                      _CELL_FEATURE.get(_prop(node, 'feature', 'F1'), 0))
    out = _pat_out(ev, node, f)
    out['Cell ID'] = cid
    return out


def n_pat_static(ev, node):
    p = _pat_vec(ev, node)
    frame = int(ev.ctx.frame) if _prop(node, 'animate', True) else 0
    f = PT.tv_static(p, frame)
    return _pat_out(ev, node, f)


def n_pat_fur_tufts(ev, node):
    """R209: round, tapering tuft cross-sections -- the real shell-fur
    texture. Height is the radial cone field (peak at each tuft's centre,
    zero at its rim); alpha-testing it against the shell height keeps a
    disc that shrinks per layer into a strand tip. Random is the winning
    tuft's hash, for per-strand colour variation."""
    p = _pat_vec(ev, node)
    f, rnd = PT.fur_tufts(p,
                          ev.input(node, 'Coverage', VALUE).mean(),
                          ev.input(node, 'Taper', VALUE).mean(),
                          ev.input(node, 'Variation', VALUE).mean())
    out = _pat_out(ev, node, f)
    return {'Color': out['Color'], 'Height': f, 'Random': rnd}


# ------------------------------------------------------- the 2D media (R232)
#
# Hatching, Scribble, Stipple, Charcoal, Paint Strokes, Wash and Paper --
# core/media.py through the pattern-node conventions, plus three things the
# rest of the shelf does not have: a per-pixel TONE input (the converter
# road: a Shader to RGB luminance, a Facing, a dot with a light direction),
# a SCREEN space that puts the marks on the camera's own paper, and a BOIL
# that redraws the marks every N frames through the salt.


def _md_param(ev, node, name, default):
    """One media dial as a float32.

    The socket DEFAULT when unlinked -- exactly the number the GPU twin
    reads, so a dial that reaches a floor (the charcoal's streak stretch)
    lands the same cell on both devices; the batch mean when linked, a
    CPU-only road (the emitter refuses linked media scalars by name).
    """
    if ev.has_link(node, name):
        return np.float32(ev.input(node, name, VALUE).mean())
    for s in node.get('inputs', []):
        if s.get('name') == name or s.get('identifier') == name:
            d = s.get('default')
            try:
                return np.float32(d[0] if hasattr(d, '__len__') else d)
            except (TypeError, ValueError, IndexError):
                return np.float32(default)
    return np.float32(default)


def _md_xy(ev, node):
    """The medium's 2D coordinate.

    VECTOR space: the Vector input (generated when unlinked) times Scale,
    x and y. SCREEN space: the camera's paper in units of the frame
    height, (px + .5) / H and (py + .5) / H times Scale -- so Scale is
    the number of pattern cells across the frame's height whatever the
    resolution -- and zeros off the pixel grid (a ray hit), exactly as
    the Window coordinate answers there. VIEW space (R233): the camera's
    sphere, the eye-to-point direction octahedrally unfolded (media.
    view_coords) times Scale -- the marks stay fixed on the scene as the
    camera turns, Obra Dinn's cure for the shower door.
    """
    c = ev.ctx
    space = str(_prop(node, 'space', 'VECTOR'))
    if space == 'SCREEN':
        xy = np.zeros((c.n, 2), np.float32)
        if c.px is not None and c.width:
            h = np.float32(c.height)
            xy[:, 0] = (np.asarray(c.px, np.float32) + np.float32(0.5)) / h
            xy[:, 1] = (np.asarray(c.py, np.float32) + np.float32(0.5)) / h
        xy = xy * ev.input(node, 'Scale', VALUE)[:, None]
    elif space == 'VIEW':
        # R233: the camera's sphere -- the eye-to-point direction, in the
        # SAME float32 ops as the GPU (hal_P - hal_eye, L1, fold)
        P = np.asarray(c.P, np.float32)
        eye = np.asarray(c.camera_pos, np.float32)
        dx = P[:, 0] - eye[0]
        dy = P[:, 1] - eye[1]
        dz = P[:, 2] - eye[2]
        u, v = MD.view_coords(dx, dy, dz)
        xy = np.stack([u, v], 1) * ev.input(node, 'Scale', VALUE)[:, None]
    else:
        xy = _pat_vec(ev, node)[:, :2]
    return (np.ascontiguousarray(xy[:, 0], np.float32),
            np.ascontiguousarray(xy[:, 1], np.float32))


def _md_salt(ev, node):
    return MD.salt_for(int(_prop(node, 'seed', 0)), int(ev.ctx.frame or 0),
                       int(_prop(node, 'boil', 0)))


def _md_rots(ev, node, fan=180.0):
    L = max(min(int(_prop(node, 'layers', 2)), 4), 1)
    ang = float(_md_param(ev, node, 'Angle', 45.0))
    return [MD.rotation(ang, k, L, fan) for k in range(L)]


def _md_has_socket(node, name):
    return any(s.get('name') == name or s.get('identifier') == name
               for s in node.get('inputs', ()))


def _md_tone(ev, node):
    """The medium's per-pixel tone, indicated (R235): Indication 1 draws
    the medium everywhere, 0 leaves the paper bare -- tone' = 1 - (1 -
    tone) * indication, the same expression as the GPU twin. A node
    saved before the socket existed reads Indication 1."""
    tone = ev.input(node, 'Tone', VALUE).astype(np.float32)
    if not _md_has_socket(node, 'Indication'):
        return tone
    ind = ev.input(node, 'Indication', VALUE).astype(np.float32)
    return (np.float32(1.0) - (np.float32(1.0) - tone) * ind).astype(np.float32)


def _md_direction(ev, node):
    """R235: the per-pixel bin coordinate of a FORM / SLOPE hatch (None
    for ANGLE): the tangent from the same N and V the matcap frame reads
    (`n_halcyon_matcap_uv`), in the medium's domain, binned."""
    mode = str(_prop(node, 'direction', 'ANGLE')).upper()
    if mode not in ('FORM', 'SLOPE'):
        return None
    c = ev.ctx
    N = M.normalize(c.N)
    V = -M.normalize(c.I)
    screen = str(_prop(node, 'space', 'VECTOR')) == 'SCREEN'
    tx, ty = MD.tangent_2d(N, V, mode, screen)
    return MD.direction_bins(tx, ty)


def _md_directed(ev, node, fn, x, y, tone, fan, *args):
    """Evaluate a lane medium with its Direction: one coherent field at
    the Angle, or the twelve-bin cross-fade of FORM / SLOPE."""
    b = _md_direction(ev, node)
    if b is None:
        return fn(x, y, tone, _md_rots(ev, node, fan), *args)
    L = max(min(int(_prop(node, 'layers', 2)), 4), 1)
    table = MD.bin_rotations(float(_md_param(ev, node, 'Angle', 45.0)),
                             L, fan)
    return MD.blend_bins(fn, x, y, tone, b, table, *args)


def n_md_hatching(ev, node):
    x, y = _md_xy(ev, node)
    f = _md_directed(ev, node, MD.hatching, x, y, _md_tone(ev, node), 180.0,
                     _md_param(ev, node, 'Width', 0.35),
                     _md_param(ev, node, 'Length', 6.0),
                     _md_param(ev, node, 'Wobble', 0.5),
                     _md_param(ev, node, 'Breaks', 0.2), _md_salt(ev, node))
    return _pat_out(ev, node, f)


def n_md_scribble(ev, node):
    x, y = _md_xy(ev, node)
    f = _md_directed(ev, node, MD.scribble, x, y, _md_tone(ev, node),
                     MD.SCRIBBLE_FAN,
                     _md_param(ev, node, 'Width', 0.3),
                     _md_param(ev, node, 'Curl', 0.5),
                     _md_param(ev, node, 'Pressure', 0.7),
                     _md_param(ev, node, 'Grain', 0.6), _md_salt(ev, node),
                     _md_param(ev, node, 'Blend', 0.0))
    return _pat_out(ev, node, f)


def n_md_stipple(ev, node):
    x, y = _md_xy(ev, node)
    f = MD.stipple(x, y, _md_tone(ev, node),
                   _md_param(ev, node, 'Size', 0.6),
                   _md_param(ev, node, 'Jitter', 0.8),
                   _md_param(ev, node, 'Fine', 1.0), _md_salt(ev, node),
                   str(_prop(node, 'placement', 'SIZE')))
    return _pat_out(ev, node, f)


def n_md_charcoal(ev, node):
    x, y = _md_xy(ev, node)
    f = MD.charcoal(x, y, _md_tone(ev, node),
                    MD.rotation(float(_md_param(ev, node, 'Angle', 20.0))),
                    _md_param(ev, node, 'Grain', 0.6),
                    _md_param(ev, node, 'Streak', 0.5),
                    _md_param(ev, node, 'Smudge', 0.4), _md_salt(ev, node),
                    _md_param(ev, node, 'Blend', 0.0))
    return _pat_out(ev, node, f)


def n_md_paint(ev, node):
    """Colour: the canvas under the paint, each dab's value modulating
    the paint colour (Color 2, per-pixel -- link a lit colour there and
    the strokes carry it). Fac: the composite paint value, 0 on bare
    canvas. Stroke ID: the winning dab's hash."""
    x, y = _md_xy(ev, node)
    val, alpha, sid = MD.paint_strokes(
        x, y, MD.rotation(float(_md_param(ev, node, 'Angle', 25.0))),
        _md_param(ev, node, 'Length', 2.6),
        _md_param(ev, node, 'Width', 0.85),
        MD.paint_slope(_md_param(ev, node, 'Spread', 0.5)),
        _md_param(ev, node, 'Bristles', 0.6),
        _md_param(ev, node, 'Variation', 0.3), _md_salt(ev, node))
    canvas = ev.input(node, 'Color 1', RGBA)
    paint = ev.input(node, 'Color 2', RGBA)
    # `val` is the PREMULTIPLIED paint value of the two-deep composite
    # and `alpha` its total coverage, so this is one over-composite
    col = canvas * (1.0 - alpha)[:, None] + paint * val[:, None]
    col[:, 3] = 1.0
    return {'Color': col.astype(np.float32), 'Fac': val, 'Stroke ID': sid}


def n_md_wash(ev, node):
    x, y = _md_xy(ev, node)
    f = MD.wash(x, y, _md_tone(ev, node),
                int(_prop(node, 'levels', 3)),
                _md_param(ev, node, 'Pooling', 0.6),
                _md_param(ev, node, 'Granulation', 0.4),
                _md_param(ev, node, 'Bleed', 0.4), _md_salt(ev, node))
    return _pat_out(ev, node, f)


def n_md_paper(ev, node):
    x, y = _md_xy(ev, node)
    f = MD.paper(x, y, _md_param(ev, node, 'Tooth', 0.6),
                 _md_param(ev, node, 'Fibres', 0.3),
                 _md_param(ev, node, 'Mottle', 0.4), _md_salt(ev, node))
    return _pat_out(ev, node, f)



def n_halcyon_matcap_uv(ev, node):
    """Sphere-map coordinates from the view-space normal.

    The trick 1990s renderers used for environment reflections, and the same one
    a modern matcap uses: index a picture of a lit sphere by where the normal
    points relative to the camera. One image carries an entire material.
    """
    c = ev.ctx
    N = M.normalize(c.N)
    V = -M.normalize(c.I)
    up = np.array([0.0, 0.0, 1.0], np.float32)
    right = M.normalize(np.cross(np.broadcast_to(up[None, :], V.shape), V))
    degenerate = (right * right).sum(1) < 1e-8
    if degenerate.any():
        right[degenerate] = np.array([1.0, 0.0, 0.0], np.float32)
    upv = np.cross(V, right)
    # source REFLECTION projects the mirror direction instead of the
    # normal -- BI's texco Refl, the env-map chrome trick
    P3 = M.reflect(-V, N) if _prop(node, 'source', 'NORMAL') == \
        'REFLECTION' else N
    x = M.dot(P3, right)
    y = M.dot(P3, upv)
    scale = ev.input(node, 'Scale', VALUE)
    # Centered maps the sphere about the origin (-0.5..0.5) instead of
    # image space (0..1): |vector| then measures distance from the sphere
    # CENTRE, which is what a Spherical gradient wants. Offset shifts the
    # result either way -- the mapping controls a matcap-driven gradient
    # needs to land where the artist points it.
    centre = np.float32(0.0 if _prop(node, 'centered', False) else 0.5)
    off = ev.input(node, 'Offset', VECTOR)   # missing socket coerces to zero
    uv = np.stack([x * 0.5 * scale + centre, y * 0.5 * scale + centre,
                   np.zeros(ev.n, np.float32)], axis=1) + \
        np.asarray(off, np.float32)
    return {'Vector': uv.astype(np.float32), 'Facing':
            np.clip(M.dot(N, V), 0.0, 1.0).astype(np.float32)}




def _bi_slot_prelude(ev, node, tin):
    """do_material_tex's texture-output stage, per slot.

    Runs BEFORE the channel split, exactly as the C does: RGBToIntensity
    collapses an RGB result to its Rec.709 luminance and clears the RGB
    flag; Negative inverts whatever is left. Returns (tin, rgb, alpha,
    is_rgb) -- `rgb`/`alpha` are None unless the slot's texture yields
    colour (`tex_rgb` prop, set by the importer from the texture kind
    and its colorband, mirroring multitex's TEX_RGB return)."""
    from .bitex import rec709_lum
    is_rgb = bool(_prop(node, 'tex_rgb', False))
    rgb = alpha = None
    if is_rgb:
        col = ev.input(node, 'Color', RGBA)
        rgb = col[:, :3]
        alpha = ev.input(node, 'Alpha', VALUE)
        # imagewrap's alpha law, verbatim (R158): CALCALPHA replaces
        # the alpha with max(r,g,b); NEGALPHA inverts whatever was
        # decided. (No Use Alpha at all leaves the input at its
        # default 1.0 -- the importer simply does not wire it.)
        if bool(_prop(node, 'calc_alpha', False)):
            alpha = rgb.max(axis=1).astype(np.float32)
        if bool(_prop(node, 'neg_alpha', False)):
            alpha = (1.0 - alpha).astype(np.float32)
        if bool(_prop(node, 'rgbtoint', False)):
            tin = rec709_lum(rgb)
            is_rgb = False
            rgb = alpha = None
    if bool(_prop(node, 'negative', False)):
        if is_rgb:
            rgb = (1.0 - rgb).astype(np.float32)
        tin = (1.0 - tin).astype(np.float32)
    return tin, rgb, alpha, is_rgb


def n_bi_influence(ev, node):
    """BI's value-channel influence: texture_value_blend as a node.

    Vectorized element-for-element against bitex.texture_value_blend
    (the scalar reference transcription), so a linked Factor or DVar
    behaves per pixel and constants match the C exactly. The slot
    prelude runs first: an RGB-yielding texture (colorband clouds, an
    image) drives a value channel by its Rec.709 LUMINANCE -- or its
    alpha under AlphaMix -- never by the raw pre-band intensity; the
    field's porcelain mask lost its banded marbling to
    exactly that difference."""
    base = ev.input(node, 'Base', VALUE)
    tin = ev.input(node, 'Intensity', VALUE)
    tin, rgb, alpha, is_rgb = _bi_slot_prelude(ev, node, tin)
    if is_rgb:
        from .bitex import rec709_lum
        tin = alpha if bool(_prop(node, 'alphamix', False)) \
            else rec709_lum(rgb)
    fac = ev.input(node, 'Factor', VALUE)
    dvar = ev.input(node, 'DVar', VALUE)
    mode = _prop(node, 'blend', 'MIX')
    facg = np.abs(fac)
    fact0 = tin * facg
    facm0 = 1.0 - fact0
    flip = fac < 0.0
    fact = np.where(flip, facm0, fact0)
    facm = np.where(flip, fact0, facm0)
    if mode == 'MIX':
        out = fact * dvar + facm * base
    elif mode == 'MUL':
        out = (1.0 - facg + fact * dvar) * base
    elif mode == 'SCREEN':
        out = 1.0 - (1.0 - facg + fact * (1.0 - dvar)) * (1.0 - base)
    elif mode == 'SUB':
        out = -fact * dvar + base
    elif mode == 'ADD':
        out = fact * dvar + base
    elif mode == 'DIV':
        out = np.where(dvar != 0.0,
                       facm * base + fact * base
                       / np.where(dvar != 0.0, dvar, 1.0), 0.0)
    elif mode == 'DIFF':
        out = facm * base + fact * np.abs(dvar - base)
    elif mode == 'DARK':
        # verbatim 2.79 (R155): min(out,tex)*fact + out*facm
        out = np.minimum(base, dvar) * fact + base * facm
    elif mode == 'LIGHT':
        col = fact * dvar
        out = np.where(col > base, col, base)
    elif mode == 'OVERLAY':
        low = base * (1.0 - facg + 2.0 * fact * dvar)
        high = 1.0 - (1.0 - facg + 2.0 * fact * (1.0 - dvar)) \
            * (1.0 - base)
        out = np.where(base < 0.5, low, high)
    elif mode == 'SOFT':
        # verbatim 2.79 (R155): the last (base*scf) term is UNSCALED
        scf = 1.0 - (1.0 - dvar) * (1.0 - base)
        out = facm * base + fact * ((1.0 - base) * dvar * base) \
            + (base * scf)
    elif mode == 'LINEAR':
        out = np.where(dvar > 0.5,
                       base + fact * (2.0 * (dvar - 0.5)),
                       base + fact * (2.0 * dvar - 1.0))
    else:
        out = np.zeros_like(base)
    return {'Value': np.asarray(out, np.float32)}


def n_bi_rgb_blend(ev, node):
    """BI's colour-channel influence: texture_rgb_blend as a node.

    do_material_tex's colour mapping, exactly: after the slot prelude,
    an RGB-yielding texture supplies tcol and its per-pixel factor is
    the texture's ALPHA (unless the same slot also maps Alpha without
    AlphaMix, where the intensity stays); an intensity texture
    supplies only the factor, and tcol is the SLOT's own colour --
    the swatch in the Influence panel, not the texture. The old
    import sent the grey texture through a MixRGB at a constant
    factor: the per-pixel modulation BI puts in the FACTOR was lost,
    and the slot colour never existed."""
    from .bitex import texture_rgb_blend
    base = ev.input(node, 'Base', RGBA)[:, :3]
    tin = ev.input(node, 'Intensity', VALUE)
    tin, rgb, alpha, is_rgb = _bi_slot_prelude(ev, node, tin)
    if is_rgb:
        tcol = rgb
        if bool(_prop(node, 'map_alpha', False)):
            if bool(_prop(node, 'alphamix', False)):
                tin = alpha
        else:
            tin = alpha
    else:
        slot = ev.input(node, 'Slot Color', RGBA)
        tcol = slot[:, :3]
    fac = float(np.asarray(ev.input(node, 'Factor', VALUE)).reshape(-1)[0])
    mode = _prop(node, 'blend', 'MIX')
    out = texture_rgb_blend(tcol, base, tin, np.float32(fac), mode)
    a = np.ones(out.shape[0], np.float32)
    return {'Color': np.concatenate([out, a[:, None]],
                                    axis=1).astype(np.float32)}


def n_bi_texture(ev, node):
    """The Blender Internal texture node: core/bitex.py evaluated at the
    node's classic-space coordinates. Colour textures return their RGB;
    intensity textures return grey, exactly as BI presented them."""
    from . import bitex as BX
    props = {k: _prop(node, k) for k in (
        'tex_type', 'noise_basis', 'noise_basis2', 'wave', 'hard_noise',
        'noise_size', 'noise_depth', 'turbulence', 'clouds_color',
        'wood_type', 'marble_type', 'blend_type', 'blend_flip',
        'stucci_type', 'musgrave_type', 'mg_h', 'mg_lacunarity',
        'mg_octaves', 'mg_offset', 'mg_gain', 'ns_outscale', 'vn_w1',
        'vn_w2', 'vn_w3', 'vn_w4', 'vn_mexp', 'vn_distm', 'vn_coltype',
        'dist_amount', 'bright', 'contrast', 'saturation', 'rgb_factors',
        'use_clamp', 'classic_space', 'tex_offset', 'tex_size',
        'use_colorband', 'coba_ipotype', 'coba')}
    if props.get('use_clamp') is None:
        props['use_clamp'] = True
    if props.get('classic_space') is None:
        props['classic_space'] = True
    params = BX.node_params(props)
    vec = _tex_vector(ev, node, 'generated')
    tv = BX.classic_texvec(vec, props.get('tex_offset') or (0, 0, 0),
                           props.get('tex_size') or (1, 1, 1),
                           bool(props.get('classic_space', True)))
    tin, rgba = BX.evaluate(params, tv, frame=int(ev.ctx.frame))
    if rgba is not None:
        col = rgba
        alpha = rgba[:, 3]
    else:
        col = np.stack([tin, tin, tin, np.ones_like(tin)], axis=1)
        alpha = np.ones_like(tin)
    return {'Color': col.astype(np.float32), 'Fac': tin.astype(np.float32),
            'Alpha': alpha.astype(np.float32)}


# ------------------------------------------- the R216 families' evaluators

_TWO_PI = np.float32(2.0 * np.pi)


def _vec_uv(ev, node):
    return np.array(_tex_vector(ev, node, 'uv'), np.float32, copy=True)


# ---- R253: the mapping helpers both tri-planar nodes and the Object
# Projection share, so the roads cannot drift. Every expression is
# ordered exactly as its GLSL twin in gpu/emit.py ((a + b) + c, never
# a + (b + c)) and runs in float32.

_F32_HALF = np.float32(0.5)
_F32_ONE = np.float32(1.0)


def _vec_or_normal(ev, node):
    """The Normal input when linked, else the shading normal (the GPU
    reads em.input or hal_N)."""
    if ev.has_link(node, 'Normal'):
        return np.asarray(ev.input(node, 'Normal', VECTOR), np.float32)
    return np.asarray(ev.ctx.N, np.float32)


def _tri_planar_frames(v, n, sc, blend):
    """Tri-planar texturing's three frames and weights (Geiss, GPU Gems 3
    ch. 1): w_i = max(|n_i| - t, 0) with t = (1 - Blend) * 0.5 (0.5 is
    below 1/sqrt(3), so a unit normal's dominant axis always survives),
    normalised over (wx + wy) + wz; the UV pairs are the Image Texture's
    Box pairs (`_box_project`: X -> (y, z), Y -> (x, z), Z -> (x, y)),
    so an axis-aligned normal reproduces the Box answer. Returns
    ((ux, vx), (uy, vy), (uz, vz), (wx, wy, wz)), float32 lanes."""
    a = np.abs(n)
    t = (_F32_ONE - np.clip(blend, 0.0, 1.0).astype(np.float32)) * _F32_HALF
    wx = np.maximum(a[:, 0] - t, np.float32(0.0))
    wy = np.maximum(a[:, 1] - t, np.float32(0.0))
    wz = np.maximum(a[:, 2] - t, np.float32(0.0))
    s = np.maximum((wx + wy) + wz, np.float32(1e-9))
    wx = wx / s
    wy = wy / s
    wz = wz / s
    ux = v[:, 1] / sc
    vx = v[:, 2] / sc
    uy = v[:, 0] / sc
    vy = v[:, 2] / sc
    uz = v[:, 0] / sc
    vz = v[:, 1] / sc
    return ((ux, vx), (uy, vy), (uz, vz),
            (wx.astype(np.float32), wy.astype(np.float32),
             wz.astype(np.float32)))


def _lit8(x):
    """A scalar as the GPU reads it: gpu/emit.Emitter._m prints every
    baked literal with 8 significant digits (`{:.8g}`), so the CPU
    rounds through the same decimal before casting to float32 -- both
    devices then read one number, bit for bit."""
    try:
        return np.float32(float(f'{float(x):.8g}'))
    except (TypeError, ValueError):
        return np.float32(0.0)


def _rot2(v, cx, cy, ang):
    ca, sa = np.cos(ang), np.sin(ang)
    x = v[:, 0] - cx
    y = v[:, 1] - cy
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = x * ca - y * sa + cx
    out[:, 1] = x * sa + y * ca + cy
    return out


def n_u16_light_meter(ev, node):
    """R216: how much lamp light lands here -- Lambert against the real
    lamp list, simplified falloffs (a lit/unlit driver, not radiometry:
    sun constant, points 1/(1+r^2), spot cone, optional occlusion ray).
    Invert Fac into Self-Illumination and a material glows in the dark."""
    c = ev.ctx
    from . import lights as LI
    n = c.n
    N = M.normalize(c.N)
    total = np.zeros((n, 3), np.float32)
    lamps = []
    try:
        lamps = LI.frame_lights(c.scene, c.settings)
    except Exception:                                           # noqa: BLE001
        lamps = list(getattr(c.scene, 'lights', []) or [])
    want_shadow = bool(_prop(node, 'shadows', False)) and \
        getattr(c, 'bvh', None) is not None
    for l in lamps:
        lt = str(getattr(l, 'type', 'POINT'))
        col = np.asarray(getattr(l, 'color', (1, 1, 1)), np.float32)
        en = float(getattr(l, 'energy', 1.0))
        if lt == 'AMBIENT':
            total += col[None, :] * en
            continue
        # R254: the meter reads what the lamp gives a diffuse surface --
        # nothing from an ambient-only, Only Shadow or Specular Only
        # lamp, a minus sign from a Negative one, and the frame's style
        # gain on the energy (x 1.0 for a steady lamp, exact). It used
        # to read the raw Power of every lamp in the list
        l_sign = LI.lights_volume(l)
        if l_sign == 0.0 or not getattr(l, 'affect_diffuse', True) \
                or getattr(l, 'specular_only', False):
            continue
        en = l_sign * (en * float(getattr(l, 'style_gain', 1.0)))
        if lt == 'SUN':
            L = -np.asarray(getattr(l, 'direction', (0, 0, -1)),
                            np.float32)
            L = L / max(float(np.linalg.norm(L)), 1e-9)
            Lv = np.broadcast_to(L[None, :], (n, 3))
            dist = np.full(n, 1e6, np.float32)
            att = np.ones(n, np.float32)
        else:
            pos = np.asarray(getattr(l, 'position', (0, 0, 0)),
                             np.float32)
            dv = pos[None, :] - c.P
            dist = np.sqrt((dv * dv).sum(1)).astype(np.float32)
            Lv = dv / np.maximum(dist, 1e-9)[:, None]
            att = (1.0 / (1.0 + dist * dist)).astype(np.float32)
            if lt == 'SPOT':
                ax = np.asarray(getattr(l, 'direction', (0, 0, -1)),
                                np.float32)
                ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
                cd = (-Lv * ax[None, :]).sum(1)
                if LI.spot_scale_on(l):
                    # R254: the elliptical cone's own cosine
                    cd = LI.scaled_cos(l, Lv.astype(np.float32),
                                       cd.astype(np.float32))
                co = np.cos(float(getattr(l, 'spot_size', 1.2)) * 0.5)
                blend = max(float(getattr(l, 'spot_blend', 0.15)), 1e-4)
                ci = np.cos(float(getattr(l, 'spot_size', 1.2)) * 0.5
                            * (1.0 - blend))
                t = np.clip((cd - co) / max(ci - co, 1e-6), 0.0, 1.0)
                att = att * t * t
        ndl = np.maximum((N * Lv).sum(1), 0.0).astype(np.float32)
        vis = np.ones(n, np.float32)
        if want_shadow:
            try:
                org = c.P + N * np.float32(1e-3)
                occ = c.bvh.occluded(org, Lv,
                                     np.maximum(dist - 2e-3, 1e-4))
                vis = np.where(occ, 0.0, 1.0).astype(np.float32)
            except Exception:                                   # noqa: BLE001
                pass
        total += col[None, :] * (en * ndl * att * vis)[:, None]
    total *= ev.input(node, 'Exposure', VALUE)[:, None]
    luma = (total * np.array([0.2126, 0.7152, 0.0722],
                             np.float32)[None, :]).sum(1)
    return {'Color': np.concatenate(
        [total, np.ones((n, 1), np.float32)], 1).astype(np.float32),
        'Fac': np.clip(luma, 0.0, 1.0).astype(np.float32)}


def n_u16_timer(ev, node):
    c = ev.ctx
    frame = np.full(c.n, float(c.frame), np.float32)
    sec = np.full(c.n, float(c.time), np.float32)
    lf = np.maximum(ev.input(node, 'Loop Frames', VALUE), 1.0)
    loop = (frame / lf) % 1.0
    return {'Frame': frame, 'Seconds': sec,
            'Loop': loop.astype(np.float32)}


def n_u16_oscillator(ev, node):
    c = ev.ctx
    t = np.float32(c.time) * ev.input(node, 'Speed', VALUE) \
        + ev.input(node, 'Phase', VALUE)
    wave = str(_prop(node, 'wave', 'SINE'))
    f = t % 1.0
    if wave == 'SQUARE':
        w = (f < 0.5).astype(np.float32)
    elif wave == 'TRIANGLE':
        w = (1.0 - np.abs(2.0 * f - 1.0)).astype(np.float32)
    elif wave == 'SAW':
        w = f.astype(np.float32)
    else:
        w = (np.sin(t * _TWO_PI) * 0.5 + 0.5).astype(np.float32)
    lo = ev.input(node, 'Min', VALUE)
    hi = ev.input(node, 'Max', VALUE)
    return {'Value': (lo + (hi - lo) * w).astype(np.float32)}


def n_u16_counter(ev, node):
    c = ev.ctx
    step = np.maximum(ev.input(node, 'Frames Per Step', VALUE), 1.0)
    mod = np.maximum(ev.input(node, 'Modulo', VALUE), 1.0)
    off = ev.input(node, 'Offset', VALUE)
    v = (np.floor(np.float32(c.frame) / step) + off) % mod
    return {'Value': v.astype(np.float32)}


def n_u16_pulse(ev, node):
    c = ev.ctx
    per = np.maximum(ev.input(node, 'Period', VALUE), 1.0)
    wid = ev.input(node, 'Width', VALUE)
    ph = ev.input(node, 'Phase', VALUE)
    m = (np.float32(c.frame) - ph) % per
    return {'Fac': (m < wid).astype(np.float32)}


def n_u16_gate(ev, node):
    v = ev.input(node, 'Value', VALUE)
    th = ev.input(node, 'Threshold', VALUE)
    so = np.maximum(ev.input(node, 'Softness', VALUE), 0.0)
    hard = (v >= th).astype(np.float32)
    t = np.clip((v - (th - so)) / np.maximum(2.0 * so, 1e-9), 0.0, 1.0)
    smooth = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    out = np.where(so > 0.0, smooth, hard).astype(np.float32)
    if _prop(node, 'invert', False):
        out = (1.0 - out).astype(np.float32)
    return {'Fac': out}


def n_u16_selector(ev, node):
    idx = ev.input(node, 'Index', VALUE)
    cols = [ev.input(node, f'Color {k}', RGBA) for k in (1, 2, 3, 4)]
    i = np.floor(idx)
    i = (i % 4.0) if _prop(node, 'wrap', True) else np.clip(i, 0.0, 3.0)
    i = i.astype(np.int64)
    stack = np.stack(cols, 0)
    return {'Color': stack[i, np.arange(idx.shape[0])].astype(np.float32)}


def n_u16_color_key(ev, node):
    col = ev.input(node, 'Color', RGBA)[:, :3]
    key = ev.input(node, 'Key', RGBA)[:, :3]
    tol = np.maximum(ev.input(node, 'Tolerance', VALUE), 0.0)
    so = np.maximum(ev.input(node, 'Softness', VALUE), 1e-6)
    d = np.sqrt(((col - key) ** 2).sum(1)).astype(np.float32)
    t = np.clip((d - tol) / so, 0.0, 1.0)
    fac = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return {'Fac': fac, 'Matte': (1.0 - fac).astype(np.float32)}


def n_u16_measure(ev, node):
    c = ev.ctx
    mode = str(_prop(node, 'mode', 'ORIGIN'))
    sc = np.maximum(ev.input(node, 'Scale', VALUE), 1e-9)
    if mode == 'POINT':
        ref = ev.input(node, 'Point', VECTOR)
        d = np.sqrt(((c.P - ref) ** 2).sum(1))
    elif mode == 'CAMERA':
        d = np.sqrt(((c.P - c.camera_pos[None, :]) ** 2).sum(1))
    elif mode == 'AXIS_X':
        d = c.P[:, 0]
    elif mode == 'AXIS_Y':
        d = c.P[:, 1]
    elif mode == 'AXIS_Z':
        d = c.P[:, 2]
    else:
        org = c.object_loc if getattr(c, 'object_loc', None) is not None \
            else np.zeros((c.n, 3), np.float32)
        d = np.sqrt(((c.P - org) ** 2).sum(1))
    return {'Fac': (d / sc).astype(np.float32)}


def n_u16_step_ramp(ev, node):
    f = np.clip(ev.input(node, 'Fac', VALUE), 0.0, 1.0)
    steps = np.maximum(ev.input(node, 'Steps', VALUE), 1.0)
    band = np.minimum(np.floor(f * steps), steps - 1.0)
    q = band / np.maximum(steps - 1.0, 1.0)
    a = ev.input(node, 'Color 1', RGBA)
    b = ev.input(node, 'Color 2', RGBA)
    return {'Color': (a + (b - a) * q[:, None]).astype(np.float32),
            'Band': band.astype(np.float32)}


def n_u16_wobble(ev, node):
    c = ev.ctx
    v = ev.input(node, 'Value', VALUE)
    amt = ev.input(node, 'Amount', VALUE)
    sp = ev.input(node, 'Speed', VALUE)
    seed = int(_prop(node, 'seed', 0))
    t = np.float32(c.time) * sp + np.float32(seed * 13.7)
    p = np.stack([t, np.full_like(t, 0.37), np.full_like(t, 0.61)], 1)
    w = PT.value_noise(np.ascontiguousarray(p, np.float32))
    return {'Value': (v + (w * 2.0 - 1.0) * amt).astype(np.float32)}


def n_u16_frame_blend(ev, node):
    c = ev.ctx
    a = ev.input(node, 'A', RGBA)
    b = ev.input(node, 'B', RGBA)
    s = ev.input(node, 'Start Frame', VALUE)
    e = ev.input(node, 'End Frame', VALUE)
    t = np.clip((np.float32(c.frame) - s) / np.maximum(e - s, 1e-6),
                0.0, 1.0).astype(np.float32)
    return {'Color': (a + (b - a) * t[:, None]).astype(np.float32),
            'Fac': t}


def n_u16_blackbody(ev, node):
    """Planckian locus, the era's polynomial fit -- pure arithmetic, so
    both devices agree to float rounding."""
    k = np.clip(ev.input(node, 'Kelvin', VALUE), 1000.0, 12000.0)
    t = k / 100.0
    r = np.where(t <= 66.0, 1.0,
                 np.clip(1.292936 * (np.maximum(t - 60.0, 1e-3)
                                     ** -0.1332047), 0.0, 1.0))
    g = np.where(
        t <= 66.0,
        np.clip((0.3900816 * np.log(np.maximum(t, 1e-3)) - 0.6318414),
                0.0, 1.0),
        np.clip(1.129891 * (np.maximum(t - 60.0, 1e-3)
                             ** -0.0755148), 0.0, 1.0))
    b = np.where(t >= 66.0, 1.0,
                 np.where(t <= 19.0, 0.0,
                          np.clip(0.5432068 * np.log(np.maximum(
                              t - 10.0, 1e-3)) - 1.19625, 0.0, 1.0)))
    n = k.shape[0]
    return {'Color': np.stack([r, g, b, np.ones(n)], 1).astype(np.float32)}


def n_u16_compare(ev, node):
    a = ev.input(node, 'A', VALUE)
    b = ev.input(node, 'B', VALUE)
    eps = np.maximum(ev.input(node, 'Epsilon', VALUE), 0.0)
    eq = (np.abs(a - b) <= eps).astype(np.float32)
    return {'Equal': eq,
            'Greater': ((a > b) & (eq < 0.5)).astype(np.float32),
            'Less': ((a < b) & (eq < 0.5)).astype(np.float32)}


def n_u16_on_frame(ev, node):
    c = ev.ctx
    s = ev.input(node, 'Start Frame', VALUE)
    e = ev.input(node, 'End Frame', VALUE)
    f = np.float32(c.frame)
    return {'Fac': ((f >= s) & (f <= e)).astype(np.float32)}


# --- the vector family ---------------------------------------------------


def n_v16_array(ev, node):
    """R216: decal placement. The nearest copy's LOCAL frame comes back
    0..1-centred at .5, so an Image Texture on CLIP extension lands the
    decal once per copy; Index and Random tell the copies apart."""
    v = _vec_uv(ev, node)
    ctr = ev.input(node, 'Center', VECTOR)
    size = np.maximum(ev.input(node, 'Size', VALUE), 1e-6)
    rot = ev.input(node, 'Rotation', VALUE)
    jit = ev.input(node, 'Jitter', VALUE)
    mode = str(_prop(node, 'mode', 'CIRCLE'))
    count = max(int(_prop(node, 'count', 8)), 1)
    sides = max(int(_prop(node, 'sides', 5)), 2)
    orient = bool(_prop(node, 'orient', True))
    x = v[:, 0] - ctr[:, 0]
    y = v[:, 1] - ctr[:, 1]
    n = v.shape[0]
    if mode == 'LINE':
        sp = np.maximum(ev.input(node, 'Spacing', VALUE), 1e-6)
        ca, sa = np.cos(rot), np.sin(rot)
        tl = x * ca + y * sa
        pp = -x * sa + y * ca
        i = np.clip(np.floor(tl / sp + 0.5), 0.0, count - 1.0)
        px = i * sp
        lx = tl - px
        ly = pp
        ang = np.zeros(n, np.float32)
        idx = i
    elif mode == 'GRID':
        sp = np.maximum(ev.input(node, 'Spacing', VALUE), 1e-6)
        i = np.clip(np.floor(x / sp + 0.5), 0.0, count - 1.0)
        j = np.clip(np.floor(y / sp + 0.5), 0.0, sides - 1.0)
        lx = x - i * sp
        ly = y - j * sp
        ang = np.zeros(n, np.float32)
        idx = j * count + i
    else:
        rad = np.maximum(ev.input(node, 'Radius', VALUE), 1e-6)
        theta = np.arctan2(y, x)
        if mode == 'CIRCLE':
            step = _TWO_PI / count
            i = np.floor(theta / step + 0.5) % count
            a = i * step
            cx = np.cos(a) * rad
            cy = np.sin(a) * rad
            ang = a + np.float32(np.pi / 2.0)
            idx = i
        elif mode == 'SQUARE':
            per = np.clip((theta / _TWO_PI + 0.5) % 1.0, 0.0, 1.0)
            i = np.floor(per * count + 0.5) % count
            tpar = (i / count) * 4.0
            side = np.floor(tpar)
            ft = tpar - side
            e = 2.0 * ft - 1.0
            cx = np.where(side == 0, 1.0, np.where(side == 1, -e,
                          np.where(side == 2, -1.0, e))) * rad
            cy = np.where(side == 0, e, np.where(side == 1, 1.0,
                          np.where(side == 2, -e, -1.0))) * rad
            ang = np.arctan2(cy, cx) + np.float32(np.pi / 2.0)
            idx = i
        else:                                   # POLYGON / STAR corners
            pts = sides if mode == 'POLYGON' else sides * 2
            step = _TWO_PI / pts
            i = np.floor(theta / step + 0.5) % pts
            a = i * step
            rr = np.full(n, rad, np.float32)
            if mode == 'STAR':
                inner = np.clip(ev.input(node, 'Inner', VALUE),
                                0.05, 1.0)
                rr = np.where(i % 2.0 == 1.0, rad * inner, rad)
            cx = np.cos(a) * rr
            cy = np.sin(a) * rr
            ang = a + np.float32(np.pi / 2.0)
            idx = i
        if jit is not None:
            jx = (PT.hash3(idx.astype(np.int64), np.int64(3),
                           np.int64(11)) - 0.5) * jit * rad
            jy = (PT.hash3(idx.astype(np.int64), np.int64(7),
                           np.int64(23)) - 0.5) * jit * rad
            cx = cx + jx
            cy = cy + jy
        lx = x - cx
        ly = y - cy
        if not orient:
            ang = np.zeros(n, np.float32)
        ang = ang + rot
    if mode in ('LINE', 'GRID') and jit is not None:
        lx = lx + (PT.hash3(idx.astype(np.int64), np.int64(3),
                            np.int64(11)) - 0.5) * jit
        ly = ly + (PT.hash3(idx.astype(np.int64), np.int64(7),
                            np.int64(23)) - 0.5) * jit
    ca, sa = np.cos(-ang), np.sin(-ang)
    ox = (lx * ca - ly * sa) / size + 0.5
    oy = (lx * sa + ly * ca) / size + 0.5
    out = np.stack([ox, oy, np.zeros(n, np.float32)],
                   1).astype(np.float32)
    rnd = PT.hash3(idx.astype(np.int64), np.int64(0), np.int64(97))
    return {'Vector': out, 'Index': idx.astype(np.float32),
            'Random': rnd.astype(np.float32)}


def n_v16_mirror_tile(ev, node):
    v = _vec_uv(ev, node)
    sc = np.maximum(ev.input(node, 'Scale', VALUE), 1e-9)
    out = np.array(v, np.float32, copy=True)
    for axis, on in ((0, _prop(node, 'axis_x', True)),
                     (1, _prop(node, 'axis_y', True))):
        q = v[:, axis] * sc
        if on:
            h = (q * 0.5 - np.floor(q * 0.5)) * 2.0
            out[:, axis] = 1.0 - np.abs(h - 1.0)
        else:
            out[:, axis] = q - np.floor(q)
    return {'Vector': out.astype(np.float32)}


def n_v16_kaleidoscope(ev, node):
    v = _vec_uv(ev, node)
    ctr = ev.input(node, 'Center', VECTOR)
    sec = np.maximum(ev.input(node, 'Sectors', VALUE), 1.0)
    base = ev.input(node, 'Angle', VALUE)
    x = v[:, 0] - ctr[:, 0]
    y = v[:, 1] - ctr[:, 1]
    r = np.sqrt(x * x + y * y)
    a = np.arctan2(y, x) - base
    step = _TWO_PI / sec
    k = a % (2.0 * step)
    folded = np.where(k > step, 2.0 * step - k, k) + base
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = np.cos(folded) * r + ctr[:, 0]
    out[:, 1] = np.sin(folded) * r + ctr[:, 1]
    return {'Vector': out.astype(np.float32)}


def n_v16_polar(ev, node):
    v = _vec_uv(ev, node)
    ctr = ev.input(node, 'Center', VECTOR)
    out = np.array(v, np.float32, copy=True)
    if str(_prop(node, 'direction', 'TO_POLAR')) == 'FROM_POLAR':
        a = v[:, 0] * _TWO_PI
        r = v[:, 1]
        out[:, 0] = np.cos(a) * r + ctr[:, 0]
        out[:, 1] = np.sin(a) * r + ctr[:, 1]
        rr = r
        aa = v[:, 0]
    else:
        x = v[:, 0] - ctr[:, 0]
        y = v[:, 1] - ctr[:, 1]
        rr = np.sqrt(x * x + y * y)
        aa = (np.arctan2(y, x) / _TWO_PI) % 1.0
        out[:, 0] = aa
        out[:, 1] = rr
    return {'Vector': out.astype(np.float32),
            'Radius': rr.astype(np.float32),
            'Angle': aa.astype(np.float32)}


def n_v16_twirl(ev, node):
    v = _vec_uv(ev, node)
    ctr = ev.input(node, 'Center', VECTOR)
    ang = ev.input(node, 'Angle', VALUE)
    rad = np.maximum(ev.input(node, 'Radius', VALUE), 1e-6)
    x = v[:, 0] - ctr[:, 0]
    y = v[:, 1] - ctr[:, 1]
    r = np.sqrt(x * x + y * y)
    fall = np.clip(1.0 - r / rad, 0.0, 1.0)
    a = ang * fall * fall
    ca, sa = np.cos(a), np.sin(a)
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = x * ca - y * sa + ctr[:, 0]
    out[:, 1] = x * sa + y * ca + ctr[:, 1]
    return {'Vector': out.astype(np.float32)}


def n_v16_lens(ev, node):
    v = _vec_uv(ev, node)
    ctr = ev.input(node, 'Center', VECTOR)
    amt = ev.input(node, 'Amount', VALUE)
    x = v[:, 0] - ctr[:, 0]
    y = v[:, 1] - ctr[:, 1]
    r2 = x * x + y * y
    f = 1.0 + amt * r2
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = x * f + ctr[:, 0]
    out[:, 1] = y * f + ctr[:, 1]
    return {'Vector': out.astype(np.float32)}


def n_v16_ripple_warp(ev, node):
    c = ev.ctx
    v = _vec_uv(ev, node)
    ctr = ev.input(node, 'Center', VECTOR)
    amp = ev.input(node, 'Amplitude', VALUE)
    freq = ev.input(node, 'Frequency', VALUE)
    sp = ev.input(node, 'Speed', VALUE)
    t = np.float32(c.time) if _prop(node, 'animate', True) else \
        np.float32(0.0)
    x = v[:, 0] - ctr[:, 0]
    y = v[:, 1] - ctr[:, 1]
    r = np.sqrt(x * x + y * y)
    w = np.sin((r * freq - t * sp) * _TWO_PI) * amp
    safe = np.maximum(r, 1e-9)
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = v[:, 0] + (x / safe) * w
    out[:, 1] = v[:, 1] + (y / safe) * w
    return {'Vector': out.astype(np.float32)}


def n_v16_wave_warp(ev, node):
    c = ev.ctx
    v = _vec_uv(ev, node)
    amp = ev.input(node, 'Amplitude', VALUE)
    wl = np.maximum(ev.input(node, 'Wavelength', VALUE), 1e-6)
    sp = ev.input(node, 'Speed', VALUE)
    t = np.float32(c.time) if _prop(node, 'animate', True) else \
        np.float32(0.0)
    out = np.array(v, np.float32, copy=True)
    if str(_prop(node, 'axis', 'X')) == 'Y':
        out[:, 0] = v[:, 0] + np.sin((v[:, 1] / wl + t * sp)
                                     * _TWO_PI) * amp
    else:
        out[:, 1] = v[:, 1] + np.sin((v[:, 0] / wl + t * sp)
                                     * _TWO_PI) * amp
    return {'Vector': out.astype(np.float32)}


def n_v16_tile_random(ev, node):
    v = _vec_uv(ev, node)
    sc = np.maximum(ev.input(node, 'Scale', VALUE), 1e-9)
    q = v[:, :2] * sc[:, None]
    cell = np.floor(q)
    f = q - cell
    cx = cell[:, 0].astype(np.int64)
    cy = cell[:, 1].astype(np.int64)
    tid = PT.hash3(cx, cy, np.int64(53))
    fx = np.array(f[:, 0], np.float32, copy=True)
    fy = np.array(f[:, 1], np.float32, copy=True)
    if _prop(node, 'rotate', True):
        rsel = np.floor(PT.hash3(cx, cy, np.int64(11)) * 4.0) % 4
        ox, oy = fx - 0.5, fy - 0.5
        fx = np.where(rsel == 1, -oy, np.where(rsel == 2, -ox,
                      np.where(rsel == 3, oy, ox))) + 0.5
        fy = np.where(rsel == 1, ox, np.where(rsel == 2, -oy,
                      np.where(rsel == 3, -ox, oy))) + 0.5
    if _prop(node, 'flip', True):
        fsel = PT.hash3(cx, cy, np.int64(29)) < 0.5
        fx = np.where(fsel, 1.0 - fx, fx)
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = fx
    out[:, 1] = fy
    return {'Vector': out.astype(np.float32),
            'Tile ID': tid.astype(np.float32)}


def n_v16_vector_snap(ev, node):
    v = _vec_uv(ev, node)
    st = np.maximum(ev.input(node, 'Step', VALUE), 1e-9)
    q = v[:, :2] / st[:, None]
    q = np.round(q) if str(_prop(node, 'mode', 'FLOOR')) == 'ROUND' \
        else np.floor(q)
    out = np.array(v, np.float32, copy=True)
    out[:, :2] = q * st[:, None]
    return {'Vector': out.astype(np.float32)}


def n_v16_shear(ev, node):
    v = _vec_uv(ev, node)
    xy = ev.input(node, 'X By Y', VALUE)
    yx = ev.input(node, 'Y By X', VALUE)
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = v[:, 0] + v[:, 1] * xy
    out[:, 1] = v[:, 1] + v[:, 0] * yx
    return {'Vector': out.astype(np.float32)}


def n_v16_orbit(ev, node):
    c = ev.ctx
    v = _vec_uv(ev, node)
    rad = ev.input(node, 'Radius', VALUE)
    sp = ev.input(node, 'Speed', VALUE)
    ph = ev.input(node, 'Phase', VALUE)
    t = (np.float32(c.time) if _prop(node, 'animate', True)
         else np.float32(0.0)) * sp + ph
    out = np.array(v, np.float32, copy=True)
    out[:, 0] = v[:, 0] + np.cos(t * _TWO_PI) * rad
    out[:, 1] = v[:, 1] + np.sin(t * _TWO_PI) * rad
    return {'Vector': out.astype(np.float32)}


def n_v16_region(ev, node):
    v = _vec_uv(ev, node)
    lo = ev.input(node, 'Min', VECTOR)
    hi = ev.input(node, 'Max', VECTOR)
    span = np.maximum(hi - lo, 1e-9)
    q = (v - lo) / span
    inside = ((q[:, 0] >= 0.0) & (q[:, 0] <= 1.0)
              & (q[:, 1] >= 0.0) & (q[:, 1] <= 1.0)).astype(np.float32)
    mode = str(_prop(node, 'outside', 'CLIP'))
    if mode == 'WRAP':
        q = q - np.floor(q)
    elif mode == 'MIRROR':
        h = (q * 0.5 - np.floor(q * 0.5)) * 2.0
        q = 1.0 - np.abs(h - 1.0)
    else:                                   # CLIP and EXTEND clamp
        q = np.clip(q, 0.0, 1.0)
    out = (lo + q * span).astype(np.float32)
    out[:, 2] = v[:, 2]
    return {'Vector': out, 'Inside': inside}


def n_v16_projector(ev, node):
    v = np.array(_tex_vector(ev, node, 'generated'), np.float32,
                 copy=True)
    sc = np.maximum(ev.input(node, 'Scale', VALUE), 1e-9)
    axis = str(_prop(node, 'axis', 'Z'))
    order = {'X': (1, 2, 0), 'Y': (0, 2, 1), 'Z': (0, 1, 2)}[axis]
    u = v[:, order[0]]
    w = v[:, order[1]]
    h = v[:, order[2]]
    mode = str(_prop(node, 'mode', 'PLANAR'))
    if mode in _PROJECTOR_R253_MODES:
        # R253: the appended modes; the four shipped modes below are
        # byte-for-byte 1.91 (the frozen-digest test pins them)
        return _projector_r253(ev, node, mode, v, sc, order, u, w, h)
    n = v.shape[0]
    if mode == 'CYLINDER':
        a = (np.arctan2(w, u) / _TWO_PI) % 1.0
        out = np.stack([a, h, np.zeros(n, np.float32)], 1)
    elif mode == 'SPHERE':
        r = np.sqrt(u * u + w * w + h * h)
        a = (np.arctan2(w, u) / _TWO_PI) % 1.0
        el = np.arccos(np.clip(h / np.maximum(r, 1e-9), -1.0, 1.0)) \
            / np.float32(np.pi)
        out = np.stack([a, 1.0 - el, np.zeros(n, np.float32)], 1)
    elif mode == 'BOX':
        ax_ = np.abs(v)
        pick_u = np.where(ax_[:, 0] >= np.maximum(ax_[:, 1], ax_[:, 2]),
                          v[:, 1], np.where(ax_[:, 1] >= ax_[:, 2],
                                            v[:, 0], v[:, 0]))
        pick_w = np.where(ax_[:, 0] >= np.maximum(ax_[:, 1], ax_[:, 2]),
                          v[:, 2], np.where(ax_[:, 1] >= ax_[:, 2],
                                            v[:, 2], v[:, 1]))
        out = np.stack([pick_u, pick_w, np.zeros(n, np.float32)], 1)
    else:
        out = np.stack([u, w, np.zeros(n, np.float32)], 1)
    out[:, :2] = out[:, :2] / sc[:, None]
    return {'Vector': out.astype(np.float32)}


def n_v16_spin(ev, node):
    c = ev.ctx
    v = _vec_uv(ev, node)
    ctr = ev.input(node, 'Center', VECTOR)
    sp = ev.input(node, 'Speed', VALUE)
    base = ev.input(node, 'Angle', VALUE)
    t = (np.float32(c.time) if _prop(node, 'animate', True)
         else np.float32(0.0))
    return {'Vector': _rot2(v, ctr[:, 0], ctr[:, 1],
                            base + t * sp * _TWO_PI).astype(np.float32)}


# ---- R253: more mapping types -- the Projector's appended modes and the
# tri-planar / object-projection / hex-grid nodes. Sources: Blender 2.79
# Internal's texco_mapping (Object / Refl / Nor / Window texco), the 2.79
# manual's Mapping panel, 3D Studio R4's Mapping and Camera Map, Imagine
# 3.0's Screen brush mapping, Debevec's light-probe conventions (SIGGRAPH
# 98), Geiss (GPU Gems 3 ch. 1) for tri-planar weights, Red Blob Games'
# hexagonal grids for the axial / cube rounding. Every branch is written
# in the order its GLSL twin (gpu/emit.py) evaluates, in float32.

_PI_F = np.float32(np.pi)
_PROJECTOR_R253_MODES = frozenset((
    'CUBE', 'EQUIRECT', 'MIRROR_BALL', 'ANGULAR', 'CYLINDER_CAP', 'SCREEN',
    'REFLECTION', 'NORMAL', 'TANGENT'))
#: the identity's first three rows, the Object Projection fallback
_IDENT12 = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def _equirect_f32(x, y, z):
    """texture.env_equirect_uv's text on three float32 lanes -- the
    hal_sky_sample_env GLSL verbatim: no normalize (atan2 is
    scale-invariant; the zero vector reads the 1e-12 guard on both
    roads)."""
    u = np.arctan2(y, -x) / _TWO_PI + _F32_HALF
    v = np.arctan2(z, np.sqrt(np.maximum(x * x + y * y, np.float32(1e-12)))) \
        / _PI_F + _F32_HALF
    return u.astype(np.float32), v.astype(np.float32)


def _projector_r253(ev, node, mode, v, sc, order, u, w, h):
    """The nine appended Projector modes. `v` is the raw input vector,
    `sc` max(Scale, 1e-9), (u, w, h) the axis-reordered triple exactly as
    the shipped modes read it."""
    c = ev.ctx
    n = v.shape[0]
    z0 = np.zeros(n, np.float32)
    one = np.ones(n, np.float32)
    if mode == 'CUBE':
        # six faces by the NORMAL's dominant axis (the >= chain is
        # np.argmax's first-max rule, the _box_project pairs), each into
        # a 3 x 2 atlas: columns X Y Z, bottom row the negative faces
        N = np.asarray(c.N, np.float32)
        a = np.abs(N)
        dx = a[:, 0] >= np.maximum(a[:, 1], a[:, 2])
        dy = a[:, 1] >= a[:, 2]
        axis_i = np.where(dx, np.float32(0.0),
                          np.where(dy, np.float32(1.0),
                                   np.float32(2.0))).astype(np.float32)
        nd = np.where(dx, N[:, 0], np.where(dy, N[:, 1], N[:, 2]))
        neg = (nd < 0.0).astype(np.float32)
        fu = np.where(dx, v[:, 1], np.where(dy, v[:, 0], v[:, 0])) / sc
        fv = np.where(dx, v[:, 2], np.where(dy, v[:, 2], v[:, 1])) / sc
        ox = (axis_i + (fu - np.floor(fu))) / np.float32(3.0)
        oy = ((_F32_ONE - neg) + (fv - np.floor(fv))) / np.float32(2.0)
        oz = axis_i * np.float32(2.0) + neg
        return {'Vector': np.stack([ox, oy, oz], 1).astype(np.float32)}
    if mode == 'EQUIRECT':
        ou, ov = _equirect_f32(u, w, h)
        return {'Vector': np.stack([ou / sc, ov / sc, z0], 1)
                .astype(np.float32)}
    if mode in ('MIRROR_BALL', 'ANGULAR'):
        # an explicit divide by the same sqrt on both roads (GLSL's
        # normalize() guards differently)
        ln = np.maximum(np.sqrt((u * u + w * w) + h * h), np.float32(1e-9))
        dx = u / ln
        dy = w / ln
        dz = h / ln
        if mode == 'MIRROR_BALL':
            # texture.env_sphere_uv: the OpenGL GL_SPHERE_MAP formula
            m = np.float32(2.0) * np.sqrt(np.maximum(
                (dx * dx + dy * dy) + (dz + _F32_ONE) * (dz + _F32_ONE),
                np.float32(1e-8)))
            ox = (dx / m + _F32_HALF) / sc
            oy = (dy / m + _F32_HALF) / sc
        else:
            # Debevec's angular map: radius = angle from the axis / pi
            r = np.arccos(np.clip(dz, -1.0, 1.0)) / _PI_F \
                / np.maximum(np.sqrt(dx * dx + dy * dy), np.float32(1e-9))
            ox = (dx * r * _F32_HALF + _F32_HALF) / sc
            oy = (dy * r * _F32_HALF + _F32_HALF) / sc
        return {'Vector': np.stack([ox, oy, z0], 1).astype(np.float32)}
    if mode == 'CYLINDER_CAP':
        # the CYLINDER text round the side; a flat lid where the normal
        # leans past 45 degrees along the axis (z = 1 there)
        a = (np.arctan2(w, u) / _TWO_PI) % 1.0
        N = np.asarray(c.N, np.float32)
        lid = np.abs(N[:, order[2]]) > np.float32(0.70710678)
        ox = np.where(lid, u / sc, a / sc)
        oy = np.where(lid, w / sc, h / sc)
        oz = np.where(lid, one, z0)
        return {'Vector': np.stack([ox, oy, oz], 1).astype(np.float32)}
    if mode == 'SCREEN':
        # the Tex Coord Window rule (n_tex_coord): the pixel's own
        # window position; a HIT context (px None) reads zeros
        if c.px is None or not c.width:
            ox = z0
            oy = z0
        else:
            ox = ((c.px + 0.5) / c.width).astype(np.float32)
            oy = ((c.py + 0.5) / c.height).astype(np.float32)
            if _prop(node, 'aspect', False):
                ox = ox * np.float32(float(c.width) / float(c.height))
        return {'Vector': np.stack([ox / sc, oy / sc, z0], 1)
                .astype(np.float32)}
    if mode == 'REFLECTION':
        # n_tex_coord's Reflection output into the equirect text; the
        # axis is ignored, as Reflection on Tex Coord ignores it
        R = M.reflect(M.normalize(np.asarray(c.I, np.float32)),
                      M.normalize(np.asarray(c.N, np.float32)))
        ou, ov = _equirect_f32(R[:, 0], R[:, 1], R[:, 2])
        return {'Vector': np.stack([ou / sc, ov / sc, z0], 1)
                .astype(np.float32)}
    if mode == 'NORMAL':
        N = np.asarray(c.N, np.float32)
        ox = (N[:, 0] * _F32_HALF + _F32_HALF) / sc
        oy = (N[:, 1] * _F32_HALF + _F32_HALF) / sc
        oz = N[:, 2] * _F32_HALF + _F32_HALF
        return {'Vector': np.stack([ox, oy, oz], 1).astype(np.float32)}
    # TANGENT: the raw vector in the Normal Map node's frame
    # (mathx.orthonormal_basis, gpu/emit.e_normal_map's three lines)
    nn = M.normalize(np.asarray(c.N, np.float32))
    t, b = M.orthonormal_basis(nn)
    ox = M.dot(v, t) / sc
    oy = M.dot(v, b) / sc
    oz = M.dot(v, nn)
    return {'Vector': np.stack([ox, oy, oz], 1).astype(np.float32)}


def n_v16_tri_planar(ev, node):
    """Tri-Planar Coordinates: the three Box frames and the normal's
    blend weights (`_tri_planar_frames`)."""
    c = ev.ctx
    v = np.array(_tex_vector(ev, node, 'generated'), np.float32, copy=True)
    nrm = _vec_or_normal(ev, node)
    sc = np.maximum(ev.input(node, 'Scale', VALUE), 1e-9).astype(np.float32)
    blend = np.asarray(ev.input(node, 'Blend', VALUE), np.float32)
    (ux, vx), (uy, vy), (uz, vz), (wx, wy, wz) = \
        _tri_planar_frames(v, nrm, sc, blend)
    z0 = np.zeros(c.n, np.float32)
    return {'UV X': np.stack([ux, vx, z0], 1).astype(np.float32),
            'UV Y': np.stack([uy, vy, z0], 1).astype(np.float32),
            'UV Z': np.stack([uz, vz, z0], 1).astype(np.float32),
            'Weight X': wx, 'Weight Y': wy, 'Weight Z': wz}


def n_u16_tri_planar_mix(ev, node):
    """Tri-Planar Mix: (cx*wx + cy*wy) + cz*wz on all four channels."""
    cx = np.asarray(ev.input(node, 'Color X', RGBA), np.float32)
    cy = np.asarray(ev.input(node, 'Color Y', RGBA), np.float32)
    cz = np.asarray(ev.input(node, 'Color Z', RGBA), np.float32)
    wx = np.asarray(ev.input(node, 'Weight X', VALUE), np.float32)[:, None]
    wy = np.asarray(ev.input(node, 'Weight Y', VALUE), np.float32)[:, None]
    wz = np.asarray(ev.input(node, 'Weight Z', VALUE), np.float32)[:, None]
    col = ((cx * wx + cy * wy) + cz * wz).astype(np.float32)
    return {'Color': col, 'Alpha': col[:, 3]}


def n_halcyon_tri_planar_texture(ev, node):
    """Tri-Planar Texture: one image sampled through the three Box
    frames and blended by the normal's weights -- n_tex_image's sampler
    contract (filter / wrap maps, settings.tex_filter, no image = opaque
    black), the volume-Box precedent's plain top-level taps (a non-flat
    projection keeps the top level: no footprint, no lod)."""
    c = ev.ctx
    tex = _get_image(ev, node)
    if tex is None:
        col = np.zeros((c.n, 4), np.float32)
        col[:, 3] = 1.0
        return {'Color': col, 'Alpha': np.ones(c.n, np.float32)}
    interp = _prop(node, 'interpolation', 'Linear')
    ext = _prop(node, 'extension', 'REPEAT')
    st = c.settings
    filt = {'Closest': 'NEAREST', 'Linear': 'BILINEAR', 'Cubic': 'BILINEAR',
            'Smart': 'BILINEAR'}.get(interp, 'BILINEAR')
    if st is not None and getattr(st, 'tex_filter', None):
        filt = st.tex_filter
    wrap = {'REPEAT': 'REPEAT', 'EXTEND': 'EXTEND', 'CLIP': 'CLIP',
            'MIRROR': 'MIRROR'}.get(ext, 'REPEAT')
    v = np.array(_tex_vector(ev, node, 'generated'), np.float32, copy=True)
    nrm = _vec_or_normal(ev, node)
    sc = np.maximum(ev.input(node, 'Scale', VALUE), 1e-9).astype(np.float32)
    blend = np.asarray(ev.input(node, 'Blend', VALUE), np.float32)
    (ux, vx), (uy, vy), (uz, vz), (wx, wy, wz) = \
        _tri_planar_frames(v, nrm, sc, blend)
    from .texture import sample_opts
    opts = sample_opts(st) if st is not None else None
    c0 = tex.sample(ux, vx, filt=filt, wrap=wrap, opts=opts)
    c1 = tex.sample(uy, vy, filt=filt, wrap=wrap, opts=opts)
    c2 = tex.sample(uz, vz, filt=filt, wrap=wrap, opts=opts)
    col = ((c0 * wx[:, None] + c1 * wy[:, None])
           + c2 * wz[:, None]).astype(np.float32)
    return {'Color': col, 'Alpha': col[:, 3]}


def n_halcyon_object_map(ev, node):
    """Object Projection: the world point in the picked object's frame
    (`object_inv`, the twelve floats export.py bakes from the object's
    inverse matrix_world, scale included -- the object_matrices()
    convention), then its local XYZ (FRAME), a perspective window
    through -Z with the lens half-angle's tangent (PERSPECTIVE) or a
    parallel window Ortho Size wide (ORTHO). The matrix product is the
    explicit left-to-right ((m0*x + m1*y) + m2*z) + m3 on BOTH roads
    (not einsum, not GLSL dot(): their summation order is not pinned),
    every baked scalar rounded through `_lit8` -- the GPU's literal."""
    c = ev.ctx
    p = np.asarray(_tex_vector(ev, node, 'world'), np.float32)
    props = node.get('props', {}) or {}
    m = props.get('object_inv')
    if m is None or len(m) != 12:
        m = _IDENT12
    m = [_lit8(x) for x in m]
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    lx = ((m[0] * px + m[1] * py) + m[2] * pz) + m[3]
    ly = ((m[4] * px + m[5] * py) + m[6] * pz) + m[7]
    lz = ((m[8] * px + m[9] * py) + m[10] * pz) + m[11]
    mode = str(props.get('proj_mode') or props.get('mode', 'AUTO'))
    n = p.shape[0]
    if mode not in ('PERSPECTIVE', 'ORTHO'):
        # FRAME, and AUTO the exporter never resolved (a hand-built
        # graph): the local frame
        return {'Vector': np.stack([lx, ly, lz], 1).astype(np.float32),
                'Inside': np.ones(n, np.float32),
                'Depth': (-lz).astype(np.float32)}
    zc = -lz
    if mode == 'PERSPECTIVE':
        pt = props.get('proj_tan')
        if pt is not None:
            tan_half = _lit8(pt)
        elif ev.has_link(node, 'Angle'):
            # per-lane tan at shading time: the GPU refuses this by name
            ang = np.asarray(ev.input(node, 'Angle', VALUE), np.float32)
            tan_half = np.tan(np.radians(ang) * _F32_HALF).astype(np.float32)
        else:
            ang = 45.0
            for s in node.get('inputs', ()):
                if s.get('name') == 'Angle':
                    try:
                        ang = float(s.get('default') or 0.0)
                    except (TypeError, ValueError):
                        ang = 0.0
            tan_half = _lit8(math.tan(math.radians(ang) * 0.5))
        den = np.maximum(zc, np.float32(1e-6)) * tan_half
        uu = lx / den * _F32_HALF + _F32_HALF
        vv = ly / den * _F32_HALF + _F32_HALF
        inside = ((zc > 0.0) & (uu >= 0.0) & (uu <= 1.0)
                  & (vv >= 0.0) & (vv <= 1.0)).astype(np.float32)
    else:
        ph = props.get('proj_half')
        if ph is not None:
            half = _lit8(ph)
        else:
            half = np.asarray(ev.input(node, 'Ortho Size', VALUE),
                              np.float32) * _F32_HALF
        den = np.maximum(half * np.float32(2.0), np.float32(1e-9))
        uu = lx / den + _F32_HALF
        vv = ly / den + _F32_HALF
        inside = ((uu >= 0.0) & (uu <= 1.0)
                  & (vv >= 0.0) & (vv <= 1.0)).astype(np.float32)
    return {'Vector': np.stack([uu, vv, np.zeros(n, np.float32)], 1)
            .astype(np.float32),
            'Inside': inside, 'Depth': zc.astype(np.float32)}


#: the hex constants, as float32 literals the GLSL text prints verbatim
_HEX_K = {k: np.float32(v) for k, v in (
    ('q_x', 0.57735027), ('q_y', 0.33333334), ('r_y', 0.6666667),
    ('c_x', 1.7320508), ('c_z', 0.8660254), ('c_y', 1.5),
    ('half', 0.5), ('two', 2.0), ('inr', 1.1547005))}


def n_v16_hex_grid(ev, node):
    """Hex Grid: pixel-to-hex by axial coordinates and cube rounding (Red
    Blob Games), rounded with floor(x + 0.5) on both roads (np.round's
    half-even would split from the GPU: the VectorSnap ROUND seam, not
    repeated here); Cell ID through the TileRandom integer hash; Edge
    the pointy-top hex's inradius distance (1 at the centre, 0 on the
    edge, clamped at 0). FLAT swaps x and y in and back out."""
    K = _HEX_K
    v = _vec_uv(ev, node)
    sc = np.asarray(ev.input(node, 'Scale', VALUE), np.float32)
    flat = str(_prop(node, 'orient', 'POINTY')) == 'FLAT'
    px = v[:, 0] * sc
    py = v[:, 1] * sc
    if flat:
        px, py = py, px
    q = K['q_x'] * px - K['q_y'] * py
    r = K['r_y'] * py
    nq = -q - r
    rx = np.floor(q + K['half'])
    rz = np.floor(r + K['half'])
    ry = np.floor(nq + K['half'])
    dx = np.abs(rx - q)
    dy = np.abs(ry - nq)
    dz = np.abs(rz - r)
    c1 = (dx > dy) & (dx > dz)
    c2 = dy > dz
    rx2 = np.where(c1, -ry - rz, rx)
    ry2 = np.where(c1, ry, np.where(c2, -rx - rz, ry))
    rz2 = np.where(c1, rz, np.where(c2, rz, -rx - ry))
    rx, ry, rz = rx2, ry2, rz2
    cx = K['c_x'] * rx + K['c_z'] * rz
    cy = K['c_y'] * rz
    lx = px - cx
    ly = py - cy
    cid = PT.hash3(rx.astype(np.int64), rz.astype(np.int64), np.int64(53))
    e = np.maximum(np.abs(lx), np.abs(lx) * K['half']
                   + np.abs(ly) * K['c_z']) * K['inr']
    edge = np.maximum(_F32_ONE - e, np.float32(0.0))
    ox = lx / K['c_x'] + K['half']
    oy = ly / K['two'] + K['half']
    if flat:
        ox, oy = oy, ox
    return {'Vector': np.stack([ox, oy, cid], 1).astype(np.float32),
            'Cell ID': cid.astype(np.float32),
            'Edge': edge.astype(np.float32)}


DISPATCH = {
    # input
    'ShaderNodeTexCoord': n_tex_coord,
    'ShaderNodeUVMap': n_uvmap,
    'ShaderNodeWireframe': n_wireframe,
    'ShaderNodeVectorTransform': n_vector_transform,
    'ShaderNodeAmbientOcclusion': n_ambient_occlusion,
    'ShaderNodeBevel': _n_named(
        'needs closest-geometry queries the BVH does not answer yet; '
        'the normal passes through unbent', _n_bevel_out),
    'ShaderNodeLightFalloff': _n_named(
        'falloff lives on the LAMPS in this renderer -- each light\'s own '
        'Falloff setting, where the era put it; Strength passes through',
        _n_falloff_out),
    'ShaderNodeVolumeAbsorption': _n_named(_NO_VOLUME, _n_empty_volume),
    'ShaderNodeVolumeScatter': _n_named(_NO_VOLUME, _n_empty_volume),
    'ShaderNodeVolumePrincipled': _n_named(_NO_VOLUME, _n_empty_volume),
    'HALCYON_VolumeNode': _n_named(_NO_VOLUME, _n_empty_volume),
    # R253: the Halo node names itself -- its material draws no faces
    'HALCYON_HaloNode': _n_named(_NO_HALO, _n_empty_halo),
    'HALCYON_CartoonNode': n_cartoon_shader,
    'ShaderNodeVolumeCoefficients': _n_named(_NO_VOLUME, _n_empty_volume),
    'ShaderNodeVolumeInfo': _n_named(_NO_VOLUME),
    'ShaderNodeTexPointDensity': _n_named(_NO_VOLUME),
    'ShaderNodeParticleInfo': _n_named(
        'particles are not exported; instance them as real geometry'),
    'ShaderNodePointInfo': _n_named(
        'point clouds are not exported; instance them as real geometry'),
    'ShaderNodeHairInfo': n_hair_info,
    'ShaderNodeBsdfRayPortal': _n_named(
        'a Cycles portal, with nothing here to portal to',
        lambda ev, node: {'BSDF': Closure()}),
    'ShaderNodeScript': _n_named(
        'OSL is not in this renderer -- the Coded Shader node (GLSL/HLSL) '
        'is the native equivalent'),
    'ShaderNodeOutputAOV': _n_named(
        'AOV outputs are not collected; the Debug panel\'s Render Pass '
        'menu is the equivalent', lambda ev, node: {}),
    'ShaderNodeNewGeometry': n_geometry,
    'ShaderNodeObjectInfo': n_object_info,
    'ShaderNodeCameraData': n_camera_data,
    'ShaderNodeAttribute': n_attribute,
    'ShaderNodeVertexColor': n_vertex_color,
    'ShaderNodeFresnel': n_fresnel,
    'ShaderNodeLayerWeight': n_layer_weight,
    'ShaderNodeLightPath': n_light_path,
    'ShaderNodeRGB': n_rgb,
    'ShaderNodeValue': n_value,
    'ShaderNodeTangent': n_tangent,
    # texture
    'ShaderNodeTexImage': n_tex_image,
    'ShaderNodeTexEnvironment': n_tex_environment,
    'ShaderNodeTexChecker': n_tex_checker,
    'ShaderNodeTexGradient': n_tex_gradient,
    'ShaderNodeTexNoise': n_tex_noise,
    'ShaderNodeTexWhiteNoise': n_tex_white_noise,
    'ShaderNodeTexWave': n_tex_wave,
    'ShaderNodeTexVoronoi': n_tex_voronoi,
    'ShaderNodeTexMagic': n_tex_magic,
    'ShaderNodeTexBrick': n_tex_brick,
    'ShaderNodeTexMusgrave': n_tex_musgrave,
    'ShaderNodeTexIES': n_tex_ies,
    # colour
    'ShaderNodeMixRGB': n_mix_rgb,
    'ShaderNodeMix': n_mix,
    'ShaderNodeInvert': n_invert,
    'ShaderNodeHueSaturation': n_hue_sat,
    'ShaderNodeBrightContrast': n_bright_contrast,
    'ShaderNodeGamma': n_gamma,
    'ShaderNodeRGBCurve': n_rgb_curve,
    'ShaderNodeFloatCurve': n_float_curve,
    'ShaderNodeVectorCurve': n_vector_curve,
    'ShaderNodeValToRGB': n_val_to_rgb,
    'ShaderNodeRGBToBW': n_rgb_to_bw,
    'ShaderNodeBlackbody': n_blackbody,
    'ShaderNodeWavelength': n_wavelength,
    # vector
    'ShaderNodeMapping': n_mapping,
    'ShaderNodeVectorMath': n_vector_math,
    'ShaderNodeVectorRotate': n_vector_rotate,
    'ShaderNodeNormal': n_normal,
    'ShaderNodeBump': n_bump,
    'ShaderNodeNormalMap': n_normal_map,
    'ShaderNodeDisplacement': n_displacement,
    'ShaderNodeVectorDisplacement': n_displacement,
    # converter
    'ShaderNodeMath': n_math,
    'ShaderNodeClamp': n_clamp,
    'ShaderNodeMapRange': n_map_range,
    'ShaderNodeSeparateXYZ': n_separate_xyz,
    'ShaderNodeCombineXYZ': n_combine_xyz,
    'ShaderNodeSeparateColor': n_separate_color,
    'ShaderNodeCombineColor': n_combine_color,
    'ShaderNodeSeparateRGB': n_separate_rgb,
    'ShaderNodeCombineRGB': n_combine_rgb,
    'ShaderNodeSeparateHSV': n_separate_hsv,
    'ShaderNodeCombineHSV': n_combine_hsv,
    'ShaderNodeShaderToRGB': n_shader_to_rgb,
    # shaders
    'ShaderNodeBsdfDiffuse': n_bsdf_diffuse,
    'ShaderNodeBsdfGlossy': n_bsdf_glossy,
    'ShaderNodeBsdfMetallic': n_bsdf_metallic,
    'ShaderNodeEeveeSpecular': n_bsdf_specular,
    'ShaderNodeBsdfAnisotropic': n_bsdf_anisotropic,
    'ShaderNodeBsdfGlass': n_bsdf_glass,
    'ShaderNodeBsdfRefraction': n_bsdf_refraction,
    'ShaderNodeBsdfTransparent': n_bsdf_transparent,
    'ShaderNodeBsdfTranslucent': n_bsdf_translucent,
    'ShaderNodeBsdfToon': n_bsdf_toon,
    'ShaderNodeBsdfVelvet': n_bsdf_velvet,
    'ShaderNodeBsdfSheen': n_bsdf_velvet,
    'ShaderNodeBsdfHair': n_bsdf_diffuse,
    'ShaderNodeBsdfHairPrincipled': n_bsdf_diffuse,
    'ShaderNodeSubsurfaceScattering': n_subsurface,
    'ShaderNodeEmission': n_emission,
    'ShaderNodeBackground': n_background,
    'ShaderNodeHoldout': n_holdout,
    'ShaderNodeBsdfPrincipled': n_principled,
    'ShaderNodeMixShader': n_mix_shader,
    'ShaderNodeAddShader': n_add_shader,
    'ShaderNodeOutputMaterial': n_output_material,
    'ShaderNodeOutputWorld': n_output_material,
    'ShaderNodeOutputLight': n_output_material,
    # structure
    'NodeReroute': n_reroute,
    'NodeMuted': lambda ev, node: ev.fallback(node),
    'ShaderNodeGroup': n_group,
    'NodeGroupInput': n_group_input,
    'NodeGroupOutput': n_group_output,
    # Halcyon
    'HALCYON_ShaderNode': n_halcyon_shader,
    'HALCYON_ConsoleShaderNode': n_console_shader,     # R252
    'HALCYON_AnimeShaderNode': n_anime_shader,
    'HALCYON_BIMaterialNode': n_bi_material,
    'HALCYON_BITextureNode': n_bi_texture,
    'HALCYON_BIInfluenceNode': n_bi_influence,
    'HALCYON_BIRGBBlendNode': n_bi_rgb_blend,
    'HALCYON_CodeNode': n_halcyon_code,
    'HALCYON_PosterizeNode': n_halcyon_posterize,
    'HALCYON_DitherNode': n_halcyon_dither,
    'HALCYON_DepthCueNode': n_halcyon_depth_cue,
    'HALCYON_ScreenInfoNode': n_halcyon_screen_info,
    'HALCYON_PixelateNode': n_halcyon_pixelate,
    'HALCYON_ScrollNode': n_halcyon_scroll,
    'HALCYON_ScanlinesNode': n_halcyon_scanlines,
    'HALCYON_PaletteNode': n_halcyon_palette,
    'HALCYON_ColorCycleNode': n_halcyon_color_cycle,
    'HALCYON_FlipbookNode': n_halcyon_flipbook,
    'HALCYON_UVWaveNode': n_halcyon_uv_wave,
    'HALCYON_HalftoneNode': n_halcyon_halftone,
    'HALCYON_ThresholdNode': n_halcyon_threshold,
    'HALCYON_QuantizeNode': n_halcyon_quantize,
    'ShaderNodeTexSky': n_tex_sky,
    'ShaderNodeTexGabor': n_tex_gabor,
    'HALCYON_MarbleNode': n_pat_marble,
    'HALCYON_WoodNode': n_pat_wood,
    'HALCYON_GraniteNode': n_pat_granite,
    'HALCYON_DentsNode': n_pat_dents,
    'HALCYON_CrackleNode': n_pat_crackle,
    'HALCYON_PlasmaNode': n_pat_plasma,
    'HALCYON_RipplesNode': n_pat_ripples,
    'HALCYON_StarfieldNode': n_pat_starfield,
    'HALCYON_WeaveNode': n_pat_weave,
    'HALCYON_ScratchesNode': n_pat_scratches,
    'HALCYON_TilesNode': n_pat_tiles,
    'HALCYON_SpiralNode': n_pat_spiral,
    'HALCYON_BozoNode': n_pat_bozo,
    'HALCYON_AgateNode': n_pat_agate,
    'HALCYON_LeopardNode': n_pat_leopard,
    'HALCYON_OnionNode': n_pat_onion,
    'HALCYON_BumpsNode': n_pat_bumps,
    'HALCYON_WrinklesNode': n_pat_wrinkles,
    'HALCYON_BrickNode': n_pat_brick,
    'HALCYON_NoiseNode': n_pat_noise,
    'HALCYON_WaterNode': n_pat_water,
    'HALCYON_CausticsNode': n_pat_caustics,
    'HALCYON_GradientNode': n_pat_gradient_shaped,
    'HALCYON_CellsNode': n_pat_cells_tex,
    'HALCYON_StaticNode': n_pat_static,
    'HALCYON_FurTuftsNode': n_pat_fur_tufts,
    # R232: the 2D media
    'HALCYON_HatchingNode': n_md_hatching,
    'HALCYON_ScribbleNode': n_md_scribble,
    'HALCYON_StippleNode': n_md_stipple,
    'HALCYON_CharcoalNode': n_md_charcoal,
    'HALCYON_PaintStrokesNode': n_md_paint,
    'HALCYON_WashNode': n_md_wash,
    'HALCYON_PaperNode': n_md_paper,
    'HALCYON_LightMeterNode': n_u16_light_meter,
    'HALCYON_TimerNode': n_u16_timer,
    'HALCYON_OscillatorNode': n_u16_oscillator,
    'HALCYON_CounterNode': n_u16_counter,
    'HALCYON_PulseNode': n_u16_pulse,
    'HALCYON_GateNode': n_u16_gate,
    'HALCYON_SelectorNode': n_u16_selector,
    'HALCYON_ColorKeyNode': n_u16_color_key,
    'HALCYON_MeasureNode': n_u16_measure,
    'HALCYON_StepRampNode': n_u16_step_ramp,
    'HALCYON_WobbleNode': n_u16_wobble,
    'HALCYON_FrameBlendNode': n_u16_frame_blend,
    'HALCYON_BlackbodyNode': n_u16_blackbody,
    'HALCYON_CompareNode': n_u16_compare,
    'HALCYON_OnFrameNode': n_u16_on_frame,
    'HALCYON_ArrayVecNode': n_v16_array,
    'HALCYON_MirrorTileNode': n_v16_mirror_tile,
    'HALCYON_KaleidoscopeNode': n_v16_kaleidoscope,
    'HALCYON_PolarNode': n_v16_polar,
    'HALCYON_TwirlNode': n_v16_twirl,
    'HALCYON_LensNode': n_v16_lens,
    'HALCYON_RippleWarpNode': n_v16_ripple_warp,
    'HALCYON_WaveWarpNode': n_v16_wave_warp,
    'HALCYON_TileRandomNode': n_v16_tile_random,
    'HALCYON_VectorSnapNode': n_v16_vector_snap,
    'HALCYON_ShearNode': n_v16_shear,
    'HALCYON_OrbitNode': n_v16_orbit,
    'HALCYON_RegionNode': n_v16_region,
    'HALCYON_ProjectorNode': n_v16_projector,
    'HALCYON_SpinNode': n_v16_spin,
    # R253: more mapping types
    'HALCYON_TriPlanarNode': n_v16_tri_planar,
    'HALCYON_TriPlanarMixNode': n_u16_tri_planar_mix,
    'HALCYON_TriPlanarTextureNode': n_halcyon_tri_planar_texture,
    'HALCYON_ObjectMapNode': n_halcyon_object_map,
    'HALCYON_HexGridNode': n_v16_hex_grid,
    'HALCYON_MatcapUVNode': n_halcyon_matcap_uv,
    'HALCYON_RampNode': n_halcyon_ramp,
    'HALCYON_BlurNode': n_halcyon_blur,
    # the 1.38 workflow nodes
    'HALCYON_NormalMapNode': n_halcyon_normal_map,
    'HALCYON_NormalMixNode': n_halcyon_normal_mix,
    'HALCYON_AltitudeSlopeNode': n_halcyon_altitude_slope,
    'HALCYON_FacingNode': n_halcyon_facing,
    'HALCYON_IridescentNode': n_halcyon_iridescent,
    'HALCYON_SwitchNode': n_halcyon_switch,
    'HALCYON_RandomPerObjectNode': n_halcyon_random_per_object,
    'HALCYON_LevelsNode': n_halcyon_levels,
    'HALCYON_SmoothStepNode': n_halcyon_smooth_step,
    'HALCYON_ChannelShuffleNode': n_halcyon_channel_shuffle,
    'HALCYON_DistanceMaskNode': n_halcyon_distance_mask,
    'HALCYON_StepTimeNode': n_halcyon_step_time,
    'HALCYON_WaveNode': n_halcyon_wave,
    # R242: the Max study
    **MAX_FUNCS,
}


# ---- R251 material pack, wave 2 (MAT-B): period node evaluators ----
# Integer arithmetic in float32 (every quantity < 2^24, exact), one op per
# statement where a rounding follows, `np.rint` half to even (the GLSL
# twins use roundEven); the reciprocal multiply `R255` on both roads.
R255 = np.float32(1.0 / 255.0)          # GLSL literal 0.00392156886


def _cb_q8(x):
    """8-bit: rint(clip(x, 0, 1) * 255), exact integers in float32."""
    return np.rint(np.clip(np.asarray(x, np.float32), np.float32(0.0),
                           np.float32(1.0)) * np.float32(255.0)).astype(np.float32)


def _cb_tev(a, b, c, d, op, bias, scale, clamp):
    a8 = _cb_q8(a)
    b8 = _cb_q8(b)
    c8 = _cb_q8(c)
    d10 = np.clip(np.rint(np.asarray(d, np.float32) * np.float32(255.0)),
                  np.float32(-1024.0), np.float32(1023.0)).astype(np.float32)
    zero = np.zeros_like(c8)
    if op in ('ADD', 'SUB'):
        c9 = c8 + np.floor(c8 / np.float32(128.0))          # c8 >> 7: 255 -> 256
        q1 = np.float32(256.0) - c9
        p = a8 * q1
        q = b8 * c9
        s = p + q
        lp = np.floor(s / np.float32(256.0))                 # (a8*(256-c9) + b8*c9) >> 8
        out = d10 + lp if op == 'ADD' else d10 - lp
        if bias == 'ADD_HALF':
            out = out + np.float32(128.0)
        elif bias == 'SUB_HALF':
            out = out - np.float32(128.0)
        if scale == 'X2':
            out = out * np.float32(2.0)
        elif scale == 'X4':
            out = out * np.float32(4.0)
        elif scale == 'HALF':
            out = np.floor(out / np.float32(2.0))
    else:
        gt = op.endswith('_GT')
        if op.startswith('COMP_R8'):
            pa = a8[:, 0:1]
            pb = b8[:, 0:1]
        elif op.startswith('COMP_GR16'):
            pa = (a8[:, 1:2] * np.float32(256.0)) + a8[:, 0:1]
            pb = (b8[:, 1:2] * np.float32(256.0)) + b8[:, 0:1]
        elif op.startswith('COMP_BGR24'):
            pa = (a8[:, 2:3] * np.float32(65536.0)) + (a8[:, 1:2] * np.float32(256.0))
            pa = pa + a8[:, 0:1]
            pb = (b8[:, 2:3] * np.float32(65536.0)) + (b8[:, 1:2] * np.float32(256.0))
            pb = pb + b8[:, 0:1]
        else:                                                   # COMP_RGB8: per channel
            pa = a8
            pb = b8
        sel = (pa > pb) if gt else (pa == pb)
        out = d10 + np.where(sel, c8, zero)
    hi = np.float32(255.0) if clamp else np.float32(1023.0)
    lo = np.float32(0.0) if clamp else np.float32(-1024.0)
    return np.clip(out, lo, hi).astype(np.float32)


def _cb_nv_map(e, mapping):
    e = np.asarray(e, np.float32)
    z = np.float32(0.0)
    if mapping == 'UNSIGNED_INVERT':
        return (np.float32(1.0) - np.clip(e, z, np.float32(1.0))).astype(np.float32)
    if mapping == 'EXPAND_NORMAL':
        return (np.float32(2.0) * np.maximum(e, z) - np.float32(1.0)).astype(np.float32)
    if mapping == 'EXPAND_NEGATE':
        return (-(np.float32(2.0) * np.maximum(e, z) - np.float32(1.0))).astype(np.float32)
    if mapping == 'HALF_BIAS_NORMAL':
        return (np.maximum(e, z) - np.float32(0.5)).astype(np.float32)
    if mapping == 'HALF_BIAS_NEGATE':
        return (-(np.maximum(e, z) - np.float32(0.5))).astype(np.float32)
    if mapping == 'SIGNED_IDENTITY':
        return e
    if mapping == 'SIGNED_NEGATE':
        return (-e).astype(np.float32)
    return np.maximum(e, z).astype(np.float32)                  # UNSIGNED_IDENTITY


def _cb_q9(v):
    """9-bit signed: clip(rint(v * 255), -256, 255)."""
    return np.clip(np.rint(np.asarray(v, np.float32) * np.float32(255.0)),
                   np.float32(-256.0), np.float32(255.0)).astype(np.float32)


def _cb_nv2a(a, b, c, d, maps, scale, bias):
    qa = _cb_q9(_cb_nv_map(a, maps[0]))
    qb = _cb_q9(_cb_nv_map(b, maps[1]))
    qc = _cb_q9(_cb_nv_map(c, maps[2]))
    qd = _cb_q9(_cb_nv_map(d, maps[3]))
    pab_i = qa * qb
    pab = np.rint(pab_i / np.float32(255.0))     # an integer numerator: the fraction is never within 1/510 of .5
    pcd_i = qc * qd
    pcd = np.rint(pcd_i / np.float32(255.0))
    s = pab + pcd
    if scale == 'X2':
        s = s * np.float32(2.0)
    elif scale == 'X4':
        s = s * np.float32(4.0)
    elif scale == 'HALF':
        s = np.floor(s / np.float32(2.0))
    if bias == 'MINUS_HALF':
        s = s - np.float32(128.0)
    return np.clip(s, np.float32(-256.0), np.float32(255.0)).astype(np.float32)


def n_halcyon_combiner_stage(ev, node):
    """C028: one TEV / NV2A combiner stage (see the node's docstring)."""
    a4 = ev.input(node, 'A', RGBA)
    b4 = ev.input(node, 'B', RGBA)
    c4 = ev.input(node, 'C', RGBA)
    d4 = ev.input(node, 'D', RGBA)
    a, b, c, d = (np.asarray(x[:, :3], np.float32) for x in (a4, b4, c4, d4))
    if _prop(node, 'hardware', 'TEV') == 'NV2A':
        maps = tuple(_prop(node, k, 'UNSIGNED_IDENTITY')
                     for k in ('map_a', 'map_b', 'map_c', 'map_d'))
        out = _cb_nv2a(a, b, c, d, maps, _prop(node, 'nv_scale', 'X1'),
                       _prop(node, 'nv_bias', 'NONE'))
    else:
        out = _cb_tev(a, b, c, d, _prop(node, 'op', 'ADD'),
                      _prop(node, 'bias', 'ZERO'), _prop(node, 'scale', 'X1'),
                      bool(_prop(node, 'clamp', True)))
    rgb = (out * R255).astype(np.float32)
    return {'Color': np.concatenate([rgb, np.asarray(a4[:, 3:4], np.float32)],
                                    axis=1).astype(np.float32)}


DISPATCH.update({
    'HALCYON_CombinerStageNode': n_halcyon_combiner_stage,
})


# ---- MAT-B C023: SR Bump (PowerVR2) ----
def n_halcyon_sr_bump(ev, node):
    """C023: the PVR2 (S,R) bump intensity through the angle tables; a
    LINKED Light is evaluated per pixel (float64 atan2, then the same Q
    quantisation) -- the GPU refuses that case by name."""
    from . import srbump_tables as SRT
    col = ev.input(node, 'Color', RGBA)
    base = ev.input(node, 'Base', RGBA)
    n8 = np.rint(np.clip(np.asarray(col[:, :3], np.float32), np.float32(0.0),
                         np.float32(1.0)) * np.float32(255.0)).astype(np.int64)
    strength = np.asarray(ev.input(node, 'Strength', VALUE), np.float32)
    light_linked = ev.has_link(node, 'Light')
    strength_linked = ev.has_link(node, 'Strength')
    if not light_linked and not strength_linked:
        light = np.asarray(ev.input(node, 'Light', VECTOR), np.float32)[0]
        K1, K2, K3, Q = SRT.light_constants(light, float(strength[0]))
        I = SRT.intensity(n8[:, 0], n8[:, 1], n8[:, 2], K1, K2, K3, Q)
    else:
        L = np.asarray(ev.input(node, 'Light', VECTOR), np.float32)
        L = M.normalize(L).astype(np.float32)
        sinT = np.clip(L[:, 2], np.float32(0.0), np.float32(1.0)).astype(np.float32)
        cosT = np.sqrt(np.maximum(np.float32(1.0) - sinT * sinT, np.float32(0.0))).astype(np.float32)
        Q = (np.round((np.arctan2(L[:, 1].astype(np.float64), L[:, 0].astype(np.float64)) + np.pi)
                      / (2.0 * np.pi) * 255.0).astype(np.int64) & 255)
        H = np.clip(strength, np.float32(0.0), np.float32(1.0)).astype(np.float32)
        K1 = (np.float32(1.0) - H).astype(np.float32)
        K2 = (sinT * H).astype(np.float32)
        K3 = (cosT * H).astype(np.float32)
        I = SRT.intensity(n8[:, 0], n8[:, 1], n8[:, 2], K1, K2, K3, Q)
    b3 = np.asarray(base[:, :3], np.float32)
    if _prop(node, 'blend', 'MULTIPLY') == 'ADD':
        rgb = np.minimum(b3 + I[:, None], np.float32(1.0)).astype(np.float32)
    else:
        rgb = (b3 * I[:, None]).astype(np.float32)
    return {'Intensity': I,
            'Color': np.concatenate([rgb, np.asarray(base[:, 3:4], np.float32)], axis=1).astype(np.float32)}


DISPATCH.update({'HALCYON_SRBumpNode': n_halcyon_sr_bump})


# ---- MAT-B C135: Emboss Bump (DirectX 6), two stages ----
def n_halcyon_emboss_shift(ev, node):
    """C135 stage one: the second texture stage's UV, shifted toward the
    light by Offset texels of a Texture Size-wide map. `inv = 1/size` is
    computed ONCE from the constant socket (a linked Texture Size is per
    pixel here and refuses on the GPU); p, d two statements."""
    c = ev.ctx
    uv = np.asarray(_tex_vector(ev, node, 'uv'), np.float32)
    light = np.asarray(ev.input(node, 'Light', VECTOR), np.float32)
    offset = np.asarray(ev.input(node, 'Offset', VALUE), np.float32)
    if ev.has_link(node, 'Texture Size'):
        size = np.asarray(ev.input(node, 'Texture Size', VALUE), np.float32)
        inv = (np.float32(1.0) / np.maximum(size, np.float32(1.0))).astype(np.float32)[:, None]
    else:
        size = np.float32(max(float(np.asarray(ev.input(node, 'Texture Size', VALUE), np.float32)[0]), 1.0))
        inv = np.float32(np.float32(1.0) / size)
    p = (offset[:, None] * light[:, :2]).astype(np.float32)
    d = (p * inv).astype(np.float32)
    out = np.array(uv, np.float32, copy=True)
    out[:, 0] = (uv[:, 0] + d[:, 0]).astype(np.float32)
    out[:, 1] = (uv[:, 1] + d[:, 1]).astype(np.float32)
    return {'Shifted UV': out}


def n_halcyon_emboss_bump(ev, node):
    """C135 stage two: hd = h - hs; b = clip(0.5 + hd, 0, 1) (ADDSIGNED);
    m = min(2b, 1); Color = Base * m (MODULATE2X); Factor = b. Both
    heights at 0.5 give Color == Base bitwise."""
    h = np.asarray(ev.input(node, 'Height', VALUE), np.float32)
    hs = np.asarray(ev.input(node, 'Height Shifted', VALUE), np.float32)
    base = np.asarray(ev.input(node, 'Base', RGBA), np.float32)
    hd = (h - hs).astype(np.float32)
    b = (np.float32(0.5) + hd).astype(np.float32)
    b = np.clip(b, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    m = np.minimum(np.float32(2.0) * b, np.float32(1.0)).astype(np.float32)
    rgb = (base[:, :3] * m[:, None]).astype(np.float32)
    return {'Factor': b,
            'Color': np.concatenate([rgb, base[:, 3:4]], axis=1).astype(np.float32)}


DISPATCH.update({'HALCYON_EmbossShiftNode': n_halcyon_emboss_shift,
                 'HALCYON_EmbossBumpNode': n_halcyon_emboss_bump})


# ---- MAT-B C099: Roughness (Imagine) ----
_IMR_LANES = (np.uint32(1757225451), np.uint32(48610963), np.uint32(2524743835))


def n_halcyon_imagine_roughness(ev, node):
    """C099: a per-pixel random turn of the normal from the house Wang hash
    of (px, py, seed[, frame]); Roughness 0 returns the input normal
    bitwise; a hit (no pixel grid) turns nothing -- the GPU refuses the
    same case by name."""
    c = ev.ctx
    n = c.n
    if ev.has_link(node, 'Normal'):
        N = np.asarray(ev.input(node, 'Normal', VECTOR), np.float32)
    else:
        N = np.asarray(c.N, np.float32)
    r = np.clip(np.asarray(ev.input(node, 'Roughness', VALUE), np.float32),
                np.float32(0.0), np.float32(255.0)).astype(np.float32)
    Nn = M.normalize(N).astype(np.float32)
    if c.px is None:
        return {'Normal': N}
    seed = int(getattr(c.settings, 'seed', 0) or 0) if c.settings is not None else 0
    frame = int(getattr(c, 'frame', 1) or 0)
    shimmer = bool(_prop(node, 'animate', False))
    salt = np.uint32((seed * 7919 + (frame * 104729 if shimmer else 0)) & 0xFFFFFFFF)
    with np.errstate(over='ignore'):
        u = (np.asarray(c.px, np.uint32) + np.asarray(c.py, np.uint32) * np.uint32(65536)
             + salt).astype(np.uint32)
        u = _wang32(u)
        x = np.float32(2.0) * _wang01(u ^ _IMR_LANES[0]) - np.float32(1.0)
        y = np.float32(2.0) * _wang01(u ^ _IMR_LANES[1]) - np.float32(1.0)
        z = np.float32(2.0) * _wang01(u ^ _IMR_LANES[2]) - np.float32(1.0)
    j = np.stack([x, y, z], axis=1).astype(np.float32)
    k0 = (r * np.float32(0.00392156886)).astype(np.float32)
    k = (k0 * np.float32(0.5)).astype(np.float32)
    N2 = (Nn + k[:, None] * j).astype(np.float32)
    out = np.where((r > 0)[:, None], M.normalize(N2).astype(np.float32), N).astype(np.float32)
    return {'Normal': out}


DISPATCH.update({'HALCYON_ImagineRoughnessNode': n_halcyon_imagine_roughness})


# ---- MAT-B C123: Env Chrome (Alias / Maya) ----
_EC_DEFAULTS = {'light_width': 0.5, 'light_depth': 0.1, 'light_width_gain': 1.0,
                'light_width_offset': 0.0, 'light_depth_gain': 1.0,
                'light_depth_offset': 0.0, 'grid_width': 0.1, 'grid_depth': 0.1,
                'grid_width_gain': 1.0, 'grid_width_offset': 0.0,
                'grid_depth_gain': 1.0, 'grid_depth_offset': 0.0,
                'floor_altitude': -1.0}


def _ec_f(node, name):
    return np.float32(float(_prop(node, name, _EC_DEFAULTS[name])))


def env_chrome(I, N, P, cols, pr, real_floor):
    """The showroom along R = reflect(I, N), float32, the statement order
    the GLSL twin keeps: `cols` are the six (n, 3) colours (sky, zenith,
    light, floor, horizon, grid), `pr` the 13 float32 parameters."""
    f = np.float32
    dn = (N * I).sum(axis=1).astype(np.float32)
    s2 = (f(2.0) * dn).astype(np.float32)
    R = (I - s2[:, None] * N).astype(np.float32)
    sky_c, zen_c, light_c, floor_c, hor_c, grid_c = cols
    # sky side
    rz = np.maximum(R[:, 2], f(1e-6)).astype(np.float32)
    t = np.clip(R[:, 2], f(0.0), f(1.0)).astype(np.float32)
    sky = (sky_c + (zen_c - sky_c) * t[:, None]).astype(np.float32)
    px = (R[:, 0] / rz).astype(np.float32)
    pz = (R[:, 1] / rz).astype(np.float32)
    fx = (px * pr['light_width_gain'] + pr['light_width_offset']).astype(np.float32)
    fx = (fx - np.floor(fx)).astype(np.float32)
    fz = (pz * pr['light_depth_gain'] + pr['light_depth_offset']).astype(np.float32)
    fz = (fz - np.floor(fz)).astype(np.float32)
    in_light = (fx < pr['light_width']) & (fz < pr['light_depth'])
    up = np.where(in_light[:, None], light_c, sky).astype(np.float32)
    # floor side
    rzn = np.minimum(R[:, 2], f(-1e-6)).astype(np.float32)
    pxn = (R[:, 0] * pr['floor_altitude'] / rzn).astype(np.float32)
    pzn = (R[:, 1] * pr['floor_altitude'] / rzn).astype(np.float32)
    if real_floor:
        tt = ((pr['floor_altitude'] - P[:, 2]) / rzn).astype(np.float32)
        pxr = (P[:, 0] + tt * R[:, 0]).astype(np.float32)
        pzr = (P[:, 1] + tt * R[:, 1]).astype(np.float32)
        hit = tt >= f(0.0)
        px2 = np.where(hit, pxr, pxn).astype(np.float32)
        pz2 = np.where(hit, pzr, pzn).astype(np.float32)
    else:
        px2, pz2 = pxn, pzn
    base = (hor_c + (floor_c - hor_c) * (-R[:, 2])[:, None]).astype(np.float32)
    gx = (px2 * pr['grid_width_gain'] + pr['grid_width_offset']).astype(np.float32)
    gx = (gx - np.floor(gx)).astype(np.float32)
    gz = (pz2 * pr['grid_depth_gain'] + pr['grid_depth_offset']).astype(np.float32)
    gz = (gz - np.floor(gz)).astype(np.float32)
    on_grid = (gx < pr['grid_width']) | (gz < pr['grid_depth'])
    down = np.where(on_grid[:, None], grid_c, base).astype(np.float32)
    return np.where((R[:, 2] >= f(0.0))[:, None], up, down).astype(np.float32)


def n_halcyon_env_chrome(ev, node):
    """C123: the environment seen along the reflection of the view ray."""
    c = ev.ctx
    I = M.normalize(np.asarray(c.I, np.float32)).astype(np.float32)
    if ev.has_link(node, 'Normal'):
        N = M.normalize(np.asarray(ev.input(node, 'Normal', VECTOR), np.float32)).astype(np.float32)
    else:
        N = M.normalize(np.asarray(c.N, np.float32)).astype(np.float32)
    P = np.asarray(c.P, np.float32)
    cols = tuple(np.asarray(ev.input(node, name, RGBA), np.float32)[:, :3]
                 for name in ('Sky Color', 'Zenith Color', 'Light Color',
                              'Floor Color', 'Horizon Color', 'Grid Color'))
    pr = {k: _ec_f(node, k) for k in _EC_DEFAULTS}
    rgb = env_chrome(I, N, P, cols, pr, bool(_prop(node, 'real_floor', True)))
    a = np.ones((c.n, 1), np.float32)
    return {'Color': np.concatenate([rgb, a], axis=1).astype(np.float32)}


DISPATCH.update({'HALCYON_EnvChromeNode': n_halcyon_env_chrome})
