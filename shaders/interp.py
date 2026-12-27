"""Shader execution without generating or executing Python source.

The previous backend emitted Python text and ran it through `exec`. Blender's
extension platform does not permit that, and reasonably so. This walks the
parsed tree instead, calling the same runtime library the generated code used
to call -- `rt.sel`, `rt.sw_set`, `rt.mat_mul_vec` and the rest are all still
there, and none of them changed.

The execution model is unchanged too, which is the important part: every value
is a NumPy array with one entry per lane, and divergent control flow is handled
with masks rather than branches. An `if` evaluates both sides and selects; a
loop runs until every lane has left it. That is what lets one shader take
different paths for different pixels.

Cost of the change: dispatch now happens per AST node per execution rather than
once at compile time. Because each node operates on a whole array of lanes, that
overhead is amortised across the batch -- it is a constant factor on the number
of nodes, not on the number of pixels.
"""

import numpy as np

from . import builtins as rt
from .builtins import AS_OPERATOR, BUILTINS
from .gtypes import (BOOL, BY_NAME, EACH, FLOAT, INT, SAMPLER, UINT, VOID,
                     GType, matrix_and_scalar, promote, same_matrix,
                     swizzle_indices, vector_and_scalar, vector_compare,
                     vector_pair)
from .lexer import ShaderError

MAX_LOOP = 4096

_COMPARE = {'==': np.equal, '!=': np.not_equal, '<': np.less,
            '>': np.greater, '<=': np.less_equal, '>=': np.greater_equal}


def param_type(p):
    """A parameter's type, its array size included (`vec3 pa[4]`)."""
    ptype = p[1]
    if len(p) > 3 and p[3]:
        return GType(ptype.base, ptype.n, ptype.rows, p[3], ptype.struct)
    return ptype


def param_default(p):
    """The expression a parameter is declared with (HLSL), or None."""
    return p[4] if len(p) > 4 else None


def field_type(f):
    """A struct field's type, its array size included (`float w[3]`): the
    third element of the parser's field tuple. Everything that asks what a
    field is asks here -- the value a declared struct starts with, a field
    read, a field write, the constructor and the name check. (Each read the
    bare element type: the field was stored and typed as ONE element, so
    `s.w[1]` indexed a float.)"""
    ftype, _name, arr = f
    if arr:
        return GType(ftype.base, ftype.n, ftype.rows, arr, ftype.struct)
    return ftype


def arity(fn):
    """(fewest, most) arguments a call of one function may pass: every
    parameter up to the last one written without a default, to all of
    them."""
    params = fn[3]
    need = 0
    for i, p in enumerate(params):
        if param_default(p) is None:
            need = i + 1
    return need, len(params)


def count_text(spans):
    """'1 argument', '1 to 2 arguments', '1 or 3 arguments' -- the
    argument counts a name accepts, for the message that refuses another."""
    spans = sorted(set(spans))
    parts = [str(lo) if lo == hi else f'{lo} to {hi}' for lo, hi in spans]
    return ' or '.join(parts) + (' argument' if spans == [(1, 1)]
                                 else ' arguments')


def struct_type(name):
    return GType('struct', 1, 0, 0, name)


class Scope:
    """Lexical scope holding (value, type) per name."""

    __slots__ = ('vars', 'parent')

    def __init__(self, parent=None):
        self.vars = {}
        self.parent = parent

    def get(self, name):
        s = self
        while s is not None:
            if name in s.vars:
                return s.vars[name]
            s = s.parent
        return None

    def put(self, name, value, gtype):
        self.vars[name] = [value, gtype]

    def set(self, name, value):
        s = self
        while s is not None:
            if name in s.vars:
                s.vars[name][0] = value
                return True
            s = s.parent
        return False


class Flags:
    """Lanes that have left the current statement by some route."""

    __slots__ = ('ret', 'brk', 'cont', 'discard')

    def __init__(self, n):
        self.ret = np.zeros(n, bool)
        self.brk = np.zeros(n, bool)
        self.cont = np.zeros(n, bool)
        self.discard = np.zeros(n, bool)

    def live(self, mask):
        return mask & ~self.ret & ~self.brk & ~self.cont


class Interpreter:
    def __init__(self, decls, structs, hlsl=False):
        self.structs = structs
        #: struct name -> {field name: type}, in declaration order, built
        #: when first asked for (`fields`)
        self.field_types = {}
        self.hlsl = hlsl
        self.funcs = {}
        self.globals = []
        self.uniforms = []
        self.inputs = []
        self.outputs = []
        self.warnings = []
        #: every global declaration as (role, entry), in SOURCE order: the
        #: order run() binds them in and names.py resolves them in, so an
        #: initialiser sees exactly what is declared above it
        self.order = []
        for d in decls:
            kind = d[0]
            if kind == 'func':
                self.funcs.setdefault(d[2], []).append(d)
            elif kind == 'global':
                _k, quals, gtype, name, arr, init = d
                t = GType(gtype.base, gtype.n, gtype.rows, arr, gtype.struct) \
                    if arr else gtype
                entry = (name, t, init, quals)
                if 'uniform' in quals:
                    role, into = 'uniform', self.uniforms
                elif 'in' in quals or 'attribute' in quals or 'varying' in quals:
                    role, into = 'input', self.inputs
                elif 'out' in quals:
                    role, into = 'output', self.outputs
                else:
                    role, into = 'global', self.globals
                into.append(entry)
                self.order.append((role, entry))
        #: name -> [(fewest, most, function)]: what `pick` reads on every
        #: call, counted once
        self.overloads = {name: [arity(f) + (f,) for f in cands]
                          for name, cands in self.funcs.items()}
        #: the function the run starts at (None: the shader has none)
        self.entry = self.find_entry()
        #: whether a run can discard a lane at all (`reaches_discard`)
        self.discards = self.reaches_discard()
        self.warn_unbound()

    def find_entry(self):
        """The entry point: `main`, `mainImage`, the HLSL names, else the
        first function. Among overloads of the name, the one that takes no
        parameters."""
        from .codegen import ENTRY_NAMES
        for name in ENTRY_NAMES:
            cands = self.funcs.get(name)
            if cands:
                return next((f for f in cands if not f[3]), cands[0])
        for cands in self.funcs.values():
            return cands[0]
        return None

    def reaches_discard(self):
        """Whether a run of the program can discard a lane: a `discard`
        statement in the entry point, or in a function it calls at any
        depth (every overload of a called name: which one a call picks is
        decided where it runs).

        Read from the tree, never from a run. The mask a run returns says
        which of ITS lanes left at a discard -- none of them, for a batch
        of fragments the condition spares -- and three readers need the
        other answer, the one that holds for every batch: the node
        evaluator (a program that cannot discard hands on no mask), the
        punch-through z-pass (a material whose program can has to be
        asked fragment by fragment) and the GPU's frame probe, whose
        sixteen fragments cannot rule out a conditional discard.
        """
        if self.entry is None:
            return False
        seen = set()
        todo = [self.entry]
        while todo:
            fn = todo.pop()
            if id(fn) in seen:
                continue
            seen.add(id(fn))
            # the function's tree on a list of its own, never the call
            # stack: a body may nest as deep as the parser lets it (the
            # suite compiles 400 levels of `else if`)
            walk = [fn]
            while walk:
                node = walk.pop()
                if isinstance(node, tuple):
                    # (a node's kind is a string; what else a tuple of
                    # the tree may start with -- a type, a folded
                    # constant -- is never compared)
                    kind = node[0] if node and isinstance(node[0], str) \
                        else None
                    if kind == 'discard' and len(node) == 1:
                        return True
                    if kind == 'call' and len(node) > 1 \
                            and isinstance(node[1], str):
                        todo.extend(self.funcs.get(node[1], ()))
                    walk.extend(node)
                elif isinstance(node, list):
                    walk.extend(node)
        return False

    def warn_unbound(self):
        """What compiles and can only read zero: a declared input, or an
        entry parameter, whose name the renderer binds nothing to (a
        misspelled `vNormals`). The generator said so; the interpreter that
        replaced it kept the list and never wrote to it, so the node's
        warning box had nothing to show."""
        from .codegen import INPUT_KEYS, known_input, param_binding
        for name, _t, _i, _q in self.inputs:
            if not known_input(name):
                self.warnings.append(f'unknown input {name!r}: bound to zero')
        for p in (self.entry[3] if self.entry else ()):
            if p[0] not in ('out', 'inout') and p[2] and \
                    param_binding(p[2], param_type(p)) not in INPUT_KEYS:
                self.warnings.append(f'unknown input {p[2]!r}: bound to zero')

    def validate(self):
        """Reject what the run would refuse before the shader ever runs.

        The generator caught these while emitting code. An interpreter would
        otherwise not notice until a pixel happened to reach the line, which
        turns a compile error into a render that fails halfway -- or into no
        error at all, when the line sits in a branch no lane takes. Unknown
        functions were checked here first; identifiers, struct fields and
        swizzles came with shaders/names.py, and the argument count of every
        call and two vector widths that cannot be combined are checked there
        too now, each reported with its line.
        """
        from .names import NameCheck
        NameCheck(self).check()
        return self

    # ------------------------------------------------------------- entry
    def run(self, uniforms, inputs, n):
        n = int(n)
        # the root is the scope every function body starts from (call_user)
        # and the scope a global's initialiser is evaluated in: set before
        # the first initialiser runs, so it never reads a previous run's
        self.root = root = Scope()
        # gl_FragCoord is a builtin, in scope without a declaration -- as it
        # is in GLSL. Bound first so a declared `in vec4 gl_FragCoord;`
        # (redundant but accepted) takes the same value over it
        fc_t = GType('float', 4)
        fc = inputs.get('fragcoord') if inputs else None
        root.put('gl_FragCoord',
                 self.adapt(fc if fc is not None
                            else np.zeros((n, 4), np.float32), fc_t, n), fc_t)
        from .codegen import VARYINGS
        for role, (name, t, init, _q) in self.order:
            if role == 'uniform':
                v = uniforms.get(name)
                if v is None:
                    v = self.const(init, t, n, root) if init is not None \
                        else self.zero(t, n)
                root.put(name, self.adapt(v, t, n), t)
            elif role == 'input':
                # a varying can be supplied under its declared name or under
                # the binding it maps to, and the generator accepted either
                v = inputs.get(name)
                if v is None:
                    bound = VARYINGS.get(name)
                    if bound is not None:
                        v = inputs.get(bound[0])
                if v is None:
                    v = self.varying(name, t, n)
                root.put(name, self.adapt(v, t, n), t)
            elif role == 'global':
                root.put(name, self.const(init, t, n, root)
                         if init is not None else self.zero(t, n), t)
            else:
                root.put(name, self.zero(t, n), t)

        entry = self.entry
        if entry is None:
            raise ShaderError('no main() in shader')

        flags = Flags(n)
        mask = np.ones(n, bool)
        # the entry is not called by any expression, so its parameters are
        # bound here: an `in` reads the renderer's input of its name, an
        # `out` / `inout` starts at zero and is an output of the program.
        # (It was called with no arguments at all: every parameter read
        # zero and nothing an `out` parameter was given left the call, so
        # `void mainImage(out vec4 fragColor, in vec2 fragCoord)` compiled
        # into a program with no outputs.)
        values = [self.zero(param_type(p), n) if p[0] in ('out', 'inout')
                  else self.entry_input(p, inputs, n) for p in entry[3]]
        result, _rt, inner = self.invoke(entry, values, mask, flags, n)

        outs = {}
        for name, t, _i, _q in self.outputs:
            slot = root.get(name)
            outs[name] = slot[0] if slot else self.zero(t, n)
        for p in entry[3]:
            # over a global `out` of the same name: inside the entry the
            # parameter is the one the shader writes
            if p[0] in ('out', 'inout') and p[2]:
                outs[p[2]] = inner.get(p[2])[0]
        if entry[1] != VOID:
            outs['__return'] = result
        return outs, flags.discard

    def entry_input(self, p, inputs, n):
        """The value an `in` parameter of the entry point starts with."""
        from .codegen import param_binding
        name, t = p[2], param_type(p)
        v = inputs.get(name) if name else None
        if v is None and name:
            key = param_binding(name, t)
            v = inputs.get(key)
            if v is None and key == 'fragcoord2':
                # a caller that hands over gl_FragCoord alone: its xy
                v = inputs.get('fragcoord')
        if v is None:
            return self.zero(t, n)
        if t.base in ('struct', 'sampler') or t.array or t.is_matrix:
            return v
        v = np.asarray(rt.bc(v, n))
        if t.n > 1:
            # the parameter's width decides, not the binding's: a vec2 of
            # the fragment coordinate is its xy, a vec3 of the vertex
            # colour its rgb, and a scalar fills the vector
            v = rt.vec(t.n, v)
        elif v.ndim > 1:
            v = rt.sw(v, [0])
        if t.base == 'float':
            return rt.to_float(v)
        kind = v.dtype.kind
        return self.coerce(v, GType('bool' if kind == 'b' else 'float'
                                    if kind == 'f' else 'int', t.n), t, n)

    # -------------------------------------------------------- statements
    def block(self, node, mask, scope, flags, n):
        inner = Scope(scope)
        for st in (node[1] if node[0] == 'block' else [node]):
            mask = self.stmt(st, mask, inner, flags, n)
            if not mask.any():
                break
        return mask

    def stmt(self, node, mask, scope, flags, n):
        k = node[0]
        if k == 'nop' or not mask.any():
            return mask
        if k == 'block':
            return self.block(node, mask, scope, flags, n)
        if k == 'expr':
            self.effect(node[1], mask, scope, flags, n)
            return mask
        if k == 'decl':
            gtype = node[1]
            for name, arr, init in node[2]:
                t = GType(gtype.base, gtype.n, gtype.rows, arr, gtype.struct) \
                    if arr else gtype
                if init is not None:
                    v, it = self.expr(init, mask, scope, flags, n)
                    v = self.coerce(v, it, t, n)
                else:
                    v = self.zero(t, n)
                scope.put(name, v, t)
            return mask
        if k == 'if':
            cond, _ct = self.expr(node[1], mask, scope, flags, n)
            c = self.as_lane_mask(cond, n)
            taken = mask & c
            if taken.any():
                self.block(node[2], taken, scope, flags, n)
            if node[3] is not None:
                other = mask & ~c
                if other.any():
                    self.block(node[3], other, scope, flags, n)
            return flags.live(mask)
        if k in ('for', 'while', 'do'):
            return self.loop(node, mask, scope, flags, n)
        if k == 'return':
            if node[1] is not None and self.ret_type is not None:
                v, t = self.expr(node[1], mask, scope, flags, n)
                v = self.coerce(v, t, self.ret_type, n)
                self.ret_val = rt.sel(mask, v, self.ret_val)
            flags.ret = flags.ret | mask
            return flags.live(mask)
        if k == 'break':
            flags.brk = flags.brk | mask
            return flags.live(mask)
        if k == 'continue':
            flags.cont = flags.cont | mask
            return flags.live(mask)
        if k == 'discard':
            flags.discard = flags.discard | mask
            flags.ret = flags.ret | mask
            return flags.live(mask)
        raise ShaderError(f'unsupported statement {k!r}')

    def loop(self, node, mask, scope, flags, n):
        kind = node[0]
        sc = Scope(scope)
        if kind == 'for':
            init, cond, step, body = node[1], node[2], node[3], node[4]
            if init and init[0] != 'nop':
                self.stmt(init, mask, sc, flags, n)
        elif kind == 'while':
            cond, body, step = node[1], node[2], None
        else:
            body, cond, step = node[1], node[2], None

        active = mask.copy()
        saved_brk = flags.brk.copy()
        flags.brk = np.zeros(n, bool)
        first = True
        for _ in range(MAX_LOOP):
            if not active.any():
                break
            if cond is not None and not (kind == 'do' and first):
                c, _t = self.expr(cond, active, sc, flags, n)
                active = active & self.as_lane_mask(c, n)
                if not active.any():
                    break
            first = False
            saved_cont = flags.cont.copy()
            flags.cont = np.zeros(n, bool)
            self.block(body, active, sc, flags, n)
            active = active & ~flags.brk & ~flags.ret
            flags.cont = saved_cont
            if step is not None and step[0] != 'nop':
                if active.any():
                    self.effect(step, active, sc, flags, n)
        flags.brk = saved_brk
        return flags.live(mask)

    # ------------------------------------------------------- expressions
    def effect(self, node, mask, scope, flags, n):
        """An expression evaluated for what it writes -- a statement, the
        step of a `for`, the left of a comma. Nothing reads its value, so
        an assignment is told not to read back what it wrote (`store`):
        `v.xyz = w;` does the work it always did."""
        k = node[0]
        if k == 'assign':
            self.assign(node, mask, scope, flags, n, False)
        elif k == 'seq':
            self.effect(node[1], mask, scope, flags, n)
            self.effect(node[2], mask, scope, flags, n)
        else:
            self.expr(node, mask, scope, flags, n)

    def expr(self, node, mask, scope, flags, n):
        k = node[0]
        if k == 'num':
            return self.number(node, n)
        if k == 'bool':
            # R249: the true / false literals (the parser always made
            # them; the generator handled them; the interpreter had no
            # case, so `bool x = false;` was an unsupported expression)
            return np.full(n, bool(node[1]), bool), BOOL
        if k == 'var':
            slot = scope.get(node[1])
            if slot is None:
                raise ShaderError(f'unknown identifier {node[1]!r}')
            return slot[0], slot[1]
        if k == 'held':
            # a value already in hand: an index `hold` evaluated ahead of
            # the write it belongs to, or a call's argument on its way to
            # the operator the call is (`call`)
            return node[1], node[2]
        if k == 'bin':
            return self.binary(node, mask, scope, flags, n)
        if k == 'assign':
            return self.assign(node, mask, scope, flags, n)
        if k == 'cond':
            c, ct = self.expr(node[1], mask, scope, flags, n)
            cb = rt.to_bool(c)
            a, at = self.expr(node[2], mask, scope, flags, n)
            b, bt = self.expr(node[3], mask, scope, flags, n)
            t = promote(at, bt)
            if self.hlsl and ct.is_vector and not ct.array:
                cb, t = self.vector_cond(cb, ct, a, at, b, bt, t, n)
            return rt.sel(cb, self.coerce(a, at, t, n),
                          self.coerce(b, bt, t, n)), t
        if k == 'seq':
            # the comma operator: the left side for what it writes, the
            # right side for the value (`for (...; i++, b += 1.0)`). The
            # parser has always built the node; the interpreter had no case
            self.effect(node[1], mask, scope, flags, n)
            return self.expr(node[2], mask, scope, flags, n)
        if k == 'arrinit':
            et = BY_NAME.get(node[1])
            if et is None:
                raise ShaderError(f'unknown array element type {node[1]!r}')
            vals = []
            for arg in node[2]:
                v, vt = self.expr(arg, mask, scope, flags, n)
                vals.append(self.coerce(v, vt, et, n))
            return vals, GType(et.base, et.n, et.rows, len(vals), et.struct)
        if k == 'call':
            return self.call(node, mask, scope, flags, n)
        if k == 'member':
            base, bt = self.expr(node[1], mask, scope, flags, n)
            field = node[2]
            if bt.base == 'struct':
                fields = self.fields(bt.struct)
                if field not in fields:
                    raise ShaderError(f'{bt.struct} has no field {field!r}')
                return base[field], fields[field]
            idx = swizzle_indices(field)
            if idx is None:
                raise ShaderError(f'bad swizzle {field!r}')
            return rt.sw(base, idx), GType(bt.base, len(idx))
        if k == 'index':
            base, bt = self.expr(node[1], mask, scope, flags, n)
            i, _it = self.expr(node[2], mask, scope, flags, n)
            return self.subscript(base, bt, i, n)
        if k in ('post', 'pre'):
            # ('post', '++', target) -- the operator comes first
            op, target = node[1], self.hold(node[2], mask, scope, flags, n)
            cur, t = self.expr(target, mask, scope, flags, n)
            newv = self.stepped(cur, t, op, n)
            self.store(target, newv, t, mask, scope, flags, n, False)
            return (cur if k == 'post' else newv), t
        if k == 'un':
            op, operand = node[1], node[2]
            if op in ('++', '--'):
                # ++x is a write as well as a read, so it shares the post path
                operand = self.hold(operand, mask, scope, flags, n)
                cur, t = self.expr(operand, mask, scope, flags, n)
                newv = self.stepped(cur, t, op, n)
                self.store(operand, newv, t, mask, scope, flags, n, False)
                return newv, t
            v, t = self.expr(operand, mask, scope, flags, n)
            if op == '-':
                if t.base == 'uint':
                    # unsigned negation wraps, exactly as on the GPU
                    return (-np.asarray(v, np.int64)) & 0xffffffff, t
                return -v, t
            if op == '+':
                return v, t
            if op == '!':
                if self.hlsl and t.is_vector and not t.array:
                    # HLSL: not of every component, a bool each
                    return ~rt.to_bool(v), GType('bool', t.n)
                return ~rt.to_bool(v), BOOL
            if op == '~':
                if t.base == 'uint':
                    return (~np.asarray(v, np.int64)) & 0xffffffff, t
                return ~rt.to_int(v), INT
            raise ShaderError(f'unsupported unary {op!r}')
        if k == 'arr':
            parts = [self.expr(e, mask, scope, flags, n) for e in node[2]]
            return [p[0] for p in parts], node[1]
        raise ShaderError(f'unsupported expression {k!r}')

    def stepped(self, cur, t, op, n):
        """`cur` one more (`++`) or one less (`--`): every component of a
        vector, and of a matrix -- where the one was added as (lanes,) to
        (lanes, columns, rows), the same misfit `binary` had for a matrix
        and a scalar."""
        delta = np.ones(n, np.float32) * (1.0 if op == '++' else -1.0)
        if t.is_matrix and not t.array and np.ndim(cur) == 3:
            return cur + rt.mat_scalar(delta)
        return self.coerce(cur + self.coerce(delta, FLOAT, t, n), t, t, n)

    def both_each(self, a, at, b, bt, n, x, y):
        """Both sides of HLSL's `&&`, `||` or `^^` with a vector among them,
        and the type of the answer: a bool per component, a scalar side
        against every one (`boolN`).

        HLSL's comparisons answer a bool per component now (`binary`), so
        `a < b && c < d` of four vectors arrives here as two of them. Typed
        one bool, as this operator typed everything, that value could be
        stored in a `bool` whole: (lanes, n) in a (lanes,) slot.

        Two vectors of DIFFERENT widths are one bool each, the first
        component: what two comparisons were before they answered per
        component, and all this front-end has for two widths (HLSL cuts
        the wider with a warning; `float4 * float3` is refused here).
        `x`, `y` and one bool come back for anything else -- a matrix, a
        struct, an array, a value that is not the vector its type says --
        which is the pair as it always ran."""
        k = vector_pair(at, bt)
        if k:
            wide = GType('bool', k)
            # (to_bool as well: a `bool3 e;` that was assigned is held as
            # float32 zeros and ones, and coerce leaves a bool3 as it is)
            xs = rt.to_bool(self.coerce(a, at, wide, n))
            ys = rt.to_bool(self.coerce(b, bt, wide, n))
            if rt.is_vec(xs, k) and rt.is_vec(ys, k):
                return xs, ys, wide
        elif at.is_vector and bt.is_vector and not (at.array or bt.array) \
                and rt.is_vec(x, at.n) and rt.is_vec(y, bt.n):
            # no pair, and both vectors: the two widths differ
            return rt.sw(x, [0]), rt.sw(y, [0]), BOOL
        return x, y, BOOL

    def vector_cond(self, cb, ct, a, at, b, bt, t, n):
        """HLSL's `c ? a : b` with a vector for the condition: (the
        condition, the type of the answer) to choose with. `t` is the type
        of the two sides together.

        Two sides of the condition's own width are chosen component by
        component, as they always were (`rt.sel`). Two SCALARS are every
        component of a vector of that width -- `v < w ? 1.0 : 0.0` is a
        float3 -- where they were (lanes,) under (lanes, n): an error at
        most lane counts. Any other sides (another width, a matrix, a
        struct, an array, a value that is not the vector its type says)
        HLSL does not choose per component, and the condition is its first
        component for them: the one bool HLSL makes of a vector, and what
        a comparison -- the usual vector condition -- held before it
        answered a bool per component (`binary`)."""
        k = vector_pair(ct, t)
        if k and t.n == k:
            return cb, t
        if k:
            wide = GType(t.base, k)
            if rt.is_vec(cb, k) and rt.is_vec(self.coerce(a, at, wide, n), k) \
                    and rt.is_vec(self.coerce(b, bt, wide, n), k):
                return cb, wide
        return (rt.sw(cb, [0]) if rt.is_vec(cb, ct.n) else cb), t

    def binary(self, node, mask, scope, flags, n):
        a, at = self.expr(node[2], mask, scope, flags, n)
        b, bt = self.expr(node[3], mask, scope, flags, n)
        return self.combine(node[1], a, at, b, bt, n)

    def combine(self, op, a, at, b, bt, n):
        """`a op b` of two values already evaluated: (value, type).

        The whole of a binary operator but the evaluation of its two
        sides, which `binary` does for an operator written in the source
        and `assign` for a compound assignment -- where the left side is
        the target as it stands and the right side has been evaluated
        once already."""
        if op in ('&&', 'and', '||', 'or', '^^'):
            x, y, t = rt.to_bool(a), rt.to_bool(b), BOOL
            if self.hlsl and (at.n > 1 or bt.n > 1):
                x, y, t = self.both_each(a, at, b, bt, n, x, y)
            if op in ('&&', 'and'):
                return x & y, t
            if op in ('||', 'or'):
                return x | y, t
            # the one operator the parser knew and this did not (it fell
            # through to 'unsupported operator' when a lane reached it)
            return x ^ y, t
        if op in ('==', '!=', '<', '>', '<=', '>='):
            if at.rows and op in ('==', '!=') and same_matrix(at, bt) \
                    and np.ndim(a) == 3 and np.ndim(b) == 3:
                # two matrices are equal when every component is: one bool
                # a lane. (They went on below, where `sw(x, [0])` of a matrix
                # is its first COLUMN: the answer was a bool per lane and
                # row, flattened -- an error in a ternary, and in an `if`,
                # which cuts a condition to the lane count, "equal" for two
                # matrices that differ outside that column.)
                same = rt.mat_equal(a, b)
                return (same if op == '==' else ~same), BOOL
            t = promote(at, bt)
            x = self.coerce(a, at, t, n)
            y = self.coerce(b, bt, t, n)
            if t.n > 1:
                # a vector compared: each dialect by its own language
                # (`gtypes.vector_compare`). Both sides went on to the last
                # two lines cut to component [0] -- `vec3(1.0, 2.0, 3.0) ==
                # vec3(1.0, 5.0, 6.0)` was true and `!=` false, where GLSL
                # asks every component for ONE bool and HLSL answers a bool
                # for each. Held to the values as well as the types, as the
                # matrix rules above and below are: what is not (lanes, n)
                # on both sides goes on as it did, and so does what the
                # dialect has no answer for (GLSL's `<` of two vectors).
                how = vector_compare(op, at, bt, self.hlsl)
                if how is not None and rt.is_vec(x, t.n) \
                        and rt.is_vec(y, t.n):
                    if how is EACH:
                        return _COMPARE[op](x, y), GType('bool', t.n)
                    same = rt.vec_equal(x, y)
                    return (same if op == '==' else ~same), BOOL
                x, y = rt.sw(x, [0]), rt.sw(y, [0])
            return np.reshape(_COMPARE[op](x, y), (-1,)), BOOL
        # a matrix with a scalar under * / + or -: the operator on every
        # component, and the matrix's type (GLSL 4.60, 5.9). Held to the
        # values as well as the types -- the matrix the one array it is, the
        # scalar one number a lane -- because a type here can be looser than
        # its value (`pow(2.0, v)` is typed float and holds a vector, and
        # `m * pow(2.0, v)` has always run as matrix * vector): what is not
        # both goes on below exactly as it did. (`rows` is zero for all but
        # a matrix, and is asked first: this line is every operator's, and a
        # shader with no matrix in it should not pay for the question)
        scaled = None
        if (at.rows or bt.rows) and op in ('*', '/', '+', '-'):
            scaled = self.scaled(a, at, b, bt)
        if op == '*' and (at.is_matrix or bt.is_matrix) and scaled is None:
            if at.is_matrix and bt.is_matrix:
                return rt.mat_mul_mat(a, b), at
            # the vector as a float one, which is what the product is
            # typed (`m * ivec3(...)` ran the sum in float64)
            if at.is_matrix:
                return (rt.mat_mul_vec(a, rt.to_float(b)),
                        GType(at.base, at.rows))
            return rt.vec_mul_mat(rt.to_float(a), b), GType(bt.base, bt.n)
        t = promote(at, bt)
        if scaled is not None:
            # the scalar against the lane axis (`rt.mat_scalar`). `*` handed
            # it to einsum as a vector and typed the product a vector; `/`,
            # `+` and `-` left it (lanes,) against (lanes, columns, rows),
            # which NumPy lines up with the ROWS: an error at most lane
            # counts, and at three lanes of a mat3 lane r's scalar on row r
            # of every lane, without a word
            x, y = (a, rt.mat_scalar(b)) if scaled is at \
                else (rt.mat_scalar(a), b)
        else:
            x = self.coerce(a, at, t, n)
            y = self.coerce(b, bt, t, n)
        if op == '+':
            r = x + y
        elif op == '-':
            r = x - y
        elif op == '*':
            r = x * y
        elif op == '/':
            r = x / np.where(np.asarray(y) == 0, np.asarray(y, np.float32) + 1e-30, y)
            if t.base == 'int':
                # two signed integers divide to an integer, cut toward
                # zero: 7 / 2 is 3 and -7 / 2 is -3, where the quotient was
                # kept whole (3.5, typed int) -- on a driver, which compiles
                # the same text when the shader is inlined in the deferred
                # pass, it never was. `uint` is cut below, as it always
                # was. The cut is ALL that changes: the quotient is held as
                # before (NumPy's float64, exact here for any two 32-bit
                # operands), so one that had no fraction is the same number
                # in the same dtype and nothing computed from it moves by a
                # bit.
                r = np.trunc(r)
        elif op == '%':
            r = rt.mod(x, y) if t.base == 'float' else np.remainder(
                rt.to_int(x), np.where(np.asarray(rt.to_int(y)) == 0, 1,
                                       rt.to_int(y)))
        elif op == '&':
            r = rt.to_int(x) & rt.to_int(y)
        elif op == '|':
            r = rt.to_int(x) | rt.to_int(y)
        elif op == '^':
            r = rt.to_int(x) ^ rt.to_int(y)
        elif op == '<<':
            r = rt.to_int(x) << rt.to_int(y)
        elif op == '>>':
            if t.base == 'uint':
                # logical shift: the operand is already masked non-negative
                r = np.asarray(x, np.int64) >> np.asarray(y, np.int64)
            else:
                r = rt.to_int(x) >> rt.to_int(y)
        else:
            raise ShaderError(f'unsupported operator {op!r}')
        if t.base == 'uint':
            # uint arithmetic wraps at 2^32, exactly as the driver's does.
            # Values live in int64 so products are exact before the mask --
            # and masking to 32 bits commutes with masking any narrower
            # window, which is what makes hash functions portable at all
            r = np.asarray(r)
            if r.dtype.kind == 'f':
                r = r.astype(np.int64)         # uint division truncates
            r = r.astype(np.int64) & 0xffffffff
        return r, t

    @staticmethod
    def scaled(a, at, b, bt):
        """The matrix's type where `a` and `b` are one matrix and one scalar
        by VALUE as well as by type -- the matrix the one (lanes, columns,
        rows) array, the scalar one number a lane -- else None. `binary`
        asks it for `*`, `/`, `+` and `-`, and `call` for a builtin that is
        one of those operators (`scalar_pair`): one question, so the
        operator and the call take the same pairs."""
        mt = matrix_and_scalar(at, bt)
        if mt is not None:
            m, s = (a, b) if mt is at else (b, a)
            if np.ndim(m) != 3 or np.ndim(s) > 1:
                return None
        return mt

    def scalar_pair(self, a, at, b, bt):
        """Whether `a` and `b` are a matrix with a scalar (`scaled`) or a
        vector with one -- the scalar, there too, one number a lane by
        value as well as by type. The vector is asked for its type alone:
        the operator's conversion takes it in every shape a vector arrives
        in, the bare (components,) of one read out of a uniform array among
        them, which `rt.mul` multiplied by the lanes."""
        if at.rows or bt.rows:
            return self.scaled(a, at, b, bt) is not None
        vt = vector_and_scalar(at, bt)
        return vt is not None and np.ndim(b if vt is at else a) <= 1

    def assign(self, node, mask, scope, flags, n, used=True):
        """(value, type) of an assignment -- (None, None) when `used` is
        False: the caller reads no value (`effect`)."""
        op, target, value = node[1], node[2], node[3]
        if op == '=':
            v, vt = self.expr(value, mask, scope, flags, n)
            return self.store(target, v, vt, mask, scope, flags, n, used)
        # `target op= value`: every expression in it is evaluated ONCE.
        # It ran as the binary node `target op value` after the right side
        # had been evaluated for nothing, so the right side ran twice and
        # whatever it wrote -- `x += float(i++)`, an assignment, a call
        # that writes an out argument or a global -- was written twice
        # (and every `acc += f()` in a loop paid for `f()` twice).
        #
        # The order is the one the values that were USED came out of, so a
        # right side that writes nothing gives the same bits: the target's
        # indices first (`a[i++] += float(i)` adds the `i` the index left
        # behind -- the left of an assignment is evaluated before its
        # right), then the right side, then the target is read, after
        # whatever the right side wrote to it (`x += (x = 5.0)` is 10).
        # It is the order glslang emits: the l-value, the right side, the
        # load of the left, the operation, the store.
        target = self.hold(target, mask, scope, flags, n)
        b, bt = self.expr(value, mask, scope, flags, n)
        a, at = self.expr(target, mask, scope, flags, n)
        v, vt = self.combine(op[:-1], a, at, b, bt, n)
        return self.store(target, v, vt, mask, scope, flags, n, used)

    def hold(self, target, mask, scope, flags, n):
        """The same assignment target with every index it is reached
        through evaluated -- once, here.

        A write through `a[i].x` reads `a[i]`, changes the component and
        writes `a[i]` back (`store`), and `a[i] += x` reads the element
        before it writes it: each step names the element again. With a
        number written in the brackets that costs nothing, and it was the
        only index a write accepted. An expression is evaluated here and
        its value kept in the node, so every step names the element the
        first one did -- `a[i++] = x` moves `i` once."""
        k = target[0]
        if k == 'member':
            inner = self.hold(target[1], mask, scope, flags, n)
            if inner is target[1]:
                return target
            return ('member', inner) + tuple(target[2:])
        if k != 'index':
            return target
        inner = self.hold(target[1], mask, scope, flags, n)
        idx = target[2]
        if idx[0] not in ('num', 'held'):
            idx = ('held',) + tuple(self.expr(idx, mask, scope, flags, n))
        if inner is target[1] and idx is target[2]:
            return target
        return ('index', inner, idx)

    def store(self, target, value, vtype, mask, scope, flags, n, used=True):
        """Write `value` to the target, for the lanes of `mask`. Returns the
        value of the assignment: (what a read of the target now finds, its
        type) -- whatever the target is reached through.

        With `used` False nothing will read that value and the branches
        that would have to compute it answer (None, None): a statement, ++,
        an out argument written back, and each write on the way to a nested
        target (`a[i].y = x` writes `a[i]` back) pay for no read."""
        k = target[0]
        if k in ('member', 'index'):
            # every index on the way to the target, once (`hold`). A caller
            # that read the target before writing it -- a compound
            # assignment, ++, an out argument -- held it then, and this
            # answers that same node
            target = self.hold(target, mask, scope, flags, n)
        if k == 'var':
            slot = scope.get(target[1])
            if slot is None:
                raise ShaderError(f'assignment to unknown {target[1]!r}')
            t = slot[1]
            slot[0] = rt.sel(mask, self.coerce(value, vtype, t, n), slot[0])
            return slot[0], t
        if k == 'member':
            base, bt = self.expr(target[1], mask, scope, flags, n)
            field = target[2]
            if bt.base == 'struct':
                fields = self.fields(bt.struct)
                if field not in fields:
                    raise ShaderError(f'{bt.struct} has no field {field!r}')
                ft = fields[field]
                merged = dict(base)
                merged[field] = rt.sel(mask, self.coerce(value, vtype, ft, n),
                                       base[field])
                self.store(target[1], merged, bt, np.ones(n, bool), scope,
                           flags, n, False)
                return merged[field], ft
            idx = swizzle_indices(field)
            if idx is None:
                raise ShaderError(f'bad swizzle {field!r}')
            merged = rt.sel(mask, rt.sw_set(base, idx, value), base)
            self.store(target[1], merged, bt, np.ones(n, bool), scope,
                       flags, n, False)
            if not used:
                return None, None
            # the value of the assignment is the components written, as a
            # read of the target finds them now -- what `var`, a field, an
            # element and a column answer. This answered `base, bt`: the
            # whole vector as it was BEFORE the write, typed as the vector,
            # so `a.x = b.x = 1.0` gave `a.x` the old `b.x`
            return rt.sw(merged, idx), GType(bt.base, len(idx))
        if k == 'index':
            base, bt = self.expr(target[1], mask, scope, flags, n)
            i, _it = self.expr(target[2], mask, scope, flags, n)
            everyone = np.ones(n, bool)
            if bt.array:
                # one element per lane: the lanes that index element j are
                # the ones it is written for. The value is converted to the
                # element's type first, as a variable's and a field's is
                # (it was merged in as it came: `a[i] = q` of an int into a
                # `float a[4]` left the element float64, typed float)
                items = list(base)
                value = self.coerce(value, vtype, bt.elem(), n)
                for j, hit in self.indexed(target[2], i, len(items), bt,
                                           mask):
                    items[j] = rt.sel(hit, value, items[j])
                self.store(target[1], items, bt, everyone, scope, flags, n,
                           False)
                return self.subscript(items, bt, i, n) if used \
                    else (None, None)
            if bt.is_matrix:
                # a column of the one array a matrix is (it was a Python
                # list of columns here, and an array where it was built)
                ct = GType(bt.base, bt.rows)
                column = self.coerce(value, vtype, ct, n)
                m = base
                for j, hit in self.indexed(target[2], i, bt.n, bt, mask):
                    m = rt.sel(hit, rt.col_set(base, j, column), m)
                self.store(target[1], m, bt, everyone, scope, flags, n,
                           False)
                return self.subscript(m, bt, i, n) if used else (None, None)
            updated = base
            for j, hit in self.indexed(target[2], i, bt.n, bt, mask):
                updated = rt.sel(hit, rt.sw_set(base, [j], value), updated)
            self.store(target[1], updated, bt, everyone, scope, flags, n,
                       False)
            if not used:
                return None, None
            # the component written, read back through the same index (it
            # answered the vector as it was, as the swizzle above did)
            return self.subscript(updated, bt, i, n)
        raise ShaderError(f'cannot assign to {k!r}')

    def indexed(self, node, i, count, bt, mask):
        """What a write through an index reaches: (element, the lanes of
        `mask` that write it), one pair per element some lane writes.
        `node` is the index as written, `i` its value, `count` the elements
        a `bt` holds.

        A read through a variable index has always chosen per lane
        (`subscript`); a write accepted a written number alone and raised
        `dynamic array writes are not supported` on `a[i] = x` inside the
        loop that fills an array. This is the write's half of the same
        rule, and the index is clamped into range as the read's is, so
        what is written through an index is what a read through it finds.

        Two writes stay refused, as they were. A NUMBER written past the
        size (`a[3] = x` of a `float a[3]`) raised an IndexError and no
        driver compiles it: it is said by name. And a variable index into
        what holds no elements -- a float -- has nothing to choose
        between: clamping it would send every write to the one value in
        silence."""
        count = max(int(count), 1)
        const = self.same_index(i)
        if node[0] == 'num':
            if const is None or not 0 <= const < count:
                raise ShaderError(f'index {node[1]} is out of range for '
                                  f'{bt.name()}')
            return [(const, mask)]
        if not (bt.array or bt.is_matrix or bt.n > 1):
            raise ShaderError(f'{bt.name()} is not an array, a vector or a '
                              'matrix: a variable index cannot write to it')
        if const is not None:
            return [(max(0, min(const, count - 1)), mask)]
        idx = np.clip(np.reshape(rt.to_int(i), (-1,)).astype(np.int64),
                      0, count - 1)
        out = []
        for j in range(count):
            hit = mask & (idx == j)
            if hit.any():
                out.append((j, hit))
        return out

    @staticmethod
    def same_index(i):
        """The index every lane holds, or None when the lanes differ."""
        try:
            arr = np.asarray(i).reshape(-1)
            if arr.size and np.all(arr == arr[0]):
                return int(arr[0])
        except Exception:                                       # noqa: BLE001
            pass
        return None

    # -------------------------------------------------------------- calls
    def pick(self, name, argc):
        """The function of that name a call with `argc` arguments reaches,
        or None. It used to answer the first function of the name when no
        count fitted, and the call went through with the extra arguments
        dropped and the missing ones zero: the wrong count is refused at
        compile time now (`wrong_count`, raised from shaders/names.py)."""
        for lo, hi, f in self.overloads.get(name, ()):
            if lo <= argc <= hi:
                return f
        return None

    def wrong_count(self, name, argc):
        """The message for a call no function, constructor or builtin of
        that name takes -- or None when the count is fine. One wording for
        the three, and one place that knows the counts: the name check asks
        before the shader runs, `call` below is the backstop."""
        fields = self.structs.get(name)
        if fields is not None:
            if argc == len(fields):
                return None
            want = count_text([(len(fields), len(fields))])
            return f'{name}() takes {want} (one per field), got {argc}'
        if name in BY_NAME:
            return None                 # vec3(...), float(...): not judged
        cands = self.overloads.get(name)
        if cands:
            spans = [c[:2] for c in cands]
        else:
            impl = BUILTINS.get(name)
            if impl is None:
                return None             # an unknown function, said elsewhere
            spans = [(impl[2], impl[3])]
        if any(lo <= argc <= hi for lo, hi in spans):
            return None
        return f'{name}() takes {count_text(spans)}, got {argc}'

    def call(self, node, mask, scope, flags, n):
        name, args = node[1], node[2]
        ctor = self.constructor(name, args, mask, scope, flags, n)
        if ctor is not None:
            return ctor
        fn = self.pick(name, len(args))
        if fn is not None:
            return self.call_user(fn, args, mask, scope, flags, n)
        # a shader's own function hides the builtin of its name, whatever
        # the count -- as on a driver
        impl = None if name in self.funcs else BUILTINS.get(name)
        if impl is None or not (impl[2] <= len(args) <= impl[3]):
            raise ShaderError(self.wrong_count(name, len(args))
                              or f'unknown function {name!r}')
        # (runtime name, return-type rule, min args, max args)
        rt_name, rule, lo, hi = impl
        fn = getattr(rt, rt_name, None)
        if fn is None:
            raise ShaderError(f'runtime has no {rt_name!r}')
        vals, types = [], []
        for a in args:
            v, t = self.expr(a, mask, scope, flags, n)
            vals.append(v)
            types.append(t)
        op = AS_OPERATOR.get(name)
        if op is not None and self.scalar_pair(vals[0], types[0], vals[1],
                                               types[1]):
            # mul(m, s), mul(s, m), mul(v, s), mul(s, v): the `*` operator,
            # run by the operator's own code on the two values already in
            # hand -- the product on every component, typed the matrix or
            # the vector. (They went to `rt.mul`, which multiplied (lanes,
            # columns, rows) or (lanes, components) by a bare (lanes,): an
            # error at most lane counts, and at the count that fitted, lane
            # r's scalar on row r or component r of every lane; the rule
            # then typed the matrix's product a vector.) Held to the values
            # as `binary` holds its own: `mul(m, pow(2.0, v))`, typed a
            # matrix and a float, holds a vector and goes on below, the
            # linear product it always was
            return self.binary(('bin', op, ('held', vals[0], types[0]),
                                ('held', vals[1], types[1])),
                               mask, scope, flags, n)
        # the rules take the argument-type list, not varargs
        rtype = rule(types) if callable(rule) else rule
        if rtype is None:
            rtype = types[0] if types else FLOAT
        if rtype.base == 'float' and SAMPLER not in types:
            # a float result's numbers are float32 on the way in, an int
            # among them converted as a driver converts it: `clamp(x, 0,
            # 1)`, `max(x, 1)`, `smoothstep(0, 1, x)` handed NumPy an int32
            # array beside a float32 one and the result, typed float, was
            # float64 (and `outerProduct` of two ivecs was a matrix of
            # ints). A bool is left a bool (`mix` selects by one), and so
            # is every argument where a sampler is read: `texelFetch`
            # addresses a texel with its ints.
            vals = [rt.to_float(v) if t.base in ('float', 'int', 'uint')
                    else v for v, t in zip(vals, types)]
        return fn(*vals), rtype

    def call_user(self, fn, args, mask, scope, flags, n):
        values, writeback = [], []
        for i, p in enumerate(fn[3]):
            ptype = param_type(p)
            if i < len(args):
                arg = args[i]
                if p[0] in ('out', 'inout'):
                    # the element the call names is the one it is written
                    # back to, whatever the call does to the index
                    arg = self.hold(arg, mask, scope, flags, n)
                    writeback.append((arg, p[2], ptype))
                v, vt = self.expr(arg, mask, scope, flags, n)
                v = self.coerce(v, vt, ptype, n)
            else:
                # the call left the parameter out, which the count check
                # allows for one declared with a default alone: the default
                # is read where it was written, among the globals
                v, vt = self.expr(param_default(p), mask, self.root, flags, n)
                v = self.coerce(v, vt, ptype, n)
            values.append(v)
        result, rtype, inner = self.invoke(fn, values, mask, flags, n)
        for target, pname, ptype in writeback:
            slot = inner.get(pname)
            if slot is not None:
                self.store(target, slot[0], ptype, mask, scope, flags, n,
                           False)
        return result, rtype

    def invoke(self, fn, values, mask, flags, n):
        """Run one function over values already bound to its parameters.
        Returns (result, type, the scope the body ran in) -- the scope is
        where a caller finds what an `out` parameter was left holding."""
        _k, rtype, name, params, body = fn
        # a function body starts from the root's own slots: every global the
        # shader declares AND the builtin the root binds (gl_FragCoord used
        # to stop at the root -- declared names were copied one by one, so
        # the builtin was in scope everywhere except inside a function,
        # which is everywhere a shader can read it)
        inner = Scope()
        if self.root is not None:
            inner.vars.update(self.root.vars)
        for p, v in zip(params, values):
            inner.put(p[2], v, param_type(p))

        saved = (self.ret_type, self.ret_val)
        self.ret_type = None if rtype == VOID else rtype
        self.ret_val = self.zero(rtype, n) if rtype != VOID else None
        sub = Flags(n)
        sub.discard = flags.discard
        self.block(body, mask, inner, sub, n)
        flags.discard = flags.discard | sub.discard
        result = self.ret_val
        self.ret_type, self.ret_val = saved
        return (result if result is not None else np.zeros(n, np.float32),
                rtype if rtype != VOID else FLOAT, inner)

    def constructor(self, name, args, mask, scope, flags, n):
        fields = self.structs.get(name)
        if fields is not None:
            # S(a, b): one argument per field, in the order they are
            # declared, each converted to its field's type. The struct is
            # looked up in THIS shader's own table and before the builtin
            # types -- the parser used to register it among those, where
            # the scalar path below found it first and answered `a`
            if len(args) != len(fields):
                raise ShaderError(self.wrong_count(name, len(args)))
            vals = [self.expr(a, mask, scope, flags, n) for a in args]
            out = {}
            for (fname, ftype), (v, vt) in zip(self.fields(name).items(),
                                               vals):
                out[fname] = self.coerce(v, vt, ftype, n)
            return out, struct_type(name)
        t = BY_NAME.get(name)
        if t is None:
            return None
        parts = []
        ptypes = []
        for a in args:
            v, vt = self.expr(a, mask, scope, flags, n)
            parts.append(v)
            ptypes.append(vt)
        if t.is_matrix:
            return rt.mat(t.n, t.rows, *parts), t
        if t.n == 1:
            # R243: the argument's REAL type, so float(u) of a uint hash
            # converts; assuming float here left the integer in place and
            # the division after it ran in float64 -- a precision no GPU
            # has, and a twin drift the tiles map finally showed
            v = parts[0] if parts else np.zeros(n, np.float32)
            src = ptypes[0] if ptypes else FLOAT
            return self.coerce(v, src, t, n), t
        v = rt.vec(t.n, *parts)
        if t.base in ('int', 'uint'):
            v = rt.to_int(v)
        elif t.base == 'bool':
            v = rt.to_bool(v)
        else:
            # a float vector is float32 whatever it is built from -- the
            # vector's half of the R243 rule above. `rt.vec` joins the
            # parts and converts a FLOAT join alone, so one built from
            # ints, uints or bools and nothing else (`vec2(q, q)`,
            # `vec3(1, 0, 0)`, `vec2(textureSize(t, 0))`, `vec4(a < b)`)
            # stayed the int32 / int64 / bool array NumPy made of them,
            # typed vec2. `coerce` did not convert it either (both sides
            # said float), so the next float it met was answered in
            # float64 and the chain ran on at that precision; two such
            # vectors added or multiplied as int32 and wrapped at 2^31;
            # two built from bools added to 1; and a component written
            # into one (`g.x = 0.5`) was cut to an integer. A vector with
            # one float part was float32 already.
            v = rt.to_float(v)
        return v, t

    # ------------------------------------------------------------ helpers
    def subscript(self, base, bt, i, n):
        const = self.same_index(i)
        if bt.array:
            if const is not None:
                return base[max(0, min(const, len(base) - 1))], bt.elem()
            idx = np.clip(np.reshape(rt.to_int(i), (-1,)).astype(np.int64),
                          0, len(base) - 1)
            # constant-element arrays (lookup tables, unrolled colorbands)
            # gather in one indexing op instead of a 512-way select chain
            first = base[0]
            if all(np.ndim(e) == np.ndim(first)
                   and np.shape(e) == np.shape(first) for e in base):
                if np.ndim(first) == 0:
                    return np.asarray(base)[idx], bt.elem()
                if np.ndim(first) == 1 and bt.n > 1 \
                        and np.shape(first)[0] == bt.n:
                    return np.asarray(base)[idx], bt.elem()
            out = base[0]
            for j in range(1, len(base)):
                out = rt.sel(idx == j, base[j], out)
            return out, bt.elem()
        if bt.is_matrix:
            # the column axis of (N, C, R), whichever way the matrix was
            # made; a variable index chooses a column per lane, as it
            # chooses an element of an array (it read column 0)
            ct = GType(bt.base, bt.rows)
            if const is not None:
                return rt.col(base, max(0, min(const, bt.n - 1))), ct
            return rt.idx_axis(base, np.reshape(rt.to_int(i), (-1,))), ct
        if const is not None:
            return rt.sw(base, [max(0, min(const, bt.n - 1))]), GType(bt.base, 1)
        # clamped at both ends, as the line above clamps the index every
        # lane agrees on and as an array's is: past the last component the
        # lanes that DIFFERED read component 0, so one index read two
        # components depending on its neighbours -- and a write through it
        # (`indexed`) has to land where the read looks
        idx = np.clip(np.reshape(rt.to_int(i), (-1,)), 0, bt.n - 1)
        out = rt.sw(base, [0])
        for j in range(1, bt.n):
            out = rt.sel(idx == j, rt.sw(base, [j]), out)
        return out, GType(bt.base, 1)

    def as_lane_mask(self, value, n):
        """One boolean per lane, whatever shape the condition arrived in."""
        b = np.asarray(rt.to_bool(value))
        if b.ndim > 1:
            b = b[:, 0]
        b = np.reshape(b, (-1,)).astype(bool)
        if b.size == n:
            return b
        if b.size == 1:
            return np.full(n, bool(b[0]))
        out = np.zeros(n, bool)
        out[:min(n, b.size)] = b[:min(n, b.size)]
        return out

    def coerce(self, value, src, dst, n):
        if dst.base == 'struct' or dst.array or dst.is_matrix:
            return value
        if src is dst:
            # the same declared type can still carry the wrong dtype (a
            # float64 that slipped in through numpy promotion): a float
            # destination is float32, full stop
            if dst.base == 'float' and np.asarray(value).dtype != np.float32:
                return rt.to_float(value)
            return value
        v = value
        if dst.n > 1 and src.n == 1:
            v = rt.splat(v, dst.n)
        elif dst.n > 1 and src.n > dst.n:
            v = rt.sw(v, list(range(dst.n)))
        elif dst.n == 1 and src.n > 1:
            v = rt.sw(v, [0])
        if dst.base == 'float':
            # whatever the source says it is: the rule above (`src is dst`)
            # held for one type OBJECT, and a type that is equal without
            # being the same one -- every swizzle, every binary result,
            # an array's element -- passed through as it was held. A
            # float32 array is returned as it is.
            v = rt.to_float(v)
        elif dst.base == 'uint' and src.base != 'uint':
            # uint(x) wraps: uint(-7) is 4294967289 on every driver
            if src.base not in ('int', 'bool'):
                v = rt.to_int(v)
            v = np.asarray(v).astype(np.int64) & 0xffffffff
        elif dst.base == 'int' and src.base == 'uint':
            # int(u) keeps the bit pattern, as on the GPU
            v = np.asarray(v).astype(np.int64).astype(np.uint32).astype(np.int32)
        elif dst.base == 'int' and src.base not in ('int', 'uint'):
            v = rt.to_int(v)
        elif dst.base == 'bool' and src.base != 'bool':
            v = rt.to_bool(v)
        return v

    def zero(self, t, n):
        if t == VOID:
            return None
        if t.array:
            return [self.zero(t.elem(), n) for _ in range(max(t.array, 1))]
        if t.base == 'struct':
            return {name: self.zero(ft, n)
                    for name, ft in self.fields(t.struct).items()}
        if t.is_matrix:
            # the shape the constructor builds and the runtime multiplies
            return np.zeros((n, t.n, t.rows), np.float32)
        if t.n == 1:
            return np.zeros(n, bool if t.base == 'bool' else
                            np.int64 if t.base == 'uint' else
                            np.int32 if t.base == 'int' else np.float32)
        return np.zeros((n, t.n), np.float32)

    def fields(self, struct):
        """{field name: type} of one struct, in the order it declares them
        -- each type with its array size (`field_type`)."""
        known = self.field_types.get(struct)
        if known is None:
            known = self.field_types[struct] = {
                f[1]: field_type(f) for f in self.structs.get(struct, ())}
        return known

    def number(self, node, n):
        raw = node[1]
        is_hex = raw[:2].lower() == '0x'
        # hex digits include f: stripping float suffixes from a hex literal
        # ate them ('0x7fffffff' -> '0x7'), which is how 0x7fffffffu once
        # read as 7.0. Hex strips only integer suffixes.
        text = raw.rstrip('uUlL') if is_hex else raw.rstrip('uUfFhHlL')
        is_uint = raw.rstrip('lL')[-1:] in ('u', 'U')
        try:
            if not is_hex and (any(c in text for c in '.eE') or not node[2]):
                val = float(text)
                return np.full(n, val, np.float32), FLOAT
            val = int(text, 0)
            if is_uint:
                return np.full(n, val & 0xffffffff, np.int64), UINT
            if val > 2**31 - 1 or val < -2**31:
                val &= 0xffffffff              # int literals wrap, as GLSL's
                if val >= 2**31:
                    val -= 2**32
            return np.full(n, val, np.int32), INT
        except ValueError:
            return np.zeros(n, np.float32), FLOAT

    def const(self, init, t, n, scope=None):
        """A global's initialiser, evaluated in the root as it stands when
        the declaration is reached: `const float TAU = 2.0 * PI;` reads the
        PI above it. (It was evaluated in an empty scope, so any name in it
        raised here, was caught below and the global read zero without a
        word.)"""
        try:
            v, vt = self.expr(init, np.ones(n, bool),
                              scope if scope is not None else Scope(),
                              Flags(n), n)
            return self.coerce(v, vt, t, n)
        except Exception:                                       # noqa: BLE001
            return self.zero(t, n)

    def adapt(self, v, t, n):
        if t.base == 'sampler':
            return v
        if t.array or t.base == 'struct' or t.is_matrix:
            return v
        arr = rt.bc(v, n)
        if t.n > 1 and (np.ndim(arr) == 1 or np.shape(arr)[-1] != t.n):
            arr = rt.splat(rt.sw(arr, [0]) if np.ndim(arr) > 1 else arr, t.n)
        if t.base == 'float' and np.asarray(arr).dtype != np.float32:
            arr = rt.to_float(arr)
        return arr

    def varying(self, name, t, n):
        # the same binding table the generator used, rather than a second guess
        from .codegen import VARYINGS
        entry = VARYINGS.get(name)
        if entry is None:
            return self.zero(t, n)
        v = getattr(rt.ctx(), entry[0], None)
        return self.adapt(v, t, n) if v is not None else self.zero(t, n)

    # ------------------------------------------------- schemas for the UI
    def uniform_schema_list(self):
        return [(name, t, init) for name, t, init, _q in self.uniforms]

    def input_schema_list(self):
        return [(name, t, name) for name, t, _i, _q in self.inputs]

    def output_schema_list(self):
        """(glsl name, key in the returned dict, type) -- the same for both,
        because the interpreter returns its outputs keyed by their real name
        rather than by a generated variable. The declared `out` globals,
        then what the entry point hands back: its `out` / `inout`
        parameters and the value it returns."""
        outs = [(name, name, t) for name, t, _i, _q in self.outputs]
        fn = self.entry
        if fn is not None:
            seen = {o[0] for o in outs}
            for p in fn[3]:
                if p[0] in ('out', 'inout') and p[2] and p[2] not in seen:
                    seen.add(p[2])
                    outs.append((p[2], p[2], param_type(p)))
            if fn[1] != VOID:
                outs.append(('__return', '__return', fn[1]))
        return outs

    root = None
    ret_type = None
    ret_val = None


#: the lanes a constant expression is computed on (`fold`): more than any
#: vector or matrix has components, columns or rows
FOLD_LANES = 7


def fold(node, consts, structs, hlsl=False, as_type=None):
    """[value, type] of a constant expression, computed by the
    `Interpreter.expr` that computes it when the shader runs.

    `consts` is {name: [value, type]} for the constants the expression
    names, each a value this function returned. With `as_type` the value
    is converted to it, as a declaration converts its initialiser (`const
    int N = ...`).

    This is how the parser reads the size of an array (`float a[N * 2]`,
    parser.Parser.array_size): the number in the brackets is the number
    the same expression gives in the body of the shader -- one arithmetic,
    not a second one written for sizes. What may be handed here is the
    parser's to decide (`Parser.not_constant`): nothing that writes, and
    no function of the shader's own, so the empty interpreter below is
    all the expression can reach.

    On FOLD_LANES lanes, not one: a frame runs thousands. Where an
    operation this interpreter cannot do (a matrix divided by a scalar)
    goes through on one or two lanes because the shapes happen to fit, it
    would give a size the run of the same constant never agrees with; on
    seven lanes it raises as it does in a frame, and the size is refused.
    The parser takes the value only when every lane holds the same."""
    it = Interpreter([], structs, hlsl=hlsl)
    scope = Scope()
    scope.vars.update(consts)
    n = FOLD_LANES
    # quiet: what NumPy would warn of here (`1 / 0`, `sqrt(-1.0)`) is a
    # size the parser refuses by name a line later
    with np.errstate(all='ignore'):
        v, t = it.expr(node, np.ones(n, bool), scope, Flags(n), n)
        if as_type is not None:
            v, t = it.coerce(v, t, as_type, n), as_type
    return [v, t]
