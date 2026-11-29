"""The shader type system."""

from .lexer import ShaderError


class GType:
    __slots__ = ('base', 'n', 'rows', 'array', 'struct')

    def __init__(self, base, n=1, rows=0, array=0, struct=None):
        self.base = base        # float|int|uint|bool|void|sampler|struct
        self.n = n              # components (vector) or columns (matrix)
        self.rows = rows        # 0 for scalars/vectors, else matrix rows
        self.array = array      # 0 = not an array
        self.struct = struct

    # ------------------------------------------------------------- predicates
    @property
    def is_scalar(self):
        return self.rows == 0 and self.n == 1 and self.base in ('float', 'int', 'uint', 'bool')

    @property
    def is_vector(self):
        return self.rows == 0 and self.n > 1 and self.base != 'struct'

    @property
    def is_matrix(self):
        return self.rows > 0

    @property
    def is_numeric(self):
        return self.base in ('float', 'int', 'uint')

    @property
    def comps(self):
        return self.n * self.rows if self.is_matrix else self.n

    def elem(self):
        if self.array:
            return GType(self.base, self.n, self.rows, 0, self.struct)
        if self.is_matrix:
            return GType(self.base, self.rows, 0)
        return GType(self.base, 1, 0)

    def scalar(self):
        return GType(self.base, 1, 0)

    def with_base(self, base):
        return GType(base, self.n, self.rows, self.array, self.struct)

    def __eq__(self, o):
        return (isinstance(o, GType) and self.base == o.base and self.n == o.n
                and self.rows == o.rows and self.array == o.array
                and self.struct == o.struct)

    def __hash__(self):
        return hash((self.base, self.n, self.rows, self.array, self.struct))

    def __repr__(self):
        return self.name()

    def name(self):
        if self.base == 'struct':
            s = self.struct
        elif self.base == 'sampler':
            s = 'sampler2D'
        elif self.is_matrix:
            s = f'mat{self.n}' if self.n == self.rows else f'mat{self.n}x{self.rows}'
        elif self.n > 1:
            pre = {'float': '', 'int': 'i', 'uint': 'u', 'bool': 'b'}[self.base]
            s = f'{pre}vec{self.n}'
        else:
            s = self.base
        return s + (f'[{self.array}]' if self.array else '')


VOID = GType('void')
FLOAT = GType('float')
INT = GType('int')
UINT = GType('uint')
BOOL = GType('bool')
VEC2 = GType('float', 2)
VEC3 = GType('float', 3)
VEC4 = GType('float', 4)
IVEC2 = GType('int', 2)
IVEC3 = GType('int', 3)
IVEC4 = GType('int', 4)
BVEC2 = GType('bool', 2)
BVEC3 = GType('bool', 3)
BVEC4 = GType('bool', 4)
MAT2 = GType('float', 2, 2)
MAT3 = GType('float', 3, 3)
MAT4 = GType('float', 4, 4)
SAMPLER = GType('sampler')

BY_NAME = {
    'void': VOID, 'float': FLOAT, 'double': FLOAT, 'int': INT, 'uint': UINT,
    'bool': BOOL,
    'vec2': VEC2, 'vec3': VEC3, 'vec4': VEC4,
    'ivec2': IVEC2, 'ivec3': IVEC3, 'ivec4': IVEC4,
    'uvec2': GType('uint', 2), 'uvec3': GType('uint', 3), 'uvec4': GType('uint', 4),
    'bvec2': BVEC2, 'bvec3': BVEC3, 'bvec4': BVEC4,
    'mat2': MAT2, 'mat3': MAT3, 'mat4': MAT4,
    'mat2x2': MAT2, 'mat3x3': MAT3, 'mat4x4': MAT4,
    'sampler2D': SAMPLER, 'samplerCube': SAMPLER, 'sampler3D': SAMPLER,
    'sampler2DShadow': SAMPLER,
}

SWIZZLE_SETS = ('xyzw', 'rgba', 'stpq')


def swizzle_indices(field):
    """'xyz' / 'rgb' / 'st' -> [0,1,2]; returns None if not a swizzle."""
    if not field or len(field) > 4:
        return None
    for s in SWIZZLE_SETS:
        if all(c in s for c in field):
            return [s.index(c) for c in field]
    return None


def matrix_and_scalar(a, b):
    """The matrix of a pair that is one matrix and one scalar -- the type
    `m * s`, `s * m`, `m / s`, `s / m`, `m + s`, `s + m`, `m - s` and
    `s - m` have in GLSL, where the operator is applied to every component
    of the matrix -- or None for any other pair.

    A scalar is one float, int, uint or bool: not a vector (`m * v` is the
    linear product, and `m + v` is nothing in the language), not a struct
    or a sampler, and not an array of anything. An array of matrices is no
    matrix here either. The interpreter (`Interpreter.binary`) and the name
    check (`NameCheck.binary`) both ask this, so the two cannot disagree on
    which pairs they are."""
    for m, s in ((a, b), (b, a)):
        if m.is_matrix and not m.array and s.is_scalar and not s.array:
            return m
    return None


def vector_and_scalar(a, b):
    """The vector of a pair that is one vector and one scalar, or None for
    any other pair: what `matrix_and_scalar` answers for a matrix, for the
    one place that has to ask it of a vector too. The `*` operator never
    does -- `promote` and a conversion widen the scalar -- but HLSL's
    `mul(v, s)` is a call, and a call hands its builtin the two values as
    they are (`Interpreter.call`)."""
    for v, s in ((a, b), (b, a)):
        if v.is_vector and not v.array and s.is_scalar and not s.array:
            return v
    return None


def same_matrix(a, b):
    """Whether both are matrices of one shape: the pair `==` and `!=`
    compare whole, to one bool (all components equal, or any different)."""
    return (a.is_matrix and b.is_matrix and not a.array and not b.array
            and (a.n, a.rows) == (b.n, b.rows))


#: the bases a vector's components and a scalar have
_NUMBERS = ('float', 'int', 'uint', 'bool')

#: how a comparison with a vector in it is answered (`vector_compare`)
WHOLE, EACH = 'whole', 'each'


def vector_pair(a, b):
    """The width K of a pair of numbers with a vector among them -- two
    vectors of one width, or a vector and a scalar -- and 0 for any other
    pair: two scalars, two vectors of different widths, and anything with
    a matrix, a struct, a sampler or an array of anything in it."""
    if a.rows or b.rows or a.array or b.array:
        return 0
    k = max(a.n, b.n)
    if k < 2 or min(a.n, b.n) not in (1, k):
        return 0
    if a.base not in _NUMBERS or b.base not in _NUMBERS:
        return 0
    return k


def vector_compare(op, a, b, hlsl=False):
    """How `a op b` of a comparison operator is answered when a vector is
    compared: each dialect by its own language.

      WHOLE   GLSL's `==` and `!=` of two vectors of one width: ONE bool,
              true where every component is equal (`!=`: where any
              differs). GLSL 4.60, 5.9 -- `equal()` and `notEqual()` are
              the component-wise forms.
      EACH    HLSL's six operators with a vector on either side (a scalar
              on the other is compared with every component): a bool PER
              COMPONENT, a `boolN` -- `all()` and `any()` ask one bool of
              it. Stored where one bool is wanted it is cut to its first
              component, as HLSL cuts any vector.
      None    the comparison is not the dialect's and is left as it was,
              the first component of each side: GLSL's `<`, `>`, `<=` and
              `>=` of vectors (`lessThan()` and the rest are the
              language's) and a vector against a scalar in GLSL. (And two
              scalars, which were never in question.)

    The interpreter (`Interpreter.binary`) and the name check
    (`NameCheck.binary`) both ask this, so the two cannot disagree on
    which comparison is which."""
    if not vector_pair(a, b):
        return None
    if hlsl:
        return EACH
    if op in ('==', '!=') and a.n == b.n:
        return WHOLE
    return None


def promote(a, b, line=0):
    """Result type of an arithmetic binop. A matrix on either side answers
    the matrix: the type of matrix + matrix and of a matrix with a scalar
    (`matrix_and_scalar`), which is all the language has for + - and /."""
    if a.is_matrix or b.is_matrix:
        return a if a.is_matrix else b
    base = 'float'
    if a.base == b.base:
        base = a.base
    elif 'float' in (a.base, b.base):
        base = 'float'
    elif 'uint' in (a.base, b.base):
        base = 'uint'
    else:
        base = 'int'
    n = max(a.n, b.n)
    if a.n != b.n and a.n != 1 and b.n != 1:
        raise ShaderError(f'cannot combine {a.name()} with {b.name()}', line)
    return GType(base, n)
