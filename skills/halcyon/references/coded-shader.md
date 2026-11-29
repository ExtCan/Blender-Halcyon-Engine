# The Coded Shader: GLSL or HLSL as a node

Read this before writing a custom shader. The Coded Shader
(`HALCYON_CodeNode`) compiles a fragment shader with the engine's own
compiler. Uniforms become input sockets, `out` variables become output
sockets, and the node is linked like any other: into a Halcyon Shader's
`Diffuse Color` or `Self-Illumination`, or into a world's Background.
On the CPU the program runs through a NumPy backend; on the GPU device
the same source is inlined into the shading pass.

## Contents

- A shader that works
- Where the source lives
- Inputs the renderer supplies
- What compiles, what does not
- Dialect rules that differ from what you may expect
- Errors and warnings
- As a world; as the whole surface
- Headless

## A shader that works

```glsl
uniform vec3 tint = vec3(1.0, 0.6, 0.2);
uniform float rimPower = 2.5;

in vec3 vNormal;
in vec3 vView;

out vec4 Color;

void main() {
    float rim = pow(1.0 - abs(dot(normalize(vNormal), normalize(vView))), rimPower);
    Color = vec4(tint * rim, 1.0);
}
```

That node has sockets **Tint** and **Rim Power** (named and defaulted
from the declarations) and an output **Color**.

```python
# recipe: bpy
BRICKS = '''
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
    Color = vec4(mix(mortar, brick, inBrick), 1.0);
}
'''
mat = ball.active_material
tree = mat.node_tree
text = bpy.data.texts.new('bricks.glsl')
text.write(BRICKS)

node = tree.nodes.new('HALCYON_CodeNode')
node.language = 'GLSL'
node.source = text                       # a Text datablock (or node.source_text = BRICKS)
prog = node.compile_source()             # compiles and rebuilds the sockets
assert prog is not None, node.error
print([s.name for s in node.inputs], [s.name for s in node.outputs], repr(node.warn))
assert [s.name for s in node.inputs] == ['Brick', 'Mortar', 'Rows']

node.inputs['Rows'].default_value = 4.0  # uniforms are ordinary sockets now
tree.links.new(node.outputs['Color'], master(mat).inputs['Diffuse Color'])
render('bricks')
```

## Where the source lives

One of two places, and only one is read:

- `node.source`: a Text datablock. **When one is assigned it is the
  source, even if it is empty.** An empty Text compiles nothing: the
  outputs read zeros and the node's error says `the assigned Text 'x' is
  empty -- nothing to compile, the outputs read zeros`.
- `node.source_text`: the inline source, read only while no Text is
  assigned. A new node's inline source holds the starter shader.

After changing the source from a script, call `node.compile_source()`.
Editing the Text does not recompile the node by itself; the sockets
follow the next compile (the render compiles the current source, but
sockets for new uniforms do not exist until then, so set their values
after compiling). The operator `halcyon.compile_shader` is the panel's
button and needs a node editor.

`node.language` is `GLSL` or `HLSL`. Set it before compiling HLSL
source; the two dialects differ in the rules listed below.

## Inputs the renderer supplies

Declare any of these as `in` (GLSL) and it is bound. A name not on the
list reads zero, with a warning.

| Name (aliases) | Type | What |
| --- | --- | --- |
| `vPosition` (`P`, `worldPos`) | vec3 | world position (in a world tree: the view direction) |
| `vNormal` (`N`, `normal`) | vec3 | shading normal |
| `vGeoNormal` | vec3 | geometric normal |
| `vTangent` | vec3 | tangent |
| `vUV` (`uv`, `vUv`, `texCoord`) | vec2 | first UV map |
| `vUV2` | vec2 | second UV map |
| `vColor` | vec4 | vertex colour |
| `vView` (`V`) | vec3 | direction to the viewer |
| `I` | vec3 | incident direction |
| `vObject` | vec3 | object-space position |
| `vScreenUV` | vec2 | 0..1 across the frame |
| `gl_FragCoord` | vec4 | pixel coordinate |
| `vDepth` | float | camera depth |
| `vBackfacing` | float | 1 on a back face |
| `vCamera` | vec3 | camera position |
| `vRandom` | float | per-object random |
| `iTime` (`time`) | float | seconds, from the scene's frame and frame rate |
| `iFrame` | int | frame number |
| `iResolution` | vec3 | frame size |

`vBitangent` is accepted and reads zero without a warning. Use the
`v...` spellings: an alias that is the renderer's own key (`position`)
reads correctly on the CPU and zero on the GPU.

Entry points looked for, in order: `main`, `mainImage`, `PSMain`,
`psmain`, `MainPS`, `frag`, `fragment`, `pixel`, `PS`; otherwise the
first function. A Shadertoy `void mainImage(out vec4 fragColor, in vec2
fragCoord)` compiles and its `out` parameter becomes a socket, but the
GPU pass refuses a `mainImage` or a `main` with parameters, so that
material shades on the CPU.

## What compiles, what does not

Works: the preprocessor (`#define` object and function-like, `#ifdef`,
`#ifndef`, `#if`, `#elif`, `#else`, `#endif`, `#undef`); `float`, `int`,
`uint`, `bool`, `vec2/3/4`, `ivec`, `bvec`, `mat2/3/4`, `sampler2D`,
user `struct`; HLSL's `float2/3/4`, `float4x4`, `cbuffer`, semantics;
`if`, `for`, `while`, `do`, `break`, `continue`, `return`, `discard`,
`switch`; user functions with `in` / `out` / `inout`, overloading by
argument count; arrays with dynamic indices; swizzles read and write;
`dFdx`, `dFdy`, `fwidth`; `texture`, `texelFetch`, `textureSize`,
`textureLod`, `textureGrad`; and the extras `noise3`, `fbm`, `quantize`,
`posterize`, `dither4x4`, `hsv2rgb`.

Does not: recursion (a compile error naming the cycle); array
constructors (`float[3](1.0, 2.0, 3.0)`: declare and assign instead);
geometry, tessellation or compute stages; `sampler3D`, `samplerCube`,
integer textures; uniform block layouts (`cbuffer` members become plain
uniforms).

**Images.** The dependable way to use a texture is to sample it with an
ordinary Image Texture node and link its Color into a `vec3` or `vec4`
uniform; the shader then receives the texel per pixel. That was run here
and works. A `uniform sampler2D` compiles and gets a socket, but from a
script it only received an image when the socket's `halcyon_image_key`
was set to the name of an image that some Image Texture node in the same
tree also holds; linking an Image Texture into the sampler socket raised
in the evaluator (`'numpy.ndarray' object has no attribute 'sample'`)
and the node read its fallback. Prefer the `vec3` route.

## Dialect rules that differ from what you may expect

These were fixed to the languages' own rules in 1.92, so older shaders
written against the old behaviour change value:

- **Integer division truncates.** `7 / 2` is `3`, `-7 / 2` is `-3`,
  `ivec2(7, 9) / 2` is `(3, 4)`. It used to give `3.5`. Write `7.0 / 2.0`
  for a float quotient. A float on either side makes a float quotient.
- **GLSL `==` and `!=` on two vectors give one bool**: true when every
  component is equal (`!=`: when any differs). For per-component results
  use `equal()`, `lessThan()` and the rest.
- **HLSL comparisons of two vectors are per component** (`bool3`). Use
  `all()` / `any()` to fold them.
- **Two vectors of different widths do not combine** in either dialect:
  `vec2 + vec3` is the compile error `cannot combine vec2 with vec3`
  (HLSL itself would truncate; this front-end refuses).
- **Argument counts are checked**: `f(1.0, 2.0)` against `float f(float)`
  is an error. HLSL default arguments are honoured.
- **An undeclared name is a compile error**, including in branches no
  pixel takes.
- Left as they are, and worth avoiding: of two functions with the same
  name and argument count the first is called whatever the argument
  types; a matrix times a scalar raises when run; `vec3(a, b)` and
  `vec2(a, b, c)` pad and cut silently.

## Errors and warnings

`node.compile_source()` returns `None` on failure and fills `node.error`
(`line 1: undeclared identifier 'nothing'`). On success `node.warn` may
hold warnings (`unknown input 'vNormals': bound to zero`). Check both.

```python
# recipe: bpy
node = ball.active_material.node_tree.nodes.new('HALCYON_CodeNode')

node.source_text = 'out vec4 Color; void main() { Color = vec4(1.0) * nothing; }'
assert node.compile_source() is None
print('error:', node.error)
assert 'undeclared identifier' in node.error

node.source_text = 'in vec3 vNormals; out vec4 Color; void main() { Color = vec4(vNormals, 1.0); }'
assert node.compile_source() is not None
print('warning:', node.warn)
assert 'vNormals' in node.warn               # a misspelt input reads zero: the picture goes black

node.source_text = 'out vec4 Color; void main() { int cells = 7; Color = vec4(float(cells / 2)); }'
assert node.compile_source() is not None and node.error == ''

# a texture: sample it with an Image Texture node, feed the texel to a vec3 uniform
import numpy as np
img = bpy.data.images.new('stripes', 16, 16)
px = np.zeros((16, 16, 4), np.float32)
px[..., 3] = 1.0
px[::2, :, 0] = 1.0
px[1::2, :, 2] = 1.0
img.pixels.foreach_set(px.ravel())
tree = ball.active_material.node_tree
tex = tree.nodes.new('ShaderNodeTexImage')
tex.image = img
node.source_text = 'uniform vec3 texel = vec3(0.5); out vec4 Color; void main() { Color = vec4(texel.bgr, 1.0); }'
assert node.compile_source() is not None
tree.links.new(tex.outputs['Color'], node.inputs['Texel'])
tree.links.new(node.outputs['Color'], master(ball.active_material).inputs['Diffuse Color'])
render('texel_uniform')
```

When a Coded Shader renders black, in order: is `node.error` set; does
`node.warn` name an input bound to zero; is an empty Text assigned; is
the output actually linked. `troubleshooting.md` has the list.

## As a world; as the whole surface

- In a world's node tree: Coded Shader `Color` into Background `Color`,
  `world.halcyon.mode = 'NODES'`. `vPosition` is then the direction the
  pixel looks along; `normalize(vPosition).z` is height above the
  horizon.
- `node.as_surface = True`, then `compile_source()`: the node gains a
  `Surface` output ahead of its colour outputs, which emits the first
  output as a shader. Link it straight into Material Output > Surface
  for a material that is nothing but the shader (run here: the ball came
  out the shader's colour).

## Headless

`halcyon.shaders.compiler.compile_shader(source, lang='GLSL')` returns a
`Program`; `try_compile` returns `(program, error)` without raising. A
material carries its programs in `material.programs[node id]`.

```python
# recipe: headless
from halcyon.shaders.compiler import compile_shader, try_compile

SRC = '''
uniform vec3 tint = vec3(1.0, 0.6, 0.2);
uniform float rimPower = 2.5;
in vec3 vNormal;
in vec3 vView;
out vec4 Color;
void main() {
    float rim = pow(1.0 - abs(dot(normalize(vNormal), normalize(vView))), rimPower);
    Color = vec4(tint * rim, 1.0);
}
'''
prog = compile_shader(SRC)
print([u['name'] for u in prog.uniform_schema()], [o['name'] for o in prog.output_schema()])

bad, err = try_compile('out vec4 Color; void main() { Color = vec4(1.0) * nothing; }')
print(err)
assert bad is None or err

def sk(name, typ, default, link=None):
    return {'name': name, 'type': typ, 'default': default, 'link': link}

rs = settings()
scene = build(rs)
mat = scene.materials[1]
mat.graph = {'output': 'out', 'nodes': {
    'code': {'id': 'code', 'bl_idname': 'HALCYON_CodeNode',
             'props': {'source_text': SRC, 'language': 'GLSL'},
             'inputs': [{'name': 'Tint', 'type': 'VECTOR', 'uniform': 'tint', 'default': [1.0, 0.6, 0.2], 'link': None},
                        {'name': 'Rim Power', 'type': 'VALUE', 'uniform': 'rimPower', 'default': 2.5, 'link': None}],
             'outputs': [{'name': 'Color', 'key': 'Color', 'type': 'RGBA'}]},
    'hal': {'id': 'hal', 'bl_idname': 'HALCYON_ShaderNode', 'props': {'model': 'PHONG', 'toon_steps': 2},
            'inputs': [sk('Diffuse Color', 'RGBA', [0.1, 0.1, 0.14, 1.0]),
                       sk('Self-Illumination', 'RGBA', [0, 0, 0, 1], ['code', 0])],
            'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
    'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
            'inputs': [sk('Surface', 'SHADER', None, ['hal', 0])], 'outputs': []}}}
mat.programs = {'code': prog}
rim = shot(scene, rs, 'rim')
plain = shot(build(rs), rs, 'no_rim')
assert float(np.abs(rim - plain).max()) > 0.1
```
