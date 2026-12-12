"""R257: the post chain's interlace as one resident stage -- the GLSL twin
of core/post.py's `interlace`.

The CPU function picks rows by parity and keeps the rows whose
`r % 2` equals the field; every other row is replaced. FIELDS (the
field is `frame % 2`) gives such a row the array's previous row,
`max(r - 1, 0)`; BLEND (field 0) multiplies it by 0.55 in place -- ONE
float32 multiply, since the frame is float32 and numpy casts the Python
float down to float32(0.55) (0.550000011920928955078125, the nearest
float32 to 0.55; a float64 product rounded afterwards is another number
for about one value in four in [0, 1)). The stage does the same per
pixel: `px.y` is the array's row index (row 0 is the bottom of the
picture on both roads, so the previous row is the line below), its
parity is `px.y & 1` (the row is never negative), FIELDS is one
`texelFetch` of row `px.y - 1` with the frame-edge rule written out
(the simulator CLAMPS an out-of-range fetch where a driver returns
zero), and BLEND is `texel.rgb * 0.55` in a statement of its own, whose
unsuffixed literal is single precision on a driver and float32 in the
simulator: the same float32(0.55) numpy multiplies by. The field
reaches the stage as an int already reduced on the CPU with Python's
`%` (GLSL's `%` is undefined for a negative frame number). Alpha passes
through: the chain carries the alpha beside the picture and the CPU
function never sees it. Held bitwise (0.0) against the CPU in the
simulator, and measured 0.0 on a driver: Mesa's llvmpipe under Blender
5.3.1's OpenGL backend, FIELDS at frames 7, 8 and -3 and BLEND, at 64
and 63 rows.

Registered into gpu/stages.py's STAGES / INTERFACE / VALIDATION by its
three `update` lines; `set(STAGES_INTERLACE) <= set(stages.ENABLED)`.
"""

INTERLACE = """
uniform sampler2D source;
uniform vec2 resolution;
uniform int mode;
uniform int field;
in vec2 vUV;
out vec4 Color;
void main()
{
    ivec2 px = ivec2(clamp(vUV * resolution, vec2(0.0), resolution - vec2(1.0)));
    vec4 texel = texelFetch(source, px, 0);
    // mode 0 (NONE), or a row of the field the frame keeps: as it is
    if (mode == 0 || (px.y & 1) == field) {
        Color = texel;
        return;
    }
    if (mode == 1) {
        // FIELDS: the array's previous row r - 1 (the line below), clamped
        // at row 0
        vec4 prev = texelFetch(source, ivec2(px.x, max(px.y - 1, 0)), 0);
        Color = vec4(prev.rgb, texel.a);
        return;
    }
    // BLEND: numpy's `out[off] *= 0.55`, one float32 multiply
    vec3 c = texel.rgb * 0.55;
    Color = vec4(c, texel.a);
}
"""

STAGES_INTERLACE = {
    'INTERLACE': INTERLACE,
}

INTERFACE_INTERLACE = {
    'INTERLACE': {'samplers': ['source'], 'ints': ['mode', 'field'],
                  'vec2': ['resolution']},
}

# a row copy and one float32 multiply by the CPU's own float32(0.55):
# bitwise the CPU in the simulator and on llvmpipe (0.0)
VALIDATION_INTERLACE = {
    'INTERLACE': ('EXACT', 0.00001),
}
