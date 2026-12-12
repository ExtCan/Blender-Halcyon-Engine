"""R257: the framebuffer format's pack of an opaque frame as a resident
stage -- the GLSL twin of core/render.framebuffer_pack_frame (the
_Framebuffer's `enter` over the whole frame: `_to8`, core/dither.py's
`fb_pack8`, `_from8`).

The frame's rgb is rounded to 8 bits as `_to8` rounds it (clamp, one
float32 multiply by 255, `roundEven` for np.round's half to even), the
format's matrix entry is added at the pixel's own frame row and column
(px.y is the frame row the CPU's `ys` holds), and the pack runs on
integers with the CPU's own shifts and clamps -- `>>` on an int extends
the sign in GLSL as numpy's does on int32: PS2_CT16 (c8 + DIMX) >> 3 read
back zero-filled, GC_RGBA6 Dolphin's prescale plus the 2x2, >> 2,
bit-replicated, the Voodoo's 565 pack bit-replicated. The four matrices
are core/dither's FB_DIMX, FB_M4, FB_D2GC and FB_M2 written out row by
row; GC_RGBA6 always dithers, the other three only under `dither_on`
(st.fb_dither). The output is the CPU's own k / 255 quotient fetched from
the `lut255` table (gpu/chain.quant_lut((8, 8, 8)), which IS `_from8` of
0..255), never a division; alpha passes through untouched. `fmt` is the
format's index in DI.FB_FORMATS; 0 (NONE) is the identity the CPU's NONE
is. Bitwise for every finite and infinite input; a NaN never reaches it
(gpu/frame.framebuffer_pack refuses that frame by name: the CPU's `_to8`
converts a NaN to an integer the platform's way, and the clamp here
makes it 0).

Registered into gpu/stages.py's STAGES / INTERFACE / VALIDATION by three
`update` lines above its ENABLED derivation; drawn over the resident
frame by gpu/frame.framebuffer_pack.
"""

FB_PACK = """
uniform sampler2D source;
uniform sampler2D lut255;
uniform vec2 resolution;
uniform int fmt;
uniform int dither_on;
in vec2 vUV;
out vec4 Color;

// core/dither's matrices as the hardware holds them, row by row: the
// GS's DIMX and the Voodoo's 4x4 at [y & 3][x & 3], Flipper's 2x2 and
// the Voodoo's '2x2' at [y & 1][x & 1]
const int FB_DIMX[16] = int[16](-4, 2, -3, 3, 0, -2, 1, -1,
                                -3, 3, -4, 2, 1, -1, 0, -2);
const int FB_M4[16] = int[16](0, 8, 2, 10, 12, 4, 14, 6,
                              3, 11, 1, 9, 15, 7, 13, 5);
const int FB_D2GC[4] = int[4](0, 2, 3, 1);
const int FB_M2[4] = int[4](8, 10, 11, 9);

void main()
{
    ivec2 px = ivec2(clamp(vUV * resolution, vec2(0.0), resolution - vec2(1.0)));
    vec4 texel = texelFetch(source, px, 0);
    if (fmt == 0) {
        Color = texel;
        return;
    }
    // render._to8: clip, one float32 multiply, np.round half to even
    vec3 q = clamp(texel.rgb, vec3(0.0), vec3(1.0));
    q = q * 255.0;
    q = roundEven(q);
    ivec3 c8 = ivec3(q);
    // dither.fb_dither_value at the frame row px.y, column px.x
    int i4 = ((px.y & 3) << 2) | (px.x & 3);
    int i2 = ((px.y & 1) << 1) | (px.x & 1);
    int d = 0;
    if (fmt == 2) {
        d = FB_D2GC[i2];
    }
    if (dither_on == 1) {
        if (fmt == 1) {
            d = FB_DIMX[i4];
        }
        if (fmt == 3) {
            d = FB_M4[i4];
        }
        if (fmt == 4) {
            d = FB_M2[i2];
        }
    }
    // dither.fb_pack8: the stored value as its 8-bit read-back expansion
    ivec3 o = c8;
    if (fmt == 1) {
        ivec3 c5 = clamp((c8 + d) >> 3, 0, 31);
        o = c5 << 3;
    }
    if (fmt == 2) {
        ivec3 t = c8 - (c8 >> 6) + d;
        ivec3 c6 = clamp(t >> 2, 0, 63);
        o = (c6 << 2) | (c6 >> 4);
    }
    if (fmt == 3 || fmt == 4) {
        int r5 = ((c8.r << 1) - (c8.r >> 4) + (c8.r >> 7) + d) >> 4;
        int g6 = ((c8.g << 2) - (c8.g >> 4) + (c8.g >> 6) + d) >> 4;
        int b5 = ((c8.b << 1) - (c8.b >> 4) + (c8.b >> 7) + d) >> 4;
        r5 = clamp(r5, 0, 31);
        g6 = clamp(g6, 0, 63);
        b5 = clamp(b5, 0, 31);
        o = ivec3((r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4),
                  (b5 << 3) | (b5 >> 2));
    }
    // render._from8: the CPU's own k / 255 quotient, fetched
    float R = texelFetch(lut255, ivec2(o.r, 0), 0).r;
    float G = texelFetch(lut255, ivec2(o.g, 0), 0).g;
    float B = texelFetch(lut255, ivec2(o.b, 0), 0).b;
    Color = vec4(R, G, B, texel.a);
}
"""

STAGES_FB = {
    'FB_PACK': FB_PACK,
}

INTERFACE_FB = {
    'FB_PACK': {'samplers': ['source', 'lut255'],
                'ints': ['fmt', 'dither_on'], 'vec2': ['resolution']},
}

# integer arithmetic on the CPU's own 8-bit round, the matrices as
# constants, the output a CPU-built table texel: bitwise the CPU in the
# simulator for every format, dither on and off
VALIDATION_FB = {
    'FB_PACK': ('EXACT', 0.00001),
}
