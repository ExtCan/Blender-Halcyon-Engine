"""Navigation by re-projection: a moving view drawn from finished frames.

R255 (field): the exact road (gpu/realtime.py) replays a recorded refine
under a moving camera, and it refuses -- by name -- every frame whose
shading it cannot replay: a sky the CPU evaluates per frame, traced
reflections, see-through surfaces, mip filtering by the CPU footprint
field. The user's scene (321,719 triangles, a Bryce sky, reflections on
70 % of its triangles) is refused that way, and every move of its view
was a draft: "this frame navigates on drafts (the sky draws on the CPU
(the Bryce Sky Lab is evaluated on the CPU))".

A re-projector needs none of the frame's shading. A KEY is a finished
frame as it was shown, with what is needed to find a surface point in
it: the hardware's own G-buffer of the key's view (the kit's ids pass,
drawn into a target the key owns), the key's view-projection rows and
eye, and the scene's positions (the attribute atlas the shading road
already uploads). A moving frame is two draws:

* the ids pass under the wanted camera (`HAL_RT_IDS`, the kit's program
  and batch, the frame's raster facts) into the re-projector's target;
* one full-screen pass (`HAL_RT_REPROJECT`) that looks each pixel's
  surface point up in the keys, newest first: the point the pixel's
  (triangle, barycentrics) name in the key's positions, projected by
  the key's rows exactly as the ids pass projects a vertex (the snap,
  the pixel-centre shift), is visible in the key when the key's ids
  there name the same triangle, or one on whose plane the point lies
  within PX_TOL of the key's pixels, and the key saw the point's
  triangle from the side this frame sees it from; then the key's
  picture there, bilinear by four texel fetches. A point no key saw
  (or saw only from its other side) takes its triangle's mean colour
  in the newest key that saw the triangle (its material's over the
  keys where none did, the keys' surfaces' where none saw the
  material: fallback_table). A pixel with no geometry looks its view
  direction up in each key; no key: the newest key's mean backdrop.

What a moving frame shows is as old as its key: speculars, reflections
and shadows do not follow the camera until the next refine comes to rest
and becomes the newest key. The geometry and the parallax are exact
(the hardware rasterises the scene), and the cost no longer depends on
the materials, the lamps, ray tracing or the preset at all.

Nothing here has run on a real driver in the build that wrote it, so
every key is TRIED: re-projected at its own camera it must be its own
picture (realtime._differ_share), or the structure is refused for the
session by name. The orientation of the hardware's targets is the
kit's (realtime._session()['flip']), found against a CPU G-buffer when
the session does not know it yet. A texel of an ids target and a texel
of an uploaded picture are one convention once it is found: the trial
of the kit (`_calibrate`) holds that the ids target READ BACK is the
CPU's array, row for row, and an uploaded array reads back as itself
(device.upload, bottom row first), so a projected screen position s
(core/raster's: (ndc * 0.5 + 0.5) * size, snapped, shifted) is texel
floor(s) of both, whatever hal_yflip the driver needed.

Not in version 1: drafts kept coming while a re-projected view moves;
keys that survive a scene change (each key's own positions -- the pass
already binds each key's atlas sampler apart for it); the post chain
replayed over a re-projected picture (the key is the frame as SHOWN, so
a screen-anchored post stage swims); Device CPU; a render border.
"""

import copy
import math

import numpy as np

from . import device
from . import gbuffer as GB
from . import realtime as RT

#: keys held at once, newest first (a third costs about 100 MB more at
#: 2827 x 879: a picture, an ids target, a table)
KEYS_MAX = 2
#: the share of pixels a key re-projected at its own camera may differ
#: from its own picture by more than realtime.TRIAL_TOL: the kit's own
#: TRIAL_SHARE. R255 (field): measured on the stand-in, 0.0 % at eight
#: cameras of the demo scene at 80 x 60 under the default look, 0.04 %
#: at most under a vertex snap of 1 and 0.83 % at most under a snap of 4
#: (a 4-pixel grid on an 80-pixel frame: the corners the clipper cuts are
#: found by two steps of a local inverse, see the pass), and 0.0 % on the
#: rebuilt brige.blend at 282 x 88. A driver whose rounding puts a
#: bilinear tap across a silhouette may differ on a few pixels more
TRIAL_SHARE_RP = 0.02
#: a key's ids that name another triangle than the looked-up point's are
#: its sample when the point lies on that triangle's own plane, within
#: this many of the key's pixel widths at the point's depth (plus
#: SCENE_TOL of the scene's size): a neighbouring triangle of the same
#: surface at an edge, a surface lying in another.
#:
#: R255 (field): the rule was a distance between two points, the
#: looked-up one and the one the key's ids name, within 0.02 of the
#: point's clip w -- a length in the WORLD, two pixels wide on an
#: 80-pixel frame and seventy on the user's 2827-pixel one. A wall the
#: key saw hidden behind a panel one unit in front of it took the
#: panel's colour: a copy of the panel 3 columns wide at 200 x 150 and 7
#: at 400 x 300 after an orbit of 10 degrees. And a distance between
#: two points grows at a grazing angle (the key's sample is at its
#: pixel's centre, the looked-up point anywhere in the pixel, so along a
#: surface seen edge-on they lie far apart) where the distance to the
#: plane does not. Now the tolerance is a number of the KEY's pixels,
#: the same at every frame size, and measured off the plane: a surface
#: in front of the point is not on its plane, a neighbour triangle of a
#: flat surface is, and one of a curved surface is within a fraction of
#: a pixel of it where the two meet
PX_TOL = 2.0
SCENE_TOL = 1e-4
#: core/raster.GUARD_BAND: past this many half-screens the CPU's clipper
#: cuts a triangle (and snaps the corners it makes)
GUARD_BAND = 4.0
#: the backdrop looks a direction up as the point this many scene sizes
#: along it from the key's eye
FAR_SCENES = 1.0e6
#: the pass's name (the suite's fake device compiles the text itself)
NAME = 'HAL_RT_REPROJECT'
#: a key's parameter texels: 0..3 its view-projection rows, 4 (eye, 0),
#: 5 (attribute atlas side, the width of a key pixel per unit of clip w,
#: 0, 0), 6 the key's homogeneous eye (homogeneous_eye)
PAR_TEXELS = 7

_Refuse = RT._Refuse


# ------------------------------------------------------------- the pass

_HEAD = """
uniform sampler2D hal_rp_ids;      // this frame's ids: rgb barycentrics, a triangle (-1 none)
uniform sampler2D hal_rp_table;    // one texel per triangle: the newest key's fallback colour
uniform float hal_rp_tside;        // the table's side
uniform vec3 hal_rp_r0;            // rows of inv(this frame's view-projection): xyz ...
uniform vec3 hal_rp_r1;
uniform vec3 hal_rp_r2;
uniform vec3 hal_rp_r3;
uniform float hal_rp_w0;           // ... and w
uniform float hal_rp_w1;
uniform float hal_rp_w2;
uniform float hal_rp_w3;
uniform vec3 hal_rp_back;          // the backdrop no key shows
uniform vec3 hal_rp_eye;           // this frame's homogeneous eye: xyz ...
uniform float hal_rp_eyew;         // ... and w (homogeneous_eye)
uniform vec3 hal_rp_raster;        // (snap grid, pixel-centre shift, scene size)
uniform float hal_rp_far;          // how far along a direction its far point lies
"""

# One key's samplers and functions; K is its index (0 newest). Every
# read is texelFetch with integer coordinates, every index clamped
# (gpu/gbuffer's rule: no sampler state, no undefined fetch).
_KEY = """
uniform sampler2D hal_rp_pic_K;    // the key's picture as shown
uniform sampler2D hal_rp_kids_K;   // the key's own ids (the hardware's, at its camera)
uniform sampler2D hal_rp_atl_K;    // the key's positions (the attribute atlas)
uniform sampler2D hal_rp_par_K;    // its rows, eye, atlas side (PAR_TEXELS)

vec4 hal_rp_par_K_at(int i)
{
    return texelFetch(hal_rp_par_K, ivec2(i, 0), 0);
}

vec3 hal_rp_pos_K(float tri, int corner)
{
    int side = int(hal_rp_par_K_at(5).x);
    int index = clamp((int(tri) * 3 + corner) * SLOTS + POSITION, 0,
                      side * side - 1);
    return texelFetch(hal_rp_atl_K, ivec2(index % side, index / side), 0).xyz;
}

vec4 hal_rp_rows_K(vec3 p)
{
    vec4 q = vec4(p, 1.0);
    return vec4(dot(hal_rp_par_K_at(0), q), dot(hal_rp_par_K_at(1), q),
                dot(hal_rp_par_K_at(2), q), dot(hal_rp_par_K_at(3), q));
}

// the ids pass's own statements (realtime._VERT): the snap to the vertex
// grid and the pixel-centre shift, put back into clip space
vec4 hal_rp_snap_K(vec4 c)
{
    vec2 size = vec2(textureSize(hal_rp_kids_K, 0));
    if ((hal_rp_raster.x > 0.0 || hal_rp_raster.y != 0.0) && c.w > 0.00001) {
        vec2 s = (c.xy / c.w * 0.5 + 0.5) * size;
        if (hal_rp_raster.x > 0.0) {
            s = floor(s / hal_rp_raster.x + 0.5) * hal_rp_raster.x;
        }
        s = s + vec2(hal_rp_raster.y);
        c.xy = (s / size * 2.0 - 1.0) * c.w;
    }
    return c;
}

// a corner the CPU's clipper moves (core/raster.build_screen_tris: the
// near plane, the guard band): the corners it makes are snapped, not
// this one
bool hal_rp_cut_K(vec4 c)
{
    return c.z + c.w < 0.00001 || abs(c.x) > GUARD * c.w
        || abs(c.y) > GUARD * c.w;
}

vec3 hal_rp_bilinear_K(vec2 s)
{
    ivec2 hi = textureSize(hal_rp_pic_K, 0) - ivec2(1, 1);
    vec2 f = s - vec2(0.5);
    vec2 f0 = floor(f);
    vec2 t = f - f0;
    int x0 = clamp(int(f0.x), 0, hi.x);
    int y0 = clamp(int(f0.y), 0, hi.y);
    int x1 = clamp(int(f0.x) + 1, 0, hi.x);
    int y1 = clamp(int(f0.y) + 1, 0, hi.y);
    vec3 c00 = texelFetch(hal_rp_pic_K, ivec2(x0, y0), 0).rgb;
    vec3 c10 = texelFetch(hal_rp_pic_K, ivec2(x1, y0), 0).rgb;
    vec3 c01 = texelFetch(hal_rp_pic_K, ivec2(x0, y1), 0).rgb;
    vec3 c11 = texelFetch(hal_rp_pic_K, ivec2(x1, y1), 0).rgb;
    vec3 lo = c00 + (c10 - c00) * t.x;
    vec3 up = c01 + (c11 - c01) * t.x;
    return lo + (up - lo) * t.y;
}

// whether the key's texel `at` shows the point p of triangle `tri`: its
// ids name that triangle, or one on whose plane p lies within `tol` (the
// plane's normal unnormalised: the distance times its length against
// the tolerance times it)
float hal_rp_keep_K(ivec2 at, float tri, vec3 p, float tol)
{
    vec4 k = texelFetch(hal_rp_kids_K, at, 0);
    if (k.a < 0.0) {
        return 0.0;
    }
    float kt = floor(k.a + 0.5);
    if (kt == tri) {
        return 1.0;
    }
    vec3 q0 = hal_rp_pos_K(kt, 0);
    vec3 nk = cross(hal_rp_pos_K(kt, 1) - q0, hal_rp_pos_K(kt, 2) - q0);
    if (abs(dot(nk, p - q0)) > tol * length(nk)) {
        return 0.0;
    }
    return 1.0;
}

// the key's picture at s, bilinear over the four texels that show the
// point (hal_rp_keep): a texel of a surface in front of it or behind it
// weighs nothing; none of them (a point at a cut triangle's moved
// position): the texel at s. R255 (field): the four taps were taken
// whatever they showed, and a sample within half a pixel of an outline
// took up to half of the other surface: at 800 x 600 a row along the
// lower edge of a panel in front of a wall (2 pixels after an orbit of
// 10 degrees, 17 after 20), at 200 x 150 after a move of half a pixel
// 111 of the 799 pixels along the panel's outline off by more than 0.25
vec3 hal_rp_filtered_K(vec2 s, float tri, vec3 p, float tol)
{
    ivec2 hi = textureSize(hal_rp_pic_K, 0) - ivec2(1, 1);
    vec2 f = s - vec2(0.5);
    vec2 f0 = floor(f);
    vec2 t = f - f0;
    int x0 = clamp(int(f0.x), 0, hi.x);
    int y0 = clamp(int(f0.y), 0, hi.y);
    int x1 = clamp(int(f0.x) + 1, 0, hi.x);
    int y1 = clamp(int(f0.y) + 1, 0, hi.y);
    float w00 = (1.0 - t.x) * (1.0 - t.y)
        * hal_rp_keep_K(ivec2(x0, y0), tri, p, tol);
    float w10 = t.x * (1.0 - t.y) * hal_rp_keep_K(ivec2(x1, y0), tri, p, tol);
    float w01 = (1.0 - t.x) * t.y * hal_rp_keep_K(ivec2(x0, y1), tri, p, tol);
    float w11 = t.x * t.y * hal_rp_keep_K(ivec2(x1, y1), tri, p, tol);
    float sum = w00 + w10 + w01 + w11;
    if (sum <= 0.000001) {
        ivec2 at = ivec2(clamp(int(floor(s.x)), 0, hi.x),
                         clamp(int(floor(s.y)), 0, hi.y));
        return texelFetch(hal_rp_pic_K, at, 0).rgb;
    }
    vec3 c00 = texelFetch(hal_rp_pic_K, ivec2(x0, y0), 0).rgb;
    vec3 c10 = texelFetch(hal_rp_pic_K, ivec2(x1, y0), 0).rgb;
    vec3 c01 = texelFetch(hal_rp_pic_K, ivec2(x0, y1), 0).rgb;
    vec3 c11 = texelFetch(hal_rp_pic_K, ivec2(x1, y1), 0).rgb;
    return (c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11) / sum;
}

vec2 hal_rp_step_K(float tri, vec3 b, vec2 s, float reach)
{
    ivec2 hi = textureSize(hal_rp_kids_K, 0) - ivec2(1, 1);
    ivec2 at = ivec2(clamp(int(floor(s.x)), 0, hi.x),
                     clamp(int(floor(s.y)), 0, hi.y));
    vec4 k = texelFetch(hal_rp_kids_K, at, 0);
    if (floor(k.a + 0.5) != tri) {
        return s;
    }
    vec4 kx = texelFetch(hal_rp_kids_K, ivec2(min(at.x + 1, hi.x), at.y), 0);
    float ox = 1.0;
    if (at.x + 1 > hi.x || floor(kx.a + 0.5) != tri) {
        kx = texelFetch(hal_rp_kids_K, ivec2(max(at.x - 1, 0), at.y), 0);
        ox = -1.0;
    }
    vec4 ky = texelFetch(hal_rp_kids_K, ivec2(at.x, min(at.y + 1, hi.y)), 0);
    float oy = 1.0;
    if (at.y + 1 > hi.y || floor(ky.a + 0.5) != tri) {
        ky = texelFetch(hal_rp_kids_K, ivec2(at.x, max(at.y - 1, 0)), 0);
        oy = -1.0;
    }
    if (floor(kx.a + 0.5) != tri || floor(ky.a + 0.5) != tri) {
        return s;
    }
    vec2 dx = (kx.rg - k.rg) * ox;
    vec2 dy = (ky.rg - k.rg) * oy;
    float det = dx.x * dy.y - dy.x * dx.y;
    if (abs(det) <= 1e-12) {
        return s;
    }
    vec2 r = b.xy - k.rg;
    vec2 dl = vec2(r.x * dy.y - dy.x * r.y, dx.x * r.y - dx.y * r.x) / det;
    return vec2(at) + vec2(0.5) + clamp(dl, vec2(-reach), vec2(reach));
}

vec4 hal_rp_surface_K(float tri, vec3 b)
{
    vec3 v0 = hal_rp_pos_K(tri, 0);
    vec3 v1 = hal_rp_pos_K(tri, 1);
    vec3 v2 = hal_rp_pos_K(tri, 2);
    vec3 p = v0 * b.x + v1 * b.y + v2 * b.z;
    // R255 (field): a triangle the key saw from one side and this frame
    // sees from the other took the key's pixels of the side it no
    // longer shows: under the floor, the lit checker (mean 0.55 0.60
    // 0.79) where the standard road draws the dark underside (0.03 0.04
    // 0.07). The key's eye and this frame's must be on one side of the
    // triangle's plane (homogeneous eyes: an orthographic view's is a
    // direction); otherwise the fallback
    vec3 nt = cross(v1 - v0, v2 - v0);
    vec4 ek = hal_rp_par_K_at(6);
    float sk = dot(nt, ek.xyz - p * ek.w);
    float sc = dot(nt, hal_rp_eye - p * hal_rp_eyew);
    if ((sk < 0.0 && sc > 0.0) || (sk > 0.0 && sc < 0.0)) {
        return vec4(0.0);
    }
    vec4 u0 = hal_rp_rows_K(v0);
    vec4 u1 = hal_rp_rows_K(v1);
    vec4 u2 = hal_rp_rows_K(v2);
    bool cut = hal_rp_raster.x > 0.0
        && (hal_rp_cut_K(u0) || hal_rp_cut_K(u1) || hal_rp_cut_K(u2));
    vec4 c = u0 * b.x + u1 * b.y + u2 * b.z;
    vec2 add = vec2(hal_rp_raster.y);
    if (!cut) {
        c = hal_rp_snap_K(u0) * b.x + hal_rp_snap_K(u1) * b.y
            + hal_rp_snap_K(u2) * b.z;
        add = vec2(0.0);
    }
    if (c.w <= 0.00001) {
        return vec4(0.0);
    }
    vec2 size = vec2(textureSize(hal_rp_kids_K, 0));
    vec2 s = (c.xy / c.w * 0.5 + 0.5) * size + add;
    // a cut triangle's point is found within the snap's reach of where
    // its unsnapped projection says (below): it may say off the frame
    float reach = cut ? hal_rp_raster.x + 1.0 : 0.0;
    if (s.x < -reach || s.y < -reach || s.x >= size.x + reach
            || s.y >= size.y + reach) {
        return vec4(0.0);
    }
    ivec2 hi = textureSize(hal_rp_kids_K, 0) - ivec2(1, 1);
    ivec2 at = ivec2(clamp(int(floor(s.x)), 0, hi.x),
                     clamp(int(floor(s.y)), 0, hi.y));
    vec4 k = texelFetch(hal_rp_kids_K, at, 0);
    if (k.a < 0.0) {
        return vec4(0.0);
    }
    float kt = floor(k.a + 0.5);
    float tol = PXTOL * hal_rp_par_K_at(5).y * c.w + STOL * hal_rp_raster.z;
    if (hal_rp_keep_K(at, tri, p, tol) < 0.5) {
        return vec4(0.0);
    }
    if (cut && kt == tri) {
        // a snapped triangle the clipper cut: where its corners land is
        // the clipped polygon's (each piece snapped apart), which no
        // statement here repeats. The key's own barycentrics say where
        // b is: two steps of the local inverse, each from a texel and
        // its two neighbours on the triangle
        s = hal_rp_step_K(tri, b, s, reach);
        s = hal_rp_step_K(tri, b, s, reach);
    }
    if (s.x < 0.0 || s.y < 0.0 || s.x >= size.x || s.y >= size.y) {
        return vec4(0.0);
    }
    return vec4(hal_rp_filtered_K(s, tri, p, tol), 1.0);
}

vec4 hal_rp_sky_K(vec3 d)
{
    vec3 e = hal_rp_par_K_at(4).xyz;
    vec4 r0 = hal_rp_par_K_at(0);
    vec4 r1 = hal_rp_par_K_at(1);
    vec4 r3 = hal_rp_par_K_at(3);
    float cw = dot(r3.xyz, d) + (dot(r3.xyz, e) + r3.w) / hal_rp_far;
    if (cw <= 0.00001) {
        return vec4(0.0);
    }
    float cx = dot(r0.xyz, d) + (dot(r0.xyz, e) + r0.w) / hal_rp_far;
    float cy = dot(r1.xyz, d) + (dot(r1.xyz, e) + r1.w) / hal_rp_far;
    vec2 size = vec2(textureSize(hal_rp_kids_K, 0));
    vec2 s = (vec2(cx, cy) / cw * 0.5 + 0.5) * size;
    if (s.x < 0.0 || s.y < 0.0 || s.x >= size.x || s.y >= size.y) {
        return vec4(0.0);
    }
    ivec2 hi = textureSize(hal_rp_kids_K, 0) - ivec2(1, 1);
    ivec2 at = ivec2(clamp(int(s.x), 0, hi.x), clamp(int(s.y), 0, hi.y));
    if (texelFetch(hal_rp_kids_K, at, 0).a >= 0.0) {
        return vec4(0.0);
    }
    return vec4(hal_rp_bilinear_K(s), 1.0);
}
"""

_MAIN = """
in vec2 vUV;
out vec4 Color;

vec3 hal_rp_fallback(float tri)
{
    int side = int(hal_rp_tside);
    int t = clamp(int(tri), 0, side * side - 1);
    return texelFetch(hal_rp_table, ivec2(t % side, t / side), 0).rgb;
}

vec3 hal_rp_dir(vec2 ndc)
{
    vec4 a = vec4(ndc, -1.0, 1.0);
    vec4 z = vec4(ndc, 1.0, 1.0);
    float an = dot(hal_rp_r3, a.xyz) + hal_rp_w3;
    float zn = dot(hal_rp_r3, z.xyz) + hal_rp_w3;
    vec3 pa = vec3(dot(hal_rp_r0, a.xyz) + hal_rp_w0,
                   dot(hal_rp_r1, a.xyz) + hal_rp_w1,
                   dot(hal_rp_r2, a.xyz) + hal_rp_w2) / an;
    vec3 pz = vec3(dot(hal_rp_r0, z.xyz) + hal_rp_w0,
                   dot(hal_rp_r1, z.xyz) + hal_rp_w1,
                   dot(hal_rp_r2, z.xyz) + hal_rp_w2) / zn;
    return normalize(pz - pa);
}

void main()
{
    ivec2 sz = textureSize(hal_rp_ids, 0);
    ivec2 px = ivec2(clamp(vUV * vec2(sz), vec2(0.0), vec2(sz) - vec2(1.0)));
    vec4 ids = texelFetch(hal_rp_ids, px, 0);
    vec3 col = hal_rp_back;
    if (ids.a >= 0.0) {
        float tri = floor(ids.a + 0.5);
        vec4 got = vec4(0.0);
SURFACE
        if (got.a < 0.5) {
            got = vec4(hal_rp_fallback(tri), 1.0);
        }
        col = got.rgb;
    } else {
        vec2 ndc = (vec2(px) + vec2(0.5)) / vec2(sz) * 2.0 - vec2(1.0);
        vec3 d = hal_rp_dir(ndc);
        vec4 got = vec4(0.0);
SKY
        if (got.a >= 0.5) {
            col = got.rgb;
        }
    }
    float r = isnan(col.r) ? 0.0 : (isinf(col.r) ? (col.r > 0.0 ? 1.0 : 0.0) : col.r);
    float g = isnan(col.g) ? 0.0 : (isinf(col.g) ? (col.g > 0.0 ? 1.0 : 0.0) : col.g);
    float b = isnan(col.b) ? 0.0 : (isinf(col.b) ? (col.b > 0.0 ? 1.0 : 0.0) : col.b);
    Color = vec4(clamp(vec3(r, g, b), vec3(-65504.0), vec3(65504.0)), 1.0);
}
"""


def _glsl_float(v):
    return repr(float(v)) if 'e' not in repr(float(v)) else f'{float(v):.9f}'


def source(nkeys):
    """The pass's text for `nkeys` keys (1 or KEYS_MAX)."""
    n = int(nkeys)
    if not 1 <= n <= KEYS_MAX:
        raise ValueError(f'{n} keys: the pass takes 1 to {KEYS_MAX}')
    keys = ''.join(_KEY.replace('_K', f'_{k}') for k in range(n))
    keys = keys.replace('PXTOL', _glsl_float(PX_TOL)).replace(
        'STOL', _glsl_float(SCENE_TOL)).replace(
            'GUARD', _glsl_float(GUARD_BAND)).replace(
                'SLOTS', str(int(GB.SLOTS))).replace(
                    'POSITION', str(int(GB.POSITION)))
    surf = '\n'.join(f'        if (got.a < 0.5) {{\n'
                     f'            got = hal_rp_surface_{k}(tri, ids.rgb);\n'
                     f'        }}' for k in range(n))
    sky = '\n'.join(f'        if (got.a < 0.5) {{\n'
                    f'            got = hal_rp_sky_{k}(d);\n'
                    f'        }}' for k in range(n))
    return _HEAD + keys + _MAIN.replace('SURFACE', surf).replace('SKY', sky)


def spec(nkeys):
    """The pass's CreateInfo (device.compile_dynamic's spec)."""
    samplers = ['hal_rp_ids', 'hal_rp_table']
    for k in range(int(nkeys)):
        samplers += [f'hal_rp_pic_{k}', f'hal_rp_kids_{k}', f'hal_rp_atl_{k}',
                     f'hal_rp_par_{k}']
    return {'samplers': samplers,
            'floats': ['hal_rp_tside', 'hal_rp_w0', 'hal_rp_w1', 'hal_rp_w2',
                       'hal_rp_w3', 'hal_rp_far', 'hal_rp_eyew'],
            'ints': [], 'vec2': [],
            'vec3': ['hal_rp_r0', 'hal_rp_r1', 'hal_rp_r2', 'hal_rp_r3',
                     'hal_rp_back', 'hal_rp_raster', 'hal_rp_eye']}


def homogeneous_eye(vp):
    """The point every ray of the view `vp` comes from, homogeneous: the
    null vector of its x, y and w rows. ((eye), 1.0) for a perspective
    view, wherever a lens shift or a stereo window puts the centre of
    projection; ((the direction towards the camera), 0.0) for an
    orthographic one. A triangle (normal n) faces the view when
    dot(n, e.xyz - p * e.w) > 0 for a point p of it."""
    m = np.asarray(vp, np.float64).tolist()
    a, b, c = m[0], m[1], m[3]

    def det(i, j, k):
        return (a[i] * (b[j] * c[k] - b[k] * c[j])
                - a[j] * (b[i] * c[k] - b[k] * c[i])
                + a[k] * (b[i] * c[j] - b[j] * c[i]))

    # the generalised cross product of the three rows (a moving frame
    # asks for it: 2 microseconds where an SVD took 22)
    e = (det(1, 2, 3), -det(0, 2, 3), det(0, 1, 3), -det(0, 1, 2))
    size = max(math.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]), 1e-300)
    if abs(e[3]) > 1e-9 * size:
        return (e[0] / e[3], e[1] / e[3], e[2] / e[3]), 1.0
    # clip z grows away from the camera (core/lights._ortho)
    z = m[2]
    sign = -1.0 if z[0] * e[0] + z[1] * e[1] + z[2] * e[2] > 0.0 else 1.0
    return (sign * e[0] / size, sign * e[1] / size, sign * e[2] / size), 0.0


def frame_uniforms(vp, eye, back, raster, scene_size, tside):
    """The pass's push constants for a frame under the view-projection
    `vp` (eye `eye`): the inverse's rows, the backdrop, the raster's
    snap and shift, the scene's size, the table's side. float32 values
    as Python floats (the device's rule)."""
    inv = np.linalg.inv(np.asarray(vp, np.float64)).astype(np.float32)
    uni = {}
    for i in range(4):
        uni[f'hal_rp_r{i}'] = tuple(float(v) for v in inv[i, :3])
        uni[f'hal_rp_w{i}'] = float(inv[i, 3])
    uni['hal_rp_back'] = tuple(float(np.float32(v)) for v in back)
    he, hw = homogeneous_eye(vp)
    uni['hal_rp_eye'] = tuple(float(np.float32(v)) for v in he)
    uni['hal_rp_eyew'] = float(np.float32(hw))
    uni['hal_rp_raster'] = (float(np.float32(raster['snap'])),
                            float(np.float32(raster['shift'])),
                            float(np.float32(scene_size)))
    uni['hal_rp_far'] = float(np.float32(FAR_SCENES
                                         * max(float(scene_size), 1e-3)))
    uni['hal_rp_tside'] = float(tside)
    return uni


def pixel_width(vp, width, height):
    """The width in the world of one pixel of a `width` x `height` frame
    under `vp`, per unit of clip w: the larger of a column's and a row's
    (realtime._ids_share's measure). Times a point's clip w it is the
    pixel's footprint at that point's depth; an orthographic frame's w
    is 1."""
    m = np.asarray(vp, np.float64)
    return max(2.0 / (max(int(width), 1)
                      * max(float(np.linalg.norm(m[0, :3])), 1e-12)),
               2.0 / (max(int(height), 1)
                      * max(float(np.linalg.norm(m[1, :3])), 1e-12)))


def pack_params(vp, eye, atlas_side, width, height):
    """A key's parameter texels (PAR_TEXELS x 1, RGBA32F) for a frame of
    `width` x `height`."""
    out = np.zeros((1, PAR_TEXELS, 4), np.float32)
    out[0, 0:4] = np.asarray(vp, np.float32)
    out[0, 4, :3] = np.asarray(eye, np.float32)
    out[0, 5, 0] = float(atlas_side)
    out[0, 5, 1] = pixel_width(vp, width, height)
    he, hw = homogeneous_eye(vp)
    out[0, 6, :3] = he
    out[0, 6, 3] = hw
    return out


def fallback_stats(ids, picture, mesh):
    """One key's share of the fallback colours: per triangle the count of
    the key picture's pixels its ids name and their mean; per material
    the sums and counts; the sum and count of all covered pixels; the
    picture's mean; the mean of its uncovered pixels (the backdrop; the
    picture's mean when it has none). Sums in float64; what a key keeps
    per triangle is 16 bytes (a count, a float32 mean)."""
    ids = np.asarray(ids, np.float32)
    pic = np.asarray(picture, np.float64)[:, :, :3]
    pic = np.nan_to_num(pic, nan=0.0, posinf=1.0, neginf=0.0)
    n = int(np.asarray(mesh.tris).shape[0])
    cov = ids[:, :, 3] >= 0.0
    tri = np.round(ids[:, :, 3]).astype(np.int64)
    cov &= tri < n
    t = tri[cov]
    c = pic[cov]
    whole = pic.reshape(-1, 3).mean(axis=0) if pic.size else np.zeros(3)
    cnt = np.bincount(t, minlength=n).astype(np.float64)
    sums = np.stack([np.bincount(t, weights=c[:, ch], minlength=n)
                     for ch in range(3)], 1)
    mats = getattr(mesh, 'mat_index', None)
    mat = np.zeros(n, np.int64) if mats is None else \
        np.asarray(mats, np.int64).reshape(-1)[:n]
    nm = int(mat.max()) + 1 if mat.size else 1
    mcnt = np.bincount(mat[t], minlength=nm).astype(np.float64)
    msum = np.stack([np.bincount(mat[t], weights=c[:, ch], minlength=nm)
                     for ch in range(3)], 1)
    bg = ~(ids[:, :, 3] >= 0.0)
    back = pic[bg].mean(axis=0) if bg.any() else whole
    return {'cnt': cnt.astype(np.int32),
            'tmean': (sums / np.maximum(cnt, 1.0)[:, None]).astype(
                np.float32),
            'mat': mat, 'mcnt': mcnt, 'msum': msum,
            'ccnt': float(c.shape[0]), 'csum': c.sum(axis=0),
            'whole': whole, 'back': tuple(float(v) for v in back)}


def fallback_table(ids, picture, mesh, older=()):
    """The colour of a surface point no key saw, per triangle: the mean
    of the newest key's pixels its ids name; a triangle the newest key
    did not see, its mean in the newest older key that saw it; a
    triangle no key saw, its material's mean over every key's pixels of
    it; a material no key saw, the mean of every key's covered pixels
    (the picture's mean where no key shows a surface). `older` holds
    the older keys' fallback_stats, newest first. Returns ((side, side,
    4) float32 with alpha 1, side, backdrop, the newest key's stats) --
    `backdrop` the mean of the picture's uncovered pixels (the
    picture's mean when it has none).

    R255 (field): a triangle the newest key did not see took its
    material's mean in the newest key alone, a material it did not see
    the picture's mean, sky included -- though an older key held the
    triangle's own pixels."""
    st = fallback_stats(ids, picture, mesh)
    n = int(st['cnt'].shape[0])
    side = max(int(np.ceil(np.sqrt(max(n, 1)))), 1)
    mat = st['mat']
    nm = int(st['mcnt'].shape[0])
    mcnt = st['mcnt'].copy()
    msum = st['msum'].copy()
    ccnt, csum = st['ccnt'], st['csum'].copy()
    tmean = st['tmean'].astype(np.float64)
    seen = st['cnt'] > 0
    for o in older:
        if o is None or int(o['cnt'].shape[0]) != n:
            continue
        fill = ~seen & (o['cnt'] > 0)
        tmean[fill] = o['tmean'][fill]
        seen |= fill
        k = min(nm, int(o['mcnt'].shape[0]))
        mcnt[:k] += o['mcnt'][:k]
        msum[:k] += o['msum'][:k]
        ccnt += o['ccnt']
        csum += o['csum']
    frame = csum / ccnt if ccnt > 0.0 else st['whole']
    mmean = np.where(mcnt[:, None] > 0.0,
                     msum / np.maximum(mcnt, 1.0)[:, None], frame[None, :])
    tmean = np.where(seen[:, None], tmean, mmean[mat])
    out = np.zeros((side * side, 4), np.float32)
    out[:n, :3] = tmean
    out[:, 3] = 1.0
    return out.reshape(side, side, 4), side, st['back'], st


def plain_raster(settings, scene=None):
    """The raster facts of a frame no record was made of, where
    core/render derives them for its own raster: cull, the vertex snap,
    the pixel-centre shift, the z-buffer bits, and -- with the `scene` in
    hand -- the opaque subset (core/render._split_by_alpha, the call the
    raster's own `subset` comes from). Without a scene every triangle is
    drawn: a see-through surface's key pixels land on what is behind it.

    R255 (field): the viewport's unrecorded refines (a scene state whose
    refusal stands) arm a re-projector with these facts, and the key a
    recorded refine of the same scene state armed must be one structure
    and one triangle set with them, or the next rest could not extend it.
    The split clears core/render.LAST_SPLIT, which names the see-through
    materials in the exact road's refusal: it is put back."""
    from ..core import raster as RA
    from ..core import render as R
    st = settings
    subset = None
    mesh = getattr(scene, 'mesh', None)
    if mesh is not None:
        kept = dict(R.LAST_SPLIT)
        try:
            subset, _transparent = R._split_by_alpha(scene, mesh, st)
        finally:
            R.LAST_SPLIT.clear()
            R.LAST_SPLIT.update(kept)
    return {'cull': 'BACK' if bool(getattr(st, 'backface_cull', False))
            else 'NONE',
            'snap': float(R.snap_grid(st)),
            'shift': float(RA.pixel_shift_of(st)),
            'depth_bits': int(getattr(st, 'depth_precision', 24)),
            'subset': subset}


def structure(raster):
    """The session's key for verdicts on re-projectors of these raster
    facts: never equal to a kit's (`Kit.sig` is a draw list)."""
    return ('reproject', str(raster['cull']), float(raster['snap']),
            float(raster['shift']), int(raster['depth_bits']))


# ----------------------------------------------------------------- a key


class _Key:
    """One finished frame, ready to be looked up."""

    __slots__ = ('vp', 'eye', 'camera', 'ids', 'pic', 'par', 'atl', 'table',
                 'tside', 'back', 'atlas_side', 'stats')

    def __init__(self):
        self.vp = self.eye = self.camera = None
        self.ids = None               # the key's own ids target
        self.pic = self.par = self.atl = self.table = None   # textures
        self.tside = 1
        self.back = (0.0, 0.0, 0.0)
        self.atlas_side = 1
        self.stats = None             # fallback_stats of its picture

    def release(self):
        """The target returns by the road a frame without a readback
        needs (device.retire_target); the textures the key uploaded wait
        out the SCREEN clock (their last draw fed a frame the viewport
        blitted: device.bury_screen). The atlas is the shading road's
        cached texture: the cache owns it, the key drops its reference."""
        if self.ids is not None:
            try:
                device.retire_target(self.ids)
            except Exception:                                   # noqa: BLE001
                pass
        for tex in (self.pic, self.par, self.table):
            if tex is not None:
                device.bury_screen(tex)
        self.ids = self.pic = self.par = self.table = self.atl = None
        self.stats = None


# ---------------------------------------------------------- the re-projector


class Reprojector:
    """A moving view drawn from key frames; the Kit's interface.

    What the viewport and realtime.arm read of a kit, and what this one
    answers: usable(w, h), draw(camera, out, read_after, read_ids),
    release(); `dead` (None or why), `world` (the driver world it was
    made in), `width`, `height`, `steps` (the two passes of a moving
    frame, by name: never empty while it can draw), `skipped` (() --
    nothing is left out: the key's post effects are baked in),
    `frames`, `prep_ms`, `gpu_ms`, `slow`, `timeout`, `declined`, `at`,
    `scope`, `audits_left` (0: no audit -- every key is tried instead),
    `sig` (structure(raster)), `ntris`, `raster`, `settings`, `job`
    (None: no recorded frame), `why` (the exact road's refusal it
    stands in for), `keys` (newest first)."""

    reproject = True

    def __init__(self):
        self.world = device._STATE.get('world', 0)
        self.width = self.height = 0
        self.scene = None             # a shallow copy: its camera is ours
        self.settings = None
        self.job = None
        self.raster = None
        self.sig = None
        self.mkey = None
        self.skey = None
        self.box = None
        self.size = 1.0               # the scene's diagonal
        self.ntris = 0
        self.keys = []                # newest first
        self.ids = None               # this frame's ids target
        self.prog = None              # (shader, batch) of the ids pass
        self.passes = {}              # keys -> the pass's shader
        self.steps = ()
        self.skipped = ()
        self.why = ''
        self.audits_left = 0
        self.frames = 0
        self.prep_ms = 0.0
        self.gpu_ms = 0.0
        self.slow = 0
        self.timeout = False
        self.declined = False
        self.at = None
        self.scope = None
        self.dead = None

    # ---- lifetime

    def release(self):
        """Give back every GPU object this owns: its ids target and each
        key's (device.retire_target), each key's textures
        (device.bury_screen). Shaders and the batch are the device
        layer's caches."""
        for key in self.keys:
            key.release()
        self.keys = []
        if self.ids is not None:
            try:
                device.retire_target(self.ids)
            except Exception:                                   # noqa: BLE001
                pass
        self.ids = None
        self.steps = ()
        self.dead = self.dead or 'released'

    def usable(self, width, height):
        return bool(
            self.dead is None and self.steps and self.keys
            and (self.width, self.height) == (int(width), int(height))
            and device._STATE.get('world', 0) == self.world)

    # ---- the passes

    def _ids_pass(self, vp, target, flip=None):
        """The kit's ids pass (realtime.Kit._raster's statements) under
        `vp` into `target`."""
        ra = self.raster
        vp = np.asarray(vp, np.float32)
        front_cw, yflip = flip or RT._session()['flip'] or (False, 1.0)
        zq = RT.zq_steps(ra['depth_bits'])
        uni = {'hal_m0': tuple(float(v) for v in vp[0]),
               'hal_m1': tuple(float(v) for v in vp[1]),
               'hal_m2': tuple(float(v) for v in vp[2]),
               'hal_m3': tuple(float(v) for v in vp[3]),
               'hal_view': (float(self.width), float(self.height),
                            float(ra['snap']), float(ra['shift'])),
               'hal_yflip': float(yflip),
               'hal_zq': zq,
               'hal_zs': RT.depth_scale(self.box, vp, zq)}
        state = {'cull': str(ra['cull']), 'front_cw': bool(front_cw),
                 'clear': (0.0, 0.0, 0.0, -1.0)}
        shader, batch = self.prog
        device.draw_mesh(shader, batch, uni, {}, target, state)

    def _pass(self):
        n = len(self.keys)
        sh = self.passes.get(n)
        if sh is None:
            sh, err = device.compile_dynamic(NAME, source(n), spec(n))
            if sh is None:
                raise _Refuse(f'the driver refused the re-projection pass '
                              f'({err})')
            self.passes[n] = sh
        return sh

    def _binds(self, ids_tex):
        bind = {'hal_rp_ids': ids_tex, 'hal_rp_table': self.keys[0].table}
        for k, key in enumerate(self.keys):
            bind[f'hal_rp_pic_{k}'] = key.pic
            bind[f'hal_rp_kids_{k}'] = device.target_texture(key.ids)
            bind[f'hal_rp_atl_{k}'] = key.atl
            bind[f'hal_rp_par_{k}'] = key.par
        return bind

    # ---- the frame

    def draw(self, camera, out, read_after=None, read_ids=False):
        """One moving frame under `camera` (None: the newest key's) into
        `out`. Returns (True, info) or (False, why), as Kit.draw: 'final'
        holds the whole picture when `read_after` is not None or
        `read_ids` (the trial asks), 'ids' this frame's ids when
        `read_ids`; a moving frame reads one pixel and nothing else. One
        crossing to the main thread from a worker, none on it."""
        self.at = None
        self.timeout = False
        self.declined = False
        try:
            return device._main(
                'a re-projected frame',
                lambda: self._draw(camera, out, read_after, read_ids))
        except _Refuse as why:
            self.declined = self.at == 'prep'
            return False, str(why)
        except Exception as exc:                                # noqa: BLE001
            import traceback

            from . import marshal
            self.timeout = isinstance(exc, marshal.MarshalTimeout)
            return False, (f'{type(exc).__name__}: {exc}\n'
                           + traceback.format_exc())

    def _draw(self, camera, out, read_after, read_ids):
        import time

        from ..core import render as R
        t_all = time.perf_counter()
        timer = 0.0
        self.at = 'prep'
        if self.dead is not None:
            raise _Refuse(self.dead)
        if device._STATE.get('world', 0) != self.world:
            raise _Refuse('the driver was reset')
        if not self.keys:
            raise _Refuse('no key frame')
        if (int(out.width), int(out.height)) != (self.width, self.height):
            raise _Refuse(f'the target is {out.width} x {out.height}, the '
                          f'keys {self.width} x {self.height}')
        scene, st = self.scene, self.settings
        scene.camera = camera if camera is not None else self.keys[0].camera
        scene.settings = st
        _view, _proj, vp, eye = R.view_setup(scene, st, self.width,
                                             self.height)
        key0 = self.keys[0]
        uni = frame_uniforms(vp, eye, key0.back, self.raster, self.size,
                             key0.tside)
        shader = self._pass()
        reading = read_after is not None or read_ids
        info = {}
        t0 = time.perf_counter()
        self.at = 'mesh'
        self._ids_pass(vp, self.ids)
        ids_tex = device.target_texture(self.ids)
        if read_ids:
            info['ids'] = device.read_target(self.ids)
        timer += time.perf_counter() - t0
        self.at = 'pass'
        draws = [(shader, uni, self._binds(ids_tex), out, 'NONE', False,
                  None)]
        t0 = time.perf_counter()
        if reading:
            info['final'] = device.draw_many(draws, read=out)
        else:
            device.draw_many(draws, read=out, read_region=RT.SYNC_RECT)
        timer += time.perf_counter() - t0
        self.frames += 1
        self.prep_ms = max((time.perf_counter() - t_all - timer) * 1000.0,
                           0.0)
        self.gpu_ms = timer * 1000.0
        if not reading:
            self.slow = self.slow + 1 if (self.prep_ms + self.gpu_ms
                                          > RT.SLOW_FRAME_MS) else 0
        info['prep_ms'] = self.prep_ms
        info['gpu_ms'] = self.gpu_ms
        RT.LAST['frames'] = int(RT.LAST.get('frames', 0)) + 1
        RT.LAST['prep_ms'] = self.prep_ms
        RT.LAST['gpu_ms'] = self.gpu_ms
        return True, info


# ---------------------------------------------------------------- arming


def _cpu_ids(rp, vp):
    """The CPU's G-buffer of the key's view with the same raster facts,
    packed as the ids pass writes it (the orientation's reference)."""
    from ..core import raster as RA
    from . import gbuffer as GB
    mesh = rp.scene.mesh
    ra = rp.raster
    gb = RA.rasterize(np.asarray(mesh.verts, np.float32),
                      np.asarray(mesh.tris, np.int32),
                      np.asarray(vp, np.float32), rp.width, rp.height,
                      cull=str(ra['cull']), snap=float(ra['snap']),
                      depth_bits=int(ra['depth_bits']),
                      subset=ra.get('subset'),
                      opts=RA.RasterOpts(pixel_shift=float(ra['shift'])))
    return GB.pack_ids(gb)


def _orient(rp, vp, target):
    """realtime._calibrate's question for a frame with no record: under
    which (front_cw, yflip) is the hardware's ids pass the CPU's G-buffer
    at `vp`. Returns None when the session's orientation is known or
    found (and leaves the winning draw in `target`), else (kind, why) in
    _calibrate's kinds ('door', 'differs', 'view')."""
    sess = RT._session()
    if sess['flip'] is not None:
        return None
    cpu = _cpu_ids(rp, vp)
    cover = float(np.mean(cpu[:, :, 3] >= 0.0))
    if cover < RT.COVER_MIN:
        return 'view', (f'only {cover * 100.0:.0f}% of the frame shows '
                        'geometry, too little to try the hardware against; '
                        'a frame with more in view arms')
    best = None
    for cand in RT.FLIPS:
        try:
            rp._ids_pass(vp, target, flip=cand)
            hw = device.read_target(target)
        except Exception as exc:                                # noqa: BLE001
            from . import marshal
            if isinstance(exc, marshal.MarshalTimeout):
                raise
            return 'door', (f'the geometry pass failed ({type(exc).__name__}'
                            f': {exc})')
        # (field) by surface point at every pixel, within the frame's own
        # pixel width: the barycentric gap is reported and decides
        # nothing -- held to 0.02 it refused the first real scene on a
        # real driver, for its sliver triangles (realtime._ids_share)
        share, gap = RT._ids_share(hw, cpu, rp.scene.mesh, vp)
        if best is None or share < best[0]:
            best = (share, gap, cand)
        if share <= RT.IDS_SHARE:
            sess['flip'] = cand
            sess['misses'] = 0
            return None
    return 'differs', (f"the hardware G-buffer differs from the CPU's on "
                       f'{best[0] * 100.0:.1f}% of pixels (barycentric gap '
                       f'{best[1]:.3f})')


def _new(scene, settings, W, H, raster, mkey, skey):
    """A re-projector with no key: its programs, the batch, its target."""
    from ..core.mathx import extent
    from . import marshal
    from . import shade as GS
    rp = Reprojector()
    rp.width, rp.height = W, H
    rp.scene = copy.copy(scene)
    rp.settings = settings
    rp.raster = dict(raster)
    rp.sig = structure(raster)
    rp.mkey, rp.skey = mkey, skey
    mesh = scene.mesh
    rp.ntris = int(np.asarray(mesh.tris).shape[0])
    rp.box = RT._mesh_box(mesh)
    lo, hi = extent(np.asarray(mesh.verts))
    rp.size = max(float(np.linalg.norm(np.asarray(hi, np.float64)
                                       - np.asarray(lo, np.float64))), 1e-12)
    subset = raster.get('subset')

    def _batch_arrays():
        tris = np.asarray(mesh.tris, np.int32)
        if subset is not None:
            ids = np.asarray(subset, np.int64)
            tris = tris[ids]
        else:
            ids = np.arange(tris.shape[0], dtype=np.int64)
        n = int(tris.shape[0])
        pos = np.ascontiguousarray(
            np.asarray(mesh.verts, np.float32)[tris.reshape(-1)])
        tc = np.empty((n * 3, 2), np.float32)
        tc[:, 0] = np.repeat(ids, 3)
        tc[:, 1] = np.tile(np.array([0.0, 1.0, 2.0], np.float32), n)
        return {'pos': pos, 'hal_tc': tc}

    pname, vert, frag, mspec = RT.mesh_program(False, False)
    shader, err = device.compile_mesh(pname, vert, frag, mspec)
    if shader is None:
        RT._session()['dead'] = (f'the driver refused the geometry pass '
                                 f'({err})')
        raise _Refuse(RT._session()['dead'])
    try:
        # the kit's own key: a kit and a re-projector of one scene state
        # share one batch
        batch = device.mesh_batch(shader, ('rt', pname) + tuple(mkey)
                                  + (skey,), _batch_arrays)
    except marshal.MarshalTimeout:
        raise
    except Exception as exc:                                    # noqa: BLE001
        why = (f'the triangle batch of {rp.ntris} triangles could not be '
               f'built ({type(exc).__name__}: {exc})')
        RT._session()['heavy'][rp.sig] = (rp.ntris, why)
        raise _Refuse(why) from None
    rp.prog = (shader, batch)
    rp.steps = (pname, NAME)
    rp.ids = device.Target(W, H)
    return rp


def _add_key(rp, picture):
    """Make the newest key from the picture of the scene's own camera:
    returns (the key, not yet in rp.keys; its ids as read back) or
    raises."""
    from ..core import render as R
    from . import gbuffer as GB
    from . import shade as GS
    key = _Key()
    try:
        sc, st = rp.scene, rp.settings
        _v, _p, vp, eye = R.view_setup(sc, st, rp.width, rp.height)
        key.vp = np.asarray(vp, np.float32)
        key.eye = np.asarray(eye, np.float32)
        key.camera = copy.copy(sc.camera)
        key.ids = device.Target(rp.width, rp.height)
        res = _orient(rp, key.vp, key.ids)
        if res is not None:
            raise _Oriented(*res)
        try:
            rp._ids_pass(key.vp, key.ids)
            ids = device.read_target(key.ids)
        except Exception as exc:                                # noqa: BLE001
            from . import marshal
            if isinstance(exc, (marshal.MarshalTimeout, _Refuse)):
                raise
            raise _Oriented('door', f'the geometry pass failed '
                            f'({type(exc).__name__}: {exc})') from None
        mesh = sc.mesh
        older = [k.stats for k in rp.keys[:KEYS_MAX - 1]]
        table, tside, back, key.stats = fallback_table(ids, picture, mesh,
                                                       older)
        key.tside, key.back = tside, back
        holder = {}
        mkey = rp.mkey

        def build_attrs():
            arr, sd = GB.pack_attributes(mesh, respect_smooth=True)
            holder['side'] = sd
            return arr

        try:
            pic = np.ascontiguousarray(np.asarray(picture, np.float32))
            if pic.shape[2] == 3:
                pic = np.concatenate(
                    [pic, np.ones(pic.shape[:2] + (1,), np.float32)], 2)
            key.atl = device.upload_cached(('gb_attrs',) + tuple(mkey),
                                           build_attrs)
            key.atlas_side = int(holder.get('side') or key.atl.width)
            key.pic = device.upload(pic)
            key.table = device.upload(table)
            key.par = device.upload(pack_params(key.vp, key.eye,
                                                key.atlas_side, rp.width,
                                                rp.height))
        except Exception as exc:                                # noqa: BLE001
            from . import marshal
            if isinstance(exc, marshal.MarshalTimeout):
                raise
            raise _Uploads(f'uploading the key frame failed '
                           f'({type(exc).__name__}: {exc})') from None
        return key, ids
    except BaseException:
        key.release()
        raise


class _Oriented(Exception):
    """The orientation trial's answer: (kind, why)."""

    def __init__(self, kind, why):
        super().__init__(why)
        self.kind = kind
        self.why = why


class _Uploads(Exception):
    """A key's textures could not be made: a verdict on this frame size."""


def _compatible(prior, W, H, mkey, skey, sig):
    return (prior is not None and isinstance(prior, Reprojector)
            and prior.dead is None
            and prior.world == device._STATE.get('world', 0)
            and (prior.width, prior.height) == (W, H)
            and prior.mkey == mkey and prior.skey == skey
            and prior.sig == sig)


def arm_reprojector(scene, settings, picture, out, raster=None, prior=None,
                    why='', cpu_ids=None):
    """A re-projector whose newest key is `picture` -- the frame as shown,
    (H, W, 3|4) float, of `scene` under its own camera with `settings`.
    Returns (reprojector, None) or (None, reason).

    `raster` holds the frame's raster facts ('cull', 'snap', 'shift',
    'depth_bits', 'subset': realtime.Kit.raster's names); None derives
    them from the settings (plain_raster). `prior`: a re-projector of the
    same driver world, frame size, mesh and raster facts takes the new
    key and drops its oldest past KEYS_MAX, and is returned; any other is
    released. `why` is the exact road's reason, kept on the result. `out`
    is a target of the frame's size the trial draws into. `cpu_ids`, when
    the caller has it, is the G-buffer the picture was SHADED from (a
    recorded refine's packed ids: realtime.Kit.cpu_ids, the record's
    'ids' note): the key's hardware ids must show the same surface
    points (realtime._ids_share), or the picture is not of the scene's
    camera and nothing is armed (nobody's verdict: a pairing, not a
    structure).

    What the trial proves and what it does not: re-projected at its own
    camera through its own ids, a key returns its picture texel for
    texel WHATEVER the picture shows, so the trial holds the pass's own
    conventions (the key's rows against its ids target, the texel row of
    an uploaded picture against the texel row of an ids target, an ids
    target drawn under the wrong orientation) -- not that the picture is
    of the scene's camera. That pairing is the caller's, and `cpu_ids`
    checks it where a record exists.

    R255 (field). THE CALLER'S CONTRACT where no `cpu_ids` is given
    (realtime.arm_plain, a record without the ids note): `picture` is
    the frame of `scene` under `scene.camera` with `settings`, at the
    size the camera was set up for, in core/render's orientation (row 0
    the bottom, column 0 the left) -- the frame as the refine that made
    it parked it, not a copy flipped for display or saved as an image.
    Nothing here can tell otherwise: a picture of another camera, a
    mirrored one, an upside-down one each arms and passes the trial
    (share 0.0 on the demo scene at 80 x 60), and a moved view is drawn
    from the wrong pixels (within 0.05 of the standard road on 0.06 to
    0.53 of pixels after an orbit of 10 degrees, where the right picture
    gives 0.72). The viewport
    hands in the picture and the camera of one refine (preview.py
    _render -> _rt_arm). A check that could tell would be a CPU raster
    of the key's view per key -- the user's scene is 321,719 triangles
    and every rest makes a key -- so none is made.

    Every key is TRIED: re-projected at its own camera it must be its own
    picture on all but TRIAL_SHARE_RP of pixels, or the structure is
    refused for the session (remembered in realtime's session verdicts
    under structure(raster), which no kit's signature equals). A failed
    geometry door ends the real-time road for the session (the kit's
    rule); a busy main thread is nobody's verdict; uploads that fail are
    a verdict on this frame size. Runs on the worker under the pipeline
    lock, or on the main thread."""
    from . import marshal
    sess = RT._session()
    if sess['dead']:
        if prior is not None:
            prior.release()
        return None, sess['dead']
    made = []
    try:
        rp, reason = _arm(scene, settings, picture, out, raster, prior, why,
                          made, cpu_ids)
    except _Refuse as exc:
        rp, reason = None, str(exc)
    except marshal.MarshalTimeout as exc:
        rp, reason = None, f'the main thread was busy ({exc})'
    except Exception as exc:                                    # noqa: BLE001
        import traceback
        print('[Halcyon viewport] arming the re-projection raised:\n'
              + traceback.format_exc())
        rp, reason = None, f'{type(exc).__name__}: {exc}'
    if rp is None:
        for half in made:
            half.release()
        if prior is not None and prior not in made:
            prior.release()
    return rp, reason


def _arm(scene, settings, picture, out, raster, prior, why, made,
         cpu_ids=None):
    from . import shade as GS
    from ..core.mathx import content_digest
    sess = RT._session()
    pic = np.asarray(picture, np.float32)
    if pic.ndim != 3 or pic.shape[2] not in (3, 4):
        return None, f'the key picture is {pic.shape}, not (H, W, 3|4)'
    H, W = int(pic.shape[0]), int(pic.shape[1])
    if (int(out.width), int(out.height)) != (W, H):
        return None, (f'the trial target is {out.width} x {out.height}, the '
                      f'picture {W} x {H}')
    mesh = getattr(scene, 'mesh', None)
    if mesh is None or not int(np.asarray(mesh.tris).shape[0]):
        return None, 'the scene has no triangles to re-project onto'
    ra = dict(plain_raster(settings) if raster is None else raster)
    for k, v in plain_raster(settings).items():
        ra.setdefault(k, v)
    sig = structure(ra)
    refused = sess['refused'].get(sig)
    if refused:
        return None, refused
    slow = sess['slow'].get(sig)
    if slow is not None and W * H >= slow[0]:
        return None, slow[1]
    ntris = int(np.asarray(mesh.tris).shape[0])
    heavy = sess['heavy'].get(sig)
    if heavy is not None and ntris >= heavy[0]:
        return None, heavy[1]
    big = sess.setdefault('rp_uploads', {}).get(sig)
    if big is not None and W * H >= big[0]:
        return None, big[1]
    mkey = GS._mesh_key(mesh)
    subset = ra.get('subset')
    skey = 'all' if subset is None else (
        int(np.asarray(subset).size), content_digest(subset))
    if _compatible(prior, W, H, mkey, skey, sig):
        rp = prior
        rp.scene = copy.copy(scene)
        rp.settings = settings
    else:
        if prior is not None:
            prior.release()
        rp = _new(scene, settings, W, H, ra, mkey, skey)
        made.append(rp)
    rp.why = str(why or '')
    try:
        key, kids = _add_key(rp, pic)
    except _Oriented as res:
        if res.kind == 'door':
            sess['dead'] = res.why
            rp.scope = 'session'
        elif res.kind == 'differs':
            sess['refused'][sig] = res.why
            rp.scope = 'structure'
        else:
            rp.scope = 'view'
        if rp not in made:
            made.append(rp)
        return None, res.why
    except _Uploads as exc:
        sess['rp_uploads'][sig] = (W * H, str(exc))
        rp.scope = 'size'
        if rp not in made:
            made.append(rp)
        return None, str(exc)
    except BaseException:
        if rp not in made:
            made.append(rp)
        raise
    if cpu_ids is not None:
        share, _gap = RT._ids_share(kids, cpu_ids, mesh, key.vp)
        if share > RT.IDS_SHARE:
            key.release()
            rp.scope = 'view'
            if rp not in made:
                made.append(rp)
            return None, (f'the key picture is not of the scene\'s camera '
                          f'(its own G-buffer and the hardware\'s differ on '
                          f'{share * 100.0:.1f}% of pixels)')
    rp.keys.insert(0, key)
    while len(rp.keys) > KEYS_MAX:
        rp.keys.pop().release()
    # ---- the trial: the newest key at its own camera is its own picture
    ok, info = rp.draw(None, out, read_after=0)
    if not ok:
        line = str(info).splitlines()[0]
        if rp not in made:
            made.append(rp)
        if rp.timeout:
            rp.scope = 'view'
            return None, f'the main thread was busy ({line})'
        if rp.at == 'mesh':
            sess['dead'] = f'the geometry pass failed ({line})'
            rp.scope = 'session'
            return None, sess['dead']
        rp.scope = 'structure'
        why_t = f'the re-projection could not be drawn ({line})'
        sess['refused'][sig] = why_t
        return None, why_t
    share = RT._differ_share(info['final'][:, :, :3],
                             np.nan_to_num(pic[:, :, :3], nan=0.0,
                                           posinf=1.0, neginf=0.0))
    rp.trial_share = share
    if share > TRIAL_SHARE_RP:
        why_t = (f'a key frame re-projected at its own camera differs from '
                 f'its own picture on {share * 100.0:.1f}% of pixels')
        sess['refused'][sig] = why_t
        rp.scope = 'structure'
        if rp not in made:
            made.append(rp)
        return None, why_t
    rp.frames = 0
    rp.slow = 0
    return rp, None
