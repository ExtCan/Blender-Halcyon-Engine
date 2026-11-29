"""GLSL for a SIZED lamp's shadow-map term: core/softmap.py, statement for
statement.

The CPU lookup (its module docstring is the algorithm) is emitted here: the
tap tables are the float32 constants `softmap.search_table` /
`filter_table` hand BOTH roads, the lattice stride is a comparison ladder,
and the operations are written in the CPU's own order so a tap lands on the
same texel on either device.

What a fragment pays (F filter taps, B + 1 search taps; 16 and 13 at the
default Samples 4), in texel fetches of the depth pack:

    lit: nothing nearer within reach    k   (the reach pyramid: 1 to
                                            SEARCH_STEPS, 2 to 3 mostly)
    lit: a level receiver, nothing
         above it within reach          k + 1 (the pyramid's heights)
    lit or umbra by the search          k + (B + 1)               = 16
    decided by the probe                k + 2 (B + 1)             = 29
    penumbra, one lattice               k + 2 (B + 1) + 4 F       = 93
    penumbra, two lattices cross-faded  k + 2 (B + 1) + 8 F       = 157
    (the sums at k = 3; a strip lamp's footprint can cross-fade a
    second pair of lattices, finer across its short side: 16 F at most)

The stages are real branches, so only penumbra fragments run the filter
and a fragment the pyramid shows no nearer depth within reach of runs no
search at all; the simulator evaluates both sides of a branch and
selects, which gives the same value. The pyramid is rows of the depth
pack under the lamp's own cells (`softmap.pyr_layout`; gpu/shade's
`_shadow_meta` builds them, `_shadow_pack` stacks them). A lamp of size
0 under the user's Softness comes here too (`softmap.zero_shape`): its
footprint has no lamp term, the probe would read the search's own taps,
and is skipped (amax > 0).

WHAT IS A LITERAL AND WHAT IS A TEXEL. With `mb` -- the lamp's first tail
texel in hal_lights (`material.light_tail_layout`, `material.map_texels`)
-- every VALUE is fetched: the light-space rows, the origin, the clip
planes, Bias, Softness, Density, the lamp's size (k R, k tan, an Area's
half-axes per face), the map's axes and the radius cap; the nearest
depths that bound the search are texels of the pack itself (the reach
pyramid). A moved lamp, a dragged size or Softness and a moved caster then
re-upload texels and leave this text alone. What stays in the text is
structure: the map's size and atlas cells, the projection, the face count,
the tap count and the unit tap pattern. Without `mb` the same float32
values are printed as literals (a direct call, or the plan's literal road).

THE TEXT'S SIZE IS WHAT A DRIVER COMPILES. A GLSL compiler inlines every
call, so a block of text per tap is a copy of everything the tap calls: the
first form of this emitter unrolled the search and the filter tap by tap,
named a cube's six faces in an `if` ladder inside the texel lookup and
called the search twice and the filter four times, and one sized Point lamp
at Samples 4 put 5,800 texel fetches in each material pass (175,000 for
eight lamps at Samples 16; a driver took tens of seconds and gigabytes for
one pass, or never finished). Four rules keep it small, and none of them
moves a bit (the statements per tap, their order and every sum are what the
unrolled text had):

  * a TAP is a trip of a counted loop over a constant table, a FACE is an
    index computed from the face (its rows are consecutive texels of the
    lamp's tail, or the literal road's constant tables);
  * the search, the filter and the pyramid query have ONE call site each:
    the search and the probe are two rounds of one loop, the lattices that
    cross-fade four trips of another, so a pass holds two copies of the
    texel lookup per lamp where it held 282;
  * on the texel road a loop starts at a zero read from the lamp's texels
    (`zk`), so a compiler that writes out loops of a known trip count
    does not (measured on Mesa's OpenGL and Vulkan software drivers; a
    hardware vendor's compiler has not seen this text);
  * on the texel road the functions take the lamp's tail offset and its
    rows of the pack as ARGUMENTS, so lamps of one structure share one set
    (`shared_sets`): the second to eighth like lamp is a three-line
    function.

docs-dev/r254/shader-size.md has the measurements (the text, glslang, a
driver's compile and the first draw, before and after) and what each fold
of call sites was worth.
"""

import numpy as np

from ..core import softmap as SM


def _lit(x):
    """A float literal holding exactly the float32 the CPU computes with."""
    from .material import _f
    return _f(float(np.float32(x)))


def _vec3(v):
    return 'vec3({}, {}, {})'.format(*(_lit(c) for c in tuple(v)[:3]))


def _lookup(tag, meta, tx):
    """The lines of one sized lookup -- its constant tables, its helper
    functions and the lookup itself -- with every name suffixed `tag`.

    On the texel road (`tx`) the lookup is `hal_sm_vis{tag}(P, N, L, mb,
    voff)`: `mb` is the lamp's first tail texel and `voff` the first row
    of its band of the depth pack, both ARGUMENTS, so the text holds
    structure alone and any lamp of the same structure can call it. On
    the literal road it is `hal_shadow_vis{tag}(P, N, L)` with the
    lamp's float32 values printed in."""
    from .material import MAP_FACE, MAP_HEAD, _f, _v3, _v4

    i = tag
    sp = meta['soft']
    shape = sp['shape']
    axes = sp['axes']
    faces = meta['faces']
    size = int(meta['size'])
    near, far, persp = meta['near'], meta['far'], bool(meta['persp'])
    grid_w = meta['grid'][0]
    bias = float(meta['bias'])
    density = float(meta['density'])
    origin = meta['origin']
    soft = max(float(meta['softness']), 0.0)
    ext = float(meta['extent'])
    cube = len(faces) > 1
    rect = shape['kind'] == 'RECT'
    F, B = SM.tap_counts(int(meta.get('samples', 1)))
    tab_s = SM.search_table(F, B, soft)
    tab_f = SM.filter_table(F, soft)
    nt, fn = _lit(len(tab_s)), _lit(len(tab_f))
    sq = np.float32(soft) * np.float32(soft)
    k = np.float32(size / (2.0 * ext))
    sz, sz1 = _lit(size), _lit(size - 1)
    fetch = 'texelFetch(hal_shadowpack, ivec2(int({}), int({})), 0).r'
    # the reach pyramid: one block per face, on the faces' own grid
    # under the lamp's depth cells
    lay = SM.pyr_layout(size)
    band = size * int(meta['grid'][1])
    gw = _f(float(grid_w))

    def face_cell(g, nm):
        # a cube face's column and row on the lamp's grid of cells, in
        # floats: whole numbers, exact, and the row is taken at the half
        # so no rounding of the divide can move it
        return [f'float {nm}f = float({g});',
                f'float {nm}r = floor(({nm}f + 0.5) / {gw});',
                f'float {nm}c = {nm}f - {nm}r * {gw};']

    # THE CONSTANT TABLES, ahead of the functions: a table indexed by the
    # face or by a loop's counter is one copy of what reads it
    C = []
    if cube and not tx:
        # the literal road's per-face values (on the texel road they are
        # the lamp's tail texels, fetched at a computed index)
        nf = len(faces)
        C.append(f'const vec4 hal_sm_rw{i}[{4 * nf}] = vec4[{4 * nf}]('
                 + ', '.join(_v4(np.asarray(faces[fi]['vp'], np.float32)[r])
                             for fi in range(nf) for r in range(4)) + ');')
        C.append(f'const vec3 hal_sm_ax{i}[{3 * nf}] = vec3[{3 * nf}]('
                 + ', '.join(_vec3(axes[fi][a])
                             for fi in range(nf) for a in range(3)) + ');')
        if rect:
            C.append(f'const vec3 hal_sm_re{i}[{2 * nf}] = vec3[{2 * nf}]('
                     + ', '.join(_vec3(SM.rect_axes(shape, axes[fi])[a])
                                 for fi in range(nf) for a in range(2))
                     + ');')
    # the search and the filter taps: the unit pattern alone on the texel
    # road (the pad and the Softness multiply in the shader, a statement
    # per tap as before), with the float32 products `search_table` /
    # `filter_table` take beside it on the literal road
    for nm, tab in (('ts', tab_s), ('tf', tab_f)):
        if tx:
            C.append(f'const vec2 hal_sm_{nm}{i}[{len(tab)}] = '
                     f'vec2[{len(tab)}](' + ', '.join(
                         f'vec2({_lit(a)}, {_lit(b)})'
                         for a, b, _pa, _pb in tab) + ');')
        else:
            C.append(f'const vec4 hal_sm_{nm}{i}[{len(tab)}] = '
                     f'vec4[{len(tab)}](' + ', '.join(
                         f'vec4({_lit(a)}, {_lit(b)}, {_lit(pa)}, {_lit(pb)})'
                         for a, b, pa, pb in tab) + ');')

    if tx:
        # the header texels (`material.map_texels`), fetched once
        head = ['    vec4 hal_m0 = hal_ltex(mb);',
                '    vec4 hal_m1 = hal_ltex(mb + 1);',
                '    vec4 hal_m2 = hal_ltex(mb + 2);',
                '    vec4 hal_m3 = hal_ltex(mb + 3);',
                # (the loops' first trip: 0, see z0 below)
                '    int zk = (hal_m3.x < 0.0) ? 1 : 0;']
        x_bias, x_origin = 'hal_m0.w', 'hal_m0.xyz'
        x_near, x_ext, x_texel = 'hal_m1.x', 'hal_m1.y', 'hal_m1.y'
        x_fpn, x_fmn, x_tnf = 'hal_m1.z', 'hal_m1.w', 'hal_m2.x'
        x_sv, x_dens = 'hal_m2.z', 'hal_m2.w'
        K, x_kr, x_cap = 'hal_m3.y', 'hal_m3.z', 'hal_m3.w'
        x_extl = 'hal_m1.y'
        x_voff = 'voff'

        def x_row(fi, r):
            return f'hal_ltex(mb + {MAP_HEAD + fi * MAP_FACE + r})'

        def x_axis(fi, a):
            return f'hal_ltex(mb + {MAP_HEAD + fi * MAP_FACE + 4 + a}).xyz'

        def x_rect(fi, a):
            return f'hal_ltex(mb + {MAP_HEAD + fi * MAP_FACE + 7 + a}).xyz'
    else:
        head = []
        x_bias, x_origin = _f(bias), _v3(origin)
        x_near, x_ext = _f(near), _f(ext)
        x_texel = _f(2.0 * ext / size)
        x_fpn, x_fmn, x_tnf = (_f(far + near), _f(far - near),
                               _f(2.0 * near * far))
        x_sv, x_dens = _lit(soft), _f(density)
        K = _lit(k)
        if shape['kind'] == 'SPHERE':
            x_kr = _lit(np.float32(float(k) * float(shape['R'])))
        elif shape['kind'] == 'SUN':
            x_kr = _lit(np.float32(float(k) * float(shape['tan'])))
        else:
            x_kr = '0.0'
        x_cap = _lit(SM.cap_texels(size, ext, persp))
        x_extl = _lit(ext)
        x_voff = _f(float(int(meta.get('voff', 0))))

        def x_row(fi, r):
            return _v4(np.asarray(faces[fi]['vp'], np.float32)[r])

        def x_axis(fi, a):
            return _vec3(axes[fi][a])

        def x_rect(fi, a):
            return _vec3(SM.rect_axes(shape, axes[fi])[a])

    # WHERE THE LOOPS START. On the texel road every counted loop of the
    # lookup starts at `zk`, an int that is 0 at run time and that no
    # compiler can know to be: 1 where the search pad is negative, and
    # the pad is the Softness plus SEARCH_PAD, never below 2. (A compare,
    # not a conversion of the texel: whatever a texel could ever hold,
    # the first trip is 0 or 1 and every loop is bounded.) A compiler
    # that sees a constant trip count may write the loop out trip by
    # trip, which is the text this emitter no longer writes (four
    # lattices of 64 taps of four texels are 1,024 copies of the texel
    # lookup again); a loop whose first trip it cannot know stays a
    # loop. Measured on the one driver at hand (Mesa llvmpipe, which
    # unrolls in part): compile and link of a pass 16 to 25 % shorter,
    # the cold first draw 30 % shorter, warm frames the same. The
    # literal road has no texel to read and keeps the constant 0
    z0, z1 = ('zk', '1 + zk') if tx else ('0', '1')

    if persp:
        def plane(du, dv):
            return f'(1.0 / max(dr + gu * ({du}) + gv * ({dv}), dr))'
    else:
        def plane(du, dv):
            return f'min(dr + gu * ({du}) + gv * ({dv}), dr)'

    ctx = 'float u, float v, float dr, float gu, float gv, float sl, ' \
          'float cellx, float celly'
    cta = 'u, v, dr, gu, gv, sl, cellx, celly'
    # (no `uniform sampler2D hal_shadowpack;` here: gpu/material.assemble_frame
    # declares the one atlas sampler ONCE per pass, ahead of every mapped
    # lamp's function -- SHADOWPACK_DECL. A copy opening each sized lamp's
    # text made the raw pass declare it two or three times, the
    # redefinition a strict front-end refuses)
    L = list(C)
    if cube:
        # a depth texel of this face, continued past its edge onto the
        # neighbouring faces (`_CubeFetch`)
        ctx += ', vec3 sax, vec3 uax, vec3 fax'
        cta += ', sax, uax, fax'
        if tx:
            ctx += ', int mb, float voff, int zk'
            cta += ', mb, voff, zk'
        inv = _lit(np.float32(2.0 / size))
        L += [f'float hal_sm_occ{i}(float xi, float yi, float cellx, '
              'float celly, vec3 sax, vec3 uax, vec3 fax'
              + (', int mb, float voff)' if tx else ')'),
              '{',
              '    float occ = 0.0;',
              f'    if (xi >= 0.0 && xi <= {sz1} && yi >= 0.0 && '
              f'yi <= {sz1}) {{',
              '        occ = ' + fetch.format('cellx + xi', 'celly + yi')
              + ';',
              '    } else {',
              f'        vec3 d = sax * ((xi + 0.5) * {inv} - 1.0) + '
              f'uax * ((yi + 0.5) * {inv} - 1.0) + fax;',
              '        vec3 a = abs(d);',
              '        int g = 0;',
              '        if (a.x >= a.y && a.x >= a.z) '
              '{ g = d.x >= 0.0 ? 0 : 1; }',
              '        else if (a.y >= a.z) { g = d.y >= 0.0 ? 2 : 3; }',
              '        else { g = d.z >= 0.0 ? 4 : 5; }']
        # the neighbouring face's three axes and its cell, INDEXED by the
        # face: the values a six-way `if (g == k)` ladder named (eighteen
        # fetch sites on the texel road, in every copy of this function)
        if tx:
            L += [f'        int gb = mb + {MAP_HEAD + 4} + g * {MAP_FACE};',
                  '        vec3 sg = hal_ltex(gb).xyz;',
                  '        vec3 ug = hal_ltex(gb + 1).xyz;',
                  '        vec3 fg = hal_ltex(gb + 2).xyz;']
        else:
            L += [f'        vec3 sg = hal_sm_ax{i}[g * 3];',
                  f'        vec3 ug = hal_sm_ax{i}[g * 3 + 1];',
                  f'        vec3 fg = hal_sm_ax{i}[g * 3 + 2];']
        L += ['        ' + s for s in face_cell('g', 'g')] + \
            [f'        float gx = gc * {_f(size)};',
             f'        float gy = gr * {_f(size)} + {x_voff};']
        L += ['        float md = d.x * fg.x + d.y * fg.y + d.z * fg.z;',
              '        float ds = d.x * sg.x + d.y * sg.y + d.z * sg.z;',
              '        float du = d.x * ug.x + d.y * ug.y + d.z * ug.z;',
              f'        float xg = clamp(floor((ds / md * 0.5 + 0.5) * '
              f'{sz}), 0.0, {sz1});',
              f'        float yg = clamp(floor((du / md * 0.5 + 0.5) * '
              f'{sz}), 0.0, {sz1});',
              '        occ = ' + fetch.format('gx + xg', 'gy + yg')
              + ' / md;',
              '    }',
              '    return occ;',
              '}']

        def texel(x, y):
            return [f'    float xi = {x};',
                    f'    float yi = {y};',
                    f'    float occ = hal_sm_occ{i}(xi, yi, cellx, celly, '
                    'sax, uax, fax' + (', mb, voff);' if tx else ');')]
    else:
        if tx:
            ctx += ', int mb, int zk'
            cta += ', mb, zk'

        def texel(x, y):
            return [f'    float xi = clamp({x}, 0.0, {sz1});',
                    f'    float yi = clamp({y}, 0.0, {sz1});',
                    '    float occ = '
                    + fetch.format('cellx + xi', 'celly + yi') + ';']

    # one cell of the reach pyramid, at the level whose tile is the
    # first at least r wide (`softmap._reach_min`; a tile's width is a
    # power of two, so the division is exact on both roads). (pbx, pby)
    # is where its part of the face's block starts: the nearest depths,
    # or the heights beside them
    t0, n0, ox0, oy0 = lay['levels'][0]
    L += [f'float hal_sm_cell{i}(float u, float v, float r, float pbx, '
          'float pby)',
          '{',
          f'    float T = {_f(float(t0))}; float ox = {_f(float(ox0))}; '
          f'float oy = {_f(float(oy0))}; float n1 = {_f(float(n0 - 1))};']
    for (tp_, _np, _ox, _oy), (t1, n1_, ox1, oy1) in zip(
            lay['levels'], lay['levels'][1:]):
        L.append(f'    if (r > {_f(float(tp_))}) {{ T = {_f(float(t1))}; '
                 f'ox = {_f(float(ox1))}; oy = {_f(float(oy1))}; '
                 f'n1 = {_f(float(n1_ - 1))}; }}')
    L += ['    float x = clamp(floor((u + 1.0) / T), 0.0, n1);',
          '    float y = clamp(floor((v + 1.0) / T), 0.0, n1);',
          '    return ' + fetch.format('pbx + ox + x', 'pby + oy + y')
          + ';',
          '}']
    # the nearest depth within r texels of (u, v)
    L += [f'float hal_sm_near{i}(float u, float v, float r, float pbx, '
          'float pby' + (', float dlow)' if cube else ')'),
          '{',
          f'    float q = hal_sm_cell{i}(u, v, r, pbx, pby);']
    if cube:
        # the whole cube's nearest depth bounds a tap too, divided by
        # no more than the tap's distance from the face's centre in
        # half-faces (`softmap._face`)
        half = _lit(np.float32(size * 0.5))
        L += [f'    float fo = max(abs(u - {half}) + r, '
              f'abs(v - {half}) + r) / {half};',
              '    q = max(q, dlow / max(fo, 1.0));']
    L += ['    return q;', '}']
    # one search / probe tap: (blocked, blocked * depth)
    L += [f'vec2 hal_sm_blk{i}(float ox, float oy, {ctx})', '{'] + \
        texel('floor(u + ox)', 'floor(v + oy)') + \
        [f'    float pd = {plane("xi + 0.5 - u", "yi + 0.5 - v")};',
         '    float b = (occ < pd - sl) ? 1.0 : 0.0;',
         '    return vec2(b, b * occ);',
         '}']
    # one filter tap on the lattice of strides (sx, sy) -- one stride
    # for a round footprint, a finer one across a strip's short side:
    # four plane-biased compares, bilinear
    L += [f'float hal_sm_tap{i}(float px, float py, float sx, float sy, '
          f'{ctx})',
          '{',
          '    float gx0 = px / sx - 0.5;',
          '    float gy0 = py / sy - 0.5;',
          '    float x0 = floor(gx0);',
          '    float y0 = floor(gy0);',
          '    float fx = gx0 - x0;',
          '    float fy = gy0 - y0;',
          '    float hx = floor(sx * 0.5);',
          '    float hy = floor(sy * 0.5);',
          '    float acc = 0.0;']
    # the four texels, row by row: two trips of two (one copy of the
    # texel lookup), the weights and the order of the sum as they were
    # written out -- (1 - fx)(1 - fy), fx (1 - fy), (1 - fx) fy, fx fy
    L += [f'    for (int jy = {z0}; jy < 2; jy++) {{',
          '    float dy = float(jy);',
          '    float wy = (jy == 0) ? (1.0 - fy) : fy;',
          f'    for (int jx = {z0}; jx < 2; jx++) {{',
          '    float dx = float(jx);',
          '    float wx = (jx == 0) ? (1.0 - fx) : fx;'] + \
        texel('(x0 + dx) * sx + hx', '(y0 + dy) * sy + hy') + \
        [f'    float pd = {plane("xi + 0.5 - u", "yi + 0.5 - v")};',
         '    acc += (wx * wy) * ((pd - sl <= occ) ? 1.0 : 0.0);',
         '    }',
         '    }',
         '    return acc;', '}']

    grow = _lit(SM.search_grow(F))
    lamp = 'float Ax, float Ay, float Bx, float By'
    # the search pattern at one footprint t: (blocked taps, the sum of
    # their depths). The taps are ONE counted loop over the constant
    # table -- the same taps in the same order, the same statements per
    # tap, the same sum
    L += [f'vec2 hal_sm_find{i}(float t, {lamp}, {ctx})',
          '{',
          f'    float tg = t * {grow};',
          '    float nb = 0.0; float ds = 0.0;']
    if tx:
        # the pad (Softness + SEARCH_PAD) is a texel: each tap's share
        # is the float32 product `search_table` takes, in a statement
        # of its own ahead of the add
        L += ['    float pad = hal_ltex(mb + 3).x;',
              f'    for (int k = {z0}; k < {len(tab_s)}; k++) {{',
              f'    float ta = hal_sm_ts{i}[k].x;',
              f'    float tb = hal_sm_ts{i}[k].y;',
              '    float pa = pad * ta;',
              '    float pb = pad * tb;']
    else:
        L += [f'    for (int k = {z0}; k < {len(tab_s)}; k++) {{',
              f'    float ta = hal_sm_ts{i}[k].x;',
              f'    float tb = hal_sm_ts{i}[k].y;',
              f'    float pa = hal_sm_ts{i}[k].z;',
              f'    float pb = hal_sm_ts{i}[k].w;']
    L += [f'    vec2 r = hal_sm_blk{i}('
          'tg * (ta * Ax + tb * Bx) + pa, '
          'tg * (ta * Ay + tb * By) + pb, '
          f'{cta});',
          '    nb += r.x; ds += r.y;',
          '    }',
          '    return vec2(nb, ds);', '}']
    # the F filter taps on one lattice
    L += [f'float hal_sm_flt{i}(float tf, float fq, float sx, float sy, '
          f'{lamp}, {ctx})',
          '{',
          '    float acc = 0.0;']
    if tx:
        # the Softness is a texel: each tap's share is `filter_table`'s
        # float32 product
        L += ['    float sv = hal_ltex(mb + 2).z;',
              f'    for (int k = {z0}; k < {len(tab_f)}; k++) {{',
              f'    float ta = hal_sm_tf{i}[k].x;',
              f'    float tb = hal_sm_tf{i}[k].y;',
              '    float sa = sv * ta;',
              '    float sb = sv * tb;']
    else:
        L += [f'    for (int k = {z0}; k < {len(tab_f)}; k++) {{',
              f'    float ta = hal_sm_tf{i}[k].x;',
              f'    float tb = hal_sm_tf{i}[k].y;',
              f'    float sa = hal_sm_tf{i}[k].z;',
              f'    float sb = hal_sm_tf{i}[k].w;']
    L += ['    float px = u + fq * (tf * (ta * Ax + tb * Bx) + sa);',
          '    float py = v + fq * (tf * (ta * Ay + tb * By) + sb);',
          f'    acc += hal_sm_tap{i}(px, py, sx, sy, {cta});',
          '    }',
          '    return acc;', '}']

    if tx:
        L += [f'float hal_sm_vis{i}(vec3 P, vec3 N, vec3 L, int mb, '
              'float voff)', '{']
    else:
        L += [f'float hal_shadow_vis{i}(vec3 P, vec3 N, vec3 L)', '{']
    L += head + [
          '    float ndl = clamp(dot(N, L), 0.0, 1.0);',
          f'    float sl = {x_bias} * (1.0 + 2.0 * (1.0 - ndl));',
          f'    float pdist = length(P - {x_origin});']
    if persp:
        L.append(f'    float texel = 2.0 * {x_ext} * '
                 f'max(pdist, {x_near}) / {_f(size)};')
    else:
        L.append(f'    float texel = {x_texel};')
    if meta.get('midpoint'):
        L.append('    float off_amt = 0.0;')
    else:
        # the normal offset, scaled down where the receiver plane serves
        # the compare exactly and whole only towards grazing light
        # (`softmap.offset_scale`); no blur factor, whatever the kernel
        L.append('    float off_amt = texel * (1.5 + 2.5 * '
                 'sqrt(max(1.0 - ndl * ndl, 0.0))) * '
                 f'({_lit(SM.OFFSET_BASE)} + {_lit(1.0 - SM.OFFSET_BASE)} * '
                 f'clamp(({_lit(SM.GRAZE_HI)} - ndl) / '
                 f'{_lit(SM.GRAZE_HI - SM.NDL_MIN)}, 0.0, 1.0));')
    # the first row of the lamp's reach pyramid in the pack: under its
    # depth cells (whole numbers in floats, exact)
    L += ['    vec4 ph = vec4(P + N * off_amt, 1.0);',
          f'    float pyr = {x_voff} + {_f(float(band))};']

    if cube:
        L += ['    vec3 dvec = ph.xyz - ' + x_origin + ';',
              '    vec3 avec = abs(dvec);',
              '    int face = 0;',
              '    if (avec.x >= avec.y && avec.x >= avec.z) '
              '{ face = dvec.x >= 0.0 ? 0 : 1; }',
              '    else if (avec.y >= avec.z) '
              '{ face = dvec.y >= 0.0 ? 2 : 3; }',
              '    else { face = dvec.z >= 0.0 ? 4 : 5; }']
        # the face's rows, axes and cells, INDEXED by the face (a block
        # per face was six copies of every fetch): its texels of the
        # lamp's tail at a computed index, or the literal road's tables
        if tx:
            L.append(f'    int fb = mb + {MAP_HEAD} + face * {MAP_FACE};')
            row = ['hal_ltex(fb)'] + [f'hal_ltex(fb + {r})'
                                      for r in range(1, 9)]
            ax_at = [f'{row[4 + a]}.xyz' for a in range(3)]
            re_at = [f'{row[7 + a]}.xyz' for a in range(2)]
        else:
            row = [f'hal_sm_rw{i}[face * 4 + {r}]' for r in range(4)]
            ax_at = [f'hal_sm_ax{i}[face * 3 + {a}]' for a in range(3)]
            re_at = [f'hal_sm_re{i}[face * 2 + {a}]' for a in range(2)]
        L += [f'    float clipx = dot(ph, {row[0]});',
              f'    float clipy = dot(ph, {row[1]});',
              f'    float clipz = dot(ph, {row[2]});',
              f'    float clipw = dot(ph, {row[3]});'] + \
            ['    ' + s for s in face_cell('face', 'fc')] + \
            [f'    float cellx = fcc * {_f(size)};',
             f'    float celly = fcr * {_f(size)} + {x_voff};',
             f'    float pbx = fcc * {_f(float(lay["w"]))};',
             f'    float pby = fcr * {_f(float(lay["h"]))} + pyr;',
             f'    vec3 sax = {ax_at[0]};',
             f'    vec3 uax = {ax_at[1]};',
             f'    vec3 fax = {ax_at[2]};']
        if rect:
            L += [f'    vec3 e1 = {re_at[0]};', f'    vec3 e2 = {re_at[1]};']
    else:
        L += [f'    float clipx = dot(ph, {x_row(0, 0)});',
              f'    float clipy = dot(ph, {x_row(0, 1)});',
              f'    float clipz = dot(ph, {x_row(0, 2)});',
              f'    float clipw = dot(ph, {x_row(0, 3)});',
              f'    float cellx = 0.0; float celly = {x_voff};',
              '    float pbx = 0.0; float pby = pyr;',
              f'    vec3 sax = {x_axis(0, 0)};',
              f'    vec3 uax = {x_axis(0, 1)};']
        if rect:
            L += [f'    vec3 e1 = {x_rect(0, 0)};',
                  f'    vec3 e2 = {x_rect(0, 1)};']
    eps = 1e-6
    L += [f'    float w = abs(clipw) < {_f(eps)} ? {_f(eps)} : clipw;',
          '    float nx = clipx / w;',
          '    float ny = clipy / w;',
          '    float nz = clipz / w;',
          '    bool inside = abs(nx) <= 1.0 && abs(ny) <= 1.0 && nz <= 1.0'
          + (' && clipw > 0.0;' if persp else ';'),
          '    float zc = clamp(nz, -1.0, 1.0);']
    if persp:
        L += [f'    float den = ({x_fpn}) - zc * {x_fmn};',
              f'    den = abs(den) < {_f(eps)} ? {_f(eps)} : den;',
              f'    float sdist = {x_tnf} / den;']
    else:
        L.append(f'    float sdist = (zc * 0.5 + 0.5) * {x_fmn}'
                 f' + {x_near};')
    L += [f'    float u = (nx * 0.5 + 0.5) * {_f(size)};',
          f'    float v = (ny * 0.5 + 0.5) * {_f(size)};',
          '    float lit = 1.0;',
          '    if (inside) {',
          f'    float nd = max(ndl, {_lit(SM.NDL_MIN)});',
          '    float ns = N.x * sax.x + N.y * sax.y + N.z * sax.z;',
          '    float nu = N.x * uax.x + N.y * uax.y + N.z * uax.z;']
    if persp:
        L += [f'    vec3 rel = ph.xyz - {x_origin};',
              '    float deu = sqrt(rel.x * rel.x + rel.y * rel.y + '
              'rel.z * rel.z);',
              '    float cpl = -(deu * nd);',
              f'    float gu = ns / (cpl * {K});',
              f'    float gv = nu / (cpl * {K});',
              f'    float x = nx * {x_extl};',
              f'    float y = ny * {x_extl};',
              '    float dr = 1.0 / max(sdist, 1e-9);']
        if rect:
            L += [f'    float Ax = {K} * (e1.x - x * e1.z);',
                  f'    float Ay = {K} * (e1.y - y * e1.z);',
                  f'    float Bx = {K} * (e2.x - x * e2.z);',
                  f'    float By = {K} * (e2.y - y * e2.z);']
        else:
            L += ['    float s1 = 1.0 + sqrt(1.0 + x * x + y * y);',
                  f'    float Ax = {x_kr} * (1.0 + x * x / s1);',
                  f'    float Ay = {x_kr} * (x * y / s1);',
                  '    float Bx = Ay;',
                  f'    float By = {x_kr} * (1.0 + y * y / s1);']
    else:
        L += [f'    float gu = ns / (nd * {K});',
              f'    float gv = nu / (nd * {K});',
              '    float dr = sdist;',
              f'    float Ax = {x_kr}; float Ay = 0.0;',
              f'    float Bx = 0.0; float By = {x_kr};']
    L += ['    float amax = max(sqrt(Ax * Ax + Ay * Ay), '
          'sqrt(Bx * Bx + By * By));',
          f'    float capt = {x_cap} / max(amax, 1e-12);']
    # the search's reach, tightened against the pyramid: from the cap,
    # up to SEARCH_STEPS times, the nearest depth within the current
    # reach and the reach that depth leaves (`softmap._face`, step 4a).
    # A step that does not move the bound ends them (the next would ask
    # the same cell), and so does a fragment with nothing nearer than
    # its own depth less the bias within reach: it is lit and runs no
    # search. A footprint with no lamp term asks one reach, the pad's
    if tx:
        L.append('    float padp = hal_m3.x + 1.0;')
    else:
        L.append(f'    float padp = {_lit(np.float32(np.float32(soft + SM.SEARCH_PAD) + np.float32(1.0)))};')
    t_of = ('min(max(1.0 / max(near, 1e-9) - dr, 0.0), capt)' if persp
            else 'min(max(dr - near, 0.0), capt)')
    near_x = ', pby, dlow' if cube else ', pby'
    if cube:
        dm = 'hal_ltex(mb + 4).x' if tx else \
            _lit(np.float32(float(sp['d_min'])))
        L.append(f'    float dlow = {dm} * {_lit(SM._SEAM_SLACK)};')
    L += [f'    float r0 = (amax > 0.0 ? {x_cap} * {grow} : 0.0) + padp;',
          f'    float near = hal_sm_near{i}(u, v, r0, pbx{near_x});',
          f'    float ts = {t_of};',
          ('    float lim = 1.0 / dr - sl;' if persp
           else '    float lim = dr - sl;'),
          '    float more = amax > 0.0 ? 1.0 : 0.0;']
    # (the steps are trips of one loop: one copy of the query)
    L += [f'    for (int sn = {z1}; sn < {int(SM.SEARCH_STEPS)}; sn++) {{',
          '    if (near < lim && more > 0.5) {',
          f'    float q = hal_sm_near{i}(u, v, '
          f'ts * {grow} * amax + padp, pbx{near_x});',
          '    more = q > near ? 1.0 : 0.0;',
          '    near = max(near, q);',
          f'    ts = {t_of};',
          '    }',
          '    }']

    # the blocker search; then, only where it is undecided, the probe;
    # then, only where THAT is undecided, the filter
    # a LEVEL receiver (a floor, a ground) with nothing above it within
    # reach: the height part of the pyramid (`softmap._face`, step 4b).
    # The receiver's plane against the level plane through the same
    # point over the tile's window (al), that as a height (rise)
    L += ['    if (near < lim) {',
          f'    float rr = ts * {grow} * amax + padp;',
          f'    float top = hal_sm_cell{i}(u, v, rr, '
          f'pbx + {_f(float(lay["part"]))}, pby);',
          '    float pz = ph.z;',
          '    float win = 4.0 * rr + 1.0;']
    if persp:
        oz = 'hal_m0.z' if tx else _lit(np.float32(origin[2]))
        L += [f'    float up = {oz} - pz;',
              f'    float hden = -(max(up, 1e-12) * {K});',
              '    float guh = sax.z / hden;',
              '    float gvh = uax.z / hden;',
              '    float al = (abs(gu - guh) + abs(gv - gvh)) * win;',
              '    float room = dr - (abs(guh) + abs(gvh)) * win - al;',
              '    float rise = up * al '
              '/ (room > 0.0 ? max(room, 1e-30) : 1.0);',
              '    float zeps = 4e-6 * (abs(pz) + up + 1.0 / dr + 1.0);',
              '    if (up > 0.0 && room > 0.0 && top >= zeps + rise - pz) '
              '{ near = lim; }']
    else:
        fz = f'hal_ltex(mb + {MAP_HEAD + 6}).z' if tx else \
            _lit(np.float32(axes[0][2][2]))
        L += [f'    float down = -({fz});',
              f'    float hden = max(down, 1e-12) * {K};',
              '    float guh = sax.z / hden;',
              '    float gvh = uax.z / hden;',
              '    float al = (abs(gu - guh) + abs(gv - gvh)) * win;',
              '    float rise = al * down;',
              '    float zeps = 4e-6 * (abs(pz) + dr + 1.0);',
              '    if (down > 0.0 && top >= zeps + rise - pz) '
              '{ near = lim; }']
    L.append('    }')

    find = f'hal_sm_find{i}({{}}, Ax, Ay, Bx, By, {cta})'
    t_from = ('min(max(1.0 / max({d}, 1e-9) - dr, 0.0), {t})' if persp
              else 'min(max(dr - {d}, 0.0), {t})')
    # the search at ts and the probe at the footprint the search's
    # own casters give are two ROUNDS of one loop (one copy of the
    # search): a round runs where the round before left the fragment
    # undecided, and narrows the footprint to what its casters give.
    # A footprint with no lamp term (a lamp of size 0 under the
    # user's Softness) puts the probe's taps exactly on the
    # search's: its round keeps the search's result
    L += ['    if (near < lim) {',
          '    float tq = ts;',
          '    vec2 fr = vec2(0.0, 0.0);',
          '    int rnd = 0;',
          f'    for (int ri = {z0}; ri < 2; ri++) {{',
          '    if (rnd == ri) {',
          '    if (ri == 0 || amax > 0.0) {',
          '    fr = ' + find.format('tq') + ';',
          '    }',
          f'    if (fr.x >= {nt}) {{ lit = 0.0; }}',
          '    else if (fr.x > 0.0) {',
          '    float davg = fr.y / max(fr.x, 1.0);',
          '    tq = ' + t_from.format(d='davg', t='tq') + ';',
          '    rnd = ri + 1;',
          '    }',
          '    }',
          '    }',
          '    if (rnd == 2) {',
          '    float tf = tq;']
    # the lamp's penumbra and the Softness add in quadrature
    L.append('    float rl = tf * amax;')
    if tx:
        L += [f'    float sq = {x_sv} * {x_sv};',
              '    float rtex = sqrt(rl * rl + sq);']
    else:
        L += [f'    float sq = {_lit(sq)};',
              '    float rtex = sqrt(rl * rl + sq);']
    L += [f'    float fq = rtex / max(rl + {x_sv}, 1e-12);',
          f'    float q = max({_lit(SM.LATTICE)} * rtex / {fn}, 1.0);',
          '    float st0 = 1.0;']
    for lv in SM.STRIDES:
        L.append(f'    if (q >= {_f(lv)}) {{ st0 = {_f(lv)}; }}')
    L += [f'    float wb = clamp((q / st0 - {_lit(SM.SQRT2)}) / '
          f'{_lit(SM.SQRT2_SPAN)}, 0.0, 1.0);',
          # a strip's footprint: the kernel's blur radius along each
          # axis of the map, their ratio, and the divisor of the stride
          # across the short one (`softmap._filter`)
          '    float ex = tf * sqrt(Ax * Ax + Bx * Bx);',
          '    float ey = tf * sqrt(Ay * Ay + By * By);',
          '    float rx = sqrt(ex * ex + sq);',
          '    float ry = sqrt(ey * ey + sq);',
          '    float kq = max(rx, ry) / max(min(rx, ry), 1e-12);',
          '    float k0 = 1.0;']
    for lv in SM.ANISO_STEPS:
        L.append(f'    if (kq >= {_f(lv)}) {{ k0 = {_f(lv)}; }}')
    flt = f'hal_sm_flt{i}(tf, fq, {{}}, Ax, Ay, Bx, By, {cta})'
    L += [f'    float wa = clamp((kq / k0 - {_lit(SM.ANISO_FROM)}) / '
          f'{_lit(2.0 - SM.ANISO_FROM)}, 0.0, 1.0);',
          '    float thx = rx <= ry ? 1.0 : 0.0;']
    # the lattices are four TRIPS of one loop (one copy of the
    # filter): the stride st0, st0 finer across a strip's short
    # side, then the same two at the stride above. A trip runs where
    # its weight is not zero -- the finer ones where the footprint is
    # a strip (wa), the wider ones where two strides cross-fade (wb)
    # -- and each pair blends exactly as it was written out
    L += ['    float lat0 = 0.0; float lat1 = 0.0;',
          f'    for (int li = {z0}; li < 4; li++) {{',
          '    float fine = (li == 1 || li == 3) ? 1.0 : 0.0;',
          '    float wide = (li >= 2) ? 1.0 : 0.0;',
          '    if ((fine < 0.5 || wa > 0.0) && '
          '(wide < 0.5 || wb > 0.0)) {',
          '    float stj = (wide > 0.5) ? st0 * 2.0 : st0;',
          '    float kj = (fine > 0.5) ? k0 * 2.0 : k0;',
          # (the stride across the short side)
          '    float thin = max(stj / kj, 1.0);',
          '    float al = ' + flt.format(
              'thx > 0.5 ? thin : stj, thx > 0.5 ? stj : thin') + ';',
          '    if (fine < 0.5) {',
          '    if (wide < 0.5) { lat0 = al; } else { lat1 = al; }',
          '    } else {',
          '    if (wide < 0.5) { lat0 = lat0 * (1.0 - wa) + al * wa; }',
          '    else { lat1 = lat1 * (1.0 - wa) + al * wa; }',
          '    }',
          '    }',
          '    }',
          f'    lit = lat0 / {fn};',
          '    if (wb > 0.0) {',
          f'    lit = lit * (1.0 - wb) + (lat1 / {fn}) * wb;',
          '    }']
    L += ['    }'] * 3
    L += [f'    return 1.0 - (1.0 - lit) * {x_dens};',
          '}']
    return L


def shadow_function(i, meta, mb=None, owner=None):
    """`hal_shadow_vis{i}(P, N, L)` for a mapped lamp that takes the
    per-receiver lookup (the meta carries 'soft': its shape and the
    map's axes). `mb` is the lamp's tail block in hal_lights, or None to
    print the values as literals.

    On the texel road the lamp's function is a call of the lookup
    `hal_sm_vis{owner}` with the lamp's tail offset and its first row of
    the depth pack. `owner` is the lamp whose text holds that lookup
    (`shared_sets`); None or `i` writes the lookup here, under this
    lamp's own index."""
    from .material import _f
    if mb is None:
        return '\n'.join(_lookup(i, meta, False)) + '\n'
    own = i if owner is None else int(owner)
    L = _lookup(i, meta, True) if own == i else []
    L += [f'float hal_shadow_vis{i}(vec3 P, vec3 N, vec3 L)',
          '{',
          f'    return hal_sm_vis{own}(P, N, L, {int(mb)}, '
          f'{_f(float(int(meta.get("voff", 0))))});',
          '}']
    return '\n'.join(L) + '\n'


def shared_sets(shadows, tail):
    """{lamp index: owner index} for the sized mapped lamps of a pass that
    need no lookup text of their own: an EARLIER lamp's lookup, called
    with this lamp's tail offset, is the same text. `shadows` is the
    pass's list of shadow metas and `tail` the hal_lights tail layout
    (None on the literal road, where every value is in the text and
    nothing is shared).

    Two lamps share when their lookups are the same TEXT under one name,
    which is decided by comparing the texts themselves: whatever the
    emitter bakes -- the map's size and grid, the projection, the face
    count, the lamp's shape kind, the tap counts and unit taps, the
    midpoint rule -- keeps two lamps apart without a list of what that is
    to keep in step with the emitter."""
    if tail is None:
        return {}
    first, out = {}, {}
    for i, meta in enumerate(shadows or ()):
        if meta is None or meta.get('ray') or not meta.get('soft') \
                or tail['map'].get(i) is None:
            continue
        key = '\n'.join(_lookup('', meta, True))
        if key in first:
            out[i] = first[key]
        else:
            first[key] = i
    return out
