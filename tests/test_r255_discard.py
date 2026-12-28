"""R255: a Coded Shader's `discard` reaches the frame.

The compiler has always returned the mask of the lanes that left a
program at a `discard`, and the Coded Shader node has always handed it
on, under a key of its result ('__discard'). Its two readers --
`render.ShadeJob.shade_batch`, which cuts the alpha, and the GPU's frame
probe, which refuses the material -- looked for that key in the node
evaluator's cache, and the cache holds a node's outputs by (node, output
index) and nothing else. Neither ever found a mask: no discard cut
anything, in any transparency mode, at any rate, on either device, and
the probe's refusal could not fire. As old as the node.

What a discarded fragment is, road by road (CHANGELOG 1.93.0, "A Coded
Shader's discard reaches the frame"):

    the mask            one per batch (GraphEvaluator.discard), OR-ed
                        over every Coded Shader the surface reaches --
                        each of them runs for the fragment, read by the
                        batch or not, so the cut does not move with the
                        chunk size or the band
    the pixel road      no alpha, LAST in the chain: a discard is not an
                        opacity, it is whether the fragment is there
                        (ShadeJob._alpha_discard)
    the corner road     the same statement in its albedo pass, which
                        returns before the pixel road's
    the split           a material that can discard is see-through (its
                        alpha is used), and one whose only cut is its
                        discard resolves in the punch-through z-pass
    the z-pass          a discarded fragment is not promoted
    the layers          a discarded fragment draws nothing
    ray hits, shadows   unchanged: a hit's colour is all a ray reads, and
                        a caster casts by its triangle, as every cut-out
                        does on those roads
    Device: GPU         refuses by name, from the graph and the programs
                        (sixteen probed fragments cannot rule out a
                        conditional discard)

The oracle of most tests below is the workaround the README gave while
this was broken: the same program handing its cut to Opacity (`out float
Mask;`) under Alpha Clip, a road as old as 1.55. A discard draws that
frame, bit for bit.

Each test fails on the tree before this change, but for the pins of what
did not move (marked "unchanged").

    python -m halcyon.tests.test_r255_discard
"""
import contextlib
import inspect
import io
import re
import sys
import textwrap
import tokenize
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r253_compositing as C3
from . import test_r255_alpha_threshold as A
from . import test_r255_principled as P
from ..core import nodeeval as NE
from ..core import render as R
from ..core import scene as SC
from ..gpu import shade as GS
from ..shaders.compiler import compile_shader

FAILS = []
TOL = P.TOL
#: the shading rates and models of the Alpha Threshold's module: the
#: pixel road, then every way onto the corner road
ROWS = (('the Pixel rate', 'PIXEL', 'NONE'),) + A.CORNER

#: the program of the report: the right half of the UV square is gone.
#: 142 of the demo Ball's 152 pixels at 64 x 48
CUT = """
in vec2 vUV;
out vec4 Color;
void main() {
    if (vUV.x > 0.5) discard;
    Color = vec4(0.75, 0.3, 0.2, 1.0);
}
"""
#: the same cut AFTER the colour is written, so that a discarded lane
#: hands on the colour a kept one has (the oracle's frames are compared
#: whole, rgb included)
FIRST = """
in vec2 vUV;
out vec4 Color;
void main() {
    Color = vec4(0.75, 0.3, 0.2, 1.0);
    if (vUV.x > 0.5) discard;
}
"""
#: ... and the oracle: that colour, the cut as an output for Opacity
MASK = """
in vec2 vUV;
out vec4 Color;
out float Mask;
void main() {
    Color = vec4(0.75, 0.3, 0.2, 1.0);
    Mask = (vUV.x > 0.5) ? 0.0 : 1.0;
}
"""
#: the colour alone
PLAIN = """
in vec2 vUV;
out vec4 Color;
void main() {
    Color = vec4(0.75, 0.3, 0.2, 1.0);
}
"""
#: a discard no fragment of the scene meets
NEVER = """
in vec2 vUV;
out vec4 Color;
void main() {
    Color = vec4(0.75, 0.3, 0.2, 1.0);
    if (vUV.x > 2.0) discard;
}
"""


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------------ graphs


def _code(src, nid='code', outs=(('Color', 'RGBA'),), carry=True):
    """A Coded Shader node the way the exporter writes one (`carry`: with
    the source it was compiled from, which the GPU's emitter inlines)."""
    props = {'language': 'GLSL', 'as_surface': False}
    if carry:
        props['source_text'] = src
    return {'id': nid, 'bl_idname': 'HALCYON_CodeNode', 'props': props,
            'inputs': [],
            'outputs': [{'name': n, 'key': n, 'type': t} for n, t in outs]}


def _linked(node, **links):
    """A copy of `node` with some sockets linked (by socket name,
    underscores for spaces)."""
    want = {k.replace('_', ' '): v for k, v in links.items()}
    missing = set(want) - {sk['name'] for sk in node['inputs']}
    if missing:
        raise KeyError(f'no socket called {sorted(missing)}')
    return dict(node, inputs=[dict(sk, link=list(want[sk['name']]))
                              if sk['name'] in want else sk
                              for sk in node['inputs']])


def _plus(node, *sockets):
    """A copy of `node` with more sockets."""
    return dict(node, inputs=list(node['inputs']) + list(sockets))


def _cut_graph(src=FIRST, master=None, **links):
    """The Ball as a Halcyon Shader whose Diffuse Color is a Coded
    Shader's `Color`."""
    m = _linked(master or P._master('m'), Diffuse_Color=['code', 0], **links)
    return P._lone(m, _code(src))


def _mask_graph(master=None, factor=None):
    """The oracle: the same colour, and the program's `Mask` on Opacity
    (times `factor`, through a Math node, when one is given)."""
    code = _code(MASK, outs=(('Color', 'RGBA'), ('Mask', 'VALUE')))
    extra = [code]
    link = ['code', 1]
    if factor is not None:
        extra.append({'id': 'mul', 'bl_idname': 'ShaderNodeMath',
                      'props': {'operation': 'MULTIPLY'},
                      'inputs': [P._sk('Value', 'VALUE', 0.0, ['code', 1]),
                                 P._sk('Value', 'VALUE', factor)],
                      'outputs': [{'name': 'Value', 'type': 'VALUE'}]})
        link = ['mul', 0]
    m = _linked(master or P._master('m'), Diffuse_Color=['code', 0],
                Opacity=link)
    return P._lone(m, *extra)


def _with_programs(programs, **flags):
    """prep(scene, settings): the Ball's compiled programs, by node id
    (source text, or a program), and whatever else is set on the
    material."""
    def prep(sc, _st):
        m = sc.materials[1]
        m.programs = {k: compile_shader(v) if isinstance(v, str) else v
                      for k, v in programs.items()}
        for k, v in flags.items():
            setattr(m, k, v)
    return prep


#: the frame probe's words for a material a program can discard
REFUSAL = 'the material discards fragments'
#: what the exporter says of a material whose Opacity socket is linked
LINKED = dict(has_alpha=True, alpha_why='its Opacity socket is linked')
#: ... and of one whose Opacity is below 1
BELOW = dict(has_alpha=True, alpha_why='Opacity 0.500')


def _cpu(graph, prep=None, **kw):
    return P._render({1: graph}, 'CPU', prep=prep, **kw)[0]


def _stip(rate='PIXEL', model='NONE', **kw):
    return A._kw(rate, model, **kw)


def _refused(label, graph, prep=None, **kw):
    """One check: the driver road refuses the frame in the probe's words
    and draws the CPU device's frame, bit for bit. Returns that frame."""
    cpu, gpu, v = P._pair(graph, prep=prep, **kw)
    why = str(v.get('why') or '')
    check(f'{label}: refused by name, with the CPU\'s frame bit for bit',
          v.get('engaged') is False and REFUSAL in why
          and np.array_equal(cpu, gpu),
          f'engaged {v.get("engaged")}, '
          f'{float(np.abs(gpu - cpu).max()):.3g} apart: {why[:110]}')
    return cpu


def _ball():
    """Where the Ball is the surface the camera sees (152 pixels)."""
    return A._ball_pixels()


def _gone(ball):
    """The pixels of the Ball its program discards, by the oracle: where
    the stipple drops an Opacity of 0 (142 of the 152)."""
    return ball & (_cpu(_mask_graph(), _with_programs({'code': MASK}),
                        **_stip())[..., 3] < 0.5)


# ------------------------------------------------------------ (A) the mask


def test_a1_the_program_says_whether_it_can_discard():
    """`Program.discards` is read from the program's tree: a `discard`
    the entry point reaches, in itself or in a function it calls. The
    mask a run returns says which of ITS lanes left; this says whether
    any ever can, which is what a reader needs before it has run every
    fragment."""
    cases = (
        ('in main', 'out vec4 C; void main(){ if (gl_FragCoord.x > 3.0) '
                    'discard; C = vec4(1.0); }', True),
        ('in a function main calls', 'out vec4 C; void cut(float x){ if '
         '(x > 3.0) discard; } void main(){ cut(1.0); C = vec4(1.0); }',
         True),
        ('two calls down', 'out vec4 C; void a(){ discard; } void b(){ a(); '
                           '} void main(){ b(); C = vec4(1.0); }', True),
        ('in a case of a switch', 'uniform int k; out vec4 C; void main(){ '
         'switch (k) { case 1: discard; default: C = vec4(1.0); } }', True),
        ('in a loop', 'out vec4 C; void main(){ for (int i = 0; i < 3; '
                      'i++) { if (i == 2) discard; } C = vec4(1.0); }', True),
        ('in one overload of a called name', 'out vec4 C; float f(float a)'
         '{ return a; } float f(float a, float b){ discard; return a; } '
         'void main(){ C = vec4(f(1.0)); }', True),
        ('in a function nothing calls', 'out vec4 C; void cut(){ discard; }'
                                        ' void main(){ C = vec4(1.0); }',
         False),
        ('behind #if 0', 'out vec4 C; void main(){\n#if 0\n discard;\n'
                         '#endif\n C = vec4(1.0); }', False),
        ('only in a comment', 'out vec4 C; void main(){ // discard;\n '
                              'C = vec4(1.0); }', False),
        ('nowhere', 'out vec4 C; void main(){ C = vec4(1.0); }', False),
    )
    for label, src, want in cases:
        prog = compile_shader(src)
        check(f'a discard {label}: discards is {want}',
              getattr(prog, 'discards', None) is want,
              str(getattr(prog, 'discards', None)))
    # the tree is walked on a list, not the call stack: as deep as the
    # parser itself goes (test_shaders compiles 400 levels of `if`)
    deep = 'out vec4 C; void main(){ float c = 0.0; C = vec4(1.0); ' \
        + 'if (c < 1.0) ' * 400 + 'discard; }'
    check('... and 400 levels down', compile_shader(deep).discards is True)
    import pickle
    back = pickle.loads(pickle.dumps(compile_shader(CUT)))
    check('a program handed to a worker process still says so',
          back.discards is True)


#: the report's cut in a program whose output is a height
HEIGHT = CUT.replace('out vec4 Color', 'out float Height') \
    .replace('Color = vec4(0.75, 0.3, 0.2, 1.0)', 'Height = vUV.y')


def _bump(nid, height):
    """A Bump node whose Height is linked to `height`."""
    return {'id': nid, 'bl_idname': 'ShaderNodeBump', 'props': {},
            'inputs': [P._sk('Strength', 'VALUE', 1.0),
                       P._sk('Distance', 'VALUE', 0.1),
                       P._sk('Height', 'VALUE', 0.0, list(height)),
                       P._sk('Normal', 'VECTOR', [0, 0, 0])],
            'outputs': [{'name': 'Normal', 'type': 'VECTOR'}]}


def _ctx(n=8):
    ctx = NE.ShadeContext(n)
    ctx.uv[:, 0] = np.linspace(0.0, 1.0, n, dtype=np.float32)
    ctx.uv2 = ctx.uv.copy()
    return ctx


def test_a2_the_evaluator_holds_one_mask_for_the_batch():
    """The node's mask is filed on the evaluator (`discard`), not in the
    cache of outputs where no reader could find it: None when no program
    that can discard ran, else a bool per fragment, OR-ed over every
    such node."""
    want = np.linspace(0.0, 1.0, 8, dtype=np.float32) > 0.5
    ev = NE.GraphEvaluator(_cut_graph(CUT), _ctx(), {},
                           {'code': compile_shader(CUT)})
    ev.evaluate_surface()
    check('the batch\'s mask is the program\'s own',
          ev.discard is not None and ev.discard.dtype == bool
          and ev.discard.shape == (8,) and np.array_equal(ev.discard, want),
          str(ev.discard))
    check('... and nothing of it is filed among the outputs',
          not any(isinstance(k, str) for k in ev.cache), str(list(ev.cache)))
    ev = NE.GraphEvaluator(_cut_graph(PLAIN), _ctx(), {},
                           {'code': compile_shader(PLAIN)})
    ev.evaluate_surface()
    check('a program that cannot discard hands on no mask at all',
          ev.discard is None, str(ev.discard))
    ev = NE.GraphEvaluator(_cut_graph(NEVER), _ctx(), {},
                           {'code': compile_shader(NEVER)})
    ev.evaluate_surface()
    check('one that can, and spares every fragment, hands on a mask of '
          'none', ev.discard is not None and not ev.discard.any(),
          str(ev.discard))
    # two programs: the fragment is gone when either says so
    low = CUT.replace('vUV.x > 0.5', 'vUV.x < 0.2')
    mix = {'id': 'mix', 'bl_idname': 'ShaderNodeMixRGB',
           'props': {'blend_type': 'MIX'},
           'inputs': [P._sk('Fac', 'VALUE', 0.5),
                      P._sk('Color1', 'RGBA', [0, 0, 0, 1], ['code', 0]),
                      P._sk('Color2', 'RGBA', [0, 0, 0, 1], ['low', 0])],
           'outputs': [{'name': 'Color', 'type': 'RGBA'}]}
    graph = P._lone(_linked(P._master('m'), Diffuse_Color=['mix', 0]), mix,
                    _code(CUT), _code(low, 'low'))
    ev = NE.GraphEvaluator(graph, _ctx(), {}, {'code': compile_shader(CUT),
                                               'low': compile_shader(low)})
    ev.evaluate_surface()
    u = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    check('two Coded Shaders: either one\'s discard',
          ev.discard is not None
          and np.array_equal(ev.discard, (u > 0.5) | (u < 0.2)),
          str(ev.discard))
    # a node whose program never compiled reads zeros and discards none
    ev = NE.GraphEvaluator(_cut_graph(CUT), _ctx(), {}, {})
    ev.evaluate_surface()
    check('a node with no program discards nothing (unchanged)',
          ev.discard is None)
    # the static question and the evaluated one are one walk
    for label, src, want_static in (('a discard', CUT, True),
                                    ('no discard', PLAIN, False)):
        mat = SC.Material(name='m', graph=_cut_graph(src))
        mat.programs = {'code': compile_shader(src)}
        check(f'material_discards, {label}: {want_static}',
              SC.material_discards(mat) is want_static)
    loose = P._lone(P._master('m'), _code(CUT))       # wired to nothing
    mat = SC.Material(name='m', graph=loose)
    mat.programs = {'code': compile_shader(CUT)}
    ev = NE.GraphEvaluator(loose, _ctx(), {}, mat.programs)
    ev.evaluate_surface()
    check('a Coded Shader wired to nothing is not the surface\'s: no mask, '
          'and the material does not discard',
          ev.discard is None and SC.material_discards(mat) is False)


def test_a3_every_program_the_surface_reaches_runs_for_the_fragment():
    """The evaluator reads an input when something asks for it, and
    several things ask only where the batch gives them a reason: a Bump
    takes its Height from the whole-material field when one was built (a
    material too covered for one chunk) and from the chain when not; the
    master shader reads its Vertex Color where some lane's mix is above
    zero. A discard behind one of those would cut a fragment at one
    chunk size and keep it at another. Every Coded Shader the surface
    reaches is run (GraphEvaluator.settle_discards)."""
    want = np.linspace(0.0, 1.0, 8, dtype=np.float32) > 0.5
    # behind a socket this batch never reads: Vertex Color at a mix of 0
    m = _plus(P._master('m'),
              P._sk('Vertex Color', 'RGBA', [1, 1, 1, 1], ['code', 0]),
              P._sk('Vertex Color Mix', 'VALUE', 0.0))
    graph = P._lone(m, _code(CUT))
    progs = {'code': compile_shader(CUT)}
    ev = NE.GraphEvaluator(graph, _ctx(), {}, progs)
    ev.input(graph['nodes']['m'], 'Diffuse Color', NE.RGBA)
    NE.n_halcyon_shader(ev, graph['nodes']['m'])
    check('the master shader does not read its Vertex Color at a mix of 0 '
          '(unchanged)', ('code', 0) not in ev.cache)
    ev = NE.GraphEvaluator(graph, _ctx(), {}, progs)
    ev.evaluate_surface()
    check('... and the program behind it discards the fragment all the '
          'same', ev.discard is not None
          and np.array_equal(ev.discard, want), str(ev.discard))
    # inside a node group, the program keyed by its path
    inner = {'nodes': {
        'grp/code': _code(CUT, 'grp/code'),
        'grp/go': {'id': 'grp/go', 'bl_idname': 'NodeGroupOutput',
                   'props': {}, 'outputs': [],
                   'inputs': [P._sk('Color', 'RGBA', [0, 0, 0, 1],
                                    ['grp/code', 0])]}},
        'output': None, 'group_output': 'grp/go'}
    grp = {'id': 'grp', 'bl_idname': 'ShaderNodeGroup', 'props': {},
           'inputs': [], 'outputs': [{'name': 'Color', 'type': 'RGBA'}],
           'group': inner}
    graph = P._lone(_linked(P._master('m'), Diffuse_Color=['grp', 0]), grp)
    progs = {'grp/code': compile_shader(CUT)}
    ev = NE.GraphEvaluator(graph, _ctx(), {}, progs)
    ev.evaluate_surface()
    check('a Coded Shader inside a node group discards as one beside it',
          ev.discard is not None and np.array_equal(ev.discard, want),
          str(ev.discard))
    mat = SC.Material(name='m', graph=graph)
    mat.programs = progs
    check('... and the material says it can', SC.material_discards(mat))
    # ... and one the group's own tree does not read for this batch: the
    # Height of a Bump inside it, at a point with no pixel (a corner, a
    # ray's hit), where a Bump hands its Normal on unread
    inner = {'nodes': {
        'grp/code': _code(HEIGHT, 'grp/code', outs=(('Height', 'VALUE'),)),
        'grp/bump': _bump('grp/bump', ['grp/code', 0]),
        'grp/go': {'id': 'grp/go', 'bl_idname': 'NodeGroupOutput',
                   'props': {}, 'outputs': [],
                   'inputs': [P._sk('Normal', 'VECTOR', [0, 0, 0],
                                    ['grp/bump', 0])]}},
        'output': None, 'group_output': 'grp/go'}
    grp = {'id': 'grp', 'bl_idname': 'ShaderNodeGroup', 'props': {},
           'inputs': [], 'outputs': [{'name': 'Normal', 'type': 'VECTOR'}],
           'group': inner}
    graph = P._lone(_linked(P._master('m'), Normal=['grp', 0]), grp)
    progs = {'grp/code': compile_shader(HEIGHT)}
    ev = NE.GraphEvaluator(graph, _ctx(), {}, progs)
    sub = NE.group_evaluator(ev, grp)
    sub.input(inner['nodes']['grp/go'], 0, NE.VECTOR)
    check('a Bump with no pixel hands its Normal on and reads no Height '
          '(unchanged)', ('grp/code', 0) not in sub.cache)
    ev.evaluate_surface()
    check('... and the program behind it, inside the group, discards the '
          'fragment all the same', ev.discard is not None
          and np.array_equal(ev.discard, want), str(ev.discard))
    # the frame: a program that feeds a Bump's Height alone. With the
    # material shaded in one batch the Bump reads the chain; chunked, it
    # reads the field built before the shading, and the program is not
    # read by any batch
    graph = P._lone(_linked(P._master('m'), Normal=['bump', 0]),
                    _bump('bump', ['code', 0]),
                    _code(HEIGHT, outs=(('Height', 'VALUE'),)))
    prep = _with_programs({'code': HEIGHT})
    ball = _ball()
    gone = _gone(ball)
    whole = _cpu(graph, prep, **_stip())
    saved = R.MIN_CHUNK, R.MAX_CHUNK
    R.MIN_CHUNK, R.MAX_CHUNK = 16, 48
    try:
        chunked = _cpu(graph, prep, **_stip())
    finally:
        R.MIN_CHUNK, R.MAX_CHUNK = saved
    check('a discard behind a Bump\'s Height cuts the Ball',
          int(gone.sum()) == 142
          and np.array_equal(whole[..., 3] < 0.5, gone),
          f'{int((whole[..., 3][ball] < 0.5).sum())} of {int(ball.sum())}')
    check('... the same fragments when the material is shaded in chunks '
          'from its height field',
          np.array_equal(chunked[..., 3], whole[..., 3]),
          f'{int((chunked[..., 3] != whole[..., 3]).sum())} pixels differ')
    # ... and a band of the frame (a worker's rows) is the frame's
    st_rows = (10, 30)
    full = _cpu(_cut_graph(CUT), _with_programs({'code': CUT}), **_stip())
    band = _band(_cut_graph(CUT), _with_programs({'code': CUT}), st_rows,
                 **_stip())
    check('a band of the frame is cut as the frame is',
          np.array_equal(band, full[st_rows[0]:st_rows[1]]),
          f'{int((band != full[st_rows[0]:st_rows[1]]).any(axis=-1).sum())}'
          ' pixels differ')


def _band(graph, prep, rows, **kw):
    """The rows `rows` of the CPU device's frame, rendered as a band."""
    from ..core.scene import Material
    from ..core.settings import RenderSettings
    from .scenebuild import demo_scene
    st = RenderSettings()
    st.resolution_x, st.resolution_y = P.W, P.H
    st.threads = 1
    for k, v in kw.items():
        setattr(st, k, v)
    st.render_device = 'CPU'
    sc = demo_scene(st, with_texture=True)
    sc.materials[1] = Material(name='P1', index=sc.materials[1].index,
                               graph=graph)
    prep(sc, st)
    R.clear_caches()
    return np.asarray(R.render(sc, st, band=rows), np.float32)


# ------------------------------------------------- (B) the opaque pass, CPU


def test_b1_the_report():
    """The material of the report: a Halcyon Shader whose Diffuse Color
    is the program's. Under Screen Door and Opaque it stays in the
    depth-buffered pass, and the frame's alpha is cut on the 142 pixels
    of the Ball whose fragment the program discards -- where it was cut
    on none."""
    ball = _ball()
    gone = _gone(ball)
    n, k = int(ball.sum()), int(gone.sum())
    check('the Ball covers 152 pixels and the program discards 142 of '
          'them (unchanged)', (n, k) == (152, 142), f'{k} of {n}')
    prep = _with_programs({'code': CUT})
    for mode, name in (('STIPPLE', 'Screen Door'), ('NONE', 'Opaque')):
        img = _cpu(_cut_graph(CUT), prep, transparency=mode)
        a = img[..., 3]
        check(f'{name}: the frame\'s alpha is cut on the discarded '
              'fragments, and on those alone',
              np.array_equal(a < 0.5, gone) and bool((a[~gone] == 1.0).all()),
              f'{int((a[ball] < 0.5).sum())} of {n} cut, '
              f'{int((a[~ball] < 0.5).sum())} elsewhere')
        plain = _cpu(_cut_graph(PLAIN), _with_programs({'code': PLAIN}),
                     transparency=mode)
        check(f'{name}: a program without a discard cuts nothing '
              '(unchanged)', bool((plain[..., 3] == 1.0).all()))
        never = _cpu(_cut_graph(NEVER), _with_programs({'code': NEVER}),
                     transparency=mode)
        check(f'{name}: a discard no fragment meets is the frame without '
              'one, bit for bit (unchanged)', np.array_equal(never, plain),
              f'{float(np.abs(never - plain).max()):.3g} apart')


def test_b2_the_cut_is_the_same_at_every_rate():
    """The corner road -- the Vertex and Face rates, and every console
    shading model at any rate -- takes its alpha from the albedo pass,
    which returns before the pixel road's last statements. It runs the
    discard too: the alpha plane is the Pixel rate's, and the whole
    frame is the frame of the same program handing its cut to Opacity,
    which the decal combines read."""
    ball = _ball()
    gone = _gone(ball)
    ref = _cpu(_cut_graph(), _with_programs({'code': FIRST}), **_stip())
    for label, rate, model in ROWS:
        kw = _stip(rate, model)
        cut = _cpu(_cut_graph(), _with_programs({'code': FIRST}), **kw)
        oracle = _cpu(_mask_graph(), _with_programs({'code': MASK}), **kw)
        check(f'{label}: the discarded fragments are cut -- the Pixel '
              'rate\'s alpha plane, bit for bit',
              np.array_equal(cut[..., 3] < 0.5, gone)
              and np.array_equal(cut[..., 3], ref[..., 3]),
              f'{int((cut[..., 3][ball] < 0.5).sum())} of 142, '
              f'{int((cut[..., 3] != ref[..., 3]).sum())} pixels from the '
              'Pixel rate')
        check(f'{label}: ... and the frame of the cut handed to Opacity, '
              'bit for bit', np.array_equal(cut, oracle),
              f'{float(np.abs(cut - oracle).max()):.3g} apart')
    for model in A.DECALS:
        # the combine is handed no alpha by a discarded fragment: another
        # colour there than the uncut material's
        kw = _stip('VERTEX', model)
        cut = _cpu(_cut_graph(), _with_programs({'code': FIRST}), **kw)
        plain = _cpu(_cut_graph(PLAIN), _with_programs({'code': PLAIN}),
                     **kw)
        moved = np.abs(cut - plain)[..., :3].max(axis=-1) > 1e-6
        check(f'{model}: the combine reads no alpha from a discarded '
              'fragment', int(moved.sum()) > 100 and not moved[~gone].any(),
              f'{int(moved.sum())} pixels of the 142 change colour')
    # the N64's noise compare is another law before the same statement
    # (it drops a tie at any Opacity, so a few pixels beside the cut are
    # the noise's own)
    kw = _stip(stipple_pattern='N64_NOISE')
    cut = _cpu(_cut_graph(), _with_programs({'code': FIRST}), **kw)
    oracle = _cpu(_mask_graph(), _with_programs({'code': MASK}), **kw)
    plain = _cpu(_cut_graph(PLAIN), _with_programs({'code': PLAIN}), **kw)
    check('the N64 noise pattern: the frame of the cut handed to Opacity, '
          'bit for bit', np.array_equal(cut, oracle)
          and not cut[..., 3][gone].any()
          and np.array_equal(cut[..., 3][~gone], plain[..., 3][~gone]),
          f'{int((cut[..., 3][gone] > 0.5).sum())} of 142 kept')


def test_b3_a_discard_is_the_last_word():
    """A discard is not an opacity: it is whether the fragment is there.
    It runs after the alpha law, so nothing hands a discarded fragment
    an alpha back, and Transparency None -- which ignores every opacity
    -- does not ignore it."""
    ball = _ball()
    gone = _gone(ball)
    # Opaque: the Opacity is ignored, the discard is not
    cut = _cpu(_cut_graph(), _with_programs({'code': FIRST}),
               transparency='NONE')
    oracle = _cpu(_mask_graph(), _with_programs({'code': MASK}),
                  transparency='NONE')
    check('Opaque ignores an Opacity of 0 (unchanged)',
          bool((oracle[..., 3] == 1.0).all()))
    check('... and not a discard: the 142 fragments have no alpha',
          np.array_equal(cut[..., 3] < 0.5, gone)
          and np.array_equal(cut[..., :3], oracle[..., :3]),
          f'{int((cut[..., 3][ball] < 0.5).sum())} of 142')
    for label, rate, model in A.CORNER[:2] + A.CORNER[5:6]:
        kw = _stip(rate, model, transparency='NONE')
        at = _cpu(_cut_graph(), _with_programs({'code': FIRST}), **kw)
        check(f'Opaque, {label}: the same 142, on the corner road',
              np.array_equal(at[..., 3] < 0.5, gone)
              and np.array_equal(at[..., 3], cut[..., 3]),
              f'{int((at[..., 3][ball] < 0.5).sum())} of 142')
    # the Edge Opacity blend hands the silhouette an alpha after the
    # hard cutoff; a discarded fragment gets none of it
    edged = _plus(P._master('m'), P._sk('Edge Opacity', 'VALUE', 0.95),
                  P._sk('Fresnel Power', 'VALUE', 1.0))
    free = _cpu(_mask_graph(edged), _with_programs({'code': MASK}),
                **_stip())
    back = int((free[..., 3][gone] > 0.5).sum())
    check('Edge Opacity hands an Opacity of 0 an alpha back at the '
          'silhouette (unchanged)', back > 5, f'{back} of 142 pixels kept')
    cut = _cpu(_cut_graph(master=edged), _with_programs({'code': FIRST}),
               **_stip())
    check('... and a discarded fragment none: all 142 are cut',
          not cut[..., 3][gone].any()
          and np.array_equal(cut[..., 3][~gone], free[..., 3][~gone]),
          f'{int((cut[..., 3][gone] > 0.5).sum())} kept')
    # a Shadows Only catcher's alpha is its lamps' shadow, written after
    # the law (in Opaque too); a discarded fragment of it has none
    def catcher(src):
        g = C3._bi_graph({'shadow_only': True})
        g['nodes']['bi']['inputs'][0]['link'] = ['code', 0]
        g['nodes']['code'] = _code(src)
        return g
    free = _cpu(catcher(PLAIN), _with_programs({'code': PLAIN}),
                transparency='NONE')
    shadow = int((free[..., 3][gone] > 0.0).sum())
    check('a Shadows Only catcher: its shadow is its alpha, in Opaque too '
          '(unchanged)', shadow > 20, f'{shadow} of 142 pixels')
    cut = _cpu(catcher(FIRST), _with_programs({'code': FIRST}),
               transparency='NONE')
    check('... and a discarded fragment of it has none',
          not cut[..., 3][gone].any()
          and np.array_equal(cut[..., 3][~gone], free[..., 3][~gone]),
          f'{int((cut[..., 3][gone] > 0.0).sum())} of 142 kept')
    # the material's own shadeless path hands on a raw Opacity and runs
    # no step of the chain; a discarded fragment is not there either
    def shadeless(sc, st):
        _with_programs({'code': FIRST})(sc, st)
        sc.materials[1].shadeless = True
    flat = _cpu(_cut_graph(), shadeless, **_stip())
    check('a shadeless material: the discarded fragments are cut',
          np.array_equal(flat[..., 3] < 0.5, gone),
          f'{int((flat[..., 3][ball] < 0.5).sum())} of 142')


def _bare(fn):
    """The source of `fn` without its comments: what it does, not what it
    says of what it used to do."""
    src = textwrap.dedent(inspect.getsource(fn))
    toks = [t for t in tokenize.generate_tokens(io.StringIO(src).readline)
            if t.type != tokenize.COMMENT]
    return tokenize.untokenize(toks)


def test_b4_one_statement_for_every_road():
    """The discard is one statement (ShadeJob._alpha_discard) with the
    pixel road, the corner road's albedo pass and the shadeless path as
    its callers; the z-pass asks the same mask. A road that cuts on its
    own is the next one to disagree."""
    batch = _bare(R.ShadeJob.shade_batch)
    check('shade_batch reads the evaluator\'s mask, not its cache',
          'discard = ev.discard' in batch and '__discard' not in batch)
    albedo = batch[batch.index("rate_mode == 'ALBEDO'"):
                   batch.index("rate_mode == 'LIGHT'")]
    check('the albedo pass runs it after its law',
          0 < albedo.find('self._alpha_law(')
          < albedo.find('self._alpha_discard('))
    pixel = batch[batch.index("rate_mode == 'LIGHT'"):]
    law = pixel.find('self._alpha_law(')
    catcher = pixel.find("extras['only_shadow']", law)
    cast = pixel.find('surf.cast_only', catcher)
    cut = pixel.find('self._alpha_discard(', cast)
    check('the pixel road runs it after its law, the Shadows Only catcher '
          'and Cast Only', 0 < law < catcher < cast < cut,
          str((law, catcher, cast, cut)))
    uses = re.findall(r'(?<![\w.])discard\b(?!\s*=)', batch)
    calls = re.findall(r'self\._alpha_discard\([^()]*,\s*discard\)', batch)
    check('... and the mask is read by that statement alone, on three '
          'paths (the pixel road, the albedo pass, the shadeless one)',
          len(calls) == 3 and len(uses) == 3, f'{len(calls)} of {len(uses)}')
    zpass = _bare(R._promote_clip)
    check('the punch-through z-pass asks the evaluator for the same mask, '
          'over the whole surface',
          0 < zpass.find('ev.evaluate_surface()') < zpass.find('ev.discard')
          and 'keep[idx] &= ~gone' in zpass)
    # the statement itself
    a = np.array([0.0, 0.25, 0.5, 1.0], np.float32)
    off = R.ShadeJob._alpha_discard(a, None)
    on = R.ShadeJob._alpha_discard(a, np.array([False, True, False, True]))
    check('the statement: no mask is no change, a discarded fragment has '
          'no alpha, float32',
          off is a and on.dtype == np.float32
          and on.tolist() == [0.0, 0.0, 0.5, 0.0], str(on.tolist()))


# ------------------------------------- (C) Sorted Blend and A-Buffer, CPU


def _hole(mode, **kw):
    """The frame with no Ball at all: an Alpha Clip material at a
    constant Opacity of 0 draws no surface in any mode."""
    return _cpu(A._ball(0.0), A._alpha_mode('CLIP', 0.5), transparency=mode,
                **kw)


def test_c1_a_material_that_discards_is_see_through():
    """Left in the opaque pass, a discarded fragment still owns its pixel
    and its depth: the frame's alpha says it is gone and what stands
    behind it is never drawn. A material that can discard uses its alpha,
    which is the exporter's own rule for the see-through split, and one
    whose only cut is its discard is resolved in the punch-through
    z-pass: the fragments that stay join the depth-buffered pass, and
    the pixel of one that does not is whatever is behind it."""
    mat = SC.Material(name='m', graph=_cut_graph())
    mat.programs = {'code': compile_shader(FIRST)}
    check('the split\'s predicate names the discard',
          SC.material_see_through(mat) == SC.DISCARD_REASON,
          str(SC.material_see_through(mat)))
    road = SC.clip_road(mat)
    check('... and the punch-through road takes it, with no alpha chain '
          'to lift', road[0] is not None and road[1] == 'discard'
          and road[4] == 'discard, detected', str(road))
    plain = SC.Material(name='m', graph=_cut_graph(PLAIN))
    plain.programs = {'code': compile_shader(PLAIN)}
    check('a program without a discard leaves the material opaque '
          '(unchanged)', SC.material_see_through(plain) is None
          and SC.clip_road(plain)[0] is None)
    hole_mat = SC.Material(name='m', graph=_cut_graph(), blend_mode='ENV_HOLE')
    hole_mat.programs = dict(mat.programs)
    check('an Env hole stays opaque for the split (unchanged)',
          SC.material_see_through(hole_mat) is None
          and SC.clip_road(hole_mat)[0] is None)
    # a discard lifts no alpha chain, so a surface whose alpha is no
    # plain socket takes the road too, under either alpha mode
    bi = C3._bi_graph({})
    bi['nodes']['bi']['inputs'][0]['link'] = ['code', 0]
    bi['nodes']['code'] = _code(FIRST)
    for alpha_mode in ('BLEND', 'CLIP'):
        bi_mat = SC.Material(name='m', graph=bi, alpha_mode=alpha_mode)
        bi_mat.programs = dict(mat.programs)
        check(f'a BI Material that discards, Alpha Mode {alpha_mode}: the '
              'z-pass takes it, though its alpha is not one plain socket',
              SC.clip_socket(bi_mat)[0] is None
              and SC.clip_road(bi_mat)[1] == 'discard',
              str(SC.clip_road(bi_mat)))
    # ... and one that has alpha of its own keeps that alpha's road
    for flags, kind in ((dict(alpha_mode='CLIP', **LINKED), 'node'),
                        (dict(**BELOW), None),
                        (dict(alpha_mode='CLIP_BLEND'), 'node'),
                        (dict(blend_mode='PS1_ADD'), None)):
        own = SC.Material(name='m', graph=_cut_graph())
        own.programs = dict(mat.programs)
        for k, v in flags.items():          # (the exporter's flags are
            setattr(own, k, v)              # attributes, not fields)
        check(f'a material that discards and is see-through by {flags}: '
              f'its own road ({kind})', SC.clip_road(own)[1] == kind
              and SC.material_see_through(own) not in (None,
                                                       SC.DISCARD_REASON),
              f'{SC.clip_road(own)[1]}, {SC.material_see_through(own)}')
    ball = _ball()
    for mode in ('SORTED', 'ABUFFER'):
        cut = _cpu(_cut_graph(), _with_programs({'code': FIRST}),
                   transparency=mode)
        clip = dict(R.LAST_CLIP)
        split = dict(R.LAST_SPLIT)
        oracle = _cpu(_mask_graph(),
                      _with_programs({'code': MASK}, alpha_mode='CLIP',
                                     **LINKED), transparency=mode)
        none = _hole(mode)
        left = np.abs(cut - none).max(axis=-1) > 0
        check(f'{mode}: the frame of the cut handed to Opacity under '
              'Alpha Clip, bit for bit', np.array_equal(cut, oracle),
              f'{float(np.abs(cut - oracle).max()):.3g} apart')
        check(f'{mode}: where no fragment of the Ball stays, the frame is '
              'the frame without the Ball -- what is behind it',
              0 < int(left.sum()) < int(ball.sum())
              and not left[~ball].any()
              and bool((cut[..., 3] == 1.0).all()),
              f'{int(left.sum())} of {int(ball.sum())} pixels still show '
              'the Ball')
        check(f'{mode}: the material is reported see-through for its '
              'discard, and resolved in the z-pass',
              split.get('reasons', {}).get('P1') == SC.DISCARD_REASON
              and clip.get('discards') == ['P1']
              and clip.get('promoted') == int(left.sum())
              and not clip.get('refused'), f'{split.get("reasons")} {clip}')
        plain_f = _cpu(_cut_graph(PLAIN), _with_programs({'code': PLAIN}),
                       transparency=mode)
        never = _cpu(_cut_graph(NEVER), _with_programs({'code': NEVER}),
                     transparency=mode)
        check(f'{mode}: a discard no fragment meets is the frame of the '
              'material without one, bit for bit',
              np.array_equal(never, plain_f),
              f'{float(np.abs(never - plain_f).max()):.3g} apart')
    for label, rate, model in A.CORNER[:2] + A.CORNER[5:6]:
        kw = dict(transparency='SORTED', shading_rate=rate)
        if model != 'NONE':
            kw['force_model'] = model
        cut = _cpu(_cut_graph(), _with_programs({'code': FIRST}), **kw)
        oracle = _cpu(_mask_graph(),
                      _with_programs({'code': MASK}, alpha_mode='CLIP',
                                     **LINKED), **kw)
        check(f'Sorted Blend, {label}: the same frame as the cut handed '
              'to Opacity', np.array_equal(cut, oracle),
              f'{float(np.abs(cut - oracle).max()):.3g} apart')
    # a worker's band resolves its own rows of the z-pass
    rows = (10, 30)
    full = _cpu(_cut_graph(), _with_programs({'code': FIRST}),
                transparency='SORTED')
    band = _band(_cut_graph(), _with_programs({'code': FIRST}), rows,
                 transparency='SORTED')
    check('Sorted Blend: a band of the frame is the frame\'s rows, bit for '
          'bit', np.array_equal(band, full[rows[0]:rows[1]])
          and float(np.abs(full - _hole('SORTED'))[rows[0]:rows[1]].max())
          > 0.05, f'{int((band != full[rows[0]:rows[1]]).any(axis=-1).sum())}'
          ' pixels differ')
    # the console's punch-through lines are printed off LAST_CLIP, "what
    # the last frame's punch-through stage did": a frame that runs no
    # such stage has none of its own to print
    def said(mode):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            _cpu(_cut_graph(), _with_programs({'code': FIRST}),
                 transparency=mode)
        return [ln for ln in out.getvalue().splitlines()
                if 'punch-through:' in ln]
    ran = said('SORTED')
    check('the console names a material that is cut by its discard alone',
          len(ran) == 2 and 'resolved' in ran[0]
          and "'P1' is cut by a Coded Shader's discard alone" in ran[1],
          str(ran)[:200])
    after = [said(mode) for mode in ('NONE', 'STIPPLE')]
    check('... and the report is the frame\'s own: an Opaque or a Screen '
          'Door frame after it prints no punch-through line',
          bool(R.LAST_CLIP.get('materials')) and after == [[], []],
          str(after)[:200])


def test_c2_the_z_pass_promotes_no_discarded_fragment():
    """An Alpha Clip material with alpha of its own, and a discard in
    the program that colours it -- not on its alpha chain at all, the
    ordinary case. The z-pass read the alpha chain alone: it promoted
    the fragment, and the shading then said it had no alpha."""
    ball = _ball()
    for mode in ('SORTED', 'ABUFFER'):
        prep = _with_programs({'code': FIRST}, alpha_mode='CLIP',
                              alpha_clip=0.5, **BELOW)
        cut = _cpu(_cut_graph(master=P._with(P._master('m'), Opacity=0.8)),
                   prep, transparency=mode)
        clip = dict(R.LAST_CLIP)
        oracle = _cpu(_mask_graph(factor=0.8),
                      _with_programs({'code': MASK}, alpha_mode='CLIP',
                                     alpha_clip=0.5, **LINKED),
                      transparency=mode)
        check(f'{mode}: an Alpha Clip material that also discards is the '
              'frame of its Opacity times the cut, bit for bit',
              np.array_equal(cut, oracle),
              f'{float(np.abs(cut - oracle).max()):.3g} apart')
        check(f'{mode}: ... its alpha plane has no hole: a discarded '
              'fragment was never promoted',
              bool((cut[..., 3] == 1.0).all())
              and 0 < int(clip.get('promoted', 0)) < int(ball.sum())
              and not clip.get('discards'), str(clip))
        # under its own Clip Threshold nothing of it is there, discard
        # or none (unchanged)
        low = _cpu(_cut_graph(master=P._with(P._master('m'), Opacity=0.3)),
                   _with_programs({'code': FIRST}, alpha_mode='CLIP',
                                  alpha_clip=0.5, has_alpha=True,
                                  alpha_why='Opacity 0.300'),
                   transparency=mode)
        check(f'{mode}: under its Clip Threshold the material is absent '
              '(unchanged)', np.array_equal(low, _hole(mode)))


def test_c3_the_z_pass_memo_holds_what_the_discard_reads():
    """An unchanged frame is replayed from the punch-through memo. Its
    key holds what the resolve reads, and for a material that discards
    that is its whole surface and its programs: a program edited under a
    still camera is a new resolve."""
    from ..core.scene import Material
    from ..core.settings import RenderSettings
    from .scenebuild import demo_scene
    st = RenderSettings()
    st.resolution_x, st.resolution_y = P.W, P.H
    st.threads = 1
    st.transparency = 'SORTED'
    sc = demo_scene(st, with_texture=True)
    # the graph does not carry the source: the program is the material's
    graph = P._lone(_linked(P._master('m'), Diffuse_Color=['code', 0]),
                    _code(FIRST, carry=False))
    sc.materials[1] = Material(name='P1', index=sc.materials[1].index,
                               graph=graph)
    sc.materials[1].programs = {'code': compile_shader(FIRST)}

    def frame(cold=False):
        if cold:
            R.clear_caches()
            R._CLIP_CACHE.clear()
        img = np.array(R.render(sc, st.copy()))
        return img, R.LAST_CLIP.get('cache'), R.LAST_CLIP.get('promoted')

    one, _c, n1 = frame(cold=True)
    two, memo, _n = frame()
    check('an unchanged frame is replayed from the memo, bit for bit',
          memo == 'HIT' and np.array_equal(one, two), str(memo))
    other = FIRST.replace('vUV.x > 0.5', 'vUV.x < 0.5')
    sc.materials[1].programs = {'code': compile_shader(other)}
    three, memo, n3 = frame()
    cold, _c, n_cold = frame(cold=True)
    check('the discard\'s condition edited: the memo is not the answer, '
          'and the frame is the cold frame to the bit',
          memo == 'MISS' and np.array_equal(three, cold)
          and not np.array_equal(three, one) and n3 == n_cold != n1,
          f'memo {memo}; promoted {n1} before, {n3} after, {n_cold} cold')
    # the resolve of such a material runs its whole surface, so what
    # feeds the program is the resolve's to key wherever it sits: a
    # Light Meter on a uniform of the program, which is on no alpha
    # chain. (The memo's key asks which nodes a resolve runs before it
    # keys the frame's lamps: the ones behind the alpha socket, for a
    # material that cannot discard.)
    meter = {'id': 'lm', 'bl_idname': 'HALCYON_LightMeterNode',
             'props': {'shadows': False},
             'inputs': [P._sk('Exposure', 'VALUE', 1.0)],
             'outputs': [{'name': 'Color', 'type': 'RGBA'},
                         {'name': 'Fac', 'type': 'VALUE'}]}
    dark = FIRST.replace('in vec2 vUV;', 'uniform float lit;\nin vec2 vUV;') \
        .replace('vUV.x > 0.5', 'lit < 0.5')
    lit_code = dict(_code(dark, carry=False), inputs=[
        {'name': 'Lit', 'type': 'VALUE', 'uniform': 'lit', 'default': 1.0,
         'link': ['lm', 1]}])
    n_ball = int(_ball().sum())
    for label, opacity, flags in (
            ('cut by its discard alone', 1.0, {}),
            ('Alpha Clip at Opacity 0.8, and a discard', 0.8,
             dict(alpha_mode='CLIP', alpha_clip=0.5, **BELOW))):
        sc = demo_scene(st, with_texture=True)
        sc.materials[1] = Material(
            name='P1', index=sc.materials[1].index,
            graph=P._lone(_linked(P._with(P._master('m'), Opacity=opacity),
                                  Diffuse_Color=['code', 0]),
                          lit_code, meter))
        sc.materials[1].programs = {'code': compile_shader(dark)}
        for k, v in flags.items():
            setattr(sc.materials[1], k, v)
        one, _c, n1 = frame(cold=True)
        two, memo, _n = frame()
        check(f'{label}, its condition a Light Meter\'s: the lit fragments '
              'stay, and an unchanged frame is replayed',
              memo == 'HIT' and np.array_equal(one, two)
              and 50 < n1 < n_ball, f'memo {memo}, {n1} pixels promoted')
        for lamp in sc.lights:
            lamp.energy = lamp.energy * 0.02
        three, memo, n3 = frame()
        cold, _c, n_cold = frame(cold=True)
        check(f'{label}: every lamp dimmed to 2 % is a new resolve, the '
              'cold frame to the bit', memo == 'MISS'
              and np.array_equal(three, cold) and n3 == n_cold < n1,
              f'memo {memo}; promoted {n1} before, {n3} after, {n_cold} '
              'cold')
    sc = demo_scene(st, with_texture=True)
    # a program on the Displacement's chain is the surface's too
    disp = FIRST.replace('out vec4 Color', 'out float H') \
        .replace('Color = vec4(0.75, 0.3, 0.2, 1.0)', 'H = 0.0')
    g2 = P._lone(P._master('m'),
                 _code(disp, outs=(('H', 'VALUE'),), carry=False))
    g2['nodes']['out']['inputs'].append(
        P._sk('Displacement', 'VECTOR', [0, 0, 0], ['code', 0]))
    sc.materials[1] = Material(name='P1', index=sc.materials[1].index,
                               graph=g2)
    sc.materials[1].programs = {'code': compile_shader(disp)}
    check('a discard behind the Displacement: the material discards',
          SC.material_discards(sc.materials[1])
          and SC.clip_road(sc.materials[1])[1] == 'discard')
    one, _c, n1 = frame(cold=True)
    sc.materials[1].programs = {'code': compile_shader(
        disp.replace('vUV.x > 0.5', 'vUV.x < 0.5'))}
    two, memo, n2 = frame()
    cold, _c, n_cold = frame(cold=True)
    check('... and its condition edited is a new resolve',
          memo == 'MISS' and np.array_equal(two, cold) and n2 == n_cold != n1,
          f'memo {memo}; promoted {n1} before, {n2} after, {n_cold} cold')


def test_c4_a_discarded_layer_fragment_draws_nothing():
    """A see-through material that blends -- an Opacity of 0.5 -- and
    whose program discards: every fragment of it is a layer, shaded per
    pixel by the pixel road. A discarded one draws nothing: the frame is
    the frame of an Opacity that is 0.5 times the cut."""
    ball = _ball()
    for mode in ('SORTED', 'ABUFFER'):
        prep = _with_programs({'code': FIRST}, **BELOW)
        cut = _cpu(_cut_graph(master=P._with(P._master('m'), Opacity=0.5)),
                   prep, transparency=mode)
        routed = dict(R.LAST_CLIP)
        oracle = _cpu(_mask_graph(factor=0.5),
                      _with_programs({'code': MASK}, **LINKED),
                      transparency=mode)
        uncut = _cpu(_cut_graph(PLAIN,
                                master=P._with(P._master('m'), Opacity=0.5)),
                     _with_programs({'code': PLAIN}, **BELOW),
                     transparency=mode)
        check(f'{mode}: the layers of a material that discards are the '
              'layers of its Opacity times the cut, bit for bit',
              np.array_equal(cut, oracle),
              f'{float(np.abs(cut - oracle).max()):.3g} apart')
        check(f'{mode}: ... which is another picture than the uncut '
              'material\'s, on the Ball alone',
              float(np.abs(cut - uncut)[ball].max()) > 0.05
              and np.array_equal(cut[~ball], uncut[~ball]),
              f'{float(np.abs(cut - uncut)[ball].max()):.3f} apart')
        check(f'{mode}: ... on the blend road, not the z-pass '
              '(unchanged)',
              not routed.get('materials') and not routed.get('discards'),
              str(routed))


def test_c5_under_affine_texturing_the_cut_takes_the_blend_road():
    """The punch-through z-pass refuses every material under affine
    texturing, by name (its promoted pixels would shade from other
    coordinates than the layers'). A material whose only cut is its
    discard then stays on the blend road, where each of its fragments is
    a layer that is there or draws nothing."""
    kw = dict(transparency='ABUFFER', tex_perspective=False)
    cut = _cpu(_cut_graph(), _with_programs({'code': FIRST}), **kw)
    clip = dict(R.LAST_CLIP)
    oracle = _cpu(_mask_graph(), _with_programs({'code': MASK}, **LINKED),
                  **kw)
    check('the z-pass refuses it by name',
          'affine' in str((clip.get('refused') or {}).get('P1'))
          and not clip.get('promoted'), str(clip))
    check('... and its layers are the layers of the cut handed to '
          'Opacity, bit for bit', np.array_equal(cut, oracle),
          f'{float(np.abs(cut - oracle).max()):.3g} apart')
    plain = _cpu(_cut_graph(PLAIN), _with_programs({'code': PLAIN}), **kw)
    check('... another picture than the uncut material\'s',
          float(np.abs(cut - plain).max()) > 0.05)


#: the cut-out card: the program samples an image and discards on its
#: alpha (the scene's checker, alpha 0.25 on its dark squares). The
#: colour is written first: where the frame's alpha is what is cut
#: (Screen Door), a discarded fragment's colour is what its program had
#: written when it left, and the oracle writes it everywhere
LEAF = """
uniform sampler2D leaf;
in vec2 vUV;
out vec4 Color;
void main() {
    vec4 t = texture(leaf, vUV * 4.0);
    Color = vec4(t.rgb, 1.0);
    if (t.a < 0.5) discard;
}
"""
LEAF_MASK = LEAF.replace('out vec4 Color;', 'out vec4 Color;\nout float Mask;') \
    .replace('    if (t.a < 0.5) discard;\n',
             '    Mask = (t.a < 0.5) ? 0.0 : 1.0;\n')


def _leaf_graph(src, mask=False):
    outs = (('Color', 'RGBA'),) + ((('Mask', 'VALUE'),) if mask else ())
    code = dict(_code(src, outs=outs), inputs=[
        {'name': 'Leaf', 'type': 'RGBA', 'uniform': 'leaf', 'is_image': True,
         'image': 'rgba', 'default': None, 'link': None}])
    links = dict(Diffuse_Color=['code', 0])
    if mask:
        links['Opacity'] = ['code', 1]
    return P._lone(_linked(P._master('m'), **links), code)


def test_c6_a_texture_sampled_in_the_program_cuts_the_card():
    """The use a discard is written for: `if (texture(leaf, vUV).a < 0.5)
    discard;` in the program that colours a card. The cut is the
    image's, texel for texel -- the frame of the same samples handed to
    Opacity -- and the z-pass memo holds the image the program reads."""
    def with_image(src, **flags):
        def prep(sc, st):
            P._rgba_checker(sc, st)
            _with_programs({'code': src}, **flags)(sc, st)
        return prep
    ball = _ball()
    for mode, name in (('STIPPLE', 'Screen Door'), ('SORTED', 'Sorted Blend'),
                       ('ABUFFER', 'A-Buffer')):
        cut = _cpu(_leaf_graph(LEAF), with_image(LEAF), transparency=mode)
        oracle = _cpu(_leaf_graph(LEAF_MASK, mask=True),
                      with_image(LEAF_MASK, alpha_mode='CLIP', **LINKED),
                      transparency=mode)
        solid = _cpu(_leaf_graph(LEAF.replace('if (t.a < 0.5) discard;', '')),
                     with_image(LEAF.replace('if (t.a < 0.5) discard;', '')),
                     transparency=mode)
        moved = np.abs(cut - solid).max(axis=-1) > 0
        check(f'{name}: the card is cut where the image\'s alpha is under '
              'a half -- the frame of that alpha handed to Opacity, bit for '
              'bit', np.array_equal(cut, oracle)
              and 20 < int(moved.sum()) < int(ball.sum())
              and not moved[~ball].any(),
              f'{float(np.abs(cut - oracle).max()):.3g} apart, '
              f'{int(moved.sum())} of {int(ball.sum())} pixels cut')
    # the memo: the image repainted under a still camera
    from ..core.scene import ImageBuffer, Material
    from ..core.settings import RenderSettings
    from .scenebuild import checker_image, demo_scene
    st = RenderSettings()
    st.resolution_x, st.resolution_y = P.W, P.H
    st.threads = 1
    st.transparency = 'SORTED'
    sc = demo_scene(st, with_texture=True)
    P._rgba_checker(sc, st)
    sc.materials[1] = Material(name='P1', index=sc.materials[1].index,
                               graph=_leaf_graph(LEAF))
    sc.materials[1].programs = {'code': compile_shader(LEAF)}

    def frame(cold=False):
        if cold:
            R.clear_caches()
            R._CLIP_CACHE.clear()
        img = np.array(R.render(sc, st.copy()))
        return img, R.LAST_CLIP.get('cache'), R.LAST_CLIP.get('promoted')

    one, _c, n1 = frame(cold=True)
    two, memo, _n = frame()
    check('an unchanged card is replayed from the z-pass memo',
          memo == 'HIT' and np.array_equal(one, two), str(memo))
    px = checker_image()
    px[px[:, :, 0] >= 0.5, 3] = 0.25          # the other squares
    sc.images['rgba'] = ImageBuffer(name='rgba', pixels=px)
    three, memo, n3 = frame()
    cold, _c, n_cold = frame(cold=True)
    check('the image repainted under a still camera is a new resolve, the '
          'cold frame to the bit', memo == 'MISS'
          and np.array_equal(three, cold) and not np.array_equal(three, one),
          f'memo {memo}; promoted {n1} before, {n3} after, {n_cold} cold')


# ------------------------------------------------- (D) ray hits and shadows


def test_d1_shadows_and_ray_hits_are_the_whole_triangles():
    """Two roads on which no cut-out cuts, by their own rule, and a
    discard is no exception: a shadow is cast by the caster's triangles
    (no map and no shadow ray runs a caster's graph), and a ray's hit is
    read for its colour alone. So the Ball's shadow, and its image in a
    mirror, are the uncut Ball's. Pinned as decided, not as right: an
    Alpha Clip leaf casts a square shadow here too. (Nothing in this
    test moved: every check holds on the tree before the change.)"""
    ball = _ball()
    cut = _cpu(_cut_graph(), _with_programs({'code': FIRST}), **_stip())
    plain = _cpu(_cut_graph(PLAIN), _with_programs({'code': PLAIN}),
                 **_stip())
    check('the frame beside the Ball -- its shadow on the floor included '
          '-- is the uncut Ball\'s, bit for bit (unchanged)',
          np.array_equal(cut[~ball], plain[~ball])
          and np.array_equal(cut[..., :3], plain[..., :3]))

    def mirror(src):
        def prep(sc, st):
            _with_programs({'code': src})(sc, st)
            sc.materials[0] = SC.Material(
                name='Floor', index=sc.materials[0].index,
                graph=P._lone(P._with(P._master('f', (0.2, 0.2, 0.2, 1.0)),
                                      Reflection=0.8)))
        return prep
    kw = _stip(raytrace=True, ray_reflection=True)
    cut = _cpu(_cut_graph(), mirror(FIRST), **kw)
    plain = _cpu(_cut_graph(PLAIN), mirror(PLAIN), **kw)
    still = _cpu(_cut_graph(PLAIN), mirror(PLAIN),
                 **_stip(raytrace=False))
    check('a mirror floor shows the Ball: the frame differs from the one '
          'without rays (unchanged)',
          float(np.abs(plain - still)[~ball].max()) > 0.02,
          f'{float(np.abs(plain - still)[~ball].max()):.3f}')
    check('... and the Ball it shows is the uncut one, bit for bit: a '
          'hit\'s colour is all a ray reads (unchanged)',
          np.array_equal(cut[~ball], plain[~ball])
          and np.array_equal(cut[..., :3], plain[..., :3]))


# ------------------------------------------------------- (E) the GPU device


def test_e1_the_frame_pass_refuses_a_material_that_discards():
    """No frame pass carries a discard. The probe's refusal -- "the
    material discards fragments" -- read the same key of the same cache
    and could not fire; the emitter's own stopped the report's material
    only because the pass would have inlined its source. Refused by the
    probe now, in every mode, with the CPU device's frame."""
    ball = _ball()
    gone = _gone(ball)
    for mode in ('STIPPLE', 'NONE', 'SORTED', 'ABUFFER'):
        cpu = _refused(f'{mode}: the report\'s material', _cut_graph(CUT),
                       _with_programs({'code': CUT}), transparency=mode)
        cut = (cpu[..., 3] < 0.5) if mode in ('STIPPLE', 'NONE') \
            else (np.abs(cpu - _hole(mode)).max(axis=-1) == 0) & ball
        check(f'{mode}: ... which is the cut frame',
              int(cut.sum()) > 0 and not cut[~ball].any()
              and (mode not in ('STIPPLE', 'NONE')
                   or np.array_equal(cut, gone)), f'{int(cut.sum())} pixels')
    for label, rate, model in A.CORNER[:2] + A.CORNER[5:6]:
        _refused(f'{label}: the report\'s material', _cut_graph(CUT),
                 _with_programs({'code': CUT}), **_stip(rate, model))
    # a Coded Shader that cannot discard still shades on the driver
    A._agrees('a program without a discard (unchanged)', _cut_graph(PLAIN),
              prep=_with_programs({'code': PLAIN}), **_stip())


def _baked_graph(src, carry=True, opacity=1.0):
    """The program behind a socket the frame pass BAKES: its `Amb`, a
    constant, on Ambient (no per-pixel socket of gpu/material's table).
    The pass reads the number off the probe and never inlines the
    program, so the emitter never meets its source."""
    return P._lone(_linked(P._with(P._master('m'), Opacity=opacity),
                           Ambient=['code', 0]),
                   _code(src, outs=(('Amb', 'VALUE'),), carry=carry))


BAKED = """
in vec2 vUV;
out float Amb;
void main() {
    Amb = 1.0;
}
"""
BAKED_CUT = BAKED.replace('Amb = 1.0;',
                          'Amb = 1.0;\n    if (vUV.x > 0.5) discard;')
BAKED_NEVER = BAKED.replace('Amb = 1.0;',
                            'Amb = 1.0;\n    if (vUV.x > 2.0) discard;')


def test_e2_the_refusal_is_read_from_the_program_not_from_a_sample():
    """The emitter's refusal only ever met a program on a chain the pass
    emits. One behind a socket the pass bakes -- an Ambient that is the
    same number on every fragment -- never reached it: the frame shaded
    on the driver, where nothing cuts. And sixteen probed fragments
    cannot rule out a discard the others meet, so the probe asks the
    graph and the programs."""
    token = REFUSAL
    ball = _ball()
    gone = _gone(ball)
    A._agrees('a program on Ambient, no discard (unchanged)',
              _baked_graph(BAKED), prep=_with_programs({'code': BAKED}),
              **_stip())
    cpu = _refused('the same program with a discard',
                   _baked_graph(BAKED_CUT),
                   _with_programs({'code': BAKED_CUT}), **_stip())
    check('... whose frame is cut', np.array_equal(cpu[..., 3] < 0.5, gone),
          f'{int((cpu[..., 3][ball] < 0.5).sum())} of 142')
    cpu = _refused('a discard no fragment of the frame meets (the refusal '
                   'is the program\'s, not the sample\'s)',
                   _baked_graph(BAKED_NEVER),
                   _with_programs({'code': BAKED_NEVER}), **_stip())
    check('... whose frame is not cut (unchanged)',
          bool((cpu[..., 3] == 1.0).all()))
    # a plan is good for the programs it was made for: the graph of a
    # scene built by hand does not carry its node's source
    graph = _baked_graph(BAKED, carry=False)
    with fakedevice.installed():
        GS._PLAN_CACHE.clear()
        try:
            _g0, v0 = P._render({1: graph}, 'GPU',
                                prep=_with_programs({'code': BAKED}),
                                **_stip())
            hits = GS.PLAN_STATS['hit']
            gpu, v = P._render({1: graph}, 'GPU',
                               prep=_with_programs({'code': BAKED_CUT}),
                               **_stip())
            hits = GS.PLAN_STATS['hit'] - hits
        finally:
            GS._PLAN_CACHE.clear()
    cpu = _cpu(graph, _with_programs({'code': BAKED_CUT}), **_stip())
    check('the program swapped for one that discards, under a still '
          'graph: a new question, refused by name, the CPU\'s frame',
          v0.get('engaged') is True and v.get('engaged') is False
          and token in str(v.get('why')) and hits == 0
          and np.array_equal(cpu, gpu),
          f'first engaged {v0.get("engaged")}, then {v.get("engaged")}, '
          f'{hits} plan hit(s), {float(np.abs(gpu - cpu).max()):.3g} apart')


def test_e3_the_layer_pass_refuses_it_too():
    """A see-through material's layers have passes of their own, which
    write a real alpha -- and carry no discard either. Refused by name;
    the layers shade on the CPU and the opaque frame keeps its GPU."""
    prep = _with_programs({'code': BAKED_CUT}, **BELOW)
    graph = _baked_graph(BAKED_CUT, opacity=0.5)
    for mode in ('SORTED', 'ABUFFER'):
        cpu, gpu, v = P._pair(graph, prep=prep, transparency=mode,
                              layer_gpu_min_frac=0.0)
        why = str(R.LAST_ROUTING.get('refused') or '')
        d = float(np.abs(gpu - cpu).max())
        check(f'{mode}: the layers are refused by name, the opaque frame '
              'still shades on the driver, and the picture is the CPU '
              'device\'s', REFUSAL in why and 'as a transparent layer' in why
              and v.get('engaged') is True and d <= TOL,
              f'engaged {v.get("engaged")}, {d:.2e} apart: {why[:110]}')
        plain = _baked_graph(BAKED, opacity=0.5)
        u_cpu, _u_gpu, _v = P._pair(
            plain, prep=_with_programs({'code': BAKED}, **BELOW),
            transparency=mode, layer_gpu_min_frac=0.0)
        check(f'{mode}: the same layers without a discard are not refused '
              '(unchanged)', not R.LAST_ROUTING.get('refused'),
              str(R.LAST_ROUTING.get('refused'))[:120])
        check(f'{mode}: ... and are another picture: the discard cut the '
              'layers', float(np.abs(cpu - u_cpu)[_ball()].max()) > 0.05,
              f'{float(np.abs(cpu - u_cpu).max()):.3f} apart')


def test_e4_a_hit_pass_is_not_asked():
    """Every consumer of a hit's colour reads rgb only, on both devices,
    so a discard cannot reach the picture through a secondary pass: the
    probe does not refuse one for it (the emitter still refuses a source
    it would have to inline)."""
    probe = _bare(GS._probe_material)
    check('the probe reads the evaluator\'s mask, not its cache, and not '
          'for a hit pass',
          'if not secondary and ev.discard is not None:' in probe
          and '__discard' not in probe)
    from ..core import raster
    from ..core.settings import RenderSettings
    from ..core.scene import Material
    from .scenebuild import demo_scene
    st = RenderSettings()
    st.resolution_x, st.resolution_y = P.W, P.H
    sc = demo_scene(st, with_texture=True)
    sc.materials[1] = Material(name='P1', index=sc.materials[1].index,
                               graph=_baked_graph(BAKED_CUT))
    sc.materials[1].programs = {'code': compile_shader(BAKED_CUT)}
    view, _proj, vp, eye = R.camera_matrices(sc.camera, P.W, P.H)
    g = raster.GBuffer(P.W, P.H)
    raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, P.W, P.H, gbuf=g)
    job = R.ShadeJob(sc, st, {}, None, view, eye, P.W, P.H)
    py, px = np.nonzero((g.tri >= 0) & (sc.mesh.mat_index[g.tri] == 1))
    py, px = py[:16], px[:16]
    for label, kw, refused in (('the frame pass', {}, True),
                               ('a layer pass', {'layer': True}, True),
                               ('a hit pass', {'secondary': True}, False)):
        bake, _model, why = GS._probe_material(job, g, 1, py, px, **kw)
        check(f'{label}: ' + ('refused by name' if refused else
                              'not refused: the pass qualifies (unchanged)'),
              (bake is None and REFUSAL in str(why))
              if refused else (bake is not None and why is None),
              str(why)[:100])


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R255: a Coded Shader\'s discard reaches the frame')
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    for name, fn in tests:
        print(f'\n{name}')
        try:
            fn()
        except Exception:                                       # noqa: BLE001
            check(f'{name} ran', False, traceback.format_exc())
    print()
    if FAILS:
        print(f'{len(FAILS)} FAILED:')
        for f in FAILS:
            print(f'  - {f}')
        return 1
    print(f'all {len(tests)} R255 discard tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
