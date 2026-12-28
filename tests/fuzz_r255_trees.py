"""R255: random trees of shader nodes, the driver road against the CPU device.

    python3 -m halcyon.tests.fuzz_r255_trees [--trees N] [--seed S]
                                             [--links P] [--mixed] [--quiet]

Not part of `run_all`: a thousand trees is ten minutes. The rules that
decide which materials the frame pass may shade (gpu/material's
lobe_route_block, gpu/shade's _socket_block) are held by the tests of
test_r255_principled on the cases somebody thought of; this draws the ones
nobody did. Each tree is rendered on Device: CPU and on Device: GPU (the
suite's simulator behind tests/fakedevice) from TWO views, the second on
the first view's plan, and every GPU frame must be one of two things:

    engaged   and within 1e-4 of the CPU device's frame
    refused   and the CPU device's frame, bit for bit

Anything else is printed with the tree that drew it and the run exits 1.
It does exit 1 on two of the four runs it was written with: 3 of the 5,600
frames of seeds 11, 12, 31 (links 0.25; 12 and 31 with --mixed) and 13
(links 0, --mixed), 700 trees each, engage apart, each for something older
than the rules above and none for a link (docs-dev/r255/realtime.md, 6c
and 6d). Seed 13's tree 328: a Max material blended with a Halcyon Shader.
Seed 11's tree 320 and seed 13's tree 436: a Toon master shader held at
zero weight leaves the material a Toon Size of 0, which lights a face
turned away from a lamp on the driver and, on the CPU, only in a batch
the lamp reaches. Seeds 12 and 31 are clean. There were 12: the other nine
(a master shader at zero weight that came out with a Brilliance of 0, a
Roughness of exactly 0 under Cook-Torrance) were closed in 6d. A run is
clean when it draws no frame apart but those three.

What a tree is made of (`--links P` sets how often a socket is linked):

* shader nodes: Diffuse, Glossy, Metallic, Specular, Principled,
  Transparent and Emission; Halcyon Shaders of several models; and, one
  leaf in fifteen, another master with every socket its class declares
  (BI Material, Anime, Cartoon, the two Max materials);
* blends: Mix and Add Shader, Max Blend (with and without its curve),
  Shellac, Composite (Mix and Add layers), Top/Bottom, Double Sided, to
  three deep, with Reroutes and empty sockets;
* a blend's amount: a number (the ends more often than not), or a link;
* what a socket or an amount is linked to: a Value node (bare, behind a
  Reroute, through a Math node), an RGB node, a clock, a mask by position
  on 11 or on 81 of the Ball's 152 pixels (or on none, or on all), the
  image and its alpha, Layer Weight, and arithmetic over a mask that
  comes to one number.

`--mixed` also draws the settings: the transparency mode, the shading
rate, an Override model, shadows, and the pairs of them a corner-rate
pass's alpha turns on (the Vertex rate under Screen Door).

Every material is flagged see-through the way the exporter flags it
(`export._alpha_reason`: a Transparent BSDF in the tree, an Opacity that is
linked or below one), so under Sorted and A-Buffer such a tree is drawn as
layers, as it is from Blender. A scene built by hand that leaves the flag
off a see-through material is not what this draws.
"""
import argparse
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_principled as T
from ..gpu import shade as GS

TOL = 1e-4
SIDE_VIEW = (-9.0, 0.2, 2.0)

#: (threshold of the mask x > t): on 11 pixels, on 81, on none, on all
MASKS = (-0.5, -0.9, 50.0, -50.0)
COLOURS = ((0.8, 0.3, 0.2, 1.0), (0.2, 0.4, 0.9, 1.0), (0.1, 0.7, 0.2, 1.0),
           (0.9, 0.9, 0.2, 1.0))
SETTINGS = ({}, {}, {'transparency': 'NONE'}, {'transparency': 'STIPPLE'},
            {'transparency': 'ABUFFER'},
            {'shading_rate': 'VERTEX'}, {'shading_rate': 'FACE'},
            {'force_model': 'GOURAUD'}, {'force_model': 'OREN_NAYAR'},
            {'force_model': 'COOK_TORRANCE'}, {'force_model': 'PS1_MODULATE'},
            {'shading_rate': 'VERTEX', 'transparency': 'STIPPLE'},
            {'shading_rate': 'FACE', 'transparency': 'NONE'},
            {'force_model': 'PS1_MODULATE', 'transparency': 'STIPPLE'},
            {'shadows': False}, {'shadow_default': 'RAY'})


class Tree:
    """One random material: its nodes, and the words to print it by."""

    def __init__(self, rng, links):
        self.rng = rng
        self.links = links
        self.nodes = {}
        self.n = 0

    def nid(self, stem):
        self.n += 1
        return f'{stem}{self.n}'

    def add(self, node):
        self.nodes[node['id']] = node
        return node

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    # ------------------------------------------------- what a link is to

    def source(self, kind):
        """A link for a socket of `kind` ('VALUE' / 'RGBA'), and what to
        call it."""
        r = self.rng
        if kind == 'RGBA':
            what = self.pick(('rgb', 'rgb', 'tex', 'tex', 'mask'))
        else:
            what = self.pick(('val', 'val', 'reroute', 'math', 'clock',
                              'mask', 'mask', 'alpha', 'facing', 'same',
                              'part'))
        if what == 'rgb':
            node = self.add(dict(T._RGB, id=self.nid('rgb'), props={
                'value': list(self.pick(COLOURS))}))
            return [node['id'], 0], 'RGB'
        if what == 'tex':
            self.add(T._IMAGE)
            return ['tex', 0], 'image'
        if what == 'alpha':
            self.add(T._IMAGE)
            return ['tex', 1], 'alpha'
        if what in ('mask', 'same', 'part'):
            thr = self.pick(MASKS)
            for node in (T._GEO, T._SEP):
                self.add(node)
            gt = self.add(dict(T._gt(thr), id=f'gt{MASKS.index(thr)}'))
            if what == 'mask':
                return [gt['id'], 0], f'mask{thr:g}'
            # arithmetic over the mask: one number in fact ('same'), or
            # two ('part')
            node = self.add(T._math(
                self.nid('mth'), 'MULTIPLY_ADD', [gt['id'], 0],
                0.0 if what == 'same' else 0.5,
                float(self.pick((0.0, 0.25, 0.5, 1.0)))))
            return [node['id'], 0], f'{what}(mask{thr:g})'
        if what == 'facing':
            self.add({'id': 'lw', 'bl_idname': 'ShaderNodeLayerWeight',
                      'props': {}, 'inputs': [
                          T._sk('Blend', 'VALUE', 0.5),
                          T._sk('Normal', 'VECTOR', [0, 0, 0])],
                      'outputs': [{'name': 'Fresnel', 'type': 'VALUE'},
                                  {'name': 'Facing', 'type': 'VALUE'}]})
            return ['lw', 1], 'facing'
        if what == 'clock':
            self.add(dict(T._CLOCK, inputs=[
                T._sk('Speed', 'VALUE', 0.25), T._sk('Phase', 'VALUE', 0.3),
                T._sk('Min', 'VALUE', 0.0), T._sk('Max', 'VALUE', 1.0)]))
            return ['osc', 0], 'clock'
        val = self.add(dict(T._VALUE, id=self.nid('val'), props={
            'value': float(self.pick((0.0, 0.3, 0.5, 0.9, 1.0)))}))
        if what == 'reroute':
            rr = self.add({'id': self.nid('rr'), 'bl_idname': 'NodeReroute',
                           'props': {}, 'inputs': [T._sk(
                               'Input', 'VALUE', 0.0, [val['id'], 0])],
                           'outputs': [{'name': 'Output', 'type': 'VALUE'}]})
            return [rr['id'], 0], 'reroute(val)'
        if what == 'math':
            node = self.add(T._math(self.nid('mth'), 'MULTIPLY',
                                    [val['id'], 0], 0.5))
            return [node['id'], 0], 'math(val)'
        return [val['id'], 0], f'val{val["props"]["value"]:g}'

    def wire(self, node, sockets):
        """Link some of `sockets` ((name, kind), ...) of `node`."""
        said = []
        links = {}
        for name, kind in sockets:
            if self.rng.random() < self.links:
                links[name], what = self.source(kind)
                said.append(f'{name}<-{what}')
        return (T._link(node, links) if links else node), said

    # ------------------------------------------------------ shader nodes

    def leaf(self):
        r = self.rng
        col = self.pick(COLOURS)
        kind = self.pick(('diffuse', 'diffuse', 'glossy', 'metallic',
                          'specular', 'specular', 'principled', 'principled',
                          'master', 'master', 'master', 'master', 'emission',
                          'transparent', 'real'))
        nid = self.nid('n')
        if kind == 'diffuse':
            node = T._plain('ShaderNodeBsdfDiffuse', nid, Color=col,
                            Roughness=float(self.pick((0.0, 0.0, 0.6))))
            socks = (('Color', 'RGBA'), ('Roughness', 'VALUE'))
        elif kind == 'glossy':
            node = T._plain('ShaderNodeBsdfGlossy', nid, Color=col,
                            Roughness=float(self.pick((0.6, 0.6, 0.9))))
            socks = (('Color', 'RGBA'), ('Roughness', 'VALUE'),
                     ('Anisotropy', 'VALUE'), ('Rotation', 'VALUE'))
        elif kind == 'metallic':
            node = T._plain('ShaderNodeBsdfMetallic', nid, Base_Color=col)
            socks = (('Base Color', 'RGBA'), ('Roughness', 'VALUE'))
        elif kind == 'specular':
            node = T._plain('ShaderNodeEeveeSpecular', nid, Base_Color=col,
                            Roughness=float(self.pick((1.0, 1.0, 0.6))))
            socks = (('Base Color', 'RGBA'), ('Specular', 'RGBA'),
                     ('Roughness', 'VALUE'), ('Emissive Color', 'RGBA'),
                     ('Transparency', 'VALUE'))
        elif kind == 'principled':
            node = T._principled(
                nid, base=col, Roughness=float(self.pick((0.5, 0.5, 0.9))),
                Metallic=float(self.pick((0.0, 0.0, 0.0, 1.0, 0.5))),
                Specular_IOR_Level=float(self.pick((0.5, 0.5, 1.0))))
            socks = (('Base Color', 'RGBA'), ('Roughness', 'VALUE'))
        elif kind == 'emission':
            node = T._plain('ShaderNodeEmission', nid, Color=col)
            socks = (('Color', 'RGBA'), ('Strength', 'VALUE'))
        elif kind == 'transparent':
            node = T._plain('ShaderNodeBsdfTransparent', nid)
            socks = (('Color', 'RGBA'),)
        elif kind == 'real':
            idname = self.pick(('HALCYON_BIMaterialNode',
                                'HALCYON_AnimeShaderNode',
                                'HALCYON_CartoonNode',
                                'HALCYON_MaxStandardNode',
                                'HALCYON_MaxRaytraceNode'))
            node = T._real(idname, nid)
            rows = [(name, k) for k, name, _i, _d in T._declared(idname)
                    if k in ('VALUE', 'RGBA')]
            socks = tuple(rows[int(i)] for i in r.choice(
                len(rows), size=min(3, len(rows)), replace=False))
            kind = idname.replace('HALCYON_', '').replace('Node', '')
        else:
            node = T._with(T._master(nid, col), props={
                'model': self.pick(('PHONG', 'PHONG', 'PHONG', 'TOON',
                                    'LAMBERT', 'BLINN'))},
                Specular_Level=float(self.pick((0.5, 0.5, 1.0))),
                Glossiness=float(self.pick((40.0, 40.0, 4.0))))
            socks = (('Diffuse Color', 'RGBA'), ('Diffuse Level', 'VALUE'),
                     ('Specular Color', 'RGBA'), ('Specular Level', 'VALUE'),
                     ('Glossiness', 'VALUE'), ('Roughness', 'VALUE'),
                     ('Ambient', 'VALUE'), ('Self-Illumination', 'RGBA'),
                     ('Rim Amount', 'VALUE'), ('Reflection', 'VALUE'),
                     ('Opacity', 'VALUE'))
            kind = f'master.{node["props"]["model"]}'
        node, said = self.wire(node, socks)
        self.add(node)
        return node, kind + (f'[{", ".join(said)}]' if said else '')

    # ------------------------------------------------------------ blends

    def amount(self, ends=(0.0, 0.0, 0.3, 0.5, 0.5, 1.0, 1.0)):
        """(number, link or None, the words): a blend's amount."""
        if self.rng.random() < 0.3:
            link, what = self.source('VALUE')
            return 0.5, link, what
        v = float(self.pick(ends))
        return v, None, f'{v:g}'

    def side(self, depth):
        """(node or None, words): one side of a blend."""
        if self.rng.random() < 0.08:
            return None, 'nothing'
        if depth > 0 and self.rng.random() < 0.3:
            return self.blend(depth - 1)
        return self.leaf()

    def blend(self, depth):
        kind = self.pick(('mix', 'mix', 'mix', 'add', 'blend', 'blend',
                          'shellac', 'composite', 'topbottom',
                          'doublesided'))
        a, wa = self.side(depth)
        b, wb = self.side(depth)
        nid = self.nid('m')
        if kind == 'mix':
            v, link, what = self.amount()
            node = T._mix(a, b, v, nid=nid, fac_link=link)
        elif kind == 'add':
            node, what = T._add(a, b, nid=nid), ''
        elif kind == 'blend':
            v, link, what = self.amount()
            curve = bool(self.rng.random() < 0.2)
            node = T._blend(a, b, v, nid=nid, props={'use_curve': curve},
                            links={'Mix Amount': link} if link else None)
            what += ' curve' if curve else ''
        elif kind == 'shellac':
            v, link, what = self.amount((0.0, 0.5, 1.0, 1.0, 1.5))
            node = T._shellac(a, b, v, nid=nid,
                              links={'Color Blend': link} if link else None)
        elif kind == 'composite':
            v, link, what = self.amount((0.0, 0.5, 1.0, 1.0, 2.0))
            mode = self.pick(('MIX', 'MIX', 'ADD'))
            node = T._composite(a, b, mode, amount=v, nid=nid,
                                links={'Amount 1': link} if link else None)
            what = f'{mode} {what}'
        elif kind == 'topbottom':
            pos = float(self.pick((0.5, 0.5, 0.2)))
            node = dict(T._topbottom(a, b, pos, float(self.pick(
                (0.0, 0.0, 0.4)))), id=nid)
            what = f'{pos:g}'
        else:
            node, what = dict(T._doublesided(a, b), id=nid), ''
        self.add(node)
        if self.rng.random() < 0.1:
            rr = self.add({'id': self.nid('rr'), 'bl_idname': 'NodeReroute',
                           'props': {}, 'inputs': [T._sk(
                               'Input', 'SHADER', None, [nid, 0])],
                           'outputs': [{'name': 'Output', 'type': 'SHADER'}]})
            return rr, f'reroute({kind} {what}: {wa} | {wb})'
        return node, f'{kind} {what}: ({wa} | {wb})'

    def build(self):
        r = self.rng
        root, words = self.leaf() if r.random() < 0.3 \
            else self.blend(int(r.integers(0, 3)))
        return T._out(self.nodes, [root['id'], 0]), words


def as_exported(slot, then=None):
    """A `prep` for T._render that flags material `slot` see-through as
    the exporter would, then runs `then` (a camera to move)."""
    def prep(sc, st):
        from .. import export as EX
        mat = sc.materials[slot]
        mat.alpha_why = EX._alpha_reason(None, mat)
        mat.has_alpha = mat.alpha_why is not None
        if then is not None:
            then(sc, st)
    return prep


def frames(graph, slot, kw):
    """[(view, outcome, how far, pixels, why)] for the two views of one
    tree: the second GPU frame is drawn on the first one's plan."""
    out = []
    views = (('side', as_exported(slot, T._from(SIDE_VIEW))),
             ('front', as_exported(slot)))
    cpu = {name: T._render({slot: graph}, 'CPU', prep=prep, **kw)[0]
           for name, prep in views}
    GS._PLAN_CACHE.clear()
    with fakedevice.installed():
        for name, prep in views:
            gpu, v = T._render({slot: graph}, 'GPU', prep=prep, **kw)
            d = np.abs(gpu - cpu[name]).max(axis=2)
            far, px = float(d.max()), int((d > TOL).sum())
            why = str(v.get('why') or '')
            if v.get('engaged') is True:
                kind = 'engaged' if far <= TOL else 'ENGAGED APART'
            elif v.get('engaged') is False:
                kind = 'refused' if np.array_equal(gpu, cpu[name]) \
                    else 'REFUSED, NOT THE CPU FRAME'
            else:
                kind = 'NO VERDICT'
            out.append((name, kind, far, px, why))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trees', type=int, default=200)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--links', type=float, default=0.25,
                    help='how often a socket of a shader node is linked')
    ap.add_argument('--mixed', action='store_true',
                    help='draw the render settings too')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)
    utf8_console()
    fakebpy.install()
    rng = np.random.default_rng(args.seed)
    count = {}
    bad = []
    reasons = {}
    for i in range(args.trees):
        tree = Tree(rng, args.links)
        graph, words = tree.build()
        kw = dict(SETTINGS[int(rng.integers(len(SETTINGS)))]) \
            if args.mixed else {}
        slot = int(rng.choice((1, 1, 1, 2, 0)))
        try:
            got = frames(graph, slot, kw)
        except Exception:                                       # noqa: BLE001
            got = [('both', 'ERROR', 0.0, 0,
                    traceback.format_exc().strip().splitlines()[-1])]
        for name, kind, far, px, why in got:
            count[kind] = count.get(kind, 0) + 1
            if kind == 'refused':
                key = why.split(': ', 1)[-1][:60]
                reasons[key] = reasons.get(key, 0) + 1
            if kind not in ('engaged', 'refused'):
                bad.append((i, name, kind, far, px, why, words, kw, slot))
        if not args.quiet:
            line = ' / '.join(f'{k} {far:.1e}' if k == 'engaged' else k
                              for _n, k, far, _p, _w in got)
            print(f'{i:5d} {line:34s} {words[:150]}'
                  + (f'  {kw}' if kw else ''), flush=True)
    print()
    print(f'{args.trees} trees (seed {args.seed}, links {args.links:g}'
          f'{", mixed settings" if args.mixed else ""}), two views each:')
    for kind in sorted(count):
        print(f'  {count[kind]:6d}  {kind}')
    if not args.quiet:
        print('  refused for:')
        for key, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:24]:
            print(f'    {n:5d}  {key}')
    for i, name, kind, far, px, why, words, kw, slot in bad:
        print(f'\n  {kind}: tree {i}, the {name} view, {far:.3f} on {px} '
              f'pixels, material {slot} {kw or ""}\n    {words}\n    {why}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
