#!/usr/bin/env python3
"""Every name a script can type to drive Halcyon, read from the source.

    python halcyon_names.py dump                 # the whole table, one name per line
    python halcyon_names.py dump --out FILE
    python halcyon_names.py find shadow samples  # lines holding every word
    python halcyon_names.py check FILE.md ...    # are the names a document uses real?
    python halcyon_names.py check --loose FILE   # ...and list every other identifier to eye

`dump` reads the add-on itself, so it cannot go stale. Run it with a
Python that has Blender's `bpy` (`pip install bpy`, or `blender -b
--python halcyon_names.py -- dump`) and each node is created in a real
node tree and its sockets listed; run it with a plain Python and the
add-on is imported over the test suite's stand-in for bpy, which gives
every property, enum, operator, preset, sky, water and template, and
the sockets of the nodes that declare them in a table.

`find` and `check` read the table from the source when it is there, and
fall back to ../references/names.txt (the table of 1.92.0, dumped under
Blender 5.2.2) when it is not.

Line formats:

    scene.halcyon.shadow_samples  Int  4  [1..64]  "Samples"
    scene.halcyon.shadow_mode  Enum  'SHADOW_MAP'  {SHADOW_MAP|RAYTRACED|...}  "Shadow Method"
    node HALCYON_HaloNode  "Halo"
    node HALCYON_HaloNode .falloff  Enum  ...
    node HALCYON_HaloNode in "Size"  NodeSocketFloat  1.0
    op halcyon.convert_materials  "Convert Materials"  (target, scope, ...)
    preset PSX  CONSOLE  "PlayStation"
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hboot                                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLED = os.path.join(os.path.dirname(HERE), 'references', 'names.txt')

GROUPS = (('scene.halcyon', 'HalcyonSettings'),
          ('material.halcyon', 'HalcyonMaterialSettings'),
          ('light.halcyon', 'HalcyonLightSettings'),
          ('world.halcyon', 'HalcyonWorldSettings'))


def _short(v):
    if isinstance(v, float):
        return f'{v:.6g}'
    if isinstance(v, (tuple, list)):
        return '(' + ', '.join(_short(x) for x in v) + ')'
    if hasattr(v, '__len__') and not isinstance(v, (str, set, frozenset, dict)):
        return '(' + ', '.join(_short(x) for x in v) + ')'
    return repr(v)


def _prop_parts(p):
    """(kind, keywords) of a declared property, real bpy or the stand-in."""
    kw = getattr(p, 'keywords', None)
    if kw is None:
        kw = getattr(p, 'kw', {})
    fn = getattr(p, 'function', None)
    kind = getattr(fn, '__name__', None) or getattr(p, 'kind', '?')
    return kind.replace('Property', ''), kw


def _prop_line(prefix, name, p):
    kind, kw = _prop_parts(p)
    bits = [f'{prefix}{name}', kind]
    if kind == 'Pointer':
        t = kw.get('type')
        bits.append('-> ' + getattr(t, '__name__', str(t)))
    elif kind == 'Collection':
        t = kw.get('type')
        bits.append('of ' + getattr(t, '__name__', str(t)))
    else:
        if 'default' in kw:
            bits.append(_short(kw['default']))
        if kind == 'Enum':
            items = kw.get('items')
            if callable(items):
                bits.append('{dynamic}')
            else:
                ids = [i[0] for i in items if i and i[0]]
                bits.append('{' + '|'.join(ids) + '}')
        elif 'min' in kw or 'max' in kw:
            bits.append(f"[{_short(kw.get('min', ''))}..{_short(kw.get('max', ''))}]")
    label = kw.get('name')
    if label:
        bits.append(f'"{label}"')
    return '  '.join(bits)


def _annotations(cls):
    out = {}
    for base in reversed(cls.__mro__):
        for k, v in getattr(base, '__annotations__', {}).items():
            kind, kw = _prop_parts(v)
            if kind != '?':
                out[k] = v
    return out


def _socket_default(sock):
    if not hasattr(sock, 'default_value'):
        return ''
    try:
        return _short(sock.default_value)
    except Exception:                                   # noqa: BLE001
        return ''


def _node_lines_live(bpy, cls, tree):
    """Create the node in a real tree and list what it has."""
    out = []
    try:
        node = tree.nodes.new(cls.bl_idname)
    except Exception as e:                              # noqa: BLE001
        return [f'node {cls.bl_idname} !! could not be created: {e}']
    for way, socks in (('in', node.inputs), ('out', node.outputs)):
        for s in socks:
            hid = '  (hidden)' if getattr(s, 'hide', False) else ''
            out.append(f'node {cls.bl_idname} {way} "{s.name}"  {s.bl_idname}  '
                       f'{_socket_default(s)}{hid}'.rstrip())
    tree.nodes.remove(node)
    return out


def _node_lines_table(cls):
    out = []
    for row in getattr(cls, 'SOCKETS', ()) or ():
        try:
            kind, name, default = row[0], row[1], row[2]
        except Exception:                               # noqa: BLE001
            continue
        out.append(f'node {cls.bl_idname} in "{name}"  {kind}  {_short(default)}')
    return out


def build_table(repo=None):
    """The whole table as a list of lines, and a one-line note on how
    it was read."""
    root = hboot.load(repo)
    live = hboot.have_blender()
    import importlib
    if live:
        import bpy
        import halcyon
        if not hasattr(bpy.types.Scene, 'halcyon'):
            halcyon.register()
        how = f'Blender {bpy.app.version_string}'
    else:
        from halcyon.tests import fakebpy
        bpy = fakebpy.install()
        bpy.types.UIList = type('UIList', (bpy.types.Panel,), {})
        bpy.types.AddonPreferences = type('AddonPreferences', (bpy.types.Panel,), {})
        how = 'a plain Python over tests/fakebpy (node sockets from tables only)'
    lines = [f'# Halcyon {hboot.version(root)} names, read from the source under {how}']

    P = importlib.import_module('halcyon.properties')
    lines.append('# --- property groups: bpy.types.Scene/Material/Light/World .halcyon')
    for prefix, cname in GROUPS:
        cls = getattr(P, cname)
        for name, p in _annotations(cls).items():
            lines.append(_prop_line(prefix + '.', name, p))

    O = importlib.import_module('halcyon.objects')
    for prefix, cname in (('object.halcyon_terrain', 'HalcyonTerrainSettings'),
                          ('object.halcyon_fur', 'HalcyonFurSettings')):
        cls = getattr(O, cname, None)
        if cls is None:
            continue
        ann = _annotations(cls)
        if not ann and hasattr(O, '_terrain_group_annotations') and 'Terrain' in cname:
            ann = O._terrain_group_annotations()
        for name, p in ann.items():
            lines.append(_prop_line(prefix + '.', name, p))

    lines.append('# --- nodes: tree.nodes.new(<bl_idname>); ".x" lines are node properties')
    SN = importlib.import_module('halcyon.nodes.shader_nodes')
    classes = list(SN.NODES)
    seen = set()
    tree = None
    if live:
        mat = bpy.data.materials.new('halcyon_names_probe')
        mat.use_nodes = True
        tree = mat.node_tree
    for cls in classes:
        idn = getattr(cls, 'bl_idname', '')
        if not idn or idn in seen:
            continue
        seen.add(idn)
        lines.append(f'node {idn}  "{cls.bl_label}"')
        for name, p in _annotations(cls).items():
            lines.append(_prop_line(f'node {idn} .', name, p))
        lines.extend(_node_lines_live(bpy, cls, tree) if live else _node_lines_table(cls))
    if live:
        bpy.data.materials.remove(mat)

    lines.append('# --- operators: bpy.ops.<id>(<properties>)')
    for mname in ('append_watch', 'compat', 'convert', 'engine', 'export',
                  'legacy_import', 'light_units', 'objects', 'selftest',
                  'sparking', 'templates', 'ui'):
        try:
            importlib.import_module('halcyon.' + mname)
        except Exception as e:                          # noqa: BLE001
            lines.append(f'# (halcyon.{mname} did not import here: {type(e).__name__})')
    ops = {}
    for mname, mod in sorted(sys.modules.items()):
        if not mname.startswith('halcyon') or mod is None or '.tests' in mname:
            continue
        for obj in vars(mod).values():
            if (isinstance(obj, type) and issubclass(obj, bpy.types.Operator)
                    and '.' in str(getattr(obj, 'bl_idname', ''))):
                ops[obj.bl_idname] = obj
    for idn in sorted(ops):
        cls = ops[idn]
        args = ', '.join(_annotations(cls))
        lines.append(f'op {idn}  "{cls.bl_label}"  ({args})')
        for name, p in _annotations(cls).items():
            lines.append(_prop_line(f'op {idn} .', name, p))

    lines.append('# --- render presets: scene.halcyon.preset = <key>, then bpy.ops.halcyon.apply_preset()')
    L = importlib.import_module('halcyon.presets.library')
    for key, p in L.PRESETS.items():
        lines.append(f'preset {key}  {p["category"]}  "{p["label"]}"')
    lines.append('# --- skies: world.halcyon.sky_preset / presets.skies.apply_sky(world, key)')
    S = importlib.import_module('halcyon.presets.skies')
    for key, p in S.SKIES.items():
        lines.append(f'sky {key}  "{p.get("label", key)}"')
    W = importlib.import_module('halcyon.presets.waters')
    lines.append('# --- waters: presets.waters.apply_water(world, key)')
    for key, p in W.WATERS.items():
        lines.append(f'water {key}  "{p.get("label", key)}"')
    T = importlib.import_module('halcyon.templates')
    lines.append('# --- material templates: bpy.ops.halcyon.material_template(template=<key>)')
    for key, p in T.TEMPLATES.items():
        lines.append(f'template {key}  {T.family_of(key)}  "{p.get("label", key)}"')

    lines.append('# --- headless dataclasses: halcyon.core.scene / halcyon.core.settings')
    import dataclasses
    SC = importlib.import_module('halcyon.core.scene')
    ST = importlib.import_module('halcyon.core.settings')
    for mod, names in ((SC, ('Light', 'Material', 'World', 'Camera', 'Scene',
                             'ObjectInfo', 'ImageBuffer', 'MeshData')),
                       (ST, ('RenderSettings',))):
        for cname in names:
            cls = getattr(mod, cname, None)
            if cls is None or not dataclasses.is_dataclass(cls):
                continue
            for f in dataclasses.fields(cls):
                d = f.default
                if d is dataclasses.MISSING:
                    d = '<factory>' if f.default_factory is not dataclasses.MISSING else '<required>'
                lines.append(f'core {cname}.{f.name}  {_short(d) if not isinstance(d, str) or not d.startswith("<") else d}')
    return lines, how


def table(repo=None, quiet=False):
    """Lines from the source when it can be found, else the bundled file."""
    if hboot.find_repo(repo):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lines, how = build_table(repo)
        return lines, how
    if os.path.isfile(BUNDLED):
        with open(BUNDLED, encoding='utf-8') as fh:
            lines = fh.read().splitlines()
        return lines, 'the bundled references/names.txt (no source tree found)'
    raise SystemExit('No Halcyon source tree and no references/names.txt.')


# ---------------------------------------------------------------- check
PATH_RX = re.compile(r'\b(scene|material|light|world|object)\.(halcyon(?:_terrain|_fur)?)\.([a-z_][a-z0-9_]*)(?![a-z0-9_*])')
SHORT_RX = re.compile(r'\b(hs|ms|ls|ws)\.([a-z_][a-z0-9_]*)\b(?!\()')
SHORT = {'hs': 'scene.halcyon', 'ms': 'material.halcyon', 'ls': 'light.halcyon',
         'ws': 'world.halcyon'}
NODE_RX = re.compile(r"\bHALCYON_[A-Za-z0-9_]+(?:Node|Socket)\b")
#: an operator id: after bpy.ops., or a bare `halcyon.name` that nothing
#: precedes (so scene.halcyon.name is not taken for one)
OP_RX = re.compile(r'(?:\bbpy\.ops\.|(?<![\w.]))halcyon\.(?!register\b|unregister\b)([a-z_0-9]+)\b(?=\(|`)')
CORE_RX = re.compile(r'\b(Light|Material|World|Camera|Scene|RenderSettings)\.([a-z_][a-z0-9_]*)\b')
KEYED_RX = re.compile(r"\b(preset|sky|water|template) `?([A-Z][A-Z0-9_]+)`?")


TICK_RX = re.compile(r'`([^`\n]+)`')
SOCK_RX = re.compile(r"(?:inputs|outputs)\[['\"]([^'\"]+)['\"]\]")
ENUM_RX = re.compile(r"['\"]([A-Z][A-Z0-9_]{2,})['\"]")
WORD_RX = re.compile(r'^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$')
UPPER_RX = re.compile(r'^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*$')


def vocabulary(lines):
    """Every leaf name, enum identifier and socket name in the table."""
    leaves, enums, socks = set(), set(), set()
    for ln in lines:
        if ln.startswith('#'):
            continue
        parts = ln.split('  ')
        head = parts[0]
        m = re.match(r'node \S+ (?:in|out) "([^"]+)"', head)
        if m:
            socks.add(m.group(1))
            continue
        words = head.split()
        if words[0] in ('preset', 'sky', 'water', 'template'):
            enums.add(words[1])
            enums.update(p for p in parts[1:] if UPPER_RX.match(p))
        elif words[0] == 'node':
            if len(words) > 2:
                leaves.add(words[2].lstrip('.'))
        elif words[0] == 'op':
            leaves.add(words[1].split('.')[-1])
            if len(words) > 2:
                leaves.add(words[2].lstrip('.'))
            for p in parts[1:]:
                if p.startswith('(') and p.endswith(')'):
                    leaves.update(a.strip() for a in p[1:-1].split(',') if a.strip())
        elif words[0] == 'core':
            leaves.add(words[1].split('.')[-1])
        else:
            leaves.add(head.split('.')[-1])
        for p in parts[1:]:
            if p.startswith('{') and p.endswith('}'):
                enums.update(p[1:-1].split('|'))
            elif p.startswith("'") and p.endswith("'"):
                enums.add(p.strip("'"))
    return leaves, enums, socks


def check(paths, repo=None, loose=False):
    lines, how = table(repo)
    have = set()
    core = {}
    for ln in lines:
        if ln.startswith('#'):
            continue
        head = ln.split('  ')[0]
        have.add(head)
        if head.startswith('core '):
            cname, field = head[5:].split('.', 1)
            core.setdefault(cname, set()).add(field)
    nodes = {h.split()[1] for h in have if h.startswith('node ')}
    ops = {h.split()[1] for h in have if h.startswith('op ')}
    leaves, enums, socks = vocabulary(lines)
    if os.path.isfile(BUNDLED):
        # sockets made in a node's init are only listed by a dump under
        # real Blender: the bundled table is one
        with open(BUNDLED, encoding='utf-8') as fh:
            socks |= vocabulary(fh.read().splitlines())[2]
    bad, odd, n = [], [], 0
    for path in paths:
        with open(path, encoding='utf-8') as fh:
            text = fh.read()
        for i, row in enumerate(text.splitlines(), 1):
            found = []
            for m in PATH_RX.finditer(row):
                found.append((f'{m.group(1)}.{m.group(2)}.{m.group(3)}', None))
            for m in SHORT_RX.finditer(row):
                found.append((f'{SHORT[m.group(1)]}.{m.group(2)}', None))
            for m in NODE_RX.finditer(row):
                found.append((m.group(0), nodes))
            for m in OP_RX.finditer(row):
                found.append(('halcyon.' + m.group(1), ops))
            for m in CORE_RX.finditer(row):
                if m.group(1) in core and '`' in row:
                    found.append((m.group(2), core[m.group(1)]))
            for m in KEYED_RX.finditer(row):
                found.append((f'{m.group(1)} {m.group(2)}', None))
            for m in SOCK_RX.finditer(row):
                # Blender's own nodes and a Coded Shader's uniforms have
                # sockets too, so an unknown one is listed, not failed
                if m.group(1) not in socks:
                    odd.append(f'{path}:{i}: socket {m.group(1)}')
            for name, pool in found:
                n += 1
                ok = (name in pool) if pool is not None else (name in have)
                if not ok:
                    bad.append(f'{path}:{i}: {name}')
            if loose:
                for m in TICK_RX.finditer(row):
                    for tok in re.split(r'[\s,/=()]+', m.group(1)):
                        tok = tok.strip('.\'":;[]')
                        if WORD_RX.match(tok) and tok not in leaves:
                            odd.append(f'{path}:{i}: word {tok}')
                        elif UPPER_RX.match(tok) and len(tok) > 2 and tok not in enums:
                            odd.append(f'{path}:{i}: value {tok}')
                for m in ENUM_RX.finditer(row):
                    if m.group(1) not in enums:
                        odd.append(f'{path}:{i}: value {m.group(1)}')
    print(f'checked {n} names in {len(paths)} file(s) against {how}')
    for b in bad:
        print('  UNKNOWN', b)
    print('all known' if not bad else f'{len(bad)} unknown')
    if loose:
        seen = sorted(set(odd))
        print(f'{len(seen)} loose tokens to check by eye (identifiers and CAPITAL '
              f'values in backticks or quotes that are no Halcyon name; '
              f'many are Blender\'s own or plain Python):')
        for o in seen:
            print('  ?', o)
    return 1 if bad else 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
        if '--' in sys.argv:                     # blender -b --python X -- args
            argv = sys.argv[sys.argv.index('--') + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', help='the Halcyon source tree')
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump')
    d.add_argument('--out')
    f = sub.add_parser('find')
    f.add_argument('words', nargs='+')
    c = sub.add_parser('check')
    c.add_argument('files', nargs='+')
    c.add_argument('--loose', action='store_true',
                   help='also list backticked identifiers and CAPITAL values that are not Halcyon names')
    a = ap.parse_args(argv)
    if a.cmd == 'dump':
        lines, how = table(a.repo)
        text = '\n'.join(lines) + '\n'
        if a.out:
            with open(a.out, 'w', encoding='utf-8') as fh:
                fh.write(text)
            print(f'{len(lines)} lines -> {a.out}  ({how})')
        else:
            sys.stdout.write(text)
        return 0
    if a.cmd == 'find':
        lines, how = table(a.repo)
        words = [w.lower() for w in a.words]
        hits = [ln for ln in lines if all(w in ln.lower() for w in words)]
        print('\n'.join(hits) if hits else f'nothing holds all of: {" ".join(a.words)}')
        return 0
    return check(a.files, a.repo, a.loose)


if __name__ == '__main__':
    sys.exit(main())
