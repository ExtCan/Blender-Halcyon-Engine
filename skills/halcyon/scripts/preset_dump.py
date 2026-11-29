#!/usr/bin/env python3
"""List Halcyon's render presets with the settings that define each look.

    python preset_dump.py                      # every preset, one line each
    python preset_dump.py --category CONSOLE   # one shelf (see --categories)
    python preset_dump.py --show PSX           # every setting one preset writes
    python preset_dump.py --diff PSX N64       # what differs between two presets
    python preset_dump.py --categories

Needs the source tree and NumPy; no Blender. A preset is applied over
defaults (everything is reset first), so a value not listed by --show is
the engine default.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hboot                                            # noqa: E402

#: the columns of the one-line table: (heading, how to read it off the
#: settings a preset leaves behind)
COLUMNS = (
    ('size', lambda v: f"{v['resolution_x']}x{v['resolution_y']}"),
    ('scale', lambda v: '' if v['output_scale'] == 'NONE' else v['output_scale']),
    ('colour', lambda v: v['color_depth'] + ('/' + v['palette_mode'] if v['color_depth'] in ('8', '4', '1') else '')),
    ('dither', lambda v: '' if v['dither'] == 'NONE' else v['dither']),
    ('model', lambda v: v['default_model']),
    ('rate', lambda v: v['shading_rate']),
    ('texture', lambda v: v['tex_filter'] + ('' if v['tex_perspective'] else '+affine')),
    ('lights', lambda v: str(v['max_lights'])),
    ('shadow', lambda v: v['shadow_default'] if v['shadows'] else 'off'),
    ('aa', lambda v: 'none' if v['aa_mode'] == 'NONE' or v['aa_samples'] <= 1 else f"{v['aa_mode']}x{v['aa_samples']}"),
    ('fog', lambda v: v['fog_mode'] if v['fog'] else ''),
)


def values_after(L, RS, key):
    rs = RS()
    L.apply_preset(rs, key)
    return {f: getattr(rs, f) for f in rs.__dataclass_fields__}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo')
    ap.add_argument('--category')
    ap.add_argument('--categories', action='store_true')
    ap.add_argument('--show', metavar='KEY')
    ap.add_argument('--diff', nargs=2, metavar='KEY')
    a = ap.parse_args(argv)
    hboot.load(a.repo)
    from halcyon.core.settings import RenderSettings as RS
    from halcyon.presets import library as L

    if a.categories:
        for cat, label in L.CATEGORIES:
            n = sum(1 for p in L.PRESETS.values() if p['category'] == cat)
            print(f'{cat:10s} {label:20s} {n} presets')
        return 0
    for key in ([a.show] if a.show else []) + list(a.diff or []):
        if key not in L.PRESETS:
            raise SystemExit(f'no preset {key!r}; run with no arguments for the list')
    if a.show:
        p = L.PRESETS[a.show]
        print(f'{a.show}  [{p["category"]}]  {p["label"]}')
        print(p['note'])
        hint = p.get('console_node')
        if hint:
            print('console_node (what Convert to Game > From Preset builds):', hint)
        for k, v in p['settings'].items():
            print(f'  {k} = {v!r}')
        return 0
    if a.diff:
        va, vb = (values_after(L, RS, k) for k in a.diff)
        print(f'{"setting":28s} {a.diff[0]:>22s} {a.diff[1]:>22s}')
        for k in va:
            if va[k] != vb[k]:
                print(f'{k:28s} {va[k]!r:>22} {vb[k]!r:>22}')
        return 0

    rows = []
    for cat, label in L.CATEGORIES:
        if a.category and a.category.upper() != cat:
            continue
        for key, p in L.PRESETS.items():
            if p['category'] != cat:
                continue
            v = values_after(L, RS, key)
            rows.append([key, cat, p['label']] + [fn(v) for _h, fn in COLUMNS])
    if not rows:
        raise SystemExit(f'no presets in category {a.category!r}; see --categories')
    heads = ['key', 'category', 'label'] + [h for h, _f in COLUMNS]
    widths = [max(len(str(r[i])) for r in rows + [heads]) for i in range(len(heads))]
    for r in [heads] + rows:
        print('  '.join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())
    print(f'{len(rows)} presets')
    return 0


if __name__ == '__main__':
    sys.exit(main())
