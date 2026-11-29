#!/usr/bin/env python3
"""Run every recipe printed in the skill's reference files.

    python check_recipes.py                 # all of them
    python check_recipes.py lights worlds   # only files whose name holds a word
    python check_recipes.py --list
    python check_recipes.py --python /path/to/python-with-bpy

A recipe is a fenced python block whose first line is a marker:

    # recipe: bpy-base        the Blender preamble (blender-python.md)
    # recipe: bpy             runs after the preamble, in real Blender
    # recipe: headless-base   the no-Blender preamble (headless.md)
    # recipe: headless        runs after that preamble, plain Python + NumPy

Each recipe runs in a process of its own, so one cannot lean on
another. `bpy` recipes need a Python that has Blender's module
(`pip install bpy`); without one they are reported as NOT RUN, never as
passed. Pictures go to a temporary folder (--keep prints it).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(os.path.dirname(HERE), 'references')
BLOCK = re.compile(r'```python\n# recipe: ([a-z-]+)\n(.*?)```', re.S)


def blocks():
    out = []
    for name in sorted(os.listdir(REFS)):
        if not name.endswith('.md'):
            continue
        with open(os.path.join(REFS, name), encoding='utf-8') as fh:
            text = fh.read()
        for n, m in enumerate(BLOCK.finditer(text), 1):
            line = text[:m.start()].count('\n') + 2
            out.append({'file': name, 'n': n, 'line': line, 'kind': m.group(1),
                        'code': m.group(2)})
    return out


def has_bpy(python):
    r = subprocess.run([python, '-c', 'import bpy; print(bpy.app.version_string)'],
                       capture_output=True, text=True)
    return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('words', nargs='*')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--python', default=sys.executable,
                    help='the Python that has bpy (default: this one)')
    ap.add_argument('--repo')
    ap.add_argument('--keep', action='store_true', help='keep the pictures')
    ap.add_argument('--verbose', action='store_true', help='print each recipe\'s output')
    a = ap.parse_args(argv)

    all_blocks = blocks()
    bases = {b['kind'][:-5]: b for b in all_blocks if b['kind'].endswith('-base')}
    todo = [b for b in all_blocks
            if not a.words or any(w in b['file'] for w in a.words)]
    if a.list:
        for b in todo:
            print(f"{b['file']}:{b['line']}  {b['kind']}")
        print(f'{len(todo)} blocks')
        return 0

    blender = has_bpy(a.python)
    print(f'bpy: {"Blender " + blender if blender else "not available in " + a.python}')
    work = tempfile.mkdtemp(prefix='halcyon_recipes_')
    env = dict(os.environ, HALCYON_SKILL_SCRIPTS=HERE, HALCYON_OUT=work,
               PYTHONWARNINGS='ignore')
    if a.repo:
        env['HALCYON_REPO'] = os.path.abspath(a.repo)
    passed = failed = skipped = 0
    for b in todo:
        kind = b['kind'].replace('-base', '')
        label = f"{b['file']}:{b['line']}"
        if kind == 'bpy' and not blender:
            print(f'NOT RUN  {label}  (needs bpy)')
            skipped += 1
            continue
        code = b['code'] if b['kind'].endswith('-base') else bases[kind]['code'] + '\n' + b['code']
        path = os.path.join(work, 'recipe.py')
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(code)
        t = time.time()
        r = subprocess.run([a.python if kind == 'bpy' else sys.executable, path],
                           capture_output=True, text=True, env=env, cwd=work)
        ok = r.returncode == 0
        print(f'{"ok      " if ok else "FAILED  "} {label}  {b["kind"]}  {time.time() - t:.1f}s')
        if not ok or a.verbose:
            tail = (r.stdout + r.stderr).strip().splitlines()
            for ln in (tail if a.verbose else tail[-12:]):
                print('    ' + ln)
        passed += ok
        failed += not ok
    print(f'{passed} passed, {failed} failed, {skipped} not run')
    if a.keep:
        print('pictures in', work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
