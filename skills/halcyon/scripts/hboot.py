"""Make a Halcyon source tree importable as the package `halcyon`.

This skill is separate from the add-on: it does not sit in the add-on's
repository, so the tree has to be pointed at. The add-on uses relative
imports, so its folder has to be imported as a package, whatever the
folder is called on disk (a clone is usually `Blender-Halcyon-Engine`,
which is not a legal module name). `load()` registers it under the name
`halcyon` without a symlink, so `from halcyon.core import render` works
afterwards.

The tree is a clone of https://github.com/ExtCan/Blender-Halcyon-Engine
or the add-on folder Blender installed. It is looked for, in order:

1. the `repo` argument (every script's `--repo PATH`);
2. the HALCYON_REPO environment variable;
3. the current directory, the folders above it, and a folder named
   `halcyon` or `Blender-Halcyon-Engine` in any of those;
4. the places Blender installs the add-on for this user.

Never the folders round this file: where the skill is installed says
nothing about where Halcyon is.
"""
import importlib.util
import os
import sys

MARK = 'blender_manifest.toml'
NAMES = ('halcyon', 'Blender-Halcyon-Engine')


def is_repo(path):
    """True when `path` is a Halcyon source tree."""
    return (os.path.isfile(os.path.join(path, MARK))
            and os.path.isfile(os.path.join(path, 'core', 'render.py'))
            and os.path.isfile(os.path.join(path, '__init__.py')))


def _above(path):
    path = os.path.abspath(path)
    while True:
        yield path
        up = os.path.dirname(path)
        if up == path:
            return
        path = up


def installed_folders():
    """Where Blender keeps the add-on for this user, newest version first:
    the extension (`halcyon_render`) and the legacy add-on (`halcyon`)."""
    import glob
    home = os.path.expanduser('~')
    roots = [os.path.join(home, '.config', 'blender'),
             os.path.join(home, 'Library', 'Application Support', 'Blender'),
             os.path.join(os.environ.get('APPDATA', ''), 'Blender Foundation', 'Blender')]
    out = []
    for root in roots:
        for ver in sorted(glob.glob(os.path.join(root, '*')), reverse=True):
            out.append(os.path.join(ver, 'extensions', 'user_default', 'halcyon_render'))
            out.append(os.path.join(ver, 'scripts', 'addons', 'halcyon'))
    return out


def find_repo(repo=None):
    """The source tree's folder, or None. A path that was given and is
    not a tree is an error, not a reason to look elsewhere."""
    for given, what in ((repo, '--repo'), (os.environ.get('HALCYON_REPO'), 'HALCYON_REPO')):
        if given:
            if not is_repo(given):
                raise SystemExit(f'{what}={given} is not a Halcyon source tree '
                                 f'(no {MARK} with core/render.py beside it).')
            return os.path.abspath(given)
    tried = []
    for folder in _above(os.getcwd()):
        tried.append(folder)
        tried.extend(os.path.join(folder, n) for n in NAMES)
    tried.extend(installed_folders())
    for path in tried:
        if is_repo(path):
            return os.path.abspath(path)
    return None


def load(repo=None):
    """Register the tree as the package `halcyon`; returns its folder.

    Safe to call twice. Raises SystemExit with a plain sentence when no
    tree is found, since every script in this folder needs one.
    """
    have = sys.modules.get('halcyon')
    if have is not None and getattr(have, '__path__', None):
        return os.path.abspath(list(have.__path__)[0])
    root = find_repo(repo)
    if root is None:
        raise SystemExit(
            'Halcyon source tree not found. Clone '
            'https://github.com/ExtCan/Blender-Halcyon-Engine (git clone '
            '--branch 1.92 for the version this skill was verified against) '
            'and pass --repo PATH or set HALCYON_REPO to the clone, or to '
            'the add-on folder Blender installed.')
    spec = importlib.util.spec_from_file_location(
        'halcyon', os.path.join(root, '__init__.py'),
        submodule_search_locations=[root])
    mod = importlib.util.module_from_spec(spec)
    sys.modules['halcyon'] = mod
    spec.loader.exec_module(mod)
    return root


def version(root):
    """The add-on version as written in the manifest, e.g. '1.92.0'."""
    with open(os.path.join(root, MARK), encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('version'):
                return line.split('=', 1)[1].strip().strip('"\'')
    return '?'


def have_blender():
    """True when the real `bpy` module can be imported here."""
    try:
        import bpy
        return hasattr(bpy, 'app') and hasattr(bpy.app, 'version_string')
    except Exception:                                   # noqa: BLE001
        return False
