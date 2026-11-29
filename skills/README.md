# The Halcyon skill for Claude

A skill for Claude (Claude Code, the Claude desktop app, claude.ai) that
helps someone make pictures with **Halcyon**, the retro-console-style
render engine add-on for Blender
(https://github.com/ExtCan/Blender-Halcyon-Engine). It is a separate
thing from the add-on: the add-on does not contain it, import it or need
it, and the skill carries no copy of the add-on.

Verified against **Halcyon 1.92.0** (tag `1.92`) in Blender 5.2.2.

- `halcyon/`: the skill folder (`SKILL.md`, `references/`, `scripts/`).
- `halcyon.skill`: the same folder packaged for upload.

## Installing

**claude.ai and the Claude desktop app**: upload `halcyon.skill` where
your plan manages skills (Settings > Capabilities > Skills at the time
of writing). When Claude hands you the `.skill` file in a conversation,
its card has a *Save skill* button that does the same.

**Claude Code, for all your projects**: put the folder in your personal
skills directory.

    mkdir -p ~/.claude/skills
    unzip halcyon.skill -d ~/.claude/skills        # creates ~/.claude/skills/halcyon

**Claude Code, for one project**: the same into that project's
`.claude/skills/`.

The skill loads by itself when a conversation is about Halcyon or a
period-console look in Blender; in Claude Code it can also be called by
name with `/halcyon`.

## What it needs

Halcyon itself, in one of two forms:

- the add-on installed and enabled in the Blender that Claude drives; or
- its source on disk, for the scripts and for rendering without Blender:

      git clone --branch 1.92 https://github.com/ExtCan/Blender-Halcyon-Engine
      export HALCYON_REPO=/path/to/Blender-Halcyon-Engine

  Every script also takes `--repo PATH`. The folder Blender installed
  the add-on into works as the path too. The scripts do not look round
  their own location.

Python with NumPy for the scripts; a Python with Blender's module
(`pip install bpy`) or Blender itself for the Blender-side ones.

## Keeping it true

After the engine changes, from the skill folder, with `HALCYON_REPO` set:

    python scripts/check_recipes.py --python /path/to/python-with-bpy
    python scripts/halcyon_names.py check SKILL.md references/*.md
    /path/to/python-with-bpy scripts/halcyon_names.py dump --out references/names.txt
    cd .. && rm -f halcyon.skill && zip -rq halcyon.skill halcyon -x '*/__pycache__/*' -x '*.pyc'

The first re-runs every recipe in the guides, the second checks every
Halcyon name they use against the source, the third refreshes the
bundled name table, the fourth rebuilds the upload file.
`halcyon/references/verification.md` records what was run and what was
not.
