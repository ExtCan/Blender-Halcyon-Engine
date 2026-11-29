# Claude skills for Halcyon

`halcyon/` is a skill for Claude (Claude Code, the Claude desktop app,
claude.ai): a folder of instructions, reference notes and scripts that
lets Claude help someone make pictures with Halcyon without re-reading
the README and the changelog each time. It is documentation for an
assistant; the add-on does not import or need it.

- `halcyon/SKILL.md`: what loads when the skill triggers.
- `halcyon/references/`: one tested guide per feature, loaded on demand.
- `halcyon/scripts/`: helpers Claude runs (name lookup, preset table,
  headless and in-Blender renders, a re-run of every recipe).
- `halcyon.skill`: the same folder zipped for upload.

## Installing

**Claude Code**, for this repository only: nothing to do beyond making
the folder visible as a project skill:

    mkdir -p .claude/skills && ln -s ../../skills/halcyon .claude/skills/halcyon

(or copy the folder there, if symlinks are awkward on your system).

**Claude Code**, for every project of yours:

    mkdir -p ~/.claude/skills && cp -r skills/halcyon ~/.claude/skills/halcyon

**claude.ai and the desktop app**: upload `skills/halcyon.skill` where
your plan manages skills (Settings > Capabilities > Skills at the time
of writing). When Claude hands you the `.skill` file in a conversation,
its card has a *Save skill* button that does the same.

The skill then loads by itself when a conversation is about Halcyon or a
period-console look in Blender; in Claude Code it can also be called by
name with `/halcyon`.

The scripts look for the add-on's source tree: they find it when the
skill lives inside this repository, and otherwise through `--repo PATH`
or the `HALCYON_REPO` environment variable.

## Keeping it true

The skill was written against 1.92.0. After the engine changes:

    python skills/halcyon/scripts/check_recipes.py --python /path/to/python-with-bpy
    python skills/halcyon/scripts/halcyon_names.py check skills/halcyon/SKILL.md skills/halcyon/references/*.md
    python-with-bpy skills/halcyon/scripts/halcyon_names.py dump --out skills/halcyon/references/names.txt
    (cd skills && rm -f halcyon.skill && zip -rq halcyon.skill halcyon -x '*/__pycache__/*' -x '*.pyc')

The first re-runs every recipe in the guides (the Blender ones need a
Python with `bpy`, for example `pip install bpy`), the second checks
every Halcyon name the guides use against the source, the third
refreshes the bundled name table, the fourth rebuilds the upload file.
`halcyon/references/verification.md` records what was run and what was
not.
