---
name: ce-skill-creator
description: >
  Create or refactor skills with precise triggers, reusable assets and references,
  and deterministic generated-index verification.
model: haiku
---
<!-- Generated from skills/ce-skill-creator/SKILL.md by scripts/quality/sync_skill_packages.py; do not edit. -->

# CE Skill Creator

Use this skill to add new skills or upgrade weak existing skills.

## Core asset

- `assets/skill_template.md` - canonical scaffold for new/refactored skills.
- `assets/description_style_guide.md` - strict frontmatter description rules.
- `assets/trigger_phrase_reference_template.md` - template for extracted trigger
  phrase references.

## Recommended sequence

1. Check the generated skill index and related skills to confirm the need is a
    distinct, reusable workflow. Improve an existing skill when it already
    covers the need; do not create a duplicate.
2. Run `ce-skill-audit` when its findings will answer a specific unresolved
    question or materially inform a substantial refactor. Do not require a full
    audit before and after every skill change.
3. Create/refactor the target skill using the template asset.
4. Add support files only when they provide reusable material:
- `assets/` for templates/checklists/snippets
- `references/` for embedded standards/ADR extracts
- `scripts/` for deterministic scaffolding helpers, documented with interpreter
  invocation such as `python skills/<name>/scripts/x.py`

5. Tighten trigger wording in `description` to avoid overlap.
6. If a legacy skill has phrase-heavy descriptions, move those trigger phrases
   into `references/trigger_phrases.md` using the reference template.
7. If skill metadata or inventory changed, regenerate and verify the indexes:
```bash
make instruction-index-sync
make instruction-index-check
make skills-check
```

   Create and edit skills only under `skills/<name>/`; `make instruction-index-sync`
   also regenerates the `.claude/skills/` and `.agents/skills/` packages.

8. Run strict description quality check when a trigger description changed:

```bash
pwsh skills/ce-skill-audit/scripts/check_skill_description_quality.ps1
```

## Refactor policy for poor skills

When hardening an existing skill, preserve intent but fix structure:

- add/repair YAML frontmatter
- clarify activation cues
- separate long static content into assets/references
- add explicit output and validation expectations

## Output contract

For each created/refactored skill, provide:

1. skill name + path
2. trigger description summary
3. any added assets, references, or scripts
4. generated index verification results

## Constraints

- Keep changes CE-first and repository-specific.
- Do not add evaluation-focused skill families in this workflow.
