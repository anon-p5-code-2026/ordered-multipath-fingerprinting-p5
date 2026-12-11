# Anonymity check for the release copy

Checks performed before local staging was completed:

1. No author name, institutional name, email address or student identifier appears in the staged files.
2. No local drive path, user-home path or project-specific absolute path appears in the staged files.
3. No retained `.npz`, `.npy`, `.json` result artefact or public-dataset archive is included.
4. Only analysis/figure scripts, `README.md`, `DATA_LAYOUT.md`, `requirements.txt`, `.gitignore` and this check file are staged.
5. The staged Python files pass `python -m py_compile`.
6. The copied scripts differ from the working copies only in path resolution and internal protocol comments/metadata strings. Algorithmic constants, seeds, splits, noise tiers, comparison arms and metric definitions were not changed.

Before publishing, create a fresh repository with an anonymous Git identity and push the staged files directly. Do not push from a personal account link that discloses authorship, and do not paste the personal repository URL into the manuscript.
