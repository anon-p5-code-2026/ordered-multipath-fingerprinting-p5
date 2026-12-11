# Anonymous code release for the P5 manuscript

This repository contains the analysis code used for the reported P5 results and figures. It is prepared for anonymous peer review. The code does **not** contain the retained result files or the ray-traced PDP inputs, because those files are not publicly archived.

## Contents

- `out/t48_uot_robustness.py` — T48 UOT/order-based robustness analysis.
- `out/t50_p5_q2_upgrade.py` — multi-baseline T50 analysis and ablations.
- `out/p5g7_cross_scene.py` — garage/mall cross-scene evaluation and prediction export.
- `out/p5e2_dual_p90_derive.py` — read-only dual-baseline P90 derivation.
- `out/p5e2b_ci_derived.py` — paired bootstrap intervals and win-rate derivation.
- `out/p5_s1_bias_gate_stability.py` — bias, gate, dropout and split-stability checks.
- `out/p5_bl1_cc_dtw_lite.py` — CC-DTW-lite amplitude baseline.
- `out/p5_trunc1_offset.py` — delay-support boundary check.
- `out/*_verify_independent.py` — independent checks of derived JSON artefacts.
- `make_figures.py` — figure regeneration from the retained result files.

Only path resolution and internal protocol comments were de-identified in the copied scripts. Algorithmic constants, data splits, seeds, metrics and comparison arms were not changed.

## Environment

The frozen P5-G7 manifest records Python 3.10.12, NumPy 2.2.6 and SciPy 1.15.3. The minimum requirements are listed in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data layout

The input files are not distributed. To rerun the analysis, place them in the same relative layout described in `DATA_LAYOUT.md`:

```text
deliverables/06_PDP_单层商场_Sionna/pdp_mall.npz
deliverables/07_PDP_地下车库_Sionna/pdp_garage.npz
deliverables/07_PDP_地下车库_Sionna/pdp_meta.json
```

Some derivation and verification scripts also read retained JSON/NPZ files under `results/fingerprint/`. Those files are likewise not distributed and are available only on reasonable request, subject to the applicable data-sharing permissions.

## Typical commands

Run from the repository root. The commands below assume the retained input files have been placed according to `DATA_LAYOUT.md`.

```bash
python out/t48_uot_robustness.py
python out/t50_p5_q2_upgrade.py
python out/p5g7_cross_scene.py
python out/p5e2_dual_p90_derive.py
python out/p5e2b_ci_derived.py
python out/p5_s1_bias_gate_stability.py --run
python out/p5_bl1_cc_dtw_lite.py
python out/p5_trunc1_offset.py
python make_figures.py
```

Some scripts support `--hash-only` or verification modes. Use `--help` where available.

## Boundary

This release supports reproducibility of the reported computations. It does not claim that the ray-traced PDP data are public, and it does not include any external dataset that was blocked or not used in the manuscript. Reported values in the manuscript remain those in the frozen result artefacts.
