# Expected retained-data layout

The following files are **not** included in this repository. They are retained result artefacts and ray-traced inputs. Requests for access are handled according to the data-availability statement in the manuscript.

```text
deliverables/
  06_PDP_单层商场_Sionna/
    pdp_mall.npz
  07_PDP_地下车库_Sionna/
    pdp_garage.npz
    pdp_meta.json

results/fingerprint/
  t48_uot_robustness.json
  t50_p5_q2_upgrade.json
  t50_manifest.json
  p5g7_cross_scene.json
  p5g7_manifest.json
  p5g7_predictions.npz
  p5e2_dual_p90_derived.json
  p5e2b_ci_derived.json
  p5e2b_manifest.json
  p5s1/
    p5s1_a_bias.json
    p5s1_b_gate.json
    p5s1_c_dropout.json
    p5s1_d_stability.json
```

Scripts that generate or verify derived artefacts write their outputs under `results/fingerprint/`. These generated outputs are ignored by Git so that retained data are not accidentally uploaded.
