# -*- coding: utf-8 -*-
"""P5-E2b｜garage 只读统计派生：paired bootstrap CI / 逐点胜负比 / 误差 CDF。

只读 results/fingerprint/p5g7_predictions.npz 等 5 个冻结输入，不重跑定位、不改任何冻结工件。
纯 numpy + json；本机 CPU；输出只写 results/fingerprint/p5e2b_*。
"""
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PRED = os.path.join(ROOT, 'results', 'fingerprint', 'p5g7_predictions.npz')
T50 = os.path.join(ROOT, 'results', 'fingerprint', 't50_p5_q2_upgrade.json')
CROSS = os.path.join(ROOT, 'results', 'fingerprint', 'p5g7_cross_scene.json')
E2 = os.path.join(ROOT, 'results', 'fingerprint', 'p5e2_dual_p90_derived.json')
PDP = os.path.join(ROOT, 'deliverables', '07_PDP_地下车库_Sionna', 'pdp_garage.npz')

OUT_JSON = os.path.join(ROOT, 'results', 'fingerprint', 'p5e2b_ci_derived.json')
OUT_MAN = os.path.join(ROOT, 'results', 'fingerprint', 'p5e2b_manifest.json')
OUT_LOG = os.path.join(ROOT, 'results', 'fingerprint', 'p5e2b_run.log')

B = 10000
SEED = 20261206
TIERS = ['clean', 'L1', 'L2']
ARMS = ['rssi', 'raw_euclid', 'raw_cosine', 'dtw', 'first_path', 'full']
P90_METHOD = 'linear'

# 参考哈希（冻结来源，逐项写明出处）
REF_HASH = {
    'results/fingerprint/p5g7_predictions.npz': (
        '8e3855b6c0e15e5b90e326ec63d22fe0d0c124562e2c9dbd011931c5abdbf0a8',
        'retained project manifest'),
    'results/fingerprint/t50_p5_q2_upgrade.json': (
        '7c112a26e2f5e66cbe5836df13d02e28f823d284cd00719f361236149157d205',
        'p5g7_manifest.json inputs_sha256 / p5e2_manifest.json'),
    'results/fingerprint/p5g7_cross_scene.json': (
        'e65c5059855900b932bad22e078c429195dd3f135b5ebf1831de745795fc5e14',
        'p5e2_dual_p90_derived.json inputs_sha256'),
    'results/fingerprint/p5e2_dual_p90_derived.json': (
        '22430bdf260ce9ca738000c74e82cbcaba04e2b400cb91f0476ddc237baa485d',
        'retained project verification record'),
    'deliverables/07_PDP_地下车库_Sionna/pdp_garage.npz': (
        'b487206e2e166ad7514a4ef8bd4c62106fe6a60dac7aad069496a76777fbb01f',
        'p5g7_manifest.json inputs_sha256'),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT).replace('\\', '/')


def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def q90(x):
    return float(np.percentile(x, 90, method=P90_METHOD))


def med(x):
    return float(np.median(x))


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    if any(os.path.exists(p) for p in (OUT_JSON, OUT_MAN, OUT_LOG)):
        sys.stderr.write('P5-E2b stopped: output file already exists; refusing to overwrite\n')
        sys.exit(2)

    paths = {'results/fingerprint/p5g7_predictions.npz': PRED,
             'results/fingerprint/t50_p5_q2_upgrade.json': T50,
             'results/fingerprint/p5g7_cross_scene.json': CROSS,
             'results/fingerprint/p5e2_dual_p90_derived.json': E2,
             'deliverables/07_PDP_地下车库_Sionna/pdp_garage.npz': PDP}
    cur = {k: sha256_file(v) for k, v in paths.items()}
    hash_rows = {k: {'sha256': cur[k], 'reference': REF_HASH[k][0],
                     'reference_source': REF_HASH[k][1],
                     'match': cur[k] == REF_HASH[k][0]} for k in paths}
    g1_hash = all(r['match'] for r in hash_rows.values())

    # ---- 读取与 G1 结构检查 ----
    z = np.load(PRED)
    keys = sorted(z.files)
    err = {t: {a: z[f'err_{t}_{a}'].astype(np.float64) for a in ARMS} for t in TIERS}
    test_idx = z['test_idx'].astype(np.int64)
    db_idx = z['db_idx'].astype(np.int64)
    struct_ok = (len(keys) == 38 and test_idx.shape == (480,) and db_idx.shape == (1920,)
                 and all(len(err[t][a]) == 480 for t in TIERS for a in ARMS))
    g1 = bool(g1_hash and struct_ok)

    cross = json.load(open(CROSS, encoding='utf-8'))

    # ---- G2 复现（median/P90 逐格） ----
    g2_rows = []
    g2_ok = True
    for t in TIERS:
        for a in ARMS:
            m, p = med(err[t][a]), q90(err[t][a])
            arm_frozen = cross['arms'][t][a]
            dual = cross['dual_baseline_p90'][t].get('per_arm', {}).get(a)
            row = {'tier': t, 'arm': a, 'median': m, 'p90': p,
                   'arms_json_median': arm_frozen['median'], 'arms_json_p90': arm_frozen['p90'],
                   'arms_json_match': (abs(m - arm_frozen['median']) <= 0.01
                                       and abs(p - arm_frozen['p90']) <= 0.01)}
            if dual is not None:
                row['dual_json_median'] = dual['median']
                row['dual_json_p90'] = dual['p90']
                row['dual_json_match'] = (abs(m - dual['median']) <= 0.01
                                          and abs(p - dual['p90']) <= 0.01)
            else:
                row['dual_json_median'] = None
                row['dual_json_p90'] = None
                row['dual_json_match'] = None
            g2_rows.append(row)
            if row['dual_json_match'] is False:
                g2_ok = False
    g2 = bool(g2_ok)

    # ---- G3 空洞掩码 ----
    with np.load(PDP) as zp:
        n_paths = zp['n_paths']
    N = n_paths.reshape(48, 2400)
    holes = (N[:, test_idx] == 0).sum(axis=0).astype(int)
    n_g0 = int((holes <= 4).sum())
    n_g1s = int((holes == 5).sum())
    n_g2s = int((holes >= 47).sum())
    n_mid = int(((holes >= 6) & (holes <= 46)).sum())
    g3 = bool(n_g0 == 447 and n_g1s == 1 and n_g2s == 32 and n_mid == 0)
    g0_idx = np.where(holes <= 4)[0]
    g2_idx = np.where(holes >= 47)[0]

    # ---- paired bootstrap ----
    rng = np.random.default_rng(SEED)
    diffs = {}
    for name in ('dtw_minus_rssi', 'dtw_minus_full'):
        diffs[name] = {t: {'median': np.empty(B), 'p90': np.empty(B), 'win': np.empty(B)}
                       for t in TIERS}
    g0_p90 = {t: np.empty(B) for t in TIERS}
    win_all = {t: np.empty(B) for t in TIERS}
    win_g0 = {t: np.empty(B) for t in TIERS}
    win_g2 = {t: np.empty(B) for t in TIERS}
    for b in range(B):
        ii = rng.integers(0, 480, 480)
        for t in TIERS:
            d, r, f = err[t]['dtw'][ii], err[t]['rssi'][ii], err[t]['full'][ii]
            diffs['dtw_minus_rssi'][t]['median'][b] = med(d) - med(r)
            diffs['dtw_minus_rssi'][t]['p90'][b] = q90(d) - q90(r)
            diffs['dtw_minus_rssi'][t]['win'][b] = float(np.mean(d < r))
            diffs['dtw_minus_full'][t]['median'][b] = med(d) - med(f)
            diffs['dtw_minus_full'][t]['p90'][b] = q90(d) - q90(f)
            win_all[t][b] = float(np.mean(d < r))
        jj = g0_idx[rng.integers(0, len(g0_idx), len(g0_idx))]
        for t in TIERS:
            d, r = err[t]['dtw'][jj], err[t]['rssi'][jj]
            g0_p90[t][b] = q90(d) - q90(r)
            win_g0[t][b] = float(np.mean(d < r))
        kk = g2_idx[rng.integers(0, len(g2_idx), len(g2_idx))]
        for t in TIERS:
            d, r = err[t]['dtw'][kk], err[t]['rssi'][kk]
            win_g2[t][b] = float(np.mean(d < r))

    def ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5], method='linear')
        return [float(lo), float(hi)]

    comp = {'dtw_minus_rssi': {}, 'dtw_minus_full': {}, 'g0_dtw_minus_rssi_p90': {}}
    for t in TIERS:
        d, r, f = err[t]['dtw'], err[t]['rssi'], err[t]['full']
        comp['dtw_minus_rssi'][t] = {
            'median_diff': med(d) - med(r), 'median_ci': ci(diffs['dtw_minus_rssi'][t]['median']),
            'p90_diff': q90(d) - q90(r), 'p90_ci': ci(diffs['dtw_minus_rssi'][t]['p90']),
            'win_ratio': float(np.mean(d < r)),
            'win_ratio_ci': ci(diffs['dtw_minus_rssi'][t]['win']),
        }
        comp['dtw_minus_full'][t] = {
            'median_diff': med(d) - med(f), 'median_ci': ci(diffs['dtw_minus_full'][t]['median']),
            'p90_diff': q90(d) - q90(f), 'p90_ci': ci(diffs['dtw_minus_full'][t]['p90']),
        }
        dd, rr = d[g0_idx], r[g0_idx]
        comp['g0_dtw_minus_rssi_p90'][t] = {
            'p90_diff': q90(dd) - q90(rr), 'p90_ci': ci(g0_p90[t]),
            'n': int(len(g0_idx)),
        }

    def win_group(idx, win_store):
        out = {}
        for t in TIERS:
            d, r = err[t]['dtw'][idx], err[t]['rssi'][idx]
            out[t] = {'n': int(len(idx)), 'dtw_wins': int(np.sum(d < r)),
                      'ties': int(np.sum(d == r)), 'ratio': float(np.mean(d < r)),
                      'ratio_ci': ci(win_store[t])}
        return out

    win_ratio = {'all_480': win_group(np.arange(480), win_all),
                 'g0_447': win_group(g0_idx, win_g0),
                 'g2_32': win_group(g2_idx, win_g2)}

    # ---- CDF 分位 ----
    qs = {'p50': 50, 'p75': 75, 'p90': 90, 'p95': 95, 'p99': 99}
    cdf = {}
    for t in TIERS:
        cdf[t] = {}
        for a in ('rssi', 'dtw', 'full'):
            x = err[t][a]
            cdf[t][a] = {k: float(np.percentile(x, v, method=P90_METHOD)) for k, v in qs.items()}
            cdf[t][a]['max'] = float(np.max(x))

    # ---- G4 ----
    all_ci = []
    for name in comp:
        for t in TIERS:
            all_ci += comp[name][t]['p90_ci']
            if 'median_ci' in comp[name][t]:
                all_ci += comp[name][t]['median_ci']
    finite = all(np.isfinite(v) for v in all_ci)
    wide = all(hi > lo for lo, hi in zip(all_ci[0::2], all_ci[1::2]))
    present = all(len(comp[n]) == 3 for n in comp)
    no_nan = all(np.all(np.isfinite(err[t][a])) for t in TIERS for a in ARMS)
    g4 = bool(B == 10000 and SEED == 20261206 and finite and wide and present and no_nan)

    gates = {'G1_inputs': g1, 'G2_reproduction': g2, 'G3_mask': g3, 'G4_self_consistency': g4}
    stopped = [k for k, v in gates.items() if not v]
    exit_code = 0 if not stopped else 1

    result = {
        'task': 'P5-E2b', 'kind': 'read_only_derived',
        'synthetic': True, 'no_real_measurement': True,
        'run_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'python': platform.python_version(), 'numpy': np.__version__,
        'host': 'local', 'cpu_only': True,
        'inputs_sha256': hash_rows,
        'inputs_hash_all_match': g1_hash,
        'gates': gates, 'gate_details': {
            'G1': {'hash_all_match': g1_hash, 'n_keys': len(keys), 'n_test': int(len(test_idx)),
                   'n_db': int(len(db_idx)), 'struct_ok': struct_ok},
            'G2': {'n_cells_checked': len(g2_rows), 'cells': g2_rows},
            'G3': {'n_frames': 480, 'G0': n_g0, 'G1_single': n_g1s, 'G2': n_g2s, 'mid': n_mid},
            'G4': {'B': B, 'seed': SEED, 'ci_finite': finite, 'ci_positive_width': wide,
                   'comparisons_present': present, 'no_nan_inf': no_nan},
        },
        'bootstrap': {'B': B, 'seed': SEED, 'rng': 'numpy.random.default_rng(20261206)',
                      'resample': 'row-wise, pairing preserved',
                      'order': 'main 480 → G0 447(within G0) → G2 32(within G2), same rng stream',
                      'p90_method': P90_METHOD},
        'mask_holes': {'definition': 'N=n_paths.reshape(48,2400); holes[i]=(N[:,test_idx[i]]==0).sum()',
                       'G0_holes_le4': n_g0, 'single_holes_eq5': n_g1s,
                       'G2_holes_ge47': n_g2s, 'holes_6_to_46': n_mid,
                       'breakdown_0': int((holes == 0).sum()),
                       'breakdown_1_4': int(((holes >= 1) & (holes <= 4)).sum())},
        'comparisons': comp,
        'win_ratio_groups': win_ratio,
        'cdf': cdf,
        'e1_outcome_unchanged': 'not_positive',
        'stopped_reason': None if not stopped else 'gate failed: ' + ','.join(stopped),
        'exit_code': exit_code,
        'elapsed_s': round(time.time() - t0, 3),
        'boundary': 'read-only derived statistics; no rerun, no frozen artifact modified, '
                    'no change to criteria/thresholds/e1_outcome; CI not used to overturn E1',
    }
    write_json(OUT_JSON, result)

    script_sha = sha256_file(os.path.abspath(__file__))
    manifest = {
        'task': 'P5-E2b', 'kind': 'read_only_derived',
        'authority': 'Frozen P5-E2b read-only derivation protocol described in the manuscript',
        'host': 'local', 'cpu_only': True,
        'frozen_at': result['run_at'],
        'python': platform.python_version(), 'numpy': np.__version__,
        'inputs_sha256': cur, 'inputs_sha256_reference': {k: REF_HASH[k][0] for k in REF_HASH},
        'script_sha256': {'out/p5e2b_ci_derived.py': script_sha},
        'B': B, 'seed': SEED, 'p90_method': P90_METHOD,
        'gates': gates, 'exit_code': exit_code, 'stopped_reason': result['stopped_reason'],
        'no_overwrite': True,
        'outputs': ['results/fingerprint/p5e2b_ci_derived.json',
                    'results/fingerprint/p5e2b_manifest.json',
                    'results/fingerprint/p5e2b_run.log'],
        'boundary': result['boundary'],
    }
    write_json(OUT_MAN, manifest)

    line = (f"P5-E2b G1={'PASS' if g1 else 'FAIL'} G2={'PASS' if g2 else 'FAIL'} "
            f"G3={'PASS' if g3 else 'FAIL'} G4={'PASS' if g4 else 'FAIL'} "
            f"B={B} seed={SEED} halted={result['stopped_reason']} "
            f"elapsed={result['elapsed_s']}s exit={exit_code}")
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write(line + '\n')
    print(line, flush=True)
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
