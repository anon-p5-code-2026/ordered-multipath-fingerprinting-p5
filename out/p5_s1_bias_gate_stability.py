# -*- coding: utf-8 -*-
"""P5-S1：系统偏置不变性 / 无泄漏门控回退 / 受控链路丢弃 / 多划分稳定性。

描述性机制验证与缓解扩展单；不设通过判据、不翻 E1 案、不改投稿资格。
唯一复用链 out/p5g7_cross_scene.py（只 import，不调用其 main()）。
本机纯 numpy/scipy，零 GPU。

Usage (cwd = repository root):
  python out/p5_s1_bias_gate_stability.py --run
  python out/p5_s1_bias_gate_stability.py --hash-only
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'out'))
os.chdir(ROOT)

import p5g7_cross_scene as G7                                    # noqa: E402
from p5g7_cross_scene import (                                   # noqa: E402
    K_MAX, NQ, KNN_K, SPLIT_SEED, TEST_FRAC, NOISE, NOISE_SEED,
    TRUNC_DB, LAMBDA_DROP, BETA_PI, DELTA_GRID, PRESCREEN_N, K_MAIN,
    RSS_MISSING, ARMS, load_pdp, frames, rss, raw_pdp, fp_aligned,
    run_level, build_prep, anchor_dists, dtw_shortlist, knn_pred,
    shortlist, metrics, std_fit, zs, gate_s2)

OUT = os.path.join(ROOT, 'results', 'fingerprint', 'p5s1')
PREFIX = 'p5s1_'
PDP_MALL = os.path.join(ROOT, 'deliverables', '06_PDP_单层商场_Sionna', 'pdp_mall.npz')
PDP_GARAGE = os.path.join(ROOT, 'deliverables', '07_PDP_地下车库_Sionna', 'pdp_garage.npz')
META_GARAGE = os.path.join(ROOT, 'deliverables', '07_PDP_地下车库_Sionna', 'pdp_meta.json')
FP = os.path.join(ROOT, 'results', 'fingerprint')
INPUT_FILES = [
    'out/p5g7_cross_scene.py', 'out/t50_p5_q2_upgrade.py', 'out/p5e2b_ci_derived.py',
    'deliverables/06_PDP_单层商场_Sionna/pdp_mall.npz',
    'deliverables/07_PDP_地下车库_Sionna/pdp_garage.npz',
    'deliverables/07_PDP_地下车库_Sionna/pdp_meta.json',
    'results/fingerprint/t50_p5_q2_upgrade.json',
    'results/fingerprint/p5g7_cross_scene.json',
    'results/fingerprint/p5g7_predictions.npz',
    'results/fingerprint/p5e2b_ci_derived.json',
    'results/fingerprint/p5e2b_manifest.json',
]

# ---- 本单预注册网格（写死，不改） ----
B_GRID = [0, 50, 100]                 # ns，共同时钟偏置
SIGMA_GRID = [0, 3, 6]                # dB，逐链路增益
SCENE_IDS = {'garage': 1, 'mall': 2}
LEVEL_IDS = {'clean': 0, 'L1': 1, 'L2': 2}
TAU_GRID = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]
CV_MEDIAN_MARGIN = 0.10
FOLD_SEED = 20261208
C_K_GRID = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
C_SEED_BASE = 30001
C_REPEATS = 5
D_SPLIT_SEEDS = [20261201, 20261202, 20261203, 20261204, 20261205]
D_NOISE_SEEDS = {'L1': [11 + i for i in range(5)], 'L2': [22 + i for i in range(5)]}
B_CV_LEVEL = 'clean'
C_LEVEL = 'clean'
D_SCENE = 'garage'
INPUT_HASHES = {}
LOG_FH = None


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S') + '  ' + str(msg)
    print(line, flush=True)
    if LOG_FH is not None:
        LOG_FH.write(line + '\n')
        LOG_FH.flush()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def jdump(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def jload(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def med(x):
    return float(np.median(x))


def p90(x):
    return float(np.percentile(x, 90))


def seed_b(scene, B):
    return 41000 + 100 * SCENE_IDS[scene] + B // 50


def seed_g(scene, sg):
    return 42000 + 100 * SCENE_IDS[scene] + sg // 3


def nvalid(data, idx):
    return (data['npaths'].reshape(data['A'], -1)[:, idx] > 0).sum(0).astype(int)


def inject(data, te_idx, B_ns, sigma_g, sb, sg_seed):
    """查询侧注入：先 b(tau, 全径, 不 clamp)，再 g(pwr, 仅有效径)。"""
    tau2 = data['tau'].copy()
    pwr2 = data['pwr'].copy()
    A, K = data['A'], data['K']
    if B_ns > 0:
        b = np.random.default_rng(sb).uniform(-B_ns, B_ns, len(te_idx)).astype(np.float32)
        tau2.reshape(A, -1, K)[:, te_idx, :] += b[None, :, None]
    if sigma_g > 0:
        g = np.random.default_rng(sg_seed).normal(0.0, sigma_g, A).astype(np.float32)
        pf = pwr2.reshape(A, -1, K)
        sub = pf[:, te_idx, :]
        m = sub > -199.0
        sub[m] += np.broadcast_to(g[:, None, None], sub.shape)[m]
        pf[:, te_idx, :] = sub
    d = dict(data)
    d['tau'] = tau2
    d['pwr'] = pwr2
    return d


def drop_links(data, te_idx, anchors):
    pwr2 = data['pwr'].copy()
    A, K = data['A'], data['K']
    pf = pwr2.reshape(A, -1, K)
    for a in anchors:
        pf[a, te_idx, :] = -200.0
    d = dict(data)
    d['pwr'] = pwr2
    return d


def query_feats(data, te_idx, level, noise_seed=None):
    ps, ds, dr = NOISE[level]
    sd = 0 if level == 'clean' else (NOISE_SEED[level] if noise_seed is None else noise_seed)
    Q, P, M = frames(data, te_idx, ps, ds, dr, sd)
    R = rss(data, te_idx, ps, ds, dr, sd)
    return Q, P, M, R


def d_rssi_of(Rq, prep):
    _, _, _, Rd, _, _, rmu, rsd, _, _, _, _ = prep
    return cdist(zs(Rq, rmu, rsd), zs(Rd, rmu, rsd), 'euclidean')


def shortlist_overlap(k1, k2):
    hit = (k1[:, :, None] == k2[:, None, :]).any(-1).sum(1)
    return float(hit.mean() / k1.shape[1])


def run_sel(data, db_idx, te_idx, level, db_xy, te_xy, prep, want, noise_seed=None):
    """run_level 的子集版本：只算 want 中的臂，运算顺序与原实现一致。"""
    ps, ds, dr = NOISE[level]
    sd = 0 if level == 'clean' else (NOISE_SEED[level] if noise_seed is None else noise_seed)
    A = data['A']
    Qq, Pq, Mq = frames(data, te_idx, ps, ds, dr, sd)
    Rq = rss(data, te_idx, ps, ds, dr, sd)
    Qd, Pd, Md, Rd, Fd_raw, Fd_fp, rmu, rsd, mu_raw, sd_raw, mu_fp, sd_fp = prep
    D_rssi = cdist(zs(Rq, rmu, rsd), zs(Rd, rmu, rsd), 'euclidean')
    Dm, keep, rows = shortlist(D_rssi, K_MAIN)
    err = {}
    if 'rssi' in want:
        err['rssi'] = np.linalg.norm(knn_pred(D_rssi, db_xy) - te_xy, axis=1)
    if 'dtw' in want:
        D_dtw = dtw_shortlist(Pq, Pd, keep, rows, A)
        err['dtw'] = np.linalg.norm(knn_pred(D_dtw, db_xy) - te_xy, axis=1)
    if 'full' in want:
        D_uot = anchor_dists(Qq, Qd, Pq, Pd, Mq, Md)
        D_full = np.full_like(D_rssi, np.inf)
        D_full[rows, keep] = D_uot[rows, keep]
        err['full'] = np.linalg.norm(knn_pred(D_full, db_xy) - te_xy, axis=1)
    return err


# ============================ Step 0 冻结 ============================
def freeze_manifest():
    script_sha = sha256_file(os.path.abspath(__file__))
    inp = {rel: sha256_file(os.path.join(ROOT, rel)) for rel in INPUT_FILES}
    INPUT_HASHES.update(inp)
    man = {
        'task': 'P5-S1 系统偏置不变性 / 无泄漏门控回退 / 受控链路丢弃 / 多划分稳定性',
        'nature': 'descriptive_mechanism_and_mitigation_extension',
        'not_overwrite': True,
        'workspace_root': ROOT,
        'script': 'out/p5_s1_bias_gate_stability.py',
        'script_sha256': script_sha,
        'inputs_sha256': inp,
        'reuse_chain': 'out/p5g7_cross_scene.py (import only; main() never called)',
        'frozen_constants': {
            'K_MAX': K_MAX, 'NQ': NQ, 'KNN_K': KNN_K, 'SPLIT_SEED': SPLIT_SEED,
            'TEST_FRAC': TEST_FRAC, 'NOISE': {k: list(v) for k, v in NOISE.items()},
            'NOISE_SEED': NOISE_SEED, 'TRUNC_DB': TRUNC_DB,
            'LAMBDA_DROP': LAMBDA_DROP, 'BETA_PI': BETA_PI,
            'DELTA_GRID': [float(x) for x in DELTA_GRID],
            'PRESCREEN_N': PRESCREEN_N, 'K_MAIN': K_MAIN,
            'RSS_MISSING': RSS_MISSING, 'ARMS': list(ARMS),
        },
        'injection_rules': {
            'side': 'query/test only; DB prep always clean',
            'b': ('per test frame scalar b~U[-B,+B], B in ns; tau_q[a,idx,:] += b for all '
                  'anchors and all paths; NO clamp applied to b (negative delay allowed)'),
            'g': ('per anchor fixed scalar g_a~N(0,sigma_g^2) dB, constant across frames and '
                  'queries; added only to valid paths (pwr>-199); hole paths stay -200'),
            'order': 'b (tau) -> g (pwr) -> original per-path noise psig/dsig/drop',
            'clamp_note': ('injection layer never clamps; the reused noise path applies its own '
                           'maximum(tau+noise,0) only when dsig>0, which is unchanged from the '
                           'frozen implementation and not part of the injection rule'),
            'seeds': {
                'b': {s: {str(B): seed_b(s, B) for B in B_GRID} for s in SCENE_IDS},
                'g': {s: {str(sg): seed_g(s, sg) for sg in SIGMA_GRID} for s in SCENE_IDS},
                'note': 'b/g seeds fixed per (scene, grid value); same draw reused across levels',
            },
            'construction_expectation': ('b should be removed by centroid/first-path alignment; '
                                         'g should be removed by in-frame peak normalisation; '
                                         'rssi uses total power and is directly g-sensitive. '
                                         'These are hypotheses to test, not conclusions.'),
        },
        'module_A': {
            'scenes': ['garage', 'mall'], 'levels': list(NOISE.keys()),
            'B_grid_ns': B_GRID, 'sigma_grid_db': SIGMA_GRID,
            'grid_includes_baseline': True,
            'baseline_equal_to_S0': '(B=0,sigma=0) equals Arm S0 for the same scene/level',
            'outputs': ['six-arm median/mae/p90/n', 'dtw Q/P/m injected-vs-baseline max|delta|',
                        'D_rssi max/mean abs change', 'shortlist overlap vs baseline'],
        },
        'module_B': {
            'cv_scope': 'DB internal only; test points never used for tuning',
            'folds': 5, 'fold_seed': FOLD_SEED, 'cv_level': B_CV_LEVEL,
            'tau_grid': TAU_GRID, 'tau_role': 'pre-registered hyperparameter, NOT a gate/threshold',
            'feature': 'N_valid = count of anchors with n_paths>0 per frame (no ground truth)',
            'fallback_rule': 'N_valid < tau -> rssi estimate; else dtw estimate',
            'cv_objective': ('pooled out-of-fold P90 minimised; constraint pooled median <= '
                             'pooled pure-dtw median + %.2f m; tie -> largest tau' % CV_MEDIAN_MARGIN),
            'selection': 'single tau per scene, locked after CV, applied once to frozen test',
            'test_reporting_levels': list(NOISE.keys()),
            'strata_garage': 'G0 holes<=4 (447), single holes==5 (1), G2 holes>=47 (32)',
        },
        'module_C': {
            'scene': 'garage', 'level': C_LEVEL,
            'start_set': '432 zero-hole points within frozen 480 test set',
            'k_grid': C_K_GRID, 'seed_base': C_SEED_BASE, 'repeats': C_REPEATS,
            'rule': ('per k, rng=default_rng(30001+k); per repeat draw k anchors without '
                     'replacement; set pwr of those anchors to -200 at the 432 points; tau kept'),
            'arms': ['rssi', 'dtw'],
            'label': 'controlled link-dropout stress test; not the natural 480-point geometry',
        },
        'module_D': {
            'scene': D_SCENE, 'split_seeds': D_SPLIT_SEEDS,
            'noise_seed_table': D_NOISE_SEEDS,
            'levels': list(NOISE.keys()), 'arms': ['rssi', 'dtw', 'full'],
            'rule': 'fixed hyperparameters; re-split 2400 -> 1920/480; rebuild prep each seed',
        },
        'statistics': {
            'metrics': 'median / mae / p90 / n (metrics() from p5g7_cross_scene, 3 decimals)',
            'mean_sd': 'numpy mean and std(ddof=1) across repeats/seeds',
            'ci': 'none for this task; no bootstrap',
        },
        'gate': 'none', 'cuts': 'none', 'threshold': 'none',
        'gate_note': ('module B tau is a pre-registered CV-selected hyperparameter, not a '
                      'pass/fail threshold; no success criterion is defined anywhere'),
        'zero_gpu': True,
        'gpu_note': 'pure numpy/scipy CPU; no torch/CUDA/Sionna/server; zero real measurement',
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__,
                        'scipy': __import__('scipy').__version__,
                        'platform': platform.platform()},
        'protected': ('t48/t50/p5g7/e1/e2/e2b frozen artifacts, pdp_meta.json, other lines '
                      '(A1/A2/A3/P1/P2/P4/P6) are read-only and not modified'),
    }
    jdump(os.path.join(OUT, PREFIX + 'manifest.json'), man)
    frozen = dict(man)
    frozen['frozen'] = {
        'manifest_sha256': sha256_file(os.path.join(OUT, PREFIX + 'manifest.json')),
        'frozen_before_results': True,
        'note': 'mtime earlier than s0_repro/a_bias/b_gate/c_dropout/d_stability',
    }
    jdump(os.path.join(OUT, PREFIX + 'manifest_frozen.json'), frozen)


def verify_inputs(tag):
    cur = {rel: sha256_file(os.path.join(ROOT, rel)) for rel in INPUT_FILES}
    ok = all(cur[k] == INPUT_HASHES.get(k) for k in cur)
    log('输入校验[%s] all_match=%s' % (tag, ok))
    return ok, cur


# ============================ Arm S0 ============================
def arm_s0(gar):
    t0 = time.time()
    n_pts = gar['ny'] * gar['nx']
    perm = np.random.default_rng(SPLIT_SEED).permutation(n_pts)
    db_idx = np.sort(perm[:int(0.8 * n_pts)])
    te_idx = np.sort(perm[int(0.8 * n_pts):])
    prep = build_prep(gar, db_idx)
    frozen = jload(os.path.join(FP, 'p5g7_cross_scene.json'))
    rows = []
    for lv in NOISE:
        err, _ = run_level(gar, db_idx, te_idx, lv, gar['xy'][db_idx], gar['xy'][te_idx], prep)
        for arm in ARMS:
            got = metrics(err[arm])
            exp = frozen['arms'][lv][arm]
            rows.append(dict(level=lv, arm=arm, median=got['median'], p90=got['p90'],
                             frozen_median=exp['median'], frozen_p90=exp['p90'],
                             delta_median=got['median'] - exp['median'],
                             delta_p90=got['p90'] - exp['p90']))
    mx = max(max(abs(r['delta_median']), abs(r['delta_p90'])) for r in rows)
    bit = all(r['delta_median'] == 0 and r['delta_p90'] == 0 for r in rows)
    e1 = frozen['e1_outcome']['outcome']
    out = dict(module='S0', split_seed=SPLIT_SEED, n_db=int(len(db_idx)),
               n_test=int(len(te_idx)), per_cell=rows,
               max_abs_delta=mx, all_bit_exact=bool(bit), pass_=bool(mx <= 1e-9),
               e1_outcome_readback=e1, e1_unchanged=bool(e1 == 'not_positive'),
               elapsed_s=round(time.time() - t0, 2))
    jdump(os.path.join(OUT, PREFIX + 's0_repro.json'), out)
    log('S0 完成 max|Δ|=%s bit_exact=%s e1=%s %.1fs' % (mx, bit, e1, out['elapsed_s']))
    return out, db_idx, te_idx, prep


# ============================ 模块 A ============================
def module_a(data_by_scene, split_by_scene, prep_by_scene):
    t0 = time.time()
    res = dict(module='A', grid_B_ns=B_GRID, grid_sigma_db=SIGMA_GRID,
               levels=list(NOISE.keys()), scenes={})
    for scene, data in data_by_scene.items():
        db_idx, te_idx = split_by_scene[scene]
        prep = prep_by_scene[scene]
        db_xy, te_xy = data['xy'][db_idx], data['xy'][te_idx]
        sres = dict(n_db=int(len(db_idx)), n_test=int(len(te_idx)), levels={})
        for lv in NOISE:
            t1 = time.time()
            base_err, _ = run_level(data, db_idx, te_idx, lv, db_xy, te_xy, prep)
            base_met = {a: metrics(base_err[a]) for a in ARMS}
            Qb, Pb, Mb, Rb = query_feats(data, te_idx, lv)
            Db = d_rssi_of(Rb, prep)
            _, keep_b, _ = shortlist(Db, K_MAIN)
            cells = []
            for B in B_GRID:
                for sg in SIGMA_GRID:
                    if B == 0 and sg == 0:
                        cells.append(dict(B_ns=B, sigma_db=sg,
                                          seed_b=seed_b(scene, B), seed_g=seed_g(scene, sg),
                                          metrics=base_met,
                                          dtw_feat_maxabs={'Q': 0.0, 'P': 0.0, 'm': 0.0},
                                          D_rssi={'max_abs': 0.0, 'mean_abs': 0.0},
                                          shortlist_overlap=1.0,
                                          delta_vs_baseline={a: {'median': 0.0, 'p90': 0.0}
                                                             for a in ARMS},
                                          is_baseline=True))
                        continue
                    dinj = inject(data, te_idx, B, sg, seed_b(scene, B), seed_g(scene, sg))
                    err, _ = run_level(dinj, db_idx, te_idx, lv, db_xy, te_xy, prep)
                    met = {a: metrics(err[a]) for a in ARMS}
                    Qi, Pi, Mi, Ri = query_feats(dinj, te_idx, lv)
                    Di = d_rssi_of(Ri, prep)
                    _, keep_i, _ = shortlist(Di, K_MAIN)
                    cells.append(dict(
                        B_ns=B, sigma_db=sg, seed_b=seed_b(scene, B), seed_g=seed_g(scene, sg),
                        metrics=met,
                        dtw_feat_maxabs={
                            'Q': float(np.max(np.abs(Qi - Qb))),
                            'P': float(np.max(np.abs(Pi - Pb))),
                            'm': float(np.max(np.abs(Mi - Mb)))},
                        D_rssi={'max_abs': float(np.max(np.abs(Di - Db))),
                                'mean_abs': float(np.mean(np.abs(Di - Db)))},
                        shortlist_overlap=shortlist_overlap(keep_i, keep_b),
                        delta_vs_baseline={a: {'median': round(met[a]['median'] - base_met[a]['median'], 6),
                                               'p90': round(met[a]['p90'] - base_met[a]['p90'], 6)}
                                           for a in ARMS},
                        is_baseline=False))
            sres['levels'][lv] = dict(baseline=base_met, cells=cells,
                                      elapsed_s=round(time.time() - t1, 1))
            log('A %s %s 完成 %.1fs' % (scene, lv, time.time() - t1))
        res['scenes'][scene] = sres
    res['elapsed_s'] = round(time.time() - t0, 1)
    jdump(os.path.join(OUT, PREFIX + 'a_bias.json'), res)
    log('模块 A 完成 %.1fs' % res['elapsed_s'])
    return res


# ============================ 模块 B ============================
def cv_select_tau(data, db_idx):
    n = len(db_idx)
    perm = np.random.default_rng(FOLD_SEED).permutation(n)
    folds = np.array_split(perm, 5)
    E_d = np.zeros(n)
    E_r = np.zeros(n)
    NV = nvalid(data, db_idx)
    fold_rows = []
    for fi, fp in enumerate(folds):
        train_pos = np.setdiff1d(np.arange(n), fp)
        train, held = db_idx[train_pos], db_idx[fp]
        prep = build_prep(data, train)
        out = run_sel(data, train, held, B_CV_LEVEL, data['xy'][train], data['xy'][held],
                      prep, ('rssi', 'dtw'))
        E_d[fp], E_r[fp] = out['dtw'], out['rssi']
        fold_rows.append(dict(fold=fi, n_train=int(len(train)), n_held=int(len(held)),
                              dtw_median=med(out['dtw']), dtw_p90=p90(out['dtw']),
                              rssi_median=med(out['rssi']), rssi_p90=p90(out['rssi'])))
    table = []
    for tau in TAU_GRID:
        gate_all = np.where(NV < tau, E_r, E_d)
        row = dict(tau=tau, median=med(gate_all), p90=p90(gate_all),
                   dtw_median=med(E_d), dtw_p90=p90(E_d),
                   feasible=bool(med(gate_all) <= med(E_d) + CV_MEDIAN_MARGIN),
                   folds=[])
        for fi, fp in enumerate(folds):
            g = np.where(NV[fp] < tau, E_r[fp], E_d[fp])
            row['folds'].append(dict(fold=fi, median=med(g), p90=p90(g)))
        table.append(row)
    feas = [r for r in table if r['feasible']]
    if not feas:
        best = [r for r in table if r['tau'] == 0][0]
    else:
        best = min(feas, key=lambda r: (r['p90'], -r['tau']))
    return dict(fold_seed=FOLD_SEED, level=B_CV_LEVEL, folds_meta=fold_rows,
                table=table, selected_tau=int(best['tau']),
                selected=dict(p90=best['p90'], median=best['median']),
                n_db=int(n), E_dtw=E_d, E_rssi=E_r, NV=NV)


def module_b(data_by_scene, split_by_scene, prep_by_scene, gar_holes, gar_te):
    t0 = time.time()
    res = dict(module='B', tau_grid=TAU_GRID, margin_m=CV_MEDIAN_MARGIN,
               fold_seed=FOLD_SEED, cv_level=B_CV_LEVEL,
               tau_role='pre-registered hyperparameter, not a gate/threshold',
               scenes={}, e1_outcome_readback=jload(
                   os.path.join(FP, 'p5g7_cross_scene.json'))['e1_outcome']['outcome'])
    for scene, data in data_by_scene.items():
        db_idx, te_idx = split_by_scene[scene]
        prep = prep_by_scene[scene]
        cv = cv_select_tau(data, db_idx)
        tau = cv['selected_tau']
        db_xy, te_xy = data['xy'][db_idx], data['xy'][te_idx]
        NVt = nvalid(data, te_idx)
        tests = {}
        for lv in NOISE:
            out = run_sel(data, db_idx, te_idx, lv, db_xy, te_xy, prep, ('rssi', 'dtw'))
            gated = np.where(NVt < tau, out['rssi'], out['dtw'])
            rec = {'dtw': metrics(out['dtw']), 'rssi': metrics(out['rssi']),
                   'gated': metrics(gated), 'tau': tau,
                   'n_gated_to_rssi': int((NVt < tau).sum()), 'n_total': int(len(NVt))}
            if scene == 'garage':
                holes = gar_holes
                masks = {'G0_holes_le4': holes <= 4, 'single_holes_eq5': holes == 5,
                         'G2_holes_ge47': holes >= 47}
                strata = {}
                for nm, mk in masks.items():
                    strata[nm] = {'n': int(mk.sum()),
                                  'dtw': metrics(out['dtw'][mk]),
                                  'rssi': metrics(out['rssi'][mk]),
                                  'gated': metrics(gated[mk])}
                rec['strata'] = strata
            tests[lv] = rec
            log('B %s %s 测试三臂完成' % (scene, lv))
        cv.pop('E_dtw', None)
        cv.pop('E_rssi', None)
        cv.pop('NV', None)
        res['scenes'][scene] = dict(cv=cv, selected_tau=tau, test=tests,
                                    n_db=int(len(db_idx)), n_test=int(len(te_idx)))
        log('B %s 选中 tau=%d' % (scene, tau))
    res['elapsed_s'] = round(time.time() - t0, 1)
    jdump(os.path.join(OUT, PREFIX + 'b_gate.json'), res)
    log('模块 B 完成 %.1fs' % res['elapsed_s'])
    return res


# ============================ 模块 C ============================
def module_c(gar, db_idx, te_idx, prep, holes):
    t0 = time.time()
    zero_idx = te_idx[holes == 0]
    db_xy, te_xy = gar['xy'][db_idx], gar['xy'][zero_idx]
    A = gar['A']
    curve = []
    for k in C_K_GRID:
        rng = np.random.default_rng(C_SEED_BASE + k)
        reps = []
        for r in range(C_REPEATS):
            sel = rng.choice(A, k, replace=False) if k > 0 else np.array([], dtype=int)
            dmod = drop_links(gar, zero_idx, sel)
            out = run_sel(dmod, db_idx, zero_idx, C_LEVEL, db_xy, te_xy, prep, ('rssi', 'dtw'))
            reps.append({'rssi_median': med(out['rssi']), 'rssi_p90': p90(out['rssi']),
                         'dtw_median': med(out['dtw']), 'dtw_p90': p90(out['dtw']),
                         'dropped': [int(x) for x in np.sort(sel)]})
        def agg(key):
            v = np.array([x[key] for x in reps])
            return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)))
        row = dict(k=k, n_points=int(len(zero_idx)),
                   rssi={'median': agg('rssi_median'), 'p90': agg('rssi_p90')},
                   dtw={'median': agg('dtw_median'), 'p90': agg('dtw_p90')},
                   diff={'median': dict(mean=float(np.mean([x['dtw_median'] - x['rssi_median'] for x in reps])),
                                        sd=float(np.std([x['dtw_median'] - x['rssi_median'] for x in reps], ddof=1))),
                         'p90': dict(mean=float(np.mean([x['dtw_p90'] - x['rssi_p90'] for x in reps])),
                                     sd=float(np.std([x['dtw_p90'] - x['rssi_p90'] for x in reps], ddof=1)))},
                   repeats=reps)
        curve.append(row)
        log('C k=%d 完成 dtw p90=%.3f rssi p90=%.3f' % (k, row['dtw']['p90']['mean'],
                                                        row['rssi']['p90']['mean']))
    res = dict(module='C', scene='garage', level=C_LEVEL, n_points=int(len(zero_idx)),
               k_grid=C_K_GRID, seed_base=C_SEED_BASE, repeats=C_REPEATS,
               label='controlled link-dropout stress test (not natural 480-point geometry)',
               curve=curve, elapsed_s=round(time.time() - t0, 1))
    jdump(os.path.join(OUT, PREFIX + 'c_dropout.json'), res)
    log('模块 C 完成 %.1fs' % res['elapsed_s'])
    return res


# ============================ 模块 D ============================
def module_d(gar):
    t0 = time.time()
    n_pts = gar['ny'] * gar['nx']
    per = []
    for i, seed in enumerate(D_SPLIT_SEEDS):
        perm = np.random.default_rng(seed).permutation(n_pts)
        db_idx = np.sort(perm[:int(0.8 * n_pts)])
        te_idx = np.sort(perm[int(0.8 * n_pts):])
        prep = build_prep(gar, db_idx)
        db_xy, te_xy = gar['xy'][db_idx], gar['xy'][te_idx]
        lvrec = {}
        for lv in NOISE:
            ns = None if lv == 'clean' else D_NOISE_SEEDS[lv][i]
            out = run_sel(gar, db_idx, te_idx, lv, db_xy, te_xy, prep,
                          ('rssi', 'dtw', 'full'), noise_seed=ns)
            lvrec[lv] = {a: metrics(out[a]) for a in ('rssi', 'dtw', 'full')}
        per.append(dict(seed=seed, i=i, n_db=int(len(db_idx)), n_test=int(len(te_idx)),
                        noise_seed={'clean': 0, 'L1': D_NOISE_SEEDS['L1'][i],
                                    'L2': D_NOISE_SEEDS['L2'][i]}, levels=lvrec))
        log('D seed=%d 完成' % seed)
    summary = {}
    for lv in NOISE:
        summary[lv] = {}
        for a in ('rssi', 'dtw', 'full'):
            m = np.array([p['levels'][lv][a]['median'] for p in per])
            q = np.array([p['levels'][lv][a]['p90'] for p in per])
            summary[lv][a] = dict(median_mean=float(m.mean()), median_std=float(m.std(ddof=1)),
                                  p90_mean=float(q.mean()), p90_std=float(q.std(ddof=1)),
                                  n=int(len(m)))
    res = dict(module='D', scene=D_SCENE, split_seeds=D_SPLIT_SEEDS,
               noise_seed_table=D_NOISE_SEEDS, per_seed=per, summary=summary,
               elapsed_s=round(time.time() - t0, 1))
    jdump(os.path.join(OUT, PREFIX + 'd_stability.json'), res)
    log('模块 D 完成 %.1fs' % res['elapsed_s'])
    return res


# ============================ md ============================
def gen_md():
    man = jload(os.path.join(OUT, PREFIX + 'manifest.json'))
    s0 = jload(os.path.join(OUT, PREFIX + 's0_repro.json'))
    a = jload(os.path.join(OUT, PREFIX + 'a_bias.json'))
    b = jload(os.path.join(OUT, PREFIX + 'b_gate.json'))
    c = jload(os.path.join(OUT, PREFIX + 'c_dropout.json'))
    d = jload(os.path.join(OUT, PREFIX + 'd_stability.json'))
    L = []
    L.append('# P5-S1 系统偏置不变性 / 无泄漏门控回退 / 受控链路丢弃 / 多划分稳定性 — 机器生成说明\n\n')
    L.append('> 本文由 `out/p5_s1_bias_gate_stability.py` 从 JSON 结果自动生成，无预写数字或时间戳。\n')
    L.append('> 性质：描述性机制验证与缓解扩展；`gate=none`、`cuts=none`、`threshold=none`；'
             '不宣布“有效/稳健/已解决”，不翻 E1 案。\n\n')
    L.append('## 1. 输入 SHA256\n\n| 文件 | SHA256 |\n|---|---|\n')
    for k, v in man['inputs_sha256'].items():
        L.append('| `%s` | `%s` |\n' % (k, v))
    L.append('\n## 2. 冻结常量与网格\n\n')
    fc = man['frozen_constants']
    L.append('- K_MAX=%d, NQ=%d, KNN_K=%d, SPLIT_SEED=%d, TEST_FRAC=%.2f\n'
             % (fc['K_MAX'], fc['NQ'], fc['KNN_K'], fc['SPLIT_SEED'], fc['TEST_FRAC']))
    L.append('- NOISE=`%s`，NOISE_SEED=`%s`\n' % (fc['NOISE'], fc['NOISE_SEED']))
    L.append('- TRUNC_DB=%.1f, LAMBDA_DROP=%.1f, BETA_PI=%.1f, K_MAIN=%d, RSS_MISSING=%.1f\n'
             % (fc['TRUNC_DB'], fc['LAMBDA_DROP'], fc['BETA_PI'], fc['K_MAIN'], fc['RSS_MISSING']))
    L.append('- 模块 A：B∈%s ns × σ∈%s dB；模块 B：τ∈%s；模块 C：k∈%s，R=%d；模块 D：split seeds=%s\n'
             % (a['grid_B_ns'], a['grid_sigma_db'], b['tau_grid'], c['k_grid'], c['repeats'],
                d['split_seeds']))
    L.append('\n## 3. Arm S0 冻结复现\n\n')
    L.append('- 划分 seed=%d，DB=%d，test=%d\n' % (s0['split_seed'], s0['n_db'], s0['n_test']))
    L.append('- max|Δ|(median/p90)=%s，全逐位为 0=%s，复现通过=%s\n'
             % (s0['max_abs_delta'], s0['all_bit_exact'], s0['pass_']))
    L.append('- e1_outcome 读回=`%s`（未改）\n' % s0['e1_outcome_readback'])
    L.append('\n| level | arm | median | p90 | frozen median | frozen p90 |\n|---|---|---|---|---|---|\n')
    for r in s0['per_cell']:
        L.append('| %s | %s | %.3f | %.3f | %.3f | %.3f |\n'
                 % (r['level'], r['arm'], r['median'], r['p90'],
                    r['frozen_median'], r['frozen_p90']))
    L.append('\n## 4. 模块 A 系统偏置不变性\n\n')
    for scene, sv in a['scenes'].items():
        L.append('### %s（DB=%d, test=%d）\n\n' % (scene, sv['n_db'], sv['n_test']))
        for lv, lvrec in sv['levels'].items():
            L.append('#### %s\n\n| B(ns) | σ(dB) | dtw med | dtw p90 | rssi med | rssi p90 | full med | full p90 | maxΔQ | maxΔP | maxΔm | D_rssi maxΔ | shortlist overlap |\n'
                     '|---|---|---|---|---|---|---|---|---|---|---|---|---|\n')
            for cl in lvrec['cells']:
                m = cl['metrics']
                L.append('| %d | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3e | %.3e | %.3e | %.3e | %.4f |\n'
                         % (cl['B_ns'], cl['sigma_db'], m['dtw']['median'], m['dtw']['p90'],
                            m['rssi']['median'], m['rssi']['p90'], m['full']['median'],
                            m['full']['p90'], cl['dtw_feat_maxabs']['Q'], cl['dtw_feat_maxabs']['P'],
                            cl['dtw_feat_maxabs']['m'], cl['D_rssi']['max_abs'],
                            cl['shortlist_overlap']))
    L.append('\n## 5. 模块 B 无泄漏门控回退\n\n')
    for scene, sv in b['scenes'].items():
        cv = sv['cv']
        L.append('### %s（DB=%d, test=%d）\n\n' % (scene, sv['n_db'], sv['n_test']))
        L.append('- 选中 τ=%d（CV level=%s，fold seed=%d，约束 margin=%.2f m）\n'
                 % (cv['selected_tau'], cv['level'], cv['fold_seed'], b['margin_m']))
        L.append('\n| τ | pooled median | pooled p90 | 可行 |\n|---|---|---|---|\n')
        for r in cv['table']:
            L.append('| %d | %.3f | %.3f | %s |\n' % (r['tau'], r['median'], r['p90'], r['feasible']))
        for lv, tr in sv['test'].items():
            L.append('\n**%s 测试集**：dtw median/p90=%.3f/%.3f；rssi=%.3f/%.3f；gated=%.3f/%.3f；'
                     '回退到 rssi 的帧数=%d/%d\n'
                     % (lv, tr['dtw']['median'], tr['dtw']['p90'], tr['rssi']['median'],
                        tr['rssi']['p90'], tr['gated']['median'], tr['gated']['p90'],
                        tr['n_gated_to_rssi'], tr['n_total']))
            if 'strata' in tr:
                L.append('\n| 分层 | n | dtw med/p90 | rssi med/p90 | gated med/p90 |\n|---|---|---|---|---|\n')
                for nm, st in tr['strata'].items():
                    L.append('| %s | %d | %.3f/%.3f | %.3f/%.3f | %.3f/%.3f |\n'
                             % (nm, st['n'], st['dtw']['median'], st['dtw']['p90'],
                                st['rssi']['median'], st['rssi']['p90'],
                                st['gated']['median'], st['gated']['p90']))
    L.append('\n- e1_outcome 读回=`%s`（E1 not_positive 不变；本臂为独立实验配置，不构成翻案）\n'
             % b['e1_outcome_readback'])
    L.append('\n## 6. 模块 C 受控链路丢弃压力测试\n\n')
    L.append('起点：%d 个零空洞测试点；label=`%s`\n\n' % (c['n_points'], c['label']))
    L.append('| k | dtw median mean±sd | dtw p90 mean±sd | rssi median mean±sd | rssi p90 mean±sd | Δmedian | Δp90 |\n'
             '|---|---|---|---|---|---|---|\n')
    for r in c['curve']:
        L.append('| %d | %.3f±%.3f | %.3f±%.3f | %.3f±%.3f | %.3f±%.3f | %.3f±%.3f | %.3f±%.3f |\n'
                 % (r['k'], r['dtw']['median']['mean'], r['dtw']['median']['sd'],
                    r['dtw']['p90']['mean'], r['dtw']['p90']['sd'],
                    r['rssi']['median']['mean'], r['rssi']['median']['sd'],
                    r['rssi']['p90']['mean'], r['rssi']['p90']['sd'],
                    r['diff']['median']['mean'], r['diff']['median']['sd'],
                    r['diff']['p90']['mean'], r['diff']['p90']['sd']))
    L.append('\n## 7. 模块 D 多划分稳定性\n\n')
    for lv, arm in d['summary'].items():
        L.append('### %s\n\n| arm | median mean±sd | p90 mean±sd |\n|---|---|---|\n' % lv)
        for a2, v in arm.items():
            L.append('| %s | %.3f±%.3f | %.3f±%.3f |\n'
                     % (a2, v['median_mean'], v['median_std'], v['p90_mean'], v['p90_std']))
    L.append('\n## 8. 声明\n\n')
    L.append('- gate/cuts/threshold = none；模块 B 的 τ 是预注册超参，不是判据门槛。\n')
    L.append('- 所有结果仅描述性；不宣布“有效/稳健/已解决”，不翻 E1 案，不改投稿资格。\n')
    L.append('- 零真机、零 GPU、纯 numpy/scipy；未覆盖任何冻结工件，未调用 `p5g7_cross_scene.main()`。\n')
    L.append('- 环境：python %s，numpy %s，scipy %s。\n'
             % (man['environment']['python'], man['environment']['numpy'], man['environment']['scipy']))
    with open(os.path.join(OUT, PREFIX + '说明.md'), 'w', encoding='utf-8') as f:
        f.write(''.join(L))


# ============================ 主流程 ============================
def do_run():
    global LOG_FH
    if os.path.exists(OUT) and os.listdir(OUT):
        raise SystemExit('OUT 已存在且非空，not_overwrite=true，拒绝执行：%s' % OUT)
    os.makedirs(OUT, exist_ok=True)
    LOG_FH = open(os.path.join(OUT, PREFIX + 'run.log'), 'w', encoding='utf-8')
    t_all = time.time()
    log('P5-S1 启动；零 GPU；python=%s numpy=%s scipy=%s'
        % (sys.version.split()[0], np.__version__, __import__('scipy').__version__))

    freeze_manifest()
    log('Step 0 冻结完成')
    ok, _ = verify_inputs('pre-run')
    if not ok:
        sys.exit(4)

    gar = load_pdp(PDP_GARAGE)
    mall = load_pdp(PDP_MALL)
    log('数据载入：garage A=%d ny=%d nx=%d；mall A=%d ny=%d nx=%d'
        % (gar['A'], gar['ny'], gar['nx'], mall['A'], mall['ny'], mall['nx']))

    # 冻结 garage 划分（与 p5g7 一致）
    s0, g_db, g_te, g_prep = arm_s0(gar)
    if not s0['pass_']:
        log('S0 复现失败，停止，不进入 A/B/C/D')
        sys.exit(2)

    # garage 分组
    holes = (gar['npaths'].reshape(gar['A'], -1)[:, g_te] == 0).sum(0).astype(int)
    res_data = {'garage': gar}
    res_split = {'garage': (g_db, g_te)}
    res_prep = {'garage': g_prep}

    # mall 划分（gate_s2 同源）
    dbm = ((np.arange(mall['ny'])[:, None] % 2 == 0) &
           (np.arange(mall['nx'])[None, :] % 2 == 0)).reshape(-1)
    rng = np.random.default_rng(SPLIT_SEED)
    rest = np.where(~dbm)[0]
    m_te = np.sort(rng.choice(rest, size=int(TEST_FRAC * len(rest)), replace=False))
    m_db = np.where(dbm)[0]
    res_data['mall'] = mall
    res_split['mall'] = (m_db, m_te)
    res_prep['mall'] = build_prep(mall, m_db)
    log('mall 划分：DB=%d test=%d' % (len(m_db), len(m_te)))

    module_a(res_data, res_split, res_prep)
    module_b(res_data, res_split, res_prep, holes, g_te)
    module_c(gar, g_db, g_te, g_prep, holes)
    module_d(gar)

    ok, cur = verify_inputs('post-run')
    if not ok:
        log('输入跑后被改动，停止结清')
        sys.exit(3)
    gen_md()
    log('机器生成 说明.md')
    log('全流程完成 总 %.1fs' % (time.time() - t_all))
    LOG_FH.close()
    return 0


def do_hash_only():
    files = [PREFIX + 'manifest.json', PREFIX + 'manifest_frozen.json',
             PREFIX + 's0_repro.json', PREFIX + 'a_bias.json', PREFIX + 'b_gate.json',
             PREFIX + 'c_dropout.json', PREFIX + 'd_stability.json',
             PREFIX + 'run.log', PREFIX + '说明.md']
    out = {}
    for fn in files:
        p = os.path.join(OUT, fn)
        out[fn] = sha256_file(p) if os.path.exists(p) else None
    cur = {rel: sha256_file(os.path.join(ROOT, rel)) for rel in INPUT_FILES}
    ref = jload(os.path.join(OUT, PREFIX + 'manifest.json'))['inputs_sha256']
    out['_inputs_after'] = cur
    out['_inputs_unchanged'] = bool(all(cur[k] == ref[k] for k in cur))
    jdump(os.path.join(OUT, PREFIX + 'artifacts_sha256.json'), out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--hash-only', action='store_true')
    a = ap.parse_args()
    if a.hash_only:
        do_hash_only()
    else:
        sys.exit(do_run() or 0)


if __name__ == '__main__':
    main()
