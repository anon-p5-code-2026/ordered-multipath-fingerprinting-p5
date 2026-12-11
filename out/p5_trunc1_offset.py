# -*- coding: utf-8 -*-
"""P5-TRUNC-1｜截断修复与偏移重测（2026-12-09 预注册）。

Protocol: P5-TRUNC-1 delay-support boundary test; see the manuscript for frozen settings.

只新增 out/p5_trunc1_offset.py 与 results/fingerprint/p5trunc1/。
可 import out/p5g7_cross_scene.py 的函数/常量，严禁调用 main()；
inject()/seed 规则按冻结 P5-S1 逐行复刻（不改、不调参）。

分支：
  基线 = 冻结 P5-S1 行为（接受 `max(tau+noise, 0)`）；
  新分支 = 去掉噪声注入后的非负截断，负相对时延保留进入质心对齐与 P 构造；
  其它参数完全一致：B∈{0,50,100} ns、sigma_g∈{0,3,6} dB、clean/L1/L2、
  seeds 11/22、split 20261201、K_max=16、−25 dB、RSS top-50、3-NN、UOT 常量。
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
import p5g7_cross_scene as g7  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'fingerprint', 'p5trunc1')
PDP_MALL = g7.PDP_MALL
PDP_GARAGE = g7.PDP_GARAGE
S1_JSON = os.path.join(ROOT, 'results', 'fingerprint', 'p5s1', 'p5s1_a_bias.json')

B_GRID = [0, 50, 100]
SIGMA_GRID = [0, 3, 6]
SCENE_IDS = {'garage': 1, 'mall': 2}
SPLIT_SEED = 20261201
TEST_FRAC = 0.20
ARMS = ('rssi', 'raw_euclid', 'raw_cosine', 'dtw', 'first_path', 'full')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def metrics(err):
    return {'median': round(float(np.median(err)), 3), 'mae': round(float(err.mean()), 3),
            'p90': round(float(np.percentile(err, 90)), 3), 'n': int(len(err))}


# ---- 冻结 P5-S1 的注入规则（逐行复刻，不改）----
def seed_b(scene, B):
    return 41000 + 100 * SCENE_IDS[scene] + B // 50


def seed_g(scene, sg):
    return 42000 + 100 * SCENE_IDS[scene] + sg // 3


def inject(data, te_idx, B_ns, sigma_g, sb, sg_seed):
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


# ---- 新分支：帧特征（仅去掉 tau 非负截断；其余逐行同 g7.frame_feat）----
def frame_feat_noclip(tau_a, pwr_a, n_a, rng=None, psig=0.0, dsig=0.0, drop=0.0,
                      use_centroid=True, use_trunc=True):
    tau = tau_a.astype(np.float32).copy()
    pwr = pwr_a.astype(np.float32).copy()
    if rng is not None and dsig > 0:
        tau = tau + rng.standard_normal(tau.shape).astype(np.float32) * dsig  # 不 clip 到 0
    if rng is not None and psig > 0:
        pwr = pwr + rng.standard_normal(pwr.shape).astype(np.float32) * psig
    if rng is not None and drop > 0:
        keep = rng.random(pwr.shape) >= drop
        keep[..., 0] = True
        keep = keep | ~(pwr_a > -199.0)
        pwr = np.where(keep, pwr, -200.0)

    valid = pwr > -199.0
    peak = np.where(valid, pwr, -200.0).max(-1, keepdims=True)
    if use_trunc:
        valid = valid & (pwr >= peak - g7.TRUNC_DB)
    valid[..., 0] |= (n_a > 0)
    idx = np.argsort(np.where(valid, tau, 1e9), axis=-1)
    ts = np.take_along_axis(tau, idx, -1)
    ps = np.take_along_axis(pwr, idx, -1)
    vs = np.take_along_axis(valid, idx, -1)

    m = np.where(vs, 10.0 ** ((ps - peak) / 10.0), 0.0).astype(np.float32)
    tot = np.maximum(m.sum(-1, keepdims=True), 1e-12)
    if use_centroid:
        tbar = (m * np.where(vs, ts, 0.0)).sum(-1, keepdims=True) / tot
        ts = np.where(vs, ts - tbar, 0.0)
    m_tot = m.sum(-1).astype(np.float32)

    Q = g7.quantiles(ts, m)
    pidx = np.argsort(-np.where(vs, ps, -1e9), axis=-1)
    P = np.take_along_axis(ts, pidx, -1).astype(np.float32)
    vv = np.take_along_axis(vs, pidx, -1)
    P = np.where(vv, P, -1e6)
    P = np.maximum.accumulate(np.where(vv, P, -1e6), axis=-1)
    P = np.where(P <= -1e5, 0.0, P)
    return {'Q': Q, 'P': P, 'm': m_tot}


def frames_noclip(data, idx, psig=0.0, dsig=0.0, drop=0.0, seed=0):
    tau, pwr, npaths, A, K = data['tau'], data['pwr'], data['npaths'], data['A'], data['K']
    r = None if (psig == 0 and dsig == 0 and drop == 0) else np.random.default_rng(seed)
    Q = np.zeros((len(idx), A, g7.NQ), np.float32)
    P = np.zeros_like(Q)
    M = np.zeros((len(idx), A), np.float32)
    for a in range(A):
        f = frame_feat_noclip(tau[a].reshape(-1, K)[idx], pwr[a].reshape(-1, K)[idx],
                              npaths[a].reshape(-1)[idx], r, psig, dsig, drop)
        Q[:, a], P[:, a], M[:, a] = f['Q'], f['P'], f['m']
    return Q, P, M


def split_scene(scene, data):
    ny, nx = data['ny'], data['nx']
    if scene == 'garage':
        n_pts = ny * nx
        perm = np.random.default_rng(SPLIT_SEED).permutation(n_pts)
        db = np.sort(perm[:int(0.8 * n_pts)])
        te = np.sort(perm[int(0.8 * n_pts):])
        return db, te
    dbm = ((np.arange(ny)[:, None] % 2 == 0) & (np.arange(nx)[None, :] % 2 == 0)).reshape(-1)
    rng = np.random.default_rng(SPLIT_SEED)
    rest = np.where(~dbm)[0]
    te = np.sort(rng.choice(rest, size=int(TEST_FRAC * len(rest)), replace=False))
    return np.where(dbm)[0], te


def knn_err(D, db_xy, te_xy, k=g7.KNN_K):
    return np.linalg.norm(g7.knn_pred(D, db_xy, k=k) - te_xy, axis=1)


def knn_err_sel(D_sel, xy_sel, te_xy, k=g7.KNN_K):
    kk = min(k, D_sel.shape[1])
    idx = np.argpartition(D_sel, kk - 1, axis=1)[:, :kk]
    dist = np.take_along_axis(D_sel, idx, 1)
    w = 1.0 / (dist + 1e-6)
    pred = (np.take_along_axis(xy_sel, idx[:, :, None], 1) * w[:, :, None]).sum(1) / \
        w.sum(1, keepdims=True)
    return np.linalg.norm(pred - te_xy, axis=1)


def main():
    os.makedirs(OUT, exist_ok=True)
    t_all = time.time()
    data_by = {'garage': g7.load_pdp(PDP_GARAGE), 'mall': g7.load_pdp(PDP_MALL)}
    frozen = json.load(open(S1_JSON, encoding='utf-8'))

    manifest = {
        'task': 'P5-TRUNC-1', 'line': 'P5 截断修复与偏移重测',
        'authority': 'P5TRUNC1_规格草案_截断修复与偏移重测_20261209.md',
        'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'inputs_sha256': {os.path.relpath(p, ROOT).replace('\\', '/'): sha256_file(p)
                          for p in (PDP_GARAGE, PDP_MALL,
                                    os.path.join(ROOT, 'out', 'p5g7_cross_scene.py'),
                                    os.path.join(ROOT, 'out', 'p5_s1_bias_gate_stability.py'),
                                    S1_JSON)},
        'script_sha256': sha256_file(os.path.abspath(__file__)),
        'env': {'python': platform.python_version(), 'numpy': np.__version__,
                'scipy': __import__('scipy').__version__, 'platform': platform.platform()},
        'params': {'B_grid_ns': B_GRID, 'sigma_grid_db': SIGMA_GRID,
                   'levels': list(g7.NOISE.keys()), 'split_seed': SPLIT_SEED,
                   'test_frac': TEST_FRAC, 'noise': g7.NOISE, 'noise_seed': g7.NOISE_SEED,
                   'K_MAX': g7.K_MAX, 'TRUNC_DB': g7.TRUNC_DB, 'K_MAIN': g7.K_MAIN,
                   'KNN_K': g7.KNN_K,
                   'new_branch': '仅移除 frame_feat 中 tau 噪声后的 np.maximum(...,0)；其余逐行同 g7.frame_feat',
                   'inject': '逐行复刻冻结 P5-S1 的 inject/seed_b/seed_g（query side only）'},
        'deviations': [],
    }
    with open(os.path.join(OUT, 'p5trunc1_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    res = {'task': 'P5-TRUNC-1', 'scenes': {}}
    control_fail = []
    for scene, data in data_by.items():
        db_idx, te_idx = split_scene(scene, data)
        db_xy, te_xy = data['xy'][db_idx], data['xy'][te_idx]
        prep = g7.build_prep(data, db_idx)
        Qd, Pd, Md, Rd = prep[0], prep[1], prep[2], prep[3]
        sres = {'n_db': int(len(db_idx)), 'n_test': int(len(te_idx)), 'levels': {}}
        fz = frozen['scenes'][scene]['levels']
        for lv in g7.NOISE:
            ps, ds, dr = g7.NOISE[lv]
            sd = 0 if lv == 'clean' else g7.NOISE_SEED[lv]

            # ---- 基线复现（六臂）----
            base_err, _ = g7.run_level(data, db_idx, te_idx, lv, db_xy, te_xy, prep)
            base_met = {a: metrics(base_err[a]) for a in ARMS}
            Rb = g7.rss(data, te_idx, ps, ds, dr, sd)
            Db = cdist(g7.zs(Rb, prep[6], prep[7]), g7.zs(Rd, prep[6], prep[7]), 'euclidean')
            _, keep_b, _ = g7.shortlist(Db, g7.K_MAIN)
            exp = fz[lv]['baseline']
            diffs = []
            for a in ARMS:
                for k in ('median', 'mae', 'p90', 'n'):
                    if abs(float(base_met[a][k]) - float(exp[a][k])) > 1e-9:
                        diffs.append({'arm': a, 'metric': k,
                                      'got': base_met[a][k], 'frozen': exp[a][k]})
            if diffs:
                control_fail.append({'scene': scene, 'level': lv, 'diffs': diffs[:6]})
            print('[control] %s %s diffs=%d' % (scene, lv, len(diffs)), flush=True)

            cells = []
            for B in B_GRID:
                for sg in SIGMA_GRID:
                    if B == 0 and sg == 0:
                        continue
                    dinj = inject(data, te_idx, B, sg, seed_b(scene, B), seed_g(scene, sg))
                    Ro = g7.rss(dinj, te_idx, ps, ds, dr, sd)
                    Qo, Po, Mo = g7.frames(dinj, te_idx, ps, ds, dr, sd)
                    Do = cdist(g7.zs(Ro, prep[6], prep[7]), g7.zs(Rd, prep[6], prep[7]), 'euclidean')
                    _, keep_o, rows_o = g7.shortlist(Do, g7.K_MAIN)
                    e_rssi = knn_err(Do, db_xy, te_xy)
                    # 与冻结 g7.run_level 完全同路径：稠密矩阵（短名单外 inf）+ g7.knn_pred，
                    # 避免 gather 版在等距并列时的取点差异改变 P90。
                    D_old = g7.dtw_shortlist(Po, Pd, keep_o, rows_o, data['A'])
                    e_dtw_old = np.linalg.norm(g7.knn_pred(D_old, db_xy) - te_xy, axis=1)

                    Qn, Pn, Mn = frames_noclip(dinj, te_idx, ps, ds, dr, sd)
                    D_new = g7.dtw_shortlist(Pn, Pd, keep_o, rows_o, data['A'])
                    e_dtw_new = np.linalg.norm(g7.knn_pred(D_new, db_xy) - te_xy, axis=1)

                    hit = (keep_o[:, :, None] == keep_b[:, None, :]).any(-1).sum(1)
                    overlap = float(hit.mean() / keep_o.shape[1])

                    cell = {
                        'B_ns': int(B), 'sigma_db': int(sg),
                        'seed_b': int(seed_b(scene, B)), 'seed_g': int(seed_g(scene, sg)),
                        'max_abs_dP_ns': round(float(np.max(np.abs(Pn - Po))), 6),
                        'max_abs_dm': round(float(np.max(np.abs(Mn - Mo))), 8),
                        'mean_abs_dP_ns': round(float(np.mean(np.abs(Pn - Po))), 6),
                        'dtw_p90_old': round(float(np.percentile(e_dtw_old, 90)), 4),
                        'dtw_p90_new': round(float(np.percentile(e_dtw_new, 90)), 4),
                        'dtw_p90_delta': round(float(np.percentile(e_dtw_new, 90)
                                                     - np.percentile(e_dtw_old, 90)), 4),
                        'dtw_median_old': round(float(np.median(e_dtw_old)), 4),
                        'dtw_median_new': round(float(np.median(e_dtw_new)), 4),
                        'rssi_p90': round(float(np.percentile(e_rssi, 90)), 4),
                        'rssi_p90_delta': 0.0,
                        'shortlist_overlap': round(overlap, 6),
                        'n_negative_tau_query_paths': int((Po < 0).sum()),
                        'n_negative_tau_query_paths_new': int((Pn < 0).sum()),
                    }
                    # 冻结 P5-S1 注入格一致性（仅 rssi/dtw 两臂）
                    fzc = None
                    for c in fz[lv]['cells']:
                        if c['B_ns'] == B and c['sigma_db'] == sg:
                            fzc = c
                            break
                    if fzc is not None:
                        cell['frozen_cell_parity'] = {
                            'rssi_median_delta': round(metrics(e_rssi)['median'] - fzc['metrics']['rssi']['median'], 4),
                            'rssi_p90_delta': round(metrics(e_rssi)['p90'] - fzc['metrics']['rssi']['p90'], 4),
                            'dtw_median_delta': round(metrics(e_dtw_old)['median'] - fzc['metrics']['dtw']['median'], 4),
                            'dtw_p90_delta': round(metrics(e_dtw_old)['p90'] - fzc['metrics']['dtw']['p90'], 4)}
                    cells.append(cell)
                    print('    [cell] %s %s B=%d sg=%d dP=%.3f dP90=%+.3f'
                          % (scene, lv, B, sg, cell['max_abs_dP_ns'], cell['dtw_p90_delta']), flush=True)

            sres['levels'][lv] = {'baseline': base_met, 'baseline_n_diffs': len(diffs),
                                  'cells': cells}
        res['scenes'][scene] = sres
        print('[scene] %s done %.1fs' % (scene, time.time() - t_all), flush=True)

    if control_fail:
        res['stopped'] = 'baseline reproduction mismatch'
        res['control_fail'] = control_fail
        with open(os.path.join(OUT, 'p5trunc1_results.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print('[P5-TRUNC-1] STOP: 基线复现不一致', flush=True)
        return 2

    # 汇总：L1/L2 各格平均
    summ = {}
    for scene, sres in res['scenes'].items():
        for lv in ('L1', 'L2'):
            cs = sres['levels'][lv]['cells']
            summ.setdefault(scene, {})[lv] = {
                'mean_max_abs_dP_ns': round(float(np.mean([c['max_abs_dP_ns'] for c in cs])), 4),
                'max_max_abs_dP_ns': round(float(np.max([c['max_abs_dP_ns'] for c in cs])), 4),
                'mean_dtw_p90_delta': round(float(np.mean([c['dtw_p90_delta'] for c in cs])), 4),
                'n_cells_p90_improved': int(sum(c['dtw_p90_delta'] < 0 for c in cs)),
                'n_cells': len(cs),
            }
    res['summary'] = summ
    res['elapsed_s'] = round(time.time() - t_all, 1)
    with open(os.path.join(OUT, 'p5trunc1_results.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    write_report(res, manifest)
    print('[P5-TRUNC-1] DONE %s' % OUT, flush=True)
    return 0


def write_report(res, manifest):
    L = []
    add = L.append
    add('# P5-TRUNC-1 结果报告：截断修复与偏移重测（2026-12-09）')
    add('')
    add('- 权威：P5TRUNC1_规格草案_截断修复与偏移重测_20261209.md')
    add('- 基线：冻结 P5-S1 的 `max(tau+noise, 0)`；新分支仅移除该截断，其余参数一致。')
    add('- 注入：query side only；`b~U[-B,B]` ns，`g~N(0,sigma_g^2)` dB；B∈{0,50,100}，sigma_g∈{0,3,6}。')
    add('')
    add('## 1. 基线复现')
    add('')
    add('| 场景 | 档 | 字段差异数 |')
    add('|---|---|---:|')
    for s, sr in res['scenes'].items():
        for lv, lr in sr['levels'].items():
            add('| %s | %s | %d |' % (s, lv, lr['baseline_n_diffs']))
    add('')
    add('## 2. 逐格指标')
    add('')
    for s, sr in res['scenes'].items():
        for lv, lr in sr['levels'].items():
            add('### %s / %s' % (s, lv))
            add('')
            add('| B ns | sigma dB | max|ΔP| ns | max|Δm| | DTW P90 旧 → 新 | ΔP90 | overlap | RSSI ΔP90 |')
            add('|---:|---:|---:|---:|---|---:|---:|---:|')
            for c in lr['cells']:
                add('| %d | %d | %.3f | %.2e | %.3f → %.3f | %+.3f | %.3f | %+.3f |'
                    % (c['B_ns'], c['sigma_db'], c['max_abs_dP_ns'], c['max_abs_dm'],
                       c['dtw_p90_old'], c['dtw_p90_new'], c['dtw_p90_delta'],
                       c['shortlist_overlap'], c['rssi_p90_delta']))
            add('')
    add('## 3. 汇总（L1/L2）')
    add('')
    add('| 场景 | 档 | 平均 max|ΔP| ns | 最大 max|ΔP| ns | 平均 ΔP90 | P90 改善格数/总格数 |')
    add('|---|---|---:|---:|---:|---|')
    for s, d in res['summary'].items():
        for lv, v in d.items():
            add('| %s | %s | %.3f | %.3f | %+.3f | %d/%d |'
                % (s, lv, v['mean_max_abs_dP_ns'], v['max_max_abs_dP_ns'],
                   v['mean_dtw_p90_delta'], v['n_cells_p90_improved'], v['n_cells']))
    add('')
    add('## 4. 判定与边界')
    add('')
    add('- 若 L1/L2 的 |ΔP| 显著下降且 P90 改善：报告为「实现约定造成的边界」；否则照报「排序特征在噪声下仍有边界」，不翻案。')
    add('- 不设新阈值、不扫参、不回填 v10.1；正/负结果均保留。')
    add('')
    with open(os.path.join(OUT, 'p5trunc1_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    sys.exit(main())
