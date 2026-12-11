# -*- coding: utf-8 -*-
"""T50｜P5 二级升级第一单（2026-12-02）。

Protocol: T50 P5 multi-baseline and ablation experiment; see the manuscript for frozen settings.
问题：T48 守住 clean 中位 +45.9% / P90 6.639，但只比过单 RSSI、超参单点、无 L2 消融、无耗时 profile。
      本单补齐欠账，并检验两个**待检假设**：L2 下 K=50 粗筛是否挡掉真邻域；SNR 自适应是否只护 P90。

红线：零采集；不改 t42/t48 任何门槛与结果；不写 on-device / 手机实时 / 首次引入最优传输 /
      复现 CC-DTW / 复现 TWTT-MSML / 微秒级；不覆盖 t40_*..t48_*、hgg_*。

预注册（脚本启动即写盘 -> results/fingerprint/t50_manifest.json，早于计算）：
- 数据/划分/seed 与 T48 完全相同（pdp_mall.npz；DB 2400；测试 1440；seed 20261201）。
- full = T48 四步 + 三机制，参数沿用：λ_drop=2.0 ns、β_π=0.5、K=50、δ∈{-2,-1,0,1,2} ns、
  门控 g=0.2+0.8c、截断 [0,-25] dB。
- 四基线：① 单 RSSI kNN；② 原始 PDP 功率向量欧氏 / 余弦；③ DTW 适配版（RSSI Top-K 候选内）；
  ④ 首径对齐 + 加权匹配适配版。③④ 是移植思路，不是复现。
- 六项动作：三档 × 四基线同台；L2 消融（四步 + 三机制）；K∈{25,50,100,200}；λ∈{0.5,1,2,4,8}；
  耗时分项；β(SNR)∈{0,0.25,0.5,1,2} 混合臂（β=0 须精确退化为单 RSSI）。
- 主判据 A：clean 与 L1，full 相对「四基线最优者」中位改善 ≥10% 且 P90 不劣于该最优基线。
- 主判据 B：λ、β、K 的预注册区间内，clean/L1 中位改善符号不翻转。
- L2 照报，劣于单 RSSI 记"未翻正"，不作失败判定。
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'fingerprint')
PDP = os.path.join(ROOT, 'deliverables', '06_PDP_单层商场_Sionna', 'pdp_mall.npz')
sys.path.insert(0, os.path.join(ROOT, 'out'))

import t48_uot_robustness as T48      # noqa: E402  复用 T48 冻结实现，保证同口径

K_MAX, NQ = T48.K_MAX, T48.NQ
SPLIT_SEED = T48.SPLIT_SEED
NOISE = T48.NOISE
NOISE_SEED = T48.NOISE_SEED
K_MAIN = 50
K_LIST = [25, 50, 100, 200]
LAM_LIST = [0.5, 1.0, 2.0, 4.0, 8.0]
BETA_LIST = [0.0, 0.25, 0.5, 1.0, 2.0]
RSSI_REF = {'clean': 2.910, 'L1': 3.108, 'L2': 4.982}


def build_manifest():
    return {
        'synthetic': True, 'no_learning': True, 'task': 'T50', 'line': 'P5/2区升级',
        'authority': 'Frozen T50 protocol described in the manuscript',
        'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'data': {'file': 'deliverables/06_PDP_单层商场_Sionna/pdp_mall.npz',
                 'origin': 'Sionna ray tracing, synthetic'},
        'split': {'db': 'even row AND even col, 2400 points',
                  'test': 'random 20% of the remainder, seed 20261201, 1440 points'},
        'full_method': {'steps': ['centroid tau-bar', 'non-balanced 1D-UOT', 'order invariant pi',
                                  'delta search'],
                        'mechanisms': ['SNR soft gating', 'RSSI Top-K pre-screen then UOT re-rank',
                                       '[0,-25] dB truncation'],
                        'params': {'lambda_drop_ns': 2.0, 'beta_pi': 0.5, 'K': K_MAIN,
                                   'delta_ns': [-2.0, -1.0, 0.0, 1.0, 2.0],
                                   'gate': 'g = 0.2 + 0.8c', 'trunc_db': 25.0}},
        'baselines': {'rssi': 'single RSSI kNN',
                      'raw_pdp': 'raw 27x16 relative power vector, Euclidean and cosine',
                      'dtw': 'classic DTW adapted to the 16-ray sequence, inside the RSSI Top-K '
                             'shortlist (porting idea, not a reproduction of CC-DTW)',
                      'first_path': 'first-path aligned + power-weighted matching (porting idea, '
                                    'not a reproduction of TWTT-MSML)'},
        'actions': {'1': 'clean/L1/L2 with four baselines',
                    '2': 'L2 ablation of the 4 steps and 3 mechanisms',
                    '3': 'K in %s' % K_LIST,
                    '4': 'lambda_drop in %s on clean and L1' % LAM_LIST,
                    '5': 'timing profile breakdown (CPU)',
                    '6': 'beta(SNR) mixing arm in %s; beta=0 must equal single RSSI exactly'
                         % BETA_LIST},
        'gates': {'A': 'on clean and L1: full median gain >=10% vs the best of the four '
                       'baselines AND full P90 <= that baseline P90',
                  'B': 'over the pre-registered lambda / beta / K ranges the sign of the clean '
                       'and L1 median gain does not flip',
                  'L2': 'reported; worse than single RSSI = not turned positive, not a failure'},
        'boundary': 'does not overwrite t42_* / t48_* / any hgg_* result',
    }


def main():
    t_all = time.time()
    os.makedirs(OUT, exist_ok=True)
    man = build_manifest()
    with open(os.path.join(OUT, 't50_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    print('[T50] manifest frozen ->', os.path.join(OUT, 't50_manifest.json'), flush=True)

    d = np.load(PDP)
    tau = d['tau_ns'].astype(np.float32)
    pwr = d['pwr_dbm'].astype(np.float32)
    npaths = d['n_paths'].astype(np.int32)
    rx = d['rx_xy'].astype(np.float32)
    A, ny, nx, K = tau.shape
    xy = rx.reshape(-1, 2)

    ii, jj = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
    dbm = ((ii % 2 == 0) & (jj % 2 == 0)).reshape(-1)
    rng = np.random.default_rng(SPLIT_SEED)
    rest = np.where(~dbm)[0]
    te_idx = np.sort(rng.choice(rest, size=int(0.2 * len(rest)), replace=False))
    db_idx = np.where(dbm)[0]
    db_xy, te_xy = xy[db_idx], xy[te_idx]

    def frames(idx, psig=0.0, dsig=0.0, drop=0.0, seed=0, use_centroid=True, use_trunc=True):
        r = None if (psig == 0 and dsig == 0 and drop == 0) else np.random.default_rng(seed)
        Q = np.zeros((len(idx), A, NQ), np.float32)
        P = np.zeros_like(Q)
        M = np.zeros((len(idx), A), np.float32)
        for a in range(A):
            f = T48.frame_feat(tau[a].reshape(-1, K)[idx], pwr[a].reshape(-1, K)[idx],
                               npaths[a].reshape(-1)[idx], r, psig, dsig, drop,
                               use_centroid=use_centroid, use_trunc=use_trunc)
            Q[:, a], P[:, a], M[:, a] = f['Q'], f['P'], f['m']
        return Q, P, M

    def rss(idx, psig=0.0, dsig=0.0, drop=0.0, seed=0):
        r = None if (psig == 0 and dsig == 0 and drop == 0) else np.random.default_rng(seed)
        out = np.zeros((len(idx), A), np.float32)
        for a in range(A):
            ta = tau[a].reshape(-1, K)[idx].copy()
            pa = pwr[a].reshape(-1, K)[idx].copy()
            if r is not None and dsig > 0:
                ta = np.maximum(ta + r.standard_normal(ta.shape).astype(np.float32) * dsig, 0)
            if r is not None and psig > 0:
                pa = pa + r.standard_normal(pa.shape).astype(np.float32) * psig
            if r is not None and drop > 0:
                keep = r.random(pa.shape) >= drop
                keep[..., 0] = True
                pa = np.where(keep, pa, -200.0)
            pl = np.where(pa > -199.0, 10.0 ** (pa / 10.0), 0.0).sum(-1)
            out[:, a] = np.where(pl > 0, 10 * np.log10(np.maximum(pl, 1e-30)), -110.0)
        return np.where(out > -150.0, out, -110.0)

    def raw_pdp(idx, psig=0.0, dsig=0.0, drop=0.0, seed=0):
        """27x16 相对功率（截断 -40 dB），展平。"""
        r = None if (psig == 0 and dsig == 0 and drop == 0) else np.random.default_rng(seed)
        out = np.full((len(idx), A, K), -40.0, np.float32)
        for a in range(A):
            pa = pwr[a].reshape(-1, K)[idx].copy()
            if r is not None and psig > 0:
                pa = pa + r.standard_normal(pa.shape).astype(np.float32) * psig
            if r is not None and drop > 0:
                keep = r.random(pa.shape) >= drop
                keep[..., 0] = True
                pa = np.where(keep, pa, -200.0)
            pk = np.where(pa > -199.0, pa, -200.0).max(-1, keepdims=True)
            out[:, a] = np.clip(pa - pk, -40.0, 0.0)
        return out.reshape(len(idx), A * K)

    def fp_aligned(idx, psig=0.0, dsig=0.0, drop=0.0, seed=0):
        """首径对齐：dtau = tau - tau1，dP = P - P1，展平（哨兵 dt=200, dP=-60）。"""
        r = None if (psig == 0 and dsig == 0 and drop == 0) else np.random.default_rng(seed)
        out = np.zeros((len(idx), A, 2 * K), np.float32)
        for a in range(A):
            ta = tau[a].reshape(-1, K)[idx].copy()
            pa = pwr[a].reshape(-1, K)[idx].copy()
            if r is not None and dsig > 0:
                ta = np.maximum(ta + r.standard_normal(ta.shape).astype(np.float32) * dsig, 0)
            if r is not None and psig > 0:
                pa = pa + r.standard_normal(pa.shape).astype(np.float32) * psig
            if r is not None and drop > 0:
                keep = r.random(pa.shape) >= drop
                keep[..., 0] = True
                pa = np.where(keep, pa, -200.0)
            v = pa > -199.0
            t1 = np.where(v, ta, 0.0)[:, :1]
            p1 = np.where(v, pa, -200.0)[:, :1]
            dt = np.where(v, ta - t1, 200.0)
            dp = np.where(v, pa - p1, -60.0)
            out[:, a] = np.concatenate([dt, dp], 1)
        return out.reshape(len(idx), A * 2 * K)

    def std_fit(Fd):
        mu, sd = Fd.mean(0), Fd.std(0)
        return mu, np.where(sd < 1e-6, 1.0, sd)

    def zs(F, mu, sd):
        return (F - mu) / sd

    def knn(D, k=3):
        return T48.knn_pred(D, db_xy, k=k)

    def errs(D):
        return np.linalg.norm(knn(D) - te_xy, axis=1)

    def shortlist(D_rssi, k):
        keep = np.argpartition(D_rssi, k, axis=1)[:, :k]
        Dm = np.full_like(D_rssi, np.inf)
        r = np.arange(D_rssi.shape[0])[:, None]
        return Dm, keep, r

    # ---------- 预处理 ----------
    Qd, Pd, Md = frames(db_idx)
    Rd = rss(db_idx)
    Fd_raw = raw_pdp(db_idx)
    Fd_fp = fp_aligned(db_idx)
    rmu, rsd = std_fit(Rd)
    mu_raw, sd_raw = std_fit(Fd_raw)
    mu_fp, sd_fp = std_fit(Fd_fp)

    res = {'synthetic': True, 'no_learning': True, 'task': 'T50',
           'run_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
           'data': man['data'], 'split': man['split'], 'baselines_def': man['baselines'],
           'full_method': man['full_method'], 'backends': 'numpy CPU only',
           'results': {}, 'ablations_L2': {}, 'K_scan': {}, 'lambda_curve': {},
           'beta_arm': {}, 'timing_s': {}, 'rssi_ref': RSSI_REF}

    def dtw_shortlist(theta_q, theta_d, keep, rows):
        """经典 DTW（16x16 全带），在 RSSI 短名单内向量化：逐锚点对所有 (query, cand) 同时做 DP。"""
        nq, kk = keep.shape
        acc = np.zeros((nq, kk), np.float32)
        for a in range(A):
            x = theta_q[:, a, :]                       # (nq,16)
            y = theta_d[keep, a]                       # (nq,kk,16)
            # 射线两两代价：cost[r,c] = |tau_q[r] - tau_d[c]|
            cost = np.abs(x[:, None, :, None] - y[:, :, None, :]).astype(np.float32)
            dp = np.empty((nq, kk, K, K), np.float32)
            dp[..., 0, 0] = cost[..., 0, 0]
            for r in range(1, K):
                dp[..., r, 0] = dp[..., r - 1, 0] + cost[..., r, 0]
                dp[..., 0, r] = dp[..., 0, r - 1] + cost[..., 0, r]
            for r in range(1, K):
                for c in range(1, K):
                    dp[..., r, c] = cost[..., r, c] + np.minimum(
                        np.minimum(dp[..., r - 1, c], dp[..., r, c - 1]),
                        dp[..., r - 1, c - 1])
            acc += dp[..., K - 1, K - 1] / A
        full = np.full((nq, len(db_idx)), np.inf, np.float32)
        full[rows[:, 0][:, None], keep] = acc
        return full

    t_feat = 0.0
    for lv in NOISE:
        ps, ds, dr = NOISE[lv]
        sd = 0 if lv == 'clean' else NOISE_SEED[lv]
        t0 = time.time()
        Qq, Pq, Mq = frames(te_idx, ps, ds, dr, sd)
        Rq = rss(te_idx, ps, ds, dr, sd)
        Fq_raw = raw_pdp(te_idx, ps, ds, dr, sd)
        Fq_fp = fp_aligned(te_idx, ps, ds, dr, sd)
        t_feat = time.time() - t0

        t1 = time.time()
        D_rssi = cdist(zs(Rq, rmu, rsd), zs(Rd, rmu, rsd), 'euclidean')
        t_rssi = time.time() - t1

        t1 = time.time()
        D_uot = T48.anchor_dists(Qq, Qd, Pq, Pd, Mq, Md)
        t_uot = time.time() - t1

        Dm, keep, rows = shortlist(D_rssi, K_MAIN)
        D_full = np.full_like(D_rssi, np.inf)
        D_full[rows, keep] = D_uot[rows, keep]
        e_full = errs(D_full)

        t1 = time.time()
        e_rssi = errs(D_rssi)
        D_raw = cdist(zs(Fq_raw, mu_raw, sd_raw), zs(Fd_raw, mu_raw, sd_raw), 'euclidean')
        e_raw = errs(D_raw)
        cos_raw = 1.0 - (Fq_raw / np.maximum(np.linalg.norm(Fq_raw, axis=1, keepdims=True), 1e-9)) @ \
            (Fd_raw / np.maximum(np.linalg.norm(Fd_raw, axis=1, keepdims=True), 1e-9)).T
        e_cos = errs(cos_raw)
        D_fp = cdist(zs(Fq_fp, mu_fp, sd_fp), zs(Fd_fp, mu_fp, sd_fp), 'euclidean')
        e_fp = errs(D_fp)
        t_base = time.time() - t1

        t1 = time.time()
        D_dtw = dtw_shortlist(Pq, Pd, keep, rows)
        e_dtw = errs(D_dtw)
        t_dtw = time.time() - t1

        M_ = T48.metrics
        base = {'rssi': M_(e_rssi), 'raw_euclid': M_(e_raw), 'raw_cosine': M_(e_cos),
                'dtw': M_(e_dtw), 'first_path': M_(e_fp)}
        best_name = min(base, key=lambda k: base[k]['median'])
        res['results'][lv] = {'full': M_(e_full), 'baselines': base,
                              'best_baseline': best_name,
                              'best_baseline_median': base[best_name]['median'],
                              'best_baseline_p90': base[best_name]['p90']}
        res['timing_s'][lv] = {'quantile_features': round(t_feat, 2),
                               'rssi_full_db': round(t_rssi, 2),
                               'uot_27anchors': round(t_uot, 2),
                               'baselines': round(t_base, 2), 'dtw': round(t_dtw, 2),
                               'total_query_s': round(t_feat + t_rssi + t_uot + t_base + t_dtw, 2)}

        # ---- K 扫描（复用 D_uot / D_rssi）----
        res['K_scan'][lv] = {}
        for kk in K_LIST:
            _, keep_k, rows_k = shortlist(D_rssi, kk)
            Dk = np.full_like(D_rssi, np.inf)
            Dk[rows_k, keep_k] = D_uot[rows_k, keep_k]
            res['K_scan'][lv][str(kk)] = M_(errs(Dk))

        # ---- beta 混合臂 ----
        res['beta_arm'][lv] = {}
        d_r = D_rssi / max(np.median(D_rssi), 1e-9)
        d_u = D_uot / max(np.median(D_uot), 1e-9)
        for b in BETA_LIST:
            Dm2 = d_r if b == 0 else d_r + b * d_u
            res['beta_arm'][lv][f'{b:.2f}'] = M_(errs(Dm2))

        if lv in ('clean', 'L1'):
            res['lambda_curve'][lv] = {}
            for lam in LAM_LIST:
                if abs(lam - 2.0) < 1e-9:
                    res['lambda_curve'][lv][f'{lam:.1f}'] = M_(e_full)
                    continue
                old = T48.LAMBDA_DROP
                T48.LAMBDA_DROP = lam
                Dl = T48.anchor_dists(Qq, Qd, Pq, Pd, Mq, Md)
                T48.LAMBDA_DROP = old
                Dlf = np.full_like(D_rssi, np.inf)
                Dlf[rows, keep] = Dl[rows, keep]
                res['lambda_curve'][lv][f'{lam:.1f}'] = M_(errs(Dlf))

        if lv == 'L2':
            Qq_nc, Pq_nc, Mq_nc = frames(te_idx, ps, ds, dr, sd, use_centroid=False)
            Qd_nc, Pd_nc, Md_nc = frames(db_idx, use_centroid=False)
            Qq_nt, Pq_nt, Mq_nt = frames(te_idx, ps, ds, dr, sd, use_trunc=False)
            Qd_nt, Pd_nt, Md_nt = frames(db_idx, use_trunc=False)

            def masked(D):
                Dm3 = np.full_like(D_rssi, np.inf)
                Dm3[rows, keep] = D[rows, keep]
                return M_(errs(Dm3))

            abl = {
                'full': M_(e_full),
                'no_centroid': masked(T48.anchor_dists(Qq_nc, Qd_nc, Pq_nc, Pd_nc,
                                                       Mq_nc, Md_nc)),
                'no_truncation': masked(T48.anchor_dists(Qq_nt, Qd_nt, Pq_nt, Pd_nt,
                                                         Mq_nt, Md_nt)),
                'no_uot': masked(T48.anchor_dists(Qq, Qd, Pq, Pd, Mq, Md, use_uot=False)),
                'no_pi': masked(T48.anchor_dists(Qq, Qd, Pq, Pd, Mq, Md, use_pi=False)),
                'no_delta': masked(T48.anchor_dists(Qq, Qd, Pq, Pd, Mq, Md, use_delta=False)),
                'no_gating': masked(T48.anchor_dists(Qq, Qd, Pq, Pd, Mq, Md, use_gating=False)),
                'no_hybrid': M_(errs(T48.anchor_dists(Qq, Qd, Pq, Pd, Mq, Md))),
            }
            res['ablations_L2'] = abl
        print(f'  [{lv}] full={res["results"][lv]["full"]["median"]:.3f}/'
              f'{res["results"][lv]["full"]["p90"]:.3f} best_base={best_name}'
              f'({base[best_name]["median"]:.3f}/{base[best_name]["p90"]:.3f})', flush=True)

    # ---- 主判据 A ----
    gate_a = {}
    ok_all = True
    for lv in ('clean', 'L1'):
        r = res['results'][lv]
        gain = 100.0 * (r['best_baseline_median'] - r['full']['median']) / r['best_baseline_median']
        p90_ok = r['full']['p90'] <= r['best_baseline_p90']
        gate_a[lv] = {'median_gain_pct': round(gain, 2), 'p90_ok': bool(p90_ok),
                      'pass': bool(gain >= 10.0 and p90_ok)}
        ok_all &= gate_a[lv]['pass']

    # ---- 主判据 B（符号不翻转）----
    sign = {}
    for lv in ('clean', 'L1'):
        ref = res['results'][lv]['best_baseline_median']
        signs = []
        for kk in K_LIST:
            v = res['K_scan'][lv][str(kk)]['median']
            signs.append(np.sign(ref - v))
        for lam, m in res['lambda_curve'][lv].items():
            signs.append(np.sign(ref - m['median']))
        for b, m in res['beta_arm'][lv].items():
            signs.append(np.sign(ref - m['median']))
        sign[lv] = {'n': len(signs), 'n_positive': int(sum(1 for s in signs if s > 0)),
                    'no_flip': bool(all(s > 0 for s in signs))}
    gate_b = all(sign[lv]['no_flip'] for lv in ('clean', 'L1'))

    # ---- beta=0 退化校验 ----
    deg = {}
    for lv in NOISE:
        a = res['beta_arm'][lv]['0.00']
        b = res['results'][lv]['baselines']['rssi']
        deg[lv] = {'median_equal': bool(abs(a['median'] - b['median']) < 1e-9),
                   'p90_equal': bool(abs(a['p90'] - b['p90']) < 1e-9)}
    best_beta = {lv: min(res['beta_arm'][lv], key=lambda k: res['beta_arm'][lv][k]['median'])
                 for lv in NOISE}

    res['gate_result'] = {
        'A': gate_a, 'A_pass': bool(ok_all),
        'B': sign, 'B_pass': bool(gate_b),
        'L2': {'full': res['results']['L2']['full'],
               'rssi': res['results']['L2']['baselines']['rssi'],
               'turned_positive': bool(res['results']['L2']['full']['median']
                                       < res['results']['L2']['baselines']['rssi']['median'])},
        'beta0_degenerates_to_rssi': deg,
        'best_beta_per_level': best_beta,
        'beta_mechanism_useful': bool(any(b != '0.00' for b in best_beta.values())),
        'conclusion': ('主判据 A、B 均满足：clean/L1 相对四基线最优者仍 ≥10% 且 P90 不劣，'
                       '参数区间内符号不翻转' if (ok_all and gate_b) else
                       '主判据未全满足，按数值如实报，不挑参数救场'),
    }
    res['elapsed_s'] = round(time.time() - t_all, 1)
    path = os.path.join(OUT, 't50_p5_q2_upgrade.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print('[T50] WROTE', path, 'elapsed', res['elapsed_s'], 's', flush=True)
    print(json.dumps(res['gate_result'], ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
