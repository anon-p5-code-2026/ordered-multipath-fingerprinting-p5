# -*- coding: utf-8 -*-
"""T48｜P5 稳健性重跑：质心对齐 1D-UOT + 序不变量（2026-12-02）。

Protocol: T48 P5 robustness experiment; see the manuscript for frozen settings.
问题：T42 的朴素序列匹配 clean 中位赢 44.9%，但 P90 从 8.735 恶化到 12.617，L1/L2 崩盘
      （−214% / −281%）。四步机理 + 三机制能否同时救 P90 与低 SNR？

红线：零采集、只用 pdp_mall.npz；不训练网络；不覆盖 t42_* 及任何既有结果；
      不写"首次引入最优传输"、不写"复现 CC-DTW/TWTT-MSML"、不写手机实时。

预注册（脚本启动即写盘 -> results/fingerprint/t48_manifest.json，早于计算）：
- 数据/划分/噪声与 T42 逐字一致：pdp_mall.npz、DB=双偶 1 m 子栅格 2400 点、
  测试=其余随机 20% seed 20261201 共 1440 点；clean / L1(3 dB,2 ns,15%) / L2(8 dB,6 ns,40%)。
- 四步机理：
  1) 质心对齐：τ' = τ − Σ m τ / Σ m（消钟偏），质量 m 为相对主峰的线性功率；
  2) 帧内相对功率归一化：P' = P − max P（截断到 [0, −25 dB]）；
  3) 1D-UOT 代理：把帧变成 16 分位反 CDF 向量 Q(16)，
     UOT = mean_j |Q_q[j] − Q_d[j]| + λ_drop·|m_q − m_d|，λ_drop=2.0 ns；
  4) 序不变量 π：按功率降序取时延序列 P(16)，π 距离 = mean_j |P_q[j] − P_d[j]|，β=0.5。
- 边角补丁：δ ∈ {−2,−1.5,−1,−0.5,0,0.5,1,1.5,2} ns 上取 min（写死）。
- 机制 A 软门控：锚点置信度 c = clip((m_a − med)/(p90 − med + eps),0,1)，权重 g = 0.2 + 0.8c。
- 机制 B 混合度量（预注册选"初筛再精排"）：先按 RSSI 距离取 top-50 候选，再按 UOT 距离精排。
- 机制 C 截断质量权重：[0, −25 dB] 截断 + 上述相对质量（去掉 T42 的 200 ns / −60 dB 硬填）。
- 消融：clean 与 L1 两档上做 7 个单项开关；三档都跑 full。
- 门槛：① clean 中位改善 ≥10%（对 RSSI 2.910）；② clean P90 < 8.735；③ L1/L2 相对 T42 朴素臂
  （9.761 / 18.988）改善，若仍劣于 RSSI（3.108 / 4.982）照报"未翻正"。
"""
import json
import os
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'fingerprint')
PDP = os.path.join(ROOT, 'deliverables', '06_PDP_单层商场_Sionna', 'pdp_mall.npz')

K_MAX = 16
NQ = 16
KNN_K = 3
SPLIT_SEED = 20261201
TEST_FRAC = 0.20
NOISE = {'clean': (0.0, 0.0, 0.0), 'L1': (3.0, 2.0, 0.15), 'L2': (8.0, 6.0, 0.40)}
NOISE_SEED = {'L1': 11, 'L2': 22}
TRUNC_DB = 25.0
LAMBDA_DROP = 2.0
BETA_PI = 0.5
DELTA_GRID = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
PRESCREEN_N = 50
RSS_MISSING = -110.0
ABLATE_LEVELS = ('clean', 'L1')
BASE_T42 = {'rssi': {'clean': (2.910, 8.735), 'L1': (3.108, 9.407), 'L2': (4.982, 13.698)},
            'naive': {'clean': (1.603, 12.617), 'L1': (9.761, 25.464), 'L2': (18.988, 35.543)}}


def build_manifest():
    return {
        'synthetic': True, 'no_learning': True, 'task': 'T48', 'line': 'P5',
        'authority': 'Frozen T48 protocol described in the manuscript',
        'data': {'file': 'deliverables/06_PDP_单层商场_Sionna/pdp_mall.npz',
                 'origin': 'Sionna ray tracing, synthetic'},
        'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'split': {'db': 'even row AND even col (1 m sub-grid), 2400 points',
                  'test': 'random 20% of the remainder, seed 20261201, 1440 points'},
        'mechanism': {
            'step1_centroid': "tau' = tau - sum(m*tau)/sum(m)",
            'step2_rel_power': "P' = P - max(P), truncated to [0, -25] dB",
            'step3_uot': ('16-quantile inverse-CDF vector Q; UOT = mean_j|Qq[j]-Qd[j]| + '
                          'lambda_drop*|m_q-m_d|; lambda_drop=%.1f ns' % LAMBDA_DROP),
            'step4_pi': ('power-descending delay sequence P(16); pi distance = mean_j|Pq[j]-Pd[j]|; '
                         'beta=%.1f' % BETA_PI),
            'delta_search_ns': [float(x) for x in DELTA_GRID],
            'snr_gate': 'c = clip((m_a-med)/(p90-med+eps),0,1); g = 0.2 + 0.8c',
            'hybrid': 'RSSI top-%d pre-screen, then UOT re-rank (chosen before the run)' % PRESCREEN_N,
            'truncation_db': TRUNC_DB,
        },
        'arms': {'full': 'all four steps + three mechanisms',
                 'ablation_single_switch': ['no_centroid', 'no_uot', 'no_pi', 'no_delta',
                                            'no_gating', 'no_hybrid', 'no_truncation'],
                 'ablation_levels': list(ABLATE_LEVELS)},
        'baseline_numbers_from_T42': BASE_T42,
        'gates': {'median_clean': '<= 2.910 * 0.9 (>=10% better than single RSSI)',
                  'p90_clean': '< 8.735',
                  'robustness': 'report L1/L2 vs T42 naive and vs single RSSI; if still worse, '
                                'mark as not turned positive'},
        'boundary': 'synthetic only; does not overwrite t42_multipath.json',
    }


def quantiles(tau, mass, nq=NQ):
    """nq 分位反 CDF。tau/mass: (...,K) 已按时延升序；支持 2D/3D 输入。"""
    single = (tau.ndim == 2)
    if single:
        tau = tau[None]
        mass = mass[None]
    cum = np.cumsum(mass, axis=-1)
    tot = cum[..., -1:]
    s = (np.arange(nq) + 0.5) / nq
    target = s[None, None, :] * tot                           # (n,A,nq)
    idx = (cum[..., None, :] < target[..., None]).sum(-1)      # (n,A,nq)
    idx = np.clip(idx, 1, tau.shape[-1] - 1)
    c0 = np.take_along_axis(cum, idx - 1, -1)
    c1 = np.take_along_axis(cum, idx, -1)
    t0 = np.take_along_axis(tau, idx - 1, -1)
    t1 = np.take_along_axis(tau, idx, -1)
    w = np.divide(target - c0, np.maximum(c1 - c0, 1e-12))
    out = (t0 + w * (t1 - t0)).astype(np.float32)
    return out[0] if single else out


def frame_feat(tau_a, pwr_a, n_a, rng=None, psig=0.0, dsig=0.0, drop=0.0,
               use_centroid=True, use_trunc=True):
    """(n,A,K) -> dict(tau', mass, m_tot, Q, P) ；查询侧可加噪。"""
    tau = tau_a.astype(np.float32).copy()
    pwr = pwr_a.astype(np.float32).copy()
    if rng is not None and dsig > 0:
        tau = np.maximum(tau + rng.standard_normal(tau.shape).astype(np.float32) * dsig, 0.0)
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
        valid = valid & (pwr >= peak - TRUNC_DB)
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

    Q = quantiles(ts, m)
    # 功率降序的时延序列（序不变量 π）；无效位前向填充，避免 nan 参与距离
    pidx = np.argsort(-np.where(vs, ps, -1e9), axis=-1)
    P = np.take_along_axis(ts, pidx, -1).astype(np.float32)
    vv = np.take_along_axis(vs, pidx, -1)
    P = np.where(vv, P, -1e6)
    P = np.maximum.accumulate(np.where(vv, P, -1e6), axis=-1)
    P = np.where(P <= -1e5, 0.0, P)
    return {'Q': Q, 'P': P, 'm': m_tot}


def anchor_dists(Qq, Qd, Pq, Pd, mq, md, use_uot=True, use_pi=True,
                 use_delta=True, use_gating=True):
    """逐锚点累加，返回 (nq, nd) 的总距离。逐锚点循环以控内存（(nq,nd,A) 太大）。"""
    nq, A = Qq.shape[0], Qq.shape[1]
    nd = Qd.shape[0]
    Dtot = np.zeros((nq, nd), np.float32)
    Wsum = np.zeros((nq, 1), np.float32)
    deltas = DELTA_GRID if use_delta else np.array([0.0])

    for a in range(A):
        Da = np.zeros((nq, nd), np.float32)
        if use_uot:
            best = np.full((nq, nd), np.inf, np.float32)
            for dlt in deltas:
                acc = np.zeros((nq, nd), np.float32)
                for j in range(NQ):
                    acc += np.abs((Qq[:, a, j] + dlt)[:, None] - Qd[:, a, j][None, :])
                np.minimum(best, acc / NQ, out=best)
            Da = best
            Da += (LAMBDA_DROP * np.abs(mq[:, a][:, None] - md[:, a][None, :])).astype(np.float32)
        if use_pi:
            for j in range(NQ):
                Da += (BETA_PI / NQ) * np.abs(Pq[:, a, j][:, None] - Pd[:, a, j][None, :])
        if use_gating:
            med = np.median(mq[:, a])
            p90 = np.percentile(mq[:, a], 90)
            c = np.clip((mq[:, a] - med) / max(p90 - med, 1e-6), 0, 1)
            g = (0.2 + 0.8 * c).astype(np.float32)[:, None]
            Dtot += g * Da
            Wsum += g
        else:
            Dtot += Da

    if use_gating:
        return Dtot / np.maximum(Wsum, 1e-6)
    return Dtot / A


def knn_pred(D, db_xy, k=KNN_K, chunk=512):
    out = np.zeros((D.shape[0], 2), np.float32)
    for i in range(0, D.shape[0], chunk):
        dd = D[i:i + chunk]
        idx = np.argpartition(dd, k, axis=1)[:, :k]
        dist = np.take_along_axis(dd, idx, 1)
        w = 1.0 / (dist + 1e-6)
        out[i:i + chunk] = (db_xy[idx] * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)
    return out


def metrics(err):
    return {'median': round(float(np.median(err)), 3),
            'mae': round(float(err.mean()), 3),
            'p90': round(float(np.percentile(err, 90)), 3),
            'n': int(len(err))}


def main():
    t_all = time.time()
    os.makedirs(OUT, exist_ok=True)
    d = np.load(PDP)
    tau = d['tau_ns'].astype(np.float32)
    pwr = d['pwr_dbm'].astype(np.float32)
    npaths = d['n_paths'].astype(np.int32)
    anc = d['anchor_db'].astype(np.float32)
    rx = d['rx_xy'].astype(np.float32)
    A, ny, nx, K = tau.shape
    xy = rx.reshape(-1, 2)

    ii, jj = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
    db_mask = ((ii % 2 == 0) & (jj % 2 == 0)).reshape(-1)
    rng = np.random.default_rng(SPLIT_SEED)
    rest = np.where(~db_mask)[0]
    te_idx = np.sort(rng.choice(rest, size=int(TEST_FRAC * len(rest)), replace=False))
    db_idx = np.where(db_mask)[0]

    man = build_manifest()
    man['n_db'], man['n_test'] = int(len(db_idx)), int(len(te_idx))
    with open(os.path.join(OUT, 't48_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    print('[T48] manifest frozen ->', os.path.join(OUT, 't48_manifest.json'), flush=True)

    def feats(idx, psig=0.0, dsig=0.0, drop=0.0, seed=0, use_centroid=True, use_trunc=True):
        r = None if (psig == 0 and dsig == 0 and drop == 0) else np.random.default_rng(seed)
        Q = np.zeros((len(idx), A, NQ), np.float32)
        P = np.zeros((len(idx), A, NQ), np.float32)
        M = np.zeros((len(idx), A), np.float32)
        for a in range(A):
            f = frame_feat(tau[a].reshape(-1, K)[idx], pwr[a].reshape(-1, K)[idx],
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
            out[:, a] = np.where(pl > 0, 10 * np.log10(np.maximum(pl, 1e-30)), RSS_MISSING)
        return np.where(out > -150.0, out, RSS_MISSING)

    Qd, Pd, Md = feats(db_idx)
    Rd = rss(db_idx)
    db_xy, te_xy = xy[db_idx], xy[te_idx]
    rmu, rsd = Rd.mean(0), np.where(Rd.std(0) < 1e-6, 1.0, Rd.std(0))

    res = {'synthetic': True, 'no_learning': True, 'task': 'T48',
           'run_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
           'data': man['data'], 'split': man['split'], 'mechanism': man['mechanism'],
           'backends': 'numpy CPU only', 'baseline_T42': BASE_T42,
           'results': {}, 'ablations': {}, 'timing_s': {}}

    def run_full(level):
        ps, ds, dr = NOISE[level]
        sd = 0 if level == 'clean' else NOISE_SEED[level]
        t0 = time.time()
        Qq, Pq, Mq = feats(te_idx, ps, ds, dr, sd)
        Rq = rss(te_idx, ps, ds, dr, sd)
        D = anchor_dists(Qq, Qd, Pq, Pd, Mq, Md)
        # 机制 B：RSSI 初筛 top-N 再精排
        rz = (Rq - rmu) / rsd
        dz = (Rd - rmu) / rsd
        rssi_d = cdist(rz, dz, 'euclidean')
        keep = np.argpartition(rssi_d, PRESCREEN_N, axis=1)[:, :PRESCREEN_N]
        Dm = np.full_like(D, np.inf)
        rows = np.arange(len(te_idx))[:, None]
        Dm[rows, keep] = D[rows, keep]
        e = np.linalg.norm(knn_pred(Dm, db_xy) - te_xy, axis=1)
        t1 = time.time() - t0
        # 纯 RSSI 臂（同噪声，作同次运行对照）
        e_r = np.linalg.norm(knn_pred(rssi_d, db_xy) - te_xy, axis=1)
        res['timing_s'][level] = round(t1, 1)
        out = {'full': metrics(e), 'rssi_same_run': metrics(e_r)}
        out['median_gain_pct'] = round(100.0 * (out['rssi_same_run']['median']
                                                - out['full']['median'])
                                       / max(out['rssi_same_run']['median'], 1e-9), 2)
        print(f'  [{level}] full={out["full"]["median"]:.3f}/{out["full"]["p90"]:.3f} '
              f'rssi={out["rssi_same_run"]["median"]:.3f}/{out["rssi_same_run"]["p90"]:.3f} '
              f'gain={out["median_gain_pct"]:+.1f}% ({t1:.1f}s)', flush=True)
        return out, (Qq, Pq, Mq, Rq, rssi_d, db_xy, te_xy)

    cache = {}
    for lv in NOISE:
        out, ctx = run_full(lv)
        res['results'][lv] = out
        cache[lv] = ctx

    # ---- 消融（clean / L1；单项关闭）----
    for lv in ABLATE_LEVELS:
        ps, ds, dr = NOISE[lv]
        sd = 0 if lv == 'clean' else NOISE_SEED[lv]
        Qq, Pq, Mq = feats(te_idx, ps, ds, dr, sd)
        Qq_nc, Pq_nc, Mq_nc = feats(te_idx, ps, ds, dr, sd, use_centroid=False)
        Qq_nt, Pq_nt, Mq_nt = feats(te_idx, ps, ds, dr, sd, use_trunc=False)
        Qd_nc, Pd_nc, Md_nc = feats(db_idx, use_centroid=False)
        Qd_nt, Pd_nt, Md_nt = feats(db_idx, use_trunc=False)
        rssi_d = cache[lv][4]
        db_xy, te_xy = cache[lv][5], cache[lv][6]

        variants = {
            'full': (Qq, Pq, Mq, Qd, Pd, Md, dict()),
            'no_centroid': (Qq_nc, Pq_nc, Mq_nc, Qd_nc, Pd_nc, Md_nc, dict()),
            'no_truncation': (Qq_nt, Pq_nt, Mq_nt, Qd_nt, Pd_nt, Md_nt, dict()),
            'no_uot': (Qq, Pq, Mq, Qd, Pd, Md, dict(use_uot=False)),
            'no_pi': (Qq, Pq, Mq, Qd, Pd, Md, dict(use_pi=False)),
            'no_delta': (Qq, Pq, Mq, Qd, Pd, Md, dict(use_delta=False)),
            'no_gating': (Qq, Pq, Mq, Qd, Pd, Md, dict(use_gating=False)),
        }
        rows = {}
        for name, (a1, b1, c1, a2, b2, c2, kw) in variants.items():
            D = anchor_dists(a1, a2, b1, b2, c1, c2, **kw)
            if name == 'full':
                keep = np.argpartition(rssi_d, PRESCREEN_N, axis=1)[:, :PRESCREEN_N]
                Dm = np.full_like(D, np.inf)
                Dm[np.arange(len(te_idx))[:, None], keep] = D[np.arange(len(te_idx))[:, None], keep]
            else:
                Dm = D
            e = np.linalg.norm(knn_pred(Dm, db_xy) - te_xy, axis=1)
            rows[name] = metrics(e)
            print(f'  [{lv}] abl {name:14s} {rows[name]["median"]:.3f}/{rows[name]["p90"]:.3f}',
                  flush=True)
        # no_hybrid 单独：full 但不做 RSSI 初筛
        D = anchor_dists(Qq, Qd, Pq, Pd, Mq, Md)
        e = np.linalg.norm(knn_pred(D, db_xy) - te_xy, axis=1)
        rows['no_hybrid'] = metrics(e)
        print(f'  [{lv}] abl no_hybrid      {rows["no_hybrid"]["median"]:.3f}/'
              f'{rows["no_hybrid"]["p90"]:.3f}', flush=True)
        res['ablations'][lv] = rows

    c = res['results']['clean']['full']
    g1 = c['median'] <= 0.9 * BASE_T42['rssi']['clean'][0]
    g2 = c['p90'] < BASE_T42['rssi']['clean'][1]
    rob = {}
    for lv in ('L1', 'L2'):
        r = res['results'][lv]['full']
        rob[lv] = {'median': r['median'], 'p90': r['p90'],
                   'vs_T42_naive_median': BASE_T42['naive'][lv][0],
                   'improved_vs_naive': bool(r['median'] < BASE_T42['naive'][lv][0]),
                   'still_worse_than_rssi': bool(r['median'] > BASE_T42['rssi'][lv][0])}
    res['gate_result'] = {
        'median_clean': c['median'], 'median_threshold': round(0.9 * BASE_T42['rssi']['clean'][0], 3),
        'gate1_median_10pct': bool(g1),
        'p90_clean': c['p90'], 'p90_threshold': BASE_T42['rssi']['clean'][1],
        'gate2_p90_better_than_rssi': bool(g2),
        'robustness': rob,
        'pass': bool(g1 and g2),
        'conclusion': ('双主判据均过：clean 中位 ≥10% 改善且 P90 赢过单 RSSI'
                       if (g1 and g2) else
                       '未达双主判据；按数值如实报，不调 α、不挑配置'),
    }
    res['elapsed_s'] = round(time.time() - t_all, 1)
    path = os.path.join(OUT, 't48_uot_robustness.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print('[T48] WROTE', path, 'elapsed', res['elapsed_s'], 's', flush=True)
    print(json.dumps(res['gate_result'], ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

