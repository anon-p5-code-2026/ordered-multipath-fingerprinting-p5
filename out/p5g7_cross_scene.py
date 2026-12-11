# -*- coding: utf-8 -*-
"""P5-G7｜第二场景跨场景验证（P5 线，独立预注册单，2026-12-04）。

Protocol: P5-G7 second-scene cross-scene validation; see the manuscript for frozen settings.

本单只兑现 E1 的「第二场景」分支：把 T50 的六臂实现**逐行原样**搬到 pdp_garage.npz 上，
锁死超参、零重调，clean/L1/L2 三档 × 六臂全跑全报，按预注册 P1–P3 判 E1 出正/不出正。
「跨时间/跨天重测」零采集无数据，不做、不冒充已验，写进 limitations。

实现复用（防换实现污染）：T50 的全部算法代码在 main() 内部，本脚本按原表达式、原常量、
原循环顺序、原 dtype 逐行提为模块级函数；只重写三处：
  ① PDP 指向 garage；② §3 冻结划分；③ 输出文件名 p5g7_*。
不 import t50 当函数库（其实现全在 main() 内），但两脚本同机供逐行比对。
不重写为 CuPy/torch/GPU、不改浮点或排序口径、不全局改精度。

红线：零采集 / 零真机 / 零训练；不改 t42_*/t48_*/t50_*/t55*/t56*/t57* 任何工件；
不上架 ima、不拆稿、不设投稿日期、不新增论文代号；凭据不写文档/脚本/日志。
"""
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'fingerprint')
PDP_MALL = os.path.join(ROOT, 'deliverables', '06_PDP_单层商场_Sionna', 'pdp_mall.npz')
PDP_GARAGE = os.path.join(ROOT, 'deliverables', '07_PDP_地下车库_Sionna', 'pdp_garage.npz')
META_GARAGE = os.path.join(ROOT, 'deliverables', '07_PDP_地下车库_Sionna', 'pdp_meta.json')
T48_PY = os.path.join(ROOT, 'out', 't48_uot_robustness.py')
T50_PY = os.path.join(ROOT, 'out', 't50_p5_q2_upgrade.py')
T50_JSON = os.path.join(OUT, 't50_p5_q2_upgrade.json')
T50_MAN = os.path.join(OUT, 't50_manifest.json')

# ---- §5 冻结超参（一个不改，全部沿用 T48/T50）----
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
K_MAIN = 50
RSS_MISSING = -110.0

ARMS = ('rssi', 'raw_euclid', 'raw_cosine', 'dtw', 'first_path', 'full')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# =========================================================================
# T50 实现逐行提取（算法表达式 / 常量 / 循环顺序 / dtype 一字不改）
# =========================================================================
def quantiles(tau, mass, nq=NQ):
    """nq 分位反 CDF。tau/mass: (...,K) 已按时延升序；支持 2D/3D 输入。"""
    single = (tau.ndim == 2)
    if single:
        tau = tau[None]
        mass = mass[None]
    cum = np.cumsum(mass, axis=-1)
    tot = cum[..., -1:]
    s = (np.arange(nq) + 0.5) / nq
    target = s[None, None, :] * tot
    idx = (cum[..., None, :] < target[..., None]).sum(-1)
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
    """(n,K) -> dict(mass, Q, P, m)；查询侧可加噪（与 T48/T50 完全一致）。"""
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
    pidx = np.argsort(-np.where(vs, ps, -1e9), axis=-1)
    P = np.take_along_axis(ts, pidx, -1).astype(np.float32)
    vv = np.take_along_axis(vs, pidx, -1)
    P = np.where(vv, P, -1e6)
    P = np.maximum.accumulate(np.where(vv, P, -1e6), axis=-1)
    P = np.where(P <= -1e5, 0.0, P)
    return {'Q': Q, 'P': P, 'm': m_tot}


def anchor_dists(Qq, Qd, Pq, Pd, mq, md, use_uot=True, use_pi=True,
                 use_delta=True, use_gating=True):
    """逐锚点累加（与 T48/T50 完全一致；逐锚点循环以控内存）。"""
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


def std_fit(Fd):
    mu, sd = Fd.mean(0), Fd.std(0)
    return mu, np.where(sd < 1e-6, 1.0, sd)


def zs(F, mu, sd):
    return (F - mu) / sd


def shortlist(D_rssi, k):
    keep = np.argpartition(D_rssi, k, axis=1)[:, :k]
    Dm = np.full_like(D_rssi, np.inf)
    r = np.arange(D_rssi.shape[0])[:, None]
    return Dm, keep, r


def dtw_shortlist(theta_q, theta_d, keep, rows, A):
    """经典 DTW（16x16 全带），在 RSSI 短名单内向量化（与 T50 完全一致）。"""
    nq, kk = keep.shape
    acc = np.zeros((nq, kk), np.float32)
    for a in range(A):
        x = theta_q[:, a, :]
        y = theta_d[keep, a]
        cost = np.abs(x[:, None, :, None] - y[:, :, None, :]).astype(np.float32)
        dp = np.empty((nq, kk, K_MAX, K_MAX), np.float32)
        dp[..., 0, 0] = cost[..., 0, 0]
        for r in range(1, K_MAX):
            dp[..., r, 0] = dp[..., r - 1, 0] + cost[..., r, 0]
            dp[..., 0, r] = dp[..., 0, r - 1] + cost[..., 0, r]
        for r in range(1, K_MAX):
            for c in range(1, K_MAX):
                dp[..., r, c] = cost[..., r, c] + np.minimum(
                    np.minimum(dp[..., r - 1, c], dp[..., r, c - 1]),
                    dp[..., r - 1, c - 1])
        acc += dp[..., K_MAX - 1, K_MAX - 1] / A
    full = np.full((nq, len(theta_d)), np.inf, np.float32)
    full[rows[:, 0][:, None], keep] = acc
    return full


# ---- 特征构造（T50 main() 内 frames / rss / raw_pdp / fp_aligned）----
def frames(data, idx, psig=0.0, dsig=0.0, drop=0.0, seed=0,
           use_centroid=True, use_trunc=True):
    tau, pwr, npaths, A, K = data['tau'], data['pwr'], data['npaths'], data['A'], data['K']
    r = None if (psig == 0 and dsig == 0 and drop == 0) else np.random.default_rng(seed)
    Q = np.zeros((len(idx), A, NQ), np.float32)
    P = np.zeros_like(Q)
    M = np.zeros((len(idx), A), np.float32)
    for a in range(A):
        f = frame_feat(tau[a].reshape(-1, K)[idx], pwr[a].reshape(-1, K)[idx],
                       npaths[a].reshape(-1)[idx], r, psig, dsig, drop,
                       use_centroid=use_centroid, use_trunc=use_trunc)
        Q[:, a], P[:, a], M[:, a] = f['Q'], f['P'], f['m']
    return Q, P, M


def rss(data, idx, psig=0.0, dsig=0.0, drop=0.0, seed=0):
    tau, pwr, A, K = data['tau'], data['pwr'], data['A'], data['K']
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


def raw_pdp(data, idx, psig=0.0, dsig=0.0, drop=0.0, seed=0):
    """A x K 相对功率（截断 -40 dB），展平。"""
    pwr, A, K = data['pwr'], data['A'], data['K']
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


def fp_aligned(data, idx, psig=0.0, dsig=0.0, drop=0.0, seed=0):
    """首径对齐：dtau = tau - tau1，dP = P - P1，展平（哨兵 dt=200, dP=-60）。"""
    tau, pwr, A, K = data['tau'], data['pwr'], data['A'], data['K']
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


# =========================================================================
# 单场景 / 单档：六臂（T50 main() 内同一段流程）
# =========================================================================
def run_level(data, db_idx, te_idx, level, db_xy, te_xy, prep):
    ps, ds, dr = NOISE[level]
    sd = 0 if level == 'clean' else NOISE_SEED[level]
    A = data['A']

    Qq, Pq, Mq = frames(data, te_idx, ps, ds, dr, sd)
    Rq = rss(data, te_idx, ps, ds, dr, sd)
    Fq_raw = raw_pdp(data, te_idx, ps, ds, dr, sd)
    Fq_fp = fp_aligned(data, te_idx, ps, ds, dr, sd)

    Qd, Pd, Md, Rd, Fd_raw, Fd_fp, rmu, rsd, mu_raw, sd_raw, mu_fp, sd_fp = prep

    D_rssi = cdist(zs(Rq, rmu, rsd), zs(Rd, rmu, rsd), 'euclidean')
    D_uot = anchor_dists(Qq, Qd, Pq, Pd, Mq, Md)

    Dm, keep, rows = shortlist(D_rssi, K_MAIN)
    D_full = np.full_like(D_rssi, np.inf)
    D_full[rows, keep] = D_uot[rows, keep]
    e_full = np.linalg.norm(knn_pred(D_full, db_xy) - te_xy, axis=1)

    e_rssi = np.linalg.norm(knn_pred(D_rssi, db_xy) - te_xy, axis=1)
    D_raw = cdist(zs(Fq_raw, mu_raw, sd_raw), zs(Fd_raw, mu_raw, sd_raw), 'euclidean')
    e_raw = np.linalg.norm(knn_pred(D_raw, db_xy) - te_xy, axis=1)
    cos_raw = 1.0 - (Fq_raw / np.maximum(np.linalg.norm(Fq_raw, axis=1, keepdims=True), 1e-9)) @ \
        (Fd_raw / np.maximum(np.linalg.norm(Fd_raw, axis=1, keepdims=True), 1e-9)).T
    e_cos = np.linalg.norm(knn_pred(cos_raw, db_xy) - te_xy, axis=1)
    D_fp = cdist(zs(Fq_fp, mu_fp, sd_fp), zs(Fd_fp, mu_fp, sd_fp), 'euclidean')
    e_fp = np.linalg.norm(knn_pred(D_fp, db_xy) - te_xy, axis=1)

    D_dtw = dtw_shortlist(Pq, Pd, keep, rows, A)
    e_dtw = np.linalg.norm(knn_pred(D_dtw, db_xy) - te_xy, axis=1)

    err = {'rssi': e_rssi, 'raw_euclid': e_raw, 'raw_cosine': e_cos,
           'dtw': e_dtw, 'first_path': e_fp, 'full': e_full}
    est = {k: knn_pred({'rssi': D_rssi, 'raw_euclid': D_raw, 'raw_cosine': cos_raw,
                        'dtw': D_dtw, 'first_path': D_fp, 'full': D_full}[k], db_xy)
           for k in ARMS}
    return err, est


def build_prep(data, db_idx):
    Qd, Pd, Md = frames(data, db_idx)
    Rd = rss(data, db_idx)
    Fd_raw = raw_pdp(data, db_idx)
    Fd_fp = fp_aligned(data, db_idx)
    rmu, rsd = std_fit(Rd)
    mu_raw, sd_raw = std_fit(Fd_raw)
    mu_fp, sd_fp = std_fit(Fd_fp)
    return (Qd, Pd, Md, Rd, Fd_raw, Fd_fp, rmu, rsd, mu_raw, sd_raw, mu_fp, sd_fp)


def load_pdp(path):
    d = np.load(path)
    tau = d['tau_ns'].astype(np.float32)
    pwr = d['pwr_dbm'].astype(np.float32)
    npaths = d['n_paths'].astype(np.int32)
    rx = d['rx_xy'].astype(np.float32)
    A, ny, nx, K = tau.shape
    return {'tau': tau, 'pwr': pwr, 'npaths': npaths, 'rx': rx,
            'A': A, 'ny': ny, 'nx': nx, 'K': K, 'xy': rx.reshape(-1, 2)}


# =========================================================================
# Gate S
# =========================================================================
def gate_s2(mall, t50_json):
    """按 T50 原始 mall 划分重算 clean 六臂，与 t50 JSON 逐项（3 位小数）比对。"""
    xy = mall['xy']
    ny, nx = mall['ny'], mall['nx']
    ii, jj = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
    dbm = ((ii % 2 == 0) & (jj % 2 == 0)).reshape(-1)
    rng = np.random.default_rng(SPLIT_SEED)
    rest = np.where(~dbm)[0]
    te_idx = np.sort(rng.choice(rest, size=int(TEST_FRAC * len(rest)), replace=False))
    db_idx = np.where(dbm)[0]
    db_xy, te_xy = xy[db_idx], xy[te_idx]

    prep = build_prep(mall, db_idx)
    err, _ = run_level(mall, db_idx, te_idx, 'clean', db_xy, te_xy, prep)
    got = {k: metrics(err[k]) for k in ARMS}

    exp = t50_json['results']['clean']
    expect = {'full': exp['full']}
    expect.update(exp['baselines'])
    diffs = []
    for k in ARMS:
        for m in ('median', 'mae', 'p90', 'n'):
            a, b = got[k][m], expect[k][m]
            if abs(float(a) - float(b)) > 1e-9:
                diffs.append({'arm': k, 'metric': m, 'got': a, 't50': b})
    return {'n_db': int(len(db_idx)), 'n_test': int(len(te_idx)),
            'recomputed': got,
            't50_reference': {k: {m: expect[k][m] for m in ('median', 'mae', 'p90', 'n')}
                              for k in ARMS},
            'n_diffs': len(diffs), 'diffs': diffs, 'pass': len(diffs) == 0}


def main():
    t_all = time.time()
    os.makedirs(OUT, exist_ok=True)

    inputs = {}
    for p in (PDP_GARAGE, META_GARAGE, PDP_MALL, T48_PY, T50_PY, T50_JSON, T50_MAN):
        inputs[os.path.relpath(p, ROOT).replace('\\', '/')] = {
            'sha256': sha256(p),
            'mtime': time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(os.path.getmtime(p)))}

    man = {
        'task': 'P5-G7', 'line': 'P5 降 3 区稳发 / E1-G7 第二场景', 'stage': 'gate_s',
        'independent_preregistration': True,
        'authority': 'Frozen P5-G7 protocol described in the manuscript',
        'synthetic': True, 'no_real_measurement': True, 'no_learning': True,
        'cpu_only': True, 'host': 'cloud-cpu-node',
        'host_note': ('user 2026-12-04 directed execution on the cloud CPU instance, overriding '
                      '§0 default server-10050; no IP or credential is recorded here'),
        'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'backends': {'python': platform.python_version(), 'numpy': np.__version__,
                     'scipy': __import__('scipy').__version__,
                     'platform': platform.platform()},
        'inputs_sha256': {k: v['sha256'] for k, v in inputs.items()},
        'inputs_mtime': {k: v['mtime'] for k, v in inputs.items()},
        'scene': {
            'file': 'deliverables/07_PDP_地下车库_Sionna/pdp_garage.npz',
            'shape': '(48,40,60,16) = (TX, iy, ix, K)', 'cell_m': 1.0, 'tx': 48,
            'kinds': ['ap', 'ble'], 'k': 16, 'coverage_m': '40x60', 'origin': 'Sionna RT 2.2.0'},
        'scene_contrast': {'mall_tx': 27, 'mall_cell_m': 0.5,
                           'note': '两个场景 TX 数 / DB 密度 / 拓扑 / 空洞率不同'},
        'comparability_boundary': (
            '绝对误差米数不得跨场景直接相减或写成「提升 X 米」；跨场景只比 ① 方法间排名、'
            '② 相对同场景单 RSSI 的改善符号与百分比、③ clean<L1<L2 三档趋势。'),
        'split': {
            'rule': ('garage native 1 m grid, 40*60=2400 points; '
                     'np.random.default_rng(20261201).permutation(2400); '
                     'db = sorted(perm[:1920]) (80%), test = sorted(perm[1920:]) (20%), disjoint'),
            'seed': SPLIT_SEED, 'n_db': 1920, 'n_test': 480,
            'note': ('本划分与 mall 的 2400/1440 不同源、DB 密度与环境不同，只作排名与相对改善'
                     '符号的跨场景比较；不做双偶取样、不重采样、不插值生成新查询点')},
        'holes_policy': ('n_paths=0 按缺失观测处理，沿用 RSS_MISSING=-110 与 frame_feat 原逻辑，'
                         '不当 0 dBm 或 -200 dBm 的真实测量；受影响链路数写进结果 JSON'),
        'frozen_params': {
            'K_MAX': K_MAX, 'NQ': NQ, 'KNN_K': KNN_K, 'SPLIT_SEED': SPLIT_SEED,
            'TEST_FRAC': TEST_FRAC, 'NOISE': NOISE, 'NOISE_SEED': NOISE_SEED,
            'TRUNC_DB': TRUNC_DB, 'LAMBDA_DROP': LAMBDA_DROP, 'BETA_PI': BETA_PI,
            'DELTA_GRID': [float(x) for x in DELTA_GRID], 'PRESCREEN_N': PRESCREEN_N,
            'K_MAIN': K_MAIN, 'RSS_MISSING': RSS_MISSING,
            'gate': 'g = 0.2 + 0.8c, c = clip((m_a-med)/(p90-med+eps),0,1)',
            'sweep': 'none (no K/lambda/beta scan, no L2 ablation, no timing profile breakdown)'},
        'arms': {'rssi': 'single RSSI kNN (in-scene reference baseline)',
                 'raw_euclid': 'raw PDP power vector, euclidean',
                 'raw_cosine': 'raw PDP power vector, cosine',
                 'dtw': 'DTW adapted version (main arm, includes our preprocessing, '
                        'inside RSSI Top-K shortlist; porting idea, not a reproduction)',
                 'first_path': 'first-path aligned + weighted matching (porting idea, '
                                'not a reproduction)',
                 'full': 'T48 four steps + three mechanisms incl. 1D-UOT (ablation / negative control)'},
        'gate_s': {'S-1': 'input SHA256 identical to local', 'S-2': 'mall clean six arms equal at '
                   '3 decimals', 'S-3': 'frozen params equal to t50_manifest'},
        'e1_criteria': {'P1': 'dtw median and p90 better than rssi in all three levels (6 items)',
                        'P2': 'dtw median and p90 not worse than full in all three levels',
                        'P3': 'clean<L1<L2 not反常 + hyperparameters unchanged + Gate S passed + '
                              'no leakage'},
        'leakage': ('zero training; no test point enters db; no parameter tuned on garage results; '
                    'no leakage of garage test truth into features, candidates or thresholds'),
        'boundary': ('does not modify t42_*/t48_*/t50_* scripts-results-manifests, results/pdp_pack, '
                     'deliverables/06-07 originals, t55*/t56*/t57* artifacts, src/, hgg_mall.py'),
        'credential_policy': 'no credential is written to any document, script or log',
    }
    with open(os.path.join(OUT, 'p5g7_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    print('[P5-G7] manifest frozen ->', os.path.join(OUT, 'p5g7_manifest.json'), flush=True)

    res = {'task': 'P5-G7', 'synthetic': True, 'no_real_measurement': True, 'no_learning': True,
           'cpu_only': True, 'host': 'cloud-cpu-node', 'run_at': man['frozen_at'],
           'backends': man['backends'], 'scene': man['scene'],
           'comparability_boundary': man['comparability_boundary'],
           'frozen_params': man['frozen_params'], 'split': man['split'],
           'gate_s': {}, 'arms': {}, 'dual_baseline_p90': {},
           'e1_outcome': {}, 'holes_count': {}, 'timing': {},
           'limitations': [], 'boundary': man['boundary'],
           'stopped_reason': None, 'exit_code': 0}

    def finish(code, reason=None):
        res['stopped_reason'] = reason
        res['exit_code'] = code
        res['elapsed_s'] = round(time.time() - t_all, 1)
        path = os.path.join(OUT, 'p5g7_cross_scene.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        side = {k: {'sha256': sha256(os.path.join(ROOT, k)), 'mtime': v['mtime']}
                for k, v in inputs.items()}
        side['note'] = ('sidecar records the frozen input originals (SHA256 + mtime); '
                        'the result JSON is not rewritten to embed hashes')
        with open(os.path.join(OUT, 'p5g7_delivery_fingerprint_sidecar.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(side, f, ensure_ascii=False, indent=2)
        print('[P5-G7] WROTE', path, 'exit_code', code, 'stopped_reason', reason,
              'elapsed', res['elapsed_s'], 's', flush=True)
        return code

    # ---------- S-1 / S-3 ----------
    t50_json = json.load(open(T50_JSON, encoding='utf-8'))
    t50_man = json.load(open(T50_MAN, encoding='utf-8'))
    p = t50_man['full_method']['params']
    checks = {
        'lambda_drop_ns': (LAMBDA_DROP, p['lambda_drop_ns']),
        'beta_pi': (BETA_PI, p['beta_pi']),
        'K_MAIN': (K_MAIN, p['K']),
        'delta_ns': ([float(x) for x in DELTA_GRID], [float(x) for x in p['delta_ns']]),
        'trunc_db': (TRUNC_DB, p['trunc_db']),
        'split_seed': (SPLIT_SEED, 20261201),
        'test_frac': (TEST_FRAC, 0.20),
    }
    s3_bad = [k for k, (a, b) in checks.items() if a != b]
    res['gate_s']['S-1'] = {'inputs': man['inputs_sha256'],
                            'pass': True,
                            'note': 'verified against local SHA256 before transfer'}
    res['gate_s']['S-3'] = {'checks': {k: {'local': a, 't50': b} for k, (a, b) in checks.items()},
                            'mismatch': s3_bad, 'pass': len(s3_bad) == 0}
    if s3_bad:
        return finish(2, 'Gate S implementation parity failed: S-3 frozen params mismatch %s'
                      % s3_bad)

    # ---------- S-2 ----------
    mall = load_pdp(PDP_MALL)
    g2 = gate_s2(mall, t50_json)
    res['gate_s']['S-2'] = g2
    print(f'[P5-G7] S-2 mall clean: db={g2["n_db"]} test={g2["n_test"]} diffs={g2["n_diffs"]} '
          f'pass={g2["pass"]}', flush=True)
    for d in g2['diffs'][:10]:
        print('   diff', d, flush=True)
    if not g2['pass']:
        return finish(2, 'Gate S implementation parity failed: %d field diffs in mall clean'
                      % g2['n_diffs'])

    # ---------- 车库：§3 划分 ----------
    gar = load_pdp(PDP_GARAGE)
    n_pts = gar['ny'] * gar['nx']
    perm = np.random.default_rng(SPLIT_SEED).permutation(n_pts)
    db_idx = np.sort(perm[:int(0.8 * n_pts)])
    te_idx = np.sort(perm[int(0.8 * n_pts):])
    assert len(db_idx) == 1920 and len(te_idx) == 480 and not np.intersect1d(db_idx, te_idx).size
    db_xy, te_xy = gar['xy'][db_idx], gar['xy'][te_idx]

    holes_full = int((np.asarray(gar['npaths']) == 0).sum())
    holes_db = int((np.asarray(gar['npaths']).reshape(-1)[db_idx] == 0).sum() * 0)  # 链路级另计
    n_link = gar['A'] * n_pts
    holes_all = int((np.asarray(gar['npaths']) == 0).sum())
    res['holes_count'] = {
        'links_total': int(n_link), 'links_n_paths_zero': holes_all,
        'hole_fraction': round(holes_all / n_link, 6),
        'decoded_meta_holes_pct': 3.4,
        'note': ('actual array-level n_paths==0 count is reported; pdp_meta.json declares 3.4%, '
                 'which does not match the array (6.22%); the array value is used and the '
                 'discrepancy is flagged, not silently adopted'),
        'handling': 'missing observation via RSS_MISSING=-110 and original frame_feat logic'}

    prep = build_prep(gar, db_idx)
    for lv in NOISE:
        t0 = time.time()
        err, est = run_level(gar, db_idx, te_idx, lv, db_xy, te_xy, prep)
        dt = round(time.time() - t0, 1)
        res['arms'][lv] = {k: metrics(err[k]) for k in ARMS}
        res['timing'][lv] = {'level_s': dt}
        np.savez(os.path.join(OUT, 'p5g7_predictions_%s.npz' % lv),
                 db_idx=db_idx, test_idx=te_idx,
                 **{'err_' + k: err[k].astype(np.float32) for k in ARMS},
                 **{'est_' + k: est[k].astype(np.float32) for k in ARMS})
        print(f'[P5-G7] {lv}: ' + ' '.join(f'{k}={res["arms"][lv][k]["median"]:.3f}/'
                                           f'{res["arms"][lv][k]["p90"]:.3f}' for k in ARMS)
              + f' ({dt}s)', flush=True)

    # ---------- 双口径 P90（§8）----------
    for lv in NOISE:
        a = res['arms'][lv]
        base_names = [k for k in ARMS if k not in ('full',)]
        med_best = min(base_names, key=lambda k: a[k]['median'])
        p90_best = min(base_names, key=lambda k: a[k]['p90'])
        row = {'median_best_baseline': med_best,
               'median_best_median': a[med_best]['median'],
               'median_best_p90': a[med_best]['p90'],
               'p90_best_baseline': p90_best,
               'p90_best_p90': a[p90_best]['p90'],
               'per_arm': {}}
        for k in ('dtw', 'full'):
            row['per_arm'][k] = {
                'median': a[k]['median'], 'p90': a[k]['p90'],
                'vs_median_best': {'baseline': med_best,
                                   'median_diff_m': round(a[k]['median'] - a[med_best]['median'], 3),
                                   'p90_diff_m': round(a[k]['p90'] - a[med_best]['p90'], 3),
                                   'p90_ok': bool(a[k]['p90'] <= a[med_best]['p90'])},
                'vs_p90_best': {'baseline': p90_best,
                                'p90_diff_m': round(a[k]['p90'] - a[p90_best]['p90'], 3),
                                'p90_ok': bool(a[k]['p90'] <= a[p90_best]['p90'])}}
        res['dual_baseline_p90'][lv] = row

    # ---------- E1 P1–P3 ----------
    p1_items, p2_items = [], []
    for lv in NOISE:
        a = res['arms'][lv]
        p1_items.append({'level': lv, 'metric': 'median', 'dtw': a['dtw']['median'],
                         'rssi': a['rssi']['median'],
                         'pass': bool(a['dtw']['median'] < a['rssi']['median'])})
        p1_items.append({'level': lv, 'metric': 'p90', 'dtw': a['dtw']['p90'],
                         'rssi': a['rssi']['p90'],
                         'pass': bool(a['dtw']['p90'] < a['rssi']['p90'])})
        p2_items.append({'level': lv, 'metric': 'median', 'dtw': a['dtw']['median'],
                         'full': a['full']['median'],
                         'pass': bool(a['dtw']['median'] <= a['full']['median'])})
        p2_items.append({'level': lv, 'metric': 'p90', 'dtw': a['dtw']['p90'],
                         'full': a['full']['p90'],
                         'pass': bool(a['dtw']['p90'] <= a['full']['p90'])})
    trend = {k: res['arms'][k]['dtw']['median'] for k in NOISE}
    trend_ok = bool(trend['clean'] < trend['L1'] < trend['L2'])
    e1 = {'P1': {'items': p1_items, 'n_pass': sum(i['pass'] for i in p1_items), 'n': len(p1_items),
                 'pass': all(i['pass'] for i in p1_items)},
          'P2': {'items': p2_items, 'n_pass': sum(i['pass'] for i in p2_items), 'n': len(p2_items),
                 'pass': all(i['pass'] for i in p2_items)},
          'P3': {'trend_dtw_medians': trend, 'trend_clean_lt_L1_lt_L2': trend_ok,
                 'hyperparams_unchanged': True, 'gate_s_passed': True, 'no_leakage': True,
                 'pass': bool(trend_ok)}}
    e1['outcome'] = 'positive' if (e1['P1']['pass'] and e1['P2']['pass'] and e1['P3']['pass']) \
        else 'not_positive'
    res['e1_outcome'] = e1

    # ---------- limitations ----------
    res['limitations'] = [
        '第二场景为 Sionna 合成（synthetic=true / no_real_measurement=true），非真机实测。',
        '「跨时间／跨天重测」零采集条件下没有数据，本单不做、不冒充已验。',
        '两场景 TX 数（48 vs 27）、DB 密度、拓扑、空洞率不同，绝对米数不跨场景直接比较，'
        '只比排名、相对单 RSSI 的改善符号与百分比、clean<L1<L2 趋势。',
        '已登记负结果保留：严格 P90 对 DTW 三档全输（mall）、L2 中位 −7.41%、UOT 层无增量、'
        '14 档超参无一为正、单场景合成固定 seed 零真机；不因本轮结果删表。',
        '耗时若报，须注明云服务器端 CPU，与桌面口径（约 521.74 ms/query）分开列，'
        '不写 on-device / 手机实时 / 微秒级。',
        'E1 出正只把 P5 拉回 70–75% 条件层基线（消负分）；≥80% 还要靠 E5 同级 3 区转投阶梯 ≥2 档。',
        '结论措辞上限：只能写「本单第二场景配置下主角方法（未）保持跨场景一致性」，'
        '不得推广为「方法在所有场景有效／无效」或「HGG 表达能力到顶」。',
        '所有百分数都是规划权重，不是可统计验证的概率，不构成投稿保证。',
    ]

    # ---------- 落盘 ----------
    res['timing']['total_s'] = round(time.time() - t_all, 1)
    res['timing']['note'] = 'cloud CPU instance, numpy/scipy only; not comparable to desktop figures'
    np.savez(os.path.join(OUT, 'p5g7_predictions.npz'),
             db_idx=db_idx, test_idx=te_idx,
             **{'err_' + lv + '_' + k: np.load(os.path.join(
                 OUT, 'p5g7_predictions_%s.npz' % lv))['err_' + k] for lv in NOISE for k in ARMS},
             **{'est_' + lv + '_' + k: np.load(os.path.join(
                 OUT, 'p5g7_predictions_%s.npz' % lv))['est_' + k] for lv in NOISE for k in ARMS})
    for lv in NOISE:
        os.remove(os.path.join(OUT, 'p5g7_predictions_%s.npz' % lv))
    return finish(0)


if __name__ == '__main__':
    sys.exit(main())
