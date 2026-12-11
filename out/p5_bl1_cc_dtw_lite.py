# -*- coding: utf-8 -*-
"""P5-BL-1｜CC-DTW-lite 外部基线（2026-12-09 预注册）。

Protocol: P5-BL-1 CC-DTW-lite baseline; see the manuscript for frozen settings.

只新增 out/p5_bl1_cc_dtw_lite.py 与 results/fingerprint/p5bl1/。
复用 out/p5g7_cross_scene.py 的 load_pdp/build_prep/run_level 与全部冻结常量，
严禁调用其 main()；不改任何冻结源与 PDP 原始工件。

CC-DTW-lite：
  每 anchor 取 −25 dB 内 taps，按延迟升序排列，幅度 a=sqrt(relative linear power)，
  零填充到长度 16；DTW 代价 |a_q − a_d|，逐 anchor 平均；
  RSS top-50 短名单、3-NN 权重 1/(d+1e-6) 与 P5 完全一致。
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'out'))
import p5g7_cross_scene as g7  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'fingerprint', 'p5bl1')
PDP_MALL = g7.PDP_MALL
PDP_GARAGE = g7.PDP_GARAGE
T50_JSON = os.path.join(ROOT, 'results', 'fingerprint', 't50_p5_q2_upgrade.json')
G7_JSON = os.path.join(ROOT, 'results', 'fingerprint', 'p5g7_cross_scene.json')

SPLIT_SEED = 20261201
TEST_FRAC = 0.20
ARMS = ('rssi', 'raw_euclid', 'raw_cosine', 'dtw', 'first_path', 'full')
ALL_ARMS = ARMS + ('cc_dtw_lite',)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def metrics(err):
    return {'median': round(float(np.median(err)), 3), 'mae': round(float(err.mean()), 3),
            'p90': round(float(np.percentile(err, 90)), 3), 'n': int(len(err))}


def split_scene(scene, data):
    ny, nx = data['ny'], data['nx']
    if scene == 'garage':
        n_pts = ny * nx
        perm = np.random.default_rng(SPLIT_SEED).permutation(n_pts)
        return (np.sort(perm[:int(0.8 * n_pts)]), np.sort(perm[int(0.8 * n_pts):]))
    dbm = ((np.arange(ny)[:, None] % 2 == 0) & (np.arange(nx)[None, :] % 2 == 0)).reshape(-1)
    rng = np.random.default_rng(SPLIT_SEED)
    rest = np.where(~dbm)[0]
    te = np.sort(rng.choice(rest, size=int(TEST_FRAC * len(rest)), replace=False))
    return np.where(dbm)[0], te


def cc_feats(data, idx, psig=0.0, dsig=0.0, drop=0.0, seed=0):
    """与 g7.frames 同样的噪声顺序；输出 (n, A, 16) 幅度序列（延迟升序、−25 dB 内、零填充）。"""
    tau, pwr, npaths, A, K = data['tau'], data['pwr'], data['npaths'], data['A'], data['K']
    r = None if (psig == 0 and dsig == 0 and drop == 0) else np.random.default_rng(seed)
    seq = np.zeros((len(idx), A, g7.K_MAX), np.float32)
    for a in range(A):
        ta = tau[a].reshape(-1, K)[idx].astype(np.float32).copy()
        pa = pwr[a].reshape(-1, K)[idx].astype(np.float32).copy()
        na = npaths[a].reshape(-1)[idx]
        if r is not None and dsig > 0:
            ta = np.maximum(ta + r.standard_normal(ta.shape).astype(np.float32) * dsig, 0.0)
        if r is not None and psig > 0:
            pa = pa + r.standard_normal(pa.shape).astype(np.float32) * psig
        if r is not None and drop > 0:
            keep = r.random(pa.shape) >= drop
            keep[..., 0] = True
            keep = keep | ~(pwr[a].reshape(-1, K)[idx] > -199.0)
            pa = np.where(keep, pa, -200.0)

        valid = pa > -199.0
        peak = np.where(valid, pa, -200.0).max(-1, keepdims=True)
        valid = valid & (pa >= peak - g7.TRUNC_DB)
        valid[..., 0] |= (na > 0)
        amp = np.where(valid, np.sqrt(10.0 ** ((pa - peak) / 10.0)), 0.0).astype(np.float32)
        order = np.argsort(np.where(valid, ta, 1e9), axis=-1)  # 延迟升序
        amp = np.take_along_axis(amp, order, -1)[:, :g7.K_MAX]
        seq[:, a, :amp.shape[1]] = amp
    return seq


def cc_dtw(Aq, Ad, keep, rows, L):
    nq, kk = keep.shape
    acc = np.zeros((nq, kk), np.float32)
    for a in range(L):
        x = Aq[:, a, :]
        y = Ad[keep, a]
        cost = np.abs(x[:, None, :, None] - y[:, :, None, :]).astype(np.float32)
        dp = np.empty((nq, kk, g7.K_MAX, g7.K_MAX), np.float32)
        dp[..., 0, 0] = cost[..., 0, 0]
        for r in range(1, g7.K_MAX):
            dp[..., r, 0] = dp[..., r - 1, 0] + cost[..., r, 0]
            dp[..., 0, r] = dp[..., 0, r - 1] + cost[..., 0, r]
        for r in range(1, g7.K_MAX):
            for c in range(1, g7.K_MAX):
                dp[..., r, c] = cost[..., r, c] + np.minimum(
                    np.minimum(dp[..., r - 1, c], dp[..., r, c - 1]), dp[..., r - 1, c - 1])
        acc += dp[..., g7.K_MAX - 1, g7.K_MAX - 1] / L
    full = np.full((nq, len(Ad)), np.inf, np.float32)
    full[rows[:, 0][:, None], keep] = acc
    return full


def main():
    os.makedirs(OUT, exist_ok=True)
    t_all = time.time()
    data_by = {'garage': g7.load_pdp(PDP_GARAGE), 'mall': g7.load_pdp(PDP_MALL)}
    t50 = json.load(open(T50_JSON, encoding='utf-8'))
    g7res = json.load(open(G7_JSON, encoding='utf-8'))

    manifest = {
        'task': 'P5-BL-1', 'line': 'P5 CC-DTW-lite 外部基线',
        'authority': 'P5BL1_规格草案_CC_DTW_lite外部基线_20261209.md',
        'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'inputs_sha256': {os.path.relpath(p, ROOT).replace('\\', '/'): sha256_file(p)
                          for p in (PDP_GARAGE, PDP_MALL,
                                    os.path.join(ROOT, 'out', 'p5g7_cross_scene.py'),
                                    T50_JSON, G7_JSON)},
        'script_sha256': sha256_file(os.path.abspath(__file__)),
        'env': {'python': platform.python_version(), 'numpy': np.__version__,
                'scipy': __import__('scipy').__version__, 'platform': platform.platform()},
        'params': {'split_seed': SPLIT_SEED, 'test_frac': TEST_FRAC,
                   'noise': g7.NOISE, 'noise_seed': g7.NOISE_SEED,
                   'shortlist': g7.K_MAIN, 'knn_k': g7.KNN_K,
                   'trunc_db': g7.TRUNC_DB, 'k_max': g7.K_MAX,
                   'cc': '−25 dB 内 taps，延迟升序，amp=sqrt(relative linear power)，零填充到 16，'
                         'DTW cost |amp_q-amp_d| 逐 anchor 平均'},
        'deviations': [],
    }
    with open(os.path.join(OUT, 'p5bl1_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    res = {'task': 'P5-BL-1', 'scenes': {}, 'control': {}}
    fail = []
    preds = {}
    for scene, data in data_by.items():
        db_idx, te_idx = split_scene(scene, data)
        db_xy, te_xy = data['xy'][db_idx], data['xy'][te_idx]
        prep = g7.build_prep(data, db_idx)
        Ad = cc_feats(data, db_idx)
        sres = {'n_db': int(len(db_idx)), 'n_test': int(len(te_idx)), 'levels': {}}
        res['control'][scene] = {}
        for lv in g7.NOISE:
            ps, ds, dr = g7.NOISE[lv]
            sd = 0 if lv == 'clean' else g7.NOISE_SEED[lv]
            t0 = time.time()
            err6, est6 = g7.run_level(data, db_idx, te_idx, lv, db_xy, te_xy, prep)
            got6 = {a: metrics(err6[a]) for a in ARMS}
            exp = (g7res['arms'][lv] if scene == 'garage'
                   else dict(list(t50['results'][lv]['baselines'].items())
                             + [('full', t50['results'][lv]['full'])]))
            diffs = [{'arm': a, 'metric': k, 'got': got6[a][k], 'frozen': exp[a][k]}
                     for a in ARMS for k in ('median', 'mae', 'p90', 'n')
                     if abs(float(got6[a][k]) - float(exp[a][k])) > 1e-9]
            res['control'][scene][lv] = {'n_diffs': len(diffs), 'diffs': diffs[:10],
                                         'pass': len(diffs) == 0}
            if diffs:
                fail.append({'scene': scene, 'level': lv, 'diffs': diffs[:5]})
            print('[control] %s %s diffs=%d' % (scene, lv, len(diffs)), flush=True)

            Aq = cc_feats(data, te_idx, ps, ds, dr, sd)
            D_rssi = g7.cdist(g7.zs(g7.rss(data, te_idx, ps, ds, dr, sd), prep[6], prep[7]),
                              g7.zs(prep[3], prep[6], prep[7]), 'euclidean')
            _, keep, rows = g7.shortlist(D_rssi, g7.K_MAIN)
            D_cc = cc_dtw(Aq, Ad, keep, rows, data['A'])
            est_cc = g7.knn_pred(D_cc, db_xy)
            err_cc = np.linalg.norm(est_cc - te_xy, axis=1)
            got6['cc_dtw_lite'] = metrics(err_cc)
            sres['levels'][lv] = {
                'arms': got6,
                'relative_to_rssi': {a: {
                    'median_pct': round(100.0 * (got6[a]['median'] - got6['rssi']['median'])
                                        / got6['rssi']['median'], 3),
                    'p90_pct': round(100.0 * (got6[a]['p90'] - got6['rssi']['p90'])
                                     / got6['rssi']['p90'], 3)}
                    for a in ALL_ARMS if a != 'rssi'}}
            for a in ALL_ARMS:
                preds['err_%s_%s_%s' % (scene, lv, a)] = (err_cc if a == 'cc_dtw_lite'
                                                          else err6[a]).astype(np.float32)
            preds['est_%s_%s_cc_dtw_lite' % (scene, lv)] = est_cc.astype(np.float32)
            print('[%s %s] cc=%.3f/%.3f  dtw=%.3f/%.3f  rssi=%.3f/%.3f  %.1fs'
                  % (scene, lv, got6['cc_dtw_lite']['median'], got6['cc_dtw_lite']['p90'],
                     got6['dtw']['median'], got6['dtw']['p90'],
                     got6['rssi']['median'], got6['rssi']['p90'], time.time() - t0), flush=True)
        res['scenes'][scene] = sres
        preds['idx_%s_db' % scene] = db_idx.astype(np.int32)
        preds['idx_%s_te' % scene] = te_idx.astype(np.int32)
        preds['pos_%s_te' % scene] = te_xy.astype(np.float32)

    if fail:
        res['stopped'] = 'control mismatch'
        res['control_fail'] = fail
        with open(os.path.join(OUT, 'p5bl1_results.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print('[P5-BL-1] STOP: control 不一致', flush=True)
        return 2

    np.savez(os.path.join(OUT, 'p5bl1_predictions.npz'), **preds)
    res['elapsed_s'] = round(time.time() - t_all, 1)
    with open(os.path.join(OUT, 'p5bl1_results.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    write_report(res, manifest)
    print('[P5-BL-1] DONE %s' % OUT, flush=True)
    return 0


def write_report(res, manifest):
    L = []
    add = L.append
    add('# P5-BL-1 结果报告：CC-DTW-lite 外部基线（2026-12-09）')
    add('')
    add('- 权威：P5BL1_规格草案_CC_DTW_lite外部基线_20261209.md')
    add('- CC-DTW-lite：−25 dB 内 taps（延迟升序、幅度 sqrt(relative linear power)、零填充到 16），'
        '逐 anchor DTW |a_q−a_d| 平均；RSS top-50、3-NN 与 P5 同常量。')
    add('- 同时并列 P5 六臂；正/负结果照报。')
    add('')
    add('## 1. control 复现')
    add('')
    add('| 场景 | 档 | 字段差异数 | 结论 |')
    add('|---|---|---:|---|')
    for s in res['control']:
        for lv, c in res['control'][s].items():
            add('| %s | %s | %d | %s |' % (s, lv, c['n_diffs'], 'PASS' if c['pass'] else 'FAIL'))
    add('')
    add('## 2. 结果（median / P90，m）')
    add('')
    for s, sr in res['scenes'].items():
        add('### %s' % s)
        add('')
        add('| 档 | RSSI | raw euclid | raw cosine | DTW | first-path | Full UOT | CC-DTW-lite |')
        add('|---|---|---|---|---|---|---|---|')
        for lv, lr in sr['levels'].items():
            cells = ' | '.join('%.2f/%.2f' % (lr['arms'][a]['median'], lr['arms'][a]['p90'])
                               for a in ALL_ARMS)
            add('| %s | %s |' % (lv, cells))
        add('')
        add('| 档 | CC vs RSSI | CC vs DTW |')
        add('|---|---|---|')
        for lv, lr in sr['levels'].items():
            cc = lr['arms']['cc_dtw_lite']
            dt = lr['arms']['dtw']
            add('| %s | %+.1f%% / %+.1f%% | %+.1f%% / %+.1f%% |'
                % (lv,
                   100.0 * (cc['median'] - lr['arms']['rssi']['median']) / lr['arms']['rssi']['median'],
                   100.0 * (cc['p90'] - lr['arms']['rssi']['p90']) / lr['arms']['rssi']['p90'],
                   100.0 * (cc['median'] - dt['median']) / dt['median'],
                   100.0 * (cc['p90'] - dt['p90']) / dt['p90']))
        add('')
    add('## 3. 边界')
    add('')
    add('- 该基线只作为外部简单对照（无 UOT、无质量-时延联合），不据此调整 P5 判据或阈值。')
    add('- 不宣称跨数据集泛化成立；本单无噪声以外的域偏移实验。')
    add('')
    with open(os.path.join(OUT, 'p5bl1_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    sys.exit(main())
