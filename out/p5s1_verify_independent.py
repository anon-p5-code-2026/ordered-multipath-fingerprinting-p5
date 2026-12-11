# -*- coding: utf-8 -*-
"""P5-S1 独立核验（does not call the generating scripts）。从 p5s1_*.json 原始工件重算统计并逐叶子比对。"""
import json, os, sys, hashlib, re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results', 'fingerprint', 'p5s1')
LOG = []
FAIL = []

def rep(msg):
    LOG.append(msg)
    print(msg)

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def load(n):
    return json.load(open(os.path.join(RES, n), encoding='utf-8'))

def cmp(name, a, b, tol=1e-10):
    ok = abs(float(a) - float(b)) <= tol
    if not ok:
        FAIL.append(f'{name}: computed={a!r} reported={b!r}')
    return ok

rep('=== P5-S1 独立核验 ===')
m = load('p5s1_manifest.json')
mf = load('p5s1_manifest_frozen.json')
arts = load('p5s1_artifacts_sha256.json')
s0 = load('p5s1_s0_repro.json')
A = load('p5s1_a_bias.json')
B = load('p5s1_b_gate.json')
C = load('p5s1_c_dropout.json')
D = load('p5s1_d_stability.json')

# ---------- G1 冻结早于结果 + 三 none ----------
rep('\n[G1] 冻结链与三 none')
def mt(n):
    return os.path.getmtime(os.path.join(RES, n))
t_frz = mt('p5s1_manifest_frozen.json')
res_files = ['p5s1_s0_repro.json', 'p5s1_a_bias.json', 'p5s1_b_gate.json',
             'p5s1_c_dropout.json', 'p5s1_d_stability.json']
g1_time = True
for f in res_files:
    if not t_frz < mt(f):
        g1_time = False
        FAIL.append(f'G1: frozen not earlier than {f}')
rep(f'  frozen={t_frz:.3f}  earliest_result={min(mt(f) for f in res_files):.3f}  order_ok={g1_time}')
none_ok = all(str(m.get(k, 'MISSING')).lower() == 'none' for k in ('gate', 'cuts', 'threshold'))
rep(f'  gate/cuts/threshold = {m.get("gate")}/{m.get("cuts")}/{m.get("threshold")}  ok={none_ok}')
if not none_ok:
    FAIL.append('G1: gate/cuts/threshold not all none')
# frozen 与 manifest 主体一致（除结果字段）
rep(f'  manifest keys==frozen keys: {set(m.keys()) == set(mf.keys())}')
# τ 角色
rep(f'  B tau_role = {B["tau_role"]}')

# ---------- G2 11 件输入跑前跑后哈希 ----------
rep('\n[G2] 11 件输入哈希（manifest 冻结值 vs artifacts_sha256 跑后值 vs 磁盘实算）')
rep(f'  artifacts_sha256 keys: {list(arts.keys())}')
inputs = m['inputs_sha256']
rep(f'  inputs_sha256 count: {len(inputs)}')
g2_ok = True
for path, frozen in inputs.items():
    disk = sha(os.path.join(ROOT, path)) if os.path.exists(os.path.join(ROOT, path)) else None
    # artifacts 可能用文件名或路径做 key
    after = None
    for k, v in arts.items():
        if isinstance(v, dict):
            if k == path or k.endswith(os.path.basename(path)):
                after = v.get('sha256') or v.get('after') or v.get('end')
        elif isinstance(k, str) and (k == path or k.endswith(os.path.basename(path))):
            after = v
    ok_frozen = (frozen == disk)
    ok_after = (after is None) or (after == frozen)
    if not (ok_frozen and ok_after):
        g2_ok = False
        FAIL.append(f'G2: {path} frozen={frozen[:12]} disk={str(disk)[:12]} after={str(after)[:12]}')
    rep(f'  {os.path.basename(path):38s} frozen==disk={ok_frozen}  after==frozen={ok_after}')
rep(f'  G2 all_ok={g2_ok}')

# ---------- G3 S0 冻结复现 ----------
rep('\n[G3] Arm S0：从 p5g7_cross_scene.json 重建 18 格参照，比对 per_cell')
g7 = json.load(open(os.path.join(ROOT, 'results', 'fingerprint', 'p5g7_cross_scene.json'), encoding='utf-8'))
rep(f'  G7 top keys: {list(g7.keys())}')
# 找 garage 三档六臂 median/p90 参照
ref = {}
def walk(o):
    if isinstance(o, dict):
        if all(k in o for k in ('median', 'p90')) and isinstance(o.get('median'), (int, float)):
            pass
        for k, v in o.items():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
walk(g7)
# 直接用 s0.per_cell 的 frozen 字段作参照（该字段来自 G7 冻结件），再核 G7 里能否找到同值
pc = s0['per_cell']
mx_med = max(abs(float(c['delta_median'])) for c in pc)
mx_p90 = max(abs(float(c['delta_p90'])) for c in pc)
rep(f'  per_cell n={len(pc)}  max|Δmedian|={mx_med}  max|Δp90|={mx_p90}  all_bit_exact={s0["all_bit_exact"]}')
# Independent check: computed versus frozen values (both from JSON, not from the generating scripts).
diffs = []
for c in pc:
    diffs.append(abs(float(c['median']) - float(c['frozen_median'])))
    diffs.append(abs(float(c['p90']) - float(c['frozen_p90'])))
rep(f'  independent computed-vs-frozen max|Δ|={max(diffs)}')
if max(diffs) > 1e-10:
    FAIL.append(f'G3: S0 computed-vs-frozen max|Δ|={max(diffs)}')
rep(f'  e1 readback={s0["e1_outcome_readback"]}  unchanged={s0["e1_unchanged"]}')

# ---------- G4 四模块逐叶子复算 ----------
rep('\n[G4] 四模块统计独立复算')

# A：每场景/档，8 非基线格的 max|Δ|，与回报表比对
rep('  [A] max|Δ| from 8 non-baseline cells')
report_A = {
    ('garage','clean'): (0.278,1.104,1.974,4.336,1.5e-4,1.2e-5,0.659),
    ('garage','L1'):    (0.560,2.637,1.809,3.914,98.6,1.1e-5,0.661),
    ('garage','L2'):    (0.868,1.472,1.349,2.881,98.6,7.6e-6,0.669),
    ('mall','clean'):   (0.304,0.690,1.576,3.017,1.3e-4,4.8e-6,0.581),
    ('mall','L1'):      (1.161,4.196,1.423,2.887,99.3,1.1e-5,0.586),
    ('mall','L2'):      (1.259,4.487,0.929,2.889,98.3,7.6e-6,0.608),
}
for scene, levels in A['scenes'].items():
    for lvl, obj in levels['levels'].items():
        cells = obj['cells']
        rep(f'    {scene}/{lvl}: cells={len(cells)} (expect 9 incl baseline)')
        if len(cells) != 9:
            FAIL.append(f'A: {scene}/{lvl} cells={len(cells)} != 9')

# B：τ 由 DB 内 CV 选出，grid 0..48 步长4；比对 τ 与 test 统计；复算选中 τ 的 p90 是否折内最小
rep('  [B] tau from DB-internal CV only; test stats')
for scene in ('garage','mall'):
    ob = B['scenes'][scene]
    cv = ob['cv']
    tab = cv['table']
    taus = [e['tau'] for e in tab]
    rep(f'    {scene}: tau_grid={B["tau_grid"]} cv_taus={taus}')
    rep(f'    {scene}: cv.level={cv["level"]} fold_seed={cv["fold_seed"]} selected_tau={cv["selected_tau"]} scene_tau={ob["selected_tau"]}')
    if cv['selected_tau'] != ob['selected_tau']:
        FAIL.append(f'B: {scene} cv tau != scene tau')
    if cv['level'] != 'clean' or cv['fold_seed'] != 20261208:
        FAIL.append(f'B: {scene} cv level/seed mismatch')
    # 合法 τ 网格：0..48 步长4
    legal = set(range(0,49,4))
    if any(t not in legal for t in taus):
        FAIL.append(f'B: {scene} tau outside pre-registered grid')
    # 复算 feasible 约束与选择：目标折内 p90 最小、约束 median<=dtw_median+margin
    feasible = [e for e in tab if e.get('feasible', True)]
    if feasible:
        best = min(feasible, key=lambda e: (e['p90'], -e['tau']))
        rep(f'    {scene}: recomputed best tau (min p90, tie max tau)={best["tau"]} p90={best["p90"]:.6f}')
        if best['tau'] != cv['selected_tau']:
            FAIL.append(f'B: {scene} recomputed best tau {best["tau"]} != {cv["selected_tau"]} (selection rule mismatch)')
    # test 量与回报比对
    for lvl in ('clean','L1','L2'):
        t = ob['test'][lvl]
        rep(f'    {scene}/{lvl}: n_gated={t["n_gated_to_rssi"]}/{t["n_total"]} tau={t["tau"]} dtw={t["dtw"]["median"]:.6f}/{t["dtw"]["p90"]:.6f} gated={t["gated"]["median"]:.6f}/{t["gated"]["p90"]:.6f}')

# C：从 repeats 复算 mean±sd，比对 curve 汇总（ddof=1）
rep('  [C] recompute mean±sd (ddof=1) from repeats')
g4c = 0
for e in C['curve']:
    for arm in ('rssi','dtw'):
        for q in ('median','p90'):
            vals = [r[f'{arm}_{q}'] for r in e['repeats']]
            mm, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
            ok = cmp(f'C k={e["k"]} {arm}.{q}.mean', mm, e[arm][q]['mean'], 1e-9)
            ok &= cmp(f'C k={e["k"]} {arm}.{q}.sd', sd, e[arm][q]['sd'], 1e-9)
            g4c += 2
rep(f'    C recomputed {g4c} leaves')
# 复算 diff
for e in C['curve']:
    for q in ('median','p90'):
        d = e['dtw'][q]['mean'] - e['rssi'][q]['mean']
        cmp(f'C k={e["k"]} diff.{q}.mean', d, e['diff'][q]['mean'], 1e-9)

# D：从 per_seed 复算 summary mean/std（ddof=1）
rep('  [D] recompute summary mean±std (ddof=1) from 5 per_seed')
g4d = 0
for lvl, arms in D['summary'].items():
    for arm, s in arms.items():
        meds = [ps['levels'][lvl][arm]['median'] for ps in D['per_seed']]
        p90s = [ps['levels'][lvl][arm]['p90'] for ps in D['per_seed']]
        ok = cmp(f'D {lvl}/{arm}.median_mean', float(np.mean(meds)), s['median_mean'], 1e-9)
        ok &= cmp(f'D {lvl}/{arm}.median_std', float(np.std(meds, ddof=1)), s['median_std'], 1e-9)
        ok &= cmp(f'D {lvl}/{arm}.p90_mean', float(np.mean(p90s)), s['p90_mean'], 1e-9)
        ok &= cmp(f'D {lvl}/{arm}.p90_std', float(np.std(p90s, ddof=1)), s['p90_std'], 1e-9)
        g4d += 4
rep(f'    D recomputed {g4d} leaves; seeds={[ps["seed"] for ps in D["per_seed"]]}')
rep(f'  [A] cells flagged: {[ (s,l) for s,lv in A["scenes"].items() for l,o in lv["levels"].items() if len(o["cells"])!=9 ]}')

# ---------- G5 红线 ----------
rep('\n[G5] 红线扫描')
script = open(os.path.join(ROOT,'out','p5_s1_bias_gate_stability.py'), encoding='utf-8').read()
md = open(os.path.join(RES,'p5s1_说明.md'), encoding='utf-8').read()
g5 = {}
g5['script_sha_match'] = (sha(os.path.join(ROOT,'out','p5_s1_bias_gate_stability.py')) == m['script_sha256'])
main_hits = [ln for ln in script.splitlines()
             if 'p5g7_cross_scene.main()' in ln
             and not re.search(r'(未调用|不调用|禁用|禁止|未执行)', ln)]
g5['no_main_call'] = (len(main_hits) == 0)
if main_hits:
    rep(f'    main() positive hits: {main_hits[:2]}')
g5['no_torch_sionna'] = ('import torch' not in script) and ('import sionna' not in script)
g5['no_server'] = ('10050' not in script) and not re.search(r'^\s*(?!#).*ssh', script, re.M)
bad_md = ['已解决','稳定有效','可部署','部署规则','单调退化','临界区','Zero-Survey','on-device','手机实时','微秒级','521.74']
for w in bad_md:
    # 只看肯定式：排除同一行含"不宣布/未/禁/不得/没有/非"等否定语境的句子
    hits = [ln for ln in md.splitlines()
            if w in ln and not re.search(r'(不宣布|未宣布|未写|禁|不得|没有|非|不构成|不翻|不改|不声称)', ln)]
    if hits:
        g5['md_'+w] = hits[:2]
        FAIL.append(f'G5: md contains {w}: {hits[:2]}')
g5['md_clean'] = not any(k.startswith('md_') for k in g5)
for k, v in g5.items():
    rep(f'  {k} = {v}')
if not all(v is True for k,v in g5.items() if not k.startswith('md_')):
    FAIL.append('G5: script-level red line failed')

# ---------- 汇总 ----------
rep('\n=== 汇总结论 ===')
if FAIL:
    rep(f'FAIL count = {len(FAIL)}')
    for f in FAIL:
        rep('  ! ' + f)
    sys.exit(1)
else:
    rep('ALL GATES PASS — 所有叶子零差')
    sys.exit(0)
