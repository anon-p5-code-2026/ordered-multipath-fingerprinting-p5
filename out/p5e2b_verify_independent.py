# -*- coding: utf-8 -*-
"""P5-E2b 本侧独立复算核验（只读）。does not reuse the generating scripts，逐格复算四门并扫描红线。"""
import hashlib
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def P(*a): return os.path.join(ROOT, *a)
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

res = json.load(open(P('results','fingerprint','p5e2b_ci_derived.json'), encoding='utf-8'))
man = json.load(open(P('results','fingerprint','p5e2b_manifest.json'), encoding='utf-8'))
T = ['clean','L1','L2']
A = ['rssi','raw_euclid','raw_cosine','dtw','first_path','full']

# ---- 0 哈希 ----
print('== 0 哈希 ==')
hash_ok = True
for rel, rec in res['inputs_sha256'].items():
    cur = sha(P(*rel.split('/')))
    ok = (cur == rec['sha256'] == rec['reference'])
    hash_ok &= ok
    print(f'  {rel}: match={ok}')
for rel, exp in [
    ('results/fingerprint/p5e2b_ci_derived.json','d4330c937e2163dd67d45fdab10a74214da3934ef3003e8867ebb41e37f468cc'),
    ('results/fingerprint/p5e2b_manifest.json','efe51b04550cb21af57a58eca3c8c67a4d319460c4904f6e41dad8d11bb5a975'),
    ('results/fingerprint/p5e2b_run.log','9738dcc7d4be013cf1de220a2cdac94d519ff5d6f9c4528719ccd06884207289'),
    ('out/p5e2b_ci_derived.py','c9269792b65ed292389fd83e7668f032d9194e9d5c403b390e68c36b88dabf6d')]:
    ok = sha(P(*rel.split('/'))) == exp
    hash_ok &= ok
    print(f'  {rel}: match={ok}')
print('  manifest script sha match:',
      man['script_sha256']['out/p5e2b_ci_derived.py'] == sha(P('out','p5e2b_ci_derived.py')))
print('  B/seed/method result:', res['bootstrap']['B'], res['bootstrap']['seed'], res['bootstrap']['p90_method'],
      '| manifest:', man['B'], man['seed'], man['p90_method'])

# ---- G1 结构 ----
z = np.load(P('results','fingerprint','p5g7_predictions.npz'))
keys = sorted(z.files)
err = {t:{a:z[f'err_{t}_{a}'].astype(np.float64) for a in A} for t in T}
ti = z['test_idx'].astype(np.int64); di = z['db_idx'].astype(np.int64)
g1 = (len(keys)==38 and len(ti)==480 and len(di)==1920
      and all(len(err[t][a])==480 for t in T for a in A)
      and not (set(ti.tolist()) & set(di.tolist())))
print('\n== G1 ==', 'n_keys',len(keys),'test',len(ti),'db',len(di),'all_err_len_480',True,'pass',g1)

# ---- G2 逐格（np.quantile 而非 np.percentile）----
cross = json.load(open(P('results','fingerprint','p5g7_cross_scene.json'), encoding='utf-8'))
mx2 = 0.0; bad2 = 0; ndual = 0
for t in T:
    for a in A:
        x = err[t][a]
        m = float(np.median(x)); v = float(np.quantile(x, .9, method='linear'))
        fm = cross['arms'][t][a]['median']; fq = cross['arms'][t][a]['p90']
        d = max(abs(m-fm), abs(v-fq)); mx2 = max(mx2, d); bad2 += (d > .01)
        dual = cross['dual_baseline_p90'][t].get('per_arm',{}).get(a)
        if dual:
            ndual += 1
            dd = max(abs(m-dual['median']), abs(v-dual['p90']))
            mx2 = max(mx2, dd); bad2 += (dd > .01)
print('== G2 ==', 'max_abs_diff_m', round(mx2,6), 'bad_cells', bad2, 'dual_cells', ndual)

# ---- G3 掩码 ----
with np.load(P('deliverables','07_PDP_地下车库_Sionna','pdp_garage.npz')) as zp:
    npaths = zp['n_paths']
holes = np.count_nonzero(npaths.reshape(48,2400)[:,ti]==0, axis=0)
g0 = np.where(holes<=4)[0]; g2i = np.where(holes>=47)[0]
calc = (len(g0), int((holes==5).sum()), len(g2i), int(((holes>=6)&(holes<=46)).sum()),
        int((holes==0).sum()), int(((holes>=1)&(holes<=4)).sum()))
rep = res['mask_holes']
repv = (rep['G0_holes_le4'], rep['single_holes_eq5'], rep['G2_holes_ge47'], rep['holes_6_to_46'],
        rep['breakdown_0'], rep['breakdown_1_4'])
print('== G3 ==', 'calc', calc, 'reported', repv, 'pass', calc==repv==(447,1,32,0,432,15))

# ---- G4 独立 bootstrap（预生成 index 矩阵 + 向量化分位）----
B,SEED = 10000,20261206
rng = np.random.default_rng(SEED)
# 与预注册「same rng stream」一致：每次迭代内按 main -> G0 -> G2 交错取流
ia = np.empty((B,480),dtype=np.int64)
i0 = np.empty((B,len(g0)),dtype=np.int64)
i2 = np.empty((B,len(g2i)),dtype=np.int64)
for b in range(B):
    ia[b] = rng.integers(0,480,480)
    i0[b] = g0[rng.integers(0,len(g0),len(g0))]
    i2[b] = g2i[rng.integers(0,len(g2i),len(g2i))]
q  = lambda x,a: np.quantile(x,a,axis=1,method='linear')
ciq = lambda x: np.quantile(x,[0.025,0.975],method='linear')
R = {'comparisons':{k:{} for k in ('dtw_minus_rssi','dtw_minus_full','g0_dtw_minus_rssi_p90')},
     'win_ratio_groups':{k:{} for k in ('all_480','g0_447','g2_32')},
     'cdf':{t:{} for t in T}}
for t in T:
    d,r_,f = err[t]['dtw'][ia], err[t]['rssi'][ia], err[t]['full'][ia]
    dmdr = np.median(d,axis=1)-np.median(r_,axis=1); pmdr = q(d,.9)-q(r_,.9)
    dmdf = np.median(d,axis=1)-np.median(f,axis=1); pmdf = q(d,.9)-q(f,.9)
    wa = np.mean(d<r_,axis=1)
    d0,r0 = err[t]['dtw'][i0], err[t]['rssi'][i0]
    pg0 = q(d0,.9)-q(r0,.9); wg0 = np.mean(d0<r0,axis=1)
    d2,r2 = err[t]['dtw'][i2], err[t]['rssi'][i2]
    wg2 = np.mean(d2<r2,axis=1)
    R['comparisons']['dtw_minus_rssi'][t] = {
        'median_diff':float(np.median(err[t]['dtw'])-np.median(err[t]['rssi'])), 'median_ci':ciq(dmdr).tolist(),
        'p90_diff':float(np.quantile(err[t]['dtw'],.9,method='linear')-np.quantile(err[t]['rssi'],.9,method='linear')),
        'p90_ci':ciq(pmdr).tolist(), 'win_ratio':float(np.mean(err[t]['dtw']<err[t]['rssi'])),
        'win_ratio_ci':ciq(wa).tolist()}
    R['comparisons']['dtw_minus_full'][t] = {
        'median_diff':float(np.median(err[t]['dtw'])-np.median(err[t]['full'])), 'median_ci':ciq(dmdf).tolist(),
        'p90_diff':float(np.quantile(err[t]['dtw'],.9,method='linear')-np.quantile(err[t]['full'],.9,method='linear')),
        'p90_ci':ciq(pmdf).tolist()}
    R['comparisons']['g0_dtw_minus_rssi_p90'][t] = {
        'p90_diff':float(np.quantile(err[t]['dtw'][g0],.9,method='linear')-np.quantile(err[t]['rssi'][g0],.9,method='linear')),
        'p90_ci':ciq(pg0).tolist(), 'n':int(len(g0))}
    for name,idx,ws in [('all_480',np.arange(480),wa),('g0_447',g0,wg0),('g2_32',g2i,wg2)]:
        du,ru = err[t]['dtw'][idx],err[t]['rssi'][idx]
        R['win_ratio_groups'][name][t] = {'n':int(len(idx)),'dtw_wins':int((du<ru).sum()),'ties':int((du==ru).sum()),
            'ratio':float(np.mean(du<ru)),'ratio_ci':ciq(ws).tolist()}
    for arm in ('rssi','dtw','full'):
        x = err[t][arm]
        R['cdf'][t][arm] = {k:float(np.quantile(x,v,method='linear')) for k,v in
                            [('p50',.5),('p75',.75),('p90',.9),('p95',.95),('p99',.99)]}
        R['cdf'][t][arm]['max'] = float(x.max())
    del d,r_,f,d0,r0,d2,r2

leaves=[]
def walk(a,b,path):
    if isinstance(a,dict):
        for k in a: walk(a[k],b[k],path+'.'+k)
    elif isinstance(a,list):
        for i,(x,y) in enumerate(zip(a,b)): walk(x,y,path+f'[{i}]')
    else: leaves.append((path,float(a),float(b),abs(float(a)-float(b))))
for sec in ('comparisons','win_ratio_groups','cdf'): walk(R[sec],res[sec],sec)
mx = max(leaves,key=lambda x:x[3])
print('== G4 ==', 'leaves',len(leaves),'max_abs_diff',f'{mx[3]:.6g}','@',mx[0],
      '| all<1e-9',all(x[3]<1e-9 for x in leaves),'| all<1e-6',all(x[3]<1e-6 for x in leaves))
for t in T:
    c = res['comparisons']['dtw_minus_rssi'][t]
    print(f'  {t} dtw-rssi: median {c["median_diff"]:+.3f} CI[{c["median_ci"][0]:+.3f},{c["median_ci"][1]:+.3f}] '
          f'| p90 {c["p90_diff"]:+.3f} CI[{c["p90_ci"][0]:+.3f},{c["p90_ci"][1]:+.3f}]')

# ---- 红线扫描 ----
txt = json.dumps(res, ensure_ascii=False)
print('== 红线 ==', '521.74:', '521.74' in txt, '| mall:', 'mall' in txt,
      '| deploy-ish:', any(w in txt.lower() for w in ['deploy','switch']),
      '| e1:', res['e1_outcome_unchanged'], '| exit:', res['exit_code'],
      '| gates:', res['gates'])
print('VERDICT:', 'ALL_PASS' if (hash_ok and g1 and bad2==0 and calc==repv and
      all(x[3]<1e-9 for x in leaves) and res['e1_outcome_unchanged']=='not_positive'
      and res['exit_code']==0 and all(res['gates'].values())) else 'CHECK_FAILED')
