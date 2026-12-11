# -*- coding: utf-8 -*-
"""P5-E2｜三份冻结 JSON 双口径 P90 只读派生（P5 线，独立预注册单，2026-12-04）。

权威：P5-E2 派单提示词（本单口径冲突时以该提示词为准）。

性质：零实验、零训练、零采集、零仿真重跑、零算力。纯只读派生：
  只读四份冻结输入 → 写一个全新派生文件 + manifest + 日志。
  不重跑 p5g7_cross_scene.py / t48 / t50，不重算预测，不改划分 / seed / 超参 / 噪声 / 阈值 / 网格。

双口径定义（写死）：
  口径 A = 该档所有可用臂中 median 最小者；
  口径 B = 该档所有可用臂中 p90 最小者。
禁止单独引用 p90_ok 类布尔字段；「按口径 A 过」不得读成「尾部赢」。

差值口径：一律以冻结 JSON 中已登记的三位小数指标直接相减（与 G7 dual_baseline_p90.p90_diff_m
同口径）。逐点 NPZ 精确分位数相减会得到 1.110 / 1.112 / 1.413，已舍入指标相减是
1.110 / 1.113 / 1.412，最大差 0.001 m，纯舍入传播；两套各自自洽，不据此纠错、不混表。

红线：原件零写入；不改 e1_outcome；不删负结果表；不生成论文正文/表格图片/选刊清单/投稿日期；
不上架 ima、不拆稿、不新增论文代号。
"""
import hashlib
import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'fingerprint')

F_T48 = os.path.join(OUT, 't48_uot_robustness.json')
F_T50 = os.path.join(OUT, 't50_p5_q2_upgrade.json')
F_G7 = os.path.join(OUT, 'p5g7_cross_scene.json')
F_G7M = os.path.join(OUT, 'p5g7_manifest.json')

EXPECTED = {
    'results/fingerprint/t48_uot_robustness.json':
        '893c23e7154b5b6fa825f486c73a64aa4c509426f1fcca6b61e2706f98558790',
    'results/fingerprint/t50_p5_q2_upgrade.json':
        '7c112a26e2f5e66cbe5836df13d02e28f823d284cd00719f361236149157d205',
    'results/fingerprint/p5g7_cross_scene.json':
        'e65c5059855900b932bad22e078c429195dd3f135b5ebf1831de745795fc5e14',
    'results/fingerprint/p5g7_manifest.json':
        '621028c68e7074f6ef3ef39195cbe95f8b20e679e1b9f9147727616e154f76cd',
}

TIERS = ('clean', 'L1', 'L2')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def r3(x):
    return round(float(x), 3)


def verdict(diff):
    if diff < 0:
        return '赢'
    if diff > 0:
        return '输'
    return '相等'


def dual_p90_tier(arms, name_map=None):
    """arms: {arm_name: {'median':float,'p90':float}}；返回该档双口径派生。"""
    names = sorted(arms)
    med_best = min(names, key=lambda k: (arms[k]['median'], k))
    p90_best = min(names, key=lambda k: (arms[k]['p90'], k))
    out = {
        'arms': {k: {'median': r3(arms[k]['median']), 'p90': r3(arms[k]['p90'])}
                 for k in names},
        'median_best': {'arm': med_best, 'median': r3(arms[med_best]['median']),
                        'p90': r3(arms[med_best]['p90'])},
        'p90_best': {'arm': p90_best, 'p90': r3(arms[p90_best]['p90'])},
    }
    return out, med_best, p90_best


def vs_block(arms, arm, ref, kind):
    if arm not in arms:
        return {'baseline': None, 'p90_diff_m': None, 'p90_ok': None,
                'reason': 'arm not present in this source/tier'}
    d = r3(arms[arm]['p90'] - arms[ref]['p90'])
    return {'baseline': ref, 'p90_diff_m': d, 'p90_ok': bool(d <= 0),
            'verdict': verdict(d)}


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)

    hashes = {k: sha256(os.path.join(ROOT, k)) for k in EXPECTED}
    hash_ok = {k: (hashes[k] == EXPECTED[k]) for k in EXPECTED}

    man = {
        'task': 'P5-E2', 'kind': 'read_only_derived', 'line': 'P5 降 3 区稳发 / E2-G3',
        'independent_preregistration': True, 'read_only_inputs': True,
        'synthetic': True, 'no_real_measurement': True, 'no_learning': True,
        'no_experiment': True, 'no_simulation_rerun': True, 'cpu_only': True,
        'host': 'local', 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'python': platform.python_version(),
        'inputs_sha256': hashes, 'inputs_sha256_expected': EXPECTED,
        'derivation_rules': {
            'A': 'arm with the smallest median in that tier (all available arms)',
            'B': 'arm with the smallest p90 in that tier (all available arms)',
            'per_tier_fields': ['arms', 'median_best', 'p90_best', 'main_arm', 'full'],
            'sources': {
                'T48': {'file': 'results/fingerprint/t48_uot_robustness.json',
                        'arms_per_tier': ['full', 'rssi_same_run'], 'main_arm': 'full',
                        'n': 1440, 'note': 'two-arm structure; A and B may pick the same arm, '
                                           'recorded as-is without adding arms; T48 full is '
                                           'historical UOT method, not the current main-arm claim'},
                'T50': {'file': 'results/fingerprint/t50_p5_q2_upgrade.json',
                        'arms_per_tier': ['full', 'rssi', 'raw_euclid', 'raw_cosine', 'dtw',
                                          'first_path'], 'main_arm': 'dtw', 'n': 1440,
                        'note': 'best_baseline in the frozen JSON is median-best, not p90-best; '
                                'it is not reused as the B baseline'},
                'G7': {'file': 'results/fingerprint/p5g7_cross_scene.json',
                       'arms_per_tier': ['rssi', 'raw_euclid', 'raw_cosine', 'dtw', 'first_path',
                                         'full'], 'main_arm': 'dtw', 'n': 480,
                       'note': 'dual_baseline_p90 already frozen in the result; copied and '
                               'cross-checked, not recomputed or rewritten'}},
            'diff_convention': 'subtract the already-rounded 3-decimal metrics in the frozen JSON',
        },
        'e1_outcome_unchanged': 'not_positive',
        'original_files_untouched': (
            't48_uot_robustness.json / t50_p5_q2_upgrade.json / p5g7_cross_scene.json / '
            'p5g7_manifest.json and every other artifact are read-only in this unit; the only '
            'writes are the three new p5e2_* files'),
        'boundary': ('no rerun of any experiment; no change to e1_outcome, P1-P3, negative-result '
                     'tables, P5 partition or the withdrawn >=80% target'),
    }
    with open(os.path.join(OUT, 'p5e2_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    print('[P5-E2] manifest frozen ->', os.path.join(OUT, 'p5e2_manifest.json'), flush=True)

    res = {'task': 'P5-E2', 'kind': 'read_only_derived',
           'run_at': man['frozen_at'], 'python': platform.python_version(),
           'inputs_sha256': hashes, 'inputs_hash_match': hash_ok,
           'sources': {}, 'dual_p90': {}, 'conventions': man['derivation_rules'],
           'diff_rounding_note': (
               'Derived differences subtract the 3-decimal metrics already registered in the '
               'frozen JSONs (same convention as G7 dual_baseline_p90.p90_diff_m): 1.110 / 1.113 / '
               '1.412 m. Subtracting exact per-point NPZ quantiles instead gives 1.110 / 1.112 / '
               '1.413 m; the largest gap is 0.001 m and is pure rounding propagation. The two '
               'sets are each internally consistent; neither is corrected and they are never '
               'mixed in one table. The paper text keeps the per-point quantile convention.'),
           'e1_outcome_unchanged': None, 'anchor_check': {}, 'boundary': man['boundary'],
           'smoke_artifacts': False, 'stopped_reason': None, 'exit_code': 0}

    def finish(code, reason=None):
        res['stopped_reason'] = reason
        res['exit_code'] = code
        res['elapsed_s'] = round(time.time() - t0, 3)
        p = os.path.join(OUT, 'p5e2_dual_p90_derived.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print('[P5-E2] WROTE', p, 'exit_code', code, 'elapsed', res['elapsed_s'], 's', flush=True)
        return code

    bad = [k for k, v in hash_ok.items() if not v]
    if bad:
        return finish(2, 'input SHA256 mismatch: %s' % bad)

    t48 = json.load(open(F_T48, encoding='utf-8'))
    t50 = json.load(open(F_T50, encoding='utf-8'))
    g7 = json.load(open(F_G7, encoding='utf-8'))
    g7m = json.load(open(F_G7M, encoding='utf-8'))

    res['e1_outcome_unchanged'] = g7['e1_outcome']['outcome']
    if res['e1_outcome_unchanged'] != 'not_positive':
        return finish(2, 'e1_outcome not the frozen value: %s' % res['e1_outcome_unchanged'])

    # ---------- T48（两臂）----------
    res['sources']['T48'] = {'file': man['derivation_rules']['sources']['T48']['file'],
                             'arms_per_tier': ['full', 'rssi_same_run'], 'main_arm': 'full',
                             'n': 1440}
    res['dual_p90']['T48'] = {}
    for lv in TIERS:
        arms = {'full': t48['results'][lv]['full'],
                'rssi_same_run': t48['results'][lv]['rssi_same_run']}
        tier, mb, pb = dual_p90_tier(arms)
        tier['main_arm'] = 'full'
        tier['main_arm_vs_median_best'] = vs_block(arms, 'full', mb, 'A')
        tier['main_arm_vs_p90_best'] = vs_block(arms, 'full', pb, 'B')
        tier['full_vs_median_best'] = dict(tier['main_arm_vs_median_best'])
        tier['full_vs_p90_best'] = dict(tier['main_arm_vs_p90_best'])
        tier['median_gain_pct_vs_rssi_same_run'] = t48['results'][lv].get('median_gain_pct')
        a = tier['main_arm_vs_median_best']
        b = tier['main_arm_vs_p90_best']
        tier['conclusion'] = (
            'T48 该档仅 full / rssi_same_run 两臂：口径A（中位最优=%s）下 full P90 差 %+.3f m（%s）；'
            '口径B（P90最优=%s）下 full P90 差 %+.3f m（%s）。两臂结构下两口径可能同选一臂，'
            '如实记录，不额外造臂。'
            % (mb, a['p90_diff_m'], a['verdict'], pb, b['p90_diff_m'], b['verdict']))
        res['dual_p90']['T48'][lv] = tier

    # ---------- T50（六臂）----------
    res['sources']['T50'] = {'file': man['derivation_rules']['sources']['T50']['file'],
                             'arms_per_tier': ['full', 'rssi', 'raw_euclid', 'raw_cosine',
                                               'dtw', 'first_path'], 'main_arm': 'dtw', 'n': 1440}
    res['dual_p90']['T50'] = {}
    for lv in TIERS:
        r = t50['results'][lv]
        arms = {'full': r['full']}
        arms.update(r['baselines'])
        tier, mb, pb = dual_p90_tier(arms)
        tier['main_arm'] = 'dtw'
        tier['median_best_note'] = ('frozen best_baseline is %s (median-best), not reused as '
                                    'the B baseline' % r.get('best_baseline'))
        tier['main_arm_vs_median_best'] = vs_block(arms, 'dtw', mb, 'A')
        tier['main_arm_vs_p90_best'] = vs_block(arms, 'dtw', pb, 'B')
        tier['full_vs_median_best'] = vs_block(arms, 'full', mb, 'A')
        tier['full_vs_p90_best'] = vs_block(arms, 'full', pb, 'B')
        a = tier['main_arm_vs_median_best']
        b = tier['main_arm_vs_p90_best']
        fa = tier['full_vs_median_best']
        fb = tier['full_vs_p90_best']
        tier['conclusion'] = (
            '主角 dtw：口径A（中位最优=%s）P90 差 %+.3f m（%s）；口径B（P90最优=%s）差 %+.3f m（%s）。'
            'full(UOT)：口径A 差 %+.3f m（%s）；口径B 差 %+.3f m（%s）。'
            % (mb, a['p90_diff_m'], a['verdict'], pb, b['p90_diff_m'], b['verdict'],
               fa['p90_diff_m'], fa['verdict'], fb['p90_diff_m'], fb['verdict']))
        res['dual_p90']['T50'][lv] = tier

    # ---------- G7（六臂 + 冻结 dual_baseline_p90 复核）----------
    res['sources']['G7'] = {'file': man['derivation_rules']['sources']['G7']['file'],
                            'arms_per_tier': ['rssi', 'raw_euclid', 'raw_cosine', 'dtw',
                                              'first_path', 'full'], 'main_arm': 'dtw', 'n': 480}
    res['dual_p90']['G7'] = {}
    for lv in TIERS:
        arms = g7['arms'][lv]
        tier, mb, pb = dual_p90_tier(arms)
        tier['main_arm'] = 'dtw'
        tier['main_arm_vs_median_best'] = vs_block(arms, 'dtw', mb, 'A')
        tier['main_arm_vs_p90_best'] = vs_block(arms, 'dtw', pb, 'B')
        tier['full_vs_median_best'] = vs_block(arms, 'full', mb, 'A')
        tier['full_vs_p90_best'] = vs_block(arms, 'full', pb, 'B')
        frozen = g7['dual_baseline_p90'][lv]
        tier['frozen_dual_baseline_p90'] = {
            'median_best_baseline': frozen['median_best_baseline'],
            'median_best_median': frozen['median_best_median'],
            'median_best_p90': frozen['median_best_p90'],
            'p90_best_baseline': frozen['p90_best_baseline'],
            'p90_best_p90': frozen['p90_best_p90'],
            'main_arm_vs_p90_best': frozen['per_arm']['dtw']['vs_p90_best'],
            'full_vs_p90_best': frozen['per_arm']['full']['vs_p90_best']}
        tier['frozen_recheck'] = {
            'median_best_match': bool(mb == frozen['median_best_baseline']),
            'p90_best_match': bool(pb == frozen['p90_best_baseline']),
            'dtw_p90_diff_match': bool(
                tier['main_arm_vs_p90_best']['p90_diff_m']
                == r3(frozen['per_arm']['dtw']['vs_p90_best']['p90_diff_m'])),
            'full_p90_diff_match': bool(
                tier['full_vs_p90_best']['p90_diff_m']
                == r3(frozen['per_arm']['full']['vs_p90_best']['p90_diff_m']))}
        a = tier['main_arm_vs_median_best']
        b = tier['main_arm_vs_p90_best']
        fa = tier['full_vs_median_best']
        fb = tier['full_vs_p90_best']
        tier['conclusion'] = (
            '主角 dtw：口径A（中位最优=%s）P90 差 %+.3f m（%s）；口径B（P90最优=%s）差 %+.3f m（%s）。'
            'full(UOT)：口径A 差 %+.3f m（%s）；口径B 差 %+.3f m（%s）。'
            % (mb, a['p90_diff_m'], a['verdict'], pb, b['p90_diff_m'], b['verdict'],
               fa['p90_diff_m'], fa['verdict'], fb['p90_diff_m'], fb['verdict']))
        res['dual_p90']['G7'][lv] = tier

    # ---------- 校验锚点（本侧已独立复算，只核不改）----------
    anchors = [
        ('T48', 'clean', 'median_best', 'full'),
        ('T48', 'clean', 'median_best_median', 1.574),
        ('T48', 'clean', 'median_best_p90', 6.639),
        ('T48', 'clean', 'p90_best', 'full'),
        ('T48', 'clean', 'p90_best_p90', 6.639),
        ('T48', 'L1', 'median_best', 'full'),
        ('T48', 'L1', 'median_best_median', 2.523),
        ('T48', 'L1', 'median_best_p90', 7.966),
        ('T48', 'L1', 'p90_best', 'full'),
        ('T48', 'L1', 'p90_best_p90', 7.966),
        ('T48', 'L2', 'median_best', 'rssi_same_run'),
        ('T48', 'L2', 'median_best_median', 4.982),
        ('T48', 'L2', 'median_best_p90', 13.698),
        ('T48', 'L2', 'p90_best', 'rssi_same_run'),
        ('T48', 'L2', 'p90_best_p90', 13.698),
        ('T48', 'L2', 'full_median', 5.351),
        ('T48', 'L2', 'full_p90', 14.595),
        ('T50', 'clean', 'median_best', 'raw_cosine'),
        ('T50', 'clean', 'median_best_median', 0.788),
        ('T50', 'clean', 'median_best_p90', 8.764),
        ('T50', 'clean', 'p90_best', 'dtw'),
        ('T50', 'clean', 'p90_best_p90', 4.870),
        ('T50', 'clean', 'full_p90', 6.639),
        ('T50', 'L1', 'median_best', 'raw_euclid'),
        ('T50', 'L1', 'median_best_median', 1.580),
        ('T50', 'L1', 'median_best_p90', 13.395),
        ('T50', 'L1', 'p90_best', 'dtw'),
        ('T50', 'L1', 'p90_best_p90', 6.232),
        ('T50', 'L1', 'full_p90', 7.966),
        ('T50', 'L2', 'median_best', 'dtw'),
        ('T50', 'L2', 'median_best_median', 4.947),
        ('T50', 'L2', 'median_best_p90', 13.510),
        ('T50', 'L2', 'p90_best', 'dtw'),
        ('T50', 'L2', 'p90_best_p90', 13.510),
        ('T50', 'L2', 'full_p90', 14.595),
        ('G7', 'clean', 'median_best', 'dtw'),
        ('G7', 'clean', 'median_best_median', 1.059),
        ('G7', 'clean', 'median_best_p90', 6.640),
        ('G7', 'clean', 'p90_best', 'rssi'),
        ('G7', 'clean', 'p90_best_p90', 5.530),
        ('G7', 'clean', 'dtw_p90_diff', 1.110),
        ('G7', 'L1', 'median_best', 'dtw'),
        ('G7', 'L1', 'median_best_median', 1.386),
        ('G7', 'L1', 'median_best_p90', 7.652),
        ('G7', 'L1', 'p90_best', 'rssi'),
        ('G7', 'L1', 'p90_best_p90', 6.539),
        ('G7', 'L1', 'dtw_p90_diff', 1.113),
        ('G7', 'L2', 'median_best', 'dtw'),
        ('G7', 'L2', 'median_best_median', 2.847),
        ('G7', 'L2', 'median_best_p90', 12.088),
        ('G7', 'L2', 'p90_best', 'rssi'),
        ('G7', 'L2', 'p90_best_p90', 10.676),
        ('G7', 'L2', 'dtw_p90_diff', 1.412),
        ('G7', 'clean', 'full_p90_diff', 0.884),
        ('G7', 'L1', 'full_p90_diff', 0.980),
        ('G7', 'L2', 'full_p90_diff', 1.513),
    ]

    def anchor_value(src, lv, key):
        t = res['dual_p90'][src][lv]
        if key == 'median_best':
            return t['median_best']['arm']
        if key == 'median_best_median':
            return t['median_best']['median']
        if key == 'median_best_p90':
            return t['median_best']['p90']
        if key == 'p90_best':
            return t['p90_best']['arm']
        if key == 'p90_best_p90':
            return t['p90_best']['p90']
        if key == 'full_median':
            return t['arms']['full']['median']
        if key == 'full_p90':
            return t['arms']['full']['p90']
        if key == 'dtw_p90_diff':
            return t['main_arm_vs_p90_best']['p90_diff_m']
        if key == 'full_p90_diff':
            return t['full_vs_p90_best']['p90_diff_m']
        raise KeyError(key)

    checks = []
    for src, lv, key, exp in anchors:
        got = anchor_value(src, lv, key)
        ok = (got == exp) if isinstance(exp, str) else (abs(float(got) - exp) <= 1e-9)
        checks.append({'source': src, 'tier': lv, 'field': key,
                       'got': got, 'anchor': exp, 'pass': bool(ok)})
    res['anchor_check'] = {'n': len(checks), 'n_pass': sum(c['pass'] for c in checks),
                           'mismatch': [c for c in checks if not c['pass']],
                           'pass': all(c['pass'] for c in checks)}
    if not res['anchor_check']['pass']:
        return finish(2, 'anchor mismatch: %s' % res['anchor_check']['mismatch'])

    print('[P5-E2] sources T48/T50/G7 derived; anchors %d/%d pass'
          % (res['anchor_check']['n_pass'], res['anchor_check']['n']), flush=True)
    for src in ('T48', 'T50', 'G7'):
        for lv in TIERS:
            t = res['dual_p90'][src][lv]
            print('  %s %-5s A=%s(%.3f) B=%s(%.3f) main90=%+.3f full90=%+.3f'
                  % (src, lv, t['median_best']['arm'], t['median_best']['p90'],
                     t['p90_best']['arm'], t['p90_best']['p90'],
                     t['main_arm_vs_p90_best']['p90_diff_m'],
                     t['full_vs_p90_best']['p90_diff_m']), flush=True)

    return finish(0)


if __name__ == '__main__':
    sys.exit(main())
