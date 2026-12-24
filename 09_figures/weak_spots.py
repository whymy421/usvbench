"""r17h (12-24): one row of three panels per vessel, drawn 180 mm wide at printed size, smallest text 6 pt. Set WEAK=bb or WEAK=wamv.
r17f (12-24): the PPO columns that were open are drawn as soon as the merged cell table holds all their conditions (rules in r17f_scripts/fill_tables.py).
r20 (12-24): copy of make_fig7_r18.py. Large-vessel PID and MPPI judged with their own time limits (cells_v2.csv).
r18 (12-23): copy of make_fig7_r17.py. Adds a panel for PPO on the large vessel, marked "to be filled", and moves the colour bar to the top. Output name fig7_weakspots_r18.
r17 (12-23): copy of make_fig7_r16.py. The fortress and harbour columns of PPO are marked "to be filled". Output name fig7_weakspots_r17.
r16 (12-22): copy of make_fig7_r15.py. Station keeping pools seeds 42, 43 and 44 (decided 12-22). Output name fig7_weakspots_r16.
r15 (12-22): copy of make_fig7_r14.py. Moving basin draws seed 43 (MW43M2), seed 44 did not learn and seed 42 is pending. Path with hazards is marked "to be filled". Output name fig7_weakspots_r15.
r14 (12-22): copy of make_fig7_r13.py. Station keeping pools seeds 42 and 43 only (training of seed 44 stopped early). Waves at D4 of the three scatter seeds is counted. Output name fig7_weakspots_r14.
r13 (12-22): copy of make_fig7_r12.py. Waves at D4 of station keeping seed 44 is counted (decided 12-22), output name fig7_weakspots_r13.
r12 (12-22): copy of make_fig7_r11.py. Waves at D4 of ring seed 43 is counted (decided 12-22), output name fig7_weakspots_r12.
r11 (12-22): copy of make_fig7_r10.py. The ring column of PPO is drawn from the formal examinations of seeds 43 and 44 (RIL43M2, RIL44M2) in the backend
truncate-then-classify table. Seed 42 did not learn the task. Waves at D4 of seed 43 has no valid run. Extra last arg: cells.csv. Everything else is unchanged.
r9 (12-17): copy of make_fig7_r8.py. Ring PPO not drawn, no "pressure cell" or "in training" wording in the figure, output name fig7_weakspots_r9.
r8 (12-16): Fig 7 only; forced crossing = the three new-reward seeds (fc_exam_20261215), docking = new-reward seeds 42 and 43. Fig 6 is computed for its checks but not saved.
extra args: <fc judge_cells.csv> <dock42 scores dir> <dock43 scores dir>
Figs 6 and 7 of v3.7c, from the bing re-judge (copy of make_figs_r5.py, data source and checks changed; 12-15).
Source (read only): rejudge_cells_wavesd4_bing.csv, rel_ columns. Cross-checked against item1_pairs.csv and the text of r3_1.
6  conditions whose success rates differ by at most 5 points (the rule in the text and the caption; the r5 figure used the on-time rule).
7  success at D3+D4; current D4 is a pressure cell and has its own row. 'actres' is added drag (the r5 label said actuator resolution).
usage: python -I make_fig6_7_bing.py <rejudge_cells_wavesd4_bing.csv> <item1_pairs.csv> <out_dir> <rejudge_bing_20261215 dir>   (refuses to overwrite)"""
import collections, csv, glob, json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
src, pairs, out, ppo, fcnew, dk42, dk43, trunc = sys.argv[1:9]
names = ['fig6_outcomes_matched_bing', 'weak_'+{'bb':'small','wamv':'large'}[os.environ['WEAK']]+'_r17h']
for n in names:
    for e in ('.pdf', '.png'):
        if os.path.exists(os.path.join(out, n + e)): sys.exit('refuse: exists ' + n + e)
rd = lambda p: list(csv.DictReader(open(p, encoding='utf-8-sig')))
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
BOAT = {'bb': 'Small vessel', 'wamv': 'Large vessel'}; CTRL = {'pid': 'PID', 'mppi': 'MPPI'}
R = rd(src); assert all('2397dd92' in r['bing_source'] for r in R)
I = lambda r, k: int(r['rel_' + k] or 0)
def save(fig, n):
    for e in ('.pdf', '.png'): fig.savefig(os.path.join(out, n + e), dpi=300, bbox_inches='tight')
    plt.close(fig)

# ---- Fig 6 ----
C = collections.defaultdict(dict)
for r in R: C[r['boat'], r['task'], r['suite']][r['ctrl']] = r
PR = {(r['boat']): r for r in rd(pairs) if r['rule'] == 'success within 5' and r['table'] == 'bing'}
comp = {}
for b in BOAT:
    S = []
    for k, d in C.items():
        if k[0] != b or len(d) < 2: continue
        p, m = d['pid'], d['mppi']; x, y = I(p, 'success'), I(m, 'success'); a, c = I(p, 'n'), I(m, 'n')
        if abs(100 * x / a - 100 * y / c) <= 5 + 1e-9 and not (x == a and y == c): S.append(d)
    assert len(S) == int(PR[b]['matched_conditions'])
    for c in CTRL:
        n = sum(I(d[c], 'n') for d in S); v = {k: 100 * sum(I(d[c], k) for d in S) / n for k in ('on_time', 'late', 'dangerous_terminal')}
        v['stop'] = 100 - sum(v.values()); comp[b, c] = (len(S), n, v)
        for k, f in (('on_time', 'on_time'), ('late', 'late'), ('dangerous_terminal', 'danger')): assert abs(v[k] - float(PR[b][f'{c}_{f}_pct'])) < 0.006, (b, c, k)
seg = [('on_time', 'On time', '#00BED5'), ('late', 'Late', '#003D6B'), ('stop', 'Safely stopped', '#8C9096'), ('dangerous_terminal', 'Dangerous', '#AC145A')]
rows = [(b, c) for b in BOAT for c in CTRL]
fig, ax = plt.subplots(figsize=(7.0, 1.9))
for i, k in enumerate(rows):
    left = 0; cells, n, v = comp[k]
    for o, lab, col in seg:
        ax.barh(i, v[o], left=left, color=col, edgecolor='white', linewidth=0.4, label=lab if i == 0 else None)
        if v[o] >= 3: ax.text(left + v[o] / 2, i, f'{v[o]:.1f}', ha='center', va='center', fontsize=6.5 if v[o] >= 4 else 5.5, color='black' if o == 'on_time' else 'white')
        left += v[o]
    ax.text(101, i, f'{cells} conditions, {n:,} voyages', va='center', fontsize=6)
ax.set_yticks(range(4)); ax.set_yticklabels([f'{BOAT[b]}, {CTRL[c]}' for b, c in rows]); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel('Share of voyages (%)')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=6, handlelength=1.4)
plt.close(fig)

# ---- Fig 7 ----
FAM = [('Wind', ['wind_D3', 'wind_D4']), ('Waves', ['waves_D3', 'waves_D4']), ('Current D3', ['cur_D3']), ('Current D4', ['cur_D4']),
       ('Position noise', ['pnoise_D3', 'pnoise_D4']), ('Position bias', ['pbias_D3', 'pbias_D4']), ('Sensing delay', ['plat_D3', 'plat_D4']), ('Sensing dropout', ['pdrop_D3', 'pdrop_D4']),
       ('Thrust ceiling', ['actcap_D3', 'actcap_D4']), ('One-sided thrust loss', ['actgain_D3', 'actgain_D4']), ('Actuator lag', ['actlag_D3', 'actlag_D4']), ('Added drag', ['actres_D3', 'actres_D4'])]
TASK = [('re', 'Reaching a point'), ('pf', 'Path following'), ('sk', 'Station keeping'), ('dk', 'Docking'), ('ph', 'Path with hazards'), ('sc', 'Scatter'), ('ring', 'Ring'),
        ('fort', 'Fortress'), ('fc', 'Forced crossing'), ('ice', 'Iceberg avoidance'), ('mb', 'Moving basin'), ('harb', 'Harbour mission')]
assert {t for t, _ in TASK} <= {r['task'] for r in R}
def succ(b, c, suites, task=None):
    S = [r for r in R if r['boat'] == b and r['ctrl'] == c and r['suite'] in suites and (task is None or r['task'] == task)]
    return 100 * sum(I(r, 'success') for r in S) / sum(I(r, 'n') for r in S) if S else np.nan
F = dict(FAM); chk = [round(succ(*k), 2) for k in [('bb', 'pid', F['Position noise']), ('bb', 'mppi', F['Position noise']), ('bb', 'pid', F['Sensing delay']), ('bb', 'mppi', F['Sensing delay']),
   ('wamv', 'mppi', ['cur_D3']), ('wamv', 'pid', ['cur_D3']), ('wamv', 'mppi', ['cur_D4']), ('wamv', 'pid', ['cur_D4']), ('wamv', 'mppi', F['Wind']), ('wamv', 'pid', F['Wind'])]]
print('r3_1 check', chk); assert np.allclose(chk, [48.0, 86.0, 31.3, 57.0, 28.9, 58.6, 4.9, 34.6, 68.2, 84.8], atol=0.051), chk
LV = {(q['task'], q['controller'], q['condition']): q for q in rd(r'<LOCAL>/wamv_scale_20261221/classical_episodes_20261224/small_tables/cells_v2.csv')}
LN = {'re': 'reach', 'pf': 'path_following', 'sk': 'station_keeping', 'dk': 'docking', 'ph': 'path_hazard', 'sc': 'scatter', 'ice': 'iceberg', 'ring': 'ring', 'fort': 'fortress', 'fc': 'forced_crossing', 'mb': 'moving_basin', 'harb': 'harbour_mission'}
for r in R:
    if r['boat'] == 'wamv':
        q = LV[LN[r['task']], r['ctrl'], r['suite']]; assert q['episodes'] == r['rel_n']; r['rel_success'] = q['success']
V2 = json.load(open(r'<LOCAL>/paper_r9_drafts_20261222/r17_scripts/large_v2_values.json')); assert [round(succ('wamv', c, ['cur_D3']), 1) for c in ('pid', 'mppi')] == [58.6, 33.3] == [V2['x|curD3|pid'], V2['x|curD3|mppi']]
# PPO, small vessel: three seeds pooled, the policies of Table 6. Counts checked against Table 6 (all cells without current D4).
def rows_judge(p): return {(r['model'], r['cond']): (int(r['success']), int(r['n'])) for r in rd(p) if r['valid'] == 'True'}
def rows_off(p): return {(r['model'], r['cond']): (int(r['bing_on_time']) + int(r['bing_late']), int(r['n'])) for r in rd(p)}
P = {}
for s in ('42', '43', '44'):
    P['re', s] = {**rows_judge(f'{ppo}/reach_scatter/out/bing_RE{s}M2_full/judge_cells.csv')}
    if s != '44': P['re', s].update(rows_judge(f'{ppo}/reach_scatter/out/bing_RE{s}M2_ex1_wavesD4/judge_cells.csv'))
    P['sc', s] = rows_judge(f'{ppo}/reach_scatter/out/bing_SC{s}M2_full/judge_cells.csv')
    P['sk', s] = rows_judge(f'{ppo}/sk/out/bing_SK{s}M2_with_exceptions/judge_cells.csv')
    P['ring', s] = {k: v for k, v in rows_judge(f'{ppo}/ring/out/bing_with_exceptions/judge_cells.csv').items() if k[0] == f'RI{s}M2'}
    P['ice', s] = {k: v for k, v in rows_off(f'{ppo}/offline/out_IB_M2/cells_v2_bing.csv').items() if k[0] == f'IB{s}M2'}
    P['fc', s] = {k: v for k, v in rows_judge(fcnew).items() if k[0] == f'FCB{s}M2'}
    P['pf', s] = {(s, c): (v['B'], v['n']) for c, v in json.load(open(f'{ppo}/pf/quick/from_4090/out_full_bing__judge.json', encoding='utf-8'))['models'][s + 'M2']['cells'].items()}
for r in rd(trunc):
    if (r['model'], r['condition'], r['level']) == ('SK44M2', 'waves', 'D4'):
        assert ('SK44M2', 'waves_D4') not in P['sk', '44']; P['sk', '44']['SK44M2', 'waves_D4'] = (int(r['on_time']) + int(r['late']), int(r['n_total']))
assert P['sk', '44']['SK44M2', 'waves_D4'] == (29, 62)
for r in rd(trunc):
    if r['model'] in ('SC42M2', 'SC43M2', 'SC44M2') and (r['condition'], r['level']) == ('waves', 'D4'):
        assert (r['model'], 'waves_D4') not in P['sc', r['seed']]; P['sc', r['seed']][r['model'], 'waves_D4'] = (int(r['on_time']) + int(r['late']), int(r['n_total']))
assert [P['sc', s][f'SC{s}M2', 'waves_D4'] for s in ('42', '43', '44')] == [(58, 62), (53, 62), (59, 62)]
for s, d in (('42', dk42), ('43', dk43)):
    P['dk', s] = {(s, j['suite']): (j['success'], j['n']) for j in (json.load(open(p, encoding='utf-8')) for p in glob.glob(d + '/cell_*.json'))}
    assert len(P['dk', s]) == 46
assert [sum(v[0] for (_, c), v in P['dk', s].items() if c != 'cur_D4') for s in ('42', '43')] == [2047, 2102]
T6 = {'re': (2866, 2779, 2878), 'pf': (2858, 2723, 2859), 'sk': (2585, 2378, 2274), 'sc': (2681, 2636, 2712), 'ice': (2602, 2862, 2682), 'ring': (1871, 2147, 2685), 'fc': (2832, 2797, 2610)}
for k, want in T6.items():
    got = tuple(sum(v[0] for (_, c), v in P[k, s].items() if c != 'cur_D4') for s in ('42', '43', '44')); assert got == want, (k, got, want)
print('PPO matches Table 6')
# Path following (decided 12-15): the small vessel uses the line rule of Table 6 (field B of the path-following judge file) for all three
# controllers. The large vessel has no line rule, so its two panels keep "all four gates in time" (field A, the csv) and the column is marked.
PJ = json.load(open(f'{ppo}/pf/quick/from_4090/out_full_bing__judge.json', encoding='utf-8'))['d01']; LINE = {}
for r in R:
    if r['boat'] == 'bb' and r['task'] == 'pf' and f"{r['ctrl']}/{r['suite']}" in PJ:
        q = PJ[f"{r['ctrl']}/{r['suite']}"]; assert q['A'] == I(r, 'success') and q['n'] == I(r, 'n'), r['cell']; LINE[r['ctrl'], r['suite']] = (q['B'], q['n'])
assert [sum(v[0] for (c, s), v in LINE.items() if c == w and s != 'cur_D4') for w in ('pid', 'mppi')] == [2811, 2621]      # Table 6
def cell(b, c, f, t):
    if (b, t) != ('bb', 'pf'): return succ(b, c, f, t)
    v = [LINE[c, s] for s in f]; return 100 * sum(x for x, _ in v) / sum(n for _, n in v)
def psucc(suites, t):
    v = [x for s in ('42', '43', '44') for (_, c), x in P.get((t, s), {}).items() if c in suites]
    return 100 * sum(a for a, _ in v) / sum(b for _, b in v) if v else np.nan
NOPOL = {'ph': 'to be filled', 'fort': 'to be filled', 'harb': 'to be filled'}
for r in rd(trunc):
    if r['model'] == 'MW43M2' and r['task'] == 'moving_basin':
        P.setdefault(('mb', '43'), {})[r['model'], r['condition'] + ('_' + r['level'] if r['level'] else '')] = (int(r['on_time']) + int(r['late']), int(r['n_total']))
for s in ('42', '43', '44'): P.pop(('ring', s))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'r17f_scripts')); from fill_tables import load, total
PL, SN = {}, {v: k for k, v in LN.items()}; SN['harbour'] = 'harb'
for (ves, task, sd), cells in load(trunc).items():
    t = SN[task]; full, why = total(cells, task)
    if not full or (ves == 'blueboat' and not (t in NOPOL or (t, sd) == ('mb', '42'))): continue
    (PL if ves == 'wamv' else P)[t, sd] = {(sd, c + ('_' + l if l else '')): (int(q['on_time']) + int(q['late']), int(q['n_total'])) for (c, l), q in cells.items()}
    print('new results drawn', ves, task, sd)
seeds = {t: {sd for (u, sd) in P if u == t} for t in NOPOL}
for t in list(NOPOL):
    if seeds[t] >= ({'42', '43', '44'} if t == 'ph' else {'42'}) or (t != 'ph' and seeds[t]): NOPOL.pop(t)
    else: [P.pop((t, sd)) for sd in seeds[t]]
def lsucc(suites, t):
    v = [x for (u, _), z in PL.items() if u == t for (_, c), x in z.items() if c in suites]
    return 100 * sum(a for a, _ in v) / sum(b for _, b in v) if v else np.nan
for r in rd(trunc):
    if r['model'] in ('RIL43M2', 'RIL44M2'):
        P.setdefault(('ring', r['seed']), {})[r['model'], r['condition'] + ('_' + r['level'] if r['level'] else '')] = (int(r['on_time']) + int(r['late']), int(r['n_total']))
assert [sum(v[0] for (_, c), v in P['ring', s].items() if c != 'cur_D4') for s in ('43', '44')] == [2559, 2442]      # new rows of Table 6
assert [round(psucc(f, 'ring')) for _, f in FAM] == [96, 96, 23, 8, 98, 98, 48, 74, 43, 56, 68, 80]      # replacement list
print('sc', [round(psucc(f, 'sc'), 1) for _, f in FAM]); print('ring', [round(psucc(f, 'ring'), 1) for _, f in FAM]); print('sk', [(n, round(psucc(f, 'sk'), 1)) for n, f in FAM])
assert ('mb', '42') in P or [round(psucc(f, 'mb')) for _, f in FAM] == [92, 84, 28, 6, 95, 95, 63, 79, 60, 76, 72, 87]      # ppo_ring_basin.py
assert [round(psucc(f, 'sk'), 1) for _, f in FAM] == [97.4, 77.5, 30.2, 31.2, 63.8, 51.3, 48.7, 31.8, 64.3, 93.5, 98.2, 97.4]      # Supplementary Table 13, three seeds
assert set(NOPOL) | {t for t, _ in P} == {t for t, _ in TASK}
sk3 = next(r for r in R if (r['boat'], r['ctrl'], r['task'], r['suite']) == ('bb', 'mppi', 'sk', 'cur_D3'))
assert (I(sk3, 'n'), I(sk3, 'success'), I(sk3, 'abnormal_manoeuvre_timeout'), I(sk3, 'safe_failure')) == (64, 0, 55, 9)      # stated in the caption
MM = 1 / 25.4; W, Ht, CW, CH = 180, 68.5, 4.13, 2.95; PW, PH = 12 * CW, 12 * CH                # r10: drawn at the printed width, cell numbers 6 pt
fig = plt.figure(figsize=(W * MM, Ht * MM)); cmap = matplotlib.colors.LinearSegmentedColormap.from_list('b',['#002F55','#1D5F93','#5F9AC6','#A9CBE2','#DCEAF3','#F7FAFC']); X = [26.8 + k * (PW + 2.0) for k in range(3)]; TOP = Ht - 13.5; Y = [TOP - PH]; V = os.environ['WEAK']
for i, j, b, c in [(0, 0, V, 'ppo'), (0, 1, V, 'pid'), (0, 2, V, 'mppi')]:
    Z = np.array([[(psucc(f, t) if b == 'bb' else lsucc(f, t)) if c == 'ppo' else cell(b, c, f, t) for t, _ in TASK] for _, f in FAM])
    ax = fig.add_axes([X[j] / W, Y[i] / Ht, PW / W, PH / Ht]); im = ax.imshow(Z, vmin=0, vmax=100, cmap=cmap, aspect='auto')
    for (y, x), v in np.ndenumerate(Z):
        if not np.isnan(v): ax.text(x, y + 0.04, f'{v:.0f}', ha='center', va='center', fontsize=6, color='white' if v < 45 else '#0D0C1D')
    ax.set_title(f'{BOAT[b]}, {CTRL.get(c, "PPO")}', fontsize=7.5, pad=2.5)
    if (b, c) == ('wamv', 'ppo'):
        for x, (t, _) in enumerate(TASK):
            if np.isnan(Z[:, x]).any(): ax.add_patch(plt.Rectangle((x - .5, -.5), 1, len(FAM), facecolor='#FFE9D4', edgecolor='#FFE9D4' if np.isnan(Z).all() else 'white', lw=0.6))
            if np.isnan(Z[:, x]).any() and not np.isnan(Z).all(): ax.text(x, (len(FAM) - 1) / 2, 'to be filled', ha='center', va='center', fontsize=6.5, rotation=90, color='#B8480B')
        if np.isnan(Z).all(): ax.text((len(TASK) - 1) / 2, 4.5, 'to be filled', ha='center', va='center', fontsize=9, color='#B8480B')
    elif c == 'ppo':
        for x, (t, _) in enumerate(TASK):
            if t in NOPOL:
                assert np.isnan(Z[:, x]).all(); ax.add_patch(plt.Rectangle((x - .5, -.5), 1, len(FAM), facecolor='#FFE9D4' if t in NOPOL else '#F1F3F4', edgecolor='white', lw=0.6))
                ax.text(x, (len(FAM) - 1) / 2, NOPOL[t], ha='center', va='center', fontsize=6.5 if t in NOPOL else 8, rotation=90 if t in NOPOL else 0, color='#B8480B' if t in NOPOL else '#20252B')
            else: assert not np.isnan(Z[:, x]).any(), t
    ax.tick_params(length=1.5, pad=1.5, width=0.4); ax.set_yticks(range(len(FAM))); ax.set_yticklabels([l for l, _ in FAM] if j == 0 else [], fontsize=6.5)
    ax.set_xticks(range(len(TASK))); ax.set_xticklabels([l for _, l in TASK] if i == 0 else [], rotation=55, ha='right', rotation_mode='anchor', fontsize=6.5)
    for q in (2.5, 3.5): ax.axhline(q, color='black', lw=0.6)
    print(b, c, 'empty', int(np.isnan(Z).sum()))
cb = fig.colorbar(im, cax=fig.add_axes([(X[1] + PW / 2 - 30) / W, (Ht - 3.2) / Ht, 60 / W, 2.2 / Ht]), orientation='horizontal'); cb.set_label('Success (%), darker is weaker', fontsize=7, labelpad=1); cb.ax.tick_params(labelsize=6.5, length=1.5)
for e in ('.pdf', '.svg', '.png'): fig.savefig(os.path.join(out, names[1] + e), dpi=200)
print('ok')