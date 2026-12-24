# -*- coding: utf-8 -*-
# r10 (12-17): copy of make_fig8_bing.py, PID and MPPI only, drawn at the printed width (131 mm).
"""Fig. 8 of v3.7c: copy of make_fig9_v2.py (12-15). It draws the old-table judge file
(PACK_SEA16_20261209/results/judge.json) and first checks from the certificates that the bing limit cannot change it (decided 12-15):
every voyage that passed all four gates did so before the shortest bing limit, every dangerous ending counted fell before it, and the offset
does not use the limit. The script stops if any of this fails. It is NOT a bing re-judge.
Fig. 9 'recorded sea hours against the benchmark levels', same style as Fig. 2 and 3 (figstyle_usvb.py).
a  path following, small vessel, MPPI. 16 recorded hours (PACK_SEA16 certs, episode 0 of each hour, fixed in the run sheet)
   over the benchmark's own voyages on the same route (FIG9_pf_traces_env49, env 49 episode 0, calm and wind/waves/current D1-D4).
   Both are drawn relative to the route's first waypoint. Start heading differs (env 49 0.785 rad, sea 0.924 rad), stated in the caption.
b, c  the 96 predictions written before the sea runs (results/judge.json): mean offset and gates passed on the line,
   predicted value and range against the result, per hour and controller. Misses are drawn hollow.
usage: python -I make_fig8_bing.py <reward_audit_20261112 dir> <out_stem> <referee_kext_bing_v1.json>   (refuses to overwrite)"""
import glob, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle_usvb import *
import numpy as np
import matplotlib as mpl; mpl.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
from matplotlib.lines import Line2D

if len(sys.argv) < 4: sys.exit('usage: root stem kext_bing.json')
root, stem, kpath = sys.argv[1:4]
for e in ('.pdf', '.png'):
    if os.path.exists(stem + e): sys.exit('refuse: exists ' + stem + e)
load = trace_lib(root)
SEA = os.path.join(root, 'PACK_SEA16_20261209')
J = json.load(open(os.path.join(SEA, 'results', 'judge.json'), encoding='utf-8'))['cells']                       # judged with the old table (limit 2.6)
import hashlib
assert hashlib.sha256(open(kpath, 'rb').read()).hexdigest().startswith('2397dd92')
K = json.load(open(kpath, encoding='utf-8')); KMIN = min(v for d in K['k_extreme'].values() for v in d.values()); assert KMIN == 2.0
n_, slow, acc, dang = 0, {}, 0, {}
for c_ in ('pid', 'mppi', 'ppo'):
    for h_ in range(1, 17):
        g_ = k_ = 0
        for r_ in json.load(open(os.path.join(SEA, 'results', 'certs', f'sea16_{c_}_h{h_:02d}.json'), encoding='utf-8'))['records']:
            e_, v_ = r_['journal_contract']['journal_episode_results'], r_['referee_vnext']; dr = v_['direct_run_time_s']; n_ += 1
            if len(e_['gate_times_s']) == 4: g_ += 1; slow[c_] = max(slow.get(c_, 0), e_['gate_times_s'][3] / dr)
            elif r_['termination_reason'] != 'timeout' and r_['episode_elapsed_s'] <= v_['extreme_time_s']: k_ += 1; acc = max(acc, r_['episode_elapsed_s'] / dr)
        q_ = J[f'sea16_{c_}_h{h_:02d}']; assert (g_, k_) == (q_['gates'], q_['danger']), (c_, h_, g_, k_, q_); dang[c_] = dang.get(c_, 0) + k_
assert n_ == 3072 and max(slow.values()) < KMIN and acc < KMIN and dang == {'pid': 9, 'mppi': 9, 'ppo': 15}, (n_, slow, acc, dang)
print('bing limit cannot change the sea results: slowest finish', {k: round(v, 3) for k, v in slow.items()}, 'last counted accident', round(acc, 3), 'shortest bing limit', KMIN)
H = json.load(open(os.path.join(SEA, 'upload_5070', 'hours16.json')))['hours']
CTL = [('pid', 'PID', '#4C8DBF'), ('mppi', 'MPPI', '#A3C4DC')]                                  # r10: the two hand-designed controllers only
HS_TOP = 1.0
over = [i + 1 for i, h in enumerate(H) if h['hs_m'] > HS_TOP]; assert over == [1, 3, 14], over
cells = [(c, h) for h in range(1, 17) for c, _, _ in CTL]; assert len(cells) == 32
hit_off = sum(J[f'sea16_{c}_h{h:02d}']['hit_off'] for c, h in cells); hit_line = sum(J[f'sea16_{c}_h{h:02d}']['hit_line'] for c, h in cells)
order = [h for h in range(1, 17) if (J[f'sea16_pid_h{h:02d}']['off'] < J[f'sea16_mppi_h{h:02d}']['off']) == (J[f'sea16_pid_h{h:02d}']['pred']['off'] < J[f'sea16_mppi_h{h:02d}']['pred']['off'])]
dng = {h: sum(J[f'sea16_{c}_h{h:02d}']['danger'] for c, _, _ in CTL) for h in range(1, 17)}
assert (hit_off, hit_line, len(order), sum(dng.values()), sum(dng[h] for h in over)) == (30, 27, 15, 18, 18), (hit_off, hit_line, order, dng)
for c, h in cells:
    r = J[f'sea16_{c}_h{h:02d}']
    if not r['hit_off']: assert r['off'] < r['pred']['off_range'][0], (c, h)
    if not r['hit_line']: assert r['line'] > r['pred']['line_range'][1], (c, h)

MM = 1 / 25.4; W, Ht = 131, 112
fig = plt.figure(figsize=(W * MM, Ht * MM)); box = lambda x, y, w, h: fig.add_axes([x / W, y / Ht, w / W, h / Ht])
ax = box(1, 64, 129, 43)
def rel(d):
    r0 = d['scene']['route_xy'][0]; return lambda x, y: (x - r0[0], y - r0[1])
bench = sorted(glob.glob(os.path.join(root, 'FIG9_pf_traces_env49', 'd01_pf_bb_mppi_*', 'e049_j000.trace.json.gz'))); assert len(bench) == 13
route = None
for p in bench:
    d = load(p); R = rel(d); c = d['columns']; P = [R(x, y) for x, y in zip(c['x'], c['y'])]; calm = p.split(os.sep)[-2].endswith('_calm')
    ax.plot([q[0] for q in P], [q[1] for q in P], color=INK if calm else GREY, lw=0.9 if calm else 0.5, zorder=4 if calm else 2, ls=(0, (3, 1.5)) if calm else '-')
    rt = [R(*w) for w in d['scene']['route_xy']]; assert route is None or np.allclose(route, rt, atol=1e-3); route = rt
for h in range(1, 17):
    d = load(os.path.join(SEA, 'results', 'certs', f'sea16_mppi_h{h:02d}.traces', 'e000_j000.trace.json.gz')); R = rel(d); c = d['columns']
    assert np.allclose([R(*w) for w in d['scene']['route_xy']], route, atol=1e-3)
    ax.plot([R(x, y)[0] for x, y in zip(c['x'], c['y'])], [R(x, y)[1] for x, y in zip(c['x'], c['y'])], color='#003D6B', lw=0.6, alpha=0.75, zorder=3)
for w in route: ax.plot(*w, marker='o', ms=3.2, mfc='white', mec=INK, mew=0.6, zorder=5)
ax.set_xlim(-38, 52); ax.set_ylim(-21, 9); ax.set_aspect('equal', adjustable='box'); ax.set_facecolor(WATER); clean(ax)
ax.plot([38, 48], [-19.5, -19.5], color=INK, lw=1.0); ax.text(43, -18.9, '10 m', fontsize=7, ha='center', va='bottom')
ax.legend(handles=[Line2D([], [], color='#003D6B', lw=0.9, label='16 recorded sea hours'), Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 1.5)), label='Benchmark, calm water'),
                   Line2D([], [], color=GREY, lw=0.7, label='Benchmark, wind, waves and\ncurrent at D1–D4'), Line2D([], [], color='none', marker='o', ms=3.2, mfc='white', mec=INK, mew=0.6, label='Route waypoints')],
          loc='lower left', fontsize=7, handlelength=1.8, borderaxespad=0.6, labelspacing=0.4)
def scatter(ax, key, rkey, lim, ticks, what, word):
    for c, name, col in CTL:
        for h in range(1, 17):
            r = J[f'sea16_{c}_h{h:02d}']; lo, hi = r['pred'][rkey]; hit = r['hit_' + key]
            ax.plot([lo, hi], [r[key]] * 2, color=col, lw=0.5, alpha=0.35, zorder=2, solid_capstyle='butt')
            ax.plot(r['pred'][key], r[key], marker='^' if h in over else 'o', ms=3.8, color=col, mfc=col if hit else 'white', mec=col, mew=0.8, zorder=3)
    ax.plot(lim, lim, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1); ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xlabel('Predicted ' + what, labelpad=1.5); ax.set_ylabel('Result, ' + what, labelpad=1.5)
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
axb = box(11, 9, 46, 46); scatter(axb, 'off', 'off_range', (0.3, 1.5), [0.5, 1.0, 1.5], 'mean offset (m)', '')
axb.text(1.46, 0.34, 'better than\npredicted', fontsize=7, color=GREY, ha='right', va='bottom', linespacing=1.0)
axb.legend(handles=[Line2D([], [], color=col, marker='o', ms=3.8, lw=0.6, label=n) for _, n, col in CTL], loc='upper left', fontsize=7, handlelength=1.4, borderaxespad=0.2, labelspacing=0.3)
axc = box(80, 9, 46, 46); scatter(axc, 'line', 'line_range', (18, 66), [20, 40, 60], 'voyages on the line (of 64)', '')
axc.text(19.5, 65, 'better than\npredicted', fontsize=7, color=GREY, ha='left', va='top', linespacing=1.0)
axc.legend(handles=[Line2D([], [], color=INK, marker='o', ms=3.8, mfc='white', lw=0, label='Outside range'), Line2D([], [], color=INK, marker='^', ms=3.8, lw=0, label='Waves above D4')],
           loc='lower right', fontsize=7, handlelength=1.0, borderaxespad=0.2, labelspacing=0.3)
for x, y, ch, t in ((1, 111, 'a', 'Path following, small vessel, MPPI'), (1, 60.5, 'b', f'Mean offset, {hit_off} of 32 in range'), (70, 60.5, 'c', f'On the line, {hit_line} of 32 in range')):
    fig.text(x / W, y / Ht, ch, fontweight='bold', fontsize=8, va='top'); fig.text((x + 3.5) / W, y / Ht, t, fontsize=7.5, va='top')
fig.savefig(stem + '.pdf'); fig.savefig(stem + '.svg'); fig.savefig(stem + '.png', dpi=200); print('ok hits', hit_off, hit_line, 'order', len(order), 'danger', dng)