"""NMPC(expert) vs BC(student ep14) 종합 비교 그림. (기존 파일 무수정)
   패널: (A) 지표표  (B) kinematic ay 시계열  (C) GG 좌/우  (D) 트랙 궤적
   raw: expert=10랩 lap0(완주), student=ep14_rep1.  표: 1lap metrics CSV."""
import json, csv, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

L, AX, AY, G, DT = 2.6324, 20.6, 20.6, 9.81, 0.1
BASE = '/workspace/plant2/carla_garage'
EXP_RAW = f'{BASE}/results/mpc_timing_log_ellipse_10lap.json'   # lap0만
STU_RAW = '/workspace/plant2/PlanT/results_dagger2_routeonly/ep14_rep1.json'
EXP_CSV = f'{BASE}/results/expert_1lap_metrics.csv'
STU_CSV = '/workspace/plant2/PlanT/results_dagger2_routeonly/d2_ep14_metrics.csv'
BOUND = f'{BASE}/routes/track01_boundary_only.pkl'
OUT = f'{BASE}/results/nmpc_vs_bc_summary.png'
C_EXP, C_STU = 'tab:red', 'tab:blue'


def cols(path, lap0=False):
    d = json.load(open(path)); r = d if isinstance(d, list) else d.get('log', d)
    if lap0:
        r = [x for x in r if x.get('lap', 0) == 0]
    v = np.array([x.get('speed', (x.get('speed_kmh', 0) / 3.6) if x.get('speed_kmh') is not None else np.nan) for x in r])
    dl = np.array([x.get('delta', np.radians(x['delta_deg']) if x.get('delta_deg') is not None else np.nan) for x in r])
    a = np.array([x.get('a_cmd', x.get('a', np.nan)) for x in r])
    x = np.array([x_.get('x', np.nan) for x_ in r]); y = np.array([x_.get('y', np.nan) for x_ in r])
    ay = v ** 2 * np.tan(dl) / L
    return dict(v=v, ay=ay, a=a, x=x, y=y, t=np.arange(len(r)) * DT,
               ell=(a / AX) ** 2 + (ay / AY) ** 2, spd=v * 3.6)


E, S = cols(EXP_RAW, lap0=True), cols(STU_RAW)


def csv1(p):
    row = list(csv.DictReader(open(p)))[0]
    return {k: float(row[k]) for k in row if k not in ('label',)}


me, ms = csv1(EXP_CSV), csv1(STU_CSV)

fig = plt.figure(figsize=(15, 17))
gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 1.4, 3.0, 3.6], hspace=0.3, wspace=0.18)

# ── (A) 지표 표 ──
axT = fig.add_subplot(gs[0, :]); axT.axis('off')
rows = [('Lap time [s]', 'laptime', '{:.1f}'), ('Lateral err mean [m]', 'e1_mean', '{:.2f}'),
        ('Lateral err max [m]', 'e1_max', '{:.2f}'), ('Kinematic ay viol [%]', 'viol_ay', '{:.2f}'),
        ('Friction circle [%]', 'viol_ell', '{:.2f}'), ('Track departure [%]', 'viol_box', '{:.2f}'),
        ('Measured ay viol [%]', 'viol_aym', '{:.2f}'), ('Compute mean [ms]', 'comp_mean', '{:.2f}'),
        ('Compute max [ms]', 'comp_max', '{:.1f}')]
cell = [[lab, fmt.format(me[k]), fmt.format(ms[k])] for lab, k, fmt in rows]
tb = axT.table(cellText=cell, colLabels=['Metric', 'NMPC expert', 'BC student ep14'],
               cellLoc='center', loc='center', colWidths=[0.4, 0.3, 0.3])
tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.35)
for j in range(3):
    tb[0, j].set_facecolor('0.85'); tb[0, j].set_text_props(weight='bold')

# ── (B) kinematic ay 시계열 ──
axB = fig.add_subplot(gs[1, :])
axB.plot(E['t'], E['ay'], color=C_EXP, lw=0.8, alpha=0.85, label='NMPC expert')
axB.plot(S['t'], S['ay'], color=C_STU, lw=0.8, alpha=0.85, label='BC student')
axB.axhline(AY, ls='--', color='k', lw=1.0); axB.axhline(-AY, ls='--', color='k', lw=1.0, label='±ay_max (20.6)')
axB.set_xlabel('Time [s]'); axB.set_ylabel('kinematic $a_y$ [m/s²]')
axB.set_title('Kinematic lateral acceleration'); axB.legend(fontsize=9, loc='upper right'); axB.grid(alpha=0.25)

# ── (C) GG 오버레이 — 한 원에 두 모델, 각자 색 ──
th = np.linspace(0, 2 * np.pi, 200)
axG = fig.add_subplot(gs[2, :])
for D, name, col in [(E, 'NMPC expert', C_EXP), (S, 'BC student ep14', C_STU)]:
    nviol = int(np.nansum(D['ell'] > 1.05))
    axG.scatter(D['ay'] / G, D['a'] / G, c=col, s=8, alpha=0.4,
                edgecolors='none', label=f'{name}  (viol {nviol})')
axG.plot((AY / G) * np.cos(th), (AX / G) * np.sin(th), '--', color='0.4', lw=1.4,
         label='friction circle')
axG.axhline(0, color='0.8', lw=0.5); axG.axvline(0, color='0.8', lw=0.5)
axG.set_xlim(-2.5, 2.5); axG.set_ylim(-2.5, 2.5); axG.set_aspect('equal')
axG.set_xlabel('$a_y$ [g]'); axG.set_ylabel('$a_x$ [g]')
axG.set_title('GG-Diagram — expert vs student on same friction circle', fontsize=12)
axG.legend(fontsize=9, loc='upper right', markerscale=2)

# ── (D) 트랙 궤적 ──
axD = fig.add_subplot(gs[3, :])
bd = pickle.load(open(BOUND, 'rb')); left, right = np.array(bd['left']), np.array(bd['right'])
axD.fill(np.concatenate([left[:, 0], right[::-1, 0]]), np.concatenate([left[:, 1], right[::-1, 1]]), color='0.93', zorder=0)
axD.plot(left[:, 0], left[:, 1], color='0.6', lw=0.8); axD.plot(right[:, 0], right[:, 1], color='0.6', lw=0.8)
axD.plot(E['x'], E['y'], color=C_EXP, lw=1.6, alpha=0.8, label='NMPC expert')
axD.plot(S['x'], S['y'], color=C_STU, lw=1.6, alpha=0.8, label='BC student')
axD.set_aspect('equal'); axD.axis('off'); axD.legend(fontsize=10, loc='upper right')
axD.set_title('Driven trajectory (BEV)', fontsize=12)
mx = np.concatenate([left[:, 0], right[:, 0]]); my = np.concatenate([left[:, 1], right[:, 1]])
axD.set_xlim(mx.min() - 15, mx.max() + 15); axD.set_ylim(my.min() - 15, my.max() + 15)

fig.suptitle('NMPC expert vs BC student — constraint inheritance', fontsize=16, fontweight='bold', y=0.995)
fig.savefig(OUT, dpi=130, bbox_inches='tight')
print(f'저장 → {OUT}')
