"""NMPC expert vs BC student(ep14) 비교표 — 10랩 mean±std. (기존 파일 무수정)
   3축: 제약만족 / 모방충실도 / 연산."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXP = '/workspace/plant2/carla_garage/results/expert_10lap_metrics.csv'
STU = '/workspace/plant2/PlanT/results_dagger2_routeonly/ep14_10lap_metrics_fast.csv'
OUT = '/workspace/plant2/carla_garage/results/compare_table_10lap.png'


def load(p):
    rows = list(csv.DictReader(open(p)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != 'label'}


e, s = load(EXP), load(STU)


def cell(d, k, fmt='{:.2f}'):
    return f'{fmt.format(np.mean(d[k]))} ± {fmt.format(np.std(d[k]))}'


# (구분, 지표, key, fmt)
ROWS = [
    ('Constraint', 'Measured $a_y$ viol. [%]', 'viol_aym', '{:.2f}'),
    ('', 'Friction circle viol. [%]', 'viol_ell', '{:.2f}'),
    ('', 'Kinematic $a_y$ viol. [%]', 'viol_ay', '{:.2f}'),
    ('', 'Track departure [%]', 'viol_box', '{:.2f}'),
    ('Fidelity', 'Lap time [s]', 'laptime', '{:.1f}'),
    ('', 'Lateral err. mean [m]', 'e1_mean', '{:.2f}'),
    ('', 'Lateral err. max [m]', 'e1_max', '{:.2f}'),
    ('', 'Speed track. err. [m/s]', 'lon_mean', '{:.2f}'),
    ('Compute', 'Mean [ms]', 'comp_mean', '{:.2f}'),
    ('', 'p95 [ms]', 'comp_p95', '{:.2f}'),
    ('', 'Max [ms]', 'comp_max', '{:.1f}'),
]

data = [[grp, met, cell(e, k, f), cell(s, k, f)] for grp, met, k, f in ROWS]

fig, ax = plt.subplots(figsize=(11, 5.2)); ax.axis('off')
tb = ax.table(cellText=data,
              colLabels=['', 'Metric', 'NMPC expert', 'BC student (ep14)'],
              cellLoc='center', loc='center', colWidths=[0.13, 0.34, 0.26, 0.27])
tb.auto_set_font_size(False); tb.set_fontsize(11); tb.scale(1, 1.55)
# 헤더
for j in range(4):
    tb[0, j].set_facecolor('0.82'); tb[0, j].set_text_props(weight='bold')
# 그룹색 + Metric 좌정렬
grp_c = {'Constraint': '#fde7e7', 'Fidelity': '#e7f0fd', 'Compute': '#e9f7e9'}
cur = None
for i, (grp, met, k, f) in enumerate(ROWS, start=1):
    if grp:
        cur = grp
    for j in range(4):
        tb[i, j].set_facecolor(grp_c.get(cur, 'white'))
    tb[i, 0].set_text_props(weight='bold')
    tb[i, 1].get_text().set_ha('left'); tb[i, 1].set_text_props(ha='left')
ax.set_title('NMPC expert vs BC student — 10-lap mean ± std', fontsize=14, fontweight='bold', pad=14)
fig.savefig(OUT, dpi=150, bbox_inches='tight')
print(f'저장 → {OUT}')
