"""전체 ablation 표 — 입력(4) + 제어헤드(2). 오버샘플·10랩 mean±std. (기존 파일 무수정)"""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CSV = {
    'route-only': '/workspace/plant2/PlanT/results_dagger2_routeonly/ep14_10lap_metrics_fast.csv',
    'v_ref': '/workspace/plant2/PlanT/results_dagger2_vref/vref_ep39_10lap_metrics_fast.csv',
    'frenet': '/workspace/plant2/PlanT/results_dagger2_frenet/frenet_ep39_10lap_metrics_fast.csv',
    'linear': '/workspace/plant2/PlanT/results/linear_ep29_10lap_metrics.csv',
}
OUT = '/workspace/plant2/carla_garage/results/ablation_full_table.png'


def load(p):
    r = list(csv.DictReader(open(p)))
    return {k: np.array([float(x[k]) for x in r]) for k in r[0] if k != 'label'}


D = {k: load(p) for k, p in CSV.items()}


def c(name, key, fmt='{:.2f}'):
    if name == 'no-route':
        return '—'
    d = D[name]
    return f'{fmt.format(np.mean(d[key]))}±{fmt.format(np.std(d[key]))}'


# 행 정의: (지표, key, fmt)
METR = [
    ('Completes lap', None, None),
    ('Friction circle [%]', 'viol_ell', '{:.2f}'),
    ('Kinematic $a_y$ [%]', 'viol_ay', '{:.2f}'),
    ('Track departure [%]', 'viol_box', '{:.2f}'),
    ('Measured $a_y$ [%]', 'viol_aym', '{:.2f}'),
    ('Lap time [s]', 'laptime', '{:.1f}'),
    ('Lateral err. mean [m]', 'e1_mean', '{:.2f}'),
    ('Compute mean [ms]', 'comp_mean', '{:.2f}'),
    ('Compute max [ms]', 'comp_max', '{:.1f}'),
]
# 열: (그룹, 표시명, 데이터키)
COLS = [
    ('Input', 'no-route\n(speed only)', 'no-route'),
    ('Input', 'route-only\n(best)', 'route-only'),
    ('Input', '+v_ref', 'v_ref'),
    ('Input', '+frenet', 'frenet'),
    ('Head', 'GRU\n(=route-only)', 'route-only'),
    ('Head', 'linear', 'linear'),
]
COMPLETE = {'no-route': '✗ (~3%)', 'route-only': '✓', 'v_ref': '✓', 'frenet': '✓', 'linear': '✓'}

# 표 데이터
body = []
for lab, key, fmt in METR:
    row = [lab]
    for grp, disp, name in COLS:
        if key is None:
            row.append(COMPLETE[name])
        else:
            row.append(c(name, key, fmt))
    body.append(row)

fig, ax = plt.subplots(figsize=(15, 5.6)); ax.axis('off')
colhdr = ['Metric'] + [d for _, d, _ in COLS]
tb = ax.table(cellText=body, colLabels=colhdr, cellLoc='center', loc='center',
              colWidths=[0.20] + [0.133] * 6)
tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 2.0)
# 헤더 색: Input=파랑, Head=초록
hdr_c = ['0.82', '#dbe9fb', '#dbe9fb', '#dbe9fb', '#dbe9fb', '#dcf0dc', '#dcf0dc']
for j, cc in enumerate(hdr_c):
    tb[0, j].set_facecolor(cc); tb[0, j].set_text_props(weight='bold')
# no-route 열 회색, route-only(best)·GRU 강조
for i in range(1, len(body) + 1):
    tb[i, 1].set_facecolor('#f2f2f2')            # no-route
    tb[i, 2].set_facecolor('#fff6d8')            # route-only best 강조
    tb[i, 0].set_text_props(ha='left'); tb[i, 0].get_text().set_ha('left')
ax.set_title('Ablation — input representation (4) & control head (2)  [binding-corner oversample, 10-lap mean±std]',
             fontsize=13, fontweight='bold', pad=12)
ax.text(0.5, -0.02, 'no-route departs track within ~3% of lap (track departure 96.5%) → does not complete; other metrics N/A.',
        transform=ax.transAxes, ha='center', fontsize=9, style='italic')
fig.savefig(OUT, dpi=150, bbox_inches='tight')
print(f'저장 → {OUT}')
