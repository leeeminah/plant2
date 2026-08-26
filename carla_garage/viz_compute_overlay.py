"""student vs expert 연산시간 오버레이 (같은 그래프). (기존 파일 무수정)
   사용: python viz_compute_overlay.py"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DT, DEADLINE = 0.1, 100.0
STU = '/workspace/plant2/PlanT/results_dagger2_routeonly/ep14_10lap_fast.json'
EXP = '/workspace/plant2/carla_garage/results/mpc_timing_log_ellipse_10lap.json'
OUT = '/workspace/plant2/PlanT/results/compute_overlay_10lap_ep14_vs_nmpc.png'


def series(path, field_order):
    d = json.load(open(path))
    r = d if isinstance(d, list) else d.get('log', d)
    k = next((c for c in field_order if r[0].get(c) is not None), None)
    c = np.array([x.get(k, np.nan) for x in r], float)[1:]   # frame0 warmup 제외
    return np.arange(len(c)) * DT, c


ts, cs = series(STU, ['infer_ms'])                    # student = BERT forward
te, ce = series(EXP, ['calc_time_ms', 'solve_ms'])    # expert = NMPC solve(total)

fig, ax = plt.subplots(figsize=(13, 3.8))
ax.plot(te, ce, color='tab:red', lw=0.8, alpha=0.85,
        label=f'NMPC expert  (mean {np.nanmean(ce):.1f}, max {np.nanmax(ce):.0f}ms)')
ax.plot(ts, cs, color='tab:blue', lw=0.8, alpha=0.9,
        label=f'BC student  (mean {np.nanmean(cs):.1f}, max {np.nanmax(cs):.0f}ms)')
ax.axhline(DEADLINE, ls='--', color='k', lw=1.2, label=f'deadline {DEADLINE:.0f}ms')
ax.set_yscale('log')
ax.set_xlabel('Time (sec)')
ax.set_ylabel('Computation time (ms, log)')
ax.set_title('Computation time — BC student vs NMPC expert')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, which='both', alpha=0.25)
fig.tight_layout()
fig.savefig(OUT, dpi=130, bbox_inches='tight')
print(f'저장 → {OUT}')
print(f'  student: mean {np.nanmean(cs):.2f} p99 {np.nanpercentile(cs,99):.1f} max {np.nanmax(cs):.1f} | >100ms {int(np.sum(cs>100))}')
print(f'  expert : mean {np.nanmean(ce):.2f} p99 {np.nanpercentile(ce,99):.1f} max {np.nanmax(ce):.1f} | >100ms {int(np.sum(ce>100))}')
