"""연산시간 분포 (paper_eval 마지막 행 스타일). (기존 파일 무수정)
   사용: python viz_compute_time.py <log.json> <out.png> [title]"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

log = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else 'compute_time.png'
title = sys.argv[3] if len(sys.argv) > 3 else 'BC student ep14'
DT, DEADLINE = 0.1, 100.0

d = json.load(open(log))
r = d if isinstance(d, list) else d.get('log', d)
k = next((c for c in ['infer_ms', 'calc_time_ms', 'solve_ms', 'mpc_time_ms'] if r[0].get(c) is not None), None)
c = np.array([x.get(k, np.nan) for x in r], float)
c = c[1:]   # frame0 = CUDA/모델 warmup 스파이크 제외
t = np.arange(len(c)) * DT

mean = np.nanmean(c)
p99 = np.nanpercentile(c, 99)
mx = np.nanmax(c)
miss = int(np.nansum(c > DEADLINE))

fig, ax = plt.subplots(figsize=(13, 3.4))
ax.plot(t, c, color='tab:blue', lw=0.8)
ax.axhline(DEADLINE, ls='--', color='k', lw=1.2, label=f'deadline {DEADLINE:.0f}ms')
ax.axhline(mean, ls=':', color='green', lw=1.4, label=f'mean {mean:.1f}ms')
ax.set_yscale('log')
ax.set_xlabel('Time (sec)')
ax.set_ylabel('Inference time (ms, log)')
ax.set_title(f'Time-Computation time plot — {title}')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, which='both', alpha=0.25)
fig.tight_layout()
fig.savefig(out, dpi=130, bbox_inches='tight')
print(f'저장 → {out}')
print(f'  mean {mean:.2f} | median {np.nanmedian(c):.2f} | p99 {p99:.2f} | max {mx:.1f}ms | >100ms {miss}프레임')
