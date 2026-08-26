"""oversample 전/후 학습데이터 비중을 raceline에 색상으로. (기존 파일 무수정)
   좌: 현재 (diverse+dagger)  우: 6 binding 코너 MULT3 oversample 후
   색 = 상대밀도 (1.0=균일, 3.0=균일의 3배). 캐시된 s분포 사용."""
import pickle, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

BASE = '/workspace/plant2/carla_garage'
CACHE = '/tmp/claude-0/-workspace/d685c06a-40d1-4726-ac30-ed3bc3d61ddd/scratchpad'
MULT = 2
# oversample 대상 = binding 6코너 (진입-정점-탈출)
RANGES = [(186, 482), (1199, 1299), (1649, 1749), (1879, 1979), (2311, 2411), (2529, 2757)]

bd = pickle.load(open(f'{BASE}/routes/track01_boundary_only.pkl', 'rb'))
left, right = np.array(bd['left']), np.array(bd['right'])
rl = pickle.load(open(f'{BASE}/routes/track01_centerline_mincurv_0814.pkl', 'rb'))['raceline']
rxy = np.array([[w['x'], w['y']] for w in rl])
rs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])
TRK = rs[-1]

# 캐시된 학습샘플 s (diverse + dagger)
s_all = np.concatenate([np.load(f'{CACHE}/s_div.npy'), np.load(f'{CACHE}/s_dag.npy')])

# 각 샘플 가중치: 6코너 안이면 MULT, 아니면 1
w_after = np.ones(len(s_all))
in_t = np.zeros(len(s_all), bool)
for lo, hi in RANGES:
    in_t |= (s_all >= lo) & (s_all <= hi)
w_after[in_t] = MULT

# 상대밀도 프로파일: bin별 (가중)카운트 → 균일대비
BW = 12.0
bins = np.arange(0, TRK + BW, BW)
cb, _ = np.histogram(s_all, bins=bins)                       # before
ca, _ = np.histogram(s_all, bins=bins, weights=w_after)      # after
def rel(counts):
    dens = counts / BW
    return dens / (counts.sum() / TRK)                       # 1.0=균일
rb, ra = rel(cb), rel(ca)
bc = 0.5 * (bins[:-1] + bins[1:])
# raceline 각 점 → bin 상대밀도
def rl_dens(r):
    idx = np.clip(np.digitize(rs, bins) - 1, 0, len(r) - 1)
    return r[idx]
db, da = rl_dens(rb), rl_dens(ra)

VMAX = 3.2
fig, axes = plt.subplots(1, 2, figsize=(17, 12))
for ax, dens, ttl in [(axes[0], db, f'BEFORE  (diverse+dagger, {len(s_all):,} frames)'),
                      (axes[1], da, f'AFTER oversample  (6 corners x{MULT})')]:
    ax.fill(np.concatenate([left[:, 0], right[::-1, 0]]),
            np.concatenate([left[:, 1], right[::-1, 1]]), color='0.92', zorder=0)
    ax.plot(left[:, 0], left[:, 1], color='0.6', lw=0.8, zorder=1)
    ax.plot(right[:, 0], right[:, 1], color='0.6', lw=0.8, zorder=1)
    pts = rxy.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap='turbo', norm=plt.Normalize(0, VMAX), zorder=2)
    lc.set_array(dens[:-1]); lc.set_linewidth(5)
    ax.add_collection(lc)
    # 6코너 s라벨
    for k, (lo, hi) in enumerate(RANGES):
        m = (rs >= lo) & (rs <= hi)
        mid = rxy[m][m.sum() // 2]
        pk = dens[m].max()
        ax.annotate(f'C{k+1}\n{pk:.1f}x', mid, fontsize=9, fontweight='bold',
                    color='white', ha='center', va='center', zorder=5,
                    bbox=dict(boxstyle='round,pad=0.25', fc='black', ec='none', alpha=0.6))
    ax.plot(rxy[0, 0], rxy[0, 1], 'k^', ms=10, zorder=6)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(ttl, fontsize=13, fontweight='bold')

cb_ax = fig.add_axes([0.42, 0.06, 0.18, 0.02])
sm = plt.cm.ScalarMappable(cmap='turbo', norm=plt.Normalize(0, VMAX))
cbar = fig.colorbar(sm, cax=cb_ax, orientation='horizontal')
cbar.set_label('relative data density  (1.0 = uniform, 3.0 = 3x over-represented)', fontsize=10)
share_b = 100 * in_t.sum() / len(s_all)
share_a = 100 * (in_t.sum() * MULT) / w_after.sum()
fig.suptitle(f'Training-data share along raceline: oversample effect  '
             f'(6 binding corners {share_b:.1f}% -> {share_a:.1f}%, MULT={MULT})',
             fontsize=15, fontweight='bold', y=0.97)
out = f'{BASE}/results/oversample_density_bev.png'
fig.savefig(out, dpi=135, bbox_inches='tight')
# 요약 출력
tb = 100 * cb[np.digitize(bc, [r for rng in RANGES for r in rng]) % 2 == 1].sum() / cb.sum()
share_b = 100 * in_t.sum() / len(s_all)
share_a = 100 * (in_t.sum() * MULT) / w_after.sum()
print(f'6코너 비중: BEFORE {share_b:.1f}%  ->  AFTER {share_a:.1f}%  (전체 {len(s_all):,} -> {int(w_after.sum()):,} 유효프레임)')
print('저장:', out)
