"""데이터셋 coverage 확장 (AFTER 단독) — 트랙 BEV + 하단 s방향 막대 띠. (기존 파일 무수정)
   - AFTER oversample(6코너 MULT2) 밀도만 표시
   - 코너 C×배 라벨 제거
   - 하단: s(0→트랙끝) 방향 밀도 막대 띠 (coverage 확장 시각화)"""
import pickle, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

BASE = '/workspace/plant2/carla_garage'
CACHE = '/tmp/claude-0/-workspace/d685c06a-40d1-4726-ac30-ed3bc3d61ddd/scratchpad'
MULT = 2
RANGES = [(186, 482), (1199, 1299), (1649, 1749), (1879, 1979), (2311, 2411), (2529, 2757)]

bd = pickle.load(open(f'{BASE}/routes/track01_boundary_only.pkl', 'rb'))
left, right = np.array(bd['left']), np.array(bd['right'])
rl = pickle.load(open(f'{BASE}/routes/track01_centerline_mincurv_0814.pkl', 'rb'))['raceline']
rxy = np.array([[w['x'], w['y']] for w in rl])
rs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])
TRK = rs[-1]

s_all = np.concatenate([np.load(f'{CACHE}/s_div.npy'), np.load(f'{CACHE}/s_dag.npy')])
w = np.ones(len(s_all))
in_t = np.zeros(len(s_all), bool)
for lo, hi in RANGES:
    in_t |= (s_all >= lo) & (s_all <= hi)
w[in_t] = MULT

BW = 12.0
bins = np.arange(0, TRK + BW, BW)
ca, _ = np.histogram(s_all, bins=bins, weights=w)
dens = (ca / BW) / (ca.sum() / TRK)          # 1.0=균일
bc = 0.5 * (bins[:-1] + bins[1:])
VMAX = 2.6
cmap = plt.cm.turbo
norm = plt.Normalize(0, VMAX)

fig = plt.figure(figsize=(11, 13))
gs = fig.add_gridspec(2, 1, height_ratios=[10, 1.1], hspace=0.12)
ax = fig.add_subplot(gs[0])
axb = fig.add_subplot(gs[1])

# ── 트랙 BEV (밀도 컬러) ──
ax.fill(np.concatenate([left[:, 0], right[::-1, 0]]),
        np.concatenate([left[:, 1], right[::-1, 1]]), color='0.92', zorder=0)
ax.plot(left[:, 0], left[:, 1], color='0.6', lw=0.8, zorder=1)
ax.plot(right[:, 0], right[:, 1], color='0.6', lw=0.8, zorder=1)
idx = np.clip(np.digitize(rs, bins) - 1, 0, len(dens) - 1)
d_rl = dens[idx]
pts = rxy.reshape(-1, 1, 2)
segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
lc = LineCollection(segs, cmap=cmap, norm=norm, zorder=2)
lc.set_array(d_rl[:-1]); lc.set_linewidth(6)
ax.add_collection(lc)
ax.set_aspect('equal'); ax.axis('off')
# 트랙 경계로 여백 최소화
mx = np.concatenate([left[:, 0], right[:, 0]]); my = np.concatenate([left[:, 1], right[:, 1]])
padx = 0.04 * (mx.max() - mx.min()); pady = 0.04 * (my.max() - my.min())
ax.set_xlim(mx.min() - padx, mx.max() + padx); ax.set_ylim(my.min() - pady, my.max() + pady)
ax.invert_xaxis()   # 좌우반전

# ── 하단 막대 띠 (s 방향 밀도) ──
strip = np.tile(dens, (2, 1))
axb.imshow(strip, aspect='auto', cmap=cmap, norm=norm,
           extent=[0, TRK, 0, 1], origin='lower')
axb.set_yticks([])
axb.set_xlabel('track distance  s  [m]', fontsize=11)
# 확장 코너 구간 = 막대 띠 위에 검은 외곽선 박스로 표시 (×배 텍스트 없음)
for lo, hi in RANGES:
    axb.add_patch(plt.Rectangle((lo, 0), hi - lo, 1, fill=False, edgecolor='k',
                                lw=2.0, zorder=5))
axb.set_ylim(0, 1)
axb.text(0.0, 1.35, 'coverage strip along track  (boxed = oversampled corners)',
         transform=axb.transAxes, fontsize=10, va='bottom')

# 컬러바
cb = fig.colorbar(lc, ax=[ax, axb], shrink=0.5, pad=0.02, location='right')
cb.set_label('relative data density  (1.0 = uniform)', fontsize=11)

fig.suptitle('Dataset coverage expansion',
             fontsize=16, fontweight='bold', y=0.95)
out = f'{BASE}/results/coverage_expansion_after.png'
fig.savefig(out, dpi=140, bbox_inches='tight')
print('저장:', out)
