"""DAgger targeted 스폰 미리보기: 각 위반구간의 spawn 위치(offset/heading) + save_s 구간 + 위반코너.
   collect_frenet_ggv17_corner.generate_spawns 를 --dagger 모드와 동일하게 호출. CARLA 불필요."""
import os; os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np, pickle, io, contextlib, json
import matplotlib.pyplot as plt
import collect_frenet_ggv17_corner as C

N_PER = 40

with contextlib.redirect_stdout(io.StringIO()):
    raceline, _ = C.AMG.load_raceline(C.RACELINE, v_max=70.0, smooth_vel=False)
rxy  = np.array([[wp['x'], wp['y']] for wp in raceline])
ryaw = np.array([wp['yaw'] for wp in raceline])
N = len(raceline)
cum_s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])
def s2idx(s): return int(np.argmin(np.abs(cum_s - s)))

bd = pickle.load(open(C.FROZEN_CONFIG['boundary_pkl'], 'rb'))
left, right = np.array(bd['left']), np.array(bd['right'])
regions = json.load(open('results/violation_regions.json'))['regions']

fig, ax = plt.subplots(figsize=(15, 15))
ax.plot(left[:, 0], left[:, 1], 'k-', lw=0.6)
ax.plot(right[:, 0], right[:, 1], 'k-', lw=0.6, label='track wall')
ax.plot(rxy[:, 0], rxy[:, 1], color='0.6', lw=0.6, alpha=0.6, label='raceline')

colors = plt.cm.tab10(np.linspace(0, 1, 10))
tot = 0
for reg in regions:
    rid = reg['id']; col = colors[rid % 10]
    vlo, vhi = s2idx(reg['viol_s'][0]), s2idx(reg['viol_s'][1])
    slo, shi = s2idx(reg['save_s'][0]), s2idx(reg['save_s'][1])
    # save 구간 (굵은 색선) + 위반코너 (빨강 위)
    ax.plot(rxy[slo:shi + 1, 0], rxy[slo:shi + 1, 1], color=col, lw=6, alpha=0.35, solid_capstyle='round')
    ax.plot(rxy[vlo:vhi + 1, 0], rxy[vlo:vhi + 1, 1], color='red', lw=3, alpha=0.9)
    # 스폰 (--dagger와 동일 호출)
    with contextlib.redirect_stdout(io.StringIO()):
        scs = C.generate_spawns(raceline, C.FROZEN_CONFIG, N_PER, int(reg['spawn_idx']),
                                half_width=1.0, safety=0.2, lat_max=3.0, pos_jitter=5,
                                seed=rid, whole_track=False)
    tot += len(scs)
    idxs = np.array([s['start_idx'] for s in scs])
    lat  = np.array([s['lateral_offset'] for s in scs])
    yaw  = np.array([s['yaw_offset'] for s in scs])
    sx = rxy[idxs % N, 0] - lat * np.sin(ryaw[idxs % N])
    sy = rxy[idxs % N, 1] + lat * np.cos(ryaw[idxs % N])
    hd = ryaw[idxs % N] + yaw
    ax.scatter(sx, sy, c=[col], s=16, alpha=0.75, edgecolor='k', linewidth=0.2, zorder=4)
    ax.quiver(sx, sy, np.cos(hd), np.sin(hd), color=col, scale=45, width=0.0018, alpha=0.5, zorder=3)
    # spawn 중심 별 + 라벨
    sc_i = int(reg['spawn_idx']) % N
    ax.scatter([rxy[sc_i, 0]], [rxy[sc_i, 1]], marker='*', s=180, c=[col], edgecolor='k', zorder=6)
    ax.annotate(f"#{rid} ({reg['n_viol']} viol)\nspawn→save", (rxy[sc_i, 0], rxy[sc_i, 1]),
                fontsize=9, color=col, weight='bold', xytext=(8, 8), textcoords='offset points')

ax.set_aspect('equal'); ax.legend(loc='best', fontsize=10); ax.grid(alpha=0.3)
ax.set_title(f'DAgger targeted spawns: {len(regions)}개 위반구간 × {N_PER}스폰 = {tot} route\n'
             f'★=spawn중심(위반 200m前) · dots=스폰(offset/heading) · 굵은색=save_s(저장) · 빨강=위반코너',
             fontsize=12)
plt.savefig('results/dagger_spawns_preview.png', dpi=100, bbox_inches='tight')
print(f'생성 스폰 총 {tot}개 ({len(regions)}구간 × {N_PER})')
print('저장 → results/dagger_spawns_preview.png')
