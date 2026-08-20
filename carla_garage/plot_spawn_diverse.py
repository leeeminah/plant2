"""diverse 스폰 분포 미리보기 (전구역 + corner_bias + overspeed + offset + heading). CARLA 불필요.
   collect_frenet_ggv17_corner.generate_spawns 를 그대로 호출 = 실제 취득과 동일 분포."""
import os; os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np, pickle, io, contextlib
import matplotlib.pyplot as plt
import collect_frenet_ggv17_corner as C

N_WIDE, SEED, CORNER_BIAS, OVERSPEED, LAT_MAX = 300, 0, 0.5, (1.0, 1.3), 3.0

with contextlib.redirect_stdout(io.StringIO()):
    raceline, _ = C.AMG.load_raceline(C.RACELINE, v_max=70.0, smooth_vel=False)
rxy  = np.array([[wp['x'], wp['y']] for wp in raceline])
ryaw = np.array([wp['yaw'] for wp in raceline])
curv = np.abs(np.array([wp.get('curvature', 0.0) for wp in raceline]))
N = len(raceline)
bd = pickle.load(open(C.FROZEN_CONFIG['boundary_pkl'], 'rb'))
left, right = np.array(bd['left']), np.array(bd['right'])
base_idx = int(np.argmin(np.hypot(rxy[:, 0] - C.SPAWN_XY[0], rxy[:, 1] - C.SPAWN_XY[1])))

with contextlib.redirect_stdout(io.StringIO()):
    sc = C.generate_spawns(raceline, C.FROZEN_CONFIG, N_WIDE, base_idx,
                           half_width=1.0, safety=0.2, lat_max=LAT_MAX, pos_jitter=5, seed=SEED,
                           whole_track=True, corner_bias=CORNER_BIAS, overspeed=OVERSPEED)

lat_of = np.array([s['lateral_offset'] for s in sc])
yaw_of = np.array([s['yaw_offset'] for s in sc])
idxs   = np.array([s['start_idx'] for s in sc])
spd    = np.array([s.get('init_speed', 0.0) * 3.6 for s in sc])   # km/h
sx = rxy[idxs % N, 0] - lat_of * np.sin(ryaw[idxs % N])
sy = rxy[idxs % N, 1] + lat_of * np.cos(ryaw[idxs % N])
hd = ryaw[idxs % N] + yaw_of

fig, ax = plt.subplots(figsize=(14, 14))
ax.plot(left[:, 0], left[:, 1], 'k-', lw=0.6)
ax.plot(right[:, 0], right[:, 1], 'k-', lw=0.6, label='track wall')
ax.scatter(rxy[:, 0], rxy[:, 1], c=curv, s=4, cmap='Greys', alpha=0.6)   # raceline: 진할수록 고곡률(코너)
scp = ax.scatter(sx, sy, c=spd, s=34, cmap='plasma', alpha=0.85,
                 edgecolor='k', linewidth=0.2, label='diverse spawn n=%d' % len(sc))
ax.quiver(sx, sy, np.cos(hd), np.sin(hd), color='gray', scale=45, width=0.0018, alpha=0.5)
plt.colorbar(scp, label='init_speed (km/h) = overspeed', shrink=0.6)
ax.set_aspect('equal'); ax.legend(loc='best'); ax.grid(alpha=0.3)
ax.set_title('Diverse spawn preview | n=%d corner_bias=%.1f overspeed=%.1f-%.1fx lat+-%.0f yaw+-15deg'
             % (len(sc), CORNER_BIAS, OVERSPEED[0], OVERSPEED[1], LAT_MAX))
plt.savefig('results/spawn_diverse_preview.png', dpi=100, bbox_inches='tight')

# 통계
thr = np.percentile(curv, 70)
hi = set(np.where(curv >= thr)[0])
near = sum(1 for i in idxs if any((i + d) % N in hi for d in range(-10, 11)))
print('생성 스폰: %d (요청 %d)' % (len(sc), N_WIDE))
print('init_speed: %.0f~%.0f km/h (평균 %.0f)' % (spd.min(), spd.max(), spd.mean()))
print('고곡률(상위30%%) 코너 부근 스폰: %d/%d (%.0f%%)  [uniform이면 ~48%%]' % (near, len(sc), 100 * near / len(sc)))
print('lateral offset: %+.1f~%+.1f m | heading pert: +-%.0f deg'
      % (lat_of.min(), lat_of.max(), np.rad2deg(np.abs(yaw_of).max())))
print('저장 -> results/spawn_diverse_preview.png')
