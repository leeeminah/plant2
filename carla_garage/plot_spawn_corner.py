"""corner 수집 스폰 분포 미리보기 (기존출발 cluster + 전구간 wide). CARLA 불필요."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np, pickle
import matplotlib.pyplot as plt
import collect_frenet_ggv17_corner as C
from mpc_collect_multi_scenario_track import ScenarioGenerator

N_START, N_WIDE, SEED = 100, 200, 0

raceline, _ = C.AMG.load_raceline(C.RACELINE)
rxy  = np.array([[wp['x'], wp['y']] for wp in raceline])
ryaw = np.array([wp['yaw'] for wp in raceline])
N = len(raceline)

bd = pickle.load(open(C.FROZEN_CONFIG['boundary_pkl'], 'rb'))
left, right = np.array(bd['left']), np.array(bd['right'])
base_idx = int(np.argmin(np.hypot(rxy[:, 0] - C.SPAWN_XY[0], rxy[:, 1] - C.SPAWN_XY[1])))

sc_start = ScenarioGenerator(raceline).generate_scenarios(num_scenarios=N_START, base_start_idx=base_idx)
sc_wide  = C.generate_spawns(raceline, C.FROZEN_CONFIG, N_WIDE, base_idx,
                             half_width=1.0, safety=0.2, lat_max=3.0, pos_jitter=5, seed=SEED)

def sxy(sc):
    i = sc['start_idx'] % N
    lat = sc['lateral_offset']
    return rxy[i, 0] - lat*np.sin(ryaw[i]), rxy[i, 1] + lat*np.cos(ryaw[i])   # +lat=좌법선

sxy_start = np.array([sxy(s) for s in sc_start])
sxy_wide  = np.array([sxy(s) for s in sc_wide])

fig, ax = plt.subplots(figsize=(13, 13))
ax.plot(left[:, 0], left[:, 1], 'k-', lw=0.7)
ax.plot(right[:, 0], right[:, 1], 'k-', lw=0.7, label='track wall')
ax.plot(rxy[:, 0], rxy[:, 1], 'g--', lw=0.8, alpha=0.5, label='raceline')
ax.scatter(sxy_wide[:, 0], sxy_wide[:, 1], c='royalblue', s=22, alpha=0.6, label=f'jeon-guyeok(wide) {len(sxy_wide)}')
ax.scatter(sxy_start[:, 0], sxy_start[:, 1], c='red', s=30, alpha=0.85, label=f'gijon-chulbal(cluster) {len(sxy_start)}')
ax.scatter([C.SPAWN_XY[0]], [C.SPAWN_XY[1]], c='orange', s=250, marker='*', edgecolor='k', zorder=5, label='SPAWN_XY(start)')
ax.set_aspect('equal'); ax.legend(loc='best'); ax.grid(alpha=0.3)
ax.set_title(f'Spawn mix: cluster {N_START} (red) + wide {N_WIDE} (blue) = {N_START+N_WIDE}')
plt.savefig('results/spawn_corner_preview.png', dpi=100, bbox_inches='tight')
print(f'cluster {len(sxy_start)} + wide {len(sxy_wide)} = {len(sxy_start)+len(sxy_wide)}')
print('저장 → results/spawn_corner_preview.png')
