"""6코너 차량 footprint 비교 — NMPC expert vs BC student. (기존 파일 무수정)
   각 코너 확대: 차선경계 + raceline + expert(빨강)/student(파랑) 차량 사각형.
   box 이탈(학생 우세 약점) 코너별 시각화."""
import json, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly

BASE = '/workspace/plant2/carla_garage'
HL, HW, WIN = 2.4, 1.0, 32.0          # 차 half-length/width(4.8×2.0), 코너 확대 반경
SPACING = 10.0                        # footprint 배치 거리간격(m). 클수록 듬성듬성
EXP_RAW = f'{BASE}/results/mpc_timing_log_ellipse_10lap.json'
STU_RAW = '/workspace/plant2/PlanT/results_dagger2_routeonly/ep14_rep1.json'
BOUND = f'{BASE}/routes/track01_boundary_only.pkl'
RACE = f'{BASE}/routes/track01_centerline_mincurv_0814.pkl'
OUT = f'{BASE}/results/footprint_compare_6corners.png'
apex = np.load('/tmp/claude-0/-workspace/d685c06a-40d1-4726-ac30-ed3bc3d61ddd/scratchpad/apex.npy')

bd = pickle.load(open(BOUND, 'rb')); left, right = np.array(bd['left']), np.array(bd['right'])
bpts = np.vstack([left, right])
rl = pickle.load(open(RACE, 'rb'))['raceline']; rxy = np.array([[w['x'], w['y']] for w in rl])
rs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])
from scipy.spatial import cKDTree
_rtree = cKDTree(rxy)


def path_s(xy):
    """각 궤적점 → 최근접 raceline 호길이 s."""
    return rs[_rtree.query(xy)[1]]


def traj(path, lap0=False):
    d = json.load(open(path)); r = d if isinstance(d, list) else d.get('log', d)
    if lap0:
        r = [x for x in r if x.get('lap', 0) == 0]
    xy = np.array([[x.get('x', np.nan), x.get('y', np.nan)] for x in r])
    return xy


E, S = traj(EXP_RAW, lap0=True), traj(STU_RAW)


def footprints(xy, cx, cy, s_marks):
    """apex 근처 궤적 선 + '공통 s_marks'에 앵커된 박스 + 최소 clearance.
       s_marks(공통 호길이 격자)에 두 차 모두 박스를 찍어 세로위치 정렬."""
    m = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < WIN
    idx = np.where(m)[0]
    line = xy[idx]
    sp = path_s(xy)                    # 각 프레임 s
    corners = np.array([[HL, HW], [HL, -HW], [-HL, -HW], [-HL, HW]])

    def rect_at(i):
        a = np.arctan2(xy[i + 1, 1] - xy[i - 1, 1], xy[i + 1, 0] - xy[i - 1, 0])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return (R @ corners.T).T + xy[i]

    # 최소 clearance: 창 안 모든 프레임
    mind = np.inf
    for i in idx:
        if 1 <= i < len(xy) - 1:
            w = rect_at(i)
            mind = min(mind, min(np.min(np.hypot(bpts[:, 0] - p[0], bpts[:, 1] - p[1])) for p in w))
    # 박스: 각 s_mark에 가장 가까운 (창 안) 프레임
    rects = []
    win_idx = [i for i in idx if 1 <= i < len(xy) - 1]
    for sm in s_marks:
        cand = min(win_idx, key=lambda i: abs(sp[i] - sm), default=None)
        if cand is not None and abs(sp[cand] - sm) < SPACING:
            rects.append(rect_at(cand))
    return line, rects, mind


fig, axes = plt.subplots(2, 3, figsize=(18, 11))
for k, (ax, ai) in enumerate(zip(axes.flat, apex)):
    cx, cy = rxy[ai]
    win = 1.4 * WIN
    sel = lambda P: P[(np.abs(P[:, 0] - cx) < win) & (np.abs(P[:, 1] - cy) < win)]
    ax.plot(*sel(left).T, 'k--', lw=1.2); ax.plot(*sel(right).T, 'k--', lw=1.2, label='Lane boundary')
    ax.plot(*sel(rxy).T, color='0.6', lw=1.0, label='Raceline')
    apex_s = rs[ai]
    s_marks = np.arange(apex_s - WIN, apex_s + WIN + 1e-6, SPACING)   # 공통 앵커 격자
    for D, col, name in [(E, 'tab:red', 'NMPC expert'), (S, 'tab:blue', 'BC student')]:
        line, rects, mind = footprints(D, cx, cy, s_marks)
        ax.plot(line[:, 0], line[:, 1], color=col, lw=0.8, alpha=0.9,
                label=f'{name} (min clr {mind:.2f}m)')
        for w in rects:
            ax.add_patch(MplPoly(w, closed=True, fill=False, edgecolor=col, lw=1.1, alpha=0.7))
    ax.set_xlim(cx - win, cx + win); ax.set_ylim(cy - win, cy + win)
    ax.set_aspect('equal'); ax.set_title(f'Turn {k+1}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='best'); ax.grid(alpha=0.2)
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
fig.suptitle('BEV footprint — NMPC expert vs BC student at 6 corners (vehicle 4.8×2.0 m)',
             fontsize=15, fontweight='bold', y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.98])
fig.savefig(OUT, dpi=125, bbox_inches='tight')
print(f'저장 → {OUT}')
