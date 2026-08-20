#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_ggv_from_data.py  —  측정 데이터로 GGV / ax_max_machines 조립 (A2)
================================================================================
입력(두 폴더에서):
  · ay_max(v):  ../a1_ay_max/out/funnel_v*.npz   (delta_funnel 정속 조향계단)
  · ax_machines(v): out/accel.npz                (풀스로틀)
  · ax_max(제동 종그립): out/brake.npz            (풀브레이크)

TUM raceline planner 포맷:
  ggv_amg.csv:              v_mps, ax_max_mps2, ay_max_mps2
  ax_max_machines_amg.csv:  v_mps, ax_max_machines_mps2

margin(기본 0.9)로 살짝 보수적으로 깎아 NMPC feasible 여백 확보.
================================================================================
"""
import os, glob, argparse
import numpy as np

GRAVITY = 9.81
HERE = os.path.dirname(os.path.abspath(__file__))
DF_COLS = ['speed', 'v_x', 'v_y', 'r', 'a_x', 'a_y', 'a_y_kin', 'a_y_pred', 'beta',
           'delta', 'steer_cmd', 'throttle', 'brake', 'x', 'y',
           'v_target', 'stage', 'settled']   # delta_funnel LOG_KEYS


def _bin_median(x, y, xbin=2.0):
    if len(x) < 3:
        return np.array([]), np.array([])
    bins = np.arange(0, x.max() + xbin, xbin)
    idx = np.digitize(x, bins)
    xs, ys = [], []
    for b in np.unique(idx):
        m = idx == b
        if np.sum(m) < 3:
            continue
        xs.append(np.median(x[m])); ys.append(np.median(y[m]))
    return np.array(xs), np.array(ys)


def ay_max_from_funnel(dfdir):
    """delta_funnel per-speed npz → (v_mps, ay_max) 포인트.
    스핀 스파이크만 배제(v·r 발산 = |ay_kin|이 |ay_meas|보다 크게 튐).
    ※ β 필터 금지: 저속 타이트원은 기하학적 β가 커서 스핀으로 오인됨."""
    pts = []
    for f in sorted(glob.glob(os.path.join(dfdir, 'funnel_v*.npz'))):
        z = np.load(f)
        settled = z['settled'] > 0.5
        ay = np.abs(z['a_y']); ayk = np.abs(z['a_y_kin']); v = z['speed']
        nonspike = ayk < 1.3 * ay + 3.0   # 스핀 시 요레이트 발산 스파이크 배제
        m = settled & nonspike & (v > 3.0)
        if np.sum(m) < 5:
            continue
        v_ms = float(np.median(v[m]))
        ay_ceiling = float(np.percentile(ay[m], 97))   # robust 천장(측정 a_y)
        pts.append((v_ms, ay_ceiling))
        print(f"  ay_max: v={v_ms*3.6:5.1f}km/h → {ay_ceiling:5.2f} m/s² "
              f"({ay_ceiling/GRAVITY:.2f}g)  [n={np.sum(m)}]")
    return np.array(sorted(pts)) if pts else np.empty((0, 2))


def _load_gg(path):
    z = np.load(path); d = z['data']; cols = [str(c) for c in z['cols']]
    return {c: d[:, i] for i, c in enumerate(cols)}, z


def ax_machines_from_accel(ggdir):
    """accel.npz 풀스로틀 → ax_machines(v). 상단 포락선(기어변속 딥 제거)
    + 런치 플래토(저속 트랙션 한계) + 단조 비증가로 스무딩. v=0은 peak로."""
    d, _ = _load_gg(os.path.join(ggdir, 'accel.npz'))
    m = (d['throttle'] > 0.9) & (d['speed'] > 1.5) & (d['a_x'] > -1.0)
    v = d['speed'][m]; ax = d['a_x'][m]
    bins = np.arange(0, v.max() + 2, 2.0); idx = np.digitize(v, bins)
    vs, env = [], []
    for b in np.unique(idx):
        mm = idx == b
        if np.sum(mm) < 3:
            continue
        vs.append(float(np.median(v[mm])))
        env.append(float(np.percentile(ax[mm], 85)))   # 달성 가능 포락선
    vs = np.array(vs); env = np.array(env)
    if len(env) < 2:
        return vs, env
    ip = int(np.argmax(env)); env[:ip + 1] = env[ip]   # 런치~peak 플래토
    env = np.minimum.accumulate(env)                   # 이후 단조 비증가
    vs = np.concatenate([[0.0], vs]); env = np.concatenate([[env[0]], env])
    print(f"  ax_machines: launch peak={env[0]:.2f}, v_max값={env[-1]:.2f} m/s²")
    return vs, env


def ax_brake_grip(ggdir):
    """brake.npz 풀브레이크 → 종그립 = 제동 |a_x| 로버스트 최대."""
    d, _ = _load_gg(os.path.join(ggdir, 'brake.npz'))
    m = (d['brake'] > 0.5) & (d['speed'] > 3.0)
    ax = np.abs(d['a_x'][m])
    grip = float(np.percentile(ax, 90))
    print(f"  ax_max(제동 종그립) = {grip:.2f} m/s² ({grip/GRAVITY:.2f}g)  [n={np.sum(m)}]")
    return grip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dfdir', default=os.path.join(HERE, '..', 'a1_ay_max', 'out'))
    ap.add_argument('--ggdir', default=os.path.join(HERE, 'out'))
    ap.add_argument('--outdir', default=os.path.join(HERE, 'out'))
    ap.add_argument('--margin', type=float, default=0.9)
    ap.add_argument('--ay_target', type=float, default=None,
                    help='ay_max 열을 이 값으로 고정 (NMPC 깔때기와 정합용, 예: 20.6). '
                         '미지정 시 측정그립×margin')
    ap.add_argument('--v_max', type=float, default=53.0, help='m/s (ggv 상한)')
    ap.add_argument('--veh', default='amg')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("① ay_max(v) [delta_funnel]:")
    ay_pts = ay_max_from_funnel(args.dfdir)
    print("② ax_machines(v) [accel]:")
    vs_a, ax_a = ax_machines_from_accel(args.ggdir)
    print("③ ax_max 종그립 [brake]:")
    ax_grip = ax_brake_grip(args.ggdir)
    if len(ay_pts) < 2 or len(vs_a) < 2:
        print("❌ 데이터 부족"); return

    # ggv 속도 그리드 (m/s). 마지막에 v_max 포함 — 안 그러면 planner가
    # ggv 최대 < ini v_max 라 v_max를 (ggv최대*0.95)로 깎아버림.
    vgrid = np.arange(0, args.v_max, 4.0)
    if vgrid[-1] < args.v_max - 1e-6:
        vgrid = np.append(vgrid, args.v_max)
    m = args.margin

    # ay_max(v): 다운포스 없음 → 속도 무관 flat. 측정점 중앙값을 상수로 사용.
    ay_const = float(np.median(ay_pts[:, 1]))
    print(f"  → ay_max 측정 중앙값 = {ay_const:.2f} m/s² ({ay_const/GRAVITY:.2f}g), "
          f"범위 {ay_pts[:,1].min():.1f}~{ay_pts[:,1].max():.1f} (flat 확인)")
    if args.ay_target is not None:
        ay_val = float(args.ay_target)   # NMPC 깔때기와 정합 (margin 무시)
        print(f"  → ay_max 열을 --ay_target={ay_val} 로 고정 (NMPC δ깔때기 정합)")
    else:
        ay_val = ay_const * m
    ay_max = np.full_like(vgrid, ay_val)
    # ax_max(제동 종그립): 거의 상수 → 스칼라
    ax_max = np.full_like(vgrid, ax_grip * m)
    # ax_max_machines: accel 곡선 보간(밖은 끝값)
    ax_mach = np.interp(vgrid, vs_a, ax_a, left=ax_a[0], right=ax_a[-1]) * m

    ggv_path = os.path.join(args.outdir, f'ggv_{args.veh}.csv')
    mach_path = os.path.join(args.outdir, f'ax_max_machines_{args.veh}.csv')
    # 헤더는 '#' 주석으로 — planner의 np.loadtxt(comments="#")가 스킵하도록
    with open(ggv_path, 'w') as f:
        f.write("# v_mps,ax_max_mps2,ay_max_mps2\n")
        for i, v in enumerate(vgrid):
            f.write(f"{v:.1f},{ax_max[i]:.2f},{ay_max[i]:.2f}\n")
    with open(mach_path, 'w') as f:
        f.write("# v_mps,ax_max_machines_mps2\n")
        for i, v in enumerate(vgrid):
            f.write(f"{v:.1f},{ax_mach[i]:.2f}\n")
    print(f"\n✅ {ggv_path}")
    print(f"✅ {mach_path}")
    print(f"   margin={m}, v_max={args.v_max}m/s")

    # 다이어그램
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, a = plt.subplots(1, 2, figsize=(14, 5.5))
        a[0].plot(vgrid*3.6, ax_max, 'r-o', ms=3, label='ax_max (braking grip)')
        a[0].plot(vgrid*3.6, ay_max, 'b-o', ms=3, label='ay_max (lateral grip)')
        a[0].plot(vgrid*3.6, ax_mach, 'g-o', ms=3, label='ax_max_machines (drive)')
        a[0].scatter(ay_pts[:, 0]*3.6, ay_pts[:, 1]*m, c='b', s=60, marker='x',
                     zorder=5, label='ay measured x margin')
        a[0].set_xlabel('speed (km/h)'); a[0].set_ylabel('accel limit (m/s²)')
        a[0].set_title(f'GGV ({args.veh}, margin={m}) - measured in CARLA')
        a[0].legend(); a[0].grid(alpha=.3)
        a[0].set_ylim(0, None)
        th = np.linspace(0, 2*np.pi, 200)
        for vi in [8, 22, 40]:
            j = int(np.argmin(np.abs(vgrid - vi)))
            a[1].plot(ay_max[j]*np.cos(th), ax_max[j]*np.sin(th),
                      label=f'{vgrid[j]*3.6:.0f}km/h')
        a[1].set_xlabel('a_y (m/s²)'); a[1].set_ylabel('a_x (m/s²)')
        a[1].set_title('friction ellipse per speed'); a[1].legend()
        a[1].axis('equal'); a[1].grid(alpha=.3)
        fig.tight_layout()
        out = os.path.join(args.outdir, 'ggv_diagram.png')
        fig.savefig(out, dpi=120); plt.close(fig)
        print(f"✅ 그림 → {out}")
    except Exception as e:
        print(f"⚠️ 그림 스킵: {e}")


if __name__ == '__main__':
    main()
