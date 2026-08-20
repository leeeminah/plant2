ㅊㅇ#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_corners_bev.py — 트랙 BEV에 각 코너를 곡률로 색칠 + 번호/반경 라벨
================================================================================
- raceline을 |κ| 크기로 컬러매핑 (LineCollection)
- 코너(|κ| 국소최대)를 검출해 진행방향 순서로 번호 매김 (C1, C2, …)
- 각 코너 아펙스에 R(반경) + funnel 한계속도 라벨
사용: python plot_corners_bev.py --out corners_bev.png
================================================================================
"""
import argparse, pickle
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.signal import find_peaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raceline', default='routes/track01_centerline_mincurv_latest_ggv17.pkl')
    ap.add_argument('--boundary', default='routes/track01_boundary_only.pkl')
    ap.add_argument('--out', default=None)
    ap.add_argument('--ay_max', type=float, default=22.0)
    ap.add_argument('--wheelbase', type=float, default=2.6324)
    ap.add_argument('--kmin', type=float, default=0.012, help='코너 검출 |κ| 문턱 (R<83m)')
    ap.add_argument('--spawn', type=float, nargs=2, default=[-300.5, 73.6])
    args = ap.parse_args()

    from mpc_race_controller_track_AMG import load_raceline
    rl, _ = load_raceline(args.raceline, v_max=70.0)
    xy = np.array([[w['x'], w['y']] for w in rl])
    kap = np.abs(np.array([w['curvature'] for w in rl]))
    vref = np.array([w['velocity'] for w in rl])
    N = len(rl); L = args.wheelbase; AY = args.ay_max

    # ── 코너 검출: |κ| 국소최대 (진행방향 순서로 번호) ──
    spawn_i = int(np.argmin(np.hypot(xy[:, 0]-args.spawn[0], xy[:, 1]-args.spawn[1])))
    # 스폰 기준으로 롤 → 진행방향 순서 확보
    roll = np.roll(np.arange(N), -spawn_i)
    kroll = kap[roll]
    # wrap 대응 위해 양끝 이어 붙여 peak 검출
    ext = np.concatenate([kroll, kroll[:200]])
    pk, props = find_peaks(ext, height=args.kmin, distance=25, prominence=0.006)
    pk = pk[pk < N]
    corner_idx = roll[pk]                     # 실제 raceline 인덱스
    order = np.argsort((corner_idx - spawn_i) % N)
    corner_idx = corner_idx[order]

    # ── 그림 ──
    fig, ax = plt.subplots(figsize=(11, 12))
    # 벽
    try:
        b = pickle.load(open(args.boundary, 'rb'))
        for side in ('left', 'right'):
            w = np.asarray(b[side], float)
            ax.plot(w[:, 0], w[:, 1], color='0.6', lw=1.0, zorder=1)
    except Exception as e:
        print(f"⚠️ 벽 로드 실패({e})")

    # raceline을 |κ| 로 색칠 (LineCollection)
    pts = xy.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap='turbo', norm=plt.Normalize(0, kap.max()), zorder=2)
    lc.set_array(kap[:-1]); lc.set_linewidth(3.5)
    ax.add_collection(lc)
    cb = fig.colorbar(lc, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label('|curvature| κ  [1/m]', fontsize=10)

    # 스폰/스타트
    ax.plot(*args.spawn, 'ko', ms=11, zorder=5)
    ax.annotate('START', args.spawn, textcoords='offset points', xytext=(8, 8),
                fontsize=10, fontweight='bold')

    # 코너 번호 + 반경 라벨
    print(f"\n{'C':>3} {'idx':>5} {'R(m)':>7} {'κ(1/m)':>8} {'v_ref':>7} {'funnel한계':>9}")
    for n, ci in enumerate(corner_idx, 1):
        k = kap[ci]; R = 1/max(k, 1e-6); v_fun = np.sqrt(AY/k)
        px, py = xy[ci]
        # 라벨을 트랙 바깥쪽으로 밀기 (곡률중심 반대방향 = 법선 바깥)
        if ci+2 < N:
            tang = xy[(ci+2) % N] - xy[ci-2]
            nrm = np.array([-tang[1], tang[0]]); nrm /= (np.hypot(*nrm)+1e-9)
        else:
            nrm = np.array([0, 1.0])
        off = 34
        ax.annotate(f"C{n}", (px, py), xytext=(px+nrm[0]*off, py+nrm[1]*off),
                    fontsize=12, fontweight='bold', color='crimson', ha='center',
                    arrowprops=dict(arrowstyle='-', color='crimson', lw=1.0))
        ax.annotate(f"R{R:.0f}", (px+nrm[0]*off, py+nrm[1]*off),
                    textcoords='offset points', xytext=(0, -13),
                    fontsize=8, color='0.25', ha='center')
        ax.plot(px, py, 'o', color='crimson', ms=6, zorder=4)
        print(f"{n:>3} {ci:>5} {R:>7.1f} {k:>8.4f} {vref[ci]*3.6:>6.0f} {v_fun*3.6:>8.0f}")

    ax.set_aspect('equal'); ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
    ax.set_title(f'Track corners by curvature  ({len(corner_idx)} corners, κ≥{args.kmin})',
                 fontsize=13, fontweight='bold')
    ax.grid(alpha=.3); ax.autoscale_view()
    fig.tight_layout()
    if args.out:
        fig.savefig(args.out, dpi=130); print(f"\n✅ 저장 → {args.out}")
    try: plt.show()
    except Exception: pass


if __name__ == '__main__':
    main()
