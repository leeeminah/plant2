#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
boundary_dist.py  —  raceline → 좌/우 벽 법선거리 d_left(s)/d_right(s) 계산·검증
================================================================================
방법 1 (권장): raceline 점에서 **좌법선 방향 반직선**을 쏴 벽 폴리라인과의 교차거리.
  (최소거리 아님 — e1 제약이 좌법선 방향 거리라 계산 방향을 맞춰야 코너에서 안 조여짐)
방법 2 (크로스체크): α=raceline의 centerline 대비 좌오프셋 → d_left=5.7−α, d_right=5.7+α.
  등폭 대칭이라 d_left+d_right=전폭 이 전 구간 성립해야 함 → 자동 검증.

부호 규약: 좌법선 n=(−sinψ, cosψ)  (FrenetTransform e1 정의와 동일)

사용:
  from boundary_dist import compute_dlr
  d_left, d_right = compute_dlr(raceline, 'routes/track01_boundary_only.pkl')
  # 검증 + 플롯:
  python boundary_dist.py --raceline routes/track01_centerline_mincurv_latest.pkl \
         --boundary routes/track01_boundary_only.pkl --plot
================================================================================
"""
import argparse, pickle
import numpy as np
from scipy.spatial import cKDTree


def _ray_polyline_dist(p, n, poly, tree, window=60):
    """점 p에서 방향 n(단위)로 반직선 → poly(폴리라인)와 최소 t>0 교차거리.
    국소 윈도우(최근접 인덱스 ±window 세그먼트)만 검사. 교차 없으면 최근접거리 폴백."""
    i0 = int(tree.query(p)[1]); N = len(poly)
    best_t = np.inf
    for di in range(-window, window):
        i = (i0 + di) % N
        a = poly[i]; b = poly[(i + 1) % N]; dseg = b - a
        # p + t n = a + u dseg  →  2x2 선형계
        det = n[0] * (-dseg[1]) - (-dseg[0]) * n[1]
        if abs(det) < 1e-12:
            continue
        rx, ry = a[0] - p[0], a[1] - p[1]
        t = (rx * (-dseg[1]) - (-dseg[0]) * ry) / det
        u = (n[0] * ry - n[1] * rx) / det
        if t >= -1e-6 and -1e-6 <= u <= 1 + 1e-6 and t < best_t:
            best_t = t
    if not np.isfinite(best_t):        # 폴백: 최근접 벽 거리
        best_t = float(np.min(np.hypot(poly[:, 0] - p[0], poly[:, 1] - p[1])))
    return best_t


def compute_dlr(raceline, boundary, window=60):
    """raceline(list of dict x,y,yaw) + boundary(pkl경로 or dict) → (d_left, d_right)."""
    b = pickle.load(open(boundary, 'rb')) if isinstance(boundary, str) else boundary
    left = np.asarray(b['left'], float); right = np.asarray(b['right'], float)
    ltree, rtree = cKDTree(left), cKDTree(right)
    nR = len(raceline)
    d_left = np.zeros(nR); d_right = np.zeros(nR)
    for k, wp in enumerate(raceline):
        p = np.array([wp['x'], wp['y']]); psi = wp['yaw']
        n = np.array([-np.sin(psi), np.cos(psi)])          # 좌법선
        d_left[k]  = _ray_polyline_dist(p,  n, left,  ltree, window)
        d_right[k] = _ray_polyline_dist(p, -n, right, rtree, window)
    return d_left, d_right


def _alpha_from_center(raceline, boundary):
    """방법2 크로스체크용: raceline의 centerline 대비 좌오프셋 α (좌+)."""
    b = pickle.load(open(boundary, 'rb')) if isinstance(boundary, str) else boundary
    center = np.asarray(b['center'], float); ctree = cKDTree(center)
    wl = np.asarray(b['width_left'], float); wr = np.asarray(b['width_right'], float)
    alpha = np.zeros(len(raceline)); w_l = np.zeros(len(raceline)); w_r = np.zeros(len(raceline))
    for k, wp in enumerate(raceline):
        p = np.array([wp['x'], wp['y']]); psi = wp['yaw']
        n = np.array([-np.sin(psi), np.cos(psi)])
        j = int(ctree.query(p)[1])
        alpha[k] = n @ (p - center[j])   # 좌법선 방향 오프셋 (좌+)
        w_l[k], w_r[k] = wl[j], wr[j]
    return alpha, w_l, w_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raceline', default='routes/track01_centerline_mincurv_latest.pkl')
    ap.add_argument('--boundary', default='routes/track01_boundary_only.pkl')
    ap.add_argument('--margin', type=float, default=1.2)
    ap.add_argument('--out', default=None, help='주면 npz+png 저장')
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()

    from mpc_race_controller_track_AMG import load_raceline
    rl, _ = load_raceline(args.raceline, v_max=60.0)   # yaw 보정된 raceline 사용
    s = np.array([wp['s'] for wp in rl])

    print("① 방법1 (법선 교차거리) 계산...")
    d_left, d_right = compute_dlr(rl, args.boundary)
    print("② 방법2 (centerline 오프셋) 크로스체크...")
    alpha, w_l, w_r = _alpha_from_center(rl, args.boundary)
    d_left_m2 = w_l - alpha; d_right_m2 = w_r + alpha

    # ── sanity 체크 3종 ──
    m = args.margin
    tot = d_left + d_right
    diff_l = np.abs(d_left - d_left_m2); diff_r = np.abs(d_right - d_right_m2)
    print("\n" + "=" * 60)
    print("SANITY CHECK")
    print("=" * 60)
    print(f"[1] margin 여유: min(d_left−m)={np.min(d_left)-m:+.2f}m  "
          f"min(d_right−m)={np.min(d_right)-m:+.2f}m  "
          f"→ {'✅ 양수' if min(np.min(d_left), np.min(d_right))-m > 0 else '❌ 벽에 너무 붙음(margin↓ or planner width 확인)'}")
    print(f"[2] 전폭 d_left+d_right: mean={tot.mean():.2f}m (기대 11.4), "
          f"범위 {tot.min():.2f}~{tot.max():.2f} → {'✅' if abs(tot.mean()-11.4)<0.3 else '⚠️ 전폭 불일치'}")
    print(f"[3] 방법1 vs 방법2 차: d_left max차={diff_l.max():.3f}m d_right max차={diff_r.max():.3f}m "
          f"→ {'✅ 일치(<0.1)' if max(diff_l.max(),diff_r.max())<0.1 else '⚠️ 0.1m↑ = 부호/투영 의심'}")
    print(f"[비대칭] |d_left−d_right| max={np.max(np.abs(d_left-d_right)):.2f}m "
          f"(아펙스에서 비대칭 = 이 작업의 존재이유)")
    print("=" * 60)

    if args.out:
        np.savez(args.out + '.npz', s=s, d_left=d_left, d_right=d_right)
        print(f"✅ {args.out}.npz")

    if args.plot or args.out:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        ax[0].plot(s, d_left, 'g', label='d_left (method1)')
        ax[0].plot(s, d_right, 'b', label='d_right (method1)')
        ax[0].plot(s, d_left_m2, 'g--', lw=.7, alpha=.6, label='d_left (m2 검증)')
        ax[0].plot(s, d_right_m2, 'b--', lw=.7, alpha=.6, label='d_right (m2 검증)')
        ax[0].axhline(m, color='r', ls=':', label=f'margin={m}')
        ax[0].set_xlabel('s (m)'); ax[0].set_ylabel('distance to wall (m)')
        ax[0].set_title('d_left(s) / d_right(s)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        ax[1].plot(s, d_left - d_right, 'purple')
        ax[1].axhline(0, color='k', lw=.5)
        ax[1].set_xlabel('s (m)'); ax[1].set_ylabel('d_left − d_right (m)')
        ax[1].set_title('asymmetry (raceline이 어느 벽에 붙나)'); ax[1].grid(alpha=.3)
        fig.tight_layout()
        out = (args.out or 'boundary_dist') + '.png'
        fig.savefig(out, dpi=120); print(f"✅ 그림 → {out}")


if __name__ == '__main__':
    main()
