#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_paper_eval.py  —  논문(정우철) 스타일: 각 신호를 제약 상/하한과 함께 시간축 스택
================================================================================
5단 (모두 t축):
  1) Lateral Deviation (e1)       + 상/하한 = 바운더리 (d_left−m, −(d_right−m))
  2) Lateral Acceleration (ay)    + ±ay_max
  3) Steering angle (δ)           + 깔때기 상/하한 ±δ_lim(v)=±atan(ay_max·L/v²)
  4) Velocity (m/s)
  5) Longitudinal Acceleration    + a_max / a_min

상/하한 안에 신호가 머무는가 = 제약 만족을 시각적으로 보여줌 (논문 그림용).
Pure pursuit 비교선은 baseline 로그가 있으면 --log2 로 겹쳐 그림.

사용:  python plot_paper_eval.py --log mpc_timing_log.json --out paper_eval.png
================================================================================
"""
import json, argparse
import numpy as np
import matplotlib               # 기본 백엔드(TkAgg) → 창 표시
import matplotlib.pyplot as plt


def load_cols(path):
    d = json.load(open(path))
    def c(k, dft=np.nan): return np.array([r.get(k, dft) for r in d], float)
    return d, c


def e1_limits(s, margin, raceline_pkl, boundary_pkl):
    """log의 s에서 s-종속 바운더리 상/하한 계산 (실패 시 None)."""
    try:
        from mpc_race_controller_track_AMG import load_raceline
        from boundary_dist import compute_dlr
        rl, _ = load_raceline(raceline_pkl, v_max=60.0)
        dl, dr = compute_dlr(rl, boundary_pkl)
        srs = np.array([w['s'] for w in rl])
        sc = np.clip(s, srs[0], srs[-1])
        dl_s = np.interp(sc, srs, dl); dr_s = np.interp(sc, srs, dr)
        up = dl_s - margin
        lo = -(dr_s - margin)
        return up, lo, dl_s, dr_s
    except Exception as e:
        print(f"⚠️ 바운더리 상/하한 계산 실패({e}) → 상수 사용")
        return None, None, None, None


def wall_xy(boundary_pkl):
    """boundary pkl → (좌벽 XY, 우벽 XY)."""
    import pickle
    b = pickle.load(open(boundary_pkl, 'rb'))
    return np.asarray(b['left'], float), np.asarray(b['right'], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='results/mpc_timing_log.json')
    ap.add_argument('--log2', default=None, help='baseline(예: pure pursuit) 겹쳐그림용')
    ap.add_argument('--out', default=None, help='주면 PNG 저장 (기본: 창만)')
    ap.add_argument('--wheelbase', type=float, default=2.6324)
    ap.add_argument('--ay_max', type=float, default=None, help='미지정시 로그값')
    ap.add_argument('--a_max', type=float, default=13.0)
    ap.add_argument('--a_min', type=float, default=-13.0)
    ap.add_argument('--delta_max_deg', type=float, default=70.0)
    ap.add_argument('--margin', type=float, default=1.0309, help='차체 반폭(hw). 4-corner 박스 이탈판정=수집 corner MPC 제약과 동일')
    ap.add_argument('--half_length', type=float, default=2.2675, help='차체 반장(hl). yaw시 박스모서리 횡확장 hl·|sin(e2)|')
    ap.add_argument('--body_tol', type=float, default=0.05, help='박스이탈 무시여유(m, 노이즈 흡수) — validation body_tol과 동일')
    ap.add_argument('--raceline', default='routes/track01_centerline_mincurv_latest_ggv17.pkl')
    ap.add_argument('--boundary', default='routes/track01_boundary_only.pkl')
    args = ap.parse_args()

    d, c = load_cols(args.log)
    t = c('sim_time_s'); e1 = c('e1'); e2 = c('e2'); ay = c('ay_ms2'); delta = c('delta_deg')
    vkmh = c('speed_kmh'); v = vkmh / 3.6; s = c('s')
    a_cmd = c('a_cmd')
    if np.all(np.isnan(a_cmd)):        # 구 로그: 명령 없으면 측정 ax
        a_cmd = c('ax_ms2')
    AY = args.ay_max if args.ay_max else float(np.nanmedian(c('ay_max')))
    L = args.wheelbase

    # δ 깔때기 상/하한 (속도종속)
    v_ms = np.clip(v, 0.1, None)
    dlim = np.rad2deg(np.arctan(np.minimum(AY * L / v_ms**2,
                                           np.tan(np.deg2rad(args.delta_max_deg)))))
    # kinematic ay = v²·tan(δ)/L  (NMPC 깔때기가 실제 제약하는 값)
    ay_kin = v**2 * np.tan(np.deg2rad(delta)) / L
    # e1 상/하한 (s-종속 바운더리)
    e1_up, e1_lo, dL_s, dR_s = e1_limits(s, args.margin, args.raceline, args.boundary)

    d2 = c2 = None
    if args.log2:
        d2, c2 = load_cols(args.log2)

    # ============ 창1: BEV (탑뷰) — 좌/우 벽 + raceline + 실제 궤적 ============
    # ego 궤적 = 로그 (x,y),  raceline 기준 = 로그 (ref_x,ref_y) — 직접 사용
    ex, ey = c('x'), c('y'); rlx, rly = c('ref_x'), c('ref_y')
    figb, axb = plt.subplots(figsize=(11, 9))
    try:
        left, right = wall_xy(args.boundary)
        axb.plot(left[:, 0], left[:, 1], 'k-', lw=1.3, label='Left boundary')
        axb.plot(right[:, 0], right[:, 1], 'k-', lw=1.3, label='Right boundary')
    except Exception as e:
        print(f"⚠️ 벽 로드 실패({e}) — 궤적만 표시")
    axb.plot(rlx, rly, 'g--', lw=1.2, label='Raceline (reference)')
    axb.plot(ex, ey, 'b-', lw=1.0, label='Ego trajectory (NMPC)')
    axb.plot(ex[0], ey[0], 'go', ms=9, label='start')
    if c2 is not None:
        axb.plot(c2('x'), c2('y'), 'r-', lw=1.2, label='Ego trajectory - baseline')
    axb.set_aspect('equal'); axb.set_xlabel('X (m)'); axb.set_ylabel('Y (m)')
    axb.set_title("BEV — track boundaries / raceline / driven trajectory")
    axb.legend(fontsize=8); axb.grid(alpha=.3)
    figb.tight_layout()
    if args.out:
        bout = args.out.rsplit('.', 1)[0] + '_bev.png'
        figb.savefig(bout, dpi=120); print(f"✅ 저장 → {bout}")

    # ============ 창2: 시간축 스택 6단 (ay / δ / v / ax / u / 연산시간) ============
    fig, ax = plt.subplots(6, 1, figsize=(11, 17.5))

    # 1) Lateral Acceleration — kinematic(NMPC 제약값) + measured(실측), 간격=B4 괴리
    a = ax[0]
    a.plot(t, ay_kin, 'g', lw=1.3, label='kinematic a_y (=v²tanδ/L, NMPC 제약)')
    a.plot(t, ay, 'b', lw=1.1, alpha=.8, label='measured a_y (physical)')
    if c2 is not None:
        a.plot(c2('sim_time_s'), c2('ay_ms2'), 'r', lw=1.0, label='measured a_y - baseline')
    a.axhline(AY, color='k', ls='--', lw=1.0, label='Upper limit')
    a.axhline(-AY, color='k', ls='--', lw=1.0, label='Lower limit')
    a.set_ylabel('Lateral Acceleration(m/s²)'); a.set_title('Time-Lateral Acceleration plot')
    a.legend(fontsize=7, loc='upper left'); a.grid(alpha=.3)

    # 2) Steering angle + 깔때기
    a = ax[1]
    a.plot(t, delta, 'k', lw=1.3, label='Ego vehicle steering angle')
    a.plot(t, dlim, 'r--', lw=1.0, label='Upper limit')
    a.plot(t, -dlim, 'b--', lw=1.0, label='Lower limit')
    a.set_ylabel('Steering angle(deg)'); a.set_title('Variation of wheel steering angle limitation')
    a.legend(fontsize=7, loc='upper right'); a.grid(alpha=.3)

    # 3) Velocity — 실측 v + 기준 v_ref(raceline)
    a = ax[2]
    vref = c('ref_vel_kmh') / 3.6                     # NMPC 기준속도 (m/s)
    if not np.all(np.isnan(vref)):
        a.plot(t, vref, 'g--', lw=1.2, label='v_ref (reference)')
    a.plot(t, v, 'k', lw=1.3, label='Velocity (measured)')
    a.set_ylabel('Velocity(m/s)'); a.set_title('Time-Velocity plot')
    a.legend(fontsize=7, loc='upper right'); a.grid(alpha=.3)

    # 4) Longitudinal Acceleration
    a = ax[3]
    a.plot(t, a_cmd, 'k', lw=1.3, label='Longitudinal Acceleration')
    a.axhline(args.a_max, color='r', ls='--', lw=1.0, label='Upper limit')
    a.axhline(args.a_min, color='b', ls='--', lw=1.0, label='Lower limit')
    a.set_ylabel('Longitudinal Acceleration(m/s²)')
    a.set_title('Time-Longitudinal Acceleration plot')
    a.legend(fontsize=7, loc='upper right'); a.grid(alpha=.3)

    # 5) Control inputs  u = [a, δ]  (NMPC가 실제 내보내는 제어입력)
    a = ax[4]
    a.plot(t, a_cmd, 'm', lw=1.2, label='a  (accel cmd, m/s²)')
    a.set_ylabel('a (m/s²)', color='m'); a.tick_params(axis='y', labelcolor='m')
    a.set_xlabel('Time(sec)'); a.set_title('Control inputs  u = [a, δ]')
    a.grid(alpha=.3)
    a2 = a.twinx()
    a2.plot(t, delta, 'c', lw=1.2, label='δ  (steer cmd, deg)')
    a2.set_ylabel('δ (deg)', color='c'); a2.tick_params(axis='y', labelcolor='c')
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper right')

    # 6) Computation time — MPC solve 시간 (log축, 스파이크=비수렴 프레임)
    a = ax[5]
    calc_ms = c('calc_time_ms')
    if np.all(np.isnan(calc_ms)):
        calc_ms = c('solve_ms')
    feas = np.array([r.get('feasible', True) for r in d])
    dln = c('deadline_ms')
    deadline = float(np.nanmedian(dln)) if not np.all(np.isnan(dln)) else 100.0
    a.semilogy(t, calc_ms, 'b', lw=0.8, label='MPC solve time')
    if (~feas).any():
        a.scatter(t[~feas], calc_ms[~feas], c='red', s=25, zorder=5,
                  label=f'infeasible ({int((~feas).sum())})')
    a.axhline(deadline, color='k', ls='--', lw=1.0, label=f'deadline {deadline:.0f}ms')
    a.axhline(np.nanmean(calc_ms), color='g', ls=':', lw=1.0,
              label=f'mean {np.nanmean(calc_ms):.1f}ms')
    if c2 is not None:
        c2c = c2('calc_time_ms')
        if not np.all(np.isnan(c2c)):
            a.semilogy(c2('sim_time_s'), c2c, 'r', lw=0.7, alpha=.6, label='baseline')
    a.set_ylabel('Solve time (ms, log)'); a.set_xlabel('Time(sec)')
    a.set_title('Time-Computation time plot (spikes = infeasible)')
    a.legend(fontsize=7, loc='upper right'); a.grid(alpha=.3, which='both')

    fig.tight_layout()
    if args.out:
        fig.savefig(args.out, dpi=120); print(f"✅ 저장 → {args.out}")

    # 위반 요약
    ayv = int(np.sum(np.abs(ay) > AY + 0.5))
    dv  = int(np.sum(np.abs(delta) > dlim + 0.5))
    # ── 트랙이탈 = 4-corner 박스 (수집 corner MPC · validation --corner_check 와 동일) ──
    #    box 코너 횡reach = e1 ± (hl·|sin e2| + hw·|cos e2|).  over>body_tol 이면 이탈.
    if dL_s is not None and not np.all(np.isnan(e2)):
        ext  = args.half_length * np.abs(np.sin(e2)) + args.margin * np.abs(np.cos(e2))
        over = np.maximum((e1 + ext) - dR_s, (-e1 + ext) - dL_s)   # dL/dR swap(부호수정): e1(+왼쪽)이 dL측과 반대
        e1v  = int(np.nansum(over > args.body_tol))
    elif e1_up is not None:                    # 구 로그(e2 없음): lateral 폴백
        e1v = int(np.sum((e1 > e1_up) | (e1 < e1_lo)))
    else:
        e1v = -1
    print(f"  ay 위반 {ayv}, δ깔때기 위반 {dv}, 트랙이탈(4-corner box hw={args.margin}) {e1v} / {len(d)}프레임")

    try:
        plt.show()
    except Exception as e:
        print(f"⚠️ 창 표시 실패({e}) — --out으로 저장")


if __name__ == '__main__':
    main()
