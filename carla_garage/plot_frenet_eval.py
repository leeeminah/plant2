#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_frenet_eval.py  —  Frenet NMPC 주행 로그(mpc_timing_log.json) 평가 시각화
================================================================================
그리는 것:
  1) v_ref vs 차량속도          — 속도 추종 (ref_vel_pkl / horizon끝 vs 실제)
  2) ay 제약 내부 작동          — 측정 ay + ±ay_max 밴드 (그립 사용/위반)
  3) δ 깔때기                    — |δ| vs 속도종속 경계 δ_lim(v)=atan(ay_max·L/v²)
  4) δ–v 산점도 + 깔때기 포락선  — "제약 선 안에서 어떻게 도는가" (핵심 그림)
  5) 제어입력 in/out            — δ(입력) → ay(출력) + e1 추종오차
  6) 진단                        — e1/e2, feasible, solve_time

사용:  python plot_frenet_eval.py --log mpc_timing_log.json --out frenet_eval.png
================================================================================
"""
import json, argparse
import numpy as np
import matplotlib               # 기본 백엔드(TkAgg) 사용 → 창 표시
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='mpc_timing_log.json')
    ap.add_argument('--out', default=None, help='주면 PNG로도 저장 (기본: 창만 띄움)')
    ap.add_argument('--wheelbase', type=float, default=2.6324)
    ap.add_argument('--delta_max_deg', type=float, default=70.0)
    args = ap.parse_args()

    d = json.load(open(args.log))
    def col(k, default=np.nan):
        return np.array([r.get(k, default) for r in d], float)

    t      = col('sim_time_s')
    v      = col('speed_kmh')
    vref   = col('ref_vel_pkl_kmh')      # 현재 지점 목표속도
    vahead = col('ref_vel_ahead_kmh')    # horizon 끝 목표
    delta  = col('delta_deg')
    ay     = col('ay_ms2')
    ax     = col('ax_ms2')
    a_cmd  = col('a_cmd')                 # 가속 명령 (없으면 NaN)
    ay_max = col('ay_max'); AY = np.nanmedian(ay_max) if np.any(np.isfinite(ay_max)) else 20.6
    e1     = col('e1'); e2 = np.rad2deg(col('e2'))
    feas   = col('feasible')
    solve  = col('solve_ms')
    L = args.wheelbase

    # δ 깔때기 경계 (속도종속): δ_lim(v) = atan(ay_max·L/v²), δ_max로 캡
    v_ms = np.clip(v / 3.6, 0.1, None)
    dlim = np.rad2deg(np.arctan(np.minimum(AY * L / v_ms**2, np.tan(np.deg2rad(args.delta_max_deg)))))

    n_fail = int(np.sum(feas == 0))
    ay_viol = int(np.sum(np.abs(ay) > AY + 0.5))
    d_viol  = int(np.sum(np.abs(delta) > dlim + 0.5))

    fig, ax_ = plt.subplots(2, 3, figsize=(20, 10))

    # (0,0) v_ref vs 속도
    a = ax_[0, 0]
    a.plot(t, v, 'k', lw=1.5, label='vehicle speed')
    a.plot(t, vref, 'b--', lw=1.2, label='v_ref (pkl, here)')
    a.plot(t, vahead, 'c:', lw=1.0, alpha=.7, label='v_ref (horizon end)')
    a.set_xlabel('t (s)'); a.set_ylabel('speed (km/h)')
    a.set_title('1) v_ref vs vehicle speed'); a.legend(fontsize=8); a.grid(alpha=.3)

    # (0,1) ay 제약 밴드
    a = ax_[0, 1]
    a.plot(t, ay, 'r', lw=1.0, label='measured a_y')
    a.axhline(AY, color='k', ls='--', label=f'±ay_max={AY:.1f}')
    a.axhline(-AY, color='k', ls='--')
    a.fill_between(t, -AY, AY, color='green', alpha=0.06)
    a.set_xlabel('t (s)'); a.set_ylabel('a_y (m/s²)')
    a.set_title(f'2) lateral accel vs ay_max  (viol: {ay_viol})')
    a.legend(fontsize=8); a.grid(alpha=.3)

    # (0,2) δ 깔때기 (시간)
    a = ax_[0, 2]
    a.plot(t, np.abs(delta), 'b', lw=1.0, label='|δ| command')
    a.plot(t, dlim, 'k--', lw=1.2, label='δ_lim(v)=atan(ay_max·L/v²)')
    a.fill_between(t, 0, dlim, color='green', alpha=0.06)
    a.set_xlabel('t (s)'); a.set_ylabel('|δ| (deg)')
    a.set_title(f'3) δ funnel over time  (viol: {d_viol})')
    a.legend(fontsize=8); a.grid(alpha=.3); a.set_ylim(0, None)

    # (1,0) δ–v 산점도 + 깔때기 포락선 (★핵심)
    a = ax_[1, 0]
    sc = a.scatter(v, delta, c=t, cmap='viridis', s=12, alpha=.7)
    vv = np.linspace(5, max(np.nanmax(v), 60), 200); vv_ms = vv / 3.6
    dl = np.rad2deg(np.arctan(np.minimum(AY * L / vv_ms**2, np.tan(np.deg2rad(args.delta_max_deg)))))
    a.plot(vv, dl, 'r-', lw=2, label='funnel +δ_lim'); a.plot(vv, -dl, 'r-', lw=2)
    a.fill_between(vv, -dl, dl, color='red', alpha=0.05)
    plt.colorbar(sc, ax=a, label='t (s)')
    a.set_xlabel('speed (km/h)'); a.set_ylabel('δ command (deg)')
    a.set_title('4) δ vs speed inside funnel  (핵심: 제약 안에서 작동)')
    a.legend(fontsize=8); a.grid(alpha=.3)

    # (1,1) 제어입력 in/out: a_cmd(→측정 a_x) + δ
    a = ax_[1, 1]
    a.plot(t, a_cmd, 'b', lw=1.3, label='a_cmd (accel input)')
    a.plot(t, ax, 'b--', lw=0.8, alpha=.6, label='measured a_x (output)')
    a.set_xlabel('t (s)'); a.set_ylabel('accel (m/s²)', color='b'); a.tick_params(axis='y', colors='b')
    a2 = a.twinx()
    a2.plot(t, delta, 'r', lw=1.0, alpha=.8, label='δ (steer input)')
    a2.set_ylabel('δ (deg)', color='r'); a2.tick_params(axis='y', colors='r')
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper right')
    a.set_title('5) control inputs: a_cmd(→a_x), δ'); a.grid(alpha=.3)

    # (1,2) 진단: e1/e2 + solve time
    a = ax_[1, 2]
    a.plot(t, e1, 'g', lw=1.0, label='e1 (m, lateral err)')
    a.plot(t, e2, 'm', lw=0.9, alpha=.7, label='e2 (deg, heading err)')
    a.set_xlabel('t (s)'); a.set_ylabel('e1 / e2'); a.grid(alpha=.3)
    a.set_title(f'6) tracking error  |  MPC fail: {n_fail}/{len(d)}, '
                f'solve {np.nanmean(solve):.1f}ms')
    a.legend(fontsize=8, loc='upper left')

    fig.suptitle(f'Frenet NMPC eval — {args.log}  (ay_max={AY:.1f}, L={L})',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if args.out:
        fig.savefig(args.out, dpi=120); print(f"✅ 저장 → {args.out}")

    print(f"  프레임 {len(d)}, MPC fail {n_fail}, ay 위반 {ay_viol}, δ깔때기 위반 {d_viol}")
    print(f"  속도: 실제 max {np.nanmax(v):.0f} / v_ref max {np.nanmax(vref):.0f} km/h")
    print(f"  e1 max {np.nanmax(np.abs(e1)):.2f}m, solve mean {np.nanmean(solve):.1f}ms")

    # ── 창 띄우기 (TkAgg) ──
    try:
        plt.show()
    except Exception as e:
        print(f"⚠️ 창 표시 실패({e}) — --out으로 저장하거나 DISPLAY 확인")


if __name__ == '__main__':
    main()
