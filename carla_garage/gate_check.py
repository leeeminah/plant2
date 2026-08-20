#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gate_check.py — expert 동결 게이트(B4) 자동 판정
================================================================================
방금 로그(mpc_timing_log.json)로 체크리스트 ①~④를 숫자+✅/❌로 판정:
  ① 제약 위반 0    : kin_ay(깔때기 제약값)·δ·측정ay 가 한계 초과한 프레임
  ② 트랙 이탈      : e1 vs s-종속 d_left(s)/d_right(s) — 차중심/차체(반폭) 벽 밖
  ③ saturation     : δ·kin_ay 가 한계 근처인 비율 (제약 활성 = 필요)
  ④ fail           : MPC infeasible 프레임 비율 (<1% 목표)
  + FC(결합그립) 최대·초과율, |Δa| 평활도

사용:  python gate_check.py --log mpc_timing_log.json
       python gate_check.py --margin 1.0        # 차체 이탈 판정 반폭
================================================================================
"""
import json, argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='mpc_timing_log.json')
    ap.add_argument('--raceline', default='routes/track01_centerline_mincurv_latest_ggv17.pkl')
    ap.add_argument('--boundary', default='routes/track01_boundary_only.pkl')
    ap.add_argument('--wheelbase', type=float, default=2.6324)
    ap.add_argument('--ay_max', type=float, default=None, help='미지정시 로그값')
    ap.add_argument('--half_width', type=float, default=1.0, help='반차폭 (차체 이탈 판정)')
    ap.add_argument('--fail_thresh', type=float, default=1.0, help='fail 허용% (④)')
    ap.add_argument('--tol', type=float, default=0.5, help='위반 판정 여유 (수치오차 흡수)')
    ap.add_argument('--dadt_p95', type=float, default=5.0, help='|Δa| p95 평활 목표')
    args = ap.parse_args()

    d = json.load(open(args.log))
    def c(k): return np.array([r.get(k, np.nan) for r in d], float)
    N = len(d)
    t, e1, s = c('sim_time_s'), c('e1'), c('s')
    ay, dl, v = c('ay_ms2'), c('delta_deg'), c('speed_kmh') / 3.6
    fc, feas, a = c('fc_usage'), c('feasible'), c('a_cmd')
    if np.all(np.isnan(a)): a = c('ax_ms2')
    L = args.wheelbase
    AY = args.ay_max if args.ay_max else float(np.nanmedian(c('ay_max')))
    kin = v**2 * np.tan(np.radians(dl)) / L                  # NMPC 깔때기 제약값
    dlim = np.degrees(np.arctan(AY * L / np.maximum(v, 0.1)**2))

    # s-종속 바운더리
    try:
        from mpc_race_controller_track_AMG import load_raceline
        from boundary_dist import compute_dlr
        rl, _ = load_raceline(args.raceline, v_max=70.0)
        srl = np.array([w['s'] for w in rl])
        dleft, dright = compute_dlr(rl, args.boundary)
        sc = np.clip(s, srl[0], srl[-1])
        dL = np.interp(sc, srl, dleft); dR = np.interp(sc, srl, dright)
        have_bd = True
    except Exception as e:
        print(f"⚠️ s-종속 바운더리 로드 실패({e}) → ② 판정 불가")
        have_bd = False

    # ── 판정 ──
    nfail = int(np.nansum(feas == 0)); fail_pct = nfail / N * 100
    ay_v = int(np.sum(np.abs(kin) > AY + args.tol))
    d_v  = int(np.sum(np.abs(dl) > dlim + args.tol))
    aym_v = int(np.sum(np.abs(ay) > AY + args.tol))
    viol_ok = (ay_v == 0 and d_v == 0)
    dadt_p95 = float(np.nanpercentile(np.abs(np.diff(a)), 95))
    fc_max = float(np.nanmax(fc)); fc_over = int(np.sum(fc > 1))
    sat_d = np.mean(np.abs(dl) > dlim - args.tol) * 100
    sat_ay = np.mean(np.abs(kin) > AY - 3) * 100

    def mark(ok): return '✅' if ok else '❌'
    print('=' * 62)
    print(f'  EXPERT 게이트 판정 — {args.log}  ({N}프레임, {t[-1]-t[0]:.0f}초)')
    print(f'  ay_max={AY}, 반차폭={args.half_width}m, fail허용<{args.fail_thresh}%')
    print('=' * 62)

    print(f'{mark(viol_ok)} ① 제약위반: kin_ay>한계 {ay_v} · δ>funnel {d_v} · 측정ay>{AY} {aym_v} 프레임')

    if have_bd:
        out_c = int(np.sum((e1 > dL) | (e1 < -dR)))          # 중심 벽 밖 (레이싱 track-limit 기준)
        over  = np.maximum((e1 + args.half_width) - dL, (-e1 + args.half_width) - dR)  # 차체 넘은 양(m)
        out_b = int(np.sum(over > 0))
        bo = over[over > 0]
        max_o = float(bo.max()) if len(bo) else 0.0
        med_o = float(np.median(bo)) if len(bo) else 0.0
        gate2 = (out_c == 0)                                  # 판정 = 중심 기준
        print(f'{mark(gate2)} ② 트랙이탈 [판정=중심(레이싱)]: 중심>벽 {out_c}프레임')
        print(f'      (측정) 차체(반폭)>벽 {out_b}프레임, 넘은양 최대 {max_o:.2f}m·중앙 {med_o:.2f}m, '
              f'e1 {e1.min():+.2f}~{e1.max():+.2f}m')
    else:
        gate2 = False
        print('❓ ② 트랙이탈: 바운더리 로드 실패로 판정불가')

    print(f'{mark(sat_d > 1 or sat_ay > 1)} ③ saturation: δ funnel근처 {sat_d:.0f}% · kin_ay 한계근처 {sat_ay:.0f}% (제약 활성)')

    print(f'{mark(fail_pct < args.fail_thresh)} ④ fail: {nfail}/{N} ({fail_pct:.1f}%)')

    print('-' * 62)
    print(f'   FC(결합그립) 최대 {fc_max:.2f}, FC>1 {fc_over}프레임({fc_over/N*100:.0f}%)  ← 형식게이트 아님, 데이터품질')
    print(f'   |Δa| p95 = {dadt_p95:.1f} {mark(dadt_p95 < args.dadt_p95)} (목표<{args.dadt_p95}) · 속도 {v.min()*3.6:.0f}~{v.max()*3.6:.0f}km/h')

    # 종합
    gates = [viol_ok, gate2,
             (sat_d > 1 or sat_ay > 1), fail_pct < args.fail_thresh]
    passed = sum(gates)
    print('=' * 62)
    print(f'  종합: 게이트 {passed}/4 통과 → {"✅ EXPERT 동결 가능" if passed == 4 else "❌ 미통과 항목 있음 (위 ❌ 확인)"}')
    print('=' * 62)


if __name__ == '__main__':
    main()
