#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mpc_centerline_corridor.py — 정우철식 centerline-corridor NMPC 실험
================================================================================
raceline 추종이 아니라 **centerline 기준 + 고정속도 + corridor(boundary)** 로,
NMPC가 코너에서 알아서 바깥 라인을 타는지(정우철 그림) 관찰.

  reference path = track01 centerline (e1=0 = 트랙 중앙)
  v_ref          = 고정 (--speed, 기본 55 km/h)
  제약           = ay 깔때기(hard) + 트랙 boundary(hard)
  q_e1 낮게      → centerline 강제추종 안 하고 corridor 안에서 e1 선택

기대: 코너서 e1이 바깥으로 벌어지며(라인 희생) ay 한계 만족 → 정우철 거동.
고정속도는 R_min(11.4m) funnel 한계(≈55km/h) 근처여야 corridor가 활성.

사용:  python mpc_centerline_corridor.py --speed 55 --q_e1 1.0
================================================================================
"""
import argparse, pickle, copy
import numpy as np
import mpc_race_controller_track_AMG as M


def build_centerline_raceline(speed_kmh):
    """track01_centerline.pkl → 고정속도 raceline (load_raceline 포맷).
    centerline 점순서가 raceline과 반대면 뒤집고 curvature 부호 반전."""
    data = pickle.load(open('routes/track01_centerline.pkl', 'rb'))
    raw = copy.deepcopy(data['raceline'])
    v_ms = speed_kmh / 3.6

    # ── 방향 정렬: raceline(정방향) 대비 반대면 뒤집기 ──
    ref = pickle.load(open('routes/track01_centerline_mincurv_latest_ggv17.pkl', 'rb'))['raceline']
    def dir_at(wps):
        xy = np.array([[w['x'], w['y']] for w in wps])
        i = int(np.argmin(np.hypot(xy[:, 0] + 300.5, xy[:, 1] - 73.6)))  # 스폰 근방
        return xy[(i + 1) % len(wps)] - xy[i]
    if dir_at(raw) @ dir_at(ref) < 0:
        raw = raw[::-1]
        for wp in raw:
            wp['curvature'] = -wp['curvature']     # 방향반전 → 좌우회전 부호 뒤집힘
        print("  [centerline] raceline과 반대방향 → 뒤집음 (curvature 부호반전)")

    for wp in raw:
        wp['velocity'] = v_ms                      # 고정속도 주입
    tmp = {'raceline': raw, 'metadata': {'src': 'centerline_const'}}
    pickle.dump(tmp, open('routes/_centerline_const.pkl', 'wb'))
    # load_raceline: yaw_offset 보정 + curvature 그대로 + s 재계산 (velocity는 const→smooth 무변)
    rl, _ = M.load_raceline('routes/_centerline_const.pkl',
                            v_max=v_ms + 1.0, v_min=v_ms - 0.1)
    return rl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--speed', type=float, default=62.0, help='고정속도 km/h (높을수록 corridor 활성)')
    ap.add_argument('--q_e1',  type=float, default=0.5,  help='횡오차 가중 (낮을수록 corridor 활용)')
    ap.add_argument('--ay_max', type=float, default=20.6)
    ap.add_argument('--margin', type=float, default=0.5, help='벽 안전여유 m')
    args = ap.parse_args()

    rl = build_centerline_raceline(args.speed)
    print(f"\n[centerline-corridor] 고정속도 {args.speed:.0f}km/h, q_e1={args.q_e1}, "
          f"ay_max={args.ay_max}, margin={args.margin}")

    cfg = {
        'wheelbase':       2.6324,
        'max_steer_angle': 1.22,
        'horizon':         30,
        'dt':              0.1,
        'v_min':            0.0,
        'v_max':           60.0,
        'a_min':          -22.0,
        'a_max':           13.0,
        'ay_max':          args.ay_max,     # 깔때기 hard
        'd_left':           5.7,
        'd_right':          5.7,
        'margin':           args.margin,
        'boundary_pkl':     'routes/track01_boundary_only.pkl',  # centerline→벽 = 반폭
        'boundary_mode':    'hard',
        'vref_scale':       1.0,            # 고정속도 이미 raceline에 주입됨
        # ── 비용: 속도추종 강, 라인추종 약 → corridor 활용 ──
        'q_e1':             args.q_e1,      # 낮음 → 바깥 라인 허용
        'q_e2':            10.0,            # heading 안정
        'q_v':              1.0,            # 고정속도 추종 강 (감속 대신 corridor 쓰게)
        'r_delta':          20.0,
        'rd_delta':         10.0,
        'target_laps':      1,
    }
    M.run_town04_racing(raceline_override=rl, config_override=cfg)


if __name__ == '__main__':
    main()
