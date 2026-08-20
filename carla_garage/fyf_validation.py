#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fyf_validation.py
================================================================================
CARLA 텔레메트리의 전륜 횡력 F_yf 신호가 "물리적으로 의미있는가"를 검증한다.

의미있다의 기준:
  (1) 강체 동역학과 정합적인가        → Test 1 (정상원선회), Test 3 (뉴턴-오일러 잔차)
  (2) 타이어 곡선의 형태를 따르는가     → Test 2 (슬립각 vs F_yf)
  (3) 부호/좌표계/단위가 예상대로인가   → Test 0 (신호 정체 확인)

사용법
------
  # 1) 데이터 수집 — MPC로 트랙을 돌며 필요한 모든 신호 로깅 (Test 0/2/3 커버)
  python fyf_validation.py --mode collect --steps 1500 --out fyf_log.npz

  # 2) 분석 + 그림 저장 (headless: PNG로 저장)
  python fyf_validation.py --mode analyze --in fyf_log.npz --outdir fyf_plots

  # 3) (선택) 정상원선회 스윕 — 열린 공간 필요 (Test 1 전용, 벽 주의)
  python fyf_validation.py --mode circle --out fyf_circle.npz

bicycle model 규약
------------------
  차체 좌표: x=전방(+), y=좌측(+),  yaw rate r = +반시계(좌회전)
  전륜 슬립각:  alpha_f = atan2(v_y + l_f * r, v_x) - delta
  후륜 슬립각:  alpha_r = atan2(v_y - l_r * r, v_x)
  정상상태 전축 분담: F_yf ≈ m * a_lat * (l_r / L)
  차체 횡력 성분:      F_yf_body = F_yf_tire * cos(delta)   (타이어 좌표계 가정)
================================================================================
"""

import sys
import argparse
import numpy as np

# ── 차량 파라미터 기본값 (physics_control에서 못 읽으면 이 값 사용) ──
DEFAULT_MASS      = 2380.0     # kg  (AMG racecar 추정)
DEFAULT_WHEELBASE = 3.0242     # m
DEFAULT_MU        = 1.0        # 노면 마찰계수 (포화 상한 μ·F_zf 계산용, 대략치)
GRAVITY           = 9.81


# ============================================================
# 공통: 차량 파라미터 추출
# ============================================================

def extract_vehicle_params(vehicle):
    """physics_control에서 질량·축거·CoG·전륜 조향한계를 직접 추출.
    실패 시 기본값으로 폴백. 반환 dict의 값은 사용자가 startup 로그로 검증 가능."""
    p = {
        'mass':      DEFAULT_MASS,
        'wheelbase': DEFAULT_WHEELBASE,
        'l_f':       DEFAULT_WHEELBASE / 2.0,
        'l_r':       DEFAULT_WHEELBASE / 2.0,
        'front_max_steer_rad': np.deg2rad(70.0),
    }
    try:
        pc = vehicle.get_physics_control()
        p['mass'] = float(pc.mass)

        # 바퀴 위치 (world, cm) → m.  순서 [FL, FR, RL, RR] 가정
        wpos = [np.array([w.position.x, w.position.y, w.position.z]) / 100.0
                for w in pc.wheels]
        front_mid = 0.5 * (wpos[0] + wpos[1])
        rear_mid  = 0.5 * (wpos[2] + wpos[3])
        p['wheelbase'] = float(np.linalg.norm(front_mid - rear_mid))

        # CoG (world): vehicle location + 회전된 center_of_mass(local, m)
        tf = vehicle.get_transform()
        loc = np.array([tf.location.x, tf.location.y, tf.location.z])
        yaw = np.deg2rad(tf.rotation.yaw)
        com_local = np.array([pc.center_of_mass.x, pc.center_of_mass.y])
        R = np.array([[np.cos(yaw), -np.sin(yaw)],
                      [np.sin(yaw),  np.cos(yaw)]])
        com_world_xy = loc[:2] + R @ com_local
        com_world = np.array([com_world_xy[0], com_world_xy[1], loc[2]])

        # 전/후축까지의 종방향 거리 (heading 축 투영)
        hdg = np.array([np.cos(yaw), np.sin(yaw)])
        l_f = float(np.dot(front_mid[:2] - com_world[:2], hdg))
        l_r = float(np.dot(com_world[:2] - rear_mid[:2],  hdg))
        # 부호가 이상하면(뒤집힘) 절댓값 폴백
        p['l_f'] = abs(l_f) if abs(l_f) > 0.1 else p['wheelbase'] / 2.0
        p['l_r'] = abs(l_r) if abs(l_r) > 0.1 else p['wheelbase'] / 2.0

        fms = np.mean([pc.wheels[0].max_steer_angle, pc.wheels[1].max_steer_angle])
        p['front_max_steer_rad'] = float(np.deg2rad(fms))
    except Exception as e:
        print(f"⚠️ physics_control 추출 실패 → 기본값 사용: {e}")

    print("─" * 60)
    print("Vehicle params (검증용):")
    print(f"  mass        = {p['mass']:.1f} kg")
    print(f"  wheelbase L = {p['wheelbase']:.4f} m")
    print(f"  l_f / l_r   = {p['l_f']:.3f} / {p['l_r']:.3f} m")
    print(f"  front δ_max = {np.rad2deg(p['front_max_steer_rad']):.1f}°")
    print("─" * 60)
    return p


def set_spectator(world, vehicle, back=10.0, up=5.0, pitch=-15.0):
    """spectator를 차량 뒤 back m, 위 up m 에 배치해 차량을 내려다보게 한다."""
    import carla
    tf = vehicle.get_transform()
    yaw = np.deg2rad(tf.rotation.yaw)
    cam = carla.Transform(
        carla.Location(x=tf.location.x - back * np.cos(yaw),
                       y=tf.location.y - back * np.sin(yaw),
                       z=tf.location.z + up),
        carla.Rotation(pitch=pitch, yaw=tf.rotation.yaw))
    world.get_spectator().set_transform(cam)


def read_frame_signals(vehicle, params):
    """한 프레임의 원시/파생 신호를 dict로 반환. 텔레메트리 필드는 방어적으로 접근."""
    tf   = vehicle.get_transform()
    vel  = vehicle.get_velocity()          # world m/s
    ang  = vehicle.get_angular_velocity()  # world deg/s
    acc  = vehicle.get_acceleration()      # world m/s²
    ctrl = vehicle.get_control()

    yaw = np.deg2rad(tf.rotation.yaw)
    c, s = np.cos(yaw), np.sin(yaw)

    # world → body (x=전방, y=좌측)
    v_x =  c * vel.x + s * vel.y
    v_y = -s * vel.x + c * vel.y
    a_x =  c * acc.x + s * acc.y
    a_y = -s * acc.x + c * acc.y
    r   = np.deg2rad(ang.z)                # yaw rate rad/s (+CCW)

    # 실제 전륜 조향각 (물리 한계 기준)
    delta = float(ctrl.steer) * params['front_max_steer_rad']

    # 텔레메트리 횡력 (바퀴별). 순서 [FL,FR,RL,RR] 가정.
    fyf_tire = fyr_tire = np.nan
    lat = [np.nan] * 4
    lon = [np.nan] * 4
    try:
        tel = vehicle.get_telemetry_data()
        w = tel.wheels
        lat = [float(getattr(wh, 'lat_force', np.nan)) for wh in w]
        lon = [float(getattr(wh, 'long_force', np.nan)) for wh in w]
        fyf_tire = lat[0] + lat[1]         # 전축 합
        fyr_tire = lat[2] + lat[3]         # 후축 합
    except Exception:
        pass

    speed = np.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

    return {
        'yaw': yaw, 'speed': speed,
        'v_x': v_x, 'v_y': v_y, 'r': r,
        'a_x': a_x, 'a_y': a_y,
        'delta': delta, 'steer_cmd': float(ctrl.steer),
        'throttle': float(ctrl.throttle), 'brake': float(ctrl.brake),
        'fyf_tire': fyf_tire, 'fyr_tire': fyr_tire,
        'lat_fl': lat[0], 'lat_fr': lat[1], 'lat_rl': lat[2], 'lat_rr': lat[3],
        'lon_fl': lon[0], 'lon_fr': lon[1], 'lon_rl': lon[2], 'lon_rr': lon[3],
        'x': tf.location.x, 'y': tf.location.y, 'z': tf.location.z,
    }


LOG_KEYS = ['yaw', 'speed', 'v_x', 'v_y', 'r', 'a_x', 'a_y',
            'delta', 'steer_cmd', 'throttle', 'brake',
            'fyf_tire', 'fyr_tire',
            'lat_fl', 'lat_fr', 'lat_rl', 'lat_rr',
            'lon_fl', 'lon_fr', 'lon_rl', 'lon_rr',
            'x', 'y', 'z']


def save_log(path, records, params):
    arrays = {k: np.array([rec[k] for rec in records], dtype=float) for k in LOG_KEYS}
    arrays['param_mass']      = np.array([params['mass']])
    arrays['param_wheelbase'] = np.array([params['wheelbase']])
    arrays['param_l_f']       = np.array([params['l_f']])
    arrays['param_l_r']       = np.array([params['l_r']])
    arrays['param_front_max_steer_rad'] = np.array([params['front_max_steer_rad']])
    np.savez(path, **arrays)
    print(f"\n✅ Saved {len(records)} frames → {path}")


# ============================================================
# MODE: collect  —  MPC로 트랙 주행하며 신호 수집 (Test 0/2/3)
# ============================================================

def run_collect(args):
    import carla
    from mpc_race_controller_track_v2 import load_raceline, MPCRaceController

    client = carla.Client('localhost', args.port)
    client.set_timeout(120.0)
    world = client.load_world('Track01', carla.MapLayer.NONE)
    for layer in [carla.MapLayer.Foliage, carla.MapLayer.Buildings,
                  carla.MapLayer.ParkedVehicles, carla.MapLayer.Props,
                  carla.MapLayer.StreetLights, carla.MapLayer.Particles]:
        try:
            world.unload_map_layer(layer)
        except Exception:
            pass
    world.set_weather(carla.WeatherParameters.ClearNoon)

    settings = world.get_settings()
    original = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05   # 힘 신호 aliasing 줄이려 20Hz로 촘촘히 수집
    # 물리 substep: aliasing 방지 (Test 2 산점도 품질에 중요)
    try:
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
    except Exception:
        pass
    world.apply_settings(settings)

    raceline, _ = load_raceline('routes/track01_centerline_mincurv7.pkl', v_max=70.0)

    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    bp.set_attribute('role_name', 'hero')
    wp0 = raceline[int(0.5 * len(raceline))]
    # get_map()은 OpenDRIVE 파싱 실패로 죽을 수 있음 → 있으면 z 보정에만 쓰고, 실패 시
    # 넉넉한 높이로 스폰 후 착지 대기(아래 tick 30회)로 대체. 주행은 pkl 레이스라인만 씀.
    z = 1.0
    try:
        road_wp = world.get_map().get_waypoint(
            carla.Location(x=wp0['x'], y=wp0['y'], z=0.0), project_to_road=True)
        if road_wp:
            z = road_wp.transform.location.z + 0.3
    except Exception as e:
        print(f"⚠️ get_map 실패 → 높이 {z}m로 스폰 후 착지 대기: {e}")
    tf = carla.Transform(carla.Location(x=wp0['x'], y=wp0['y'], z=z),
                         carla.Rotation(yaw=np.rad2deg(wp0['yaw'])))
    vehicle = world.try_spawn_actor(bp, tf)
    if vehicle is None:
        tf.location.z += 2.0
        vehicle = world.try_spawn_actor(bp, tf)
    if vehicle is None:
        print("❌ spawn 실패"); world.apply_settings(original); return

    for _ in range(30):
        world.tick()

    set_spectator(world, vehicle)   # 스폰 위치에 spectator 배치

    params = extract_vehicle_params(vehicle)

    mpc_config = {
        'wheelbase': params['wheelbase'], 'max_steer_angle': 1.22,
        'horizon': 15, 'dt': 0.1,
        'Q': [30.0, 30.0, 1.0, 1.0], 'R': [0.04, 1.0], 'Qf': [1.5, 1.5, 0.1, 1.0],
        'a_min': -20.0, 'a_max': 13.0, 'ay_max': 20.0,
        'v_min': 0.0, 'v_max': 70.0, 'discount_rate': 0.82,
        'velocity_scale': 1.0, 'raceline_ds': 2.0, 'target_laps': 3,
        'lateral_limit': 6.0, 'lateral_penalty': 0.0,
        'a_lat_max': 20.0, 'friction_penalty': 0.0,
        'centerline_file': 'routes/track01_centerline.pkl', 'mass': params['mass'],
    }
    mpc = MPCRaceController(vehicle, raceline, config=mpc_config)

    records = []
    print(f"\n🏁 수집 시작 ({args.steps} steps)...")
    try:
        for step in range(args.steps):
            world.tick()
            loc = vehicle.get_location()
            hdg = np.deg2rad(vehicle.get_transform().rotation.yaw)
            wps, _ = mpc.get_lookahead_waypoints(loc, hdg, lookahead=50)
            try:
                tel = vehicle.get_telemetry_data()
                Fyf = tel.wheels[0].lat_force + tel.wheels[1].lat_force
            except Exception:
                Fyf = 0.0
            control, *_ = mpc.step(wps, Fyf=Fyf)
            vehicle.apply_control(control)

            set_spectator(world, vehicle)   # 차량 추적

            records.append(read_frame_signals(vehicle, params))

            if step % 100 == 0:
                rec = records[-1]
                print(f"  [{step:4d}] v={rec['speed']*3.6:5.1f}km/h "
                      f"δ={np.rad2deg(rec['delta']):+5.1f}° "
                      f"r={np.rad2deg(rec['r']):+6.1f}°/s "
                      f"Fyf={rec['fyf_tire']:+9.0f}N")
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨")
    finally:
        save_log(args.out, records, params)
        world.apply_settings(original)
        if vehicle is not None:
            vehicle.destroy()
        print("✅ 정리 완료")


# ============================================================
# MODE: ablation  —  F_yf 기여 증명 (한 번 주행, 두 수식 비교)
# ============================================================
# 한 번 주행하면서 매 스텝 다음 3개를 기록:
#   v_now      : 현재 속도
#   a_cmd, δ   : MPC가 실제 적용한 가속/조향
#   Fyf        : 측정 전륜 횡력
#   v_next     : (다음 tick) 실제 다음 속도
# 오프라인 비교:
#   v_pred_without = v_now + dt·a_cmd                    (kinematic, F_yf 없음)
#   v_pred_with    = v_now + dt·(a_cmd − sinδ·Fyf/m)     (F_yf 항 포함)
#   → 어느 예측이 v_next 에 더 가까운가?  코너(|δ|큼)에서 특히.
# sim dt = MPC dt = 0.1 로 맞춰 1-스텝 예측이 정확히 대응되게 함.

def run_ablation(args):
    import carla
    from mpc_race_controller_track_v2 import load_raceline, MPCRaceController

    client = carla.Client('localhost', args.port)
    client.set_timeout(120.0)
    world = client.load_world('Track01', carla.MapLayer.NONE)
    for layer in [carla.MapLayer.Foliage, carla.MapLayer.Buildings,
                  carla.MapLayer.ParkedVehicles, carla.MapLayer.Props,
                  carla.MapLayer.StreetLights, carla.MapLayer.Particles]:
        try:
            world.unload_map_layer(layer)
        except Exception:
            pass
    world.set_weather(carla.WeatherParameters.ClearNoon)

    settings = world.get_settings()
    original = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1   # ★ MPC dt 와 동일 → 1-스텝 예측 정합
    try:
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
    except Exception:
        pass
    world.apply_settings(settings)

    raceline, _ = load_raceline('routes/track01_centerline_mincurv7.pkl', v_max=70.0)

    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    bp.set_attribute('role_name', 'hero')
    wp0 = raceline[int(0.5 * len(raceline))]
    z = 1.0
    try:
        road_wp = world.get_map().get_waypoint(
            carla.Location(x=wp0['x'], y=wp0['y'], z=0.0), project_to_road=True)
        if road_wp:
            z = road_wp.transform.location.z + 0.3
    except Exception as e:
        print(f"⚠️ get_map 실패 → 높이 {z}m로 스폰: {e}")
    tf = carla.Transform(carla.Location(x=wp0['x'], y=wp0['y'], z=z),
                         carla.Rotation(yaw=np.rad2deg(wp0['yaw'])))
    vehicle = world.try_spawn_actor(bp, tf)
    if vehicle is None:
        tf.location.z += 2.0
        vehicle = world.try_spawn_actor(bp, tf)
    if vehicle is None:
        print("❌ spawn 실패"); world.apply_settings(original); return
    for _ in range(30):
        world.tick()
    set_spectator(world, vehicle)

    params = extract_vehicle_params(vehicle)
    dt   = settings.fixed_delta_seconds
    mass = params['mass']

    mpc_config = {
        'wheelbase': params['wheelbase'], 'max_steer_angle': 1.22,
        'horizon': 15, 'dt': dt,
        'Q': [30.0, 30.0, 1.0, 1.0], 'R': [0.04, 1.0], 'Qf': [1.5, 1.5, 0.1, 1.0],
        'a_min': -20.0, 'a_max': 13.0, 'ay_max': 20.0,
        'v_min': 0.0, 'v_max': 70.0, 'discount_rate': 0.82,
        'velocity_scale': 1.0, 'raceline_ds': 2.0, 'target_laps': 3,
        'lateral_limit': 6.0, 'lateral_penalty': 0.0,
        'a_lat_max': 20.0, 'friction_penalty': 0.0,
        'centerline_file': 'routes/track01_centerline.pkl', 'mass': mass,
    }
    mpc = MPCRaceController(vehicle, raceline, config=mpc_config)

    def cur_speed():
        v = vehicle.get_velocity()
        return float(np.sqrt(v.x**2 + v.y**2 + v.z**2))

    steps_data = []  # (v_now, a_cmd, delta, Fyf)
    v_next_list = []
    print(f"\n🏁 ablation 주행 시작 ({args.steps} steps)...")
    prev = None
    try:
        for step in range(args.steps):
            world.tick()
            # 이전 스텝의 v_next = 지금 측정한 속도
            if prev is not None:
                v_next_list.append(cur_speed())
                steps_data.append(prev)

            v_meas = cur_speed()
            loc = vehicle.get_location()
            hdg = np.deg2rad(vehicle.get_transform().rotation.yaw)
            wps, _ = mpc.get_lookahead_waypoints(loc, hdg, lookahead=50)
            try:
                tel = vehicle.get_telemetry_data()
                Fyf = tel.wheels[0].lat_force + tel.wheels[1].lat_force
            except Exception:
                Fyf = 0.0
            control, accel, _, _, delta_cmd, _ = mpc.step(wps, Fyf=Fyf)
            vehicle.apply_control(control)
            set_spectator(world, vehicle)

            prev = (v_meas, float(accel), float(delta_cmd), float(Fyf))

            if step % 100 == 0:
                print(f"  [{step:4d}] v={v_meas*3.6:5.1f}km/h "
                      f"a={accel:+5.1f} δ={np.rad2deg(delta_cmd):+5.1f}° Fyf={Fyf:+9.0f}N")
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨")
    finally:
        world.apply_settings(original)
        if vehicle is not None:
            vehicle.destroy()

    # ── 배열화 ──
    n = min(len(steps_data), len(v_next_list))
    arr = np.array(steps_data[:n], dtype=float)   # [v_now, a_cmd, delta, Fyf]
    v_next = np.array(v_next_list[:n], dtype=float)
    v0, a_cmd, delta, Fyf = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

    np.savez(args.out, v_now=v0, a_cmd=a_cmd, delta=delta, Fyf=Fyf, v_next=v_next,
             dt=np.array([dt]), mass=np.array([mass]))
    print(f"\n✅ Saved {n} steps → {args.out}")

    analyze_ablation(v0, a_cmd, delta, Fyf, v_next, dt, mass, args.outdir)


def analyze_ablation(v0, a_cmd, delta, Fyf, v_next, dt, mass, outdir):
    import os
    os.makedirs(outdir, exist_ok=True)

    # 두 모델의 1-스텝 예측
    v_pred_without = v0 + dt * a_cmd
    v_pred_with    = v0 + dt * (a_cmd - np.sin(delta) * Fyf / mass)

    err_without = v_next - v_pred_without   # kinematic 이 놓친 부분
    err_with    = v_next - v_pred_with
    fyf_term    = -dt * np.sin(delta) * Fyf / mass   # F_yf 가 더해주는 보정량

    # 이상치 제거 (물리적으로 말 안 되는 큰 점프: substep glitch 등)
    good = np.abs(err_without) < 5.0   # |오차| 5 m/s 이상은 버림
    ew, ei, ft = err_without[good], err_with[good], fyf_term[good]
    dg = delta[good]

    def rmse(x):
        return float(np.sqrt(np.mean(x ** 2)))

    print("\n" + "=" * 64)
    print("F_yf 기여 (1-스텝 속도 예측 오차)")
    print("=" * 64)
    print(f"유효 스텝: {np.sum(good)}")
    print(f"  RMSE  F_yf 없음 : {rmse(ew)*100:.2f} cm/s")
    print(f"  RMSE  F_yf 있음 : {rmse(ei)*100:.2f} cm/s")
    imp = (rmse(ew) - rmse(ei)) / (rmse(ew) + 1e-9) * 100
    print(f"  → 개선율        : {imp:+.1f}%   ({'좋아짐 ✅' if imp > 0 else '차이 없음/악화'})")

    # 코너 구간(|δ|>5°)에서 따로 — F_yf 효과가 큰 곳
    corner = np.abs(dg) > np.deg2rad(5.0)
    if np.sum(corner) > 10:
        print(f"\n  [코너만 |δ|>5°, n={np.sum(corner)}]")
        print(f"  RMSE  F_yf 없음 : {rmse(ew[corner])*100:.2f} cm/s")
        print(f"  RMSE  F_yf 있음 : {rmse(ei[corner])*100:.2f} cm/s")
        impc = (rmse(ew[corner]) - rmse(ei[corner])) / (rmse(ew[corner]) + 1e-9) * 100
        print(f"  → 코너 개선율   : {impc:+.1f}%")

    # 상관: kinematic 이 놓친 오차(ew) 가 F_yf 보정항(ft) 과 정렬되는가
    if np.std(ft) > 1e-6:
        corr = np.corrcoef(ew, ft)[0, 1]
        print(f"\n  놓친 오차 vs F_yf 보정항 상관: {corr:.3f} "
              f"(높을수록 F_yf 가 그 오차를 설명)")
    print("=" * 64)

    # ── 그림 ──
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        # (1) 오차 히스토그램 비교
        ax[0].hist(ew * 100, bins=60, alpha=0.6, label='without F_yf', color='tomato')
        ax[0].hist(ei * 100, bins=60, alpha=0.6, label='with F_yf', color='steelblue')
        ax[0].set_xlabel('1-step v prediction error (cm/s)')
        ax[0].set_ylabel('count'); ax[0].legend()
        ax[0].set_title('prediction error: with vs without F_yf')
        # (2) 놓친 오차 vs F_yf 보정항
        ax[1].scatter(ft * 100, ew * 100, s=6, alpha=0.4)
        lim = np.nanpercentile(np.abs(ew * 100), 99)
        ax[1].plot([-lim, lim], [-lim, lim], 'k--', label='y = x (F_yf explains it)')
        ax[1].set_xlabel('F_yf correction term (cm/s)')
        ax[1].set_ylabel('residual missed by kinematic (cm/s)')
        ax[1].legend(); ax[1].set_title('does F_yf explain the missing residual?')
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f'{outdir}/ablation_fyf.png', dpi=110)
        plt.close(fig)
        print(f"✅ 그림 저장 → {outdir}/ablation_fyf.png")
    except Exception as e:
        print(f"⚠️ 그림 스킵 (numpy 결과는 저장됨): {e}")


# ============================================================
# MODE: compare  —  F_yf 기여 (closed-loop, 두 번 주행)
# ============================================================
# 같은 트랙을 두 번 완주:  Fyf=0 (없음)  vs  Fyf=측정값 (있음)
# 각 run 은 자기 예측으로 자기 제어를 내므로 경로가 달라짐 → end-to-end 성능 비교.
# 지표: 라인 추종오차(ego↔ref), 평균속도, 진행률, MPC 실패수.

def _compare_one_pass(world, raceline, params, use_fyf, steps, tag):
    import carla
    from mpc_race_controller_track_v2 import MPCRaceController

    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    bp.set_attribute('role_name', 'hero')
    wp0 = raceline[int(0.5 * len(raceline))]
    z = 1.0
    try:
        road_wp = world.get_map().get_waypoint(
            carla.Location(x=wp0['x'], y=wp0['y'], z=0.0), project_to_road=True)
        if road_wp:
            z = road_wp.transform.location.z + 0.3
    except Exception:
        pass
    tf = carla.Transform(carla.Location(x=wp0['x'], y=wp0['y'], z=z),
                         carla.Rotation(yaw=np.rad2deg(wp0['yaw'])))
    vehicle = world.try_spawn_actor(bp, tf)
    if vehicle is None:
        tf.location.z += 2.0
        vehicle = world.try_spawn_actor(bp, tf)
    if vehicle is None:
        print(f"❌ [{tag}] spawn 실패"); return None
    for _ in range(30):
        world.tick()

    mpc_config = {
        'wheelbase': params['wheelbase'], 'max_steer_angle': 1.22,
        'horizon': 15, 'dt': 0.1,
        'Q': [30.0, 30.0, 1.0, 1.0], 'R': [0.04, 1.0], 'Qf': [1.5, 1.5, 0.1, 1.0],
        'a_min': -20.0, 'a_max': 13.0, 'ay_max': 20.0,
        'v_min': 0.0, 'v_max': 70.0, 'discount_rate': 0.82,
        'velocity_scale': 1.0, 'raceline_ds': 2.0, 'target_laps': 3,
        'lateral_limit': 6.0, 'lateral_penalty': 0.0,
        'a_lat_max': 20.0, 'friction_penalty': 0.0,
        'centerline_file': 'routes/track01_centerline.pkl', 'mass': params['mass'],
    }
    mpc = MPCRaceController(vehicle, raceline, config=mpc_config)

    speeds, lat_errs, fails = [], [], 0
    print(f"\n🏁 [{tag}] 주행 시작 (Fyf={'측정' if use_fyf else '0'})...")
    for step in range(steps):
        world.tick()
        loc = vehicle.get_location()
        hdg = np.deg2rad(vehicle.get_transform().rotation.yaw)
        wps, _ = mpc.get_lookahead_waypoints(loc, hdg, lookahead=50)
        if use_fyf:
            try:
                tel = vehicle.get_telemetry_data()
                Fyf = tel.wheels[0].lat_force + tel.wheels[1].lat_force
            except Exception:
                Fyf = 0.0
        else:
            Fyf = 0.0
        control, _, _, _, _, ref_traj = mpc.step(wps, Fyf=Fyf)
        vehicle.apply_control(control)
        set_spectator(world, vehicle)

        v = vehicle.get_velocity()
        speeds.append(float(np.sqrt(v.x**2 + v.y**2 + v.z**2)))
        lat_errs.append(float(np.hypot(loc.x - ref_traj[0, 0], loc.y - ref_traj[1, 0])))
        if not getattr(mpc.optimizer, 'last_solve_success', True):
            fails += 1

    progress = mpc.tracker.total_traveled / len(raceline)
    laps = mpc.tracker.lap_count
    vehicle.destroy()

    return {'speeds': np.array(speeds), 'lat_errs': np.array(lat_errs),
            'fails': fails, 'progress': progress, 'laps': laps, 'tag': tag}


def run_compare(args):
    import carla
    from mpc_race_controller_track_v2 import load_raceline

    client = carla.Client('localhost', args.port)
    client.set_timeout(120.0)
    world = client.load_world('Track01', carla.MapLayer.NONE)
    for layer in [carla.MapLayer.Foliage, carla.MapLayer.Buildings,
                  carla.MapLayer.ParkedVehicles, carla.MapLayer.Props,
                  carla.MapLayer.StreetLights, carla.MapLayer.Particles]:
        try:
            world.unload_map_layer(layer)
        except Exception:
            pass
    world.set_weather(carla.WeatherParameters.ClearNoon)

    settings = world.get_settings()
    original = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    try:
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
    except Exception:
        pass
    world.apply_settings(settings)

    raceline, _ = load_raceline('routes/track01_centerline_mincurv7.pkl', v_max=70.0)

    # params 추출용 임시 스폰은 생략 — 첫 pass 안에서 쓰도록 기본 params 계산
    # (physics_control 값이 필요하므로 잠깐 스폰해서 뽑고 파괴)
    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    wp0 = raceline[int(0.5 * len(raceline))]
    tmp_tf = carla.Transform(carla.Location(x=wp0['x'], y=wp0['y'], z=2.0),
                             carla.Rotation(yaw=np.rad2deg(wp0['yaw'])))
    tmpv = world.try_spawn_actor(bp, tmp_tf)
    for _ in range(10):
        world.tick()
    params = extract_vehicle_params(tmpv) if tmpv else {
        'mass': DEFAULT_MASS, 'wheelbase': 2.6324, 'l_f': 0.767, 'l_r': 1.865,
        'front_max_steer_rad': np.deg2rad(70.0)}
    if tmpv:
        tmpv.destroy()

    results = []
    try:
        for use_fyf, tag in [(False, 'without_Fyf'), (True, 'with_Fyf')]:
            r = _compare_one_pass(world, raceline, params, use_fyf, args.steps, tag)
            if r:
                results.append(r)
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨")
    finally:
        world.apply_settings(original)

    # ── 비교 요약 ──
    print("\n" + "=" * 64)
    print("F_yf 기여 (closed-loop, 두 번 주행)")
    print("=" * 64)
    for r in results:
        print(f"[{r['tag']:12s}] "
              f"lat_err mean={np.mean(r['lat_errs']):.2f}m max={np.max(r['lat_errs']):.2f}m | "
              f"v_avg={np.mean(r['speeds'])*3.6:5.1f}km/h | "
              f"progress={r['progress']*100:5.1f}% laps={r['laps']} | "
              f"MPC fails={r['fails']}")
    print("=" * 64)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        os_makedirs = __import__('os').makedirs
        os_makedirs(args.outdir, exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        for r in results:
            ax[0].plot(r['lat_errs'], label=r['tag'], alpha=0.8)
            ax[1].plot(np.array(r['speeds']) * 3.6, label=r['tag'], alpha=0.8)
        ax[0].set_xlabel('step'); ax[0].set_ylabel('lateral error (m)')
        ax[0].legend(); ax[0].set_title('tracking error'); ax[0].grid(alpha=0.3)
        ax[1].set_xlabel('step'); ax[1].set_ylabel('speed (km/h)')
        ax[1].legend(); ax[1].set_title('speed'); ax[1].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f'{args.outdir}/compare_fyf.png', dpi=110)
        plt.close(fig)
        print(f"✅ 그림 저장 → {args.outdir}/compare_fyf.png")
    except Exception as e:
        print(f"⚠️ 그림 스킵: {e}")


# ============================================================
# MODE: circle  —  정상원선회 스윕 (Test 1 전용, 열린 공간 필요)
# ============================================================

def run_circle(args):
    import carla
    client = carla.Client('localhost', args.port)
    client.set_timeout(120.0)
    world = client.get_world()

    settings = world.get_settings()
    original = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    try:
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
    except Exception:
        pass
    world.apply_settings(settings)

    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    bp.set_attribute('role_name', 'hero')
    sp = world.get_map().get_spawn_points()
    vehicle = None
    for spt in sp:
        vehicle = world.try_spawn_actor(bp, spt)
        if vehicle is not None:
            break
    if vehicle is None:
        print("❌ spawn 실패"); world.apply_settings(original); return
    for _ in range(30):
        world.tick()

    set_spectator(world, vehicle)   # 스폰 위치에 spectator 배치

    params = extract_vehicle_params(vehicle)

    # 조향 각도 스윕 × 각 조향에서 스로틀 계단 → 속도 스윕 (정상상태 도달 대기)
    steer_levels    = [0.10, 0.20, 0.35]
    throttle_levels = [0.15, 0.25, 0.35, 0.45, 0.55]
    hold_steps      = 60   # 각 조합 유지 (정상상태 도달)

    records = []
    print("\n🔄 정상원선회 스윕 시작 (Ctrl-C로 중단)...")
    try:
        for steer in steer_levels:
            for thr in throttle_levels:
                for i in range(hold_steps):
                    world.tick()
                    vehicle.apply_control(carla.VehicleControl(
                        throttle=float(thr), steer=float(steer), brake=0.0))
                    set_spectator(world, vehicle)   # 차량 추적
                    if i >= hold_steps // 2:   # 후반부(정상상태 추정)만 기록
                        rec = read_frame_signals(vehicle, params)
                        rec['cmd_steer'] = steer
                        rec['cmd_throttle'] = thr
                        records.append(rec)
                rec = records[-1]
                print(f"  steer={steer:.2f} thr={thr:.2f} → "
                      f"v={rec['speed']*3.6:5.1f}km/h r={np.rad2deg(rec['r']):+6.1f}°/s "
                      f"Fyf={rec['fyf_tire']:+9.0f}N")
            # 다음 조향 전 감속
            for _ in range(40):
                world.tick()
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨")
    finally:
        # circle 로그엔 cmd 필드가 추가되므로 별도 저장
        arrays = {k: np.array([rec.get(k, np.nan) for rec in records], dtype=float)
                  for k in LOG_KEYS + ['cmd_steer', 'cmd_throttle']}
        arrays['param_mass'] = np.array([params['mass']])
        arrays['param_wheelbase'] = np.array([params['wheelbase']])
        arrays['param_l_f'] = np.array([params['l_f']])
        arrays['param_l_r'] = np.array([params['l_r']])
        arrays['param_front_max_steer_rad'] = np.array([params['front_max_steer_rad']])
        np.savez(args.out, **arrays)
        print(f"\n✅ Saved {len(records)} frames → {args.out}")
        world.apply_settings(original)
        if vehicle is not None:
            vehicle.destroy()
        print("✅ 정리 완료")


# ============================================================
# MODE: analyze  —  Test 0/1/2/3 + 그림 저장
# ============================================================

def run_analyze(args):
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    d = np.load(args.infile)
    os.makedirs(args.outdir, exist_ok=True)

    mass = float(d['param_mass'][0])
    L    = float(d['param_wheelbase'][0])
    l_f  = float(d['param_l_f'][0])
    l_r  = float(d['param_l_r'][0])

    v_x   = d['v_x']; v_y = d['v_y']; r = d['r']
    delta = d['delta']; speed = d['speed']
    a_y   = d['a_y']
    fyf_t = d['fyf_tire']; fyr_t = d['fyr_tire']

    # 파생량
    fyf_body = fyf_t * np.cos(delta)          # 차체 횡력 성분 (타이어 좌표계 가정)
    fyr_body = fyr_t                          # 후륜은 조향 없음 → cos0=1
    # 전륜 슬립각 (v_x가 너무 작으면 정의 불안정 → 마스킹)
    moving = v_x > 2.0
    alpha_f = np.full_like(v_x, np.nan)
    alpha_f[moving] = np.arctan2(v_y[moving] + l_f * r[moving], v_x[moving]) - delta[moving]
    a_lat_kin = v_x * r                        # 정상상태 구심가속도 근사

    print("\n" + "=" * 60)
    print("F_yf 검증 리포트")
    print("=" * 60)
    print(f"프레임 수: {len(v_x)}   유효 F_yf: {np.sum(np.isfinite(fyf_t))}")

    # ── Test 0: 신호 정체 (부호/단위/직진 0 확인) ──
    straight = moving & (np.abs(delta) < np.deg2rad(1.0)) & (np.abs(r) < np.deg2rad(2.0))
    if np.any(straight & np.isfinite(fyf_t)):
        fs = fyf_t[straight & np.isfinite(fyf_t)]
        print(f"\n[Test 0] 직진 구간 F_yf: mean={np.mean(fs):+.0f}N "
              f"std={np.std(fs):.0f}N  (0 근처여야 정상)")
    # 부호: 좌회전(r>0)에서 F_yf 부호가 일관적인가
    left  = moving & (r >  np.deg2rad(5)) & np.isfinite(fyf_t)
    right = moving & (r < -np.deg2rad(5)) & np.isfinite(fyf_t)
    if np.any(left) and np.any(right):
        print(f"[Test 0] 좌회전 F_yf 중앙값={np.median(fyf_t[left]):+.0f}N | "
              f"우회전={np.median(fyf_t[right]):+.0f}N  (부호 반대여야 정상)")

    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    t = np.arange(len(v_x)) * 0.05
    ax[0].plot(t, speed * 3.6, 'k'); ax[0].set_ylabel('speed km/h')
    ax[1].plot(t, np.rad2deg(delta), 'b', label='δ')
    ax[1].plot(t, np.rad2deg(r), 'g', alpha=0.6, label='r (°/s)')
    ax[1].legend(); ax[1].set_ylabel('deg, deg/s')
    ax[2].plot(t, fyf_t, 'r', label='F_yf (tire)')
    ax[2].plot(t, fyf_body, 'orange', alpha=0.6, label='F_yf·cosδ (body)')
    ax[2].legend(); ax[2].set_ylabel('N'); ax[2].set_xlabel('t (s)')
    ax[0].set_title('Test 0 — signal time series')
    fig.tight_layout(); fig.savefig(f'{args.outdir}/test0_timeseries.png', dpi=110)
    plt.close(fig)

    # ── Test 2: 슬립각 vs F_yf (타이어 곡선) + 선형 fit → C_αf ──
    m2 = moving & np.isfinite(fyf_body) & np.isfinite(alpha_f)
    C_af = None
    if np.sum(m2) > 20:
        af = alpha_f[m2]; fy = fyf_body[m2]; sp = speed[m2]
        # 선형 구간(|α|<3°) 원점 통과 fit: F = -C * α  (규약상 기울기 부호 주의)
        lin = np.abs(af) < np.deg2rad(3.0)
        if np.sum(lin) > 10:
            # 원점 통과 최소제곱: slope = sum(α·F)/sum(α²)
            slope = np.sum(af[lin] * fy[lin]) / np.sum(af[lin] ** 2)
            C_af = -slope   # F_yf ≈ -C_af·α_f 규약 → C_af = -slope
            print(f"\n[Test 2] 코너링 강성 C_αf ≈ {C_af:,.0f} N/rad "
                  f"({C_af*np.pi/180:,.0f} N/deg)  [선형구간 |α|<3°, n={np.sum(lin)}]")
            # 포화 상한 대략치와 비교
            Fzf = mass * GRAVITY * l_r / L
            print(f"         전축 정적하중 F_zf≈{Fzf:,.0f}N → μ·F_zf≈{DEFAULT_MU*Fzf:,.0f}N "
                  f"(포화 상한 자릿수 비교용)")
            print(f"         측정 |F_yf| 최대={np.nanmax(np.abs(fy)):,.0f}N")

        fig, ax = plt.subplots(figsize=(9, 7))
        sc = ax.scatter(np.rad2deg(af), fy, c=sp * 3.6, s=8, cmap='viridis', alpha=0.6)
        plt.colorbar(sc, label='speed km/h')
        if C_af is not None:
            xx = np.linspace(np.rad2deg(af).min(), np.rad2deg(af).max(), 50)
            ax.plot(xx, -C_af * np.deg2rad(xx), 'r-', lw=2,
                    label=f'linear fit: C_αf={C_af:,.0f} N/rad')
            ax.legend()
        ax.axhline(0, color='gray', lw=0.5); ax.axvline(0, color='gray', lw=0.5)
        ax.set_xlabel('front slip angle α_f (deg)')
        ax.set_ylabel('F_yf·cosδ  (N, body)')
        ax.set_title('Test 2 — tire curve (should be linear→saturating)')
        ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f'{args.outdir}/test2_tire_curve.png', dpi=110)
        plt.close(fig)
    else:
        print("\n[Test 2] 유효 데이터 부족 — 스킵")

    # ── Test 1: 측정 F_yf vs 정상상태 이론값 m·a_lat·(l_r/L) ──
    fyf_theory = mass * a_lat_kin * (l_r / L)
    m1 = moving & np.isfinite(fyf_body) & (np.abs(r) > np.deg2rad(3))
    if np.sum(m1) > 20:
        meas = fyf_body[m1]; theo = fyf_theory[m1]
        # 상관/기울기
        A = np.vstack([theo, np.ones_like(theo)]).T
        gain, offset = np.linalg.lstsq(A, meas, rcond=None)[0]
        corr = np.corrcoef(theo, meas)[0, 1]
        print(f"\n[Test 1] 측정 vs 이론(m·a_lat·l_r/L): "
              f"기울기={gain:.2f} (1.0이상), 상관={corr:.3f}")

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(theo, meas, c=speed[m1] * 3.6, s=8, cmap='plasma', alpha=0.5)
        lim = np.nanpercentile(np.abs(np.concatenate([theo, meas])), 99)
        ax.plot([-lim, lim], [-lim, lim], 'k--', label='y = x (ideal)')
        ax.plot([-lim, lim], [gain * -lim + offset, gain * lim + offset], 'r-',
                label=f'fit slope={gain:.2f}')
        ax.set_xlabel('theory  m·a_lat·(l_r/L)  [N]')
        ax.set_ylabel('measured F_yf·cosδ  [N]')
        ax.set_title('Test 1 — steady-state consistency')
        ax.legend(); ax.grid(alpha=0.3); ax.set_aspect('equal')
        fig.tight_layout(); fig.savefig(f'{args.outdir}/test1_steadystate.png', dpi=110)
        plt.close(fig)
    else:
        print("\n[Test 1] 선회 데이터 부족 — 스킵 (circle 모드 권장)")

    # ── Test 3: 뉴턴-오일러 횡방향 잔차  m·a_y ≟ F_yf·cosδ + F_yr ──
    m3 = moving & np.isfinite(fyf_body) & np.isfinite(fyr_body)
    if np.sum(m3) > 20:
        lhs = mass * a_y[m3]
        rhs = fyf_body[m3] + fyr_body[m3]
        resid = lhs - rhs
        rel = np.std(resid) / (np.std(lhs) + 1e-6)
        print(f"\n[Test 3] 횡방향 잔차: std(resid)={np.std(resid):,.0f}N "
              f"= {rel*100:.1f}% of std(m·a_y)  (작을수록 정합)")
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        ax[0].scatter(lhs, rhs, s=6, alpha=0.4)
        lim = np.nanpercentile(np.abs(lhs), 99)
        ax[0].plot([-lim, lim], [-lim, lim], 'k--')
        ax[0].set_xlabel('m·a_y [N]'); ax[0].set_ylabel('F_yf·cosδ + F_yr [N]')
        ax[0].set_title('Test 3 — lateral balance'); ax[0].grid(alpha=0.3)
        ax[1].hist(resid, bins=60, color='steelblue')
        ax[1].set_xlabel('residual [N]'); ax[1].set_title('residual histogram')
        fig.tight_layout(); fig.savefig(f'{args.outdir}/test3_residual.png', dpi=110)
        plt.close(fig)
    else:
        print("\n[Test 3] 데이터 부족 — 스킵")

    print("\n" + "=" * 60)
    print(f"✅ 그림 저장 → {args.outdir}/")
    print("=" * 60)


# ============================================================
# MODE: test0  —  신호 정체 확인 (부호/좌표계/단위)  ★제일 먼저★
# ============================================================
# track01 레이스라인 불필요. 현재 로드된 맵에서 스폰 → 직진/좌회전/우회전만
# 시키며 F_yf 를 관찰한다.
#   기대: 직진 F_yf≈0 | 좌회전(r>0) 과 우회전(r<0) 에서 F_yf 부호 반대 |
#         전륜(FL+FR) 이 후륜보다 조향에 민감 | 단위 N (수백~수천 N 자릿수)

def run_test0(args):
    import carla
    client = carla.Client('localhost', args.port)
    client.set_timeout(120.0)
    world = client.get_world()   # 현재 로드된 맵 그대로 사용 (맵 로드 안 함)

    settings = world.get_settings()
    original = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    try:
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
    except Exception:
        pass
    world.apply_settings(settings)

    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    bp.set_attribute('role_name', 'hero')
    vehicle = None
    for spt in world.get_map().get_spawn_points():
        vehicle = world.try_spawn_actor(bp, spt)
        if vehicle is not None:
            break
    if vehicle is None:
        print("❌ spawn 실패"); world.apply_settings(original); return
    for _ in range(30):
        world.tick()

    params = extract_vehicle_params(vehicle)

    # (throttle, steer, 지속 tick, 라벨) 시퀀스  —  직진(길게) → 우회전 → 좌회전
    phases = [
        (0.35, 0.0, 200, 'straight'),  # 직진 오래 (200 tick=10s) → F_yf ≈ 0 기대
        (0.0,  0.0,  20, 'coast'),
        (0.4, -0.4,  80, 'right'),     # 우회전 유지
        (0.0,  0.0,  20, 'coast'),
        (0.4,  0.4,  80, 'left'),      # 좌회전 유지
    ]

    import time
    dt_rt = settings.fixed_delta_seconds   # 실시간 페이싱용 (화면에서 실제 속도로 재생)
    last_t = time.time()

    buckets = {'straight': [], 'left': [], 'right': []}
    print("\n🧪 Test 0 시작 (직진→우→좌)...")
    try:
        for thr, steer, dur, label in phases:
            for i in range(dur):
                # 실시간 페이싱: tick이 벽시계 dt_rt 보다 빨리 끝나면 대기
                elapsed = time.time() - last_t
                if elapsed < dt_rt:
                    time.sleep(dt_rt - elapsed)
                last_t = time.time()

                world.tick()
                vehicle.apply_control(carla.VehicleControl(
                    throttle=float(thr), steer=float(steer), brake=0.0))
                set_spectator(world, vehicle)
                rec = read_frame_signals(vehicle, params)
                # 각 페이즈 후반부(정상상태 근처)만 집계
                if label in buckets and i >= dur // 2 and rec['speed'] > 2.0:
                    buckets[label].append(rec)
            rec = read_frame_signals(vehicle, params)
            print(f"  [{label:8s}] v={rec['speed']*3.6:5.1f}km/h "
                  f"δ={np.rad2deg(rec['delta']):+5.1f}° r={np.rad2deg(rec['r']):+6.1f}°/s "
                  f"Fyf={rec['fyf_tire']:+9.0f}N  "
                  f"(FL={rec['lat_fl']:+7.0f} FR={rec['lat_fr']:+7.0f} "
                  f"RL={rec['lat_rl']:+7.0f} RR={rec['lat_rr']:+7.0f})")
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨")
    finally:
        world.apply_settings(original)
        if vehicle is not None:
            vehicle.destroy()

    # ── 판정 ──
    def med(lst, key):
        vals = [r[key] for r in lst if np.isfinite(r[key])]
        return np.median(vals) if vals else np.nan

    print("\n" + "=" * 64)
    print("Test 0 판정 (부호/좌표계/단위)")
    print("=" * 64)
    if buckets['straight']:
        fs = [r['fyf_tire'] for r in buckets['straight'] if np.isfinite(r['fyf_tire'])]
        print(f"[직진]  F_yf mean={np.mean(fs):+8.0f}N  std={np.std(fs):7.0f}N   "
              f"→ {'✅ ~0 근처' if abs(np.mean(fs)) < 3*np.std(fs)+500 else '⚠️ 0에서 벗어남'}")
    fl = med(buckets['left'],  'fyf_tire');  rl = med(buckets['left'],  'r')
    fr = med(buckets['right'], 'fyf_tire');  rr = med(buckets['right'], 'r')
    print(f"[좌회전] r={np.rad2deg(rl):+6.1f}°/s  F_yf={fl:+8.0f}N")
    print(f"[우회전] r={np.rad2deg(rr):+6.1f}°/s  F_yf={fr:+8.0f}N")
    if np.isfinite(fl) and np.isfinite(fr):
        if np.sign(fl) != np.sign(fr):
            print("  ✅ 좌/우 F_yf 부호 반대 — 좌표계/부호 일관")
        else:
            print("  ⚠️ 좌/우 F_yf 부호 동일 — 좌표계 or 바퀴순서 의심")
    # 바퀴순서 확인: 조향(좌/우)에서 전륜 변화가 후륜보다 커야 함
    if buckets['left'] and buckets['straight']:
        d_front = abs(med(buckets['left'], 'lat_fl') + med(buckets['left'], 'lat_fr'))
        d_rear  = abs(med(buckets['left'], 'lat_rl') + med(buckets['left'], 'lat_rr'))
        print(f"[바퀴순서] 좌회전 전축|{d_front:.0f}N| vs 후축|{d_rear:.0f}N|  "
              f"→ {'✅ 전축 우세(FL,FR=front 가정 OK)' if d_front >= d_rear else '⚠️ 후축이 더 큼 — 인덱스 재확인'}")
    print("=" * 64)
    print("단위(N)·자릿수(수백~수천)·직진 0·좌우 부호반대 가 모두 맞으면 Test 0 통과.")
    print("=" * 64)


# ============================================================
def main():
    ap = argparse.ArgumentParser(description="CARLA F_yf 신호 물리 검증")
    ap.add_argument('--mode', required=True,
                    choices=['test0', 'collect', 'circle', 'analyze', 'ablation', 'compare'])
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--steps', type=int, default=1500, help='collect 모드 스텝 수')
    ap.add_argument('--out', default='fyf_log.npz', help='collect/circle 출력 npz')
    ap.add_argument('--in', dest='infile', default='fyf_log.npz', help='analyze 입력 npz')
    ap.add_argument('--outdir', default='fyf_plots', help='analyze 그림 출력 디렉토리')
    args = ap.parse_args()

    if args.mode == 'test0':
        run_test0(args)
    elif args.mode == 'collect':
        run_collect(args)
    elif args.mode == 'circle':
        run_circle(args)
    elif args.mode == 'analyze':
        run_analyze(args)
    elif args.mode == 'ablation':
        run_ablation(args)
    elif args.mode == 'compare':
        run_compare(args)


if __name__ == '__main__':
    main()
