#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phaseB: 고속 step-steer 응답 수집 (CARLA measured).
kinematic / dynamic / improved bicycle 모델 예측과 비교할 ground-truth 궤적·상태 로깅.

실험(사용자 스펙):
  초기속도 40 m/s, 초기조향 0, 종가속 입력 0 (정속유지 = a_long≈0),
  t=0.1s 에 조향 step 0.03 rad(≈1.72°) 인가, 총 2 s 응답 수집.

CARLA steer 는 -1~1 정규화값 → steer_cmd = δ_rad / max_steer_angle_rad.
차량 physics(mass, 휠위치→l_f/l_r, max_steer) 도 함께 덤프(모델 파라미터).
"""
import carla, numpy as np, json, math, argparse, os, time

# ── 실험 상수 (사용자 스펙) ─────────────────────────────
INIT_SPEED = 40.0     # m/s
STEER_RAD  = 0.03     # step 조향각 (rad) ≈ 1.72°.  δ_lim@40,ay20.6 ≈ 0.034 이라 안쪽
STEP_TIME  = 0.10     # step 인가 시각 (s)
SIM_TIME   = 2.0      # 총 수집 시간 (s)
DT         = 0.01     # 100 Hz — transient(τ~0.3s) 매끄럽게
L          = 2.6324   # wheelbase (AMG)
OUT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def dump_physics(vehicle, path):
    pc = vehicle.get_physics_control()
    wheels = [{'pos_cm': [w.position.x, w.position.y, w.position.z],
               'max_steer_deg': w.max_steer_angle, 'radius_cm': w.radius,
               'tire_friction': w.tire_friction} for w in pc.wheels]
    d = {'mass': pc.mass,
         'center_of_mass': [pc.center_of_mass.x, pc.center_of_mass.y, pc.center_of_mass.z],
         'drag_coefficient': pc.drag_coefficient,
         'wheels': wheels,   # [FL, FR, RL, RR] world cm at spawn — l_f/l_r 는 여기서 계산
         'max_steer_rad_front': math.radians(pc.wheels[0].max_steer_angle),
         'wheelbase_used': L}
    json.dump(d, open(path, 'w'), indent=2)
    print(f"  physics 덤프 → {path}  (mass={pc.mass:.0f}kg, max_steer={d['max_steer_rad_front']:.3f}rad"
          f"={pc.wheels[0].max_steer_angle:.0f}°)")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--town', default='wideMap')
    ap.add_argument('--x', type=float, default=-300.5)      # racing 직선 (우측 롱 스트레이트)
    ap.add_argument('--y', type=float, default=73.6)
    ap.add_argument('--yaw', type=float, default=90.0)      # +Y 방향(직선 정렬) — 주행결과로 검증필요
    ap.add_argument('--out', default='step_steer_carla.json')
    ap.add_argument('--hold', action='store_true', help='정속유지(throttle P제어). 기본은 coast(a_cmd=0, 사용자 스펙)')
    ap.add_argument('--watch', action='store_true', help='실시간 페이싱(sleep) — spectator로 눈으로 보기')
    ap.add_argument('--topview', action='store_true', help='조감(위에서 내려다봄) 고정카메라 — 커브가 보임 (기본은 후방추종)')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    client = carla.Client('localhost', args.port); client.set_timeout(60.0)
    world = client.load_world(args.town, carla.MapLayer.NONE)
    st = world.get_settings(); st.synchronous_mode = True; st.fixed_delta_seconds = DT
    try:                                              # 0.01 substep 유효화 (버전차로 실패해도 무방)
        st.substepping = True; st.max_substep_delta_time = 0.01; st.max_substeps = 10
    except Exception:
        pass
    world.apply_settings(st)
    spectator = world.get_spectator()

    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    tf = carla.Transform(carla.Location(x=args.x, y=args.y, z=0.5),
                         carla.Rotation(yaw=args.yaw))
    vehicle = world.try_spawn_actor(bp, tf)
    if vehicle is None:
        tf.location.z += 2.0; vehicle = world.try_spawn_actor(bp, tf)
    assert vehicle is not None, "스폰 실패"

    phys = dump_physics(vehicle, os.path.join(OUT_DIR, 'vehicle_params.json'))
    max_steer = phys['max_steer_rad_front']
    steer_cmd_step = STEER_RAD / max_steer          # 정규화 조향명령
    print(f"  δ={STEER_RAD}rad → steer_cmd={steer_cmd_step:.4f}  (÷max_steer {max_steer:.3f})")

    yaw0 = math.radians(args.yaw)
    for _ in range(20):                              # 착지·안정화
        world.tick()
    for _ in range(6):                               # 속도 초기화(재적용 — 맵로드 직후 1회론 실패)
        vehicle.set_target_velocity(carla.Vector3D(INIT_SPEED*math.cos(yaw0),
                                                   INIT_SPEED*math.sin(yaw0), 0.0))
        world.tick()
    v_init = vehicle.get_velocity(); v0 = math.hypot(v_init.x, v_init.y)
    dt_real = world.get_snapshot().timestamp.delta_seconds
    print(f"  초기 v={v0:.1f} m/s (목표 {INIT_SPEED})  |  실제 sim dt={dt_real*1000:.2f} ms (설정 {DT*1000:.0f})")
    if v0 < INIT_SPEED*0.8:
        print("  ⚠ 초기속도 세팅 실패 — 다시 실행 필요 (맵로드 직후 물리 불안정)")

    log = []
    t0 = world.get_snapshot().timestamp.elapsed_seconds
    while True:
        t = world.get_snapshot().timestamp.elapsed_seconds - t0   # 실제 경과시간 (dt 설정과 무관)
        if t > SIM_TIME:
            break
        tf = vehicle.get_transform(); yaw = math.radians(tf.rotation.yaw)
        vel = vehicle.get_velocity(); acc = vehicle.get_acceleration()
        av = vehicle.get_angular_velocity()
        # 휠 횡력 (improved kinematic 의 F_yf 입력, NMPC와 동일) — FL+FR / RL+RR
        try:
            tel = vehicle.get_telemetry_data()
            Fyf = tel.wheels[0].lat_force + tel.wheels[1].lat_force
            Fyr = tel.wheels[2].lat_force + tel.wheels[3].lat_force
        except Exception:
            Fyf = Fyr = 0.0
        v = math.sqrt(vel.x**2 + vel.y**2)
        vx_b =  math.cos(yaw)*vel.x + math.sin(yaw)*vel.y
        vy_b = -math.sin(yaw)*vel.x + math.cos(yaw)*vel.y
        ax_b =  math.cos(yaw)*acc.x + math.sin(yaw)*acc.y
        ay_b = -math.sin(yaw)*acc.x + math.cos(yaw)*acc.y
        yaw_rate = math.radians(av.z)
        steer_norm = 0.0 if t < STEP_TIME else steer_cmd_step
        delta = steer_norm * max_steer
        ay_kin = v**2 * math.tan(delta) / L

        # 종방향: 기본 coast (a_cmd=0, 사용자 스펙) — F_yf 감속효과가 v에 드러남.
        #   --hold 시 40m/s 정속유지(P제어).
        if args.hold:
            err = INIT_SPEED - v
            thr = float(np.clip(0.05*err, 0.0, 0.6)); brk = float(np.clip(-0.05*err, 0.0, 0.6))
        else:
            thr, brk = 0.0, 0.0
        vehicle.apply_control(carla.VehicleControl(throttle=thr, steer=float(steer_norm), brake=brk))
        # spectator: --topview 조감고정(커브 보임) / 기본 후방추종(차 뒤 12m·위 6m)
        if args.topview:
            spectator.set_transform(carla.Transform(   # 기동중심 위 70m서 수직하강 시선
                carla.Location(x=args.x + 35*math.cos(yaw0), y=args.y + 35*math.sin(yaw0), z=70),
                carla.Rotation(pitch=-90, yaw=args.yaw)))
        else:
            spectator.set_transform(carla.Transform(
                carla.Location(x=tf.location.x - 12*math.cos(yaw), y=tf.location.y - 12*math.sin(yaw),
                               z=tf.location.z + 6),
                carla.Rotation(pitch=-18, yaw=tf.rotation.yaw)))

        log.append({'t': t, 'x': tf.location.x, 'y': tf.location.y, 'yaw': yaw,
                    'v': v, 'vx_body': vx_b, 'vy_body': vy_b,
                    'ax_body': ax_b, 'ay_body': ay_b, 'yaw_rate': yaw_rate,
                    'steer_cmd': steer_norm, 'delta_rad': delta,
                    'ay_kin': ay_kin, 'throttle': thr, 'brake': brk,
                    'Fyf': Fyf, 'Fyr': Fyr})
        if args.watch:
            time.sleep(dt_real)
        world.tick()

    out = os.path.join(OUT_DIR, args.out)
    json.dump(log, open(out, 'w'))
    print(f"  ✅ {len(log)} steps ({SIM_TIME}s) → {out}")
    print(f"     최종 v={log[-1]['v']:.1f}m/s  yaw_rate={log[-1]['yaw_rate']:.3f}  ay_meas={log[-1]['ay_body']:.1f}  ay_kin={log[-1]['ay_kin']:.1f}")

    st.synchronous_mode = False; st.fixed_delta_seconds = None; world.apply_settings(st)
    vehicle.destroy()


if __name__ == '__main__':
    main()
