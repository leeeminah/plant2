#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ay_max_identify.py
================================================================================
A1 한계 동정 — 정상원선회(steady-state skidpad)로 AMG racecar 의 횡가속도 그립
포화점을 측정하고, 논문용 ay_max = 포화점 × 안전계수(β) 를 산정한다.

방법 (constant-steer, stepped speed-hold):
  · 고정 조향각(원선회) + 목표속도를 계단식으로 서서히 올려가며 각 속도를 P제어로 유지.
  · 각 속도에서 정상상태(속도 정착 = a_x≈0)에 도달하면 후반 창을 "정상상태 샘플"로 기록.
    → 종방향 가속을 0 근처로 유지하므로 마찰 예산이 전부 횡방향으로 가서 순수 횡그립 한계를 본다.
  · 속도를 올리면 a_y = v²/R 이 증가하다가 타이어가 포화하면:
        - (언더스티어) 앞이 밀려 R 이 커지며 a_y 가 플래토/하락  → ② 그립포화점 = a_y 최대
        - (오버스티어) 뒤가 미끄러져 β(옆미끄럼각) 급증 → ③ 스핀점
  · ① 선형이탈점: a_y 가 조향-이론선형(작은 슬립 가정)에서 벗어나기 시작하는 지점.

산정: ay_max = a_y(②포화) × β,  β 기본 0.8 (요 불안정 마진 + kinematic 유효영역).

측정 규약 (차체좌표 x=전방+, y=좌측+, r=+반시계):
  a_y_meas = 차체 횡가속 (get_acceleration 투영)  — 노이즈 있음
  a_y_kin  = v_x · r                              — 정상상태 구심가속, 깨끗함(주 지표)
  beta     = atan2(v_y, v_x)                      — 차체 옆미끄럼각(스핀 판정용)

사용법:
  # 파일럿 (조향 1개, 빠른 검증)
  python ay_max_identify.py --mode run --steers 0.35 --out ay_pilot.npz
  # 본 스윕
  python ay_max_identify.py --mode run --steers 0.20,0.35,0.55 --out ay_sweep.npz
  # 분석/그림/ay_max 산정 (재실행 없이)
  python ay_max_identify.py --mode analyze --in ay_sweep.npz --beta 0.8
================================================================================
"""
import sys, os, argparse, json
import numpy as np

GRAVITY = 9.81


# ─────────────────────────────────────────────────────────────
def extract_vehicle_params(vehicle):
    p = {'mass': 2380.0, 'wheelbase': 2.6324, 'l_f': 0.72, 'l_r': 1.92,
         'front_max_steer_rad': np.deg2rad(70.0), 'tire_friction': np.nan}
    try:
        import numpy as _np
        pc = vehicle.get_physics_control()
        p['mass'] = float(pc.mass)
        wpos = [_np.array([w.position.x, w.position.y, w.position.z]) / 100.0
                for w in pc.wheels]
        fm = 0.5 * (wpos[0] + wpos[1]); rm = 0.5 * (wpos[2] + wpos[3])
        p['wheelbase'] = float(_np.linalg.norm(fm - rm))
        # CoM 종방향 오프셋으로 l_f/l_r 분배 (center_of_mass.x: +전방)
        com_x = float(pc.center_of_mass.x)
        p['l_f'] = p['wheelbase'] / 2.0 - com_x
        p['l_r'] = p['wheelbase'] / 2.0 + com_x
        p['front_max_steer_rad'] = float(np.deg2rad(
            0.5 * (pc.wheels[0].max_steer_angle + pc.wheels[1].max_steer_angle)))
        try:
            p['tire_friction'] = float(pc.wheels[0].tire_friction)
        except Exception:
            pass
    except Exception as e:
        print(f"⚠️ physics_control 추출 실패 → 기본값: {e}")
    print("─" * 60)
    print("Vehicle params (freeze 대상):")
    print(f"  mass={p['mass']:.1f}kg  L={p['wheelbase']:.4f}m  "
          f"l_f/l_r={p['l_f']:.3f}/{p['l_r']:.3f}m")
    print(f"  δ_max={np.rad2deg(p['front_max_steer_rad']):.1f}°  "
          f"tire_friction={p['tire_friction']}")
    print("─" * 60)
    return p


def set_spectator(world, vehicle, back=12.0, up=8.0, pitch=-25.0):
    import carla
    tf = vehicle.get_transform(); yaw = np.deg2rad(tf.rotation.yaw)
    cam = carla.Transform(
        carla.Location(x=tf.location.x - back * np.cos(yaw),
                       y=tf.location.y - back * np.sin(yaw),
                       z=tf.location.z + up),
        carla.Rotation(pitch=pitch, yaw=tf.rotation.yaw))
    world.get_spectator().set_transform(cam)


def read_signals(vehicle, params):
    tf = vehicle.get_transform()
    vel = vehicle.get_velocity(); acc = vehicle.get_acceleration()
    ang = vehicle.get_angular_velocity(); ctrl = vehicle.get_control()
    yaw = np.deg2rad(tf.rotation.yaw); c, s = np.cos(yaw), np.sin(yaw)
    v_x = c * vel.x + s * vel.y; v_y = -s * vel.x + c * vel.y
    a_x = c * acc.x + s * acc.y; a_y = -s * acc.x + c * acc.y
    r = np.deg2rad(ang.z)
    delta = float(ctrl.steer) * params['front_max_steer_rad']
    speed = float(np.sqrt(vel.x**2 + vel.y**2))
    beta = float(np.arctan2(v_y, v_x)) if v_x > 1.0 else 0.0
    try:                                             # 휠 lateral force 직접측정 (Cf/Cr 식별용) — FL+FR / RL+RR
        tel = vehicle.get_telemetry_data()
        Fyf = tel.wheels[0].lat_force + tel.wheels[1].lat_force
        Fyr = tel.wheels[2].lat_force + tel.wheels[3].lat_force
    except Exception:
        Fyf = Fyr = np.nan
    return dict(yaw=yaw, speed=speed, v_x=v_x, v_y=v_y, r=r, a_x=a_x, a_y=a_y,
                a_y_kin=v_x * r, beta=beta, delta=delta,
                steer_cmd=float(ctrl.steer), throttle=float(ctrl.throttle),
                brake=float(ctrl.brake), x=tf.location.x, y=tf.location.y,
                Fyf=Fyf, Fyr=Fyr)


LOG_KEYS = ['yaw', 'speed', 'v_x', 'v_y', 'r', 'a_x', 'a_y', 'a_y_kin', 'beta',
            'delta', 'steer_cmd', 'throttle', 'brake', 'x', 'y',
            'Fyf', 'Fyr', 'target_v', 'steer_level', 'steady']


# ─────────────────────────────────────────────────────────────
def make_world(client, args):
    import carla
    world = client.load_world(args.map)
    for layer in [carla.MapLayer.Foliage, carla.MapLayer.Buildings,
                  carla.MapLayer.ParkedVehicles, carla.MapLayer.Props,
                  carla.MapLayer.StreetLights, carla.MapLayer.Particles]:
        try: world.unload_map_layer(layer)
        except Exception: pass
    world.set_weather(carla.WeatherParameters.ClearNoon)
    original = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode = True; s.fixed_delta_seconds = 0.05
    try:
        s.substepping = True; s.max_substep_delta_time = 0.01; s.max_substeps = 10
    except Exception: pass
    world.apply_settings(s)
    return world, original


def spawn_amg(world):
    import carla
    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    bp.set_attribute('role_name', 'hero')
    try:
        sps = world.get_map().get_spawn_points()
    except Exception:
        sps = []
    tf = sps[0] if sps else carla.Transform(carla.Location(0, 0, 5.0))
    tf.location.z += 0.5
    v = world.try_spawn_actor(bp, tf)
    if v is None:
        tf.location.z += 3.0; v = world.try_spawn_actor(bp, tf)
    for _ in range(40):
        world.tick()
    return v, tf


def run(args):
    import carla
    client = carla.Client('localhost', args.port); client.set_timeout(120.0)
    world, original = make_world(client, args)
    vehicle, spawn_tf = spawn_amg(world)
    if vehicle is None:
        print("❌ spawn 실패"); world.apply_settings(original); return
    set_spectator(world, vehicle)
    params = extract_vehicle_params(vehicle)

    steer_levels = [float(x) for x in args.steers.split(',')]
    target_speeds = list(np.arange(args.v_start, args.v_end + 1e-6, args.v_step))  # km/h
    hold_steps   = args.hold          # 각 목표속도 유지 스텝(정착)
    steady_tail  = args.hold // 2     # 후반부만 정상상태로 기록

    records = []
    def reset_pose():
        # 정지 후 스폰 자세로 리셋 (원 이탈 방지)
        for _ in range(20):
            world.tick(); vehicle.apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
        vehicle.set_transform(spawn_tf)
        vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))
        vehicle.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
        for _ in range(20):
            world.tick()

    print(f"\n🔄 정상원선회 시험: steers={steer_levels}  "
          f"speeds={target_speeds[0]:.0f}..{target_speeds[-1]:.0f}km/h step{args.v_step:.0f}")
    try:
        for steer in steer_levels:
            reset_pose()
            delta_deg = steer * np.rad2deg(params['front_max_steer_rad'])
            print(f"\n── steer_cmd={steer:.2f} (δ≈{delta_deg:.1f}°) ──")
            # 연속 속도 램프: 목표속도를 ramp_rate(km/h/s)로 선형 상승. 그립 한계에
            # 걸리면 실제 속도가 목표를 못 따라가 플래토 → 그때 a_y=그립최대.
            t = 0.0
            v_plateau_cnt = 0     # 실속도가 목표를 크게 밑도는 연속 스텝(플래토 감지)
            ay_run_max = 0.0
            spd_hist = []
            stop = False; last_report = -1
            max_ticks = int(args.ramp_time / 0.05) + 200
            for k in range(max_ticks):
                world.tick(); t += 0.05
                tv = min(args.v_start + args.ramp_rate * t, args.v_end)   # km/h
                v_now = vehicle.get_velocity()
                v_ms = float(np.sqrt(v_now.x**2 + v_now.y**2))
                err = tv / 3.6 - v_ms
                thr = float(np.clip(0.25 * err, 0.0, 1.0))
                brk = float(np.clip(-0.30 * err, 0.0, 1.0)) if err < -1.0 else 0.0
                vehicle.apply_control(carla.VehicleControl(
                    throttle=thr, brake=brk, steer=float(steer)))
                set_spectator(world, vehicle)
                rec = read_signals(vehicle, params)
                rec['target_v'] = tv; rec['steer_level'] = steer
                # 정상상태 플래그: 종방향 가속이 작음(순수 횡) + 최소 속도
                rec['steady'] = 1.0 if (abs(rec['a_x']) < args.ax_steady
                                        and rec['speed'] > 4.0) else 0.0
                records.append(rec)
                if rec['steady'] > 0.5:
                    ay_run_max = max(ay_run_max, abs(rec['a_y_kin']))

                spd_hist.append(v_ms)
                # 플래토 감지: 목표는 계속 오르는데 실속도가 목표의 80% 미만이고
                # 최근 2초간 속도 증가가 거의 없음 → 그립으로 속도 한계
                if len(spd_hist) > 40:
                    d_spd = (spd_hist[-1] - spd_hist[-40]) * 3.6   # 2초간 km/h 변화
                    if v_ms * 3.6 < 0.80 * tv and d_spd < 1.5 and v_ms > 6.0:
                        v_plateau_cnt += 1
                    else:
                        v_plateau_cnt = max(0, v_plateau_cnt - 1)

                # 주기 로그(1초)
                if k - last_report >= 20:
                    last_report = k
                    print(f"  t={t:4.1f}s tv={tv:5.1f} v={v_ms*3.6:5.1f}km/h "
                          f"ay_kin={rec['a_y_kin']:+6.2f} ay_meas={rec['a_y']:+6.2f} "
                          f"a_x={rec['a_x']:+5.1f} |β|={np.rad2deg(abs(rec['beta'])):4.1f}°")

                # 종료: ①스핀 ②속도 플래토(그립한계 도달, 40스텝=2초 지속) ③목표 끝 도달
                if np.rad2deg(abs(rec['beta'])) > args.spin_beta_deg and v_ms > 6.0:
                    print(f"  ⚠️ β>{args.spin_beta_deg}° → 스핀, 종료"); stop = True
                elif v_plateau_cnt > 40:
                    print(f"  ▶ 속도 플래토(그립한계) v≈{v_ms*3.6:.0f}km/h, "
                          f"ay_max관측≈{ay_run_max:.1f} → 종료"); stop = True
                elif tv >= args.v_end - 1e-6 and abs(err) < 2.0:
                    print(f"  ▶ v_end 도달, 종료"); stop = True
                if stop:
                    break
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨")
    finally:
        arrays = {k: np.array([r.get(k, np.nan) for r in records], dtype=float)
                  for k in LOG_KEYS}
        for pk in ['mass', 'wheelbase', 'l_f', 'l_r', 'front_max_steer_rad',
                   'tire_friction']:
            arrays['param_' + pk] = np.array([params[pk]])
        np.savez(args.out, **arrays)
        print(f"\n✅ Saved {len(records)} frames → {args.out}")
        world.apply_settings(original)
        if vehicle is not None:
            vehicle.destroy()
    analyze_npz(args.out, args.beta, args.outdir)


# ─────────────────────────────────────────────────────────────
def analyze_npz(path, beta_factor, outdir):
    d = np.load(path)
    os.makedirs(outdir, exist_ok=True)
    steady = d['steady'] > 0.5
    steer_lv = d['steer_level']; tv = d['target_v']
    ay_kin = d['a_y_kin']; ay_meas = d['a_y']; beta = d['beta']
    v = d['speed']

    print("\n" + "=" * 64)
    print("정상원선회 그립 포화 분석")
    print("=" * 64)

    # 각 (steer, target_v) 정상상태 대표점
    pts = []  # (steer, v_kmh, ay_kin, ay_meas, beta_deg)
    for lv in np.unique(steer_lv):
        for t in np.unique(tv[steer_lv == lv]):
            m = steady & (steer_lv == lv) & (tv == t)
            if np.sum(m) < 5:
                continue
            pts.append((lv, np.median(v[m]) * 3.6,
                        np.median(ay_kin[m]), np.median(ay_meas[m]),
                        np.rad2deg(np.max(np.abs(beta[m])))))
    pts = np.array(pts)
    if len(pts) == 0:
        print("⚠️ 정상상태 데이터 없음"); return

    # ② 그립포화점 = |ay_kin| 전역 최대 (모든 조향레벨 통합)
    ay_abs = np.abs(pts[:, 2])
    i_sat = int(np.argmax(ay_abs))
    ay_sat = ay_abs[i_sat]
    print(f"관측 정상상태 점 {len(pts)}개 (steer×speed)")
    print(f"② 그립포화 a_y (|ay_kin| 최대) = {ay_sat:.2f} m/s²  = {ay_sat/GRAVITY:.2f} g")
    print(f"   @ steer={pts[i_sat,0]:.2f}, v={pts[i_sat,1]:.1f}km/h, "
          f"ay_meas={pts[i_sat,3]:+.2f}, |β|={pts[i_sat,4]:.1f}°")
    # 측정 a_y 교차검증
    print(f"   (교차검증) 측정 a_y 최대 = {np.max(np.abs(pts[:,3])):.2f} m/s²")

    ay_max = beta_factor * ay_sat
    print("-" * 64)
    print(f"★ ay_max = β × 포화 = {beta_factor} × {ay_sat:.2f} = "
          f"{ay_max:.2f} m/s²  ({ay_max/GRAVITY:.2f} g)")
    print("=" * 64)

    # 그림
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 6))
        for lv in np.unique(pts[:, 0]):
            sel = pts[:, 0] == lv
            order = np.argsort(pts[sel, 1])
            ax[0].plot(pts[sel, 1][order], np.abs(pts[sel, 2])[order], 'o-',
                       label=f'steer={lv:.2f}')
        ax[0].axhline(ay_sat, color='r', ls='--',
                      label=f'saturation={ay_sat:.1f}')
        ax[0].axhline(ay_max, color='g', ls='--',
                      label=f'ay_max=β·sat={ay_max:.1f}')
        ax[0].set_xlabel('steady speed (km/h)')
        ax[0].set_ylabel('|a_y| (m/s²)  [v·r]')
        ax[0].set_title('lateral accel vs speed (grip saturation)')
        ax[0].legend(); ax[0].grid(alpha=0.3)
        # a_y vs beta (스핀 접근)
        sc = ax[1].scatter(pts[:, 4], np.abs(pts[:, 2]), c=pts[:, 1],
                           cmap='viridis', s=40)
        plt.colorbar(sc, ax=ax[1], label='speed km/h')
        ax[1].set_xlabel('|sideslip β| (deg)')
        ax[1].set_ylabel('|a_y| (m/s²)')
        ax[1].set_title('a_y vs sideslip (spin proximity)')
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        out = os.path.join(outdir, 'ay_max_identify.png')
        fig.savefig(out, dpi=120); plt.close(fig)
        print(f"✅ 그림 → {out}")
    except Exception as e:
        print(f"⚠️ 그림 스킵: {e}")

    # 요약 json
    summ = dict(ay_saturation_ms2=float(ay_sat), ay_saturation_g=float(ay_sat / GRAVITY),
                beta_factor=float(beta_factor), ay_max_ms2=float(ay_max),
                ay_max_g=float(ay_max / GRAVITY),
                at_steer=float(pts[i_sat, 0]), at_speed_kmh=float(pts[i_sat, 1]),
                n_points=int(len(pts)))
    with open(os.path.join(outdir, 'ay_max_summary.json'), 'w') as f:
        json.dump(summ, f, indent=2, ensure_ascii=False)
    print(f"✅ 요약 → {os.path.join(outdir, 'ay_max_summary.json')}")


# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['run', 'analyze'])
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--map', default='wideMap')
    ap.add_argument('--steers', default='0.08,0.12,0.20')
    ap.add_argument('--v_start', type=float, default=20.0)
    ap.add_argument('--v_end', type=float, default=160.0)
    ap.add_argument('--v_step', type=float, default=10.0)
    ap.add_argument('--ramp_rate', type=float, default=5.0, help='목표속도 상승률 km/h/s (느릴수록 준정상·선형데이터↑)')
    ap.add_argument('--ramp_time', type=float, default=40.0, help='램프 총시간 s (max_ticks 계산용)')
    ap.add_argument('--ax_steady', type=float, default=2.0, help='|a_x|<이값 → steady 표시 m/s²')
    ap.add_argument('--hold', type=int, default=80, help='각 속도 유지 스텝(정착)')
    ap.add_argument('--spin_beta_deg', type=float, default=35.0,
                    help='이 옆미끄럼각 넘으면 스핀으로 보고 조기 종료')
    ap.add_argument('--beta', type=float, default=0.8, help='안전계수')
    ap.add_argument('--out', default='ay_sweep.npz')
    ap.add_argument('--in', dest='infile', default='ay_sweep.npz')
    ap.add_argument('--outdir', default='fyf_plots')
    args = ap.parse_args()
    if args.mode == 'run':
        run(args)
    else:
        analyze_npz(args.infile, args.beta, args.outdir)


if __name__ == '__main__':
    main()
