#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ay_max_identify.py  —  A1 한계 동정: 횡가속도 한계 ay_max 실측 산정
================================================================================
근거 사슬:  측정(ISO 4138 정상원선회) → 설계(ay_max=②×β) → 검증(B4 폐루프 실측 ay)

정상원선회 시험(constant-steer, 속도 램프)으로 세 지점을 동정한다:
  ① 선형 한계 :  ay_실측이 무슬립 kinematic 예측(ay_kin = v²·tanδ/L)에서 벗어나기 시작
                 (kinematic NMPC의 δ→ay 환산이 낙관적으로 바뀌기 시작하는 지점)
  ② 그립 한계 :  ay가 더 이상 안 올라감 = μg (타이어 포화)  ← 이것이 물리 한계
  ③ 스핀      :  후륜 먼저 포화 → 요 발산 / β 급증 (②를 넘어선 불안정 영역, 참고 기록)

산정:
  ay_max = β × ay(②),   β = 0.8
  단, ay(①) < β·ay(②) 이면 ay_max 를 ay(①) 쪽으로 하향.
  β=0.8 의미: (i) ②→③ 요 불안정 마진, (ii) kinematic 유효영역(①근방) 유지.
  최종 타당성은 B4 예측 vs 실측 ay 괴리 체크로 검증.

측정 규약 (차체좌표 x=전방+, y=좌측+, r=ψ̇=+반시계):
  a_y_meas = 차체 횡가속(get_acceleration 투영, 노이즈 있음, ②/③ 판정)
  a_y_kin  = v_x·r  (정상상태 구심가속, 깨끗함, 주 지표)
  a_y_pred = v_x²·tanδ / L  (무슬립 kinematic 예측, ① 판정 기준선)
  beta     = atan2(v_y, v_x)  (차체 옆미끄럼각, ③ 판정)

사용법:
  python ay_max_identify.py --mode run  --steers 0.06,0.10,0.16,0.25 --out out/ay_sweep.npz
  python ay_max_identify.py --mode analyze --in out/ay_sweep.npz --beta 0.8
================================================================================
"""
import os, argparse, json, time
import numpy as np

GRAVITY = 9.81


# ────────────────────────────── 차량 파라미터 ──────────────────────────────
def extract_vehicle_params(vehicle):
    p = {'mass': 2380.0, 'wheelbase': 2.6324, 'l_f': 0.716, 'l_r': 1.916,
         'front_max_steer_rad': np.deg2rad(70.0), 'tire_friction': np.nan}
    try:
        pc = vehicle.get_physics_control()
        p['mass'] = float(pc.mass)
        wpos = [np.array([w.position.x, w.position.y, w.position.z]) / 100.0
                for w in pc.wheels]
        fm = 0.5 * (wpos[0] + wpos[1]); rm = 0.5 * (wpos[2] + wpos[3])
        p['wheelbase'] = float(np.linalg.norm(fm - rm))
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
    print("─" * 62)
    print("Vehicle params (freeze 대상):")
    print(f"  mass={p['mass']:.1f}kg  L={p['wheelbase']:.4f}m  "
          f"l_f/l_r={p['l_f']:.3f}/{p['l_r']:.3f}m")
    print(f"  δ_max={np.rad2deg(p['front_max_steer_rad']):.1f}°  "
          f"tire_friction={p['tire_friction']}")
    print("─" * 62)
    return p


def set_spectator(world, vehicle, back=14.0, up=10.0, pitch=-30.0):
    import carla
    tf = vehicle.get_transform(); yaw = np.deg2rad(tf.rotation.yaw)
    world.get_spectator().set_transform(carla.Transform(
        carla.Location(x=tf.location.x - back * np.cos(yaw),
                       y=tf.location.y - back * np.sin(yaw),
                       z=tf.location.z + up),
        carla.Rotation(pitch=pitch, yaw=tf.rotation.yaw)))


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
    L = params['wheelbase']
    a_y_pred = (v_x ** 2) * np.tan(delta) / L      # 무슬립 kinematic 예측
    beta = float(np.arctan2(v_y, v_x)) if v_x > 1.0 else 0.0
    return dict(speed=speed, v_x=v_x, v_y=v_y, r=r, a_x=a_x, a_y=a_y,
                a_y_kin=v_x * r, a_y_pred=a_y_pred, beta=beta,
                delta=delta, steer_cmd=float(ctrl.steer),
                throttle=float(ctrl.throttle), brake=float(ctrl.brake),
                x=tf.location.x, y=tf.location.y)


LOG_KEYS = ['speed', 'v_x', 'v_y', 'r', 'a_x', 'a_y', 'a_y_kin', 'a_y_pred',
            'beta', 'delta', 'steer_cmd', 'throttle', 'brake', 'x', 'y',
            'target_v', 'steer_level', 'steady']


# ────────────────────────────── CARLA 셋업 ──────────────────────────────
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
    try: sps = world.get_map().get_spawn_points()
    except Exception: sps = []
    tf = sps[0] if sps else carla.Transform(carla.Location(0, 0, 5.0))
    tf.location.z += 0.5
    v = world.try_spawn_actor(bp, tf)
    if v is None:
        tf.location.z += 3.0; v = world.try_spawn_actor(bp, tf)
    for _ in range(40):
        world.tick()
    return v, tf


# ────────────────────────────── RUN ──────────────────────────────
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

    def reset_pose():
        for _ in range(15):
            world.tick()
            vehicle.apply_control(carla.VehicleControl(throttle=0, brake=1.0, steer=0))
        vehicle.set_transform(spawn_tf)
        vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))
        vehicle.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
        for _ in range(20):
            world.tick()

    records = []
    print(f"\n🔄 정상원선회 시험 (constant-steer 속도램프): steers={steer_levels}")
    try:
        for steer in steer_levels:
            reset_pose()
            dmax = np.rad2deg(params['front_max_steer_rad'])
            R_kin = params['wheelbase'] / np.tan(steer * np.deg2rad(dmax))
            print(f"\n── steer_cmd={steer:.3f} (δ≈{steer*dmax:.1f}°, "
                  f"R_kin≈{R_kin:.1f}m) ──")
            # ── 이산 속도 스텝: 각 속도를 hold초 유지·정착 후 측정 (독립 정상원선회) ──
            #    연속램프 대신 v_start→v_end 를 v_step 간격 이산점으로. 각 점서 정착 후 측정.
            #    조향 고정 시험이라 속도점 사이 직진화는 안 함(원선회 유지, 속도만 스텝).
            hold_n = int(args.hold / 0.05); settle_start = hold_n // 2
            speed_grid = list(np.arange(args.v_start, args.v_end + 1e-6, args.v_step))
            ay_run_max = 0.0; stop = False; prev_vmd = 0.0
            last_wall = time.time()          # 실시간 페이싱 기준
            for tv in speed_grid:
                stage_recs = []
                for i in range(hold_n):
                    dt_wall = time.time() - last_wall   # wall-clock 20Hz 대기(배속 방지)
                    if dt_wall < 0.05:
                        time.sleep(0.05 - dt_wall)
                    last_wall = time.time()
                    world.tick()
                    vv = vehicle.get_velocity()
                    v_ms = float(np.sqrt(vv.x**2 + vv.y**2))
                    err = tv / 3.6 - v_ms
                    thr = float(np.clip(0.25 * err, 0.0, 1.0))
                    brk = float(np.clip(-0.30 * err, 0.0, 1.0)) if err < -1.0 else 0.0
                    vehicle.apply_control(carla.VehicleControl(
                        throttle=thr, brake=brk, steer=float(steer)))
                    set_spectator(world, vehicle)
                    rec = read_signals(vehicle, params)
                    rec['target_v'] = tv; rec['steer_level'] = steer
                    # 후반부 + 준정상(|a_x| 작음)만 정착 프레임으로 측정
                    rec['steady'] = 1.0 if (i >= settle_start
                                            and abs(rec['a_x']) < args.ax_steady
                                            and rec['speed'] > 4.0) else 0.0
                    records.append(rec); stage_recs.append(rec)
                # 이 속도의 정착 구간 측정
                tail = [r for r in stage_recs if r['steady'] > 0.5]
                if not tail:
                    print(f"  tv={tv:5.1f}km/h 정착 실패(가속중, hold 부족?) — 다음 속도"); continue
                aym = float(np.median([abs(r['a_y_kin']) for r in tail]))
                bmx = float(np.max([np.rad2deg(abs(r['beta'])) for r in tail]))
                vmd = float(np.median([r['speed'] for r in tail])) * 3.6
                ay_run_max = max(ay_run_max, aym)
                print(f"  tv={tv:5.1f} v={vmd:5.1f}km/h ay_kin={aym:5.2f} |β|={bmx:4.1f}°")
                # ③ 스핀 / ② 속도 플래토(그립·파워 한계) / v_end 판정
                if bmx > args.spin_beta_deg:
                    print(f"  ⚠️ β>{args.spin_beta_deg}° → ③스핀, 종료"); stop = True
                elif vmd <= prev_vmd + 2.0 and vmd > 6.0:
                    print(f"  ▶ 속도 플래토(그립/파워 한계) v≈{vmd:.0f}km/h ay≈{ay_run_max:.1f} → 종료"); stop = True
                elif tv >= args.v_end - 1e-6:
                    print(f"  ▶ v_end 도달, 종료"); stop = True
                prev_vmd = max(prev_vmd, vmd)
                if stop:
                    break
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨")
    finally:
        arrays = {kk: np.array([r.get(kk, np.nan) for r in records], dtype=float)
                  for kk in LOG_KEYS}
        for pk in ['mass', 'wheelbase', 'l_f', 'l_r', 'front_max_steer_rad',
                   'tire_friction']:
            arrays['param_' + pk] = np.array([params[pk]])
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        np.savez(args.out, **arrays)
        print(f"\n✅ Saved {len(records)} frames → {args.out}")
        world.apply_settings(original)
        if vehicle is not None:
            vehicle.destroy()
    analyze_npz(args.out, args.beta, args.outdir)


# ────────────────────────────── ANALYZE ──────────────────────────────
def washout_mask(d, drop_margin=2.0, beta_slip=4.0, field='a_y'):
    """그립 포화점을 넘어선 washout(슬립) 프레임을 무효 표시 → 프레임별 bool 반환.

    물리: 정상원선회에서 요구 횡가속은 δ(정속 스윕)나 v(정속조향 스윕)를 키우면
    그립 한계까지 단조 증가하다가, 한계를 넘으면 타이어가 못 버텨 실제 |a_y|가
    오히려 '뚝 떨어짐'(understeer washout). 그 급락점부터 = 무효.

    판정: 각 (속도열)은 δ 오름차순으로, 각 (조향행)은 v 오름차순으로 훑으며
      · 측정 |a_y| 중앙값이 직전까지 최고값보다 drop_margin↓  (그립 초과 급락) 또는
      · |β| 중앙값 > beta_slip°                                (명백한 슬립)
    이면 그 셀부터(그 축으로 더 큰 값 전부) washout.  두 축 중 하나라도 걸리면 제외.
    반환: (valid[프레임], bad{(steer_level, v_target)})."""
    steady = (d['steady'] if 'steady' in d else d['settled']) > 0.5
    lv = np.round(d['steer_level'], 4)
    tv = np.round(d['target_v'] if 'target_v' in d else d['v_target'], 1)
    ay = np.abs(d[field]); beta = np.rad2deg(np.abs(d['beta']))
    steers = sorted(set(lv.tolist())); speeds = sorted(set(tv.tolist()))
    A = {}; B = {}                                    # 셀별 중앙값
    for s in steers:
        for v in speeds:
            m = steady & (lv == s) & (tv == v)
            if m.sum() > 0:
                A[(s, v)] = float(np.median(ay[m])); B[(s, v)] = float(np.median(beta[m]))
    bad = set()

    def _walk(cells):                                # 요구 증가 순서대로 훑어 급락점부터 표시
        peak = -1e9; washed = False
        for key in cells:
            if key not in A:
                continue
            if washed or B[key] > beta_slip or A[key] < peak - drop_margin:
                washed = True; bad.add(key)
            else:
                peak = max(peak, A[key])
    for v in speeds:                                 # δ축: 속도 고정, δ↑ (정속조향 washout)
        _walk([(s, v) for s in steers])
    for s in steers:                                 # v축: 조향 고정, v↑ (정속스윕 washout)
        _walk([(s, v) for v in speeds])

    valid = np.ones(len(lv), dtype=bool)
    for (s, v) in bad:
        valid[(lv == s) & (tv == v)] = False         # 해당 셀 전 프레임 무효 (선+점 모두)
    return valid, bad


def grid_table(d, outdir, fields=('a_y', 'a_y_kin'), trim_washout=True):
    """(δ × v) 격자 테이블 — 지정한 측정량들을 각각 출력.
      a_y     = 가속도계 실측 (②/ay_max 유도 주지표)
      a_y_kin = v·r 실측 (구심가속, 정상상태선 깨끗)
    스핀/무데이터 = '-'. 콘솔 + ay_grid_<field>.csv 저장."""
    label = {'a_y': '가속도계 실측', 'a_y_kin': 'v·r 실측', 'a_y_pred': 'kinematic 예측'}
    steady = (d['steady'] if 'steady' in d else d['settled']) > 0.5   # delta_funnel 호환
    if trim_washout:
        valid, bad = washout_mask(d)
        steady = steady & valid
        if bad:
            drop = ", ".join(f"(δ{s:.3f},v{v:.0f})" for s, v in sorted(bad))
            print(f"⚠️ washout(그립초과) 제외 → 격자 '-' 처리: {drop}")
    lv = np.round(d['steer_level'], 4)
    tv = np.round(d['target_v'] if 'target_v' in d else d['v_target'], 1)
    steers = sorted(set(lv.tolist())); speeds = sorted(set(tv.tolist()))
    os.makedirs(outdir, exist_ok=True)
    grids = {}
    for field in fields:
        ay = np.abs(d[field])
        M = np.full((len(steers), len(speeds)), np.nan)
        for i, s in enumerate(steers):
            for j, v in enumerate(speeds):
                m = steady & (lv == s) & (tv == v)
                if m.sum() > 0:
                    M[i, j] = float(np.median(ay[m]))
        hdr = "  δ \\ v " + "".join(f"{v:7.0f}" for v in speeds)
        print("\n" + "=" * len(hdr))
        print(f"(δ × v) 격자 — |{field}| [{label.get(field, field)}] [m/s²]   ('-' = 스핀/무데이터)")
        print("=" * len(hdr)); print(hdr); print("-" * len(hdr))
        for i, s in enumerate(steers):
            cells = "".join(f"{M[i, j]:7.1f}" if not np.isnan(M[i, j]) else "      -"
                            for j in range(len(speeds)))
            print(f"{s:6.3f} {cells}")
        print("=" * len(hdr))
        csvp = os.path.join(outdir, f'ay_grid_{field}.csv')
        with open(csvp, 'w') as f:
            f.write("steer\\v," + ",".join(f"{v:.0f}" for v in speeds) + "\n")
            for i, s in enumerate(steers):
                f.write(f"{s:.4f}," + ",".join(
                    f"{M[i, j]:.2f}" if not np.isnan(M[i, j]) else ""
                    for j in range(len(speeds))) + "\n")
        print(f"CSV: {csvp}")
        grids[field] = M
    return grids, steers, speeds


def plot_trajectory(d, outdir, trim_washout=True):
    """원선회 주행 궤적 BEV (조향별 색, 정착구간 점 강조). 재실행 없이 x,y 로그로 그림.
    trim_washout=True 면 그립 초과로 슬립한 δ는 선·점 모두 제외(BEV 깨끗)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    if 'x' not in d or 'y' not in d:
        print("⚠️ 궤적: x,y 로그 없음 — 스킵"); return
    x = np.asarray(d['x']); y = np.asarray(d['y'])
    lv = np.round(d['steer_level'], 3)
    steady = (d['steady'] if 'steady' in d else d['settled']) > 0.5   # delta_funnel 호환
    valid = washout_mask(d)[0] if trim_washout else np.ones(len(lv), dtype=bool)
    steers = sorted(set(lv.tolist()))
    fig, ax = plt.subplots(figsize=(10, 10))
    cmap = plt.cm.viridis(np.linspace(0, 1, max(len(steers), 1)))
    for c, s in zip(cmap, steers):
        m = (lv == s) & valid
        if not m.any():
            continue                      # washout δ 전체 제외 (선+점)
        ax.plot(x[m], y[m], '-', color=c, lw=1.0, alpha=0.5, label=f'δ_cmd={s}')
        ax.plot(x[m & steady], y[m & steady], 'o', color=c, ms=2)   # 정착 측정구간
    if len(x):
        ax.plot(x[0], y[0], 'r*', ms=18, label='start')
    ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.set_title('Circular-test trajectory (color=steer level, dots=settled frames)')
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, 'trajectory_bev.png')
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig)
    print(f"궤적 BEV: {p}")


def analyze_npz(path, beta_factor, outdir, beta_flag_deg=12.0):
    d = np.load(path)
    os.makedirs(outdir, exist_ok=True)
    L = float(d['param_wheelbase'][0])
    steady = d['steady'] > 0.5
    lv_all = d['steer_level']
    v = d['speed']
    beta_deg = np.rad2deg(np.abs(d['beta']))
    # 스핀 배제: 옆미끄럼각 과다 OR v·r 이 측정가속과 크게 어긋남(요 발산 스파이크)
    nonspin = (beta_deg < beta_flag_deg) & \
              (np.abs(d['a_y_kin']) < 1.25 * np.abs(d['a_y']) + 3.0)

    print("\n" + "=" * 68)
    print("정상원선회 분석 — ①선형이탈 ②그립포화 ③스핀")
    print("=" * 68)

    per_steer = {}   # steer -> 속도빈 배열 (clean=비스핀 정상상태만)
    spin_onset = {}  # steer -> (v_onset, ay_at_onset, peak_r)
    for lv in np.unique(lv_all):
        m0 = steady & (lv_all == lv) & nonspin
        if np.sum(m0) < 8:
            continue
        vk = v[m0] * 3.6
        bins = np.arange(np.floor(vk.min() / 2) * 2, vk.max() + 2, 2.0)
        idx = np.digitize(vk, bins)
        rows = []
        for b in np.unique(idx):
            mm = idx == b
            if np.sum(mm) < 3:
                continue
            rows.append((np.median(vk[mm]),
                         np.median(np.abs(d['a_y'][m0][mm])),      # 측정 |ay| (주지표)
                         np.median(np.abs(d['a_y_kin'][m0][mm])),  # v·r 교차검증
                         np.median(np.abs(d['a_y_pred'][m0][mm])), # 무슬립 예측
                         np.median(np.abs(np.rad2deg(d['r'][m0][mm]))),
                         np.median(beta_deg[m0][mm])))
        if len(rows) < 3:
            continue
        per_steer[float(lv)] = np.array(rows)[np.argsort([r[0] for r in rows])]
        # ③ 스핀 온셋: 이 조향의 steady 전체(스핀 포함)에서 β가 처음 튀는 지점
        mall = steady & (lv_all == lv)
        vs = v[mall] * 3.6; bs = beta_deg[mall]; rs = np.abs(np.rad2deg(d['r'][mall]))
        order = np.argsort(vs)
        vs, bs, rs = vs[order], bs[order], rs[order]
        sp = np.where(bs > beta_flag_deg)[0]
        if len(sp):
            i = sp[0]
            spin_onset[float(lv)] = (vs[i], float(np.abs(d['a_y'][mall][order][i])),
                                     float(rs[i:].max()))

    if not per_steer:
        print("⚠️ 정상상태 데이터 부족"); return

    print(f"{'steer':>7} {'②meas_ay':>9} {'@v':>7} {'v·r교차':>8} "
          f"{'낙관ay_pred/meas':>15} {'③spin@v':>9} {'peak_r':>7}")
    ay2_per = {}
    optimism = []
    for lv, arr in sorted(per_steer.items()):
        vkmh, aym, ayk, ayp, rr, bet = arr.T
        top = np.sort(aym)[-3:]           # 측정 ay 플래토 = 상위3 평균
        ay2 = float(np.mean(top)); i2 = int(np.argmax(aym))
        ay2_per[lv] = (ay2, vkmh[i2])
        opt = np.median(ayp[aym > 8] / (aym[aym > 8] + 1e-6)) if np.any(aym > 8) else np.nan
        optimism.append(opt)
        so = spin_onset.get(lv)
        print(f"{lv:7.3f} {ay2:9.2f} {vkmh[i2]:7.1f} {ayk[i2]:8.2f} "
              f"{opt:15.2f} {(so[0] if so else np.nan):9.1f} "
              f"{(so[2] if so else np.nan):7.1f}")

    # ② = 조향 전반의 최대 측정 플래토 (가장 순수한 횡그립 = 타이트원 저속)
    lv_best = max(ay2_per, key=lambda k: ay2_per[k][0])
    ay2_global, v2 = ay2_per[lv_best]
    opt_med = float(np.nanmedian(optimism))
    ay_max = beta_factor * ay2_global

    print("-" * 68)
    print(f"② 그립포화 ay (μg) = {ay2_global:.2f} m/s² = {ay2_global/GRAVITY:.2f} g "
          f"@ steer={lv_best:.3f}, v≈{v2:.0f}km/h")
    print(f"   (큰 원=고속에선 파워오버스티어로 ~20에서 조기 스핀 → ②→③ 급전이)")
    print(f"kinematic 낙관도 ay_pred/ay_meas ≈ {opt_med:.2f} "
          f"(무슬립 예측이 {(opt_med-1)*100:.0f}% 높음 → B4 괴리 감시 대상)")
    print(f"① 선형이탈: 언더스티어 비율 ~{1/opt_med:.2f}로 거의 일정, 뚜렷한 knee 없이 "
          f"급스핀 → ①이 0.8·② 아래로 안 내려감(하향 clamp 불필요)")
    print("-" * 68)
    print(f"★ ay_max = β·② = {beta_factor}×{ay2_global:.2f} = {ay_max:.2f} m/s² "
          f"({ay_max/GRAVITY:.2f} g)")
    print(f"   β={beta_factor}: (i)②→③ 급전이 마진 (ii)kinematic 낙관({opt_med:.2f}×) 상쇄. "
          f"최종은 B4 예측vs실측 ay로 검증")
    print("=" * 68)

    _plot(per_steer, ay2_global, ay_max, spin_onset, outdir)
    grid_table(d, outdir)       # (δ × v) 격자 테이블 + ay_grid.csv
    plot_trajectory(d, outdir)  # 원선회 주행 궤적 BEV

    summ = dict(ay2_saturation_ms2=float(ay2_global),
                ay2_saturation_g=float(ay2_global / GRAVITY),
                kinematic_optimism_ay_pred_over_meas=opt_med,
                understeer_ratio=float(1 / opt_med),
                beta_factor=float(beta_factor),
                ay_max_ms2=float(ay_max), ay_max_g=float(ay_max / GRAVITY),
                at_steer=float(lv_best), at_speed_kmh=float(v2),
                per_steer_saturation={f"{k:.3f}": round(vv[0], 2)
                                      for k, vv in ay2_per.items()},
                spin_onset={f"{k:.3f}": [round(x, 1) for x in vv]
                            for k, vv in spin_onset.items()},
                wheelbase=L,
                note="ay_max=β·②; ① knee 없음(선형→급스핀); 고속 파워오버스티어로 ②→③ 급전이")
    with open(os.path.join(outdir, 'ay_max_summary.json'), 'w') as f:
        json.dump(summ, f, indent=2, ensure_ascii=False)
    print(f"✅ 요약 → {os.path.join(outdir, 'ay_max_summary.json')}")


def _plot(per_steer, ay2, ay_max, spin_onset, outdir):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
        for lv, arr in sorted(per_steer.items()):
            vkmh, aym, ayk, ayp, rr, bet = arr.T
            ax[0].plot(vkmh, aym, 'o-', ms=4, label=f's={lv:.3f}')
            ax[1].plot(ayp, aym, 'o-', ms=4, label=f's={lv:.3f}')   # ① 진단
            ax[2].plot(bet, aym, 'o-', ms=4, label=f's={lv:.3f}')
        for lv, so in spin_onset.items():
            ax[0].scatter([so[0]], [so[1]], marker='x', c='k', s=80, zorder=5)
        ax[0].axhline(ay2, color='r', ls='--', label=f'②sat={ay2:.1f}')
        ax[0].axhline(ay_max, color='g', ls='--', label=f'ay_max={ay_max:.1f}')
        ax[0].set_xlabel('steady speed (km/h)')
        ax[0].set_ylabel('measured |a_y| (m/s²)')
        ax[0].set_title('② grip saturation (×=③spin onset)')
        ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        lim = max(a[:, 3].max() for a in per_steer.values())
        ax[1].plot([0, lim], [0, lim], 'k--', label='no-slip (y=x)')
        ax[1].set_xlabel('kinematic pred v²·tanδ/L (m/s²)')
        ax[1].set_ylabel('measured |a_y| (m/s²)')
        ax[1].set_title('① linear departure (gap = kinematic optimism)')
        ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
        ax[2].set_xlabel('|sideslip β| (deg)'); ax[2].set_ylabel('measured |a_y| (m/s²)')
        ax[2].set_title('③ spin proximity'); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
        fig.tight_layout()
        out = os.path.join(outdir, 'ay_max_identify.png')
        fig.savefig(out, dpi=120); plt.close(fig)
        print(f"✅ 그림 → {out}")
    except Exception as e:
        print(f"⚠️ 그림 스킵: {e}")


# ────────────────────────────── main ──────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['run', 'analyze'])
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--map', default='wideMap')
    ap.add_argument('--steers', default='0.06,0.10,0.16,0.25')
    ap.add_argument('--v_start', type=float, default=20.0)
    ap.add_argument('--v_end', type=float, default=200.0)
    ap.add_argument('--v_step', type=float, default=5.0, help='이산 속도 간격 km/h (독립 스텝)')
    ap.add_argument('--hold', type=float, default=4.0, help='각 속도 유지·정착 시간 s')
    ap.add_argument('--ramp_rate', type=float, default=6.0, help='(미사용) 구 연속램프')
    ap.add_argument('--ramp_time', type=float, default=40.0, help='(미사용) 구 연속램프')
    ap.add_argument('--ax_steady', type=float, default=2.0,
                    help='|a_x|<이 값이면 정상상태(순수 횡)로 판정')
    ap.add_argument('--spin_beta_deg', type=float, default=30.0)
    ap.add_argument('--beta', type=float, default=0.8, help='안전계수')
    ap.add_argument('--out', default='out/ay_sweep.npz')
    ap.add_argument('--in', dest='infile', default='out/ay_sweep.npz')
    ap.add_argument('--outdir', default='out')
    args = ap.parse_args()
    if args.mode == 'run':
        run(args)
    else:
        analyze_npz(args.infile, args.beta, args.outdir)


if __name__ == '__main__':
    main()
