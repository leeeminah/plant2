#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
delta_funnel_test.py  —  정속 유지 + 조향 계단(constant-speed stepped-steer)
================================================================================
속도를 고정하고 조향 δ를 작은 계단으로 올리며 각 계단의 정착 구간만 평균한다.
δ 깔때기 제약(|δ| ≤ atan(ay_max·L/v²))이 속도별이므로, 속도별 δ vs ay 곡선을 직접 매핑.

계단폭(사용자 지정, 속도별):
  v50: 0.02  v100: 0.01  v150: 0.005  v200: 0.002   (ay 증분이 비슷하도록 고속일수록 작게)
각 계단 hold초 유지 → 후반 정착 구간만 평균.

각 속도에서 동정:
  ① 선형이탈 : ay_meas 가 무슬립 예측(v²·tanδ/L)에서 벌어지기 시작하는 δ
  ② 그립포화 : ay_meas 가 더 안 오르는 δ (그 속도의 최대 횡가속)
  ③ 스핀     : β 급증 / 요 발산 (그 속도의 스핀 δ)
  + 깔때기 검증: 스핀-δ vs 깔때기경계 δ_lim=atan(ay_max·L/v²) 비교 (제약이 스핀 전에 멈추나)

사용법:
  python delta_funnel_test.py --mode run  --speeds 50,100,150,200 \
         --steps 0.02,0.01,0.005,0.002 --hold 4 --out out/funnel.npz
  python delta_funnel_test.py --mode analyze --in out/funnel.npz --ay_max 20.6

규약: 차체 x=전방+, y=좌측+, r=ψ̇=+반시계.  ay_kin=v_x·r, ay_pred=v_x²·tanδ/L, β=atan2(v_y,v_x)
================================================================================
"""
import os, argparse, json, time
import numpy as np
from ay_max_identify import grid_table, plot_trajectory, washout_mask   # (δ×v) 격자·궤적·washout 재사용

GRAVITY = 9.81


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
        p['l_f'] = p['wheelbase'] / 2 - com_x; p['l_r'] = p['wheelbase'] / 2 + com_x
        p['front_max_steer_rad'] = float(np.deg2rad(
            0.5 * (pc.wheels[0].max_steer_angle + pc.wheels[1].max_steer_angle)))
        try: p['tire_friction'] = float(pc.wheels[0].tire_friction)
        except Exception: pass
    except Exception as e:
        print(f"⚠️ physics_control 실패 → 기본값: {e}")
    print(f"  L={p['wheelbase']:.4f}m  δ_max={np.rad2deg(p['front_max_steer_rad']):.0f}°  "
          f"tire_friction={p['tire_friction']}")
    return p


def set_spectator(world, vehicle, back=14.0, up=10.0, pitch=-30.0):
    import carla
    tf = vehicle.get_transform(); yaw = np.deg2rad(tf.rotation.yaw)
    world.get_spectator().set_transform(carla.Transform(
        carla.Location(x=tf.location.x - back*np.cos(yaw),
                       y=tf.location.y - back*np.sin(yaw), z=tf.location.z + up),
        carla.Rotation(pitch=pitch, yaw=tf.rotation.yaw)))


def read_signals(vehicle, params):
    tf = vehicle.get_transform()
    vel = vehicle.get_velocity(); acc = vehicle.get_acceleration()
    ang = vehicle.get_angular_velocity(); ctrl = vehicle.get_control()
    yaw = np.deg2rad(tf.rotation.yaw); c, s = np.cos(yaw), np.sin(yaw)
    v_x = c*vel.x + s*vel.y; v_y = -s*vel.x + c*vel.y
    a_x = c*acc.x + s*acc.y; a_y = -s*acc.x + c*acc.y
    r = np.deg2rad(ang.z)
    delta = float(ctrl.steer) * params['front_max_steer_rad']
    speed = float(np.sqrt(vel.x**2 + vel.y**2))
    L = params['wheelbase']
    beta = float(np.arctan2(v_y, v_x)) if v_x > 1.0 else 0.0
    return dict(speed=speed, v_x=v_x, v_y=v_y, r=r, a_x=a_x, a_y=a_y,
                a_y_kin=v_x*r, a_y_pred=(v_x**2)*np.tan(delta)/L, beta=beta,
                delta=delta, steer_cmd=float(ctrl.steer),
                throttle=float(ctrl.throttle), brake=float(ctrl.brake),
                x=tf.location.x, y=tf.location.y)


LOG_KEYS = ['speed', 'v_x', 'v_y', 'r', 'a_x', 'a_y', 'a_y_kin', 'a_y_pred', 'beta',
            'delta', 'steer_cmd', 'throttle', 'brake', 'x', 'y',
            'v_target', 'stage', 'settled', 'steer_level']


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
    s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.05
    try:
        s.substepping = True; s.max_substep_delta_time = 0.01; s.max_substeps = 10
    except Exception: pass
    world.apply_settings(s)
    return world, original


def spawn_amg(world):
    import carla
    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    bp.set_attribute('role_name', 'hero')
    # wideMap 평지 중앙 스폰(모든 방향 여유) — reach 직진 + 선회가 맵 안에 들어오게
    tf = carla.Transform(carla.Location(-150.0, 0.0, 5.0), carla.Rotation(yaw=0.0))
    v = world.try_spawn_actor(bp, tf)
    if v is None:
        tf.location.z += 3.0; v = world.try_spawn_actor(bp, tf)
    for _ in range(40): world.tick()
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
    dt = 0.05

    speeds = [float(x) for x in args.speeds.split(',')]
    steps = [float(x) for x in args.steps.split(',')]
    if len(steps) != len(speeds):
        print("❌ --speeds 와 --steps 개수가 달라요"); world.apply_settings(original); return
    hold_n = int(args.hold / dt)
    settle_n = int(hold_n * args.settle_frac)   # 후반 정착 구간
    realtime = not args.fast

    def pace(last):
        if realtime:
            el = time.time() - last
            if el < dt: time.sleep(dt - el)
        return time.time()

    def reset_pose():
        for _ in range(15):
            world.tick(); vehicle.apply_control(
                carla.VehicleControl(throttle=0, brake=1.0, steer=0))
        vehicle.set_transform(spawn_tf)
        vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))
        vehicle.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
        for _ in range(20): world.tick()

    thr_state = [0.0]   # 스로틀 이전값(슬루 제한용) — bang-bang 방지
    def hold_speed(v_target, steer, n, stage, settled_start, records, record=True):
        """v_target(km/h) 부드러운 속도유지(낮은게인+FF+슬루제한) + steer 인가.
        record=False면 기록 안 함 (계단 사이 직진 안정화용)."""
        tgt = v_target / 3.6; last = time.time()
        for i in range(n):
            vv = vehicle.get_velocity(); v_ms = float(np.sqrt(vv.x**2 + vv.y**2))
            err = tgt - v_ms
            # 낮은 게인 + 속도종속 FF(드래그 상쇄) → 목표 근방에서 완만
            ff = 0.10 + 0.12 * (v_ms / 55.0)
            des = float(np.clip(0.10 * err + ff, 0, 1))
            # 슬루(변화율) 제한: 급격한 throttle 변화 금지 → 파워오버스티어 유발 억제
            thr = float(np.clip(des, thr_state[0] - 0.03, thr_state[0] + 0.03))
            thr = float(np.clip(thr, 0, 1)); thr_state[0] = thr
            brk = 0.20 if err < -2.5 else 0.0   # 크게 과속일 때만 약제동
            world.tick()
            vehicle.apply_control(carla.VehicleControl(
                throttle=thr, brake=brk, steer=float(steer)))
            set_spectator(world, vehicle)
            if record:
                rec = read_signals(vehicle, params)
                rec['v_target'] = v_target; rec['stage'] = stage
                rec['steer_level'] = float(steer)   # 격자·궤적용 (조향 계단값)
                rec['settled'] = 1.0 if i >= settled_start else 0.0
                records.append(rec)
            last = pace(last)
        return True

    records = []
    print(f"\n🔄 정속 조향계단 시험: speeds={speeds} steps={steps} hold={args.hold}s")
    try:
        def spinup(v_target):
            """스폰서 직진 재가속으로 목표속도 도달 (최고속 플래토 감지). 반환: 도달 여부."""
            tgt = v_target / 3.6; lastw = time.time(); hist = []
            for _ in range(int(30 / dt)):
                vv = vehicle.get_velocity(); v_ms = float(np.sqrt(vv.x**2 + vv.y**2))
                err = tgt - v_ms
                world.tick()
                vehicle.apply_control(carla.VehicleControl(
                    throttle=float(np.clip(0.4 * err, 0, 1)),
                    brake=float(np.clip(-0.3 * err, 0, 1)) if err < -1 else 0.0, steer=0.0))
                set_spectator(world, vehicle); lastw = pace(lastw); hist.append(v_ms)
                if abs(err) * 3.6 < 3.0:
                    return True
                if len(hist) > 40 and (hist[-1] - hist[-40]) * 3.6 < 0.3 and v_ms > 10:
                    print(f"  ▶ 최고속 플래토 v={v_ms*3.6:.0f}km/h → 그 속도로 진행"); return True
            return False

        for v_target, step in zip(speeds, steps):
            print(f"\n── v={v_target:.0f}km/h (계단폭 δ_cmd {step}) — 매 δ 스폰리셋+재가속 ──")
            steer = 0.0; stage = 0; ay_prev = 0.0; spun = False
            while steer < args.steer_cap:
                steer += step; stage += 1
                # ── 독립 정상원선회: 매 δ마다 스폰으로 텔레포트 → 동일 스폰서 직진 재가속 → δ 원선회 ──
                #    (각 δ가 같은 스폰·같은 초기조건서 시작 = 완전 독립 + 궤적도 같은 위치)
                reset_pose()
                thr_state[0] = float(np.clip(0.10 + 0.12 * (v_target / 3.6 / 55.0), 0, 1))
                if not spinup(v_target):
                    print(f"  ⚠️ δ={steer:.2f} 목표속도 재도달 실패 → 스킵"); continue
                hold_speed(v_target, steer, hold_n, stage, hold_n - settle_n, records)
                tail = [r for r in records if r['v_target'] == v_target
                        and r['stage'] == stage and r['settled'] > 0.5]
                aym = float(np.median([abs(r['a_y']) for r in tail]))
                ayk = float(np.median([abs(r['a_y_kin']) for r in tail]))
                bmx = float(np.max([abs(np.rad2deg(r['beta'])) for r in tail]))
                vmd = float(np.median([r['speed'] for r in tail])) * 3.6
                dmd = float(np.median([np.rad2deg(r['delta']) for r in tail]))
                print(f"  stage{stage:2d} steer={steer:.3f} δ={dmd:4.1f}° "
                      f"v={vmd:5.1f} ay_meas={aym:5.2f} ay_kin={ayk:5.2f} |β|={bmx:4.1f}°")
                # ③ 스핀 or 속도 붕괴 → 종료 (포화 자동판정은 제거: 속도흔들림에 오판했음.
                #    스핀/경계/steer_cap 까지 돌려 곡선 전체를 본다)
                if bmx > args.spin_beta_deg or vmd < 0.5 * v_target:
                    print(f"  ⚠️ {'스핀' if bmx>args.spin_beta_deg else '속도붕괴'}(δ={dmd:.1f}°) → 이 속도 종료")
                    spun = True; break
                # ② 진짜 워시아웃(속도 유지된 채 ay가 확실히 하락)일 때만 종료
                if stage >= 3 and vmd >= 0.85 * v_target and aym < ay_prev - 0.5:
                    print(f"  ▶ ay 워시아웃(δ={dmd:.1f}°, {ay_prev:.1f}→{aym:.1f}) → 종료"); break
                ay_prev = max(ay_prev, aym)
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨")
    finally:
        arrays = {kk: np.array([r.get(kk, np.nan) for r in records], dtype=float)
                  for kk in LOG_KEYS}
        for pk in ['mass', 'wheelbase', 'l_f', 'l_r', 'front_max_steer_rad', 'tire_friction']:
            arrays['param_' + pk] = np.array([params[pk]])
        # 속도별로 따로 저장 (덮어쓰기 방지): funnel_v50.npz 등
        tag = 'v' + '_'.join(str(int(s)) for s in speeds)
        # 저장 폴더: --outdir 명시하면 그거, 아니면 --out의 폴더 (사용자 기대 반영)
        outdir = args.outdir if args.outdir != 'out' else (os.path.dirname(args.out) or 'out')
        out_npz = os.path.join(outdir, f'funnel_{tag}.npz')
        os.makedirs(outdir, exist_ok=True)
        np.savez(out_npz, **arrays)
        print(f"\n✅ Saved {len(records)} frames → {out_npz}")
        world.apply_settings(original)
        if vehicle is not None: vehicle.destroy()
    analyze_npz(out_npz, args.ay_max, outdir, plotname=f'funnel_{tag}')


def analyze_npz(path, ay_max, outdir, plotname='delta_funnel'):
    d = np.load(path)
    os.makedirs(outdir, exist_ok=True)
    L = float(d['param_wheelbase'][0])
    settled = d['settled'] > 0.5
    settled = settled & washout_mask(d)[0]   # 그립초과 washout δ는 ①②③·요약표서도 제외
    vt = d['v_target']; stage = d['stage']

    print("\n" + "=" * 70)
    print("정속 조향계단 분석 — 속도별 δ vs ay, ①②③ + δ깔때기 검증")
    print("=" * 70)

    per_v = {}
    for v in np.unique(vt):
        rows = []
        for stg in np.unique(stage[vt == v]):
            m = settled & (vt == v) & (stage == stg)
            if np.sum(m) < 3:
                continue
            rows.append((np.median(np.rad2deg(d['delta'][m])),
                         np.median(np.abs(d['a_y'][m])),
                         np.median(np.abs(d['a_y_kin'][m])),
                         np.median(np.abs(d['a_y_pred'][m])),
                         np.median(d['speed'][m]) * 3.6,
                         np.median(np.abs(np.rad2deg(d['beta'][m]))),
                         np.max(np.abs(np.rad2deg(d['r'][m])))))
        if len(rows) >= 2:
            per_v[float(v)] = np.array(rows)[np.argsort([r[0] for r in rows])]

    if not per_v:
        print("⚠️ 데이터 부족"); return

    print(f"{'v':>6} {'②ay_sat':>8} {'@δ':>6} {'①dep_δ':>8} "
          f"{'③spin_δ':>8} {'깔때기δ_lim':>11} {'판정':>8}")
    summ = {}
    for v, arr in sorted(per_v.items()):
        dlt, aym, ayk, ayp, spd, bet, rr = arr.T
        i2 = int(np.argmax(aym)); ay2 = aym[i2]; d2 = dlt[i2]
        # ① 선형이탈: ay_meas < 0.9*무슬립예측 처음
        ratio = aym / (ayp + 1e-6)
        dep = np.where((ayp > 2.0) & (ratio < 0.90))[0]
        d1 = dlt[dep[0]] if len(dep) else np.nan
        # ③ 스핀 δ: β>8° 처음
        sp = np.where(bet > 8.0)[0]
        d3 = dlt[sp[0]] if len(sp) else np.nan
        # δ 깔때기 경계 (ay_max 기준, 이 속도에서)
        v_ms = v / 3.6
        arg = ay_max * L / (v_ms**2)
        d_lim = np.rad2deg(np.arctan(min(arg, 1e9)))
        # 판정: 깔때기 경계가 스핀δ 아래면 제약이 스핀 전에 멈춤 = 안전
        safe = (not np.isnan(d3)) and d_lim < d3
        verdict = "안전✅" if safe else ("스핀↑" if not np.isnan(d3) else "-")
        print(f"{v:6.0f} {ay2:8.2f} {d2:6.1f} {d1:8.2f} {d3:8.2f} "
              f"{d_lim:11.2f} {verdict:>8}")
        summ[f"{v:.0f}"] = dict(ay_sat=round(float(ay2), 2), delta_sat=round(float(d2), 2),
                                delta_linear_dep=(None if np.isnan(d1) else round(float(d1), 2)),
                                delta_spin=(None if np.isnan(d3) else round(float(d3), 2)),
                                delta_funnel_lim=round(float(d_lim), 3),
                                funnel_below_spin=bool(safe))
    print("-" * 70)
    print(f"δ깔때기 경계 δ_lim=atan(ay_max·L/v²), ay_max={ay_max}. "
          f"δ_lim<③spin_δ 이면 제약이 스핀 전에 멈춤=안전.")
    print("=" * 70)

    _plot(per_v, ay_max, L, outdir, d, plotname)
    sjson = os.path.join(outdir, plotname + '_summary.json')
    with open(sjson, 'w') as f:
        json.dump(dict(ay_max=ay_max, wheelbase=L, per_speed=summ), f,
                  indent=2, ensure_ascii=False)
    print(f"✅ 요약 → {sjson}")


def _plot(per_v, ay_max, L, outdir, d=None, plotname='delta_funnel'):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(15, 11)); ax = ax.ravel()
        for v, arr in sorted(per_v.items()):
            dlt, aym, ayk, ayp, spd, bet, rr = arr.T
            ax[0].plot(dlt, aym, 'o-', ms=4, label=f'{v:.0f}km/h')
            ax[1].plot(ayp, aym, 'o-', ms=4, label=f'{v:.0f}km/h')
            ax[2].plot(bet, aym, 'o-', ms=4, label=f'{v:.0f}km/h')
            v_ms = v / 3.6
            d_lim = np.rad2deg(np.arctan(ay_max * L / v_ms**2))
            ax[0].axvline(d_lim, ls=':', alpha=0.5)
        ax[0].set_xlabel('front δ (deg)'); ax[0].set_ylabel('measured |a_y| (m/s²)')
        ax[0].set_title('δ vs a_y per speed (:=funnel δ_lim)')
        ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        lim = max(a[:, 3].max() for a in per_v.values())
        ax[1].plot([0, lim], [0, lim], 'k--', label='no-slip')
        ax[1].set_xlabel('kinematic pred v²·tanδ/L (m/s²)')
        ax[1].set_ylabel('measured |a_y| (m/s²)')
        ax[1].set_title('① linear departure'); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
        ax[2].set_xlabel('|sideslip β| (deg)'); ax[2].set_ylabel('measured |a_y| (m/s²)')
        ax[2].set_title('③ spin proximity'); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
        # (3) 제어입력 vs 시간 (프레임 index×dt), 속도구간별로 색 구분
        if d is not None and len(d['steer_cmd']) > 1:
            t = np.arange(len(d['steer_cmd'])) * 0.05
            ax[3].plot(t, d['throttle'], 'g', lw=.8, label='throttle')
            ax[3].plot(t, d['brake'], 'r', lw=.8, label='brake')
            ax[3].plot(t, d['steer_cmd'], 'b', lw=.9, label='steer_cmd')
            axr = ax[3].twinx()
            axr.plot(t, d['speed'] * 3.6, 'k', lw=.6, alpha=.5, label='speed')
            axr.set_ylabel('speed (km/h)', color='gray')
            ax[3].set_xlabel('t (s)'); ax[3].set_ylabel('input cmd')
            ax[3].set_ylim(-1.05, 1.05); ax[3].set_title('control inputs vs t (전체 세션)')
            ax[3].legend(fontsize=8, loc='upper left'); ax[3].grid(alpha=.3)
        fig.tight_layout()
        out = os.path.join(outdir, plotname + '.png')
        fig.savefig(out, dpi=120); plt.close(fig)
        print(f"✅ 그림 → {out}")
    except Exception as e:
        print(f"⚠️ 그림 스킵: {e}")

    # (δ × v) 격자 + 원선회 궤적 (ay_max_identify 함수 재사용; steady=settled/speed=v_target 자동호환)
    try:
        grid_table(d, outdir)
        plot_trajectory(d, outdir)
    except Exception as e:
        print(f"⚠️ 격자/궤적 스킵: {e}")


def combine(outdir, ay_max):
    """속도별 funnel_v*.npz 를 합쳐 하나의 delta_funnel.png + summary 로."""
    import glob
    files = sorted(glob.glob(os.path.join(outdir, 'funnel_v*.npz')))
    if not files:
        print(f"⚠️ {outdir}/funnel_v*.npz 없음 (먼저 속도별 run 필요)"); return
    print(f"합칠 파일 {len(files)}개: {[os.path.basename(f) for f in files]}")
    merged = {k: [] for k in LOG_KEYS}; params = {}
    for fp in files:
        z = np.load(fp)
        for k in LOG_KEYS:
            merged[k].append(z[k])
        for pk in ['mass', 'wheelbase', 'l_f', 'l_r', 'front_max_steer_rad', 'tire_friction']:
            if 'param_' + pk in z: params['param_' + pk] = z['param_' + pk]
    arrays = {k: np.concatenate(merged[k]) for k in LOG_KEYS}
    arrays.update(params)
    comb = os.path.join(outdir, 'funnel_combined.npz')
    np.savez(comb, **arrays)
    analyze_npz(comb, ay_max, outdir, plotname='delta_funnel')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['run', 'analyze', 'combine'])
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--map', default='wideMap')
    ap.add_argument('--speeds', default='50,100,150,200')
    ap.add_argument('--steps', default='0.02,0.01,0.005,0.002')
    ap.add_argument('--hold', type=float, default=4.0, help='각 계단 유지 초')
    ap.add_argument('--settle_frac', type=float, default=0.5, help='후반 정착 평균 비율')
    ap.add_argument('--steer_cap', type=float, default=0.6, help='최대 조향(안전상한)')
    ap.add_argument('--spin_beta_deg', type=float, default=15.0)
    ap.add_argument('--ay_max', type=float, default=20.6, help='깔때기 경계 계산용')
    ap.add_argument('--fast', action='store_true', help='실시간 페이싱 끔(빠르게)')
    ap.add_argument('--out', default='out/funnel.npz')
    ap.add_argument('--in', dest='infile', default='out/funnel.npz')
    ap.add_argument('--outdir', default='out')
    args = ap.parse_args()
    if args.mode == 'run':
        run(args)
    elif args.mode == 'combine':
        combine(args.outdir, args.ay_max)
    else:
        pn = os.path.splitext(os.path.basename(args.infile))[0]   # funnel_v100.npz → funnel_v100 이름 유지
        analyze_npz(args.infile, args.ay_max, args.outdir, plotname=pn)


if __name__ == '__main__':
    main()
