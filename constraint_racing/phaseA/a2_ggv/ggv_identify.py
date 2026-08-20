#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ggv_identify.py  —  CARLA 식별실험으로 GGV / ax_max_machines 생성 (A1→A2)
================================================================================
PhysX 타이어는 tire_friction 파라미터가 실제 한계가속으로 그대로 안 나오므로,
CARLA 안에서 직접 측정한다 = 측정이 곧 스펙. 차량 종속이라 --vehicle 로 뽑음.

단계별 명령 (각 모드는 끝나면 자동으로 png 시각화 저장):
  python ggv_identify.py --mode accel                  # 풀스로틀 0→vmax  → ax_machines(v)
  python ggv_identify.py --mode coast                  # 관성감속(드래그)  → drag(v)
  python ggv_identify.py --mode brake                  # 풀브레이크        → ax_min(v)
  python ggv_identify.py --mode skidpad --steer 0.10   # 정속원선회        → ay_max(v)   (여러 조향 반복)
  python ggv_identify.py --mode build --margin 0.90    # 위 결과 합쳐 ggv 생성 + 다이어그램

옵션: --vehicle vehicle.amg_racecar.amg_racecar (기본)  --fast(실시간 페이싱 끔)  --map wideMap

산출(out/):
  accel.npz / coast.npz / brake.npz / skidpad_s<STEER>.npz  (+ 각 png)
  build → ggv_<veh>.csv, ax_max_machines_<veh>.csv, ggv_diagram.png

규약: 차체 x=전방+, y=좌측+, r=ψ̇=+반시계.  ay_kin=v_x·r, β=atan2(v_y,v_x)
================================================================================
"""
import os, argparse, glob, time
import numpy as np

GRAVITY = 9.81


def get_params(vehicle):
    p = {'mass': 2380.0, 'wheelbase': 2.6324, 'l_f': 0.716, 'l_r': 1.916,
         'front_max_steer_rad': np.deg2rad(70.0), 'tire_friction': np.nan,
         'drag_coeff': np.nan}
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
        p['drag_coeff'] = float(pc.drag_coefficient)
        try: p['tire_friction'] = float(pc.wheels[0].tire_friction)
        except Exception: pass
    except Exception as e:
        print(f"⚠️ physics_control 실패 → 기본값: {e}")
    print(f"  veh: mass={p['mass']:.0f}kg L={p['wheelbase']:.3f}m "
          f"δ_max={np.rad2deg(p['front_max_steer_rad']):.0f}° "
          f"tire_friction={p['tire_friction']} drag={p['drag_coeff']}")
    return p


def set_spectator(world, vehicle, back=14.0, up=9.0, pitch=-28.0):
    import carla
    tf = vehicle.get_transform(); yaw = np.deg2rad(tf.rotation.yaw)
    world.get_spectator().set_transform(carla.Transform(
        carla.Location(x=tf.location.x - back*np.cos(yaw),
                       y=tf.location.y - back*np.sin(yaw), z=tf.location.z + up),
        carla.Rotation(pitch=pitch, yaw=tf.rotation.yaw)))


def read_row(vehicle, params, t):
    tf = vehicle.get_transform()
    vel = vehicle.get_velocity(); acc = vehicle.get_acceleration()
    ang = vehicle.get_angular_velocity(); ctrl = vehicle.get_control()
    yaw = np.deg2rad(tf.rotation.yaw); c, s = np.cos(yaw), np.sin(yaw)
    v_x = c*vel.x + s*vel.y; v_y = -s*vel.x + c*vel.y
    a_x = c*acc.x + s*acc.y; a_y = -s*acc.x + c*acc.y
    r = np.deg2rad(ang.z)
    delta = float(ctrl.steer) * params['front_max_steer_rad']
    speed = float(np.sqrt(vel.x**2 + vel.y**2))
    beta = float(np.arctan2(v_y, v_x)) if v_x > 1.0 else 0.0
    return [t, speed, v_x, v_y, r, a_x, a_y, v_x*r, beta, delta,
            float(ctrl.steer), float(ctrl.throttle), float(ctrl.brake),
            tf.location.x, tf.location.y]


COLS = ['t', 'speed', 'v_x', 'v_y', 'r', 'a_x', 'a_y', 'a_y_kin', 'beta',
        'delta', 'steer_cmd', 'throttle', 'brake', 'x', 'y']


# ────────────────────────── CARLA 셋업 ──────────────────────────
class Sim:
    def __init__(self, args):
        import carla
        self.carla = carla; self.dt = 0.05; self.realtime = not args.fast
        self.client = carla.Client('localhost', args.port); self.client.set_timeout(120.0)
        self.world = self.client.load_world(args.map)
        for layer in [carla.MapLayer.Foliage, carla.MapLayer.Buildings,
                      carla.MapLayer.ParkedVehicles, carla.MapLayer.Props,
                      carla.MapLayer.StreetLights, carla.MapLayer.Particles]:
            try: self.world.unload_map_layer(layer)
            except Exception: pass
        self.world.set_weather(carla.WeatherParameters.ClearNoon)
        self.original = self.world.get_settings()
        st = self.world.get_settings(); st.synchronous_mode = True
        st.fixed_delta_seconds = self.dt
        try:
            st.substepping = True; st.max_substep_delta_time = 0.01; st.max_substeps = 10
        except Exception: pass
        self.world.apply_settings(st)
        bp = self.world.get_blueprint_library().filter(args.vehicle)[0]
        bp.set_attribute('role_name', 'hero')
        # wideMap 평지 ≈ x[-446,+150] y[-295,+305] (스폰이 -x/-y 구석).
        # 직진시험은 구석→대각선(45°)로 최대 활주로, skidpad는 중앙 스폰.
        if args.mode == 'skidpad':
            self.spawn_tf = carla.Transform(carla.Location(-150.0, 0.0, 5.0),
                                            carla.Rotation(yaw=0.0))
        else:
            # 직진: -x 끝에서 +x로 최대 활주로 (~975m). y=-250 고정(평지 내부)
            self.spawn_tf = carla.Transform(carla.Location(-440.0, -250.0, 5.0),
                                            carla.Rotation(yaw=0.0))
        # 실측 평지 범위(raycast): x[-446,+550] y[-300,+400] → 여유 마진
        self.safe = dict(xmin=-444, xmax=535, ymin=-295, ymax=395, zmin=-3.0)
        self.vehicle = self.world.try_spawn_actor(bp, self.spawn_tf)
        if self.vehicle is None:
            self.spawn_tf.location.z += 3.0
            self.vehicle = self.world.try_spawn_actor(bp, self.spawn_tf)
        if self.vehicle is None:
            raise RuntimeError("spawn 실패")
        for _ in range(40): self.world.tick()
        set_spectator(self.world, self.vehicle)
        self.params = get_params(self.vehicle)
        self.t = 0.0; self._last = time.time()

    def pace(self):
        if self.realtime:
            el = time.time() - self._last
            if el < self.dt: time.sleep(self.dt - el)
        self._last = time.time()

    def tick(self, throttle=0.0, brake=0.0, steer=0.0):
        self.world.tick(); self.t += self.dt
        self.vehicle.apply_control(self.carla.VehicleControl(
            throttle=float(np.clip(throttle, 0, 1)), brake=float(np.clip(brake, 0, 1)),
            steer=float(np.clip(steer, -1, 1))))
        set_spectator(self.world, self.vehicle)
        self.pace()
        return read_row(self.vehicle, self.params, self.t)

    def speed(self):
        v = self.vehicle.get_velocity(); return float(np.sqrt(v.x**2 + v.y**2))

    def in_bounds(self):
        # x/y 경계 판정 제거(조기종료 오인 원인). 실제 낙하(z 급락)만 감지.
        return self.vehicle.get_location().z > self.safe['zmin']

    def emergency_brake(self, n=30):
        for _ in range(n):
            self.tick(throttle=0.0, brake=1.0, steer=0.0)
            if self.speed() < 1.0: break

    def reset(self):
        for _ in range(15):
            self.world.tick(); self.vehicle.apply_control(
                self.carla.VehicleControl(throttle=0, brake=1.0, steer=0))
        self.vehicle.set_transform(self.spawn_tf)
        self.vehicle.set_target_velocity(self.carla.Vector3D(0, 0, 0))
        self.vehicle.set_target_angular_velocity(self.carla.Vector3D(0, 0, 0))
        for _ in range(20): self.world.tick()
        self.t = 0.0

    def reach_speed(self, v_kmh, steer=0.0, max_t=30.0):
        tgt = v_kmh / 3.6; hist = []
        for _ in range(int(max_t / self.dt)):
            if not self.in_bounds():
                print("  ⚠️ 경계 접근 → 목표속도 도달 전 정지"); self.emergency_brake(); return False
            v = self.speed(); err = tgt - v
            self.tick(throttle=float(np.clip(0.3*err, 0, 1)),
                      brake=float(np.clip(-0.3*err, 0, 1)) if err < -1 else 0.0, steer=steer)
            hist.append(v)
            if abs(err) < 1.0: return True
            # 최고속 플래토(2초간 증가 <0.3km/h) = 목표>v_max 라 도달 불가 → 최고속에서 성공 처리
            if len(hist) > 40 and (hist[-1] - hist[-40]) * 3.6 < 0.3 and v > 10:
                print(f"  ▶ 최고속 플래토 v={v*3.6:.0f}km/h (목표 미달이나 도달 불가) → 진행")
                return True
        return False

    def save(self, name, rows, outdir):
        os.makedirs(outdir, exist_ok=True)
        arr = np.array(rows, dtype=float)
        extra = {'param_' + k: np.array([self.params[k]]) for k in self.params}
        np.savez(os.path.join(outdir, name + '.npz'), data=arr,
                 cols=np.array(COLS), **extra)
        print(f"✅ {os.path.join(outdir, name)}.npz  ({len(rows)} frames)")
        return arr

    def close(self):
        try: self.world.apply_settings(self.original)
        except Exception: pass
        try: self.vehicle.destroy()
        except Exception: pass


def _plt():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


# ────────────────────────── 모드 ──────────────────────────
def run_accel(sim, args):
    print("\n🚀 accel: 정지 → 풀스로틀")
    sim.reset()
    rows = []; vmax_ms = args.v_end / 3.6; plateau = 0
    for k in range(int(args.max_t / sim.dt)):
        if not sim.in_bounds():
            print(f"  ⚠️ 맵 경계 도달(v={sim.speed()*3.6:.0f}km/h) → 정지"); sim.emergency_brake(); break
        rows.append(sim.tick(throttle=1.0, brake=0.0, steer=0.0))
        v = sim.speed()
        if k % 20 == 0:
            print(f"  t={sim.t:4.1f}s v={v*3.6:6.1f}km/h a_x={rows[-1][5]:+5.2f}")
        if len(rows) > 20 and (rows[-1][1] - rows[-20][1]) * 3.6 < 0.3:
            plateau += 1
        else:
            plateau = 0
        if v >= vmax_ms or plateau > 40:
            print(f"  ▶ v_max 도달/플래토 (v={v*3.6:.0f}km/h)"); break
    arr = sim.save('accel', rows, args.outdir)
    _plot_long(arr, 'accel', args.outdir, sim.params)


def run_coast(sim, args):
    print("\n🌀 coast: 목표속도 도달 → throttle/brake 0 관성감속")
    sim.reset()
    if not sim.reach_speed(args.v_end):
        print(f"  ⚠️ {args.v_end}km/h 도달 실패 (도달분까지 감속 측정)")
    rows = []
    for _ in range(int(args.max_t / sim.dt)):
        rows.append(sim.tick(throttle=0.0, brake=0.0, steer=0.0))
        if sim.speed() * 3.6 < 5.0: break
    arr = sim.save('coast', rows, args.outdir)
    _plot_long(arr, 'coast', args.outdir, sim.params)


def run_brake(sim, args):
    print("\n🛑 brake: 목표속도 도달 → 풀브레이크")
    sim.reset()
    if not sim.reach_speed(args.v_end):
        print(f"  ⚠️ {args.v_end}km/h 도달 실패 (도달분에서 제동)")
    rows = []
    for _ in range(int(args.max_t / sim.dt)):
        if not sim.in_bounds():
            print("  ⚠️ 맵 경계 도달 → 종료"); break
        rows.append(sim.tick(throttle=0.0, brake=1.0, steer=0.0))
        if sim.speed() * 3.6 < 3.0: break
    arr = sim.save('brake', rows, args.outdir)
    _plot_long(arr, 'brake', args.outdir, sim.params)


def run_skidpad(sim, args):
    print(f"\n🔄 skidpad: 고정 조향 {args.steer} 속도램프 (정속원선회 근사)")
    sim.reset()
    rows = []; t0 = sim.t; ay_max = 0.0
    for k in range(int(args.max_t / sim.dt)):
        if not sim.in_bounds():
            print(f"  ⚠️ 맵 경계 도달(v={sim.speed()*3.6:.0f}km/h) → 종료"); sim.emergency_brake(); break
        tv = min(args.v_start + args.ramp_rate * (sim.t - t0), args.v_end)
        err = tv/3.6 - sim.speed()
        row = sim.tick(throttle=float(np.clip(0.25*err, 0, 1)),
                       brake=float(np.clip(-0.3*err, 0, 1)) if err < -1 else 0.0,
                       steer=args.steer)
        rows.append(row)
        if abs(row[5]) < 2.0:   # a_x 작을 때만 정상상태 ay 후보
            ay_max = max(ay_max, abs(row[7]))
        if k % 20 == 0:
            print(f"  t={sim.t-t0:4.1f}s v={row[1]*3.6:6.1f} ay_kin={row[7]:+5.2f} "
                  f"|β|={abs(np.rad2deg(row[8])):4.1f}°")
        if abs(np.rad2deg(row[8])) > args.spin_beta_deg and row[1] > 6:
            print(f"  ⚠️ 스핀(β>{args.spin_beta_deg}°) → 종료"); break
    name = f"skidpad_s{args.steer:.3f}"
    arr = sim.save(name, rows, args.outdir)
    _plot_skidpad(arr, name, args.outdir)


# ────────────────────────── 시각화 ──────────────────────────
def _steady_curve(v, a, vbin=1.0, ax_mask=None):
    """속도(m/s) 빈별 median. ax_mask: 유효 프레임 마스크."""
    m = np.ones_like(v, bool) if ax_mask is None else ax_mask
    vv, aa = v[m], a[m]
    if len(vv) < 3: return np.array([]), np.array([])
    bins = np.arange(0, vv.max() + vbin, vbin)
    idx = np.digitize(vv, bins)
    xs, ys = [], []
    for b in np.unique(idx):
        mm = idx == b
        if np.sum(mm) < 2: continue
        xs.append(np.median(vv[mm])); ys.append(np.median(aa[mm]))
    return np.array(xs), np.array(ys)


def _input_panel(ax, d, t):
    """제어입력(throttle/brake/steer) 시간축 패널."""
    ax.plot(t, d['throttle'], 'g', lw=1.2, label='throttle')
    ax.plot(t, d['brake'], 'r', lw=1.2, label='brake')
    ax.plot(t, d['steer_cmd'], 'b', lw=1.2, label='steer_cmd')
    ax.set_xlabel('t (s)'); ax.set_ylabel('input cmd [0~1, steer -1~1]')
    ax.set_ylim(-1.05, 1.05); ax.set_title('control inputs vs t')
    ax.legend(fontsize=8); ax.grid(alpha=.3)


def _plot_long(arr, name, outdir, params):
    if arr.ndim < 2 or len(arr) < 3:
        print(f"  ⚠️ {name} 데이터 부족({len(arr)}f) → 그림 스킵. 재시도 필요"); return
    plt = _plt()
    d = {c: arr[:, i] for i, c in enumerate(COLS)}
    t = d['t']; v = d['speed']; ax = d['a_x']
    fig, a = plt.subplots(1, 3, figsize=(19, 5.5))
    # (0) 출력 vs 시간: 속도 + a_x(트윈축)
    a[0].plot(t, v * 3.6, 'k', label='speed'); a[0].set_xlabel('t (s)')
    a[0].set_ylabel('speed (km/h)'); a[0].grid(alpha=.3)
    a0b = a[0].twinx(); a0b.plot(t, ax, 'r', alpha=.6, label='a_x')
    a0b.set_ylabel('a_x (m/s²)', color='r'); a0b.axhline(0, color='r', lw=.4, ls=':')
    a[0].set_title(f'{name}: output (v, a_x) vs t')
    # (1) 입력 vs 시간
    _input_panel(a[1], d, t)
    # (2) a_x vs v 결과곡선
    vs, axs = _steady_curve(v, ax, vbin=1.0)
    a[2].scatter(v * 3.6, ax, s=6, alpha=.3, c='gray', label='raw')
    if len(vs): a[2].plot(vs * 3.6, axs, 'r-o', ms=3, label='median/bin')
    a[2].axhline(0, color='k', lw=.5)
    a[2].set_xlabel('speed (km/h)'); a[2].set_ylabel('a_x (m/s²)')
    a[2].set_title(f'{name}: a_x vs v'); a[2].legend(); a[2].grid(alpha=.3)
    fig.tight_layout()
    out = os.path.join(outdir, name + '.png'); fig.savefig(out, dpi=120); plt.close(fig)
    # 요약
    if name == 'accel':
        print(f"  → 최대 a_x(저속)≈{np.nanmax(ax[v<5]) if np.any(v<5) else np.nan:.2f}, "
              f"고속 감소 확인은 그림 참고")
    if name == 'brake':
        print(f"  → 제동 |a_x| 최대≈{np.nanmax(np.abs(ax[v>5])):.2f} m/s² "
              f"({np.nanmax(np.abs(ax[v>5]))/GRAVITY:.2f}g)")
    if name == 'coast':
        print(f"  → 드래그 감속 |a_x| 최대(고속)≈{np.nanmax(np.abs(ax[v>10])):.2f} m/s²")
    print(f"✅ 그림 → {out}")


def _plot_skidpad(arr, name, outdir):
    if arr.ndim < 2 or len(arr) < 3:
        print(f"  ⚠️ {name} 데이터 부족({len(arr)}f) → 그림 스킵. 재시도 필요"); return
    plt = _plt()
    d = {c: arr[:, i] for i, c in enumerate(COLS)}
    t = d['t']; v = d['speed']; ayk = np.abs(d['a_y_kin']); bet = np.abs(np.rad2deg(d['beta']))
    steady = np.abs(d['a_x']) < 2.0
    fig, a = plt.subplots(1, 3, figsize=(19, 5.5))
    # (0) ay vs v 결과곡선
    vs, ays = _steady_curve(v, ayk, vbin=1.0, ax_mask=steady)
    a[0].scatter(v * 3.6, ayk, s=6, alpha=.3, c='gray')
    if len(vs): a[0].plot(vs * 3.6, ays, 'b-o', ms=3)
    a[0].set_xlabel('speed (km/h)'); a[0].set_ylabel('|a_y|=v·r (m/s²)')
    a[0].set_title(f'{name}: ay vs v'); a[0].grid(alpha=.3)
    # (1) 입력 vs 시간
    _input_panel(a[1], d, t)
    # (2) 스핀 근접 (ay vs β)
    a[2].plot(bet, ayk, '.', ms=3, alpha=.4)
    a[2].set_xlabel('|β| (deg)'); a[2].set_ylabel('|a_y| (m/s²)')
    a[2].set_title('spin proximity'); a[2].grid(alpha=.3)
    fig.tight_layout()
    out = os.path.join(outdir, name + '.png'); fig.savefig(out, dpi=120); plt.close(fig)
    print(f"  → ay 천장(비스핀)≈{np.nanmax(ays) if len(ays) else np.nan:.2f} m/s²")
    print(f"✅ 그림 → {out}")


def build_ggv(args):
    """accel/coast/brake/skidpad_* npz → ggv csv + ax_max_machines csv + 다이어그램."""
    plt = _plt()
    od = args.outdir
    def load(n):
        p = os.path.join(od, n + '.npz')
        if not os.path.exists(p): return None
        z = np.load(p); a = z['data']
        return {c: a[:, i] for i, c in enumerate(COLS)}, z
    acc, acc_z = (load('accel') or (None, None))
    coa, _ = (load('coast') or (None, None))
    bra, _ = (load('brake') or (None, None))
    skids = sorted(glob.glob(os.path.join(od, 'skidpad_s*.npz')))

    if acc is None or bra is None:
        print("❌ accel/brake npz 필요 (먼저 --mode accel, brake 실행)"); return
    mass = float(acc_z['param_mass'][0]) if 'param_mass' in acc_z else args.mass

    vgrid = np.arange(0, args.v_end / 3.6 + 1e-6, 4.0)   # ggv 속도 그리드 (m/s)

    def interp_curve(vs, ys):
        if len(vs) < 2: return np.full_like(vgrid, np.nan)
        return np.interp(vgrid, vs, ys, left=ys[0], right=ys[-1])

    # ① ax_machines(v) = 풀스로틀 a_x + |coast 감속|(드래그 되더함)
    vs_a, ax_a = _steady_curve(acc['speed'], acc['a_x'], vbin=2.0)
    ax_mach = interp_curve(vs_a, ax_a)
    if coa is not None:
        vs_c, ax_c = _steady_curve(coa['speed'], coa['a_x'], vbin=2.0)  # 음수
        drag = interp_curve(vs_c, np.abs(ax_c))
        ax_mach = ax_mach + drag
    # ② ax_max(제동 종그립) = |brake a_x|  (드래그 있으면 빼서 순수그립)
    vs_b, ax_b = _steady_curve(bra['speed'], np.abs(bra['a_x']), vbin=2.0)
    ax_brake = interp_curve(vs_b, ax_b)
    if coa is not None:
        ax_brake = ax_brake - drag   # 순수 타이어 종그립
    # ③ ay_max(v) = skidpad 들의 속도별 최대 ay 포락선
    ay_env_v, ay_env = [], []
    for sp in skids:
        z = np.load(sp); a = z['data']; dd = {c: a[:, i] for i, c in enumerate(COLS)}
        steady = np.abs(dd['a_x']) < 2.0
        vs, ays = _steady_curve(dd['speed'], np.abs(dd['a_y_kin']), vbin=2.0, ax_mask=steady)
        ay_env_v.append(vs); ay_env.append(ays)
    if ay_env_v:
        allv = np.concatenate(ay_env_v); allay = np.concatenate(ay_env)
        vs_y, ay_y = _steady_curve(allv, allay, vbin=4.0)
        ay_max = interp_curve(vs_y, ay_y)
    else:
        print("⚠️ skidpad 데이터 없음 → ay_max 열 비움(NaN). --mode skidpad 먼저 권장")
        ay_max = np.full_like(vgrid, np.nan)

    m = args.margin
    ax_max_g = ax_brake * m          # ggv ax_max (종그립, 마진)
    ay_max_g = ay_max * m            # ggv ay_max (횡그립, 마진)
    ax_mach_g = ax_mach * m          # 구동 한계 (마진)

    veh = args.vehicle.split('.')[-1]
    ggv_path = os.path.join(od, f'ggv_{veh}.csv')
    mach_path = os.path.join(od, f'ax_max_machines_{veh}.csv')
    with open(ggv_path, 'w') as f:
        f.write("v_mps,ax_max_mps2,ay_max_mps2\n")
        for i, v in enumerate(vgrid):
            f.write(f"{v:.1f},{ax_max_g[i]:.2f},{ay_max_g[i]:.2f}\n")
    with open(mach_path, 'w') as f:
        f.write("v_mps,ax_max_machines_mps2\n")
        for i, v in enumerate(vgrid):
            f.write(f"{v:.1f},{ax_mach_g[i]:.2f}\n")
    print(f"\n✅ {ggv_path}")
    print(f"✅ {mach_path}")
    print(f"   mass(실측)={mass:.0f}kg, margin={m}")

    # 다이어그램
    fig, a = plt.subplots(1, 2, figsize=(14, 5.5))
    a[0].plot(vgrid*3.6, ax_max_g, 'r-o', ms=3, label='ax_max (제동 종그립)')
    a[0].plot(vgrid*3.6, ay_max_g, 'b-o', ms=3, label='ay_max (횡그립)')
    a[0].plot(vgrid*3.6, ax_mach_g, 'g-o', ms=3, label='ax_max_machines (구동)')
    a[0].set_xlabel('speed (km/h)'); a[0].set_ylabel('accel limit (m/s²)')
    a[0].set_title(f'GGV ({veh}, margin={m})'); a[0].legend(); a[0].grid(alpha=.3)
    # 마찰원(대표 속도)
    th = np.linspace(0, 2*np.pi, 200)
    for vi in [8, 24, 40]:
        j = int(np.argmin(np.abs(vgrid - vi)))
        if np.isnan(ay_max_g[j]): continue
        a[1].plot(ay_max_g[j]*np.cos(th), ax_max_g[j]*np.sin(th), label=f'{vgrid[j]*3.6:.0f}km/h')
    a[1].set_xlabel('a_y (m/s²)'); a[1].set_ylabel('a_x (m/s²)')
    a[1].set_title('friction ellipse per speed'); a[1].legend(); a[1].axis('equal'); a[1].grid(alpha=.3)
    fig.tight_layout()
    out = os.path.join(od, 'ggv_diagram.png'); fig.savefig(out, dpi=120); plt.close(fig)
    print(f"✅ 그림 → {out}")


def run_replot(args):
    """CARLA 없이 out/ 의 기존 npz로 그림만 재생성 (입력패널 포함 최신 plot 적용)."""
    od = args.outdir
    targets = []
    if args.file:
        targets = [args.file]
    else:
        for n in ['accel.npz', 'coast.npz', 'brake.npz']:
            p = os.path.join(od, n)
            if os.path.exists(p): targets.append(p)
        targets += sorted(glob.glob(os.path.join(od, 'skidpad_s*.npz')))
    if not targets:
        print(f"⚠️ {od}/ 에 재생성할 npz 없음"); return
    for p in targets:
        z = np.load(p); arr = z['data']
        name = os.path.splitext(os.path.basename(p))[0]
        print(f"▶ replot {name} ({len(arr)} frames)")
        if name.startswith('skidpad'):
            _plot_skidpad(arr, name, od)
        else:
            _plot_long(arr, name, od, {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True,
                    choices=['accel', 'coast', 'brake', 'skidpad', 'build', 'replot'])
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--map', default='wideMap')
    ap.add_argument('--vehicle', default='vehicle.amg_racecar.amg_racecar')
    ap.add_argument('--v_start', type=float, default=20.0, help='skidpad 시작속도 km/h')
    ap.add_argument('--v_end', type=float, default=200.0, help='목표/최대 속도 km/h')
    ap.add_argument('--ramp_rate', type=float, default=6.0, help='skidpad km/h/s')
    ap.add_argument('--steer', type=float, default=0.10, help='skidpad 고정 조향')
    ap.add_argument('--spin_beta_deg', type=float, default=25.0)
    ap.add_argument('--max_t', type=float, default=40.0, help='최대 시험시간 s')
    ap.add_argument('--margin', type=float, default=0.90, help='build: GGV 마진 스케일')
    ap.add_argument('--mass', type=float, default=2380.0)
    ap.add_argument('--fast', action='store_true')
    ap.add_argument('--outdir', default='out')
    ap.add_argument('--file', default=None, help='replot: 특정 npz 하나만 (기본 out/ 전체)')
    args = ap.parse_args()

    if args.mode == 'build':
        build_ggv(args); return
    if args.mode == 'replot':
        run_replot(args); return

    sim = Sim(args)
    try:
        {'accel': run_accel, 'coast': run_coast,
         'brake': run_brake, 'skidpad': run_skidpad}[args.mode](sim, args)
    finally:
        sim.close()
        print("✅ 종료")


if __name__ == '__main__':
    main()
