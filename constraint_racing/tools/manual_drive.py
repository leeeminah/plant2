#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
manual_drive.py  —  명령 기반 주행 + 데이터 취득 (실시간 서버 스펙테이터 관찰)
================================================================================
"내가 명령 줄 때만" 지정 속도로 주행하고, 그 동안 x·y·속도·가속도 등을 로깅한다.
명령을 입력하지 않으면 차는 그 자리에 정지(월드 tick 안 함). CARLA 서버 스펙테이터
창으로 실시간 관찰(매 tick 차량 추종). wideMap 평지 기본.

실행:
  python manual_drive.py                 # port 3000, wideMap
  python manual_drive.py --map Track01 --port 3000

명령어 (프롬프트에서 입력):
  <속도>                 목표속도(km/h)까지 직진 가속 후 정착까지 주행   예) 60
  <속도> <조향>          목표속도 유지하며 조향 인가(스텝조향)             예) 60 0.2
  <속도> <조향> <시간>   그 조향으로 정확히 <시간>초 주행                  예) 60 0.2 5
                         (조향 -1~+1, +가 좌회전 방향)
  stop                   브레이크로 정지 (로깅 안 함)
  reset                  스폰 위치로 리셋(속도 0, 직진, 로깅 안 함)
  save <이름>            ★직전 drive 명령의 데이터만★ 이름.csv+npz로 저장  예) save straight60
  clear                  직전 drive 버퍼 비우기
  info                   현재 상태 + 직전 drive 저장여부
  q / quit               (미저장 있으면 보관) 종료
  h / help               도움말

데이터는 drive 할 때만 버퍼에 담기고, save 하기 전까지는 다음 drive가 덮어씀.
즉 한 drive = 한 시나리오 = 한 파일. 저장하고 싶은 주행만 save.

취득 컬럼: t, cmd_id, target_v_kmh, x, y, z, yaw_deg, speed_kmh,
          v_x, v_y, a_x, a_y(차체), ax_world, ay_world, r_degps,
          delta_deg, steer_cmd, throttle, brake
================================================================================
"""
import os, sys, time, argparse, csv
import numpy as np

LOG_COLS = ['t', 'cmd_id', 'target_v_kmh', 'x', 'y', 'z', 'yaw_deg', 'speed_kmh',
            'v_x', 'v_y', 'a_x', 'a_y', 'ax_world', 'ay_world', 'r_degps',
            'delta_deg', 'steer_cmd', 'throttle', 'brake']


def get_params(vehicle):
    p = {'front_max_steer_rad': np.deg2rad(70.0), 'mass': 2380.0,
         'wheelbase': 2.6324}
    try:
        pc = vehicle.get_physics_control()
        p['mass'] = float(pc.mass)
        p['front_max_steer_rad'] = float(np.deg2rad(
            0.5 * (pc.wheels[0].max_steer_angle + pc.wheels[1].max_steer_angle)))
        wp = [np.array([w.position.x, w.position.y, w.position.z]) / 100 for w in pc.wheels]
        p['wheelbase'] = float(np.linalg.norm(0.5*(wp[0]+wp[1]) - 0.5*(wp[2]+wp[3])))
    except Exception:
        pass
    return p


def set_spectator(world, vehicle, back=14.0, up=9.0, pitch=-28.0):
    import carla
    tf = vehicle.get_transform(); yaw = np.deg2rad(tf.rotation.yaw)
    world.get_spectator().set_transform(carla.Transform(
        carla.Location(x=tf.location.x - back*np.cos(yaw),
                       y=tf.location.y - back*np.sin(yaw), z=tf.location.z + up),
        carla.Rotation(pitch=pitch, yaw=tf.rotation.yaw)))


def read_row(vehicle, params, t, cmd_id, target_v):
    tf = vehicle.get_transform()
    vel = vehicle.get_velocity(); acc = vehicle.get_acceleration()
    ang = vehicle.get_angular_velocity(); ctrl = vehicle.get_control()
    yaw = np.deg2rad(tf.rotation.yaw); c, s = np.cos(yaw), np.sin(yaw)
    v_x = c*vel.x + s*vel.y; v_y = -s*vel.x + c*vel.y
    a_x = c*acc.x + s*acc.y; a_y = -s*acc.x + c*acc.y
    delta = float(ctrl.steer) * params['front_max_steer_rad']
    speed = float(np.sqrt(vel.x**2 + vel.y**2))
    return [t, cmd_id, target_v, tf.location.x, tf.location.y, tf.location.z,
            tf.rotation.yaw, speed*3.6, v_x, v_y, a_x, a_y, acc.x, acc.y,
            np.rad2deg(ang.z), np.rad2deg(delta), float(ctrl.steer),
            float(ctrl.throttle), float(ctrl.brake)]


class Session:
    def __init__(self, args):
        import carla
        self.carla = carla
        self.dt = 0.05
        self.client = carla.Client('localhost', args.port); self.client.set_timeout(120.0)
        print(f"⏳ wideMap 로드..." if args.map == 'wideMap' else f"⏳ {args.map} 로드...")
        self.world = self.client.load_world(args.map)
        for layer in [carla.MapLayer.Foliage, carla.MapLayer.Buildings,
                      carla.MapLayer.ParkedVehicles, carla.MapLayer.Props,
                      carla.MapLayer.StreetLights, carla.MapLayer.Particles]:
            try: self.world.unload_map_layer(layer)
            except Exception: pass
        self.world.set_weather(carla.WeatherParameters.ClearNoon)
        self.original = self.world.get_settings()
        st = self.world.get_settings()
        st.synchronous_mode = True; st.fixed_delta_seconds = self.dt
        try:
            st.substepping = True; st.max_substep_delta_time = 0.01; st.max_substeps = 10
        except Exception: pass
        self.world.apply_settings(st)

        bp = self.world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
        bp.set_attribute('role_name', 'hero')
        try: sps = self.world.get_map().get_spawn_points()
        except Exception: sps = []
        self.spawn_tf = sps[0] if sps else carla.Transform(carla.Location(0, 0, 5.0))
        self.spawn_tf.location.z += 0.5
        self.vehicle = self.world.try_spawn_actor(bp, self.spawn_tf)
        if self.vehicle is None:
            self.spawn_tf.location.z += 3.0
            self.vehicle = self.world.try_spawn_actor(bp, self.spawn_tf)
        if self.vehicle is None:
            raise RuntimeError("spawn 실패")
        for _ in range(40): self.world.tick()
        set_spectator(self.world, self.vehicle)
        self.params = get_params(self.vehicle)
        self.t = 0.0
        self.cmd_id = 0
        self.last_run = []      # 가장 최근 drive 명령의 프레임 (save 대상)
        self.saved = True       # 마지막 drive 데이터가 저장됐는지
        self.outdir = args.outdir
        print(f"✅ AMG 스폰 완료  L={self.params['wheelbase']:.3f}m  "
              f"δ_max={np.rad2deg(self.params['front_max_steer_rad']):.0f}°  "
              f"맵={args.map}")

    def _tick(self, throttle, brake, steer, target_v, record=True):
        self.world.tick(); self.t += self.dt
        self.vehicle.apply_control(self.carla.VehicleControl(
            throttle=float(np.clip(throttle, 0, 1)),
            brake=float(np.clip(brake, 0, 1)),
            steer=float(np.clip(steer, -1, 1))))
        set_spectator(self.world, self.vehicle)
        if record:   # drive 만 기록. stop/reset 전이는 데이터에서 제외
            self.last_run.append(
                read_row(self.vehicle, self.params, self.t, self.cmd_id, target_v))

    def _speed_kmh(self):
        v = self.vehicle.get_velocity()
        return float(np.sqrt(v.x**2 + v.y**2)) * 3.6

    def drive(self, target_kmh, steer=0.0, dur=None):
        """target 속도 유지 + steer 인가. dur초(주면) 또는 속도 정착까지.
        이 명령의 프레임만 self.last_run 에 새로 담는다(이전 drive는 덮어씀)."""
        if self.last_run and not self.saved:
            print(f"  ⚠️ 이전 drive({len(self.last_run)}f) 미저장 → 덮어씀. "
                  f"필요했으면 save 먼저.")
        self.cmd_id += 1
        self.last_run = []; self.saved = False
        tgt = target_kmh / 3.6
        realtime = True
        n = int(dur / self.dt) if dur is not None else 100000
        settle = 0
        i = 0; last = time.time()
        ay_peak = 0.0
        while i < n:
            v = self.vehicle.get_velocity()
            v_ms = float(np.sqrt(v.x**2 + v.y**2))
            err = tgt - v_ms
            thr = float(np.clip(0.25*err, 0, 1))
            brk = float(np.clip(-0.30*err, 0, 1)) if err < -1.0 else 0.0
            self._tick(thr, brk, steer, target_kmh)
            row = self.last_run[-1]
            ay_peak = max(ay_peak, abs(row[11]))    # row[11] = a_y (차체)
            # 실시간 페이싱
            if realtime:
                el = time.time() - last
                if el < self.dt: time.sleep(self.dt - el)
                last = time.time()
            i += 1
            # dur 미지정 → 속도 정착하면 종료
            if dur is None:
                if abs(err)*3.6 < 2.0:
                    settle += 1
                    if settle > int(0.7/self.dt):
                        break
                else:
                    settle = 0
                if i > int(25/self.dt):   # 안전: 25초 넘으면 중단
                    print("  (25초 초과 — 목표속도 도달 실패, 중단)"); break
        print(f"  cmd#{self.cmd_id}: v={self._speed_kmh():.1f}km/h "
              f"steer={steer:+.2f} δ={steer*np.rad2deg(self.params['front_max_steer_rad']):+.0f}° "
              f"|ay|peak={ay_peak:.1f}m/s² frames={i}")

    def stop(self):
        self.cmd_id += 1
        last = time.time()
        for _ in range(int(8/self.dt)):
            self._tick(0.0, 1.0, 0.0, 0.0, record=False)
            el = time.time() - last
            if el < self.dt: time.sleep(self.dt - el)
            last = time.time()
            if self._speed_kmh() < 0.5: break
        print(f"  정지 (v={self._speed_kmh():.1f}km/h)")

    def reset(self):
        self.stop()
        self.vehicle.set_transform(self.spawn_tf)
        self.vehicle.set_target_velocity(self.carla.Vector3D(0, 0, 0))
        self.vehicle.set_target_angular_velocity(self.carla.Vector3D(0, 0, 0))
        for _ in range(20): self._tick(0, 0, 0, 0, record=False)
        print("  리셋 완료 (스폰 위치)")

    def save(self, name):
        """가장 최근 drive 명령의 데이터를 name.csv/.npz 로 저장."""
        if not self.last_run:
            print("  ⚠️ 저장할 최근 drive 데이터 없음 (drive 먼저)"); return
        os.makedirs(self.outdir, exist_ok=True)
        base = os.path.join(self.outdir, name)
        arr = np.array(self.last_run, dtype=float)
        np.savez(base + '.npz', data=arr, cols=np.array(LOG_COLS))
        with open(base + '.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(LOG_COLS); w.writerows(self.last_run)
        self.saved = True
        print(f"  ✅ 저장: {base}.csv / .npz  ({len(self.last_run)} frames)")

    def info(self):
        v = self._speed_kmh(); loc = self.vehicle.get_location()
        mark = '미저장' if (self.last_run and not self.saved) else '저장됨/없음'
        print(f"  v={v:.1f}km/h  x={loc.x:.1f} y={loc.y:.1f}  "
              f"최근 drive {len(self.last_run)} frames [{mark}], cmd#{self.cmd_id}")

    def close(self):
        try: self.world.apply_settings(self.original)
        except Exception: pass
        try: self.vehicle.destroy()
        except Exception: pass


HELP = """
명령어:
  60              → 60km/h까지 직진 가속 후 정착까지 주행
  60 0.2          → 60km/h 유지하며 조향 0.2 인가 (속도 정착까지)
  60 0.2 5        → 조향 0.2로 정확히 5초 주행
  save <이름>     → ★직전 drive★ 데이터만 out/<이름>.csv+npz 로 저장
  stop / reset / clear / info / q / help
  * 저장 안 한 drive는 다음 drive가 덮어씀. 한 drive = 한 파일.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--map', default='wideMap')
    ap.add_argument('--outdir', default='out')
    args = ap.parse_args()

    sess = Session(args)
    print(HELP)
    try:
        while True:
            try:
                line = input('drive> ').strip()
            except EOFError:
                break
            if not line:
                continue
            low = line.lower()
            if low in ('q', 'quit', 'exit'):
                break
            elif low in ('h', 'help'):
                print(HELP)
            elif low == 'stop':
                sess.stop()
            elif low == 'reset':
                sess.reset()
            elif low == 'clear':
                sess.last_run = []; sess.saved = True; print("  최근 drive 버퍼 비움")
            elif low == 'info':
                sess.info()
            elif low.startswith('save'):
                parts = line.split()
                sess.save(parts[1] if len(parts) > 1 else 'run')
            else:
                toks = line.split()
                try:
                    spd = float(toks[0])
                    steer = float(toks[1]) if len(toks) > 1 else 0.0
                    dur = float(toks[2]) if len(toks) > 2 else None
                    sess.drive(spd, steer, dur)
                except (ValueError, IndexError):
                    print("  ? 형식: <속도> [조향] [시간]  또는 stop/reset/save/q/help")
    except KeyboardInterrupt:
        print("\n중단됨")
    finally:
        # 미저장 drive가 남아있으면 유실 방지용으로만 보관 저장
        if sess.last_run and not sess.saved:
            print("  ⚠️ 미저장 drive 있음 → out/autosave_unsaved 로 보관")
            sess.save('autosave_unsaved')
        sess.close()
        print("✅ 종료")


if __name__ == '__main__':
    main()
