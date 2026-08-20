#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_frenet.py — Frenet expert 데이터 수집 (방식2)
================================================================================
동결한 AMG Frenet 컨트롤러(step())를 엔진으로 그대로 쓰고,
옛 수집코드에서 ScenarioGenerator(교란 출발) + QualityChecker(feasible&on-track 필터)
+ CollisionSensor 만 이식. 라벨(mpc_gt) 포맷은 옛 것과 동일 → BERT 호환.

저장: PlanT 포맷  save_dir/route_XXXX/{measurements,boxes,mpc_gt}/{frame:04d}.json.gz
사용:  python collect_frenet.py --out mpc_frenet_dataset --scenarios 50
================================================================================
"""
import sys, os, gzip, json, time, argparse
from pathlib import Path
import numpy as np
import carla

import mpc_race_controller_track_AMG_corner as AMG   # 제약 expert: 4-corner + ellipse
from mpc_collect_multi_scenario_track import ScenarioGenerator, QualityChecker, CollisionSensor

RACELINE = 'routes/track01_centerline_mincurv_0814.pkl'   # 2026-08-14 재생성: ggv ax=20.6/ay=17.5 (MPC-consistent: 제동≤20.6, 코너 ay≤17.5 margin, ellipse 전구간 안쪽)
SPAWN_XY = (-300.5, 73.6)

# ── 동결 expert config = _AMG mpc_config 검증본 동기화 (2026-08-04, 100% feasible run) ──
FROZEN_CONFIG = {                # _AMG 검증본과 동일 (raceline·ay·vref·q_v 동기화)
    'wheelbase': 2.6324, 'max_steer_angle': 1.22,
    'horizon': 20, 'dt': 0.1, 'v_min': 0.0, 'v_max': 60.0,
    'a_min': -20.6, 'a_max': 13.0, 'ay_max': 20.6,
    'friction_ellipse': True, 'ax_fric': 20.6,   # ELLIPSE ON (마찰원 결합 ax-ay)
    # ── 4-corner 트랙 바운더리(차 사각형 in-track) + k=0 스킵(recursive feasibility, 0 infeasible) ──
    'corner_boundary': True, 'car_half_length': 2.2675, 'car_half_width': 1.0309,
    'corner_buffer': 0.0, 'skip_k0_boundary': True,
    'd_left': 5.7, 'd_right': 5.7, 'margin': -1.0,          # margin은 center모드용(corner모드는 corner_buffer 사용)
    'boundary_pkl': 'routes/track01_boundary_only.pkl', 'boundary_mode': 'hard',
    'vref_margin': 1.0, 'vref_scale': 0.96,               # 0.95 (검증본; 1.0은 zero-margin 크래시)
    'q_e1': 25.0, 'q_e2': 10.0, 'q_v': 0.1,                # q_v 0.1 (standalone과 통일, 0 infeasible 입증). 0.5면 속도추종↑→코너 제동↓→e1 바깥(−0.88)→최난코너 infeasible
    'rd_a': 0.1, 'r_delta': 20.0, 'rd_delta': 2000.0,
    'target_laps': 1,
    'visualize': False,          # 수집: matplotlib 창 없음
}


def build_mpc_gt(mpc, control, ref_traj, accel, delta):
    """AMG step() 후 컨트롤러 상태 → BERT 라벨. 학습 타겟 = (a, δ).

    infeasible이면 실제 적용된 fallback (a,δ)를 라벨로 저장(fallback-fill):
    δ=직전 성공해(funnel 만족)·a=감속 → 제약만족 제어라 유효 라벨.
    """
    N = mpc.frenet_mpc.N; nX = 4 * (N + 1)
    px, py = mpc.pred_xy
    if not mpc.last_solve_ok:
        return {
            'trajectory':     np.stack([px, py], axis=1).tolist(),
            'target_speed':   float(ref_traj[3, 0]),
            'acceleration':   float(accel),           # 적용된 fallback a
            'delta':          float(delta),           # 적용된 fallback δ (last_good, funnel만족)
            'throttle':       float(control.throttle),
            'brake':          float(control.brake),
            'steer':          float(control.steer),
            'feasible':       False, 'fallback': True,
            'horizon_length': N,
        }
    z = mpc.frenet_mpc.prev_solution
    U = z[nX:].reshape(2, N, order='F')
    X = z[:nX].reshape(4, N + 1, order='F')
    return {
        'trajectory':      np.stack([px, py], axis=1).tolist(),
        'accelerations':   U[0, :].tolist(),
        'deltas':          U[1, :].tolist(),          # [a, δ] 형식 (δ rad)
        'velocities':      X[3, :].tolist(),
        'target_speed':    float(ref_traj[3, 0]),
        'acceleration':    float(U[0, 0]),            # ← 학습 타겟 a
        'delta':           float(U[1, 0]),            # ← 학습 타겟 δ (rad)
        'throttle':        float(control.throttle),
        'brake':           float(control.brake),
        'steer':           float(control.steer),
        'feasible':        True,
        'horizon_length':  N,
    }


def spawn_xy(scenario, raceline):
    """시나리오 → 스폰 (x, y) (raceline wp + lateral 법선offset)."""
    wp = raceline[scenario['start_idx'] % len(raceline)]
    perp = wp['yaw'] + np.pi / 2
    return (wp['x'] + scenario['lateral_offset'] * np.cos(perp),
            wp['y'] + scenario['lateral_offset'] * np.sin(perp))


def spawn_transform(scenario, raceline, spawn_z):
    """시나리오(start_idx, lateral/yaw offset) → carla.Transform."""
    wp = raceline[scenario['start_idx'] % len(raceline)]
    base_yaw = wp['yaw']
    x, y = spawn_xy(scenario, raceline)
    yaw = np.arctan2(np.sin(base_yaw + scenario['yaw_offset']),
                     np.cos(base_yaw + scenario['yaw_offset']))
    return carla.Transform(carla.Location(x=x, y=y, z=spawn_z),
                           carla.Rotation(yaw=np.rad2deg(yaw)))


def generate_spawns(raceline, config, n, base_idx, half_width=1.0, safety=0.2,
                    lat_max=3.0, pos_jitter=5, seed=0, whole_track=True, yaw_max_deg=15.0,
                    corner_bias=0.0, overspeed=None):
    """스폰 시나리오 생성 (collect·preview 공통 = 단일 진실원).

    기준점(base_idx)±pos_jitter 부근에서 lateral 후보(±lat_max)를 뽑아
    ①트랙 안(중심선 거리 ≤ 트랙반폭−차체−여유)  ②컨트롤러 코리도어(infeasible@0 방지)
    이중필터 통과분만 n개. yaw=0(평소 방향). +lat=좌, -lat=우.
    """
    import pickle as _pk
    from frenet_mpc_corner import FrenetMPCOptimizer, FrenetTransform
    bd = _pk.load(open(config['boundary_pkl'], 'rb'))
    cen = np.array(bd['center']); wl = np.array(bd['width_left']); wr = np.array(bd['width_right'])
    ft = FrenetTransform(raceline)
    cm = FrenetMPCOptimizer(dict(config), raceline); mg = cm.margin
    N = len(raceline); i0 = base_idx % N

    hl_box = config.get('car_half_length', 2.2675)   # 차 박스 반장 (yaw 반영 코너 이탈 판정)
    hw_box = config.get('car_half_width', 1.0309)     # 차 박스 반폭
    def _safe(idx, lat, yaw=0.0):
        sc = {'start_idx': int(idx) % N, 'lateral_offset': float(lat),
              'yaw_offset': float(yaw), 'use_base_spawn': False}
        sx, sy = spawn_xy(sc, raceline)
        j = int(np.argmin((cen[:, 0] - sx) ** 2 + (cen[:, 1] - sy) ** 2))
        ext = hl_box * abs(np.sin(yaw)) + hw_box * abs(np.cos(yaw))   # 박스 횡extent (yaw 틀어지면 앞/뒤 코너가 더 벌어짐)
        if np.hypot(cen[j, 0] - sx, cen[j, 1] - sy) > min(float(wl[j]), float(wr[j])) - ext - safety:
            return None                                        # 차 박스가 트랙폭 밖 → 이탈
        ft.reset()   # whole-track: 국소탐색 상태 리셋 → 전역투영 (안 하면 흩어진 idx서 e1 폭발)
        st, _ = ft.transform(sx, sy, raceline[sc['start_idx']]['yaw'], 0.0)
        s, e1 = float(st[0]), float(st[1])
        clr = ext + safety                                     # 박스 코너(e1±ext)+여유가 벽 안에
        if not (-(float(cm.dright_of_s(s)) - clr) <= e1 <= float(cm.dleft_of_s(s)) - clr):
            return None                                        # 박스가 코리도어(e1±ext) 밖 → 이탈/infeasible@0
        side = 'L' if lat > 0.05 else ('R' if lat < -0.05 else 'C')
        sc['description'] = f'{side}{abs(lat):.1f}_i{sc["start_idx"]}'
        return sc

    rng = np.random.default_rng(seed)
    latvals = np.linspace(-lat_max, lat_max, 41)
    yaw_max = np.deg2rad(yaw_max_deg)
    # ── corner_bias: |curvature| 가중으로 고곡률(코너·진입부) idx에 편향 (0=uniform, 1=곡률비례) ──
    idx_p = None
    if corner_bias > 0.0:
        _cv = np.abs(np.array([wp.get('curvature', 0.0) for wp in raceline]))
        if _cv.sum() > 0:
            idx_p = (1.0 - corner_bias) / N + corner_bias * (_cv / _cv.sum())
            idx_p = idx_p / idx_p.sum()
    v_lo = config.get('v_min', 0.0); v_hi = config.get('v_max', 60.0)
    scs = []; tries = 0
    while len(scs) < n and tries < n * 80:
        # ── 회복데이터: whole_track이면 전 구간(corner_bias면 곡률가중) idx + 헤딩 perturbation ──
        if whole_track:
            idx = int(rng.choice(N, p=idx_p)) if idx_p is not None else int(rng.integers(0, N))
        else:
            idx = i0 + int(rng.integers(-pos_jitter, pos_jitter + 1))
        yaw = float(rng.uniform(-yaw_max, yaw_max))
        sc = _safe(idx, float(rng.choice(latvals)), yaw)
        if sc is not None:
            # ── overspeed: 초기속도 = raceline v_ref × uniform(범위), v_max 클립 (동적 과속상태) ──
            if overspeed is not None:
                _vref = float(raceline[sc['start_idx']].get('velocity', 30.0))
                sc['init_speed'] = float(np.clip(_vref * rng.uniform(overspeed[0], overspeed[1]), v_lo, v_hi))
            scs.append(sc)
        tries += 1
    return scs


def ground_z(world, x, y):
    """raycast 지면 z (실패시 폴백)."""
    try:
        pts = world.cast_ray(carla.Location(x, y, 50), carla.Location(x, y, -10))
        gz = [p.location.z for p in pts]
        return max(gz) + 0.5 if gz else 1.0
    except Exception:
        return 1.0


def run_scenario(world, vehicle_bp, raceline, scenario, save_dir, route_name,
                 fc_drop=1.0, max_steps=4000, max_consec=30,
                 dL=None, dR=None, half_width=1.0, body_tol=0.0, realtime=True):
    """한 시나리오 주행 → valid 프레임만 PlanT 포맷 저장. return (saved, summary)."""
    sx, sy = spawn_xy(scenario, raceline)        # 실제 스폰 위치서 지면 z (분산 스폰 고도 대응)
    z = ground_z(world, sx, sy)
    tf = spawn_transform(scenario, raceline, z)
    vehicle = world.try_spawn_actor(vehicle_bp, tf)
    if vehicle is None:
        tf.location.z += 2.0; vehicle = world.try_spawn_actor(vehicle_bp, tf)
    if vehicle is None:
        print(f"  ❌ spawn 실패: {scenario['description']}"); return 0, None

    coll = CollisionSensor(world, vehicle)
    mpc = AMG.MPCRaceController(vehicle, raceline, config=dict(FROZEN_CONFIG))
    qc = QualityChecker(off_track_threshold=10.0, min_success_rate=0.7)
    spectator = world.get_spectator()        # 체이스캠 (expert와 동일)
    route_dir = Path(save_dir) / route_name
    if route_dir.exists():                   # 이전 run 잔여 프레임 제거 (섞임 방지)
        import shutil; shutil.rmtree(route_dir)
    for w in range(30): world.tick()         # 착지 대기 (v2와 동일 30틱)
    if hasattr(coll, 'reset'): coll.reset()  # 착지 중 충돌 무시

    # ── tracker prime: mid-track 스폰(idx≈394) 첫 forward_diff 튐 제거 → 온전한 1랩 ──
    _et = vehicle.get_transform()
    mpc.get_lookahead_waypoints(_et.location,
                                current_heading=np.deg2rad(_et.rotation.yaw), lookahead=100)
    mpc.tracker.total_traveled = 0
    mpc.tracker.lap_count = 0

    # ── overspeed: 스폰 후 초기속도를 스폰 헤딩 방향으로 세팅 (정지→동적 과속상태 = covariate-shift 커버리지) ──
    _init_speed = float(scenario.get('init_speed', 0.0))
    if _init_speed > 0.0:
        _yaw = np.deg2rad(vehicle.get_transform().rotation.yaw)
        vehicle.set_target_velocity(carla.Vector3D(x=_init_speed * float(np.cos(_yaw)),
                                                   y=_init_speed * float(np.sin(_yaw)), z=0.0))

    dt = FROZEN_CONFIG['dt']; last_time = time.time()   # 실시간 페이싱 (expert와 동일)
    saved = 0; n_infeas = 0; n_fc = 0; n_body = 0; consec = 0; steps_done = 0; stuck = 0
    try:
        for step in range(max_steps):
            steps_done = step + 1
            # ── 실시간 동기화 (expert/v2와 동일). --fast면 생략(sync라 데이터 동일, 화면만 빨라짐) ──
            if realtime:
                now = time.time(); elapsed = now - last_time
                if elapsed < dt:
                    time.sleep(dt - elapsed)
                last_time = time.time()

            world.tick()
            et = vehicle.get_transform(); loc = et.location
            heading = np.deg2rad(et.rotation.yaw)
            wps, ridx = mpc.get_lookahead_waypoints(loc, current_heading=heading, lookahead=100)
            control, accel, dfb, kff, dcmd, ref_traj = mpc.step(wps)
            vehicle.apply_control(control)          # infeasible여도 fallback control 적용

            # ── 체이스캠 (expert와 동일: 10m 뒤·5m 위·pitch-15°) ──
            et_s = vehicle.get_transform(); yaw_s = np.deg2rad(et_s.rotation.yaw)
            spectator.set_transform(carla.Transform(
                carla.Location(x=et_s.location.x - 10.0 * np.cos(yaw_s),
                               y=et_s.location.y - 10.0 * np.sin(yaw_s),
                               z=et_s.location.z + 5.0),
                carla.Rotation(pitch=-15, yaw=et_s.rotation.yaw)))

            # ── 랩 완주 = 시나리오 종료 (참조코드와 동일: tracker.lap_count 기준) ──
            if mpc.is_finished():
                print(f"    🏁 랩 완주 @{step} — 저장 {saved}프레임"); break

            mpc_gt = build_mpc_gt(mpc, control, ref_traj, accel, dcmd)  # accel,δ(=delta_cmd) 적용값
            # 트랙거리(gross off-track용): 최근접 raceline 거리
            e1 = float(mpc.last_frenet[1]); route_dist = abs(e1)
            e2 = float(mpc.last_frenet[2])   # 헤딩오차 (Frenet [s,e1,e2,v]의 e2)
            # FC(결합그립): 차량 가속도 → 종/횡 투영 (오염 프레임 필터용)
            acc = vehicle.get_acceleration(); hd = np.deg2rad(vehicle.get_transform().rotation.yaw)
            ax_m = np.cos(hd) * acc.x + np.sin(hd) * acc.y
            ay_m = -np.sin(hd) * acc.x + np.cos(hd) * acc.y
            fc = float(np.hypot(ax_m / 22.0, ay_m / 20.6))   # 제동22·횡20.6 기준

            # ── hard-fail (실제 실패)만 중단 ──
            if coll.has_collision():
                print(f"    중단@{step} (collision)"); break
            if route_dist > qc.off_track_threshold:
                print(f"    중단@{step} (off_track e1={route_dist:.1f}m)"); break
            # ── stuck 감지: 저속(부딪힘/스핀/멈춤) 지속 → 다음 시나리오로 (충돌센서 miss 대비) ──
            _sp = float(np.hypot(vehicle.get_velocity().x, vehicle.get_velocity().y))
            if _sp < 2.0:
                stuck += 1
                if stuck > 40:      # 4s(40틱) 저속 지속 = stuck/crash → 종료
                    print(f"    중단@{step} (stuck: 저속 {_sp:.1f}m/s {stuck}프레임)"); break
            else:
                stuck = 0

            # ── 주행 안전 중단만: 연속 infeasible(stuck/스핀). 데이터 필터 아님 ──
            if not mpc.last_solve_ok:
                n_infeas += 1; consec += 1
                if consec > max_consec:
                    print(f"    중단@{step} (연속 infeasible {consec}) — stuck"); break
            else:
                consec = 0

            # ── 진단값 계산 (저장은 전부. 정리는 validation --delete 후처리가 담당) ──
            over = 0.0
            if dL is not None:
                nidx = ridx % len(raceline)
                over = max((e1 + half_width) - dL[nidx], (-e1 + half_width) - dR[nidx])
            if fc > 1.0:  n_fc += 1
            if over > 0.0: n_body += 1

            # ── DAgger targeted 수집: save_s 구간만 저장, 통과하면 조기종료 (save_s 없으면 전부 저장=기존 동작) ──
            _save = scenario.get('save_s')
            if _save is not None:
                s_cur = float(mpc.last_frenet[0])   # 글로벌 arc-length s
                if s_cur > _save[1] + 5.0:
                    print(f"    ✅ save_s 통과 @{step} (s={s_cur:.0f}m) — 저장 {saved}"); break
                if not (_save[0] <= s_cur <= _save[1]):
                    continue        # 빌드업 구간(저장 전) → 주행만, 저장 스킵

            # ── 저장 (PlanT) — raw 전부 저장, 후처리 판단용 필드 포함 ──
            et = vehicle.get_transform(); ev = vehicle.get_velocity()
            meas = {
                'ego_matrix': et.get_matrix(),
                'pos_global': [et.location.x, et.location.y, et.location.z],
                'theta': np.deg2rad(et.rotation.yaw),
                'speed': float(np.hypot(ev.x, ev.y)),
                'target_speed': mpc_gt.get('target_speed', 0.0),
                'route': [[w['x'], w['y']] for w in wps],
                'target_speed_profile': [round(float(w['velocity']), 3) for w in wps],   # (백업) 거리기반: 앞 100점 raw raceline velocity
                'vref_horizon': [round(float(x), 3) for x in np.array(ref_traj[3, :]).ravel()],  # ★MPC 호라이즌 vref (N=20) = 실제 MPC reference. 학생 인풋 주력
                'mpc_gt': mpc_gt,
                'scenario': scenario['description'],       # 검증 라벨용
                'lateral_offset': float(scenario['lateral_offset']),
                'yaw_offset': float(scenario['yaw_offset']),
                'feasible': bool(mpc.last_solve_ok),       # 후처리: infeasible 삭제
                'solve_status': getattr(mpc.frenet_mpc, 'last_status', '?'),  # IPOPT 상태 진단

                'fc': fc, 'ax_meas': float(ax_m), 'ay_meas': float(ay_m),  # 후처리: FC>1 삭제
                # 정확한 트랙이탈 판정용 (컨트롤러 arc-length e1 + 그 지점 경계)
                'e1': e1,
                'e2': e2,                                  # 헤딩오차 (Frenet 상태 [s,e1,e2,v])
                'yaw_rate': float(np.deg2rad(vehicle.get_angular_velocity().z)),  # 요레이트 (미래 dynamic Frenet)
                'vy': float(-np.sin(hd) * ev.x + np.cos(hd) * ev.y),              # 차체 횡속도 (미래 dynamic)
                'vx': float( np.cos(hd) * ev.x + np.sin(hd) * ev.y),              # 차체 종속도
                'd_left':  float(dL[nidx]) if dL is not None else None,
                'd_right': float(dR[nidx]) if dL is not None else None,
                'body_over': float(over),                  # 차체가 벽 넘은 양(음수=여유)
                # ── PlanT 로더 필수 필드 (dataset_race.py가 무조건 읽음) ──
                'brake': float(control.brake),             # line393: brake면 target_speed=0
                'route_original': [[w['x'], w['y']] for w in wps],  # line406: 기준경로(global)
                'speed_limit': 120.0,                      # line397: speed_cats{50,80,100,120} — 레이싱 무관 상수
                'augmentation_translation': 0.0,           # line402: 증강 안 씀(교란 스폰으로 대체)
                'augmentation_rotation': 0.0,              # line403
            }
            for sub, obj in [('measurements', meas), ('mpc_gt', mpc_gt), ('boxes', [])]:
                fp = route_dir / sub / f'{saved:04d}.json.gz'
                fp.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(fp, 'wt', encoding='utf-8') as f:
                    json.dump(obj, f)
            saved += 1
    finally:
        coll.destroy(); vehicle.destroy()
    summ = {'saved': saved, 'infeasible': n_infeas, 'fc_dropped': n_fc,
            'body_dropped': n_body, 'steps': steps_done,
            'infeas_pct': (n_infeas / steps_done * 100) if steps_done else 0.0}
    return saved, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='mpc_frenet_dataset_ggv17_corner')
    ap.add_argument('--start', type=int, default=0,
                    help='이 시나리오 인덱스부터 시작 (resume: 앞 N개 스킵, 기존 route_0000~ 보존/재수집)')
    ap.add_argument('--scenarios', type=int, default=50)   # (구) 단일방식 총개수 — 지금은 n_start+n_wide 사용
    ap.add_argument('--n_start', type=int, default=100, help='기존 출발점(스타트 부근) 스폰 개수 (추론 시작 정합용)')
    ap.add_argument('--n_wide',  type=int, default=200, help='전 구간 랜덤 스폰 개수 (회복데이터)')
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--fc_drop', type=float, default=1.0, help='FC>이 값 프레임 저장 스킵(오염필터). 0=off')
    ap.add_argument('--half_width', type=float, default=1.0, help='반차폭 — 차체 트랙이탈 프레임 저장 스킵')
    ap.add_argument('--wide', action='store_true', default=True,
                    help='원래 스폰위치서 lateral 트랙폭 전체로 넓게. --no-wide면 옛 방식')
    ap.add_argument('--no-wide', dest='wide', action='store_false')
    ap.add_argument('--lat_max', type=float, default=3.0, help='lateral 한쪽 최대(m). 3=안전복구범위, 8=트랙폭전체')
    ap.add_argument('--pos_jitter', type=int, default=5, help='스폰 위치 ±N waypoint 다양화(작을수록 기준점 집중)')
    ap.add_argument('--corner_bias', type=float, default=0.0, help='전구간 스폰을 고곡률(코너) idx에 편향 (0=uniform, 0.5~0.7=코너집중)')
    ap.add_argument('--overspeed', type=str, default=None, help='전구간 초기속도=v_ref×uniform(lo,hi). 예 1.0-1.3. 없으면 v=0')
    ap.add_argument('--seed', type=int, default=0, help='재현용 시드')
    ap.add_argument('--dagger', type=str, default=None,
                    help='targeted DAgger: violation_regions.json 경로. 위반구간 spawn_idx서 스폰→save_s만 저장 (n_start/n_wide 무시)')
    ap.add_argument('--n_per_region', type=int, default=40, help='DAgger: 위반구간당 스폰 개수')
    ap.add_argument('--fast', action='store_true',
                    help='실시간 sleep 제거(배치 고속). sync라 데이터 동일')
    args = ap.parse_args()

    client = carla.Client('localhost', args.port); client.set_timeout(60.0)
    world = client.load_world('Track01', carla.MapLayer.NONE)
    for L in [carla.MapLayer.Foliage, carla.MapLayer.Buildings, carla.MapLayer.ParkedVehicles,
              carla.MapLayer.Props, carla.MapLayer.StreetLights, carla.MapLayer.Particles]:
        world.unload_map_layer(L)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1          # MPC dt=0.1과 일치
    world.apply_settings(settings)

    _smooth = os.environ.get('SMOOTH', '0') != '0'   # 기본 OFF: MPC-consistent raceline이라 raw velocity 그대로 (SMOOTH=1로 스무딩 재활성)
    raceline, _ = AMG.load_raceline(RACELINE, v_max=70.0, smooth_vel=_smooth)
    rxy = np.array([[w['x'], w['y']] for w in raceline])
    from boundary_dist import compute_dlr
    dL, dR = compute_dlr(raceline, FROZEN_CONFIG['boundary_pkl'])
    hw = args.half_width; safety = 0.2
    hl_box = FROZEN_CONFIG['car_half_length']; hw_box = FROZEN_CONFIG['car_half_width']  # 박스 실측 반장/반폭

    # ── 스폰 = 기존출발(cluster) + 전구간(whole-track) 혼합 ──
    base_idx = int(np.argmin(np.hypot(rxy[:, 0] - SPAWN_XY[0], rxy[:, 1] - SPAWN_XY[1])))
    def start_in_track(sc):   # 코리도어 밖 시작 배제 — 차 박스 기준 (yaw 반영, +lat=좌벽 dL/-lat=우벽 dR)
        i = sc['start_idx'] % len(raceline)
        yaw = sc.get('yaw_offset', 0.0)
        ext = hl_box * abs(np.sin(yaw)) + hw_box * abs(np.cos(yaw))   # 박스 횡extent (yaw 틀어지면 앞/뒤 코너↑)
        return -(dR[i] - ext - safety) <= sc['lateral_offset'] <= (dL[i] - ext - safety)
    scenarios = []
    if args.dagger:
        # ── DAgger targeted: 각 위반구간 spawn_idx서 스폰(offset/heading 다양) → run_scenario가 save_s 구간만 저장 ──
        import json as _json
        _regs = _json.load(open(args.dagger)).get('regions', [])
        for reg in _regs:
            _os = tuple(float(x) for x in args.overspeed.split('-')) if args.overspeed else None
            sc_reg = generate_spawns(raceline, FROZEN_CONFIG, args.n_per_region, int(reg['spawn_idx']),
                                     half_width=hw, safety=safety, lat_max=args.lat_max,
                                     pos_jitter=args.pos_jitter, seed=args.seed + int(reg['id']),
                                     whole_track=False, overspeed=_os)
            for sc in sc_reg:
                sc['save_s'] = reg['save_s']                       # run_scenario 저장 필터 (글로벌 s)
                sc['description'] = f"dag_r{reg['id']}_" + sc['description']
            scenarios += sc_reg
            print(f"🎯 region#{reg['id']} viol_s={reg['viol_s']} save_s={reg['save_s']}: {len(sc_reg)}스폰 @idx{reg['spawn_idx']}")
        print(f"총 {len(scenarios)}개 DAgger 시나리오 ({len(_regs)}구간 × ~{args.n_per_region})")
    # ① 기존 출발점 부근 (cluster) — 추론 시작 정합용 (n_start개)
    if args.n_start > 0 and not args.dagger:
        # generate_spawns(whole_track=False): base_idx±pos_jitter 클러스터 + 루프until-n-valid → 정확히 n_start개.
        # (ScenarioGenerator 고정셋은 start_in_track서 극단조합(2.0m+15deg 등 박스가 코리도어 초과) 17개 탈락 → 83개밖에
        #  안 나왔음. before_17 working 데이터가 이 generate_spawns 방식 = "L0.9_i398" 랜덤 클러스터 100개였음)
        sc_start = generate_spawns(raceline, FROZEN_CONFIG, args.n_start, base_idx,
                                   half_width=hw, safety=safety, lat_max=args.lat_max,
                                   pos_jitter=args.pos_jitter, seed=args.seed, whole_track=False)
        scenarios += sc_start
        print(f"🏁 기존출발 스폰 {len(sc_start)}개 @ idx{base_idx} 부근 (클러스터, 루프until-{args.n_start})")
    # ② 전 구간 랜덤 (whole-track) — 회복데이터 (n_wide개). corner_bias=고곡률편향, overspeed=동적 과속상태
    if args.n_wide > 0 and not args.dagger:
        _os = tuple(float(x) for x in args.overspeed.split('-')) if args.overspeed else None
        sc_wide = generate_spawns(raceline, FROZEN_CONFIG, args.n_wide, base_idx,
                                  half_width=hw, safety=safety, lat_max=args.lat_max,
                                  pos_jitter=args.pos_jitter, seed=args.seed,
                                  corner_bias=args.corner_bias, overspeed=_os)
        scenarios += sc_wide
        lats = [s['lateral_offset'] for s in sc_wide]
        _sp = [s.get('init_speed', 0.0) * 3.6 for s in sc_wide]
        print(f"↔️ 전구간 스폰 {len(sc_wide)}개 (lateral {min(lats):+.1f}~{max(lats):+.1f}m, "
              f"corner_bias={args.corner_bias}, init_speed {min(_sp):.0f}~{max(_sp):.0f}km/h, 이중필터)")
    if not args.dagger:
        print(f"총 {len(scenarios)}개 시나리오 (기존출발 {args.n_start} + 전구간 {args.n_wide})")

    bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]
    bp.set_attribute('role_name', 'hero')

    print(f"\n{'='*60}\n수집 시작: {len(scenarios)}개 시나리오 → {args.out}\n{'='*60}")
    total = 0
    try:
        for i, sc in enumerate(scenarios):
            if i < args.start:          # resume: 이미 수집한 앞 N개 스킵 (기존 route 보존)
                continue
            print(f"[{i+1}/{len(scenarios)}] {sc['description']} (lat={sc['lateral_offset']:+.1f} yaw={np.rad2deg(sc['yaw_offset']):+.0f}°)")
            n, summ = run_scenario(world, bp, raceline, sc, args.out,
                                   f'route_{i:04d}', fc_drop=args.fc_drop,
                                   dL=dL, dR=dR, half_width=args.half_width,
                                   realtime=not args.fast)
            total += n
            if summ:
                print(f"    저장(전부) {n}프레임 / {summ['steps']}스텝 "
                      f"— 플래그: infeasible {summ['infeasible']}, "
                      f"FC>1 {summ['fc_dropped']}, 차체이탈 {summ['body_dropped']} "
                      f"(→ validation --delete 로 정리)")
    finally:
        settings.synchronous_mode = False; settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        print(f"\n{'='*60}\n✅ 완료 — 총 {total} valid 프레임 저장 → {args.out}\n{'='*60}")


if __name__ == '__main__':
    main()
