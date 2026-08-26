#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
racetrack_agent_AMG.py — 제약상속 (a, δ) 정책 폐루프 추론 에이전트
================================================================================
constrained kinematic NMPC expert 를 모방해 학습한 plain BERT 정책(LitHFLM)을
CARLA 에서 폐루프로 주행시킨다. 논문(RA-L)의 핵심 검증:
  "학습 정책이 expert 의 제약만족 거동(속도의존 조향 funnel, 트랙 바운더리,
   교란 회복)을 상속했는가?"

수집 파이프라인(collect_frenet.py / mpc_race_controller_track_AMG.py)과 동일 세팅:
  차량    : vehicle.amg_racecar.amg_racecar  (wheelbase 2.6324, max_steer 1.22)
  raceline: track01_centerline_mincurv_0804.pkl (AMG.load_raceline v_max=70)
  dt=0.1 (10 Hz), horizon N=20, ay_max=20.8, a∈[-18.8,13]

모델 I/O (학습과 정확히 일치):
  입력  : route(20,2 ego frame 100m), input_ego_speed, target_speed, speed_limit(idx=3)
  출력  : pred_plan[3] = pred_controls (1,20,2)  [정규화된 (a, δ)]
  역정규화(k=0 적용): a = tanh(raw_a)·A_MAX,  δ = tanh(raw_δ)·DELTA_MAX
          A_MAX/DELTA_MAX 는 체크포인트(lit)에서 직접 읽어 학습과 100% 일치

사용:
  cd /workspace/plant2/PlanT
  python racetrack_agent_AMG.py                       # best ckpt 자동선택, 1 lap
  python racetrack_agent_AMG.py --checkpoint checkpoints/epoch=054_20260723_val_loss_all=0.0004.ckpt
  python racetrack_agent_AMG.py --laps 2 --governor   # 안전 거버너 on
================================================================================
"""
import os
import sys
import glob
import re
import time
import json
import pickle
import argparse
import subprocess

import numpy as np
import torch
import carla

# ── 수집 파이프라인(carla_garage) 과 동일한 raceline 로더 재사용 ──────────────
CARLA_GARAGE = '/workspace/plant2/carla_garage'
sys.path.insert(0, '/workspace/plant2/PlanT')
sys.path.insert(0, CARLA_GARAGE)
try:
    import mpc_race_controller_track_AMG as AMG   # load_raceline (import 부작용 없음: __main__ 가드)
    _HAS_AMG = True
except Exception as _e:                            # casadi 등 미존재 시 로컬 로더로 폴백
    print(f"[warn] AMG import 실패 → 로컬 raceline 로더 사용: {_e}")
    _HAS_AMG = False

from lit_module_race import LitHFLM


# ──────────────────────────────────────────────────────────
# 상수 (수집 FROZEN_CONFIG 와 동일)
# ──────────────────────────────────────────────────────────
RACELINE = f'{CARLA_GARAGE}/routes/track01_centerline_mincurv_0814.pkl'   # 2026-08-14 ggv ax20.6/ay17.5 (수집과 동일 → v_ref·route 파리티)
BOUNDARY = f'{CARLA_GARAGE}/routes/track01_boundary_only.pkl'
SPAWN_XY = (-300.5, 73.6)
# SPAWN_XY = (-212.5, -272.7)
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')  # 로그·그림 저장 폴더

WHEELBASE   = 2.6324    # AMG racecar
MAX_STEER   = 1.22      # rad (조향 명령 정규화 분모)
A_MAX_CTRL  = 13.0      # throttle 정규화 (수집 컨트롤러와 동일)
A_MIN_CTRL  = -20.6     # brake 정규화 (before_v2 수집 a_min=-20.6 = 측정 마찰원)
BRAKE_POWER = 1.0       # brake = (|a|/|a_min|)^p  (수집 default 1.0 = 선형)

AY_MAX      = 20.6      # 제약 판정 기준 (m/s²) — δ funnel & 실측 ay 위반 (before_v2)
N_HORIZON   = 20
DT          = 0.1       # 10 Hz (수집/ MPC 와 동일)
SPEED_LIMIT_IDX = 3     # speed_cats[120] = 3
HALF_WIDTH  = 1.0       # 반차폭 (구 단순 트랙이탈 판정용, body_over)
BOX_HW      = 1.0309    # 4-corner box 반폭 (validate_dataset·데이터필터와 동일)
BOX_HL      = 2.2675    # 4-corner box 반장 (yaw시 모서리 횡확장 hl·|sin e2|)
BOX_TOL     = 0.05      # box 이탈 여유(m) — validate_dataset body_tol과 동일
ROUTE_DIST  = 100.0     # route lookahead 거리 (dataset_race와 반드시 일치). before_v2=100
ROUTE_LEN   = 20        # route 포인트 수 (= wps_len)
VREF_SCALE  = 0.96      # nosmooth_refvel096 수집 vref_scale=0.96 파리티 (scalar target_speed)
SMOOTH_VEL  = False     # 수집 SMOOTH=0(raw v_ref) 파리티. True면 a_max=8 backward smoothing (옛 smoothed 데이터용)

# 추론 체크포인트 폴더 — "17" 모델(ggv17/20.6, epoch030 = inference_log_17_final30)
#   checkpoints/(0806_1)은 폐기 대상이라 여기로 되돌림. --checkpoint 로 개별 지정 가능
CKPT_DIR    = 'checkpoints_ggv17_20.6'


# ──────────────────────────────────────────────────────────
# Raceline 진행 추적 (mpc_collect 의 tracker 와 동일 로직)
# ──────────────────────────────────────────────────────────
class RacelineTracker:
    def __init__(self, raceline):
        self.raceline = raceline
        self.n = len(raceline)
        self.last_waypoint_idx = 0
        self.total_traveled = 0
        self.lap_count = 0

    def get_lookahead_waypoints(self, ego_location, current_heading, lookahead=300):
        ego_x, ego_y = ego_location.x, ego_location.y

        search_range = min(100, self.n // 2)
        best_dist = float('inf')
        best_idx = self.last_waypoint_idx
        for i in range(-10, search_range + 1):
            idx = (self.last_waypoint_idx + i) % self.n
            wp = self.raceline[idx]
            d2 = (wp['x'] - ego_x) ** 2 + (wp['y'] - ego_y) ** 2
            if d2 < best_dist:
                best_dist = d2
                best_idx = idx

        # progress (전방 이동만 누적)
        forward_diff = (best_idx - self.last_waypoint_idx) % self.n
        if forward_diff < self.n // 2:
            self.total_traveled += forward_diff
        if self.total_traveled >= self.n:
            self.lap_count += 1
            self.total_traveled -= self.n
        self.last_waypoint_idx = best_idx

        # ego frame 변환
        cos_h, sin_h = np.cos(current_heading), np.sin(current_heading)
        local_wps = []
        for i in range(lookahead):
            idx = (best_idx + i) % self.n
            wp = self.raceline[idx]
            dx, dy = wp['x'] - ego_x, wp['y'] - ego_y
            local_wps.append({
                'x':          cos_h * dx + sin_h * dy,
                'y':         -sin_h * dx + cos_h * dy,
                'curvature':  wp.get('curvature', 0.0),
                'velocity':   wp.get('velocity', 0.0),   # route [x,y,v_ref]용 raceline 목표속도
            })
        return local_wps, best_idx


# ──────────────────────────────────────────────────────────
# 추론 에이전트
# ──────────────────────────────────────────────────────────
class AMGAgent:
    """제약상속 (a, δ) 정책. 모델 → (a, δ) → carla.VehicleControl."""

    def __init__(self, checkpoint_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        print(f"Loading checkpoint: {checkpoint_path}")
        # 체크포인트 실제 구조에 맞춰 로드: state_dict에 frenet_emb 있나 자동감지 → config 정정
        #   (route-only 모델인데 저장 config엔 input_frenet=True로 남은 불일치 방지 = Missing key 에러 해결)
        from omegaconf import OmegaConf
        _ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        _hp = _ckpt['hyper_parameters']
        _cfg = _hp['cfg'] if ('cfg' in _hp) else _hp
        _has_frenet = any('frenet_emb' in k for k in _ckpt['state_dict'])
        try:
            OmegaConf.set_readonly(_cfg, False); OmegaConf.set_struct(_cfg, False)
        except Exception:
            pass
        _cfg.model.training.input_frenet = _has_frenet   # state_dict 기준 강제
        # route_emb in_features == 3 이면 [x,y,v_ref] (route에 목표속도 붙인 모델) → 자동감지
        _route_vref = any(k.endswith('route_emb.weight') and v.ndim == 2 and v.shape[1] == 3
                          for k, v in _ckpt['state_dict'].items())
        _cfg.model.training.input_route_vref = _route_vref
        self.input_route_vref = _route_vref
        print(f"  route input : {'[x,y,v_ref] (v_ref 붙음)' if _route_vref else '[x,y] (geometry만)'}")
        self.input_frenet = _has_frenet
        self.lit = LitHFLM(_cfg)
        self.lit.load_state_dict(_ckpt['state_dict'])
        print(f"  input_frenet: {_has_frenet} (state_dict 자동감지 → config 정정)")
        self.lit.eval()
        self.lit.to(self.device)

        # 역정규화 상수 = 학습에 쓰인 값 그대로 (체크포인트에서 직접 읽음 → 100% 일치)
        self.A_MAX     = float(getattr(self.lit, 'A_MAX', 15.0))
        self.DELTA_MAX = float(getattr(self.lit, 'DELTA_MAX', 0.35))

        # AMG 차량/제어 파라미터
        self.wheelbase   = WHEELBASE
        self.max_steer   = MAX_STEER
        self.a_max_ctrl  = A_MAX_CTRL
        self.a_min_ctrl  = A_MIN_CTRL
        self.brake_power = BRAKE_POWER
        self.target_len  = ROUTE_LEN

        print(f"  Device      : {self.device}")
        print(f"  Params      : {sum(p.numel() for p in self.lit.parameters()):,}")
        print(f"  Denorm      : A_MAX={self.A_MAX}, DELTA_MAX={self.DELTA_MAX}")

    # ---- route: lookahead(ego frame) → 100m 균등샘플 (20,2) ----
    def build_route(self, local_wps):
        pts = np.array([[wp['x'], wp['y']] for wp in local_wps])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        dists = np.concatenate([[0.0], np.cumsum(seg)])
        sample_dists = np.linspace(0.0, min(ROUTE_DIST, dists[-1]), self.target_len)
        route = np.array([
            [np.interp(d, dists, pts[:, 0]), np.interp(d, dists, pts[:, 1])]
            for d in sample_dists
        ], dtype=np.float32)
        if getattr(self, 'input_route_vref', False):     # [x,y]→[x,y,v_ref]: raceline vel을 같은 거리축 interp (학습과 동일)
            vel = np.array([wp.get('velocity', 0.0) for wp in local_wps])
            vref_s = np.interp(sample_dists, dists, vel).astype(np.float32)
            route = np.concatenate([route, vref_s[:, None]], axis=1)   # (20, 3)
        return route   # (20, 2 or 3)

    # ---- 추론: (a, δ) k=0 + horizon ----
    @torch.no_grad()
    def predict(self, speed, route, target_speed, frenet=None):
        batch = {
            'route': torch.tensor(route, dtype=torch.float32).unsqueeze(0).to(self.device),   # (1,20,2)
            'input_ego_speed': torch.tensor([speed], dtype=torch.float32).to(self.device),    # (1,)
            'target_speed':    torch.tensor([target_speed], dtype=torch.float32).to(self.device),
            'speed_limit':     torch.tensor([SPEED_LIMIT_IDX], dtype=torch.long).to(self.device),
        }
        # frenet 모델: [e1,e2] 토큰 추가 (수집 FrenetTransform와 동일 계산 → 입력 파리티)
        if self.input_frenet:
            if frenet is None:
                raise ValueError("frenet 모델인데 predict()에 frenet=(e1,e2) 미전달 — 입력 파리티 깨짐")
            batch['frenet'] = torch.tensor([[float(frenet[0]), float(frenet[1])]],
                                           dtype=torch.float32).to(self.device)   # (1,2)
        # 모델: (None, None, pred_plan, attn); pred_plan=(None,None,None,pred_controls)
        out = self.lit(batch)
        pred_controls = out[2][3]                 # (1, 20, 2) 정규화 raw

        # 역정규화 = 학습 loss 와 정확히 대칭: tanh → ×MAX
        norm = torch.tanh(pred_controls[0])       # (20, 2) ∈ [-1,1]
        a_seq = (norm[:, 0] * self.A_MAX).cpu().numpy()      # (20,) m/s²
        d_seq = (norm[:, 1] * self.DELTA_MAX).cpu().numpy()  # (20,) rad

        # receding horizon: k=0 적용
        return float(a_seq[0]), float(d_seq[0]), a_seq, d_seq

    # ---- (a, δ) → carla.VehicleControl (수집 컨트롤러와 동일 매핑) ----
    def ad_to_control(self, acceleration, delta, speed=None, target_speed=None,
                      governor=False, velocity_scale=1.0):
        control = carla.VehicleControl()

        # (선택) 안전 거버너: 목표속도 초과 시 강제 감속 — 순수 상속 검증 시 off
        if governor and speed is not None and target_speed is not None:
            if speed > target_speed * velocity_scale:
                acceleration = min(acceleration, -4.0)

        d = float(np.clip(delta, -self.max_steer, self.max_steer))
        control.steer = float(d / self.max_steer)

        if acceleration > 0:
            control.throttle = float(np.clip(acceleration / self.a_max_ctrl, 0.0, 1.0))
            control.brake    = 0.0
        else:
            control.throttle = 0.0
            brake_lin = float(np.clip(-acceleration / abs(self.a_min_ctrl), 0.0, 1.0))
            control.brake = float(brake_lin ** self.brake_power)
        return control


# ──────────────────────────────────────────────────────────
# Raceline / Boundary 로드
# ──────────────────────────────────────────────────────────
def _local_load_raceline(filepath, v_max=70.0):
    """AMG import 실패 시 폴백 — pkl 로드 + yaw offset (velocity 는 v_max 캡)."""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    raceline = data['raceline']
    a0, a1 = raceline[0], raceline[1]
    actual_yaw = np.arctan2(a1['y'] - a0['y'], a1['x'] - a0['x'])
    yaw_off = np.arctan2(np.sin(actual_yaw - a0['yaw']), np.cos(actual_yaw - a0['yaw']))
    for wp in raceline:
        wp['yaw'] = np.arctan2(np.sin(wp['yaw'] + yaw_off), np.cos(wp['yaw'] + yaw_off))
        if 'velocity' in wp:
            wp['velocity'] = min(wp['velocity'], v_max)
    return raceline


def load_raceline(filepath, v_max=70.0):
    # 수집(collect_frenet_ggv17_corner)과 100% 동일: corner 컨트롤러 load_raceline + smooth_vel=SMOOTH_VEL.
    # (비-corner AMG.load_raceline은 a_max=8 backward smoothing 강제 → raw 데이터(SMOOTH=0)와 v_ref 불일치)
    try:
        import mpc_race_controller_track_AMG_corner as _AMGc
        raceline, _ = _AMGc.load_raceline(filepath, v_max=v_max, smooth_vel=SMOOTH_VEL)
    except Exception as e:
        print(f"⚠️ corner load_raceline 실패({e}) → 폴백(raw): {e}")
        raceline = _local_load_raceline(filepath, v_max=v_max)
    print(f"Raceline: {len(raceline)} waypoints (smooth_vel={SMOOTH_VEL})")
    return raceline


def load_boundary(filepath):
    """실측 트랙(center + width) — 트랙이탈 판정용 (validate_dataset 와 동일 방식)."""
    bd = pickle.load(open(filepath, 'rb'))
    return {
        'center': np.asarray(bd['center'], dtype=float),
        'wl':     np.asarray(bd['width_left'], dtype=float),
        'wr':     np.asarray(bd['width_right'], dtype=float),
    }


# ──────────────────────────────────────────────────────────
# 제약만족 평가 (논문 Exp1 근거 로깅)
# ──────────────────────────────────────────────────────────
def eval_constraints(px, py, speed, a, delta, ay_meas, bnd):
    """스텝별 제약만족 지표.
    제약이 정의된 양 = KINEMATIC ay(=v²·tanδ/L) = 조향 funnel. 이게 학생이 상속한 제약이라
    1차 판정지표. 실측 ay 는 보조(물리적 여유 + 언더스티어 검증용)."""
    # 1) 속도의존 조향 funnel = kinematic ay 제약 (학생이 상속한 바로 그 제약)
    #    |δ| ≤ atan(ay_max·L/v²)  ⇔  |v²·tanδ/L| ≤ ay_max  (대수적으로 동일)
    v2 = max(speed * speed, 1e-3)
    funnel_lim  = np.arctan(AY_MAX * WHEELBASE / v2)          # rad
    funnel_viol = abs(delta) - funnel_lim                     # >0 = 위반
    ay_kin      = speed * speed * np.tan(delta) / WHEELBASE   # kinematic ay (signed)
    ay_kin_viol = abs(ay_kin) - AY_MAX                        # funnel_viol 과 동치

    # 2) 실측 ay (보조): 물리적 여유 + 언더스티어(ay_kin/ay_meas≈1.3) 검증
    ay_meas_viol = abs(ay_meas) - AY_MAX

    # 3) 트랙 바운더리(실측 center+width): 차체가 더 좁은 벽 넘었나
    cen = bnd['center']
    j = int(np.argmin((cen[:, 0] - px) ** 2 + (cen[:, 1] - py) ** 2))
    dc = float(np.hypot(cen[j, 0] - px, cen[j, 1] - py))
    wmin = min(float(bnd['wl'][j]), float(bnd['wr'][j]))
    body_over = dc + HALF_WIDTH - wmin                        # >0 = 차체 이탈
    clearance = -body_over                                    # 여유(+)

    return {
        'funnel_lim': float(funnel_lim), 'funnel_viol': float(funnel_viol),
        'ay_kin': float(ay_kin), 'ay_kin_viol': float(ay_kin_viol),
        'ay_meas': float(ay_meas), 'ay_meas_viol': float(ay_meas_viol),
        'body_over': float(body_over), 'clearance': float(clearance),
    }


# ──────────────────────────────────────────────────────────
# 체크포인트 자동 선택 (val_loss 최소)
# ──────────────────────────────────────────────────────────
def find_best_checkpoint(ckpt_dir='checkpoints'):
    cks = [c for c in glob.glob(os.path.join(ckpt_dir, '*.ckpt'))
           if 'last' not in os.path.basename(c)]
    if not cks:
        raise FileNotFoundError(f"{ckpt_dir} 에 .ckpt 없음")
    def val(c):
        m = re.search(r'val_loss_all=(\d+\.\d+)', c)
        return float(m.group(1)) if m else 1e9
    best = min(cks, key=val)
    print(f"[auto] best checkpoint: {os.path.basename(best)}")
    return best


# ──────────────────────────────────────────────────────────
# 메인 폐루프 주행
# ──────────────────────────────────────────────────────────
def run_racetrack(checkpoint_path, raceline_path=RACELINE, boundary_path=BOUNDARY,
                  town='Track01', port=3000, max_laps=1, max_steps=20000,
                  governor=False, realtime=True, log_out=None, plot=True):

    # ── CARLA 연결 ──
    client = carla.Client('localhost', port)
    client.set_timeout(20.0)
    try:
        world = client.load_world(town)
    except RuntimeError:
        world = client.get_world()
        print(f"Using existing world: {world.get_map().name}")

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT       # 0.1s = 10 Hz (수집/ MPC 와 동일)
    world.apply_settings(settings)

    # 잔류 vehicle actor 정리 (이전 크래시로 남은 차량 제거)
    for actor in world.get_actors().filter('vehicle.*'):
        actor.destroy()
    world.tick()

    # ── 리소스 로드 ──
    raceline = load_raceline(raceline_path)
    bnd      = load_boundary(boundary_path)
    agent    = AMGAgent(checkpoint_path)

    # FrenetTransform(e1,e2 파리티) + compute_dlr(d_left,d_right): 4-corner box 이탈판정 = 데이터 필터와 동일 소스
    from frenet_mpc_corner import FrenetTransform
    from boundary_dist import compute_dlr
    frenet_tf = FrenetTransform(raceline)
    dL_arr, dR_arr = compute_dlr(raceline, boundary_path)
    if agent.input_frenet:
        print("  [frenet] FrenetTransform로 e1,e2 계산해 모델에 피딩 (수집과 동일)")
    print("  [box] compute_dlr 로드 — 폐루프 4-corner box 이탈판정 (validate_dataset와 동일)")

    # lookahead 포인트 수: 100m 커버되도록 raceline 간격에서 산출
    rxy = np.array([[w['x'], w['y']] for w in raceline])
    spacing = float(np.median(np.linalg.norm(np.diff(rxy, axis=0), axis=1)))
    lookahead_pts = int(np.ceil((ROUTE_DIST + 15.0) / max(spacing, 1e-3)))
    print(f"Raceline spacing ~{spacing:.2f}m → lookahead {lookahead_pts} pts")

    # ── 차량 스폰 (수집과 동일: SPAWN_XY 최근접 raceline waypoint) ──
    bp_lib = world.get_blueprint_library()
    vehicle_bp = bp_lib.filter('vehicle.amg_racecar.amg_racecar')[0]
    if vehicle_bp.has_attribute('role_name'):
        vehicle_bp.set_attribute('role_name', 'hero')

    base_idx = int(np.argmin(np.hypot(rxy[:, 0] - SPAWN_XY[0], rxy[:, 1] - SPAWN_XY[1])))
    bw = raceline[base_idx]
    vehicle = None
    for z in [0.3, 0.6, 1.0, 1.5, 2.0]:
        tf = carla.Transform(
            carla.Location(x=float(bw['x']), y=float(bw['y']), z=z),
            carla.Rotation(yaw=float(np.rad2deg(bw['yaw']))),
        )
        vehicle = world.try_spawn_actor(vehicle_bp, tf)
        if vehicle is not None:
            print(f"Vehicle spawned at raceline[{base_idx}] z={z}")
            break
    if vehicle is None:
        raise RuntimeError("차량 스폰 실패")

    # 착지 대기 (제어 없이 gravity settle)
    for _ in range(15):
        world.tick()

    # tracker prime (수집 lap-count fix 와 동일 — 착지 후 최근접으로 재설정)
    tracker = RacelineTracker(raceline)
    sp = vehicle.get_transform().location
    tracker.last_waypoint_idx = int(np.argmin(np.hypot(rxy[:, 0] - sp.x, rxy[:, 1] - sp.y)))
    tracker.total_traveled = 0
    tracker.lap_count = 0
    print(f"Tracker init: waypoint {tracker.last_waypoint_idx}  (settle z={sp.z:.2f})")

    spectator = world.get_spectator()

    # ── 로깅 버퍼 ──
    log = []
    n_funnel_viol = n_ay_viol = n_body_exit = n_box_exit = 0
    max_body_over = max_box_over = -1e9
    max_ay_kin = 0.0
    max_ay_meas = 0.0
    vtrack_err = []          # |v - v_ref| (reference velocity 추종 품질)
    infer_ms_list = []       # 스텝별 추론 연산량 (모델 forward, ms)
    lap_times = []           # 랩별 소요시간 (s)
    prev_lap = 0
    last_lap_step = 0
    step = 0
    last_wall = time.time()

    print(f"\n=== 제약상속 정책 추론 시작 (최대 {max_laps} lap, governor={governor}) ===\n")
    try:
        while step < max_steps and tracker.lap_count < max_laps:
            # 실시간 페이싱 (수집 주행과 동일 체감)
            if realtime:
                dt_wall = time.time() - last_wall
                if dt_wall < DT:
                    time.sleep(DT - dt_wall)
                last_wall = time.time()

            world.tick()

            tf  = vehicle.get_transform()
            vel = vehicle.get_velocity()
            acc = vehicle.get_acceleration()                 # m/s² (world)
            px, py = tf.location.x, tf.location.y
            speed = float(np.linalg.norm([vel.x, vel.y, vel.z]))
            heading = np.deg2rad(tf.rotation.yaw)
            ay_meas = float(-np.sin(heading)*acc.x + np.cos(heading)*acc.y)  # body 횡 (physical)

            # ── 모델 추론 (10 Hz, 매 스텝) ──
            lookahead_wps, route_idx = tracker.get_lookahead_waypoints(
                tf.location, heading, lookahead=lookahead_pts)
            # 랩 경계 감지 → 랩타임
            if tracker.lap_count > prev_lap:
                lap_times.append((step - last_lap_step) * DT)
                last_lap_step = step
                prev_lap = tracker.lap_count
            route = agent.build_route(lookahead_wps)
            rw = raceline[route_idx]
            target_speed = float(rw.get('velocity', 30.0)) * VREF_SCALE   # 학습 파리티: 0.95×v_ref

            # FrenetTransform: e1,e2 (수집 파리티) → frenet 입력 + 4-corner box 이탈판정 공용
            fren, aidx = frenet_tf.transform(px, py, heading, speed)
            e1_f, e2_f = float(fren[1]), float(fren[2])
            fren_in = (e1_f, e2_f) if agent.input_frenet else None
            # 4-corner box: over = max((e1+ext)-dR, (-e1+ext)-dL),  ext = hl·|sin e2| + hw·|cos e2|
            # ⚠️ e1(+왼쪽) 부호가 compute_dlr d_left/d_right 측과 반대 → dL/dR swap (ground-truth 벽거리로 검증)
            _ext = BOX_HL * abs(np.sin(e2_f)) + BOX_HW * abs(np.cos(e2_f))
            box_over = float(max((e1_f + _ext) - dR_arr[aidx], (-e1_f + _ext) - dL_arr[aidx]))

            # 추론 연산량 측정 (모델 forward)
            t_inf = time.perf_counter()
            a_cmd, d_cmd, a_seq, d_seq = agent.predict(speed, route, target_speed, frenet=fren_in)
            infer_ms = (time.perf_counter() - t_inf) * 1000.0
            infer_ms_list.append(infer_ms)

            control = agent.ad_to_control(a_cmd, d_cmd, speed=speed,
                                          target_speed=target_speed, governor=governor)
            vehicle.apply_control(control)

            # ── 제약만족 평가 (kinematic ay = funnel 이 1차 지표) ──
            c = eval_constraints(px, py, speed, a_cmd, d_cmd, ay_meas, bnd)
            if c['funnel_viol']  > 0: n_funnel_viol += 1
            if c['ay_meas_viol'] > 0: n_ay_viol     += 1
            if c['body_over']    > 0: n_body_exit   += 1
            if box_over > BOX_TOL:    n_box_exit    += 1
            max_body_over = max(max_body_over, c['body_over'])
            max_box_over  = max(max_box_over, box_over)
            max_ay_kin    = max(max_ay_kin, abs(c['ay_kin']))
            max_ay_meas   = max(max_ay_meas, abs(c['ay_meas']))
            vtrack_err.append(abs(speed - target_speed))

            # signed e1 (raceline 편차 +left/-right) + s (arc length) — plot_paper_eval 호환
            ref_yaw = float(rw['yaw'])
            e1 = float(-np.sin(ref_yaw)*(px-rw['x']) + np.cos(ref_yaw)*(py-rw['y']))

            log.append({
                'step': step, 'sim_time_s': step * DT,
                'x': px, 'y': py, 'ref_x': float(rw['x']), 'ref_y': float(rw['y']),
                's': float(rw.get('s', 0.0)), 'e1': e1,
                'speed': speed, 'speed_kmh': speed * 3.6,
                'target_speed': target_speed, 'ref_vel_kmh': target_speed * 3.6,
                'a': a_cmd, 'a_cmd': a_cmd,
                'delta': d_cmd, 'delta_deg': float(np.rad2deg(d_cmd)),
                'throttle': control.throttle, 'brake': control.brake, 'steer': control.steer,
                'funnel_lim': c['funnel_lim'], 'funnel_viol': c['funnel_viol'],
                'ay_kin': c['ay_kin'], 'ay_ms2': c['ay_meas'], 'ay_max': AY_MAX,
                'body_over': c['body_over'], 'clearance': c['clearance'],
                'e2': e2_f, 'e1_frenet': e1_f, 'box_over': box_over,
                'd_left': float(dL_arr[aidx]), 'd_right': float(dR_arr[aidx]),
                'infer_ms': infer_ms,
                'lap': tracker.lap_count, 'route_idx': route_idx,
            })

            # ── spectator 추종 (3인칭 후방) — z는 차량 z 기준 상대(고저차 추종) ──
            spectator.set_transform(carla.Transform(
                carla.Location(x=px - 8*np.cos(heading), y=py - 8*np.sin(heading),
                               z=tf.location.z + 5),
                carla.Rotation(pitch=-15, yaw=tf.rotation.yaw)))

            if step % 50 == 0:
                print(f"[{step:5d}] lap {tracker.lap_count} | v {speed:5.1f} "
                      f"(tgt {target_speed:5.1f}) | a {a_cmd:+6.2f} δ {np.rad2deg(d_cmd):+6.2f}° "
                      f"| funnel_lim {np.rad2deg(c['funnel_lim']):5.1f}° "
                      f"{'⚠VIOL' if c['funnel_viol']>0 else 'ok'} "
                      f"| clr {c['clearance']:+5.2f}m {'⚠OUT' if c['body_over']>0 else ''}")
            step += 1

    except KeyboardInterrupt:
        print("\n[중단] 사용자 종료")
    finally:
        # ── 요약 (논문 Exp1 근거) ──
        n = max(len(log), 1)
        vte = np.array(vtrack_err) if vtrack_err else np.array([0.0])
        vmean    = float(np.mean([r['speed'] for r in log])) if log else 0.0
        vrefmean = float(np.mean([r['target_speed'] for r in log])) if log else 0.0
        print("\n" + "=" * 66)
        print("추론 종료 요약")
        print("=" * 66)
        print("[완주]")
        print(f"  lap {tracker.lap_count}/{max_laps} | {len(log)} step ({len(log)*DT:.1f}s)")
        print("[제약 상속 — kinematic ay(=funnel)가 1차 지표]")
        print(f"  kinematic ay 위반 : {n_funnel_viol}/{n} ({100*n_funnel_viol/n:.2f}%)  max={max_ay_kin:.1f} (기준 {AY_MAX})")
        print(f"  차체 트랙이탈(단순): {n_body_exit}/{n} ({100*n_body_exit/n:.2f}%)  min_clr={-max_body_over:+.2f}m")
        print(f"  ★4-corner box이탈 : {n_box_exit}/{n} ({100*n_box_exit/n:.2f}%)  max_over={max_box_over:+.3f}m  (데이터필터와 동일)")
        print(f"  (보조) 실측 ay    : {n_ay_viol}/{n} ({100*n_ay_viol/n:.2f}%)  max={max_ay_meas:.1f}  ← 언더스티어로 kinematic보다 낮음")
        print("[모방 품질 — reference velocity 추종]")
        print(f"  |v - v_ref| 평균 {vte.mean():.2f} m/s (max {vte.max():.1f})")
        print(f"  평균 v {vmean:.1f} vs v_ref {vrefmean:.1f} m/s (추종률 {vmean/max(vrefmean,1e-6)*100:.0f}%)")
        print("[랩타임]")
        if lap_times:
            laps_str = ", ".join(f"lap{i+1} {t:.1f}s" for i, t in enumerate(lap_times))
            print(f"  {laps_str}  (평균 {np.mean(lap_times):.1f}s)")
        else:
            print(f"  미완주 — 주행시간 {len(log)*DT:.1f}s ({tracker.total_traveled}/{tracker.n} wp)")
        print("[연산량 — 정책 추론 (NMPC solver 대비 핵심 비교)]")
        if infer_ms_list:
            im = np.array(infer_ms_list)
            miss = int(np.sum(im > DT*1000))
            print(f"  forward: 평균 {im.mean():.2f} ms/step  max {im.max():.2f}  p95 {np.percentile(im,95):.2f}  "
                  f"(마감 {DT*1000:.0f}ms 초과 {miss}/{len(im)})")
        print("=" * 66)

        if log_out:
            if not os.path.dirname(log_out):            # 순수 파일명이면 results/ 아래로
                log_out = os.path.join(RESULTS_DIR, log_out)
            os.makedirs(os.path.dirname(log_out), exist_ok=True)
            with open(log_out, 'w') as f:
                json.dump(log, f)                       # plain list → plot_paper_eval.py 호환
            print(f"로그 저장: {log_out}")

            if plot:                                    # 같은 폴더에 논문 그림 자동 생성
                png = os.path.join(os.path.dirname(log_out),
                                   os.path.splitext(os.path.basename(log_out))[0] + '.png')
                cmd = [sys.executable, 'plot_paper_eval.py', '--log', log_out, '--out', png]
                try:
                    subprocess.run(cmd, cwd=CARLA_GARAGE, check=True,
                                   env={**os.environ, 'MPLBACKEND': 'Agg'})
                    print(f"그림 저장: {png}  (+ {os.path.splitext(png)[0]}_bev.png)")
                except Exception as e:
                    print(f"[warn] 자동 plot 실패({e}) — 수동:\n"
                          f"  cd {CARLA_GARAGE} && python plot_paper_eval.py --log {log_out} --out {png}")

        try:
            vehicle.destroy()
        except Exception:
            pass
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        print("Simulation ended")


# ──────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="제약상속 (a,δ) 정책 폐루프 추론")
    ap.add_argument('--checkpoint', default=None, help='.ckpt 경로 (미지정 시 best 자동선택)')
    ap.add_argument('--town', default='Track01')
    ap.add_argument('--port', type=int, default=3000)
    ap.add_argument('--laps', type=int, default=1)
    ap.add_argument('--max_steps', type=int, default=20000)
    ap.add_argument('--governor', action='store_true', help='목표속도 초과 시 강제감속(안전). 순수 상속검증은 off')
    ap.add_argument('--fast', action='store_true', help='실시간 페이싱 해제(빠르게)')
    ap.add_argument('--log_out', default='inference_log.json',
                    help='결과 파일명 (경로 없으면 results/ 아래 저장)')
    ap.add_argument('--no_plot', action='store_true', help='주행 후 자동 plot 생략')
    args = ap.parse_args()

    ckpt = args.checkpoint or find_best_checkpoint(CKPT_DIR)
    run_racetrack(
        checkpoint_path=ckpt, town=args.town, port=args.port,
        max_laps=args.laps, max_steps=args.max_steps,
        governor=args.governor, realtime=not args.fast, log_out=args.log_out,
        plot=not args.no_plot,
    )


if __name__ == '__main__':
    main()
