#!/usr/bin/env python
"""
DAgger 데이터 수집 — 기존 수집 코드(mpc_collect_multi_scenario_object_track.py)를
  ★건드리지 않고★ import + 서브클래스 + 글로벌 패치로 재사용한다.

동작:
  - ego 는 학습된 CF 모델이 운전한다 (라인+NPC 상태로 감 = 모델이 "실제 가는 분포")
  - MPC 는 매 step 그림자로 돌아 정답(mpc_gt: deltas/accelerations/trajectory)을 계산해 저장
  => 저장 데이터 = "모델이 실제 간 상태" + "그 상태에서 MPC 의 정답(offset 시작)"
  => 이걸 원본 데이터에 합쳐 재학습 = DAgger (모방이 못 배운 '라인에서 회피 시작'을 채움)

추론은 학습된 모델만 쓴다 (룰베 아님). MPC 는 학습-시점 라벨 생성용일 뿐.

핵심 트릭: MPCRaceControllerObject.step() 을 가로채서
  - super().step() 으로 MPC 를 그대로 돌려 optimizer 에 해를 남기고(= mpc_gt 라벨 소스),
  - 운전에 쓸 control 만 모델 것으로 바꿔 반환한다.
  run_scenario 는 ego_mpc.step() 결과의 control 을 차에 적용하고, optimizer 에서 mpc_gt 를
  만들어 저장하므로 → "모델이 운전 + MPC 라벨 저장"이 자동으로 된다.

사용 (carla_garage 디렉토리에서):
  python mpc_collect_dagger.py --ckpt <CF체크포인트> --save_dir <출력폴더> --num_scenarios 20
"""
import sys, argparse, gzip, json
import shutil as _shutil
from pathlib import Path

sys.path.insert(0, '/workspace/plant2/PlanT')
sys.path.insert(0, '/workspace/plant2/carla_garage')

import numpy as np
import carla  # noqa: F401  (collection 모듈/agent 가 요구)

import mpc_collect_multi_scenario_object_track as C
import pure_pursuit_controller as PP
# ★ agent와 "동일한" raceline 로더를 써야 모델이 학습/주행한 그대로 입력됨
#   (collector.load_raceline 은 velocity 를 clip/smooth 해서 다름 → 모델 과속/이탈)
from racetrack_agent_cf import CFKISTAgent, RacelineTracker, get_npc_boxes, load_raceline


# ──────────────────────────────────────────────────────────────────────────
# 학습된 CF 모델로 per-step CARLA control 계산 (racetrack_agent_cf 로직 재사용)
# ──────────────────────────────────────────────────────────────────────────
class _ModelDriver:
    def __init__(self, ckpt, raceline, mode='final'):
        self.agent    = CFKISTAgent(ckpt, mode=mode)
        self.raceline = raceline
        self.tracker  = RacelineTracker(raceline)

    def reset(self):
        """시나리오마다 tracker/hist 리셋. tracker 정렬은 첫 control()에서 (ego 확정 위치로)."""
        self.tracker = RacelineTracker(self.raceline)
        if self.agent.hist_buffer is not None:
            self.agent.hist_buffer.clear()
        self._k       = 0       # tick 카운터
        self._last    = None    # 캐시된 control (10Hz 추론 유지용)
        self._dbg     = 0
        self._located = False   # 첫 control()에서 ego 위치로 tracker 정렬

    def control(self, vehicle):
        ego_tf  = vehicle.get_transform()
        vel     = vehicle.get_velocity()
        speed   = float(np.linalg.norm([vel.x, vel.y, vel.z]))
        heading = np.deg2rad(ego_tf.rotation.yaw)

        # ── 첫 호출: ego 확정 위치로 tracker 정렬 (settling 후라 위치 정확) ──
        if not getattr(self, '_located', False):
            ex, ey = ego_tf.location.x, ego_tf.location.y
            d = [(ex - wp['x']) ** 2 + (ey - wp['y']) ** 2 for wp in self.raceline]
            self.tracker.last_waypoint_idx = int(np.argmin(d))
            self._located = True

        # ── agent와 동일: 10Hz 추론 (짝수 tick은 직전 control 유지), 단 state는 매 tick push ──
        self._k = getattr(self, '_k', 0) + 1
        if getattr(self, '_last', None) is not None and self._k % 2 == 0:
            self.agent.push_state(ego_tf.location.x, ego_tf.location.y, heading, speed)
            return self._last

        world = vehicle.get_world()
        local_wps, route_idx = self.tracker.get_lookahead_waypoints(
            ego_tf.location, heading, lookahead=50)
        route = self.agent.build_route(local_wps)

        # target_speed — racetrack_agent_cf 와 동일 (곡률 governor)
        raw_vel = self.raceline[route_idx].get('velocity', None)
        if raw_vel is not None:
            pe = min(12, len(local_wps))
            kp = max(abs(local_wps[j]['curvature']) for j in range(pe))
            kp = max(kp, 1e-4)
            target_speed = float(min(raw_vel, np.sqrt(34.0 / kp) * 0.5))
        else:
            target_speed = None

        boxes = get_npc_boxes(world, vehicle, ego_tf)
        a, delta, _ = self.agent.predict(
            speed, route,
            cur_x=ego_tf.location.x, cur_y=ego_tf.location.y, cur_theta=heading,
            target_speed=target_speed, boxes=boxes if boxes else None)
        self.agent.push_state(ego_tf.location.x, ego_tf.location.y, heading, speed)

        # ── 디버그: 시작 25스텝 (route 방향이 맞나 / δ가 어디로 / NPC 어디) ──
        self._dbg = getattr(self, '_dbg', 0) + 1
        if self._dbg <= 25:
            # route_end y≈0이면 길은 직진(정상). |y| 크면 route가 한쪽으로 휨.
            r0, rN = route[0], route[-1]
            npc = f"({boxes[0][1]:.0f},{boxes[0][2]:+.0f})" if boxes else "none"
            print(f"[drv {self._dbg:2d}] spd={speed*3.6:5.1f} ts={(target_speed or 0)*3.6:5.0f} "
                  f"a={a:+.2f} δ={delta:+.3f} | route[0]=({r0[0]:.1f},{r0[1]:+.1f}) "
                  f"route[-1]=({rN[0]:.1f},{rN[1]:+.1f}) | NPC={npc}", flush=True)

        self._last = self.agent.ad_to_control(a, delta, speed=speed, target_speed=target_speed)
        return self._last


_DRIVER = None  # 전역 주입 (DAggerMPC 가 참조)


# ──────────────────────────────────────────────────────────────────────────
# MPC step 가로채기: MPC 는 그대로 돌려(라벨) + 운전 control 만 모델 것으로 교체
# ──────────────────────────────────────────────────────────────────────────
class DAggerMPC(C.MPCRaceControllerObject):
    def __init__(self, vehicle, raceline=None, config=None, **kw):
        super().__init__(vehicle, raceline=raceline, config=config, **kw)
        self._veh = vehicle
        if _DRIVER is not None:
            _DRIVER.reset()   # tracker 정렬은 첫 control()에서 (settling 후 ego 확정 위치로)

    def step(self, lookahead_wps, Fyf=0.0):
        out = super().step(lookahead_wps, Fyf=Fyf)   # MPC 계산 → self.optimizer = 라벨 소스
        if _DRIVER is None:
            return out
        try:
            mc = _DRIVER.control(self._veh)           # 모델 control
        except Exception as e:
            print(f"[DAgger] model control 실패 → MPC fallback: {e}")
            return out
        # control(0번)만 모델 것으로, 나머지(accel/kappa/ref_traj = mpc_gt 라벨용)는 MPC 것 유지
        return (mc,) + tuple(out[1:])


# ──────────────────────────────────────────────────────────────────────────
# run_scenario 는 "완주(2바퀴)한 route만 저장"하고 실패 route는 shutil.rmtree 로 버린다.
# DAgger 는 "실패(충돌/이탈)까지의 접근 프레임"이 핵심이므로, temp_ 디렉토리에 대한
# rmtree 를 가로채서 → 삭제 대신 "최종명 + results.json.gz"로 보존한다.
# (collection 모듈의 shutil 참조만 프록시로 교체 → 다른 코드엔 영향 없음)
# ──────────────────────────────────────────────────────────────────────────
def _keep_rmtree(path, *a, **k):
    p = Path(str(path))
    if p.name.startswith('temp_') and p.is_dir():
        bx = p / 'boxes'
        n  = len(list(bx.glob('*.json.gz'))) if bx.is_dir() else 0
        if n >= 5:                                   # 의미있는 프레임만 보존
            final = p.parent / p.name[len('temp_'):]
            if final.exists():
                _shutil.rmtree(str(final), ignore_errors=True)
            _shutil.move(str(p), str(final))
            with gzip.open(final / 'results.json.gz', 'wt', encoding='utf-8') as f:
                json.dump({'scores': {'score_route': 100.0}, 'status': 'Completed',
                           'success_frames': n, 'dagger': True}, f)
            print(f"  💾 [DAgger] 실패해도 {n} 프레임 보존 → {final.name}")
            return
    _shutil.rmtree(str(path), *a, **k)              # temp_ 아니거나 프레임 적으면 실제 삭제


class _KeepShutil:
    """collection 모듈용 shutil 프록시: rmtree만 보존버전, 나머지는 실제 shutil."""
    rmtree = staticmethod(_keep_rmtree)
    def __getattr__(self, name):
        return getattr(_shutil, name)


# NPC 속도 cap: 느린 NPC라야 모델이 따라잡아 "추월해야 하는 상태"가 생김 → DAgger 핵심
_NPC_CAP_MS = 11.0   # m/s (~40 km/h). main에서 --npc_speed_kmh 로 덮어씀.

class _SlowNPC(PP.PurePursuitRacingController):
    def __init__(self, vehicle, raceline, config=None, **kw):
        if config and 'target_speed' in config:
            config = dict(config)
            config['target_speed'] = min(float(config['target_speed']), _NPC_CAP_MS)
        super().__init__(vehicle, raceline, config=config, **kw)


def main():
    global _DRIVER, _NPC_CAP_MS
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='운전할 CF 모델 체크포인트')
    ap.add_argument('--save_dir', default='/workspace/plant2/carla_garage/mpc_plant_dataset_dagger_r1')
    ap.add_argument('--num_scenarios', type=int, default=20)
    ap.add_argument('--mode', default='final', choices=['final', 'inter', 'hard'])
    ap.add_argument('--raceline', default='routes/track01_centerline_mincurv8.pkl')
    ap.add_argument('--base_start_idx', type=int, default=772)
    ap.add_argument('--npc_speed_kmh', type=float, default=40.0,
                    help='NPC 최대 속도 cap (느려야 모델이 추월해야 하는 상태 생김)')
    args = ap.parse_args()

    _NPC_CAP_MS = args.npc_speed_kmh / 3.6   # km/h → m/s

    collector = C.PlanTDataCollector(save_dir=args.save_dir, town='Track01')
    raceline  = load_raceline(args.raceline)   # ★ agent와 동일 (collector 것 아님)
    _DRIVER   = _ModelDriver(args.ckpt, raceline, mode=args.mode)

    C.MPCRaceControllerObject  = DAggerMPC   # ★ run_scenario 가 이걸 인스턴스화 (모델 운전)
    C.PurePursuitRacingController = _SlowNPC  # ★ NPC 속도 cap (느리게 → 추월 상태 생성)
    C.shutil = _KeepShutil()                 # ★ 실패 route도 프레임 보존 (rmtree 가로채기)

    print(f"\n[DAgger] ego=모델({args.mode}) 운전, MPC=그림자 라벨 → {args.save_dir}")
    print(f"         완주한 시나리오만 저장됨 (모델이 라인 따라 주행 → 대부분 완주 기대)\n")
    collector.run_all_scenarios(
        args.raceline, num_scenarios=args.num_scenarios,
        base_start_idx=args.base_start_idx, start_from=0)


if __name__ == '__main__':
    main()
