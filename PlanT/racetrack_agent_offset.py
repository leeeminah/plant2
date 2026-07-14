#!/usr/bin/env python
"""
offset-후보 [A] 의 ★핵심 가정 검증★ — 기존 코드 안 건드리고 새 파일.

가정: "route follower(학습된 모델)는 주어진 route를 따라간다"
  → route 입력을 NPC 반대쪽으로 평행이동(offset)하면 → 모델이 그 offset route를 따라가
    → 차가 옆으로 비껴 NPC를 피한다?

  이게 되면 = "offset을 작은 δ가 아니라 route 결정으로 주면 회피가 실행된다" 입증
            → 그 다음 'offset 결정'만 학습 head로 만들면 full offset-후보 완성
  안 되면 = route follower가 offset route를 안 따라감 → 접근 재고

동작: CFKISTAgent.predict를 가로채 route를 offset → 나머지(주행/NPC/viz)는 기존 그대로.
사용: python racetrack_agent_offset.py --ckpt <ckpt> --mode inter --offset 3.0 --viz
"""
import argparse
import numpy as np

import racetrack_agent_cf as A   # 기존 agent (수정 안 함)


class OffsetAgent(A.CFKISTAgent):
    """predict 시 route를 NPC 반대쪽으로 평행이동 (offset route follow 검증)."""
    OFFSET_M = 3.0      # 옆으로 밀 양 (m)
    RANGE    = 45.0     # 이 거리 안 정면 NPC면 offset 발동
    LAT      = 5.0      # NPC 횡 밴드

    def predict(self, speed, route, cur_x=None, cur_y=None, cur_theta=None,
                target_speed=None, boxes=None):
        route = np.array(route, dtype=np.float32).copy()
        if boxes:
            front = [b for b in boxes if len(b) >= 3 and 0.0 < b[1] < self.RANGE and abs(b[2]) < self.LAT]
            if front:
                npc  = min(front, key=lambda b: b[1])          # 가장 가까운 정면 NPC
                side = -1.0 if npc[2] >= 0.0 else 1.0           # NPC 좌(+y)면 우(-y)로 피함
                # route를 옆으로 평행이동 (ego frame: [:,1]=좌+). 앞으로 갈수록 점진 ramp.
                ramp = np.linspace(0.0, self.OFFSET_M, len(route))
                route[:, 1] += side * ramp
        return super().predict(speed, route, cur_x=cur_x, cur_y=cur_y, cur_theta=cur_theta,
                               target_speed=target_speed, boxes=boxes)


A.CFKISTAgent = OffsetAgent   # ★ run_racetrack_cf 가 이걸 인스턴스화하도록 패치


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--mode', default='inter', choices=['final', 'inter', 'hard'])
    ap.add_argument('--offset', type=float, default=3.0, help='route를 옆으로 밀 양 (m)')
    ap.add_argument('--viz', action='store_true')
    args = ap.parse_args()

    OffsetAgent.OFFSET_M = args.offset
    print(f"\n[OFFSET-TEST] route를 NPC 반대로 {args.offset}m 평행이동 → 모델이 따라가 회피하나 검증\n")

    A.run_racetrack_cf(
        checkpoint_path=args.ckpt,
        raceline_path='/workspace/plant2/carla_garage/routes/track01_centerline_mincurv8.pkl',
        town='Track01',
        max_laps=1,
        mode=args.mode,
        viz=args.viz,
    )
