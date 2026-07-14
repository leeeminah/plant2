#!/usr/bin/env python
"""
[4/4] offset-후보 [A] 추론 — 학습한 offset-head + frozen h0cross inter follower.
  기존 코드 안 건드림 (CFKISTAgent 서브클래스 + run_racetrack_cf 패치 재사용).

흐름 (predict 가로채기):
  1. 정면 NPC 있으면 → nominal scene으로 offset-head 실행 → offset class {-3..+3}m 선택
  2. nominal route를 그 offset만큼 normal 따라 shift (GT와 동일한 normal = 부호 일치)
  3. shifted route를 frozen follower(super().predict, mode=inter)에 입력 → control
  → 회피 '결정'은 학습(offset-head), '실행'은 frozen follower. 둘 다 학습, 룰 아님.

사용:
  python racetrack_agent_offset_learned.py --ckpt <h0cross.ckpt> \
      --head checkpoints/offset_head.pt --viz
  (--ckpt = follower=offset-head precompute에 쓴 그 backbone과 동일해야 feature 일치)
"""
import argparse
import numpy as np
import torch

import racetrack_agent_cf as A
from offset_head_lib import (OffsetHead, encode_scene, class_to_offset,
                             shift_route_np, OFFSET_CLASSES)


class OffsetLearnedAgent(A.CFKISTAgent):
    RANGE = 45.0     # 이 거리 안 정면 NPC면 offset-head 발동
    LAT = 6.0
    _head = None     # 클래스 변수로 주입

    def _has_frontal(self, boxes):
        return any(len(b) >= 3 and b[0] == 1.0 and 0.0 < b[1] < self.RANGE
                   and abs(b[2]) < self.LAT for b in boxes)

    @torch.no_grad()
    def _decide_offset(self, speed, route, target_speed, boxes):
        """nominal scene → offset-head → offset(m). predict의 batch 구성과 동일."""
        batch = {
            'route': torch.tensor(route, dtype=torch.float32).unsqueeze(0).to(self.device),
            'input_ego_speed': torch.tensor([speed], dtype=torch.float32).to(self.device),
        }
        if target_speed is not None:
            batch['target_speed'] = torch.tensor([target_speed], dtype=torch.float32).to(self.device)
        x_objs_list = [[0.0] * 7] + boxes
        n = len(boxes)
        idxs = torch.zeros((1, n), dtype=torch.int32)
        idxs[0, :n] = torch.arange(1, n + 1, dtype=torch.int32)
        batch['x_objs'] = torch.tensor(x_objs_list, dtype=torch.float32).to(self.device)
        batch['idxs'] = idxs.to(self.device)

        feat = encode_scene(self.lit.model, batch)        # frozen encoder (follower와 동일)
        logits = self._head(feat)                         # (1, 7)
        cls = logits.argmax(1)
        off_m = class_to_offset(cls).item()
        self._last_off = off_m
        self._last_logits = logits[0].softmax(-1).cpu().numpy()
        return off_m

    def predict(self, speed, route, cur_x=None, cur_y=None, cur_theta=None,
                target_speed=None, boxes=None):
        route = np.array(route, dtype=np.float32).copy()
        self._last_off = 0.0
        if boxes and self._head is not None and self._has_frontal(boxes):
            off_m = self._decide_offset(speed, route, target_speed, boxes)
            if abs(off_m) > 1e-3:
                route = shift_route_np(route, off_m, ramp=True)
            # offset-head 결정 로그
            probs = " ".join(f"{OFFSET_CLASSES[i]:+.0f}:{p:.2f}"
                             for i, p in enumerate(self._last_logits))
            print(f"  ↳ [offset-head] 선택 offset={off_m:+.0f}m | NPC x={boxes[0][1]:.0f} "
                  f"y={boxes[0][2]:+.1f} | probs[{probs}]")
        return super().predict(speed, route, cur_x=cur_x, cur_y=cur_y, cur_theta=cur_theta,
                               target_speed=target_speed, boxes=boxes)


A.CFKISTAgent = OffsetLearnedAgent   # ★ run_racetrack_cf가 이걸 인스턴스화


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='frozen follower = h0cross (precompute와 동일)')
    ap.add_argument('--head', required=True, help='학습한 offset-head .pt')
    ap.add_argument('--viz', action='store_true')
    args = ap.parse_args()

    hd = torch.load(args.head, map_location='cuda')
    head = OffsetHead(hd['feat_dim']).cuda().eval()
    head.load_state_dict(hd['state_dict'])
    OffsetLearnedAgent._head = head
    print(f"\n[OFFSET-LEARNED] offset-head 로드 (val balanced-acc={hd.get('best_bal_acc', 0):.3f}) "
          f"+ frozen h0cross inter follower\n")

    A.run_racetrack_cf(
        checkpoint_path=args.ckpt,
        raceline_path='/workspace/plant2/carla_garage/routes/track01_centerline_mincurv8.pkl',
        town='Track01',
        max_laps=1,
        mode='inter',          # ★ follower는 inter(Phase-1)만 — final Phase-2 안 씀 (사용자 결정)
        viz=args.viz,
    )
