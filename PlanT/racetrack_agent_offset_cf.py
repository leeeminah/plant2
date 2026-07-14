#!/usr/bin/env python
"""
[B-CE] 추론 — Phase-2=counterfactual offset selector + frozen h0cross inter follower.
  기존 코드 안 건드림 (CFKISTAgent 서브클래스 + run_racetrack_cf 패치).

흐름: scene → frozen encoder feature + 후보(offset,clearance,dist) → OffsetCFSelector 선택
      → route를 그 offset만큼 shift → frozen follower → control.
사용:
  python racetrack_agent_offset_cf.py --ckpt <h0cross> --head checkpoints/offset_cf.pt --viz
"""
import argparse
import numpy as np
import torch

import racetrack_agent_cf as A
from offset_head_lib import (OffsetCFSelector, encode_scene, class_to_offset,
                             shift_route_np, npc_cross_from_route_t, OFFSET_CLASSES)


class OffsetCFAgent(A.CFKISTAgent):
    RANGE = 45.0
    LAT = 6.0
    _sel = None

    def _has_frontal(self, boxes):
        return any(len(b) >= 3 and b[0] == 1.0 and 0.0 < b[1] < self.RANGE
                   and abs(b[2]) < self.LAT for b in boxes)

    @torch.no_grad()
    def _decide_offset(self, speed, route, target_speed, boxes):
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

        # 최근접 정면 NPC → (dist, cross-track vs route)
        front = [b for b in boxes if 0.0 < b[1] < self.RANGE and abs(b[2]) < self.LAT]
        npc = min(front, key=lambda b: b[1])
        rt = batch['route'].float()
        cross = npc_cross_from_route_t(rt, torch.tensor([[npc[1], npc[2]]],
                                       dtype=torch.float32, device=self.device))  # (1,)
        dist = torch.tensor([npc[1]], dtype=torch.float32, device=self.device)

        feat = encode_scene(self.lit.model, batch)               # (1,512) frozen encoder
        logits = self._sel(feat, cross, dist)                    # (1,K)
        cls = logits.argmax(1)
        self._last_logits = logits[0].softmax(-1).cpu().numpy()
        self._last_cross = float(cross.item())
        return class_to_offset(cls).item()

    def predict(self, speed, route, cur_x=None, cur_y=None, cur_theta=None,
                target_speed=None, boxes=None):
        route = np.array(route, dtype=np.float32).copy()
        if boxes and self._sel is not None and self._has_frontal(boxes):
            off_m = self._decide_offset(speed, route, target_speed, boxes)
            if abs(off_m) > 1e-3:
                route = shift_route_np(route, off_m, ramp=True)
            probs = " ".join(f"{OFFSET_CLASSES[i]:+.0f}:{p:.2f}" for i, p in enumerate(self._last_logits))
            print(f"  ↳ [CF-sel] offset={off_m:+.0f}m | NPC x={boxes[0][1]:.0f} "
                  f"cross={self._last_cross:+.1f} | probs[{probs}]")
        return super().predict(speed, route, cur_x=cur_x, cur_y=cur_y, cur_theta=cur_theta,
                               target_speed=target_speed, boxes=boxes)


A.CFKISTAgent = OffsetCFAgent


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--head', required=True, help='학습한 offset_cf.pt')
    ap.add_argument('--viz', action='store_true')
    args = ap.parse_args()

    hd = torch.load(args.head, map_location='cuda')
    sel = OffsetCFSelector(n_embd=hd['feat_dim'],
                           use_consequence=hd.get('use_consequence', True)).cuda().eval()
    sel.load_state_dict(hd['state_dict'])
    OffsetCFAgent._sel = sel
    print(f"\n[OFFSET-CF] selector 로드 (consequence={hd.get('use_consequence', True)}, "
          f"bal-acc={hd.get('best_bal_acc', 0):.3f}) + frozen h0cross inter follower\n")

    A.run_racetrack_cf(
        checkpoint_path=args.ckpt,
        raceline_path='/workspace/plant2/carla_garage/routes/track01_centerline_mincurv8.pkl',
        town='Track01', max_laps=1, mode='inter', viz=args.viz,
    )
