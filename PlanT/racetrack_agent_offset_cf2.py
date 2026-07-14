#!/usr/bin/env python
"""
[ii / B-CE] 추론 — Phase-2=★h0cross 상위4층★ offset selector + frozen 하위층 follower.
  scene → 하위4층(frozen) ctrl토큰 → [+offset후보] 상위4층(학습) → offset 선택
  → route shift → frozen follower → control.
사용:
  python racetrack_agent_offset_cf2.py --ckpt <h0cross> --head checkpoints/offset_cf2.pt --viz
"""
import argparse
import numpy as np
import torch

import racetrack_agent_cf as A
from offset_head_lib import (OffsetCFSelectorV2, encode_scene_tokens, class_to_offset,
                             shift_route_np, npc_cross_from_route_t, OFFSET_CLASSES)


class OffsetCF2Agent(A.CFKISTAgent):
    RANGE = 45.0
    LAT = 6.0
    _sel = None
    _held = None      # 현재 NPC 만남에 commit된 offset (None=만남 없음 → 복귀)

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

        front = [b for b in boxes if 0.0 < b[1] < self.RANGE and abs(b[2]) < self.LAT]
        npc = min(front, key=lambda b: b[1])
        cross = npc_cross_from_route_t(batch['route'].float(),
                                       torch.tensor([[npc[1], npc[2]]], dtype=torch.float32,
                                                    device=self.device))
        dist = torch.tensor([npc[1]], dtype=torch.float32, device=self.device)

        ctrl_tok = encode_scene_tokens(self.lit.model, batch)    # (1, ctrl_len, 512) frozen 하위층
        logits = self._sel(ctrl_tok, cross, dist)                # (1,K) 상위층 selector
        cls = logits.argmax(1)
        self._last_logits = logits[0].softmax(-1).cpu().numpy()
        self._last_cross = float(cross.item())
        return class_to_offset(cls).item()

    def predict(self, speed, route, cur_x=None, cur_y=None, cur_theta=None,
                target_speed=None, boxes=None):
        route = np.array(route, dtype=np.float32).copy()
        if boxes and self._sel is not None and self._has_frontal(boxes):
            off_raw = self._decide_offset(speed, route, target_speed, boxes)
            # commit-and-hold: 처음 회피결정(±)한 쪽을 그 만남 동안 ★유지★ (좌우 깜빡임 차단)
            if self._held is None and abs(off_raw) > 1e-3:
                self._held = float(np.sign(off_raw) * 3.0)        # 풀 커밋 (그 쪽 3m)
            off_m = self._held if self._held is not None else off_raw
            if abs(off_m) > 1e-3:
                route = shift_route_np(route, off_m, ramp=True)
            probs = " ".join(f"{OFFSET_CLASSES[i]:+.0f}:{p:.2f}" for i, p in enumerate(self._last_logits))
            print(f"  ↳ [CF2-sel] hold={off_m:+.0f}m (raw={off_raw:+.0f}) | NPC x={boxes[0][1]:.0f} "
                  f"cross={self._last_cross:+.1f} | probs[{probs}]")
        else:
            self._held = None     # 정면 NPC 없음 → 해제 → raceline 복귀
        return super().predict(speed, route, cur_x=cur_x, cur_y=cur_y, cur_theta=cur_theta,
                               target_speed=target_speed, boxes=boxes)


A.CFKISTAgent = OffsetCF2Agent


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--head', required=True)
    ap.add_argument('--viz', action='store_true')
    args = ap.parse_args()

    hd = torch.load(args.head, map_location='cuda')
    # selector는 backbone 상위층 구조가 필요 → backbone 로드해 구성 후 state 로드
    from lit_module_counterfactual import LitKIST_CF
    _bb = LitKIST_CF.load_from_checkpoint(args.ckpt, map_location='cuda').eval().model
    sel = OffsetCFSelectorV2(_bb, use_consequence=hd.get('use_consequence', True)).cuda().eval()
    sel.load_state_dict(hd['state_dict'])
    OffsetCF2Agent._sel = sel
    print(f"\n[OFFSET-CF2] 상위4층 selector 로드 (consequence={hd.get('use_consequence', True)}, "
          f"bal-acc={hd.get('best_bal_acc', 0):.3f})\n")

    A.run_racetrack_cf(
        checkpoint_path=args.ckpt,
        raceline_path='/workspace/plant2/carla_garage/routes/track01_centerline_mincurv8.pkl',
        town='Track01', max_laps=1, mode='inter', viz=args.viz,
    )
