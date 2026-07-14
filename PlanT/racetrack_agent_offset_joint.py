#!/usr/bin/env python
"""
통합 모델(KIST_Offset) 추론 — Phase-1(control) + Phase-2(offset selector) 한 모델.
  Pass1(nominal route)  → offset_logits → offset 결정
  → route를 그 offset만큼 shift
  Pass2(shifted route)  → u_inter → control
기존 racetrack_agent_cf.run_racetrack_cf 재사용 (CFKISTAgent 서브클래스 + 패치).

사용:
  python racetrack_agent_offset_joint.py --ckpt checkpoints/epoch=049_offset_offset1_val_loss_all=0.1682.ckpt --viz
"""
import argparse
from collections import deque
import numpy as np
import torch

import racetrack_agent_cf as A
from lit_module_offset import LitOffset
from offset_head_lib import class_to_offset, shift_route_np, OFFSET_CLASSES

H0CROSS = '/workspace/plant2/PlanT/checkpoints-06293_추종잘함/epoch=049_h0cross_629_3_val_loss_all=0.0233.ckpt'  # cfg(구조)용


class OffsetJointAgent(A.CFKISTAgent):
    RANGE = 45.0
    LAT = 6.0

    def __init__(self, checkpoint_path, device='cuda', mode='inter'):
        self.mode = mode
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Loading offset-joint checkpoint: {checkpoint_path}")
        cfg = A.LitKIST_CF.load_from_checkpoint(H0CROSS, map_location='cpu').cfg   # 같은 구조(hist0)
        self.lit = LitOffset(cfg)
        sd = torch.load(checkpoint_path, map_location='cpu')['state_dict']
        self.lit.load_state_dict(sd)
        self.lit.eval().to(self.device)
        print(f"  Params : {sum(p.numel() for p in self.lit.parameters()):,}")

        self.wheelbase = 3.0
        self.max_steer = A.D_MAX
        self.a_max = 8.0
        self.a_min = -8.0
        self.target_len = 15
        self.hist_len = self.lit.cfg.model.training.get("hist_len", 0)
        self.hist_buffer = deque(maxlen=self.hist_len) if self.hist_len > 0 else None

    def _has_frontal(self, boxes):
        return any(len(b) >= 3 and b[0] == 1.0 and 0.0 < b[1] < self.RANGE
                   and abs(b[2]) < self.LAT for b in (boxes or []))

    def _batch(self, speed, route, target_speed, boxes):
        b = {'route': torch.tensor(route, dtype=torch.float32).unsqueeze(0).to(self.device),
             'input_ego_speed': torch.tensor([speed], dtype=torch.float32).to(self.device)}
        if target_speed is not None:
            b['target_speed'] = torch.tensor([target_speed], dtype=torch.float32).to(self.device)
        if boxes:
            x_objs = [[0.0] * 7] + boxes
            n = len(boxes)
            idxs = torch.zeros((1, n), dtype=torch.int32)
            idxs[0, :n] = torch.arange(1, n + 1, dtype=torch.int32)
            b['x_objs'] = torch.tensor(x_objs, dtype=torch.float32).to(self.device)
            b['idxs'] = idxs.to(self.device)
        return b

    @torch.no_grad()
    def predict(self, speed, route, cur_x=None, cur_y=None, cur_theta=None,
                target_speed=None, boxes=None):
        route = np.array(route, dtype=np.float32).copy()
        boxes = boxes or []

        # ── Pass1: nominal → offset 결정 ──
        u_inter, traj_inter, off_logits, _ = self.lit.model(self._batch(speed, route, target_speed, boxes))
        cls = int(off_logits[0].argmax())
        off_m = float(class_to_offset(torch.tensor([cls], device=self.device)).item())
        probs = off_logits[0].softmax(-1).cpu().numpy()

        # ── 정면 NPC + offset≠0 → route shift → Pass2: control ──
        if self._has_frontal(boxes) and abs(off_m) > 1e-3:
            route_sh = shift_route_np(route, off_m, ramp=True)
            u_inter, traj_inter, _, _ = self.lit.model(self._batch(speed, route_sh, target_speed, boxes))
        else:
            off_m = 0.0

        a = u_inter[0, 0, 0].item()
        k = u_inter[0, 0, 1].item()
        if self._has_frontal(boxes):
            ps = " ".join(f"{OFFSET_CLASSES[i]:+.0f}:{p:.2f}" for i, p in enumerate(probs))
            print(f"  ↳ [offset] {off_m:+.0f}m | NPC x={boxes[0][1]:.0f} y={boxes[0][2]:+.1f} "
                  f"| a={a:.2f} δ={k:.3f} | [{ps}]")

        viz_traj = traj_inter[0].detach().cpu().numpy()
        return a, k, viz_traj


A.CFKISTAgent = OffsetJointAgent


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--viz', action='store_true')
    args = ap.parse_args()
    print("\n[OFFSET-JOINT] 통합 모델 추론 (Phase-1 control + Phase-2 offset 선택)\n")
    A.run_racetrack_cf(
        checkpoint_path=args.ckpt,
        raceline_path='/workspace/plant2/carla_garage/routes/track01_centerline_mincurv8.pkl',
        town='Track01', max_laps=1, mode='inter', viz=args.viz,
    )
