#!/usr/bin/env python
"""
부채꼴(fan) 모델 ★one-pass★ 추론 — Phase-1(u_inter) + Phase-2(fan 선택).
  1 forward: KIST_Fan(scene) → u_inter, logits, delta_bias
  → k* = argmax(logits)  → 제어 = u_inter + (0, δ_{k*})   (route shift·재실행 없음)
기존 racetrack_agent_cf.run_racetrack_cf 재사용 (CFKISTAgent 서브클래스 + 패치).

사용:
  python racetrack_agent_fan.py --ckpt checkpoints/epoch=049_fanAv3w_1_val_loss_all=0.5435.ckpt --viz
"""
import argparse
from collections import deque
import numpy as np
import torch

import racetrack_agent_cf as A
from lit_module_fan import LitFan
from offset_head_lib import nearest_frontal_npc_pos, consequence_cost_traj


def _load_cfg():
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir="/workspace/plant2/PlanT/config", version_base=None):
        return compose(config_name="config", overrides=["model=PlanT_fan"])


class FanAgent(A.CFKISTAgent):
    RANGE = 45.0
    LAT = 6.0
    SELECT = 'cost'   # 'cost'=후보별 consequence argmin (classical) | 'model'=fan_score argmax (학습)

    def __init__(self, checkpoint_path, device='cuda', mode='inter'):
        self.mode = mode
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Loading fan checkpoint: {checkpoint_path}")
        cfg = _load_cfg()
        self.lit = LitFan(cfg=cfg)
        sd = torch.load(checkpoint_path, map_location='cpu', weights_only=False)['state_dict']
        self.lit.load_state_dict(sd)
        self.lit.eval().to(self.device)
        self.fan_y = self.lit.model.fan_y.detach().cpu().numpy()
        print(f"  Params : {sum(p.numel() for p in self.lit.parameters()):,}  K={len(self.fan_y)}")

        self.wheelbase = 3.0
        self.max_steer = A.D_MAX
        self.a_max = 8.0
        self.a_min = -8.0
        self.target_len = 15
        self.hist_len = self.lit.cfg.model.training.get("hist_len", 0)
        self.hist_buffer = deque(maxlen=self.hist_len) if self.hist_len > 0 else None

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
        batch = self._batch(speed, route, target_speed, boxes)

        # ── 1 forward → 후보 → 선택(cost argmin 또는 model argmax) → u_inter + δ_{k*} ──
        u_inter, traj_inter, logits, cand_traj, delta_bias = self.lit.model(batch)
        if self.SELECT == 'cost' and boxes:
            npc_dist, npc_xy = nearest_frontal_npc_pos(batch)
            cost = consequence_cost_traj(cand_traj, traj_inter, npc_dist, npc_xy, None,
                                         safe_r=self.lit.cq_safe, det=self.lit.det, w_col=self.lit.cq_col,
                                         w_dev=self.lit.cq_dev, w_bnd=self.lit.cq_bnd,
                                         half_width=self.lit.half_width)
            k = int(cost[0].argmin())                          # ★cost로 직접 선택 (side-bias 없음)★
        elif self.SELECT == 'cost':
            k = self.lit.model.K_fan // 2                      # NPC 없음 → k=0(raceline)
        else:
            k = int(logits[0].argmax())                        # 학습 selector
        a = u_inter[0, 0, 0].item()
        delta = (u_inter[0, 0, 1] + delta_bias[0, k]).item()   # ★Δu = δ_{k*}★

        if boxes and any(bb[0] == 1.0 and 0 < bb[1] < self.RANGE and abs(bb[2]) < self.LAT for bb in boxes):
            print(f"  ↳ [{self.SELECT}] k*={k:2d} offset={self.fan_y[k]:+.2f}m | NPC x={boxes[0][1]:.0f} "
                  f"y={boxes[0][2]:+.1f} | a={a:.2f} δ={delta:.3f}")

        viz_traj = cand_traj[0, k].detach().cpu().numpy()      # 선택된 arc
        return a, delta, viz_traj


A.CFKISTAgent = FanAgent
A.BB_RANGE_FRONT = 100.0   # v3 box 100m 일치


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--viz', action='store_true')
    ap.add_argument('--max_laps', type=int, default=1)
    ap.add_argument('--select', choices=['cost', 'model'], default='cost',
                    help="cost=후보별 consequence argmin(classical) | model=fan_score argmax(학습)")
    args = ap.parse_args()
    FanAgent.SELECT = args.select
    print(f"\n[FAN] one-pass 추론 (선택=★{args.select}★: cost=consequence argmin / model=fan_score argmax)\n")
    A.run_racetrack_cf(
        checkpoint_path=args.ckpt,
        raceline_path='/workspace/plant2/carla_garage/routes/track01_centerline_mincurv8.pkl',
        town='Track01', max_laps=args.max_laps, mode='inter', viz=args.viz,
    )
