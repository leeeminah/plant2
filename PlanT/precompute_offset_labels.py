#!/usr/bin/env python
"""
horizon offset 라벨 1회 계산 → 저장. (학습은 이걸 읽기만 → 빠름)
  각 프레임 1.5초 offset(signed_peak) → ★route 내에서 다음 4초(window) forward-max★
  = "이 NPC를 결국 ±N 비낀다" → 멀리서부터 목표 offset (조기 커밋).
셔플 학습 중엔 못 하니(route 순서 필요) 미리 1회.

사용:
  DS=...object_v2 python precompute_offset_labels.py --ckpt <h0cross> --split train --out labels_train.pt
  (val 도)
"""
import os, sys, argparse
sys.path.insert(0, '/workspace/plant2/PlanT')
import torch
from torch.utils.data import DataLoader

from lit_module_counterfactual import LitKIST_CF
from dataset_race_ak import PlanTDataset, generate_batch
from offset_head_lib import signed_peak_offset, offset_to_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='cfg 가져올 용(h0cross). 모델은 안 씀')
    ap.add_argument('--split', default='all', choices=['train', 'val', 'all'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--window', type=int, default=80, help='forward-max 프레임수 (~4초@20Hz)')
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--nw', type=int, default=12)
    args = ap.parse_args()

    cfg = LitKIST_CF.load_from_checkpoint(args.ckpt, map_location='cpu').cfg
    ds = PlanTDataset(os.environ['DS'], cfg, shared_dict=None, split=args.split)
    cur_idx = cfg.model.training.seq_len - 1

    # 1) 각 프레임 1.5초 offset (dataset 순서 = route 순서, shuffle=False)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False,
                        collate_fn=generate_batch, num_workers=args.nw)
    offs = []
    for bi, batch in enumerate(loader):
        off = signed_peak_offset(batch['mpc_trajectory'], batch['route'])
        offs.append(off)
        if bi % 100 == 0:
            print(f"  offset 계산 batch {bi}", flush=True)
    offs = torch.cat(offs)                                  # (N,) dataset 순서
    N = len(offs)

    # 2) 프레임별 key + route_id
    def keyof(i):
        p = ds.measurements[i][cur_idx]
        return p.decode() if isinstance(p, (bytes, bytearray)) else str(p)
    keys = [keyof(i) for i in range(N)]
    route_str = [k.split('/measurements/')[0] for k in keys]
    uniq = {r: j for j, r in enumerate(dict.fromkeys(route_str))}
    rid = torch.tensor([uniq[r] for r in route_str], dtype=torch.long)
    print(f"  {N} 프레임, {len(uniq)} routes")

    # 3) route 내 forward-max abs (window) — 벡터화 (window번 shift 비교)
    best = offs.clone()
    best_abs = offs.abs().clone()
    for w in range(1, args.window):
        sh = torch.cat([offs[w:], torch.zeros(w)])
        sh_abs = sh.abs()
        same = torch.cat([(rid[w:] == rid[:-w]), torch.zeros(w, dtype=torch.bool)])
        upd = same & (sh_abs > best_abs)
        best = torch.where(upd, sh, best)
        best_abs = torch.where(upd, sh_abs, best_abs)

    cls = offset_to_class(best)
    labels = {keys[i]: int(cls[i]) for i in range(N)}
    binc = torch.bincount(cls, minlength=7)
    print(f"\n저장 {N} 라벨. class 분포 [-3..+3m]:", binc.tolist())
    torch.save(labels, args.out)
    print(f"  → {args.out}")


if __name__ == '__main__':
    main()
