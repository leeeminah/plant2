#!/usr/bin/env python
"""
[2/4] frozen h0cross encoder로 (feature, GT offset, NPC거리)를 미리 추출 → 저장.
  → 이후 offset-head 학습은 이 캐시만 쓰므로 encoder forward 없이 초고속(수초/epoch).

NPC와 무관한 프레임(정면 NPC 없음)은 버리고, 회피 결정이 필요한 프레임만 저장.

사용 (PlanT 디렉토리, DS 환경변수 = object_v2 데이터셋):
  DS=/workspace/plant2/carla_garage/mpc_plant_dataset_track01_object_v2 \
  python offset_precompute.py --ckpt <h0cross.ckpt> --split train --out feats_train.pt
  (val도 --split val 로 한 번 더)
"""
import os, sys, argparse
sys.path.insert(0, '/workspace/plant2/PlanT')

import torch
from torch.utils.data import DataLoader

from lit_module_counterfactual import LitKIST_CF
from dataset_race_ak import PlanTDataset, generate_batch
from offset_head_lib import (encode_scene_tokens, signed_peak_offset,
                             nearest_frontal_npc_t, offset_to_class)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='frozen route-follower (h0cross inter)')
    ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--keep_dist', type=float, default=60.0,
                    help='정면 NPC가 이 거리 안인 프레임만 저장 (결정이 필요한 프레임)')
    ap.add_argument('--batch_size', type=int, default=512)
    ap.add_argument('--num_workers', type=int, default=12)
    args = ap.parse_args()

    dev = 'cuda'
    lit = LitKIST_CF.load_from_checkpoint(args.ckpt, map_location=dev).eval().to(dev)
    backbone = lit.model
    cfg = lit.cfg
    print(f"backbone hist_len={backbone.hist_len}  n_embd={backbone.n_embd}  "
          f"ctrl_len={backbone.ctrl_len}  split_layer={backbone.split_layer}")

    ds = PlanTDataset(os.environ['DS'], cfg, shared_dict=None, split=args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=generate_batch, num_workers=args.num_workers)

    toks, feats, offs, dists, crosses = [], [], [], [], []
    n_seen = 0
    for bi, batch in enumerate(loader):
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        n_seen += batch['route'].shape[0]

        off = signed_peak_offset(batch['mpc_trajectory'], batch['route'])   # (B,)
        dist, cross = nearest_frontal_npc_t(batch)                          # (B,),(B,) NPC거리+cross-track
        keep = dist < args.keep_dist
        if keep.any():
            tk = encode_scene_tokens(backbone, batch)                       # (B, ctrl_len, D) — 상위층 입력
            toks.append(tk[keep].cpu())
            feats.append(tk[keep].mean(1).cpu())                            # (B, D) pooled — [A]/MLP용
            offs.append(off[keep].cpu())
            dists.append(dist[keep].cpu())
            crosses.append(cross[keep].cpu())                              # CF 후보 clearance용

        if bi % 50 == 0:
            kept = sum(f.shape[0] for f in feats)
            print(f"  batch {bi:4d} | seen {n_seen:6d} | kept {kept:6d}", flush=True)

    tok = torch.cat(toks)
    feat = torch.cat(feats)
    off = torch.cat(offs)
    dist = torch.cat(dists)
    cross = torch.cat(crosses)
    cls = offset_to_class(off)

    print(f"\n저장: {feat.shape[0]} 프레임 (정면 NPC<{args.keep_dist}m), token {tuple(tok.shape)}")
    binc = torch.bincount(cls, minlength=7)
    print("  offset class 분포 [-3..+3m]:", binc.tolist())
    print(f"  NPC cross-track(raceline 대비) 평균 {cross.mean():.2f}m  범위 [{cross.min():.1f},{cross.max():.1f}]")
    torch.save({'feat': feat, 'feat_tokens': tok, 'offset': off,
                'npc_dist': dist, 'npc_cross': cross, 'cls': cls}, args.out)
    print(f"  → {args.out}")


if __name__ == '__main__':
    main()
