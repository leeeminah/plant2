#!/usr/bin/env python
"""
[3/4] offset-head 학습 — precompute한 (feature, GT offset class)로 작은 MLP만 학습.
  frozen encoder는 안 돎(이미 feature 캐시됨) → 초고속.

★class imbalance 보정 (필수)★ — 대부분 프레임이 0m라 그냥 CE면 "항상 0m" collapse(회피 X):
  (1) class-balanced sampler: 희소 class(±2,±3)를 oversample → batch 균형 → 0m으로는 낮은 loss 못 얻음
  (2) best 선택을 balanced-accuracy(class별 recall 평균)로 → collapse면 점수 낮음 → 안 뽑힘
  + pred 분포를 매번 출력해 collapse 즉시 감지.

사용:
  python offset_train.py --train feats_train.pt --val feats_val.pt \
      --out checkpoints/offset_head.pt --dist 45 --epochs 80
"""
import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from offset_head_lib import OffsetHead, N_CLASSES, offset_to_class


def load_raw(path):
    d = torch.load(path)
    return d['feat'], d['offset'], d['npc_dist']


def horizon_target(offset, npc_dist, jump=5.0):
    """저장된 route순 시퀀스에서 '같은 접근 구간'(npc_dist가 단조 감소) 내
    forward-max |offset| (부호 유지) = 그 NPC를 ★결국 얼마나 비끼는지(목표 offset)★.
    접근 초기 프레임도 이 목표로 라벨 → head가 멀리서부터 조기 커밋.
    (1.5초 라벨이 느린 NPC선 멀리서 0이라 x=9에야 커밋하던 문제 해결)"""
    n = len(offset)
    target = offset.clone()
    starts = [0]
    for i in range(1, n):
        if npc_dist[i] > npc_dist[i - 1] + jump:   # NPC 지나감/새 접근 → 구간 경계
            starts.append(i)
    starts.append(n)
    for s, e in zip(starts[:-1], starts[1:]):
        best = torch.tensor(0.0)
        for j in range(e - 1, s - 1, -1):          # 뒤→앞: forward-max abs 누적
            if offset[j].abs() > best.abs():
                best = offset[j].clone()
            target[j] = best
    return target


def commit_label(off, thresh):
    """|offset|>thresh → 풀 ±3m 커밋(조기·결정적). else 0m.
    closed-loop서 head가 '최종 목표 offset'을 일찍 주게 만듦 (점진라벨+covariate shift 동시 완화)."""
    cls = torch.full(off.shape, 3, dtype=torch.long)   # 0m
    cls[off >= thresh] = 6                              # +3m
    cls[off <= -thresh] = 0                             # -3m
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dist', type=float, default=45.0, help='이 거리 안 정면 NPC 프레임만 학습')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--bs', type=int, default=1024)
    ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--no_sampler', action='store_true', help='balanced sampler 끄고 weighted-CE만')
    ap.add_argument('--commit', action='store_true',
                    help='|offset|>thresh를 풀 ±3m로 스냅 (3-class화)')
    ap.add_argument('--commit_thresh', type=float, default=0.75)
    ap.add_argument('--no_horizon', action='store_true',
                    help='horizon-target(목표 offset 전파) 끄고 1.5초 라벨 그대로')
    args = ap.parse_args()
    dev = 'cuda'

    # ── 라벨: 접근 구간 forward-max(목표 offset) 전파 → 조기 커밋 (★핵심 수정★) ──
    Ftr, Otr, Dtr = load_raw(args.train)
    Fva, Ova, Dva = load_raw(args.val)
    if not args.no_horizon:
        Otr = horizon_target(Otr, Dtr)
        Ova = horizon_target(Ova, Dva)
        print("[HORIZON] 접근 구간 forward-max offset로 라벨 → 멀리서부터 목표 offset 학습")
    # 결정 프레임만 (정면 NPC<dist). 전파는 위에서 전체 시퀀스로 했으니 이제 필터.
    ktr, kva = Dtr < args.dist, Dva < args.dist
    Xtr, Otr = Ftr[ktr], Otr[ktr]
    Xva, Ova = Fva[kva], Ova[kva]
    print(f"train {len(Xtr)}  val {len(Xva)}  feat dim {Xtr.shape[1]}")

    if args.commit:
        ytr = commit_label(Otr, args.commit_thresh)
        yva = commit_label(Ova, args.commit_thresh)
        print(f"[COMMIT] |offset|>{args.commit_thresh}m → 풀 ±3m 커밋")
    else:
        ytr = offset_to_class(Otr)
        yva = offset_to_class(Ova)

    binc = torch.bincount(ytr, minlength=N_CLASSES).float()
    print("train class 분포 [-3..+3m]:", binc.long().tolist(),
          f"  (0m 비율 {binc[3].item()/binc.sum().item()*100:.0f}%)")

    # ── (1) class-balanced sampler: 희소 class oversample → "항상 0m" collapse 차단 ──
    if not args.no_sampler:
        sample_w = (1.0 / (binc + 1))[ytr]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(ytr), replacement=True)
        tr_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.bs, sampler=sampler)
        lossf = nn.CrossEntropyLoss()                       # sampler가 균형 → plain CE
        print("→ class-balanced sampler ON")
    else:
        cw = (binc.sum() / (binc + 1)).sqrt(); cw = (cw / cw.mean()).to(dev)
        tr_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.bs, shuffle=True)
        lossf = nn.CrossEntropyLoss(weight=cw)
        print("→ weighted-CE, class weight:", [round(x, 2) for x in cw.tolist()])

    head = OffsetHead(Xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    Xva_d, yva_d = Xva.to(dev), yva.to(dev)
    best_bal, best_state = -1.0, None
    for ep in range(args.epochs):
        head.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossf(head(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            pred = head(Xva_d).argmax(1)
            acc = (pred == yva_d).float().mean().item()
            acc1 = (pred - yva_d).abs().le(1).float().mean().item()      # ±1class 허용
            # balanced acc = class별 recall 평균 (collapse면 낮음 → best 선택 기준)
            recalls = [(pred[yva_d == c] == c).float().mean().item()
                       for c in range(N_CLASSES) if (yva_d == c).any()]
            bal = sum(recalls) / len(recalls)
        if bal > best_bal:
            best_bal = bal
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
        if ep % 5 == 0 or ep == args.epochs - 1:
            pd = torch.bincount(pred, minlength=N_CLASSES).tolist()
            print(f"ep {ep:3d} | loss {loss.item():.3f} | acc {acc:.3f} acc±1 {acc1:.3f} "
                  f"bal-acc {bal:.3f} | pred분포 {pd}", flush=True)

    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        pred = head(Xva_d).argmax(1).cpu()
    print("\n혼동행렬 (행=GT, 열=pred) [-3..+3m]:")
    cm = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long)
    for g, p in zip(yva, pred):
        cm[g, p] += 1
    for i, row in enumerate(cm.tolist()):
        rec = row[i] / max(1, sum(row))
        print(f"  GT {i-3:+d}m: {str(row):28s} recall {rec:.2f}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save({'state_dict': best_state, 'feat_dim': Xtr.shape[1], 'best_bal_acc': best_bal}, args.out)
    print(f"\n저장 → {args.out}  (best balanced-acc {best_bal:.3f})")


if __name__ == '__main__':
    main()
