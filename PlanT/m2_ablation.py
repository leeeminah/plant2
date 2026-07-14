"""M2 NPC-ablation: softmax 선택이 NPC 위치에 따라 조건부로 바뀌는지 검증.
실제 val NPC 프레임에서 top_cand / steer-pert가 NPC 좌/우에 따라 갈리는지 본다."""
import os, sys, torch, numpy as np
from omegaconf import OmegaConf
from dataset_race_ak import generate_batch, PlanTDataset
from torch.utils.data import DataLoader
from lit_module_counterfactual import LitKIST_CF

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/epoch=049_0625_3_val_loss_all=0.1330.ckpt"
os.environ.setdefault("DS", "/workspace/plant2/carla_garage/mpc_plant_dataset_track01_object_amg_v2_sub")

cfg = OmegaConf.load('config/model/PlanT_cf.yaml')
full = OmegaConf.create({'model': cfg, 'gpus': 1, 'lrDecay_epoch': 30, 'use_caching': False})
for k in ['network', 'training', 'waypoints', 'pre_training']:
    full.model[k] = cfg[k]

print("ckpt:", CKPT)
lit = LitKIST_CF(full)
sd = torch.load(CKPT, map_location='cpu', weights_only=False)['state_dict']
lit.load_state_dict(sd, strict=False)
lit.eval()
model = lit.model

ds = PlanTDataset(os.environ['DS'], full, shared_dict=None, split='val')
dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=8, collate_fn=generate_batch)

from m2_consequence import rollout_candidates, consequence_score
rows = []   # (npc_y, npc_x, top_cand, steer_pert)
score_spreads = []; score_argmin_match = []
n_npc = 0
with torch.no_grad():
    for bi, batch in enumerate(dl):
        out = model(batch)
        u_inter = out[0]
        weights = out[5]                       # (B,T,K)
        wpert = out[4]                         # (B,T,2) weighted_pert
        w_mean = weights.mean(1)               # (B,K)
        top = w_mean.argmax(-1).numpy()        # (B,)
        steer_p = wpert[:, :, 1].mean(1).numpy()  # 평균 steer perturbation
        idxs = batch["idxs"].long()
        if idxs.shape[1] == 0:                 # 이 배치에 NPC 슬롯 없음
            continue
        # 실제 NPC 프레임의 consequence score (신호 존재 여부)
        cf = rollout_candidates(u_inter, model.perturbations, batch["input_ego_speed"], batch.get("input_Fyf"))
        sc = consequence_score(cf, batch, 1.0, 0.0, 4.0, 3.0, 0.0, 6.0)   # (B,K)
        sc_argmin = sc.argmin(-1).numpy()
        sc_spread = (sc.max(-1)[0] - sc.min(-1)[0]).numpy()
        obj = batch["x_objs"][idxs]            # (B,M,7)
        valid = batch["idxs"] > 0              # (B,M)
        npc_x = obj[..., 1].masked_fill(~valid, 1e6)   # 전방거리
        nearest = npc_x.argmin(1)
        has = valid.any(1).numpy()
        B = weights.shape[0]
        for i in range(B):
            if has[i]:
                j = nearest[i]
                rows.append((float(obj[i, j, 2]), float(obj[i, j, 1]), int(top[i]), float(steer_p[i])))
                score_spreads.append(sc_spread[i])
                score_argmin_match.append(int(sc_argmin[i] == top[i]))
                n_npc += 1
        if bi >= 6:    # ~1700 프레임이면 충분
            break

rows = np.array(rows)
ss = np.array(score_spreads); sm = np.array(score_argmin_match)
print(f"\nNPC 프레임 수: {n_npc}")
print(f"전체 top_cand 분포: {np.bincount(rows[:,2].astype(int), minlength=7)}")
print(f"\n[핵심 진단] consequence score spread (NPC 프레임):")
print(f"  평균={ss.mean():.3f}  중앙={np.median(ss):.3f}  90%ile={np.percentile(ss,90):.3f}  spread>0.3 비율={np.mean(ss>0.3):.1%}")
print(f"  → spread~0 이면 NPC가 1.5s 후보지평 안에서 위협 안됨(데이터/지평 문제)")
print(f"  model top_cand == score argmin 일치율: {sm.mean():.1%}  (weight가 score 따르는지)")

# NPC 좌/우로 분리 (y>0 vs y<0)  — 가까운(전방 8m 이내) NPC만
near = rows[rows[:,1] < 8.0]
left  = near[near[:,0] > 0.5]
right = near[near[:,0] < -0.5]
print(f"\n근접(<8m) NPC: {len(near)}프레임  (좌 y>0.5: {len(left)}, 우 y<-0.5: {len(right)})")
nm = ['직진','steer+','steer-','감속','가속','감속+','감속-']
def summ(name, a):
    if len(a)==0: print(f"  {name}: (없음)"); return
    bc = np.bincount(a[:,2].astype(int), minlength=7)
    print(f"  {name:8s} N={len(a):3d}  top_cand={bc}  주류=k{bc.argmax()}({nm[bc.argmax()]})  steer_pert평균={a[:,3].mean():+.4f}")
summ("좌NPC", left)
summ("우NPC", right)

# 결론
if len(left) and len(right):
    l_top, r_top = np.bincount(left[:,2].astype(int),minlength=7).argmax(), np.bincount(right[:,2].astype(int),minlength=7).argmax()
    l_st, r_st = left[:,3].mean(), right[:,3].mean()
    print(f"\n=== 판정 ===")
    print(f"top_cand 좌={l_top} 우={r_top} → {'조건부 ✅ (다름)' if l_top!=r_top else '⚠️ 동일(붕괴 의심)'}")
    print(f"steer_pert 좌={l_st:+.4f} 우={r_st:+.4f} → {'반대방향 회피 ✅' if l_st*r_st<0 else '같은부호(회피X 의심)'}")
