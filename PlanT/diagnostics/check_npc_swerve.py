"""
NPC swerve 진단 — 직선구간 정면 NPC에서 모델이 회피 조향을 얼마나 commit하나.
커브 오염을 제거(직선 route만)하고, NPC ablation으로 NPC 인과효과를 측정한다.

사용:
  DS=/path/to/dataset python diagnostics/check_npc_swerve.py --ckpt <nogru.ckpt>

해석:
  모델 δ / GT δ      : 회피 조향 commit 비율 (1.0=GT만큼, 0.18=18%만)
  방향 일치           : 좌/우 맞춤 (높으면 multi-modal 혼란 아님)
  NPC유발 swerve      : NPC 넣고/뺀 δ 차이 = NPC 인과효과
처방(δ-upweight) 학습 후 이 비율이 18% → 오르는지 확인.
"""
import argparse, os, torch, numpy as np
from lit_module_nogru import LitHFLM
from dataset_race_ak import PlanTDataset, generate_batch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--n", type=int, default=40, help="수집할 직선+NPC swerve 프레임 수")
ap.add_argument("--max_scan", type=int, default=30000, help="최대 스캔 샘플 (희소 프레임 대비)")
args = ap.parse_args()

lit = LitHFLM.load_from_checkpoint(args.ckpt, map_location="cuda").eval().cuda()
ds  = PlanTDataset(os.environ["DS"], lit.cfg, shared_dict=None, split="val")

samples = []
for i in range(min(len(ds), args.max_scan)):
    s = ds[i]
    fr = [o for o in s.get("input", [])
          if len(o) >= 3 and o[0] == 1.0 and 0 < o[1] < 25 and abs(o[2]) < 6]
    route = np.array(s["route"])
    straight = (route[:, 1].max() - route[:, 1].min()) < 2.0
    if fr and straight and abs(s["mpc_controls"][0][1]) > 0.04:
        samples.append(s)
    if len(samples) >= args.n:
        break
print(f"직선+정면NPC+MPC swerve 프레임: {len(samples)}개")
if len(samples) < 5:
    raise SystemExit("프레임 부족 — max_scan 늘리거나 조건 완화")

batch = generate_batch(samples)
batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
batch_no = {k: v for k, v in batch.items() if k not in ("x_objs", "idxs")}

gtd = batch["mpc_controls"][:, 0, 1].float()
with torch.no_grad():
    _, _, pf,    _ = lit(batch)
    _, _, pf_no, _ = lit(batch_no)
md, md_no = pf[:, 0, 1], pf_no[:, 0, 1]

print(f"GT δ |평균|:             {gtd.abs().mean():.4f}")
print(f"모델 δ |평균| (NPC있음): {md.abs().mean():.4f}  (GT의 {md.abs().mean()/gtd.abs().mean()*100:.0f}%)  ← 이 %가 오르면 처방 효과")
print(f"모델 δ |평균| (NPC제거): {md_no.abs().mean():.4f}")
print(f"방향 일치:               {(torch.sign(md)==torch.sign(gtd)).float().mean()*100:.0f}%")
print(f"NPC유발 swerve:          {(md-md_no).abs().mean():.4f}")
