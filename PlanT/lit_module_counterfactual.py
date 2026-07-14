import logging

import matplotlib
matplotlib.use('Agg')  # non-interactive backend — worker 스레드에서 tkinter 충돌 방지
import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
import wandb
from torch.nn import functional as F
from torch.optim.lr_scheduler import MultiStepLR

from model_race_counterfactual import KIST_CF, A_MAX, D_MAX
from m2_consequence import rollout_candidates, consequence_score, selection_loss

logger = logging.getLogger(__name__)

# loss 스케일 통일용 (출력은 물리 유지, loss 비교 시에만 정규화)
# 모든 loss를 [0,1] 스케일로 → a가 δ를 압도하거나 traj가 action을 압도하는 것 방지
TRAJ_SCALE    = 70.0   # 종방향(x) scale: 전방 ~70m
LATERAL_SCALE = 6.0    # 횡방향(y) scale: 회피 offset ~3.5m, 트랙폭 기준 6m


class LitKIST_CF(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()

        self.cfg       = cfg
        self.cfg_train = cfg.model.training
        self.model     = KIST_CF(cfg.model.network, cfg)

        # [a, δ] per-dimension weights
        # 정규화 후 둘 다 [-1,1] 스케일이므로 k_weight=1.0
        self.a_weight = cfg.model.get("a_loss_weight",     1.0)
        self.k_weight = cfg.model.get("delta_loss_weight", 1.0)

        # Loss weights (Phase별 역할 분리)
        self.inter_weight      = cfg.model.get("inter_loss_weight",      1.0)   # L_inter_action
        self.inter_traj_weight = cfg.model.get("inter_traj_loss_weight", 0.3)   # L_inter_traj (약한 anchor)
        self.traj_weight       = cfg.model.get("traj_loss_weight",       1.0)   # L_final_traj
        self.final_weight      = cfg.model.get("final_loss_weight",      1.0)   # L_final_action
        self.improve_weight    = cfg.model.get("improve_loss_weight",    0.5)   # L_improve
        self.lateral_traj_weight = cfg.model.get("lateral_traj_weight",  3.0)   # traj 횡방향(회피) 가중
        # True=raceline 접선 기준 cross-track 분해 (곡선은 along에 흡수 → 회피만 cross로 분리).
        #   기존 ego-frame y 가중은 곡선이 섞여 회피가 묻힘(δ-upweight과 동일 함정).
        self.use_crosstrack    = cfg.model.get("use_crosstrack",         False)
        self.npc_weight        = cfg.model.get("npc_loss_weight",        1.0)   # NPC 프레임 traj loss 가중
        # ── M2: consequence-aware selection ─────────────────────────────
        self.consequence_weight = cfg.model.get("consequence_weight", 0.0)  # >0이면 M2 활성
        self.w_col   = cfg.model.get("w_col",   1.0)   # 충돌위험 가중
        self.w_prog  = cfg.model.get("w_prog",  0.0)   # 진행 보상 가중 (0=충돌만)
        self.safe_r  = cfg.model.get("safe_r",  4.0)   # 충돌 안전반경(m)
        self.m2_beta = cfg.model.get("m2_beta", 3.0)   # 충돌 softplus 날카로움
        self.m2_wbnd = cfg.model.get("m2_w_bnd", 0.3)  # 경계이탈 가중 (트랙 밖 회피 방지)
        self.boundary_weight   = cfg.model.get("boundary_loss_weight",   0.3)   # centerline boundary
        self.smooth_weight     = cfg.model.get("smooth_loss_weight",     0.05)  # residual smoothness
        self.lateral_limit     = cfg.model.get("lateral_limit",          6.0)
        self.improve_margin    = cfg.model.get("improve_margin",         0.0)   # L_improve margin
        # 조향 under-commit 방지: |GT조향| 큰 프레임(추월순간)을 가중 → 평균화로 안 깎이게
        self.commit_alpha      = cfg.model.get("commit_alpha",           0.0)   # 0=off
        # 코너 불균형 보정 (corner_weight=0이면 무효)
        self.corner_weight     = cfg.model.get("corner_loss_weight",     0.0)
        self.viz_batch = None  # 고정 샘플 (epoch 0 첫 배치에서 저장)

    def forward(self, batch):
        return self.model(batch)

    def configure_optimizers(self):
        optimizer = self.model.configure_optimizers(self.cfg.model.training)
        scheduler = MultiStepLR(
            optimizer,
            milestones=[self.cfg.lrDecay_epoch, self.cfg.lrDecay_epoch + 10],
            gamma=0.1,
        )
        return [optimizer], [scheduler]

    # ──────────────────────────────────────────────────────────────────
    def _ak_loss(self, pred, gt, sample_w=None):
        """
        [a, δ] prediction vs GT with per-dimension weighting.
        a/δ를 각 단위(A_MAX, D_MAX)로 정규화해 같은 스케일에서 비교한다.
        (물리 단위로 두면 a~5가 δ~0.03을 압도해 조향이 안 배워짐)
        sample_w: (B, T) per-timestep 가중치. None이면 균일 평균.
        """
        gt = gt.float()
        la = F.smooth_l1_loss(pred[..., 0] / A_MAX, gt[..., 0] / A_MAX, reduction='none')  # (B, T)
        lk = F.smooth_l1_loss(pred[..., 1] / D_MAX, gt[..., 1] / D_MAX, reduction='none')  # (B, T)
        # 조향 under-commit 방지: |GT조향|에 비례 가중 → 추월순간(큰 조향)을 평균이 안 깎음
        if self.commit_alpha > 0:
            lk = lk * (1.0 + self.commit_alpha * gt[..., 1].abs())   # (B,T)
        if sample_w is not None:
            denom  = sample_w.sum().clamp_min(1e-6)
            loss_a = (la * sample_w).sum() / denom
            loss_k = (lk * sample_w).sum() / denom
        else:
            loss_a = la.mean()
            loss_k = lk.mean()
        return loss_a, loss_k, self.a_weight * loss_a + self.k_weight * loss_k

    def _traj_loss(self, pred, gt, route=None, sample_w=None):
        """
        궤적 loss — along(전진)/cross(횡=회피) 분리.
        use_crosstrack + route: raceline 접선 기준 분해 → 곡선은 along에 흡수,
          회피offset만 cross로 분리해 lateral_traj_weight로 강조 (곡선 혼동 제거).
          (기존 ego-frame y는 곡선이 섞여 회피가 묻힘 = δ-upweight과 같은 함정)
        else: 기존 ego-frame x/y 분리.
        """
        gt = gt.float()
        if self.use_crosstrack and route is not None:
            L = min(pred.shape[1], gt.shape[1], route.shape[1])
            p, g, r = pred[:, :L], gt[:, :L], route[:, :L].float()
            d = r[:, 1:, :] - r[:, :-1, :]
            d = torch.cat([d, d[:, -1:, :]], dim=1)                  # (B,L,2) raceline 접선
            tang   = d / (d.norm(dim=-1, keepdim=True) + 1e-6)
            normal = torch.stack([-tang[..., 1], tang[..., 0]], -1)  # 수직(횡)
            err   = p - g                                            # (B,L,2)
            along = (err * tang).sum(-1)                             # (B,L) 전진오차 (곡선 흡수)
            cross = (err * normal).sum(-1)                           # (B,L) 회피오차 (곡선 무관)
            lx = F.smooth_l1_loss(along / TRAJ_SCALE,    torch.zeros_like(along), reduction='none').mean(-1)
            ly = F.smooth_l1_loss(cross / LATERAL_SCALE, torch.zeros_like(cross), reduction='none').mean(-1)
            per = lx + self.lateral_traj_weight * ly                 # (B,)
            if sample_w is not None:
                return (per * sample_w).sum() / sample_w.sum().clamp(min=1e-6)
            return per.mean()
        # 기존: ego-frame x/y 분리
        if sample_w is None:
            lx = F.smooth_l1_loss(pred[..., 0] / TRAJ_SCALE,    gt[..., 0] / TRAJ_SCALE)
            ly = F.smooth_l1_loss(pred[..., 1] / LATERAL_SCALE, gt[..., 1] / LATERAL_SCALE)
            return lx + self.lateral_traj_weight * ly
        lx = F.smooth_l1_loss(pred[..., 0] / TRAJ_SCALE,    gt[..., 0] / TRAJ_SCALE, reduction='none').mean(-1)
        ly = F.smooth_l1_loss(pred[..., 1] / LATERAL_SCALE, gt[..., 1] / LATERAL_SCALE, reduction='none').mean(-1)
        per = lx + self.lateral_traj_weight * ly
        return (per * sample_w).sum() / sample_w.sum().clamp(min=1e-6)

    def _boundary_loss(self, pred_traj, centerline):
        """
        Centerline-based lateral violation penalty (nearest-point matching).

        pred_traj:  (B, T, 2) ego-frame  — 시간 0.1초 간격 점
        centerline: (B, T, 3) [x, y, yaw] ego-frame — 공간 2m 간격 점

        pred[i]와 centerline[i]는 종방향 위치가 다르므로(시간 vs 공간 간격),
        같은 인덱스끼리 비교하면 코너에서 틀린 yaw로 투영돼 부정확하다.
        각 pred 점에 대해 '최근접 centerline 점'을 찾아 그 점의 yaw로 횡거리를
        계산해 종방향 어긋남과 무관하게 트랙 이탈량을 측정한다.
        """
        centerline = centerline.float()
        cx   = centerline[:, :, 0]   # (B, Tc)
        cy   = centerline[:, :, 1]
        cyaw = centerline[:, :, 2]

        px = pred_traj[:, :, 0]      # (B, Tp)
        py = pred_traj[:, :, 1]

        # pred[b,i] ↔ centerline[b,j] 거리행렬 → 최근접 j 선택
        ddx   = px.unsqueeze(2) - cx.unsqueeze(1)   # (B, Tp, Tc)
        ddy   = py.unsqueeze(2) - cy.unsqueeze(1)
        dist2 = ddx ** 2 + ddy ** 2
        jstar = dist2.argmin(dim=2)                 # (B, Tp) 최근접 centerline 인덱스

        # 최근접 centerline 점의 (x, y, yaw) gather
        cx_n   = torch.gather(cx,   1, jstar)       # (B, Tp)
        cy_n   = torch.gather(cy,   1, jstar)
        cyaw_n = torch.gather(cyaw, 1, jstar)

        dx = px - cx_n
        dy = py - cy_n
        e_lat = (-torch.sin(cyaw_n) * dx + torch.cos(cyaw_n) * dy).abs()

        # MPC soft constraint 방식 (mpc_race_controller_track.py:229):
        #   최근접 centerline 점 기준 e_lat → violation = max(|e_lat| - limit, 0)
        # loss 스케일 통일: lateral_limit로 정규화 ([0,1] 스케일)
        violation = torch.clamp(e_lat - self.lateral_limit, min=0.0) / self.lateral_limit
        return (violation ** 2).mean()

    # ──────────────────────────────────────────────────────────────────
    def _step(self, batch):
        u_inter, traj_inter, traj_final, u_final, weighted_pert, weights = self(batch)

        # Phase-1 = MPC 모방 anchor (action=mpc_controls, traj=mpc_trajectory)
        # Phase-2 = consequence refine (traj=waypoints 실제주행) + improvement
        gt_ak       = batch.get("mpc_controls")    # (B, T, 2) MPC action [a, δ]
        gt_traj_mpc = batch.get("mpc_trajectory")  # (B, T, 2) MPC 예측 궤적 (Phase-1 target)
        gt_traj_wp  = batch.get("waypoints")       # (B, T, 2) 실제 주행 궤적 (Phase-2 target)

        zero = torch.tensor(0.0, device=self.device)
        if gt_ak is None:
            return None
        gt_ak = gt_ak.float()

        # NPC 있는 프레임 가중치 (회피 학습 강조 — NPC프레임이 ~2%라 묻힘)
        #   idxs>0 = 객체(NPC) 존재. NPC 프레임 traj loss를 npc_weight배.
        if self.npc_weight > 1.0 and "idxs" in batch:
            has_npc  = (batch["idxs"] > 0).any(dim=1).float()        # (B,)
            sample_w = 1.0 + (self.npc_weight - 1.0) * has_npc        # NPC=npc_weight, 그외=1
        else:
            sample_w = None

        route = batch.get("route")   # raceline — cross-track 분해 기준

        # ── Phase-1: action proposal + traj anchor (MPC 모방) ──────────
        la_i, lk_i, loss_inter_action = self._ak_loss(u_inter, gt_ak)
        if gt_traj_mpc is not None:
            loss_inter_traj = self._traj_loss(traj_inter, gt_traj_mpc, route=route, sample_w=sample_w)
        else:
            loss_inter_traj = zero

        # ── Phase-2: action anchor + traj consequence (실제 주행) ───────
        la_f, lk_f, loss_final_action = self._ak_loss(u_final, gt_ak)
        if gt_traj_wp is not None:
            loss_final_traj = self._traj_loss(traj_final, gt_traj_wp, route=route, sample_w=sample_w)
        else:
            loss_final_traj = zero

        # ── L_improve: final이 inter보다 action error 크면 penalty ──────
        #   Phase-2가 inter를 망치지(조향 깎지) 못하게 강제. err_inter.detach()로
        #   Phase-2(final)만 압박. a/δ는 단위 정규화해 같은 스케일에서 비교.
        err_inter = (self.a_weight * F.smooth_l1_loss(u_inter[..., 0]/A_MAX, gt_ak[..., 0]/A_MAX, reduction='none')
                   + self.k_weight * F.smooth_l1_loss(u_inter[..., 1]/D_MAX, gt_ak[..., 1]/D_MAX, reduction='none'))
        err_final = (self.a_weight * F.smooth_l1_loss(u_final[..., 0]/A_MAX, gt_ak[..., 0]/A_MAX, reduction='none')
                   + self.k_weight * F.smooth_l1_loss(u_final[..., 1]/D_MAX, gt_ak[..., 1]/D_MAX, reduction='none'))
        loss_improve = torch.clamp(err_final - err_inter.detach() + self.improve_margin, min=0.0).mean()

        # ── boundary / smooth ──────────────────────────────────────────
        centerline = batch.get("centerline")
        loss_boundary = self._boundary_loss(traj_final, centerline) if centerline is not None else zero
        loss_smooth   = ((weighted_pert[:, 1:] - weighted_pert[:, :-1]) ** 2).mean()

        loss_all = (
            self.inter_weight      * loss_inter_action   # Phase-1 action
            + self.inter_traj_weight * loss_inter_traj   # Phase-1 traj anchor (약함)
            + self.final_weight    * loss_final_action   # Phase-2 action
            + self.traj_weight     * loss_final_traj     # Phase-2 traj (consequence)
            + self.improve_weight  * loss_improve        # Phase-2 ≥ Phase-1 강제
            + self.boundary_weight * loss_boundary       # 안전성
            + self.smooth_weight   * loss_smooth         # 보정 smooth
        )

        # ── M2: consequence-aware selection ─────────────────────────────
        #   softmax weight가 "충돌 적고 전진하는" 후보로 쏠리게 강제 (NPC 프레임만).
        #   후보를 u_inter+perturbation으로 재-rollout(model.forward와 동일 식) → score.
        loss_cons = zero
        if self.consequence_weight > 0 and "idxs" in batch:
            has_npc = (batch["idxs"] > 0).any(dim=1)
            if has_npc.any():
                cf = rollout_candidates(u_inter, self.model.perturbations,
                                        batch["input_ego_speed"], batch.get("input_Fyf"))
                score = consequence_score(cf, batch, self.w_col, self.w_prog, self.safe_r,
                                          self.m2_beta, self.m2_wbnd, self.lateral_limit)
                loss_cons = selection_loss(weights, score, has_npc)
                loss_all = loss_all + self.consequence_weight * loss_cons

        return {
            "la_i": la_i, "lk_i": lk_i, "la_f": la_f, "lk_f": lk_f,
            "inter_action": loss_inter_action, "inter_traj": loss_inter_traj,
            "final_action": loss_final_action, "final_traj": loss_final_traj,
            "improve": loss_improve, "boundary": loss_boundary, "smooth": loss_smooth,
            "consequence": loss_cons,
            "loss_all": loss_all,
            "traj_final": traj_final, "gt_traj": gt_traj_wp,
        }

    # ──────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _steering_metrics(self, batch):
        """
        코너 샘플(|GT δ|>0.1)에서 조향 품질 지표 — t=0(closed-loop에 실제 적용되는 제어)만.
        closed-loop는 매 스텝 t=0 제어만 쓰므로, 전체 T 평균이 아니라 t=0으로 측정해야
        실제 주행 성능을 반영한다 (전체 T 평균은 t=0을 과대평가함).

        반환:
          ratio_inter/final: |pred δ| / |GT δ|  (1.0=GT만큼, <1=under-steer)
          sign_match:        좌/우 방향 일치율
          corr_inter:        GT δ와 pred δ의 상관 (방향 정합도)
        """
        gt_ak = batch.get("mpc_controls")
        if gt_ak is None:
            return None
        u_inter, _, _, u_final, _, _ = self(batch)

        # t=0만: closed-loop에 실제 적용되는 첫 스텝 제어 (물리 단위 rad)
        gt_d = gt_ak[:, 0, 1].float()      # (B,) GT delta [rad, 물리]
        in_d = u_inter[:, 0, 1]            # Phase-1 delta [rad, 물리]
        fn_d = u_final[:, 0, 1]            # Phase-1+2 delta [rad, 물리]

        mask = gt_d.abs() > 0.1            # t=0이 코너인 샘플만
        if mask.sum() < 2:
            return None
        gt_m, in_m, fn_m = gt_d[mask], in_d[mask], fn_d[mask]

        ratio_inter = in_m.abs().mean() / torch.clamp(gt_m.abs().mean(), min=1e-6)
        ratio_final = fn_m.abs().mean() / torch.clamp(gt_m.abs().mean(), min=1e-6)
        sign_match  = (torch.sign(gt_m) == torch.sign(in_m)).float().mean()

        a = gt_m - gt_m.mean()
        b = in_m - in_m.mean()
        corr_inter = (a * b).sum() / torch.clamp(a.norm() * b.norm(), min=1e-6)

        # final − inter 조향 크기 차이 (t=0 코너):
        #   양수 = Phase-2가 조향을 키움(개선), 음수 = 깎음(악화, 지금까지의 문제)
        mag_correction = (fn_m.abs() - in_m.abs()).mean()

        return ratio_inter, ratio_final, sign_match, corr_inter, mag_correction

    # ──────────────────────────────────────────────────────────────────
    def _log_traj_viz(self, traj_final, gt_traj, centerline=None):
        pred = traj_final[0].detach().cpu().numpy()   # (T, 2)
        gt   = gt_traj[0].detach().cpu().numpy()      # (T, 2)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(gt[:, 0],   gt[:, 1],   "g-o", markersize=3, label="GT")
        ax.plot(pred[:, 0], pred[:, 1], "b-o", markersize=3, label="pred")

        if centerline is not None:
            cl = centerline[0].detach().cpu().numpy()  # (T, 3)
            ax.plot(cl[:, 0], cl[:, 1], "k--", alpha=0.5, label="centerline")

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        ax.legend()
        ax.set_title(f"Trajectory — Epoch {self.current_epoch}")

        self.logger.experiment.log(
            {"traj_viz": wandb.Image(fig), "trainer/global_step": self.global_step}
        )
        plt.close(fig)

    # ──────────────────────────────────────────────────────────────────
    def training_step(self, batch, batch_idx):
        out = self._step(batch)
        if out is None:
            return None
        loss_all = out["loss_all"]

        if batch_idx == 0:
            # epoch 0 첫 배치를 고정 샘플로 저장
            if self.viz_batch is None:
                self.viz_batch = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                                  for k, v in batch.items()}

            if self.current_epoch % 5 == 0:
                print(f"\n[EPOCH {self.current_epoch}] CF-KIST loss breakdown")
                print(f"  inter    — a: {out['la_i'].item():.4f}  δ: {out['lk_i'].item():.5f}")
                print(f"  inter_tj — {out['inter_traj'].item():.4f}  (MPC 모방)")
                print(f"  final    — a: {out['la_f'].item():.4f}  δ: {out['lk_f'].item():.5f}")
                print(f"  final_tj — {out['final_traj'].item():.4f}  (실제주행)")
                print(f"  improve  — {out['improve'].item():.5f}")
                print(f"  boundary — {out['boundary'].item():.5f}")
                print(f"  conseq   — {out['consequence'].item():.5f}  (M2 후보선택)")
                print(f"  total    — {loss_all.item():.4f}")

                # 고정 샘플로 시각화
                viz = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                       for k, v in self.viz_batch.items()}
                with torch.no_grad():
                    _, _, viz_traj, _, _, _ = self(viz)
                viz_gt = self.viz_batch.get("waypoints")
                viz_cl = self.viz_batch.get("centerline")
                if viz_gt is not None:
                    self._log_traj_viz(viz_traj, viz_gt.to(self.device),
                                       viz_cl.to(self.device) if viz_cl is not None else None)

        bs  = self.cfg_train.batch_size
        syn = self.cfg.gpus > 1
        self.log("train/loss_inter_action", out["inter_action"], on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_inter_traj",   out["inter_traj"],   on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_final_action", out["final_action"], on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_final_traj",   out["final_traj"],   on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_improve",      out["improve"],      on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_boundary",     out["boundary"],     on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_all",          loss_all,            on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)

        return loss_all

    def validation_step(self, batch, batch_idx):
        out = self._step(batch)
        if out is None:
            return None
        loss_all = out["loss_all"]

        bs  = self.cfg_train.batch_size
        syn = self.cfg.gpus > 1
        self.log("val/loss_inter_action", out["inter_action"], on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_inter_traj",   out["inter_traj"],   on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_final_action", out["final_action"], on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_final_traj",   out["final_traj"],   on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_improve",      out["improve"],      on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val_loss_all",          loss_all,            on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)

        # ── 조향 품질 metric (covariate shift 조기 감지, 추론 없이) ──────
        #   steer_ratio: 47%→100%로 오르면 under-steering 해소 신호
        sm = self._steering_metrics(batch)
        if sm is not None:
            ratio_i, ratio_f, sign_i, corr_i, mag_corr = sm
            # t=0 코너 기준 (closed-loop 실제 적용 제어)
            self.log("val/steer_ratio_inter", ratio_i,  on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)
            self.log("val/steer_ratio_final", ratio_f,  on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)
            self.log("val/steer_sign_match",  sign_i,   on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
            self.log("val/steer_corr_inter",  corr_i,   on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
            # final−inter 조향크기 차이: 양수=Phase-2 개선, 음수=깎음
            self.log("val/steer_final_minus_inter", mag_corr, on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)

        return {"val_loss": loss_all}

    def on_after_backward(self):
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg_train.grad_norm_clip
        )
