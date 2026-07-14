
import logging
import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import MultiStepLR

from model_race_nogru import KIST

logger = logging.getLogger(__name__)


class LitHFLM(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()

        self.cfg = cfg
        self.cfg_train = self.cfg.model.training
        self.model = KIST(self.cfg.model.network, self.cfg)

        # [a, κ] per-dimension weights (단위 차이 보정)
        self.a_weight = self.cfg.model.get("a_loss_weight",     1.0)
        self.k_weight = self.cfg.model.get("delta_loss_weight", 20.0)

        # 3-phase loss weights
        self.inter_weight    = self.cfg.model.get("inter_loss_weight",    0.5)
        self.traj_weight     = self.cfg.model.get("traj_loss_weight",     1.0)
        self.final_weight    = self.cfg.model.get("final_loss_weight",    1.0)
        self.boundary_weight = self.cfg.model.get("boundary_loss_weight", 0.3)
        self.lateral_limit   = self.cfg.model.get("lateral_limit",        3.0)
        # ★제어 GT(mpc_controls)는 MPC horizon까지만 진짜, 이후 padding★ → control loss는 앞 n만
        #   (wps_len>MPC horizon 인 long-horizon용. None이면 전체 = 기존동작)
        self.mpc_ctrl_len    = self.cfg.model.get("mpc_ctrl_len",         None)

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

    def _ak_loss(self, pred, gt, w=None):
        """[a, κ] 예측 vs GT.
        accel: 일반 평균 (이미 GT와 일치).
        δ:     w(=overtake_weight, NPC 근접) 있으면 per-sample 가중평균 → NPC프레임 swerve commit 강제.
        """
        gt = gt.float()
        loss_a = F.smooth_l1_loss(pred[..., 0], gt[..., 0])
        if w is not None:
            lk    = F.smooth_l1_loss(pred[..., 1], gt[..., 1], reduction="none")  # (B, T)
            lk_pf = lk.mean(dim=1)                                                 # (B,)
            w     = w.to(lk_pf.dtype)
            loss_k = (w * lk_pf).sum() / w.sum().clamp_min(1e-6)                   # δ만 가중평균
        else:
            loss_k = F.smooth_l1_loss(pred[..., 1], gt[..., 1])
        return loss_a, loss_k, self.a_weight * loss_a + self.k_weight * loss_k

    def _boundary_loss(self, pred_traj, centerline):
        """
        pred_traj:  (B, T, 2) kinematic layer 출력 (ego frame)
        centerline: (B, T, 3) centerline (x, y, yaw) in ego frame — MPC와 동일 기준
        returns:    scalar — lateral violation penalty
        """
        centerline = centerline.float()
        cx   = centerline[:, :, 0]          # (B, T)
        cy   = centerline[:, :, 1]          # (B, T)
        cyaw = centerline[:, :, 2]          # (B, T)

        # MPC와 동일한 횡방향 오차 공식
        dx    = pred_traj[:, :, 0] - cx
        dy    = pred_traj[:, :, 1] - cy
        e_lat = (-torch.sin(cyaw) * dx + torch.cos(cyaw) * dy).abs()   # (B, T)

        violation = torch.clamp(e_lat - self.lateral_limit, min=0.0)
        return (violation ** 2).mean()

    def _step(self, batch):
        pred_inter, pred_traj, pred_final, _ = self(batch)

        gt_ak   = batch.get("mpc_controls")    # (B, T, 2)
        gt_traj = batch.get("mpc_trajectory")  # (B, T, 2) ego frame
        route   = batch.get("route")           # (B, T, 2) ego frame

        if gt_ak is None:
            zero = torch.tensor(0.0, device=self.device)
            return zero, zero, zero, zero, zero, zero, zero, zero, None, None, None

        w = batch.get("overtake_weight")   # (B,) NPC 근접 δ-가중치 (없으면 None)
        # ★control loss는 앞 n_ctrl(진짜 MPC)만★ — 이후 mpc_controls는 padding이라 제외 (traj loss가 감독)
        n_ctrl = self.mpc_ctrl_len if self.mpc_ctrl_len else gt_ak.shape[1]
        gt_c = gt_ak[:, :n_ctrl]
        if pred_inter is not None:
            loss_a_inter, loss_k_inter, loss_ak_inter = self._ak_loss(pred_inter[:, :n_ctrl], gt_c, w)
        else:  # single_stage: inter head 없음 → inter loss 0
            zero = torch.tensor(0.0, device=self.device)
            loss_a_inter = loss_k_inter = loss_ak_inter = zero
        loss_a_final, loss_k_final, loss_ak_final = self._ak_loss(pred_final[:, :n_ctrl], gt_c, w)

        if gt_traj is not None:
            loss_traj = F.smooth_l1_loss(pred_traj, gt_traj.float())
        else:
            loss_traj = torch.tensor(0.0, device=self.device)

        centerline = batch.get("centerline")
        if centerline is not None:
            loss_boundary = self._boundary_loss(pred_traj, centerline)
        else:
            loss_boundary = torch.tensor(0.0, device=self.device)

        loss_all = (
            self.inter_weight    * loss_ak_inter
            + self.traj_weight   * loss_traj
            + self.final_weight  * loss_ak_final
            + self.boundary_weight * loss_boundary
        )

        # ── NPC commit 메트릭 (학습 중 실시간 모니터) ──────────────────
        #   NPC 근접+swerve 프레임에서:
        #     npc_commit     = pred_final δ / GT δ   (t=0)  → 조향 commit % (18%→오르면 처방 효과)
        #     npc_traj_pred  = 예측궤적 끝점 |y|             → 회피로 궤적이 휜 양
        #     npc_traj_gt    = GT궤적 끝점 |y|               → 정답 회피량 (비교 기준)
        npc_commit = npc_traj_pred = npc_traj_gt = None
        if w is not None:
            gd0 = gt_ak[:, 0, 1].abs()
            npc_mask = (w > 1.0) & (gd0 > 0.04)
            if npc_mask.any():
                npc_commit = (pred_final[npc_mask, 0, 1].abs().mean()
                              / gd0[npc_mask].mean().clamp_min(1e-6))
                npc_traj_pred = pred_traj[npc_mask, -1, 1].abs().mean()
                if gt_traj is not None:
                    npc_traj_gt = gt_traj[npc_mask, -1, 1].abs().float().mean()

        return (loss_a_inter, loss_k_inter, loss_a_final, loss_k_final, loss_traj,
                loss_ak_final, loss_boundary, loss_all,
                npc_commit, npc_traj_pred, npc_traj_gt)

    def training_step(self, batch, batch_idx):
        la_i, lk_i, la_f, lk_f, lt, lf, lb, loss_all, npc_commit, npc_tp, npc_tg = self._step(batch)

        if batch_idx == 0 and self.current_epoch % 5 == 0:
            print(f"\n[EPOCH {self.current_epoch}] Loss breakdown")
            print(f"  inter    — a: {la_i.item():.4f}  δ: {lk_i.item():.5f}")
            print(f"  traj     — xy: {lt.item():.4f}")
            print(f"  final    — a: {la_f.item():.4f}  δ: {lk_f.item():.5f}")
            print(f"  boundary — {lb.item():.5f}")
            print(f"  total: {loss_all.item():.4f}")
            if npc_commit is not None:
                print(f"  ★ NPC commit: δ {npc_commit.item()*100:.0f}% of GT  |  "
                      f"회피궤적 모델 {npc_tp.item():.2f}m vs GT {npc_tg.item():.2f}m")

        bs  = self.cfg_train.batch_size
        syn = self.cfg.gpus > 1
        self.log("train/loss_inter",    self.inter_weight * (self.a_weight * la_i + self.k_weight * lk_i),
                 on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_traj",     lt,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_final",    lf,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_boundary", lb,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_all",      loss_all, on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)
        if npc_commit is not None:
            self.log("train/npc_commit",   npc_commit, on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
            self.log("train/npc_traj_pred", npc_tp,    on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
            self.log("train/npc_traj_gt",   npc_tg,    on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)

        return loss_all

    def validation_step(self, batch, batch_idx):
        la_i, lk_i, la_f, lk_f, lt, lf, lb, loss_all, npc_commit, npc_tp, npc_tg = self._step(batch)

        bs  = self.cfg_train.batch_size
        syn = self.cfg.gpus > 1
        self.log("val/loss_inter",    self.inter_weight * (self.a_weight * la_i + self.k_weight * lk_i),
                 on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_traj",     lt,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_final",    lf,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_boundary", lb,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val_loss_all",      loss_all, on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)
        if npc_commit is not None:
            # NPC commit %를 progress bar에 띄워 실시간 모니터 (18%→오르나)
            self.log("val/npc_commit",    npc_commit, on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)
            self.log("val/npc_traj_pred", npc_tp,     on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
            self.log("val/npc_traj_gt",   npc_tg,     on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)

        # 회피 궤적이 휘는지 그림으로 (5 epoch마다, 첫 배치의 NPC 프레임)
        if batch_idx == 0 and self.current_epoch % 5 == 0:
            try:
                self._log_npc_traj_viz(batch)
            except Exception as e:
                logger.warning("npc traj viz 실패: %s", e)

        return {"val_loss": loss_all}

    @torch.no_grad()
    def _log_npc_traj_viz(self, batch):
        """NPC 프레임에서 예측궤적이 회피로 휘는지 시각화 → wandb 이미지."""
        w = batch.get("overtake_weight")
        if w is None or not (w > 1.0).any():
            return
        b = int(torch.argmax(w).item())   # NPC 가장 가까운 샘플
        pred_inter, pred_traj, pred_final, _ = self(batch)
        pr = pred_traj[b].detach().cpu().numpy()          # (T,2) 예측궤적
        gt = batch["mpc_trajectory"][b].detach().cpu().numpy()
        rt = batch["route"][b].detach().cpu().numpy()     # nominal route

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import wandb
        fig, ax = plt.subplots(figsize=(5, 6))
        ax.plot(rt[:, 1], rt[:, 0], "k--", alpha=0.4, label="route(nominal)")
        ax.plot(gt[:, 1], gt[:, 0], "g-o", ms=3, label="GT(회피)")
        ax.plot(pr[:, 1], pr[:, 0], "b-o", ms=3, label="pred")
        # NPC 위치 (x_objs/idxs로 b번째 샘플의 객체)
        try:
            idxs = batch["idxs"][b]
            objs = batch["x_objs"][idxs.long()]
            for o in objs:
                if o[0] == 1.0 and o[1] > 0:   # car, 전방
                    ax.scatter(o[2].item(), o[1].item(), c="r", s=120, marker="s", label="NPC", zorder=5)
        except Exception:
            pass
        ax.set_xlabel("lateral y (m)"); ax.set_ylabel("forward x (m)")
        ax.invert_xaxis(); ax.legend(); ax.set_title(f"epoch {self.current_epoch} — 회피궤적")
        self.logger.experiment.log({"npc_traj": wandb.Image(fig), "epoch": self.current_epoch})
        plt.close(fig)

    def on_after_backward(self):
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg_train.grad_norm_clip
        )
