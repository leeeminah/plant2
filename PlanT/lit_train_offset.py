#!/usr/bin/env python
"""
통합 학습 — 예전 lit_train_race_cf.py 와 ★같은 방식★ (hydra, 전체 데이터, joint).
  모델: KIST_Offset (Phase-1 control + Phase-2 offset selector)
  라벨: precompute_offset_labels.py 의 horizon offset (env OFFSET_LABELS)
  warm-start: h0cross (env WARM_CKPT) → Phase-1/BERT/traj_gru 로드, offset head만 새로
  balanced sampler: 희소 offset oversample (config use_sampler)

사용:
  OFFSET_LABELS=labels_all.pt WARM_CKPT=<h0cross> SEED=offset1 \
  DS=...object_v2 python lit_train_offset.py model=PlanT_offset
"""
import os
import hydra
from omegaconf import OmegaConf
from multiprocessing import Manager

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning import Trainer
from torch.utils.data import DataLoader

from util.logging import setup_logging
from lit_module_offset import LitOffset
from lit_module_counterfactual import LitKIST_CF        # warm-start state 추출용
from dataset_race_ak import generate_batch, PlanTDataset


@hydra.main(config_path="config", config_name="config")
def main(cfg):
    print(OmegaConf.to_yaml(cfg))
    seed = os.environ.get("SEED", "1")
    try:
        seed_int = int(str(seed).replace("_", ""))
    except ValueError:
        seed_int = abs(hash(seed)) % 100000
    pl.seed_everything(seed_int)
    setup_logging(cfg)

    wandblogger = WandbLogger(
        project=cfg.exp_folder_name,
        name="offset_" + os.environ.get("CHECKPOINT_ADDON", "") + "_" + str(seed),
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        entity="minah19747-kookmin-university", save_dir="/workspace/wandb",
    )

    out_path = "{epoch:03d}_" + (os.environ.get("CHECKPOINT_ADDON", "") + "_" if
                                 os.environ.get("CHECKPOINT_ADDON") else "") + str(seed)
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=10, monitor="val_loss_all", mode="min",
        dirpath=os.path.join(cfg.user.working_dir, "PlanT/checkpoints"),
        filename=out_path + "_{val_loss_all:.4f}", save_last=True,
        every_n_epochs=1, save_on_train_epoch_end=False)
    checkpoint_callback.CHECKPOINT_NAME_LAST = f"last_offset_{seed}"
    early = pl.callbacks.EarlyStopping(monitor="val_loss_all", patience=10,
                                       min_delta=1e-4, mode="min", check_on_train_epoch_end=False)

    cache_tr = Manager().dict() if cfg.use_caching else None
    cache_va = Manager().dict() if cfg.use_caching else None
    # ★object_v2 그대로★ — offset GT는 lit이 NPC박스로 on-the-fly 계산 (라벨파일/precompute 불필요)
    train_ds = PlanTDataset(os.environ["DS"], cfg, shared_dict=cache_tr, split="train")
    val_ds = PlanTDataset(os.environ["DS"], cfg, shared_dict=cache_va, split="val")

    nw = cfg.model.training.num_workers
    train_loader = DataLoader(train_ds, shuffle=True, pin_memory=True,
                              batch_size=cfg.model.training.batch_size, collate_fn=generate_batch,
                              num_workers=nw, persistent_workers=nw > 0,
                              prefetch_factor=4 if nw > 0 else None)
    nw_val = min(4, nw)
    val_loader = DataLoader(val_ds, shuffle=False, pin_memory=True,
                            batch_size=cfg.model.training.batch_size, collate_fn=generate_batch,
                            num_workers=nw_val, persistent_workers=False,
                            prefetch_factor=4 if nw_val > 0 else None)

    model = LitOffset(cfg=cfg)

    # ── warm-start: h0cross → Phase-1/BERT/traj_gru 로드 (offset_score만 새로) ──
    warm = os.environ.get("WARM_CKPT")
    if warm:
        sd = LitKIST_CF.load_from_checkpoint(warm, map_location="cpu").model.state_dict()
        miss, unexp = model.model.load_state_dict(sd, strict=False)
        print(f"[warm-start] {warm}\n  loaded h0cross. missing(new)={list(miss)} unexpected={list(unexp)}")

    # ★Phase-1(follower) freeze★ — joint 학습이 follower 망가뜨림(복귀실패) → h0cross 그대로 유지.
    #   학습 = Phase-2(상위층+traj_gru+offset_score)만. (FREEZE_PHASE1=0 이면 joint)
    if os.environ.get("FREEZE_PHASE1", "1") == "1":
        m = model.model
        for p in m.parameters():
            p.requires_grad = False
        for layer in m.model.encoder.layer[m.split_layer:]:     # 상위층 = Phase-2
            for p in layer.parameters():
                p.requires_grad = True
        for p in m.traj_gru.parameters():
            p.requires_grad = True
        for p in m.offset_score.parameters():
            p.requires_grad = True
        n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"[freeze] Phase-1 frozen=h0cross, Phase-2만 학습: {n_tr/1e6:.1f}M trainable")

    trainer = Trainer(callbacks=[checkpoint_callback, early], accelerator="gpu", devices=1,
                      logger=wandblogger, log_every_n_steps=2, check_val_every_n_epoch=5,
                      limit_val_batches=0.25, max_epochs=cfg.model.training.max_epochs)
    torch.set_float32_matmul_precision("medium")
    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
