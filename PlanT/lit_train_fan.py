#!/usr/bin/env python
"""
부채꼴 학습 — Phase-1 frozen(h0cross) + Phase-2(부채꼴 선택)만 consequence loss로.
  model: KIST_Fan, lit: LitFan
  warm-start: h0cross → Phase-1/BERT/traj_gru 로드 (fan_score만 새로)
  freeze: 상위층(split_layer~) + traj_gru + fan_score 만 학습

사용:
  WARM_CKPT=<h0cross> SEED=fan1 CHECKPOINT_ADDON=fan \
  DS=...object_v2 python lit_train_fan.py model=PlanT_fan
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
from lit_module_fan import LitFan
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
        name="fan_" + os.environ.get("CHECKPOINT_ADDON", "") + "_" + str(seed),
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
    checkpoint_callback.CHECKPOINT_NAME_LAST = f"last_fan_{seed}"
    early = pl.callbacks.EarlyStopping(monitor="val_loss_all", patience=10,
                                       min_delta=1e-4, mode="min", check_on_train_epoch_end=False)

    cache_tr = Manager().dict() if cfg.use_caching else None
    cache_va = Manager().dict() if cfg.use_caching else None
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

    model = LitFan(cfg=cfg)

    # ── warm-start: phase1v3(nogru)/h0cross(CF) → Phase-1(BERT+intermediate_head=follower).
    #    구조 다른 체크포인트 대비 ★shape 맞는 키만★ 로드 (nogru엔 traj_gru無, final_head 2 vs 7).
    #    traj_gru+fan_score는 Phase-2 신규(학습). 토큰화 nogru==CF 검증됨.
    warm = os.environ.get("WARM_CKPT")
    if warm:
        raw = torch.load(warm, map_location="cpu", weights_only=False)["state_dict"]
        src = {k[6:]: v for k, v in raw.items() if k.startswith("model.")}
        tgt = model.model.state_dict()
        sd = {k: v for k, v in src.items() if k in tgt and v.shape == tgt[k].shape}
        skipped = [k for k in src if k not in sd]
        miss, unexp = model.model.load_state_dict(sd, strict=False)
        new_p2 = [k for k in miss if "traj_gru" in k or "fan_score" in k]
        print(f"[warm-start] {warm}")
        print(f"  loaded {len(sd)}/{len(tgt)} keys (follower=BERT+intermediate_head)")
        print(f"  skipped(구조불일치)={skipped}  Phase-2신규(random,학습)={len(new_p2)}키")

    # ── Phase-1 freeze — 상위층(Phase-2)+traj_gru+fan_score 만 학습 ──
    if os.environ.get("FREEZE_PHASE1", "1") == "1":
        m = model.model
        for p in m.parameters():
            p.requires_grad = False
        for layer in m.model.encoder.layer[m.split_layer:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in m.traj_gru.parameters():
            p.requires_grad = True
        for p in m.fan_score.parameters():
            p.requires_grad = True
        n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"[freeze] Phase-1(follower) frozen, Phase-2(상위층+traj_gru+fan_score)만 학습: {n_tr/1e6:.1f}M trainable")

    trainer = Trainer(callbacks=[checkpoint_callback, early], accelerator="gpu", devices=1,
                      logger=wandblogger, log_every_n_steps=2, check_val_every_n_epoch=5,
                      limit_val_batches=0.25, max_epochs=cfg.model.training.max_epochs)
    torch.set_float32_matmul_precision("medium")
    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
