"""
HFLM (object) 학습 엔트리 — 장애물/NPC 있는 경우, 접근 B [(a, κ), 롤아웃 제거]
────────────────────────────────────────────────────────────────────────
모델 : model_race.py  HFLM  (단일 BERT → control_generator[0]=a, [1]=κ 사용)
모듈 : lit_module_race_obj_ak.py  LitHFLM  ((a,κ) smooth_l1+mse, ★롤아웃 없음★)
데이터: dataset_race_obj_ak.py  PlanTDataset  (route + ego/target_speed + object 토큰,
        mpc_controls=[accelerations, curvatures])

★ 설계 ★
  - 출력 = (가속 a, 곡률 κ) 2차원.  손실 = acc_w·smooth_l1(a) + curv_w·mse(κ).
  - kinematic 롤아웃 궤적손실 / consistency check 전부 제거 (사용자 요청).
  - object 토큰은 dataset_race_obj_ak.py 가 emit → HFLM.forward 가 자동 사용.

실행:
  export SEED=3
  export CHECKPOINT_ADDON="obj_ak"
  export DS=/workspace/plant2/carla_garage/mpc_plant_dataset_track01_object_amg_194KM
  python -u "lit_train_race(object).py"

주의:
  - GT (a, κ)는 mpc_gt의 accelerations/curvatures (AMG 셋에 존재 확인됨).
  - 정규화 스케일 acc/8.0, κ/0.03 (lit_module_race_obj_ak.py).
  - 대용량 셋이라 RAM 캐싱은 OFF(shared_dict=None) — OOM 방지.
"""

import os
import random
import string
import hydra
from pathlib import Path
from omegaconf import OmegaConf

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger, WandbLogger, TensorBoardLogger
from pytorch_lightning import Trainer
import wandb

from util.logging import setup_logging, sync_wandb
from lit_module_race_obj_ak import LitHFLM        # (a,κ) 예측, ★롤아웃 제거★

from dataset_race_obj_ak import generate_batch    # x_objs / idxs 배치화
from dataset_race_obj_ak import PlanTDataset      # object 토큰 + mpc_controls=[a,κ] emit
from torch.utils.data import DataLoader

@hydra.main(config_path=f"config", config_name="config")
def main(cfg):

    # print config
    print(OmegaConf.to_yaml(cfg))

    # setup debug mode
    overfit = 0.0
    if cfg.debug:
        os.environ["WANDB_MODE"] = "offline"
        cfg.expname = "debug"
        overfit = 5

    if cfg.overfit > 0:
        overfit = cfg.overfit

    # 대용량 AMG object 셋 → RAM 캐싱 OFF (OOM 방지). 켜려면 Manager().dict()로 교체.
    shared_dict = None

    if cfg.gpus > 1:
        os.environ["WANDB_MODE"] = "offline"

    # setup logging
    seed = os.environ["SEED"]
    print("The current seed is"+str(seed))
    pl.seed_everything(int(seed))
    setup_logging(cfg)

    # setup lightning logger
    wandblogger = WandbLogger(
        project=cfg.exp_folder_name,
        name="PlanT_2_obj_" + os.environ.get("CHECKPOINT_ADDON", "") + "_" + str(seed),
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        entity="minah19747-kookmin-university",
        save_dir="/workspace/wandb"
    )

    # resume training
    resume_path = cfg.resume_path
    if os.path.exists(resume_path) and cfg.resume:
        resume_path = resume_path
    else:
        resume_path = None

    out_path = "{epoch:03d}_"
    if addon := os.environ.get("CHECKPOINT_ADDON"):
        out_path += addon + "_"
    out_path += str(seed)

    print("Checkpoint path: "+os.path.join(cfg.user.working_dir, "PlanT/checkpoints",out_path))

    # Checkpoint callback (val_loss 기준)
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=10,
        monitor='val_loss_all',
        mode='min',
        dirpath=os.path.join(cfg.user.working_dir, "PlanT/checkpoints"),
        filename=out_path + '_{val_loss_all:.4f}',
        save_last=True,
        every_n_epochs=1,
        save_on_train_epoch_end=False
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = f"last_{seed}"

    # Early stopping
    early_stop_callback = pl.callbacks.EarlyStopping(
        monitor='val_loss_all',
        patience=10,  # 10 epoch 개선 없으면 중단
        mode='min',
        verbose=True,
        check_on_train_epoch_end=False,
    )

    # Train dataset (object 토큰 포함)
    train_dataset = PlanTDataset(
        os.environ.get('DS'),
        cfg,
        shared_dict=shared_dict,
        split='train'
    )

    # Val dataset
    val_dataset = PlanTDataset(
        os.environ.get('DS'),
        cfg,
        shared_dict=shared_dict,
        split='val'
    )

    # Train dataloader (persistent_workers + prefetch로 GPU 굶지 않게)
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        pin_memory=True,
        batch_size=cfg.model.training.batch_size,
        collate_fn=generate_batch,
        num_workers=cfg.model.training.num_workers,
        persistent_workers=cfg.model.training.num_workers > 0,
        prefetch_factor=6 if cfg.model.training.num_workers > 0 else None,
    )

    # Val dataloader
    nw_val = min(4, cfg.model.training.num_workers)
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        pin_memory=True,
        batch_size=cfg.model.training.batch_size,
        collate_fn=generate_batch,
        num_workers=nw_val,
        persistent_workers=False,
        prefetch_factor=4 if nw_val > 0 else None,
    )

    GPT_model = LitHFLM(cfg=cfg)

    callbacks = [checkpoint_callback, early_stop_callback]

    if cfg.gpus > 1:
        replace_sampler_ddp = not cfg.custom_sampler
        trainer = Trainer(
            callbacks=callbacks,
            accelerator="gpu",
            devices=cfg.gpus,
            strategy="ddp",
            log_every_n_steps=5,
            check_val_every_n_epoch=1,
            max_epochs=cfg.model.training.max_epochs,
            overfit_batches=overfit,
        )
    else:
        trainer = Trainer(
            callbacks=callbacks,
            accelerator="gpu",
            devices=1,
            logger=wandblogger,
            log_every_n_steps=2,
            check_val_every_n_epoch=1,
            limit_val_batches=1.0,
            max_epochs=cfg.model.training.max_epochs,
            overfit_batches=overfit,
        )

    torch.set_float32_matmul_precision('medium')

    trainer.fit(GPT_model, train_loader, val_loader, ckpt_path=resume_path)

    if cfg.gpus > 1:
        sync_wandb(cfg)


if __name__ == "__main__":
    main()
