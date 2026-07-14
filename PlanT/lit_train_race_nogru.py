import os
import random
import string
import hydra
from pathlib import Path
from omegaconf import OmegaConf
from multiprocessing import Manager

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger, WandbLogger, TensorBoardLogger
from pytorch_lightning import Trainer
import wandb

from util.logging import setup_logging, sync_wandb
from lit_module_nogru import LitHFLM

from dataset_race_nogru import generate_batch
from dataset_race_nogru import PlanTDataset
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
        name="PlanT_2_" + os.environ.get("CHECKPOINT_ADDON", "") + "_" + str(seed),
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

    # Checkpoint callback 수정 (val_loss 기준)
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=10,
        monitor='val_loss_all',  # ✅ 수정: train → val
        mode='min',
        dirpath=os.path.join(cfg.user.working_dir, "PlanT/checkpoints"),
        filename=out_path + '_{val_loss_all:.4f}',  # ✅ val_loss 추가
        save_last=True,
        every_n_epochs=1,
        save_on_train_epoch_end=False  # ✅ 수정: True → False
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = f"last_{seed}"

    # Early stopping 추가
    early_stop_callback = pl.callbacks.EarlyStopping(
        monitor='val_loss_all',
        patience=10,  # 10 epoch 동안 개선 없으면 중단
        mode='min',
        verbose=True,
        check_on_train_epoch_end=False,  # validation 끝난 후에만 체크
    )

    # 캐싱: 첫 epoch에 gzip 디코드 결과를 shared memory에 저장 → 이후 epoch는 RAM 로드 (GPU 100%)
    #   Manager().dict()로 num_workers>0 worker 프로세스 간 공유. train/val 별도 캐시.
    cache_train = Manager().dict() if cfg.use_caching else None
    cache_val   = Manager().dict() if cfg.use_caching else None

    # Train dataset
    train_dataset = PlanTDataset(
        os.environ.get('DS'),
        cfg,
        shared_dict=cache_train,
        split='train'
    )

    # Val dataset 추가
    val_dataset = PlanTDataset(
        os.environ.get('DS'),
        cfg,
        shared_dict=cache_val,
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
        persistent_workers=True,   # 워커 매 epoch 재시작 안함
        prefetch_factor=6,         # 워커당 6배치 미리 로드
    )

    # Val dataloader (val은 5 epoch마다·10%만 → worker 적게, persistent off로 train에 CPU 양보)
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

    # ✅ Callbacks 리스트로 수정
    callbacks = [checkpoint_callback, early_stop_callback]

    if cfg.gpus > 1:
        replace_sampler_ddp = not cfg.custom_sampler
        trainer = Trainer(
            callbacks=callbacks,  # ✅ 수정
            accelerator="gpu",
            devices=cfg.gpus,
            strategy="ddp",
            log_every_n_steps=5,
            check_val_every_n_epoch=1,  # ✅ 수정: 2 → 1 (매 epoch마다)
            max_epochs=cfg.model.training.max_epochs,
            overfit_batches=overfit,
        )
    else:
        trainer = Trainer(
            callbacks=callbacks,  # ✅ 수정
            accelerator="gpu",
            devices=1,
            logger=wandblogger,
            log_every_n_steps=2,
            check_val_every_n_epoch=1,    # 0608과 동일: 매 epoch validation
            limit_val_batches=1.0,        # 0608과 동일: full val (val_loss 0.3138 직접 비교 가능)
            max_epochs=cfg.model.training.max_epochs,
            overfit_batches=overfit,
        )

    torch.set_float32_matmul_precision('medium')

    # ✅ val_loader 전달
    trainer.fit(GPT_model, train_loader, val_loader, ckpt_path=resume_path)

    if cfg.gpus > 1:
        sync_wandb(cfg)


if __name__ == "__main__":
    main()