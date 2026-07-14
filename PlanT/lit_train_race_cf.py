import os
import hydra
from omegaconf import OmegaConf
from multiprocessing import Manager

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning import Trainer

from util.logging import setup_logging, sync_wandb
from lit_module_counterfactual import LitKIST_CF

from dataset_race_ak import generate_batch, PlanTDataset
from torch.utils.data import DataLoader


@hydra.main(config_path="config", config_name="config")
def main(cfg):
    print(OmegaConf.to_yaml(cfg))

    overfit = 0.0
    if cfg.debug:
        os.environ["WANDB_MODE"] = "offline"
        cfg.expname = "debug"
        overfit = 5

    if cfg.overfit > 0:
        overfit = cfg.overfit

    if cfg.gpus > 1:
        os.environ["WANDB_MODE"] = "offline"

    seed = os.environ["SEED"]
    print("Seed:", seed)
    pl.seed_everything(int(seed))
    setup_logging(cfg)

    wandblogger = WandbLogger(
        project=cfg.exp_folder_name,
        name="CF-KIST_" + os.environ.get("CHECKPOINT_ADDON", "") + "_" + str(seed),
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        entity="minah19747-kookmin-university",
        save_dir="/workspace/wandb",
    )

    resume_path = cfg.resume_path
    if not (os.path.exists(resume_path) and cfg.resume):
        resume_path = None

    out_path = "{epoch:03d}_"
    if addon := os.environ.get("CHECKPOINT_ADDON"):
        out_path += addon + "_"
    out_path += str(seed)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=10,
        monitor="val_loss_all",
        mode="min",
        dirpath=os.path.join(cfg.user.working_dir, "PlanT/checkpoints"),
        filename=out_path + "_{val_loss_all:.4f}",
        save_last=True,
        every_n_epochs=1,
        save_on_train_epoch_end=False,
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = f"last_cf_{seed}"

    early_stop_callback = pl.callbacks.EarlyStopping(
        monitor="val_loss_all",
        patience=10,         # val 매 epoch → 10 epoch 인내
        min_delta=1e-4,      # 미세 개선은 무시 (불필요한 연장 방지)
        mode="min",
        verbose=True,
        check_on_train_epoch_end=False,
    )

    # 캐싱 활성화: 첫 epoch에 gzip 디코드 결과를 메모리에 저장 → 이후 epoch는
    # 디스크 재디코드 없이 메모리에서 로드 (GPU starvation 완화).
    # Manager().dict()로 num_workers>0의 worker 프로세스 간 공유.
    cache_train = Manager().dict() if cfg.use_caching else None
    cache_val   = Manager().dict() if cfg.use_caching else None

    train_dataset = PlanTDataset(os.environ.get("DS"), cfg, shared_dict=cache_train, split="train")
    val_dataset   = PlanTDataset(os.environ.get("DS"), cfg, shared_dict=cache_val,   split="val")

    nw = cfg.model.training.num_workers
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        pin_memory=True,
        batch_size=cfg.model.training.batch_size,
        collate_fn=generate_batch,
        num_workers=nw,
        persistent_workers=nw > 0,        # epoch마다 worker 재생성 방지
        prefetch_factor=4 if nw > 0 else None,  # worker당 배치 미리 준비 (기본 2)
    )
    # val은 2 epoch마다만 돌고 데이터도 적으므로 worker를 적게 두고
    # persistent_workers=False로 평소 CPU 코어를 train에 양보한다.
    nw_val = min(4, nw)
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

    model = LitKIST_CF(cfg=cfg)

    callbacks = [checkpoint_callback, early_stop_callback]

    trainer_kwargs = dict(
        callbacks=callbacks,
        accelerator="gpu",
        log_every_n_steps=2,
        check_val_every_n_epoch=5,   # 매 epoch(16분 낭비) → 5마다 (조기종료/모니터링엔 충분)
        limit_val_batches=0.25,      # 검증도 25%만 (val 오버헤드 ↓)
        max_epochs=cfg.model.training.max_epochs,
        overfit_batches=overfit,
    )

    if cfg.gpus > 1:
        trainer = Trainer(**trainer_kwargs, devices=cfg.gpus, strategy="ddp")
    else:
        trainer = Trainer(**trainer_kwargs, devices=1, logger=wandblogger)

    torch.set_float32_matmul_precision("medium")
    trainer.fit(model, train_loader, val_loader, ckpt_path=resume_path)

    if cfg.gpus > 1:
        sync_wandb(cfg)


if __name__ == "__main__":
    main()
