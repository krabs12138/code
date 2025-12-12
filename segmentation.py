

# -*- coding: utf-8 -*-
import argparse
import pathlib
import time
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from data.dataset import CADSynth
from models.brepseg_model import BrepSeg
from models.modules.utils.macro import *

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

parser = argparse.ArgumentParser("BrepMFR Network model")
parser.add_argument("traintest", choices=("train", "test"), help="Whether to train or test")
parser.add_argument("--num_classes", type=int, default=25, help="Number of features")
parser.add_argument("--dataset", choices=("cadsynth", "transfer"), default="cadsynth")
parser.add_argument("--dataset_path", type=str)
parser.add_argument("--batch_size", type=int, default=64)

# ⚠ Windows 必须使用 0 workers，否则会死锁
parser.add_argument("--num_workers", type=int, default=0)

parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--experiment_name", type=str, default="BrepMFR")
# 后加的
parser.add_argument("--max_epochs", type=int, default=1000, help="Maximum number of training epochs")


# transformer params
parser.add_argument("--dropout", type=float, default=0.3)
parser.add_argument("--attention_dropout", type=float, default=0.3)
parser.add_argument("--act-dropout", type=float, default=0.3)
parser.add_argument("--d_model", type=int, default=512)
parser.add_argument("--dim_node", type=int, default=256)
parser.add_argument("--n_heads", type=int, default=32)
parser.add_argument("--n_layers_encode", type=int, default=8)

args = parser.parse_args()

# results folder
results_path = (
    pathlib.Path(__file__).parent.joinpath("results").joinpath(args.experiment_name)
)
results_path.mkdir(parents=True, exist_ok=True)

month_day = time.strftime("%m%d")
hour_min_second = time.strftime("%H%M%S")
checkpoint_callback = ModelCheckpoint(
    monitor="eval_loss",
    dirpath=str(results_path.joinpath(month_day, hour_min_second)),
    filename="best",
    save_top_k=10,
    save_last=True,
)

# -------------------------
#  ⚠ 修复 Lightning Trainer 配置
# -------------------------
trainer = Trainer(
    accelerator="cpu",
    devices=1,
    callbacks=[checkpoint_callback],
    logger=TensorBoardLogger(
        str(results_path), name=month_day, version=hour_min_second
    ),
    gradient_clip_val=1.0,
    max_epochs=args.max_epochs, # 后加
    enable_progress_bar=True,
    profiler=None     # ⚠ 避免 PyTorch 2.x profiler 的兼容性问题
)

if args.dataset == "cadsynth":
    Dataset = CADSynth
else:
    raise ValueError("Unsupported dataset")

if args.traintest == "train":
    print(
        f"""
-----------------------------------------------------------------------------------
B-rep model feature recognition
-----------------------------------------------------------------------------------
Logs written to results/{args.experiment_name}/{month_day}/{hour_min_second}
-----------------------------------------------------------------------------------
    """
    )
    model = BrepSeg(args)

    train_data = Dataset(root_dir=args.dataset_path, split="train",
                         random_rotate=True, num_class=args.num_classes)

    val_data = Dataset(root_dir=args.dataset_path, split="val",
                       random_rotate=False, num_class=args.num_classes)

    train_loader = train_data.get_dataloader(
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = val_data.get_dataloader(
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    trainer.fit(model, train_loader, val_loader)

else:
    assert args.checkpoint is not None
    test_data = Dataset(root_dir=args.dataset_path, split="test",
                        random_rotate=False, num_class=args.num_classes)

    test_loader = test_data.get_dataloader(
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model = BrepSeg.load_from_checkpoint(args.checkpoint)
    trainer.test(model, dataloaders=[test_loader], ckpt_path=args.checkpoint)
