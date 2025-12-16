import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import UNet  # noqa: E402
from util.trainer import train_net  # noqa: E402

# Configuration
DATA_IMG_DIR = 'data/image'
DATA_MASK_DIR = 'data/label'
CHECKPOINT_DIR = 'checkpoints'

N_CHANNELS = 3
N_CLASSES = 1
BILINEAR = True

EPOCHS = 5
BATCH_SIZE = 1
LEARNING_RATE = 0.001
VAL_RATIO = 0.1
IMG_SCALE = 0.5
NUM_WORKERS = 8
SPLIT_SEED = 18

MASK_BINARY_THRESHOLD = 0
SAVE_CHECKPOINT = True


def resolve_path(path: str) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return str(p)


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    net = UNet(n_channels=N_CHANNELS, n_classes=N_CLASSES, bilinear=BILINEAR)
    logging.info(
        f'Network:\n'
        f'\t{net.n_channels} input channels\n'
        f'\t{net.n_classes} output channels (classes)\n'
        f'\t{"Bilinear" if net.bilinear else "Transposed conv"} upscaling'
    )
    net.to(device=device)

    train_net(
        net=net,
        device=device,
        imgs_dir=resolve_path(DATA_IMG_DIR),
        masks_dir=resolve_path(DATA_MASK_DIR),
        dir_checkpoint=resolve_path(CHECKPOINT_DIR),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        val_percent=VAL_RATIO,
        img_scale=IMG_SCALE,
        save_cp=SAVE_CHECKPOINT,
        num_workers=NUM_WORKERS,
        mask_binary_threshold=MASK_BINARY_THRESHOLD,
        split_seed=SPLIT_SEED,
        best_model_path=resolve_path('MODEL.pth'),
    )


if __name__ == '__main__':
    main()
