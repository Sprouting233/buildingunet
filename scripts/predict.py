import os
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import UNet  # noqa: E402
from util.inference import mask_to_image, predict_img  # noqa: E402

# Configuration
MODEL_PATH = 'checkpoints/best.pth'
INPUT_DIR = 'data/test'
OUTPUT_DIR = 'outputs/pred'

N_CHANNELS = 3
N_CLASSES = 1
IMG_SCALE = 0.5
MASK_THRESHOLD = 0.5


def resolve_path(path: str) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return str(p)


def iter_images(input_dir: str):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    for p in sorted(Path(input_dir).iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = UNet(n_channels=N_CHANNELS, n_classes=N_CLASSES)
    net.to(device=device)
    net.load_state_dict(torch.load(resolve_path(MODEL_PATH), map_location=device))

    output_dir = resolve_path(OUTPUT_DIR)
    os.makedirs(output_dir, exist_ok=True)

    for img_path in iter_images(resolve_path(INPUT_DIR)):
        img = Image.open(img_path)
        mask = predict_img(
            net=net,
            full_img=img,
            device=device,
            scale_factor=IMG_SCALE,
            out_threshold=MASK_THRESHOLD,
        )
        out = mask_to_image(mask)
        out_path = Path(output_dir) / (img_path.stem + '.png')
        out.save(out_path)


if __name__ == '__main__':
    main()
