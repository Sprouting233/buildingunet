import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from data.dataset import BuildingSegDataset


def predict_img(net, full_img, device, scale_factor=1, out_threshold=0.5):
    net.eval()

    img = torch.from_numpy(BuildingSegDataset.preprocess(full_img, scale_factor, is_mask=False))
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img)
        probs = F.softmax(output, dim=1) if net.n_classes > 1 else torch.sigmoid(output)
        probs = probs.squeeze(0)

        tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((full_img.size[1], full_img.size[0])),
                transforms.ToTensor(),
            ]
        )
        probs = tf(probs.cpu())

        if net.n_classes > 1:
            return torch.argmax(probs, dim=0).byte().cpu().numpy()

        full_mask = probs.squeeze().cpu().numpy()
        return full_mask > out_threshold


def mask_to_image(mask):
    if mask.dtype == np.bool_:
        return Image.fromarray((mask * 255).astype(np.uint8))
    if np.max(mask) <= 1:
        return Image.fromarray((mask * 255).astype(np.uint8))
    scale = 255 / np.max(mask)
    return Image.fromarray((mask * scale).astype(np.uint8))

