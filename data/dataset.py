import logging
import os
from glob import glob
from os import listdir
from os.path import splitext

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class BuildingSegDataset(Dataset):
    def __init__(
        self,
        imgs_dir,
        masks_dir,
        scale=1.0,
        img_mode='RGB',
        binarize_threshold=0,
    ):
        self.imgs_dir = imgs_dir
        self.masks_dir = masks_dir
        self.scale = scale
        self.img_mode = img_mode
        self.binarize_threshold = binarize_threshold

        assert 0 < scale <= 1, 'Scale must be between 0 and 1'

        self.ids = [splitext(file)[0] for file in listdir(imgs_dir) if not file.startswith('.')]
        logging.info(f'Creating dataset with {len(self.ids)} examples')

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def _resize(pil_img, new_w, new_h, is_mask):
        resample = Image.NEAREST if is_mask else Image.BICUBIC
        return pil_img.resize((new_w, new_h), resample=resample)

    @classmethod
    def preprocess(cls, pil_img, scale, is_mask=False):
        w, h = pil_img.size
        new_w, new_h = int(scale * w), int(scale * h)
        assert new_w > 0 and new_h > 0, 'Scale is too small'

        pil_img = cls._resize(pil_img, new_w, new_h, is_mask=is_mask)

        img_nd = np.array(pil_img)
        if len(img_nd.shape) == 2:
            img_nd = np.expand_dims(img_nd, axis=2)

        img_trans = img_nd.transpose((2, 0, 1))
        if (not is_mask) and img_trans.max() > 1:
            img_trans = img_trans / 255

        return img_trans

    def __getitem__(self, i):
        idx = self.ids[i]
        img_file = glob(os.path.join(self.imgs_dir, idx + '.*'))
        mask_file = glob(os.path.join(self.masks_dir, idx + '.*'))

        assert len(img_file) == 1, f'Either no image or multiple images found for ID {idx}: {img_file}'
        assert len(mask_file) == 1, f'Either no mask or multiple masks found for ID {idx}: {mask_file}'

        img = Image.open(img_file[0])
        mask = Image.open(mask_file[0])

        assert img.size == mask.size, (
            f'Image and mask {idx} should be the same size, but are {img.size} and {mask.size}'
        )

        if self.img_mode is not None:
            img = img.convert(self.img_mode)

        mask = mask.convert('L')

        img = self.preprocess(img, self.scale, is_mask=False).astype(np.float32)
        mask = self.preprocess(mask, self.scale, is_mask=True)
        mask = (mask > self.binarize_threshold).astype(np.float32)

        return {
            'image': torch.from_numpy(img).type(torch.FloatTensor),
            'mask': torch.from_numpy(mask),
        }
