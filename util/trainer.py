import logging
import os

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data.dataset import BuildingSegDataset
from util.checkpoint import BestTracker, save_state_dict
from util.eval import eval_net


def train_net(
    net,
    device,
    imgs_dir,
    masks_dir,
    dir_checkpoint,
    epochs=5,
    batch_size=1,
    lr=0.001,
    val_percent=0.1,
    img_scale=0.5,
    save_cp=True,
    num_workers=8,
    mask_binary_threshold=0,
    split_seed=42,
    best_model_path='MODEL.pth',
):
    dataset = BuildingSegDataset(
        imgs_dir=imgs_dir,
        masks_dir=masks_dir,
        scale=img_scale,
        binarize_threshold=mask_binary_threshold,
    )

    n_val = int(len(dataset) * val_percent)
    n_train = len(dataset) - n_val
    generator = torch.Generator().manual_seed(split_seed)
    train_set, val_set = random_split(dataset, [n_train, n_val], generator=generator)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    writer = SummaryWriter(comment=f'LR_{lr}_BS_{batch_size}_SCALE_{img_scale}')
    global_step = 0

    logging.info(
        f'''Starting training:
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {lr}
        Training size:   {n_train}
        Validation size: {n_val}
        Checkpoints:     {save_cp}
        Device:          {device.type}
        Images scaling:  {img_scale}
    '''
    )

    optimizer = optim.RMSprop(net.parameters(), lr=lr, weight_decay=1e-8, momentum=0.9)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min' if net.n_classes > 1 else 'max', patience=2
    )
    criterion = nn.CrossEntropyLoss() if net.n_classes > 1 else nn.BCEWithLogitsLoss()

    eval_every = max(1, n_train // max(1, (10 * batch_size)))
    best = BestTracker(mode='min' if net.n_classes > 1 else 'max')

    for epoch in range(epochs):
        net.train()

        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{epochs}', unit='img') as pbar:
            for batch in train_loader:
                imgs = batch['image']
                true_masks = batch['mask']

                assert imgs.shape[1] == net.n_channels, (
                    f'Network has been defined with {net.n_channels} input channels, '
                    f'but loaded images have {imgs.shape[1]} channels. Please check that '
                    'the images are loaded correctly.'
                )

                imgs = imgs.to(device=device, dtype=torch.float32)
                mask_type = torch.float32 if net.n_classes == 1 else torch.long
                true_masks = true_masks.to(device=device, dtype=mask_type)

                masks_pred = net(imgs)
                loss = criterion(masks_pred, true_masks)
                writer.add_scalar('Loss/train', loss.item(), global_step)

                pbar.set_postfix(**{'loss (batch)': loss.item()})

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_value_(net.parameters(), 0.1)
                optimizer.step()

                pbar.update(imgs.shape[0])
                global_step += 1

                if global_step % eval_every == 0:
                    val_score = eval_net(net, val_loader, device)
                    scheduler.step(val_score)
                    writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], global_step)

                    if net.n_classes > 1:
                        logging.info('Validation loss: {}'.format(val_score))
                        writer.add_scalar('Loss/val', val_score, global_step)
                    else:
                        logging.info('Validation dice: {}'.format(val_score))
                        writer.add_scalar('Dice/val', val_score, global_step)

                    if save_cp and best.update(float(val_score), global_step):
                        best_ckpt = os.path.join(dir_checkpoint, 'best.pth')
                        save_state_dict(net, best_ckpt)
                        if best_model_path:
                            save_state_dict(net, best_model_path)
                        logging.info(f'Best model updated (step={best.step}, score={best.score})')

                    writer.add_images('images', imgs, global_step)
                    if net.n_classes == 1:
                        writer.add_images('masks/true', true_masks, global_step)
                        writer.add_images('masks/pred', torch.sigmoid(masks_pred) > 0.5, global_step)

        if save_cp:
            save_state_dict(net, os.path.join(dir_checkpoint, f'CP_epoch{epoch + 1}.pth'))
            logging.info(f'Checkpoint {epoch + 1} saved !')

    writer.close()
