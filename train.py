import torch
import torch.nn as nn
import os
import argparse
import logging
import matplotlib.pyplot as plt

import torch.nn.functional as F
from torch.utils.data import DataLoader

from tqdm import tqdm
from copy import deepcopy

from src.losses import DiceLoss
from src.dataset import OmniCrack30kDataset
from model.UNet import UNet

def strip_optimizer(f: str) -> None:
    """Strip optimizer from 'f' to finalize training"""
    x = torch.load(f, map_location="cpu", weights_only=False)
    for k in "optimizer", "best_score":
        x[k] = None
    x["epoch"] = -1
    x["model"].half()  # to FP16
    for p in x["model"].parameters():
        p.requires_grad = False
    torch.save(x, f)
    mb = os.path.getsize(f) / 1e6  # get file size
    logging.info(f"Optimizer stripped from {f}, saved as {f} {mb:.1f}MB")

@torch.inference_mode()
def validate(model, data_loader, device, conf_threshold=0.5):
    model.eval()
    dice_score = 0
    # criterion = DiceLoss()
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for image, target in tqdm(data_loader, total=len(data_loader)):
            image, target = image.to(device), target.to(device)
            output = model(image)
            # if model.n_channels == 1:
            #     output = F.sigmoid(output) > conf_threshold
            dice_loss = criterion(output, target)
            dice_score += 1 - dice_loss
    # model.train()

    return dice_score / len(data_loader), dice_loss

def train(opt, model, device):
    torch.cuda.empty_cache()

    train_losses = [0 for _ in range(opt.epochs)]
    train_dcs = [0 for _ in range(opt.epochs)]
    val_losses = [0 for _ in range(opt.epochs)]
    val_dcs = [0 for _ in range(opt.epochs)]

    best_score, start_epoch = 0, 0
    best, last = f"{opt.save_dir}/best.pt", f"{opt.save_dir}/last.pt"

    # Check pretrained weights
    pretrained = opt.weights.endswith(".pt")
    if pretrained:
        ckpt = torch.load(opt.weights, map_location=device)
        model.load_state_dict(ckpt["model"].float().state_dict())
        logging.info(f"Model ckpt loaded from {opt.weights}")
    model.to(device)

    # Optimizer, LR Scheduler, Mixed Precision, Loss
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=opt.lr, 
        weight_decay=1e-8, 
        # momentum=0.9, 
        foreach=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5)
    grad_scaler = torch.amp.GradScaler('cuda', enabled=opt.amp)
    criterion = DiceLoss()
    # criterion = nn.BCEWithLogitsLoss()

    # Resume
    if pretrained:
        if ckpt["optimizer"] is not None:
            start_epoch = ckpt["epoch"] + 1
            best_score = ckpt["best_score"]
            optimizer.load_state_dict(ckpt["optimizer"])
            logging.info(f"Optimizer loaded from {opt.weights}")
            if start_epoch < opt.epochs:
                logging.info(
                    f"{opt.weights} has been trained for {start_epoch} epochs. Fine tuning for {opt.epochs} epochs"
                )
        del ckpt

    # Dataset Directory, Dataloader
    CRACK_DATASET = f"{opt.data}/{opt.dataset}/"

    IMAGES_TRAINING_DATASET = CRACK_DATASET + "images/training/"
    MASKS_TRAINING_DATASET = CRACK_DATASET + "annotations/training/"

    IMAGES_VALIDATION_DATASET = CRACK_DATASET + "images/validation/"
    MASKS_VALIDATION_DATASET = CRACK_DATASET + "annotations/validation/"

    train_dataset = OmniCrack30kDataset(
        image_path=IMAGES_TRAINING_DATASET, 
        mask_path=MASKS_TRAINING_DATASET,
        img_dim=(opt.image_size, opt.image_size))
    validation_dataset = OmniCrack30kDataset(
        image_path=IMAGES_VALIDATION_DATASET, 
        mask_path=MASKS_VALIDATION_DATASET,
        img_dim=(opt.image_size, opt.image_size))

    train_dataloader = DataLoader(
        dataset=train_dataset, 
        pin_memory=True, 
        batch_size=opt.batch_size, 
        shuffle=True)
    validation_dataloader = DataLoader(
        dataset=validation_dataset, 
        pin_memory=True, 
        batch_size=opt.batch_size, 
        shuffle=True)

    # Main loop
    for epoch in range(start_epoch, opt.epochs):
        model.train()
        epoch_loss = 0
        logging.info(("\n" + "%12s" * 3) % ("Epoch", "GPU Mem", "Loss"))
        progress_bar = tqdm(train_dataloader, total=len(train_dataloader))
        for image, target in progress_bar:
            image, target = image.to(device), target.to(device)

            with torch.amp.autocast('cuda', enabled=opt.amp):
                output = model(image)
                loss = criterion(output, target)

            optimizer.zero_grad(set_to_none=True)
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()

            epoch_loss += loss.item()
            mem = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0
            mem = f"{mem:.3g}G"
            progress_bar.set_description(("%12s" * 2 + "%12.4g") % (f"{epoch + 1}/{opt.epochs}", mem, loss.detach()))

        dice_score, dice_loss = validate(model, validation_dataloader, device)

        train_losses[epoch] = loss.detach()
        train_dcs[epoch] = 1 - train_losses[epoch]
        val_losses[epoch] = dice_loss
        val_dcs[epoch] = dice_score

        logging.info(f"VALIDATION: Dice Score: {dice_score:.4f}, Dice Loss: {dice_loss:.4f}, Epoch Loss: {epoch_loss:.4f}")
        scheduler.step(epoch)
        ckpt = {
            "epoch": epoch,
            "best_score": best_score,
            "model": deepcopy(model).half(),
            "optimizer": optimizer.state_dict(),
        }

        torch.save(ckpt, last)
        if best_score < dice_score:
            best_score = max(best_score, dice_score)
            torch.save(ckpt, best)

    for f in best, last:
        strip_optimizer(f)

    # Loss & Dice Graph Show
    loss_dice_show(opt, train_losses, val_losses, train_dcs, val_dcs)

def loss_dice_show(opt, train_losses, val_losses, train_dcs, val_dcs):
    epochs_list = list(range(0, opt.epochs))

    val_loss = [0 for _ in range(len(val_losses))]
    for i, e in enumerate(val_losses):
        val_loss[i] = e.cpu().detach().numpy()

    val_score = [0 for _ in range(len(val_losses))]
    for i, e in enumerate(val_dcs):
        val_score[i] = e.cpu().detach().numpy()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_list, train_losses, color='b', label='Training Loss')
    plt.plot(epochs_list, val_loss, color='r', label='Validation Loss')
    # plt.xticks(ticks=list(range(1, EPOCHS + 1, 1))) 
    plt.title('Loss over epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid()
    plt.tight_layout()

    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_list, train_dcs, color='b', label='Training DICE')
    plt.plot(epochs_list, val_score, color='r', label='Validation DICE')
    # plt.xticks(ticks=list(range(1, EPOCHS + 1, 1)))  
    plt.title('DICE Coefficient over epochs')
    plt.xlabel('Epochs')
    plt.ylabel('DICE')
    plt.grid()
    plt.legend()

    plt.tight_layout()

    plt.savefig(f"graph/{opt.graph_save}", dpi=1200)

    plt.show() 

def parse_option():
    parser = argparse.ArgumentParser(description="Crack Segmentation Training Arguments")
    parser.add_argument("--data", type=str, default="./img_crack_dataset", help="Path to root folder of data") 
    parser.add_argument("--dataset", type=str, default="omnicrack30k", help="Folder of crack dataset") 
    parser.add_argument("--image_size", type=int, default=256, help="Input image size, default: 256") 
    parser.add_argument("--save-dir", type=str, default="model_save", help="Directory to save weights") 
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs, default: 10") 
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size, default: 4") 
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate, default: 1e-5") 
    parser.add_argument("--weights", type=str, default="weights", help="Pretrained model, default: None") 
    parser.add_argument("--amp", action="store_true", help="Use mixed precision") 
    parser.add_argument("--num-classes", type=int, default=2, help="Number of classes") 
    parser.add_argument("--graph-save", type=str, default="graph.png", help="Loss and dice graph name, default: graph.png") 

    return parser.parse_args()

def main(opt):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Device: {device}")
    model = UNet(n_channels=3, n_classes=opt.num_classes).to(device)

    logging.info(
        f"Network:\n"
        f"\t{model.n_channels} input channels\n"
        f"\t{model.n_classes} number of classes"
    )
    os.makedirs(opt.save_dir, exist_ok=True)
    train(opt, model, device)

if __name__ == "__main__":
    params = parse_option()
    main(params)
