# train.py
import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import MultiModalDataset
from models import MultiModalNet
from utils import set_seed, save_checkpoint


def get_transforms(image_size: int = 224):
    """
    训练/验证的图像预处理
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_transform, val_transform


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for us_img, bf_img, labels in dataloader:
        us_img = us_img.to(device, non_blocking=True)
        bf_img = bf_img.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(us_img, bf_img)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for us_img, bf_img, labels in dataloader:
            us_img = us_img.to(device, non_blocking=True)
            bf_img = bf_img.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(us_img, bf_img)
            loss = criterion(logits, labels)

            running_loss += loss.item() * labels.size(0)

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', type=str, required=True, help='训练集 CSV 路径')
    parser.add_argument('--val_csv', type=str, required=True, help='验证集 CSV 路径')
    parser.add_argument('--root_dir', type=str, required=True, help='所有图片所在的根目录')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--save_path', type=str, default='best_multimodal_model.pt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--freeze_backbone', action='store_true', help='是否冻结 backbone')
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")

    train_transform, val_transform = get_transforms(args.image_size)

    # 这里传入 root_dir
    train_dataset = MultiModalDataset(
        csv_file=args.train_csv,
        root_dir=args.root_dir,
        transform_us=train_transform,
        transform_bf=train_transform,
    )
    val_dataset = MultiModalDataset(
        csv_file=args.val_csv,
        root_dir=args.root_dir,
        transform_us=val_transform,
        transform_bf=val_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = MultiModalNet(
        num_classes=2,
        embed_dim=512,
        num_heads=8,
        mlp_hidden_dim=512,
        dropout=0.1,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=3,
        verbose=True,
    )

    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )

        scheduler.step(val_loss)

        print(f"Epoch [{epoch}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} "
              f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        # 保存最优模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                },
                args.save_path,
            )


if __name__ == '__main__':
    main()
