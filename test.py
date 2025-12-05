# test.py
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import MultiModalDataset
from models import MultiModalNet
from utils import set_seed, load_checkpoint, compute_metrics


def get_test_transform(image_size: int = 224):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return test_transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_csv', type=str, required=True, help='测试集 CSV 路径')
    parser.add_argument('--root_dir', type=str, required=True, help='所有测试图片所在的根目录')
    parser.add_argument('--checkpoint', type=str, required=True, help='训练好的模型路径(.pt)')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")

    test_transform = get_test_transform(args.image_size)

    test_dataset = MultiModalDataset(
        csv_file=args.test_csv,
        root_dir=args.root_dir,
        transform_us=test_transform,
        transform_bf=test_transform,
    )
    test_loader = DataLoader(
        test_dataset,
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
        freeze_backbone=False,  # 测试时不重要
    ).to(device)

    model = load_checkpoint(model, args.checkpoint, device=device)
    model.eval()

    y_true_list = []
    y_pred_list = []
    y_prob_list = []

    with torch.no_grad():
        for us_img, bf_img, labels in test_loader:
            us_img = us_img.to(device, non_blocking=True)
            bf_img = bf_img.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(us_img, bf_img)  # [B, 2]
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true_list.append(labels.cpu().numpy())
            y_pred_list.append(preds.cpu().numpy())
            y_prob_list.append(probs.cpu().numpy())

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)
    y_prob = np.concatenate(y_prob_list, axis=0)

    metrics = compute_metrics(y_true, y_pred, y_prob)

    print("=== Test Metrics ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    if metrics['auc'] is not None:
        print(f"AUC      : {metrics['auc']:.4f}")

    print("\nConfusion Matrix:")
    print(metrics['confusion_matrix'])

    print("\nClassification Report:")
    print(metrics['classification_report'])


if __name__ == '__main__':
    main()
