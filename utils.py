# utils.py
import random
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(state, filename: str):
    """保存模型 checkpoint"""
    torch.save(state, filename)
    print(f"[*] Saved checkpoint to {filename}")


def load_checkpoint(model, checkpoint_path: str, device=None):
    """加载 checkpoint 到 model"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        # 兼容直接保存 state_dict 的情况
        model.load_state_dict(ckpt)
    print(f"[*] Loaded checkpoint from {checkpoint_path}")
    return model


def compute_metrics(y_true, y_pred, y_prob=None):
    """
    y_true: 1D numpy array, 0/1
    y_pred: 1D numpy array, 0/1
    y_prob: 2D numpy array, shape [N, num_classes], softmax 后概率 (可选)
    """
    metrics = {}
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, average='binary', zero_division=0)

    if y_prob is not None:
        try:
            # 取正类(1)的概率
            metrics['auc'] = roc_auc_score(y_true, y_prob[:, 1])
        except ValueError:
            metrics['auc'] = float('nan')
    else:
        metrics['auc'] = None

    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm

    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    metrics['classification_report'] = report

    return metrics
