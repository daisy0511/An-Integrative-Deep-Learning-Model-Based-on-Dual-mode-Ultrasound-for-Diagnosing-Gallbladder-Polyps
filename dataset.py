# dataset.py
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torch


class MultiModalDataset(Dataset):
    """
    从 CSV 读取:
      us_path: 灰阶超声图像路径
      bf_path: 血流模态图像路径
      label:   0/1
    返回:
      (img_us, img_bf, label)
    """
    def __init__(self, csv_file, transform_us=None, transform_bf=None):
        super().__init__()
        self.df = pd.read_csv(csv_file)
        self.transform_us = transform_us
        self.transform_bf = transform_bf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        us_path = row['us_path']
        bf_path = row['bf_path']
        label = int(row['label'])

        # 灰阶超声 -> RGB; 血流模态也统一转成 RGB
        us_img = Image.open(us_path).convert('RGB')
        bf_img = Image.open(bf_path).convert('RGB')

        if self.transform_us is not None:
            us_img = self.transform_us(us_img)
        if self.transform_bf is not None:
            bf_img = self.transform_bf(bf_img)

        label = torch.tensor(label, dtype=torch.long)

        return us_img, bf_img, label
