# models.py
import torch
import torch.nn as nn
import timm


class MultiModalNet(nn.Module):
    
    def __init__(
        self,
        num_classes: int = 2,
        embed_dim: int = 512,
        num_heads: int = 8,
        mlp_hidden_dim: int = 512,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ):
        super().__init__()

        # 使用 timm 加载预训练模型（Imagenet）
        # 如果你本地已经有自定义 resnext34/resnet101，可以在这里替换
        self.backbone_us = timm.create_model(
            'resnext34_32x4d',
            pretrained=True,
            features_only=True,   # 输出特征图
            out_indices=[-1],     # 最后一层特征图
        )
        self.backbone_bf = timm.create_model(
            'resnet101',
            pretrained=True,
            features_only=True,
            out_indices=[-1],
        )

        # 不同 backbone 输出通道数可能不同，用 1x1 conv 投影到统一维度 embed_dim
        c_us = self.backbone_us.feature_info[-1]['num_chs']
        c_bf = self.backbone_bf.feature_info[-1]['num_chs']

        self.proj_us = nn.Conv2d(c_us, embed_dim, kernel_size=1)
        self.proj_bf = nn.Conv2d(c_bf, embed_dim, kernel_size=1)

        # Self-Attention for each modality
        self.self_attn_us = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.self_attn_bf = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Cross-Attention between modalities
        # us->bf: us token 作为 query, bf token 作为 key/value
        self.cross_attn_us2bf = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        # bf->us: bf token 作为 query, us token 作为 key/value
        self.cross_attn_bf2us = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # LayerNorm + 残差
        self.layernorm1_us = nn.LayerNorm(embed_dim)
        self.layernorm1_bf = nn.LayerNorm(embed_dim)
        self.layernorm2_us = nn.LayerNorm(embed_dim)
        self.layernorm2_bf = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

        # 最终分类 MLP (拼接两个模态的融合特征)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, mlp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, num_classes),
        )

        # 可选：冻结 backbone，只训练 attention 和 MLP
        if freeze_backbone:
            for p in self.backbone_us.parameters():
                p.requires_grad = False
            for p in self.backbone_bf.parameters():
                p.requires_grad = False

    def _forward_backbone(self, x, backbone, proj):
        """
        x: [B, 3, H, W]
        -> backbone: [B, C, H', W']
        -> 1x1 conv 投影到 embed_dim
        -> 展平为 token 序列 [B, N, D]
        """
        features = backbone(x)[-1]  # list 的最后一个特征图, shape [B, C, H', W']
        features = proj(features)   # [B, D, H', W']
        B, D, H, W = features.shape
        # 展平空间维度: [B, D, H*W] -> [B, N, D]
        tokens = features.view(B, D, H * W).transpose(1, 2)
        return tokens  # [B, N, D]

    def forward(self, x_us, x_bf):
        # 1) backbone 提取特征并转为 token 序列
        tokens_us = self._forward_backbone(x_us, self.backbone_us, self.proj_us)
        tokens_bf = self._forward_backbone(x_bf, self.backbone_bf, self.proj_bf)

        # 2) 各模态内部 self-attention
        self_us, _ = self.self_attn_us(tokens_us, tokens_us, tokens_us)
        self_bf, _ = self.self_attn_bf(tokens_bf, tokens_bf, tokens_bf)

        # 残差 + LayerNorm
        self_us = self.layernorm1_us(self_us + tokens_us)
        self_bf = self.layernorm1_bf(self_bf + tokens_bf)

        # 3) 交叉 cross-attention (模态间交互)
        # us2bf: us 查询 bf
        cross_us2bf, _ = self.cross_attn_us2bf(self_us, self_bf, self_bf)
        # bf2us: bf 查询 us
        cross_bf2us, _ = self.cross_attn_bf2us(self_bf, self_us, self_us)

        cross_us2bf = self.layernorm2_us(cross_us2bf + self_us)
        cross_bf2us = self.layernorm2_bf(cross_bf2us + self_bf)

        # 4) 对 token 做平均池化得到图像级特征
        pooled_us = cross_us2bf.mean(dim=1)  # [B, D]
        pooled_bf = cross_bf2us.mean(dim=1)  # [B, D]

        # 5) 拼接两个模态的特征
        fused = torch.cat([pooled_us, pooled_bf], dim=1)  # [B, 2D]
        fused = self.dropout(fused)

        # 6) 分类
        logits = self.classifier(fused)  # [B, num_classes]
        return logits
