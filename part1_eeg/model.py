"""EEGNet-8,2 (Lawhern et al., 2018), adapted to 160 Hz."""
import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(self, n_ch, n_times, n_classes=2, F1=8, D=2, F2=16, kern=80, p_drop=0.25):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False),  # temporal filters
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),         # depthwise spatial filters
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(p_drop),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),                            # separable conv
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(p_drop),
        )
        with torch.no_grad():
            n_feat = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_times))).numel()
        self.head = nn.Linear(n_feat, n_classes)

    def forward(self, x):  # x: (batch, channels, samples)
        x = self.block2(self.block1(x.unsqueeze(1)))
        return self.head(x.flatten(1))
