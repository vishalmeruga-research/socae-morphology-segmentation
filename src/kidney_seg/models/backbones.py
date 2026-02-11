from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn

from kidney_seg.models.blocks import DoubleConv, ResidualBlock


class UNet2D(nn.Module):
    """A practical UNet (2D) aligned with the paper's description (base channels=32, 4 downs)."""

    def __init__(self, in_ch: int, base_ch: int = 32) -> None:
        super().__init__()
        chs = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16]
        self.enc1 = DoubleConv(in_ch, chs[0])
        self.enc2 = DoubleConv(chs[0], chs[1])
        self.enc3 = DoubleConv(chs[1], chs[2])
        self.enc4 = DoubleConv(chs[2], chs[3])
        self.bott = DoubleConv(chs[3], chs[4])

        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(chs[4], chs[3], kernel_size=2, stride=2)
        self.dec4 = DoubleConv(chs[4], chs[3])

        self.up3 = nn.ConvTranspose2d(chs[3], chs[2], kernel_size=2, stride=2)
        self.dec3 = DoubleConv(chs[3], chs[2])

        self.up2 = nn.ConvTranspose2d(chs[2], chs[1], kernel_size=2, stride=2)
        self.dec2 = DoubleConv(chs[2], chs[1])

        self.up1 = nn.ConvTranspose2d(chs[1], chs[0], kernel_size=2, stride=2)
        self.dec1 = DoubleConv(chs[1], chs[0])

        self.out_ch = chs[0]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bott(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        # return features for optional SOCAE fusion/loss
        return d1, [e1, e2, e3, e4, b]


class ResUNet2D(nn.Module):
    """UNet-like encoder/decoder but with residual blocks; configurable depth per stage."""

    def __init__(self, in_ch: int, base_ch: int = 32, res_depths: List[int] | None = None) -> None:
        super().__init__()
        if res_depths is None:
            res_depths = [2, 2, 2, 2]

        chs = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16]
        self.stem = DoubleConv(in_ch, chs[0])

        def make_stage(ch: int, depth: int) -> nn.Sequential:
            return nn.Sequential(*[ResidualBlock(ch) for _ in range(depth)])

        self.enc1 = make_stage(chs[0], res_depths[0])
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[0], chs[1]))

        self.enc2 = make_stage(chs[1], res_depths[1])
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[1], chs[2]))

        self.enc3 = make_stage(chs[2], res_depths[2])
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[2], chs[3]))

        self.enc4 = make_stage(chs[3], res_depths[3])
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[3], chs[4]))

        self.up4 = nn.ConvTranspose2d(chs[4], chs[3], 2, 2)
        self.dec4 = DoubleConv(chs[4], chs[3])

        self.up3 = nn.ConvTranspose2d(chs[3], chs[2], 2, 2)
        self.dec3 = DoubleConv(chs[3], chs[2])

        self.up2 = nn.ConvTranspose2d(chs[2], chs[1], 2, 2)
        self.dec2 = DoubleConv(chs[2], chs[1])

        self.up1 = nn.ConvTranspose2d(chs[1], chs[0], 2, 2)
        self.dec1 = DoubleConv(chs[1], chs[0])

        self.out_ch = chs[0]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        s = self.stem(x)
        e1 = self.enc1(s)
        d1 = self.down1(e1)

        e2 = self.enc2(d1)
        d2 = self.down2(e2)

        e3 = self.enc3(d2)
        d3 = self.down3(e3)

        e4 = self.enc4(d3)
        b = self.down4(e4)

        u4 = self.up4(b)
        u4 = self.dec4(torch.cat([u4, e4], dim=1))

        u3 = self.up3(u4)
        u3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = self.up2(u3)
        u2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.up1(u2)
        u1 = self.dec1(torch.cat([u1, e1], dim=1))

        return u1, [e1, e2, e3, e4, b]
