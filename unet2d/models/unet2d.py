# =============================================================================
# models/unet2d.py
#
# 2D U-Net Architecture for Brain Tumor Segmentation
# Original paper: "U-Net: Convolutional Networks for Biomedical Image
# Segmentation" — Ronneberger, Fischer, Brox, MICCAI 2015
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        skip = self.conv(x)
        pooled = self.pool(skip)
        return skip, pooled


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DecoderBlock, self).__init__()

        self.upsample = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.upsample(x)

        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet2D(nn.Module):
    def __init__(
        self,
        in_channels=config.IN_CHANNELS,
        num_classes=config.NUM_CLASSES,
        base_filters=config.BASE_FILTERS,
        depth=config.DEPTH
    ):
        super(UNet2D, self).__init__()

        self.depth = depth

        self.encoder_blocks = nn.ModuleList()

        current_channels = in_channels
        encoder_channels = []

        for level in range(depth):
            out_ch = base_filters * (2 ** level)
            self.encoder_blocks.append(EncoderBlock(current_channels, out_ch))
            encoder_channels.append(out_ch)
            current_channels = out_ch

        bottleneck_channels = base_filters * (2 ** depth)
        self.bottleneck = DoubleConv(current_channels, bottleneck_channels)
        current_channels = bottleneck_channels

        self.decoder_blocks = nn.ModuleList()

        for level in reversed(range(depth)):
            skip_ch = encoder_channels[level]
            out_ch = skip_ch
            self.decoder_blocks.append(DecoderBlock(current_channels, out_ch))
            current_channels = out_ch

        self.output_conv = nn.Conv2d(current_channels, num_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        for encoder in self.encoder_blocks:
            skip, x = encoder(x)
            skip_connections.append(skip)

        x = self.bottleneck(x)

        skip_connections = list(reversed(skip_connections))

        for i, decoder in enumerate(self.decoder_blocks):
            x = decoder(x, skip_connections[i])

        logits = self.output_conv(x)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("Testing UNet2D...")

    model = UNet2D()
    dummy_input = torch.randn(2, 4, 240, 240)
    output = model(dummy_input)

    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected:     (2, 4, 240, 240)")
    print(f"  Parameters:   {model.count_parameters():,}")

    assert output.shape == (2, config.NUM_CLASSES, 240, 240), "Shape mismatch!"
    print("  All checks passed!")
