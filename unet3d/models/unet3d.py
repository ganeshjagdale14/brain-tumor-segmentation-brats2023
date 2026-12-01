# =============================================================================
# models/unet3d.py  —  3D U-Net (Çiçek et al., 2016)
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import config

BOTTLENECK_CAP = 320

class DoubleConv3D(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_p=0.0):
        super().__init__()
        layers = [
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout3d(p=dropout_p))
        self.block = nn.Sequential(*layers)
    def forward(self, x):
        return self.block(x)

class EncoderBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv3D(in_ch, out_ch)
        self.pool = nn.MaxPool3d(2, 2)
    def forward(self, x):
        skip   = self.conv(x)
        pooled = self.pool(skip)
        return skip, pooled

class DecoderBlock3D(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up_conv = nn.Conv3d(in_ch, in_ch // 2, kernel_size=1)
        self.conv    = DoubleConv3D(in_ch // 2 + skip_ch, out_ch)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        x = self.up_conv(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class UNet3D(nn.Module):
    def __init__(self, in_channels=config.IN_CHANNELS, num_classes=config.NUM_CLASSES,
                 base_filters=config.BASE_FILTERS, depth=config.DEPTH):
        super().__init__()
        self.depth = depth
        self.encoders = nn.ModuleList()
        enc_out_channels = []
        ch = in_channels
        for lvl in range(depth):
            out_ch = min(base_filters * (2 ** lvl), BOTTLENECK_CAP)
            self.encoders.append(EncoderBlock3D(ch, out_ch))
            enc_out_channels.append(out_ch)
            ch = out_ch
        btn_ch = min(base_filters * (2 ** depth), BOTTLENECK_CAP)
        self.bottleneck = DoubleConv3D(ch, btn_ch, dropout_p=0.1)
        ch = btn_ch
        self.decoders = nn.ModuleList()
        for lvl in reversed(range(depth)):
            skip_ch = enc_out_channels[lvl]
            out_ch  = skip_ch
            self.decoders.append(DecoderBlock3D(ch, skip_ch, out_ch))
            ch = out_ch
        self.output_conv = nn.Conv3d(ch, num_classes, kernel_size=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.InstanceNorm3d) and m.affine:
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            skip, x = enc(x)
            skips.append(skip)
        x = self.bottleneck(x)
        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec(x, skip)
        return self.output_conv(x)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
