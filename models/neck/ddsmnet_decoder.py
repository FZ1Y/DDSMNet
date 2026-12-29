"""DDSMNet decoder: BDFM, IDEM and ASMM.

Legacy class and attribute names are retained to load original checkpoints.
"""

import torch
from torch import nn
from torch.nn import functional as F

from models.block.Base import Conv3Relu
from models.block.Drop import DropBlock

class GenerateGamma(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

class GenerateBeta(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.stem(x)

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class ChannelGate(nn.Module):
    def __init__(self, gate_channel, reduction_ratio=4, num_layers=1):
        super().__init__()
        gate_channels = [gate_channel]
        gate_channels += [gate_channel // reduction_ratio] * num_layers
        gate_channels += [gate_channel]

        modules = [Flatten()]
        for i in range(len(gate_channels) - 2):
            modules.extend([
                nn.Linear(gate_channels[i], gate_channels[i + 1]),
                nn.BatchNorm1d(gate_channels[i + 1]),
                nn.ReLU(inplace=True),
            ])
        modules.append(nn.Linear(gate_channels[-2], gate_channels[-1]))
        self.gate_c = nn.Sequential(*modules)

    def forward(self, in_tensor):
        avg_pool = F.avg_pool2d(in_tensor, in_tensor.size(2), stride=in_tensor.size(2))
        return self.gate_c(avg_pool).unsqueeze(2).unsqueeze(3).expand_as(in_tensor)

class SpatialGate(nn.Module):
    def __init__(self, gate_channel, reduction_ratio=1, dilation_conv_num=2, dilation_val=3):
        super().__init__()
        modules = []
        mid_ch = gate_channel // reduction_ratio
        for _ in range(dilation_conv_num):
            modules.extend([
                nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=dilation_val, dilation=dilation_val),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            ])
        modules.append(nn.Conv2d(mid_ch, 1, kernel_size=1))
        self.gate_s = nn.Sequential(*modules)

    def forward(self, in_tensor):
        return self.gate_s(in_tensor).expand_as(in_tensor)

class SimpleBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel_att = ChannelGate(channels, reduction_ratio=4, num_layers=1)
        self.spatial_att = SpatialGate(channels, reduction_ratio=1, dilation_conv_num=2, dilation_val=3)
        self.att_alpha = nn.Parameter(torch.tensor(0.3))

    def forward(self, x_sub, x_cat):
        return 1 + self.att_alpha * torch.sigmoid(self.channel_att(x_sub) * self.spatial_att(x_cat))

class BDFM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.x_concat = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.convmix = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.bam = SimpleBAM(channels)
        self.conv_out = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x1, x2):
        x_sub = torch.abs(x1 - x2)
        x_cat = self.x_concat(torch.cat([x1, x2], dim=1))
        x_att = self.bam(x_sub, x_cat)

        x1 = x1 * x_att
        x2 = x2 * x_att
        x_f = torch.cat([x1, x2], dim=1)
        x_f = self.convmix(x_f)
        x_f = x_f * x_att
        return self.conv_out(x_f)

class IDEM(nn.Module):
    """Strict multi-scale deformable attention block.

    This keeps the same insertion slot as the old DSFB block in run15:
    MDFM first, then attention, then top-down gamma/beta fusion.
    """

    def __init__(self, channels, num_heads=8, num_levels=4, num_points=4):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")

        self.channels = channels
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.head_dim = channels // num_heads
        self.downsample_factors = (1, 2, 4, 8)[:num_levels]

        self.query_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.value_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.offset_proj = nn.Conv2d(channels, num_heads * num_levels * num_points * 2, 3, padding=1, bias=True)
        self.attn_proj = nn.Conv2d(channels, num_heads * num_levels * num_points, 1, bias=True)
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

        nn.init.constant_(self.offset_proj.weight, 0.0)
        nn.init.constant_(self.offset_proj.bias, 0.0)
        nn.init.constant_(self.attn_proj.weight, 0.0)
        nn.init.constant_(self.attn_proj.bias, 0.0)

    def _base_grid(self, height, width, device, dtype):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype),
            indexing='ij',
        )
        return torch.stack((xx, yy), dim=-1)

    def forward(self, x):
        residual = x
        query = self.query_proj(x)
        value = self.value_proj(x)

        b, _, h, w = x.shape
        base_grid = self._base_grid(h, w, x.device, x.dtype).unsqueeze(0)

        offsets = self.offset_proj(query).view(b, self.num_heads, self.num_levels, self.num_points, 2, h, w)
        offsets = torch.tanh(offsets).permute(0, 1, 2, 3, 5, 6, 4).contiguous()

        attn = self.attn_proj(query).view(b, self.num_heads, self.num_levels * self.num_points, h, w)
        attn = F.softmax(attn, dim=2).view(b, self.num_heads, self.num_levels, self.num_points, h, w)

        out = torch.zeros(b, self.num_heads, self.head_dim, h, w, device=x.device, dtype=x.dtype)

        for level_idx, downsample_factor in enumerate(self.downsample_factors):
            level_h = max(1, h // downsample_factor)
            level_w = max(1, w // downsample_factor)
            level_value = F.interpolate(value, size=(level_h, level_w), mode='bilinear', align_corners=True)
            level_value = level_value.view(b, self.num_heads, self.head_dim, level_h, level_w)
            level_value = level_value.reshape(b * self.num_heads, self.head_dim, level_h, level_w)

            level_base_grid = self._base_grid(level_h, level_w, x.device, x.dtype)
            level_base_grid = F.interpolate(
                level_base_grid.permute(2, 0, 1).unsqueeze(0),
                size=(h, w),
                mode='bilinear',
                align_corners=True,
            ).squeeze(0).permute(1, 2, 0).unsqueeze(0)

            for point_idx in range(self.num_points):
                offset = offsets[:, :, level_idx, point_idx]
                norm = torch.tensor(
                    [max(level_w - 1, 1), max(level_h - 1, 1)],
                    device=x.device,
                    dtype=x.dtype,
                ).view(1, 1, 1, 1, 2)
                grid = level_base_grid + offset / norm * 2.0
                grid = grid.reshape(b * self.num_heads, h, w, 2)

                sampled = F.grid_sample(
                    level_value,
                    grid,
                    mode='bilinear',
                    padding_mode='border',
                    align_corners=True,
                ).view(b, self.num_heads, self.head_dim, h, w)

                weight = attn[:, :, level_idx, point_idx].unsqueeze(2)
                out = out + sampled * weight

        out = out.reshape(b, self.channels, h, w)
        out = self.out_proj(out)
        out = self.ffn(out) + out
        out = self.act(out + residual)
        return out

class ASMM:
    """Affine-guided semantic modulation using upper-level guidance."""

    @staticmethod
    def apply(lower, upper, projection, gamma, beta):
        guidance = F.interpolate(upper, size=lower.shape[-2:], mode="bilinear", align_corners=True)
        guidance = projection(guidance)
        return F.relu(lower * (1 + gamma(guidance)) + beta(guidance), inplace=True)


class FPNNeck(nn.Module):
    def __init__(self, inplanes, neck_name='fpn+ppm+fuse'):
        super().__init__()

        c1, c2, c3, c4 = inplanes, inplanes * 2, inplanes * 4, inplanes * 8

        neck_name = neck_name.lower()
        self.disable_mdfm = ("nomdfm" in neck_name)
        self.disable_msda = ("nomsda" in neck_name)
        self.disable_gb = ("nogb" in neck_name)

        self.mdfm1 = BDFM(c1)
        self.mdfm2 = BDFM(c2)
        self.mdfm3 = BDFM(c3)
        self.mdfm4 = BDFM(c4)

        # Keep the DSFB slot unchanged: MDFM first, then deformable attention,
        # then the original gamma/beta top-down fusion.
        self.msda1 = IDEM(c1)
        self.msda2 = IDEM(c2)
        self.msda3 = IDEM(c3)
        self.msda4 = IDEM(c4)

        self.gamma3 = GenerateGamma(c3)
        self.beta3 = GenerateBeta(c3)
        self.gamma2 = GenerateGamma(c2)
        self.beta2 = GenerateBeta(c2)
        self.gamma1 = GenerateGamma(c1)
        self.beta1 = GenerateBeta(c1)

        self.proj43 = nn.Conv2d(c4, c3, 1, bias=False)
        self.proj32 = nn.Conv2d(c3, c2, 1, bias=False)
        self.proj21 = nn.Conv2d(c2, c1, 1, bias=False)

        self.ms_proj2 = nn.Conv2d(c2, c1, 1, bias=False)
        self.ms_proj3 = nn.Conv2d(c3, c1, 1, bias=False)
        self.ms_proj4 = nn.Conv2d(c4, c1, 1, bias=False)

        self.Final_Conv = Conv3Relu(c1 + c2 + c3 + c4, c1)

        rate, size, step = (0.15, 7, 30)
        self.drop = DropBlock(rate=rate, size=size, step=step)

    def forward(self, ms_feats):
        fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4 = ms_feats
        change1_h, change1_w = fa1.size(2), fa1.size(3)

        [fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4] = self.drop([fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4])

        if getattr(self, 'disable_mdfm', False):
            change1 = torch.abs(fa1 - fb1)
            change2 = torch.abs(fa2 - fb2)
            change3 = torch.abs(fa3 - fb3)
            change4 = torch.abs(fa4 - fb4)
        else:
            change1 = self.mdfm1(fa1, fb1)
            change2 = self.mdfm2(fa2, fb2)
            change3 = self.mdfm3(fa3, fb3)
            change4 = self.mdfm4(fa4, fb4)

        # Same placement as the old DSFB block.
        if not getattr(self, 'disable_msda', False):
            change1 = self.msda1(change1)
            change2 = self.msda2(change2)
            change3 = self.msda3(change3)
            change4 = self.msda4(change4)

        if not getattr(self, 'disable_gb', False):
            change3 = ASMM.apply(change3, change4, self.proj43, self.gamma3, self.beta3)
            change2 = ASMM.apply(change2, change3, self.proj32, self.gamma2, self.beta2)
            change1 = ASMM.apply(change1, change2, self.proj21, self.gamma1, self.beta1)

        change2 = F.interpolate(change2, size=(change1_h, change1_w), mode='bilinear', align_corners=True)
        change3 = F.interpolate(change3, size=(change1_h, change1_w), mode='bilinear', align_corners=True)
        change4 = F.interpolate(change4, size=(change1_h, change1_w), mode='bilinear', align_corners=True)

        change = self.Final_Conv(torch.cat([change1, change2, change3, change4], 1))

        ms_change2 = self.ms_proj2(change2)
        ms_change3 = self.ms_proj3(change3)
        ms_change4 = self.ms_proj4(change4)

        # Return main + p3/p4/p5 scale features (exclude p2 auxiliary branch).
        return change, ms_change2, ms_change3, ms_change4

# Legacy names allow full-model checkpoints from the original experiment to load.
MDFM = BDFM
MSDeformableAttentionBlock = IDEM
