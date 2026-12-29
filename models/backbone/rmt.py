import re

import torch.nn as nn

from models.backbone.RMT.classfication_release.RMT import VisRetNet


RMT_VARIANTS = {
    "t": dict(
        embed_dims=[64, 128, 256, 512],
        depths=[2, 2, 8, 2],
        num_heads=[4, 4, 8, 16],
        init_values=[2, 2, 2, 2],
        heads_ranges=[4, 4, 6, 6],
        mlp_ratios=[3, 3, 3, 3],
        drop_path_rate=0.1,
        chunkwise_recurrents=[True, True, False, False],
        layerscales=[False, False, False, False],
    ),
    "s": dict(
        embed_dims=[64, 128, 256, 512],
        depths=[3, 4, 18, 4],
        num_heads=[4, 4, 8, 16],
        init_values=[2, 2, 2, 2],
        heads_ranges=[4, 4, 6, 6],
        mlp_ratios=[4, 4, 3, 3],
        drop_path_rate=0.15,
        chunkwise_recurrents=[True, True, True, False],
        layerscales=[False, False, False, False],
    ),
    "m": dict(
        embed_dims=[80, 160, 320, 512],
        depths=[4, 8, 25, 8],
        num_heads=[5, 5, 10, 16],
        init_values=[2, 2, 2, 2],
        heads_ranges=[5, 5, 6, 6],
        mlp_ratios=[4, 4, 3, 3],
        drop_path_rate=0.4,
        chunkwise_recurrents=[True, True, True, False],
        layerscales=[False, False, True, True],
        layer_init_values=1e-6,
    ),
    "l": dict(
        embed_dims=[112, 224, 448, 640],
        depths=[4, 8, 25, 8],
        num_heads=[7, 7, 14, 20],
        init_values=[2, 2, 2, 2],
        heads_ranges=[6, 6, 6, 6],
        mlp_ratios=[4, 4, 3, 3],
        drop_path_rate=0.5,
        chunkwise_recurrents=[True, True, True, False],
        layerscales=[False, False, True, True],
        layer_init_values=1e-6,
    ),
}


class RMTBackbone(nn.Module):
    def __init__(self, name: str = "rmt_s_64", pretrained: bool = False):
        super().__init__()
        parts = re.split(r"_", name.lower())
        variant = "s"
        if len(parts) >= 2 and parts[1] in RMT_VARIANTS:
            variant = parts[1]

        self.variant = variant
        self.backbone = VisRetNet(num_classes=0, projection=1024, **RMT_VARIANTS[variant])

        if pretrained:
            print("RMTBackbone: `pretrained=True` is not wired to external checkpoints in this adapter.")

    def forward(self, x):
        x = self.backbone.patch_embed(x)
        f1 = x.permute(0, 3, 1, 2).contiguous()

        x = self.backbone.layers[0](x)
        f2 = x.permute(0, 3, 1, 2).contiguous()

        x = self.backbone.layers[1](x)
        f3 = x.permute(0, 3, 1, 2).contiguous()

        x = self.backbone.layers[2](x)
        x = self.backbone.layers[3](x)
        f4 = x.permute(0, 3, 1, 2).contiguous()

        return f1, f2, f3, f4
