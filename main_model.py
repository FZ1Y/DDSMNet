"""DDSMNet model. Legacy attribute names preserve compatibility with training checkpoints."""

from types import SimpleNamespace
import sys

import timm
try:
    import timm.layers as timm_layers
except ImportError:
    from timm.models import layers as timm_layers
sys.modules.setdefault("timm.layers", timm_layers)

import torch
from torch import nn
from torch.nn import functional as F

from models.backbone.rmt import RMTBackbone
from models.block.Base import ChannelChecker
from models.head.FCN import FCNHead
from models.neck.ddsmnet_decoder import FPNNeck


class ChangeDetection(nn.Module):
    def __init__(self, opt=None):
        super().__init__()
        opt = opt or SimpleNamespace(backbone="rmt_s_64", neck="ddsmnet", head="fcn",
                                     dual_label=False, input_size=256, pretrain="")
        if opt.backbone != "rmt_s_64" or opt.head != "fcn":
            raise ValueError("DDSMNet requires the rmt_s_64 encoder and fcn head")
        self.inplanes = 64
        self.dl = opt.dual_label
        self.auxiliary_head = False
        self.use_neck_multiscale_aux = "noaux" not in opt.neck
        self.backbone = RMTBackbone(opt.backbone, pretrained=False)
        self.neck = FPNNeck(self.inplanes, opt.neck)
        self.head1 = FCNHead(self.inplanes, 2)
        self.head2 = FCNHead(self.inplanes, 2) if self.dl else None
        if self.use_neck_multiscale_aux and not self.dl:
            # head1 is retained for compatibility with the original checkpoint.
            self.ms_aux_head1 = FCNHead(self.inplanes, 2)
            self.ms_aux_head2 = FCNHead(self.inplanes, 2)
            self.ms_aux_head3 = FCNHead(self.inplanes, 2)
            self.ms_aux_head4 = FCNHead(self.inplanes, 2)
        self.check_channels = ChannelChecker(self.backbone, self.inplanes, opt.input_size)
        if opt.pretrain:
            checkpoint = torch.load(opt.pretrain, map_location="cpu", weights_only=False)
            state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint.state_dict()
            self.load_state_dict(state, strict=True)

    def forward(self, xa, xb, tta=False):
        if not tta:
            return self.forward_once(xa, xb)
        size = xa.shape[-2:]
        scores = None
        for factor in (1.0, 0.834, 0.667, 0.542):
            scaled_size = tuple(max(32, int(v * factor / 32) * 32) for v in size)
            a = F.interpolate(xa, scaled_size, mode="bilinear", align_corners=True)
            b = F.interpolate(xb, scaled_size, mode="bilinear", align_corners=True)
            out = self.forward_once(a, b)
            out = F.interpolate(out, size, mode="bilinear", align_corners=True)
            scores = out if scores is None else scores + out
        return scores

    def forward_once(self, xa, xb):
        size = xa.shape[-2:]
        features_a = self.check_channels(*self.backbone(xa))
        features_b = self.check_channels(*self.backbone(xb))
        change, *aux_features = self.neck((*features_a, *features_b))
        main = F.interpolate(self.head1(change), size=size, mode="bilinear", align_corners=True)
        if self.training and self.use_neck_multiscale_aux and not self.dl:
            aux = [F.interpolate(head(feature), size=size, mode="bilinear", align_corners=True)
                   for head, feature in zip((self.ms_aux_head2, self.ms_aux_head3, self.ms_aux_head4), aux_features)]
            return (main, *aux)
        return main


DDSMNet = ChangeDetection
