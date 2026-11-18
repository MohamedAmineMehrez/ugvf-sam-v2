"""FPN evidential head (P3): fuses image_embed (1/16) + high-res (1/8, 1/4).

Max upsample step is 4x (vs 16x baseline) to fix boundary r1 AUC 0.51
and HD95 16->6. Same interface as EvidentialHead: forward(feats_dict),
upsample(), count_parameters(), get_config(). alpha>1 by construction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FPNEvidentialHead(nn.Module):
    def __init__(self, n_classes=2, evidence_act="softplus", hidden=64):
        super().__init__()
        from src.stage2_sam2.evidential_head import EvidenceActivation
        self.n_classes = n_classes
        self.proj8 = nn.Sequential(nn.Conv2d(64, 32, 1, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.proj4 = nn.Sequential(nn.Conv2d(32, 32, 1, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.up16 = nn.Sequential(nn.Conv2d(256, hidden, 1, bias=False),
                                  nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.fuse8 = nn.Sequential(nn.Conv2d(hidden + 32, hidden, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.fuse4 = nn.Sequential(nn.Conv2d(hidden + 32, hidden, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.final = nn.Conv2d(hidden, n_classes, 1)
        nn.init.normal_(self.final.weight, std=0.01)
        nn.init.zeros_(self.final.bias)
        self.evidence_act = EvidenceActivation(evidence_act)
        self._act_name = evidence_act

    def forward(self, feats):
        if isinstance(feats, torch.Tensor):  # fallback: plain embed (baseline path)
            from src.stage2_sam2.evidential_head import EvidentialHead as _EH
            raise TypeError("FPNEvidentialHead needs feats dict from encode_all()")
        e16, h8, h4 = feats["image_embed"], feats["high_res_8"], feats["high_res_4"]
        x = self.up16(e16)
        x = F.interpolate(x, size=h8.shape[-2:], mode="bilinear", align_corners=True)
        x = self.fuse8(torch.cat([x, self.proj8(h8)], dim=1))
        x = F.interpolate(x, size=h4.shape[-2:], mode="bilinear", align_corners=True)
        x = self.fuse4(torch.cat([x, self.proj4(h4)], dim=1))
        return self.evidence_act(self.final(x)) + 1.0  # [B,K,H/4,W/4] alpha>1

    def upsample(self, alpha, target_size):
        return F.interpolate(alpha, size=target_size, mode="bilinear", align_corners=True)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self):
        return {"arch": "fpn", "n_classes": self.n_classes,
                "evidence_act": self._act_name, "n_params": self.count_parameters()}
