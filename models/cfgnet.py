from models.infmae import MaskedAutoencoderInfMAE
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.infmae_backbone import load_infmae_pretrain, InfMAEBackbone
from models.blocks import FullResolutionRefiner, PredictionGuidedGating, init_kaiming, sobel_grad
from models.losses import FocalLossWithOHEM


def dice_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6):
    """
    logits: [B,1,H,W]
    targets: [B,1,H,W] float(0/1)
    """
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * targets).sum(dim=(2,3))
    den = (probs + targets).sum(dim=(2,3)).clamp_min(eps)
    dice = 1.0 - (num + eps) / (den + eps)
    return dice.mean()


def compute_edge_consistency_loss(logits: torch.Tensor, masks: torch.Tensor):
    """Compare Sobel gradient magnitudes of binary foreground probabilities and GT."""
    prob = torch.sigmoid(logits)
    pred_edge = sobel_grad(prob)

    gt = (masks > 0).float()
    gt_edge = sobel_grad(gt)

    return F.l1_loss(pred_edge, gt_edge)


class CoarseHead(nn.Module):
    """
    Use x4 (stride=16) feature map -> saliency logits at stride=16
    """
    def __init__(self, in_ch=768, mid_ch=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, 1, 1, 1, 0, bias=True),
        )

        self.apply(init_kaiming)
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        if self.net[-1].bias is not None:
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x4: torch.Tensor) -> torch.Tensor:

        return self.net(x4)


class CFGNet(nn.Module):
    'CFGNet: InfMAE encoding, prediction-guided detail propagation, and resolution-specific supervision.'
    def __init__(
        self,
        pretrain_path: Optional[str] = None,
        aux_weights: List[float] = [0.6, 0.3, 0.5]
    ):
        super().__init__()
        self.encoder = MaskedAutoencoderInfMAE(
            img_size=[512, 128, 64],
            patch_size=[4, 2, 2],
            in_chans=3,
            embed_dim=[256, 384, 768],
            depth=[2, 2, 11],
            num_heads=12,
            decoder_embed_dim=512,
            decoder_depth=4,
            decoder_num_heads=16,
            mlp_ratio=[4, 4, 4],
            norm_layer=nn.LayerNorm,
        )
        if pretrain_path is not None:
            load_infmae_pretrain(self.encoder, pretrain_path, target_input_size=512, strict=False)

        self.backbone = InfMAEBackbone(self.encoder)

        # Fully fine-tune the encoder, as in the released training protocol.
        for p in self.backbone.parameters():
            p.requires_grad = True

        self.coarse_head = CoarseHead(in_ch=768, mid_ch=256)

        self.refine_s8 = PredictionGuidedGating(
            in_ch_coarse=768,
            in_ch_fine=384,
            out_ch=256,
        )

        self.refine_s4 = PredictionGuidedGating(
            in_ch_coarse=256,
            in_ch_fine=256,
            out_ch=128,
        )

        self.final_up = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear'),
            nn.Conv2d(64, 1, 1)
        )

        self.refiner = FullResolutionRefiner(in_ch_image=3, in_ch_logits=1, mid=64, k=3)

        self.aux_weights = aux_weights

        self.focal_ohem_loss = FocalLossWithOHEM(alpha=0.6, gamma=2.0, ohem_ratio=0.15)

    def forward(self, x: torch.Tensor):
        B, _, H, W = x.shape
        feats = self.backbone(x)
        f1, f2, f3, f4 = feats

        saliency_logits = self.coarse_head(f4)

        logits_8, feat_8 = self.refine_s8(
            coarse_feat=f4,
            coarse_logits=saliency_logits,
            fine_feat=f2
        )

        logits_4, feat_4 = self.refine_s4(
            coarse_feat=feat_8,
            coarse_logits=logits_8,
            fine_feat=f1
        )

        logits_1 = self.final_up(feat_4)

        full_logits = logits_1 + F.interpolate(logits_4, size=(H,W), mode='bilinear')
        full_logits = self.refiner(x, full_logits)

        return {
            "logits": full_logits,
            "aux": {
                "s16": saliency_logits,
                "s8": logits_8,
                "s4": logits_4
                }
            }

    def compute_loss(self, out, gt_mask):
        """
        out: {
            "logits": [B, 1, H, W],
            "aux": {
                "s4": [B, 1, H/4, W/4],
                "s8": [B, 1, H/8, W/8],
                "s16": [B, 1, H/16, W/16]
            }
        }
        """
        device = gt_mask.device

        if gt_mask.ndim == 3:
            gt_mask = gt_mask.unsqueeze(1)
        gt_float = (gt_mask > 0).float()

        total_loss = torch.tensor(0.0, device=device)
        loss_dict = {}

        loss_main_focal = self.focal_ohem_loss(out['logits'], gt_float)
        loss_main_dice = dice_loss_with_logits(out['logits'], gt_float)

        loss_main_edge = compute_edge_consistency_loss(out['logits'], gt_float)

        l_main = loss_main_focal + loss_main_dice + 0.25 * loss_main_edge

        total_loss += l_main

        loss_dict['loss_seg'] = l_main.item()

        aux = out.get("aux", {})

        aux_weights = {
            "s4": self.aux_weights[0],
            "s8": self.aux_weights[1],
            "s16": self.aux_weights[2]
        }

        for key, logits in aux.items():
            if key not in aux_weights: continue

            w = aux_weights[key]
            target_h, target_w = logits.shape[-2:]

            if key == "s16":

                gt_coarse = F.avg_pool2d(gt_float, kernel_size=16, stride=16, padding=0)

                l_sal_focal = self.focal_ohem_loss(logits, gt_coarse)
                l_sal_dice = dice_loss_with_logits(logits, gt_coarse)

                l_sal = l_sal_focal + l_sal_dice

                total_loss += w * l_sal
                loss_dict[f'loss_{key}'] = l_sal.item()
                continue

            gt_down = F.interpolate(gt_float, size=(target_h, target_w), mode='nearest')

            l_focal = self.focal_ohem_loss(logits, gt_down)
            l_dice = dice_loss_with_logits(logits, gt_down)

            l_val = l_focal + l_dice

            total_loss += w * l_val
            loss_dict[f'loss_{key}'] = l_val.item()

        loss_dict['loss'] = total_loss
        return loss_dict
