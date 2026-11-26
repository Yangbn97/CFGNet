import os
from typing import List, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class InfMAEBackbone(nn.Module):
    'Extract stride-4, stride-8, and stride-16 feature maps from InfMAE; the fourth output follows the transformer blocks.'

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

        self.pe1 = backbone.patch_embed1
        self.pe2 = backbone.patch_embed2
        self.pe3 = backbone.patch_embed3
        self.lin4 = backbone.patch_embed4
        self.blocks1 = backbone.blocks1
        self.blocks2 = backbone.blocks2
        self.blocks3 = backbone.blocks3
        self.stage1_decode = backbone.stage1_output_decode
        self.stage2_decode = backbone.stage2_output_decode
        self.pos_embed = backbone.pos_embed
        self.norm = backbone.norm

        self.num_patches = self.pe3.num_patches
        if hasattr(self.pe3, 'grid_size'):
            self.patch_h, self.patch_w = self.pe3.grid_size
        else:
            self.patch_h = int(self.num_patches ** 0.5)
            self.patch_w = self.num_patches // self.patch_h

    @torch.no_grad()
    def _make_all_ones_mask(self, B: int, H: int, W: int) -> torch.Tensor:
        """Return an all-visible keep mask with shape [B, 1, H, W]."""
        return torch.ones(B, 1, H, W, device=self.pos_embed.device, dtype=self.pos_embed.dtype)

    def forward_features(self, x: torch.Tensor):
        """Return four spatial feature maps:
        C1: stride 4, embed_dim[0] channels; C2: stride 8, embed_dim[1] channels.
        C3: stride 16 convolutional features; C4: stride 16 features after transformer blocks."""
        B, _, H, W = x.shape

        x1 = self.pe1(x)
        keep_mask1 = self._make_all_ones_mask(B, x1.shape[-2], x1.shape[-1])
        for blk in self.blocks1:
            x1 = blk(x1, keep_mask1)

        x2 = self.pe2(x1)
        keep_mask2 = self._make_all_ones_mask(B, x2.shape[-2], x2.shape[-1])
        for blk in self.blocks2:
            x2 = blk(x2, keep_mask2)

        x3 = self.pe3(x2)

        tokens = x3.flatten(2).permute(0, 2, 1)
        tokens = self.lin4(tokens)
        ph, pw = x3.shape[-2], x3.shape[-1]
        num_tokens = tokens.shape[1]
        if num_tokens != self.pos_embed.shape[1]:

            src_h = int(self.pos_embed.shape[1] ** 0.5)
            pe_2d = self.pos_embed.reshape(1, src_h, src_h, -1).permute(0, 3, 1, 2)
            pe_2d = F.interpolate(pe_2d, size=(ph, pw), mode='bicubic', align_corners=False)
            pos_embed = pe_2d.permute(0, 2, 3, 1).reshape(1, ph * pw, -1)
        else:
            pos_embed = self.pos_embed
        tokens_pre = tokens + pos_embed[:, :num_tokens, :]
        y = tokens_pre
        for blk in self.blocks3:
            y = blk(y)
        tokens_post = self.norm(y)

        ph = x3.shape[-2]
        pw = x3.shape[-1]
        x4 = tokens_post.permute(0, 2, 1).reshape(B, x3.shape[1], ph, pw)

        return [x1, x2, x3, x4]

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], int, int]:
        return self.forward_features(x)


def _to_2tuple(x):
    return (x, x) if isinstance(x, int) else tuple(x)


@torch.no_grad()
def _set_patch_embed_imgsize(pe, img_size_hw):
    """Update PatchEmbed/PatchEmbed_F image size, grid size, and patch count."""
    if pe is None:
        return
    H, W = _to_2tuple(img_size_hw)
    if hasattr(pe, "img_size"):
        pe.img_size = (H, W)

    ps = None
    if hasattr(pe, "patch_size"):
        ps = pe.patch_size
    elif hasattr(pe, "proj") and isinstance(pe.proj, nn.Conv2d):
        ps = pe.proj.kernel_size
    if ps is None:

        return
    ph, pw = _to_2tuple(ps)
    gh, gw = H // ph, W // pw
    if hasattr(pe, "grid_size"):
        pe.grid_size = (gh, gw)
    if hasattr(pe, "num_patches"):
        pe.num_patches = gh * gw


def _interp_pos_embed(pe_ckpt, target_hw):
    """Interpolate positional embeddings to a square target_hw token grid.
    Return a tensor with shape [1, target_hw * target_hw, C]."""
    if pe_ckpt is None:
        return None
    pe = pe_ckpt
    if isinstance(pe, torch.Tensor):
        pass
    else:
        pe = torch.tensor(pe)
    assert pe.ndim == 3 and pe.shape[0] == 1
    Lsrc, C = pe.shape[1], pe.shape[2]
    hsrc = int(math.sqrt(Lsrc))
    assert hsrc * hsrc == Lsrc, "pos_embed length must be a square"
    if hsrc == target_hw:
        return pe

    pe_2d = pe[0].transpose(0, 1).reshape(1, C, hsrc, hsrc)
    pe_2d = F.interpolate(pe_2d, size=(target_hw, target_hw), mode='bicubic', align_corners=False)
    pe_new = pe_2d.reshape(1, C, target_hw * target_hw).transpose(1, 2).contiguous()
    return pe_new


def load_infmae_pretrain(model, ckpt_path, target_input_size=224, strict=False):
    """Adapt pretrained positional embeddings to target_input_size and load the weights.
    Update patch-embedding metadata and both encoder and decoder positional embeddings."""
    assert os.path.isfile(ckpt_path), f"Checkpoint not found: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict):
        if 'model' in ckpt and isinstance(ckpt['model'], dict):
            state = ckpt['model']
        elif 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
            state = ckpt['state_dict']
        else:
            state = ckpt
    else:
        state = ckpt

    H = int(target_input_size)
    assert H % 16 == 0, "target_input_size must be divisible by 16"
    s1 = H // 4
    s2 = H // 8
    s3 = H // 16

    _set_patch_embed_imgsize(getattr(model, "patch_embed1", None), (H, H))
    _set_patch_embed_imgsize(getattr(model, "patch_embed2", None), (s1, s1))
    _set_patch_embed_imgsize(getattr(model, "patch_embed3", None), (s2, s2))
    _set_patch_embed_imgsize(getattr(model, "patch_embed",  None), (H, H))

    C_enc = model.pos_embed.shape[-1]
    model.pos_embed = nn.Parameter(torch.zeros(1, s3*s3, C_enc), requires_grad=False)

    C_dec = model.decoder_pos_embed.shape[-1]
    model.decoder_pos_embed = nn.Parameter(torch.zeros(1, s3*s3, C_dec), requires_grad=False)

    if "pos_embed" in state:
        state["pos_embed"] = _interp_pos_embed(state["pos_embed"], s3)
    if "decoder_pos_embed" in state:
        state["decoder_pos_embed"] = _interp_pos_embed(state["decoder_pos_embed"], s3)

    missing, unexpected = model.load_state_dict(state, strict=strict)
    print(f"[InfMAE] Loaded (resize from 224 -> {H}). Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    if not strict and (len(missing) or len(unexpected)):

        if len(missing) or len(unexpected):
            if missing:   print("  Missing:", missing)
            if unexpected:print("  Unexpected:", unexpected)

    model.pos_embed.requires_grad_(False)
    model.decoder_pos_embed.requires_grad_(False)
